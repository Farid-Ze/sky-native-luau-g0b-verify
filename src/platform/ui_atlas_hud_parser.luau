--!strict
--!native
--!optimize 2

--[[
	src/platform/ui_atlas_hud_parser.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (segregated from pure [EKSAK 1:1] core).
	Deterministic pure-Luau lexer/parser for unmodified *Sky* `0.35.2` UI atlas scripts
	(`UIPackedAtlas.lua`, `UiColorAtlas.lua`, `UIMapAtlas.lua`, `ImageDefs.lua`) with exact
	rational UV parsing (`1/2048`), `KtxDecoder` `<= 1024x1024` pixel rect mapping, and
	read-only frozen `[EKSAK 1:1]` `SLICE_52` (`sky_richtext_parse_tags` @ `0x02A85D70`).
	Scenario B Lock: ZERO `loadstring`, ZERO Roblox globals, `custom_gpu_shaders_available = false`,
	ZERO dummy/constant textures when `.ktx` is absent.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")
local Memory = require("../vm/memory")
local Slice52 = require("../core/sky_v16_richtext_markup/bundle")
local KtxDecoder = require("./ktx_decoder")

export type UiImageRegion = {
	name: string, atlasId: string, ktxVfsPath: string,
	u0: number, v0: number, u1: number, v1: number,
}
export type ParsedUiAtlas = {
	atlasIds: { string }, ktxPathsByAtlasId: { [string]: string },
	regions: { UiImageRegion }, regionsByName: { [string]: UiImageRegion },
	rationalUvCount: number, atlasDigestFnv1a: number,
}
export type UiPixelRect = {
	offsetX: number, offsetY: number, sizeW: number, sizeH: number,
	effectiveAtlasW: number, effectiveAtlasH: number,
}
export type ParsedRichTextSpan = {
	rawInput: string, consumedBytes: number, plainText: string,
	dirtyFlags: number, stateHashFnv1a: number, fontSizePx: number, isTagged: boolean,
}
export type HudSpriteDescriptor = {
	regionName: string, atlasId: string, ktxVfsPath: string,
	pixelRect: UiPixelRect, atlasPixelDigestFnv1a: number,
}
export type HudLayoutDescriptor = {
	custom_gpu_shaders_available: boolean,
	sprites: { HudSpriteDescriptor }, missingAtlasRegionCount: number,
	richTextSpans: { ParsedRichTextSpan }, layoutDigestFnv1a: number,
}

local FNV1A_OFFSET, FNV1A_PRIME = 0x811C9DC5, 0x01000193
local RT_ARENA_BASE = 0x60000000
local RT_SP_INIT = RT_ARENA_BASE + 0x0000E000
local RT_ENGINE_VA, RT_DEF_VA, RT_STATE_VA = RT_ARENA_BASE + 0x1000, RT_ARENA_BASE + 0x1200, RT_ARENA_BASE + 0x1400
local RT_FLAGS_VA, RT_STR_VA = RT_ARENA_BASE + 0x1600, RT_ARENA_BASE + 0x2000

local rtMem = Memory.createLinear(0x00010000, 0x0000E000)
local rtCpu = AArch64Cpu.create(rtMem, RT_SP_INIT, 0, RT_ARENA_BASE)
Slice52.mountElfPages(rtCpu)
Slice52.registerAll(rtCpu)

local UiAtlasHudParser = {}
UiAtlasHudParser.CUSTOM_GPU_SHADERS_AVAILABLE = false

local function fnvByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
end

local function fnvU32(h: number, v: number): number
	local c = fnvByte(h, v)
	c = fnvByte(c, bit32.rshift(v, 8))
	c = fnvByte(c, bit32.rshift(v, 16))
	return fnvByte(c, bit32.rshift(v, 24))
end

local function fnvStr(h: number, s: string): number
	local cur = h
	for i = 1, #s do cur = fnvByte(cur, string.byte(s, i)) end
	return cur
end

local function trimSpaces(s: string): string
	local t = string.match(s, "^%s*(.-)%s*$")
	return if t ~= nil then t else ""
end

local function parseRationalOrNumber(token: string): (number, boolean)
	local t = trimSpaces(token)
	if #t == 0 then error("ERR_UI_ATLAS_MALFORMED: empty UV token") end
	local slashIdx = string.find(t, "/", 1, true)
	if slashIdx ~= nil then
		local numVal = tonumber(trimSpaces(string.sub(t, 1, slashIdx - 1)))
		local denVal = tonumber(trimSpaces(string.sub(t, slashIdx + 1)))
		if numVal == nil or denVal == nil then error("ERR_UI_ATLAS_MALFORMED: bad rational") end
		if denVal == 0 then error("ERR_UI_ATLAS_DIV_ZERO") end
		return numVal / denVal, true
	end
	local val = tonumber(t)
	if val == nil or val ~= val or math.abs(val) == math.huge then
		error("ERR_UI_ATLAS_MALFORMED: non-numeric UV")
	end
	return val, false
end

function UiAtlasHudParser.parseImageDefs(src: string): { [string]: string }
	local map: { [string]: string } = {}
	for line in string.gmatch(src, "[^\r\n]+") do
		local id, body = string.match(line, '^%s*resourcedef%s+"Image"%s+"([^"]+)"%s*(%b{})')
		if id ~= nil and body ~= nil then
			local srcFile = string.match(body, 'source%s*=%s*"([^"]+)"')
			if srcFile ~= nil then
				local stem = string.match(srcFile, "^(.*)%.[^%.]+$") or srcFile
				map[id] = "Data/Images/Bin/ETC2/" .. stem .. ".ktx"
			end
		end
	end
	return map
end

function UiAtlasHudParser.parseAtlasLua(src: string, imageDefsMap: { [string]: string }?): ParsedUiAtlas
	if #src == 0 then error("ERR_UI_ATLAS_EMPTY") end
	local atlasIds: { string } = {}
	local atlasSeen: { [string]: boolean } = {}
	local ktxById: { [string]: string } = {}
	local regions: { UiImageRegion } = {}
	local regionsByName: { [string]: UiImageRegion } = {}
	local rationalCount = 0

	local function resolveAtlasKtx(atlasId: string): string
		local existing = ktxById[atlasId]
		if existing ~= nil then return existing end
		local resolved = if imageDefsMap ~= nil and imageDefsMap[atlasId] ~= nil
			then imageDefsMap[atlasId]
			else ("Data/Images/Bin/ETC2/" .. atlasId .. ".ktx")
		ktxById[atlasId] = resolved
		if not atlasSeen[atlasId] then
			atlasSeen[atlasId] = true
			table.insert(atlasIds, atlasId)
		end
		return resolved
	end

	for line in string.gmatch(src, "[^\r\n]+") do
		local trimmed = trimSpaces(line)
		if #trimmed == 0 or string.sub(trimmed, 1, 2) == "--" then continue end
		local refId = string.match(trimmed, '^resourceref%s+"Image"%s+"([^"]+)"')
		if refId ~= nil then resolveAtlasKtx(refId); continue end
		local regName, body = string.match(trimmed, '^resource%s+"ImageRegion"%s+"([^"]+)"%s*(%b{})')
		if regName ~= nil and body ~= nil then
			local atlasId = string.match(body, 'image%s*=%s*"([^"]+)"')
			local uvBlock = string.match(body, "uv%s*=%s*(%b{})")
			if atlasId == nil or uvBlock == nil then error("ERR_UI_ATLAS_MALFORMED: missing image/uv") end
			local parts: { string } = {}
			for seg in string.gmatch(string.sub(uvBlock, 2, #uvBlock - 1), "[^,]+") do table.insert(parts, seg) end
			if #parts ~= 4 then error("ERR_UI_ATLAS_MALFORMED: expected 4 UV coords") end
			local u0, r0 = parseRationalOrNumber(parts[1])
			local v0, r1 = parseRationalOrNumber(parts[2])
			local u1, r2 = parseRationalOrNumber(parts[3])
			local v1, r3 = parseRationalOrNumber(parts[4])
			if r0 or r1 or r2 or r3 then rationalCount += 1 end
			if u0 < 0 or v0 < 0 or u1 > 1.0001 or v1 > 1.0001 or u1 < u0 or v1 < v0 then
				error("ERR_UI_ATLAS_INVALID_UV_BOUNDS")
			end
			local reg: UiImageRegion = {
				name = regName, atlasId = atlasId, ktxVfsPath = resolveAtlasKtx(atlasId),
				u0 = u0, v0 = v0, u1 = u1, v1 = v1,
			}
			table.insert(regions, reg)
			regionsByName[regName] = reg
		end
	end
	if #regions == 0 then error("ERR_UI_ATLAS_NO_REGIONS") end

	local h = fnvU32(fnvU32(FNV1A_OFFSET, #atlasIds), #regions)
	for _, r in ipairs(regions) do
		h = fnvU32(fnvU32(fnvU32(fnvU32(fnvStr(h, r.name), Float754.f32ToBits(r.u0)), Float754.f32ToBits(r.v0)), Float754.f32ToBits(r.u1)), Float754.f32ToBits(r.v1))
	end
	return {
		atlasIds = atlasIds, ktxPathsByAtlasId = ktxById, regions = regions,
		regionsByName = regionsByName, rationalUvCount = rationalCount, atlasDigestFnv1a = h,
	}
end

function UiAtlasHudParser.computePixelRect(region: UiImageRegion, atlasWidth: number, atlasHeight: number): UiPixelRect
	if atlasWidth <= 0 or atlasHeight <= 0 then error("ERR_UI_ATLAS_INVALID_DIMS") end
	local effW, effH, cap = atlasWidth, atlasHeight, KtxDecoder.MAX_EDITABLE_IMAGE_DIM
	while effW > cap or effH > cap do
		effW = math.max(1, math.floor(effW / 2))
		effH = math.max(1, math.floor(effH / 2))
	end
	local ox = math.clamp(math.floor(region.u0 * effW + 0.5), 0, effW - 1)
	local oy = math.clamp(math.floor(region.v0 * effH + 0.5), 0, effH - 1)
	local sw = math.max(1, math.floor(region.u1 * effW + 0.5) - ox)
	local sh = math.max(1, math.floor(region.v1 * effH + 0.5) - oy)
	return {
		offsetX = ox, offsetY = oy, sizeW = math.min(sw, effW - ox), sizeH = math.min(sh, effH - oy),
		effectiveAtlasW = effW, effectiveAtlasH = effH,
	}
end

function UiAtlasHudParser.parseRichTextTag(markup: string): ParsedRichTextSpan
	local n = math.min(#markup, 2040)
	for i = 0, 0xFF do
		AArch64Cpu.storeU8(rtCpu, RT_ENGINE_VA + i, 0)
		AArch64Cpu.storeU8(rtCpu, RT_DEF_VA + i, 0)
		AArch64Cpu.storeU8(rtCpu, RT_STATE_VA + i, 0)
	end
	AArch64Cpu.storeU32(rtCpu, RT_DEF_VA + 0x00, 1)
	AArch64Cpu.storeU32(rtCpu, RT_DEF_VA + 0x04, Float754.f32ToBits(16.0))
	AArch64Cpu.storeU32(rtCpu, RT_DEF_VA + 0x64, 0xFFFFFFFF)
	AArch64Cpu.storeU64(rtCpu, RT_ENGINE_VA + 0xF0, RT_DEF_VA, 0)
	AArch64Cpu.storeU32(rtCpu, RT_STATE_VA + 0x04, Float754.f32ToBits(16.0))
	AArch64Cpu.storeU32(rtCpu, RT_STATE_VA + 0x58, 1)
	AArch64Cpu.storeU32(rtCpu, RT_STATE_VA + 0x64, 0xFFFFFFFF)
	AArch64Cpu.storeU32(rtCpu, RT_FLAGS_VA, 0)
	for i = 1, n do AArch64Cpu.storeU8(rtCpu, RT_STR_VA + i - 1, string.byte(markup, i)) end
	AArch64Cpu.storeU8(rtCpu, RT_STR_VA + n, 0)

	AArch64Cpu.resetRegisters(rtCpu, RT_SP_INIT, 0)
	AArch64Cpu.setX(rtCpu, 0, RT_ENGINE_VA, 0)
	AArch64Cpu.setX(rtCpu, 1, RT_STR_VA, 0)
	AArch64Cpu.setX(rtCpu, 2, RT_STATE_VA, 0)
	AArch64Cpu.setX(rtCpu, 3, RT_FLAGS_VA, 0)
	Slice52.sky_richtext_parse_tags(rtCpu)

	local consumed = AArch64Cpu.getW(rtCpu, 0)
	local dirtyFlags = AArch64Cpu.loadU32(rtCpu, RT_FLAGS_VA)
	local fontSize = Float754.f32FromBits(AArch64Cpu.loadU32(rtCpu, RT_STATE_VA + 0x04))
	local sh = FNV1A_OFFSET
	for i = 0, 0xF7 do sh = fnvByte(sh, AArch64Cpu.loadU8(rtCpu, RT_STATE_VA + i)) end
	local plain = if consumed > 0 and consumed <= #markup then trimSpaces(string.sub(markup, consumed + 1)) else markup
	return {
		rawInput = markup, consumedBytes = consumed, plainText = plain, dirtyFlags = dirtyFlags,
		stateHashFnv1a = sh, fontSizePx = if fontSize == fontSize and fontSize > 0 then fontSize else 16.0,
		isTagged = consumed > 0,
	}
end

function UiAtlasHudParser.buildHudLayoutDescriptor(
	atlas: ParsedUiAtlas, regionNames: { string },
	decodedAtlases: { [string]: KtxDecoder.DecodedKtxImage }, richTextLabels: { string }
): HudLayoutDescriptor
	local sprites: { HudSpriteDescriptor } = {}
	local missingCount, h = 0, FNV1A_OFFSET
	for _, rname in ipairs(regionNames) do
		local reg = atlas.regionsByName[rname]
		local decoded = if reg ~= nil then decodedAtlases[reg.atlasId] else nil
		if reg == nil or decoded == nil then
			missingCount += 1
			continue
		end
		local rect = UiAtlasHudParser.computePixelRect(reg, decoded.width, decoded.height)
		table.insert(sprites, {
			regionName = reg.name, atlasId = reg.atlasId, ktxVfsPath = reg.ktxVfsPath,
			pixelRect = rect, atlasPixelDigestFnv1a = decoded.pixelDigestFnv1a,
		})
		h = fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvStr(h, reg.name), rect.offsetX), rect.offsetY), rect.sizeW), rect.sizeH), decoded.pixelDigestFnv1a)
	end
	local spans: { ParsedRichTextSpan } = {}
	for _, lbl in ipairs(richTextLabels) do
		local sp = UiAtlasHudParser.parseRichTextTag(lbl)
		table.insert(spans, sp)
		h = fnvU32(fnvU32(fnvStr(h, sp.plainText), sp.consumedBytes), sp.stateHashFnv1a)
	end
	return {
		custom_gpu_shaders_available = false, sprites = sprites,
		missingAtlasRegionCount = missingCount, richTextSpans = spans, layoutDigestFnv1a = h,
	}
end

return UiAtlasHudParser
