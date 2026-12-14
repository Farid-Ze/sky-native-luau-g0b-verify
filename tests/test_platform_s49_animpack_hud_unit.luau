--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s49_animpack_hud_unit.luau
	Session 49 Phase 1 (`G-5`): Pure-Luau `.animpack` v11 Parser (`SLICE_06`/`07`/`11`/`12`/`13` +
	`LibmBionic`) & `UIPackedAtlas`/`UiColorAtlas`/`UIMapAtlas` + `KtxDecoder` + `SLICE_52` HUD Parser
	Unit Verification Suite (supports BOTH live unmodified Sky 0.35.2 SKYVFS01 pack injection for 9/9
	differential verification AND `--standalone-ci` 3/3 fail-closed & structural mode!).
]]

local Float754 = require("../src/vm/float754")
local Vfs = require("../src/platform/vfs")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local KtxDecoder = require("../src/platform/ktx_decoder")
local AnimPackV11 = require("../src/platform/animpack_v11_parser")
local UiAtlasHudParser = require("../src/platform/ui_atlas_hud_parser")

-- Placeholder marker replaced at runtime by `tools/verify_platform_s49_animpack_hud_unit.py`
-- with live unmodified Sky 0.35.2 SKYVFS01 bundle; remains `nil` in `--standalone-ci` mode!
local __S49_ANIMPACK_HUD_LIVE_PACK_BUF: buffer? = nil

local chunks: { string } = {}
local scratch4 = buffer.create(4)

local function emitTag(tag: string)
	table.insert(chunks, tag)
end

local function emitU32(v: number)
	buffer.writeu32(scratch4, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(chunks, buffer.tostring(scratch4))
end

local function emitF32(v: number)
	emitU32(Float754.f32ToBits(v))
end

local function expectErrorContains(fn: () -> (), needle: string): number
	local ok, err = pcall(fn :: any)
	if ok then
		error("Expected error containing '" .. needle .. "', but call succeeded!")
	end
	local msg = tostring(err)
	if string.find(msg, needle, 1, true) == nil then
		error("Expected error containing '" .. needle .. "', got: " .. msg)
	end
	return 1
end

-- ============================================================================
-- SECTION 1: Fail-Closed Negative Controls (Always Run — Live + Standalone CI)
-- ============================================================================
emitTag("NEG1")
local negPassed = 0
-- 1a. Truncated animpack (< 85 B)
negPassed += expectErrorContains(function()
	AnimPackV11.parse(buffer.create(32))
end, "ERR_ANIMPACK_TRUNCATED")
-- 1b. Unsupported animpack version (version = 99)
negPassed += expectErrorContains(function()
	local bad = buffer.create(96)
	buffer.writeu32(bad, 0, 99)
	AnimPackV11.parse(bad)
end, "ERR_ANIMPACK_UNSUPPORTED_VERSION")
-- 1c. Corrupt skeleton (boneCount = 0)
negPassed += expectErrorContains(function()
	local bad = buffer.create(96)
	buffer.writeu32(bad, 0, 11)
	buffer.writei32(bad, 68, 0)
	AnimPackV11.parse(bad)
end, "ERR_ANIMPACK_CORRUPT_SKELETON")
-- 1d. Empty UI atlas script
negPassed += expectErrorContains(function()
	UiAtlasHudParser.parseAtlasLua("", nil)
end, "ERR_UI_ATLAS_EMPTY")
-- 1e. Rational UV division by zero
negPassed += expectErrorContains(function()
	UiAtlasHudParser.parseAtlasLua('resource "ImageRegion" "Bad" { image = "A", uv = { 0, 0, 1/0, 1 } }', nil)
end, "ERR_UI_ATLAS_DIV_ZERO")
-- 1f. Absent KTX texture emits 0 dummy sprites (Scenario B fail-closed!)
local miniAtlas = UiAtlasHudParser.parseAtlasLua(
	'resourceref "Image" "UiColorAtlas1"\nresource "ImageRegion" "UiMiscEmpty" { image = "UiColorAtlas1", uv = { 0, 0, 1/2048, 1/2048 } }\n',
	{ UiColorAtlas1 = "Data/Images/Bin/ETC2/UiColorAtlas1.ktx" }
)
local emptyHud = UiAtlasHudParser.buildHudLayoutDescriptor(
	miniAtlas,
	{ "UiMiscEmpty" },
	{}, -- zero decoded KTX atlases!
	{
		"{#color(255, 220, 120); size(20.0); center()}CandleSpace HUD",
		"{#outline_color(16, 24, 48, 240); size(14.5)}Realm Offline Fail-Closed",
	}
)
assert(emptyHud.custom_gpu_shaders_available == false, "custom_gpu_shaders_available must stay false")
assert(#emptyHud.sprites == 0, "Absent KTX must emit 0 dummy sprites!")
assert(emptyHud.missingAtlasRegionCount == 1, "Missing atlas region must be counted")
assert(#emptyHud.richTextSpans == 2, "SLICE_52 must parse 2 RichText spans")
assert(emptyHud.richTextSpans[1].isTagged and emptyHud.richTextSpans[1].plainText == "CandleSpace HUD")
assert(emptyHud.richTextSpans[2].isTagged and emptyHud.richTextSpans[2].plainText == "Realm Offline Fail-Closed")

emitU32(negPassed)
emitU32(miniAtlas.rationalUvCount)
emitU32(miniAtlas.atlasDigestFnv1a)
emitU32(#emptyHud.sprites)
emitU32(emptyHud.missingAtlasRegionCount)
emitU32(emptyHud.richTextSpans[1].consumedBytes)
emitU32(emptyHud.richTextSpans[1].stateHashFnv1a)
emitF32(emptyHud.richTextSpans[1].fontSizePx)
emitU32(emptyHud.richTextSpans[2].consumedBytes)
emitU32(emptyHud.richTextSpans[2].stateHashFnv1a)
emitF32(emptyHud.richTextSpans[2].fontSizePx)
emitU32(emptyHud.layoutDigestFnv1a)

-- ============================================================================
-- SECTION 2: Real Unmodified Sky 0.35.2 Assets (Live Mode Only; 0 in CI)
-- ============================================================================
if __S49_ANIMPACK_HUD_LIVE_PACK_BUF ~= nil then
	emitTag("LIVE")
	local vfs = Vfs.new()
	local summary = AssetVfsLoader.parseAndMountPack(vfs, __S49_ANIMPACK_HUD_LIVE_PACK_BUF)
	emitU32(summary.entryCount)

	local function getEntryBuf(vfsPath: string): buffer
		local rec = vfs.files[vfsPath]
		assert(rec ~= nil, "Missing live pack entry: " .. vfsPath)
		return rec.data
	end

	-- 2a. Parse 3 real unmodified `.animpack` v11 files & evaluate multi-frame poses
	local animPaths = {
		"Data/Meshes/Bin/AP04CutsceneAnim.animpack",
		"Data/Meshes/Bin/CharAP31ArtistBlink.animpack",
		"Data/Meshes/Bin/MemDawnNoThanks.animpack",
	}
	for _, ap in ipairs(animPaths) do
		local parsed = AnimPackV11.parse(getEntryBuf(ap))
		assert(parsed.version == 11, "Expected v11 animpack")
		assert(parsed.exactEof, "Expected exact EOF on " .. ap)
		emitTag("ANPK")
		emitU32(parsed.version)
		emitU32(parsed.boneCount)
		emitU32(parsed.frameCount)
		emitU32(parsed.fps)
		emitU32(#parsed.blocks)
		emitU32(parsed.packDigestFnv1a)
		local p0 = AnimPackV11.evaluateRigPoseAtTime(parsed, 0.0, nil, nil)
		local p1 = AnimPackV11.evaluateRigPoseAtTime(parsed, 0.15, p0, 1.0 / 60.0)
		local p2 = AnimPackV11.evaluateRigPoseAtTime(parsed, 0.50, p1, 1.0 / 60.0)
		emitU32(p0.poseDigestFnv1a)
		emitU32(p1.poseDigestFnv1a)
		emitU32(p2.poseDigestFnv1a)
		emitF32(p1.capeWeight)
		emitU32(if p1.hasRootHipDelta then 1 else 0)
		-- Witness bone 1 (M_root) & bone 3 (M_hip) world positions
		emitF32(p1.joints[1].worldCFrame[1])
		emitF32(p1.joints[1].worldCFrame[2])
		emitF32(p1.joints[1].worldCFrame[3])
		emitF32(p1.joints[3].worldCFrame[1])
		emitF32(p1.joints[3].worldCFrame[2])
		emitF32(p1.joints[3].worldCFrame[3])
	end

	-- 2b. Parse real ImageDefs.lua + UIPackedAtlas.lua + UiColorAtlas.lua + UIMapAtlas.lua
	local imgDefsMap = UiAtlasHudParser.parseImageDefs(buffer.tostring(getEntryBuf("Data/Resources/ImageDefs.lua")))
	local uiPacked = UiAtlasHudParser.parseAtlasLua(buffer.tostring(getEntryBuf("Data/Resources/UIPackedAtlas.lua")), imgDefsMap)
	local uiColor = UiAtlasHudParser.parseAtlasLua(buffer.tostring(getEntryBuf("Data/Resources/UiColorAtlas.lua")), imgDefsMap)
	local uiMap = UiAtlasHudParser.parseAtlasLua(buffer.tostring(getEntryBuf("Data/Resources/UIMapAtlas.lua")), imgDefsMap)

	assert(#uiPacked.regions == 2472, "Expected 2,472 regions in UIPackedAtlas.lua")
	assert(uiPacked.rationalUvCount == 1, "Expected 1 rational 1/2048 UV region in UIPackedAtlas.lua")
	assert(#uiColor.regions == 4, "Expected 4 regions in UiColorAtlas.lua")
	assert(#uiMap.regions == 84, "Expected 84 regions in UIMapAtlas.lua")

	emitTag("UIAT")
	emitU32(#uiPacked.atlasIds)
	emitU32(#uiPacked.regions)
	emitU32(uiPacked.rationalUvCount)
	emitU32(uiPacked.atlasDigestFnv1a)
	emitU32(#uiColor.regions)
	emitU32(uiColor.atlasDigestFnv1a)
	emitU32(#uiMap.regions)
	emitU32(uiMap.atlasDigestFnv1a)

	-- 2c. Decode real UI KTX atlases (UiColorAtlas1.ktx RGBA8 + StarBlue75.ktx ETC2) & compute pixel rects
	local colorKtx = KtxDecoder.decode(getEntryBuf("Data/Images/Bin/ETC2/UiColorAtlas1.ktx"), true, 1024)
	local starKtx = KtxDecoder.decode(getEntryBuf("Data/Images/Bin/ETC2/StarBlue75.ktx"), true, 1024)
	assert(colorKtx.width <= 1024 and colorKtx.height <= 1024)
	assert(starKtx.width <= 1024 and starKtx.height <= 1024)

	local hudDesc = UiAtlasHudParser.buildHudLayoutDescriptor(
		uiColor,
		{ "UiGradientVertical", "UiMenuCircleGlowHard", "UiMenuCircleGlowing", "UiMenuCircleGlowSoft" },
		{ UiColorAtlas1 = colorKtx },
		{
			"{#color(255, 220, 120); size(24.0); center()}Sky: CandleSpace",
			"{#color(180, 225, 255); size(16.0); left()}Active Atlas: UiColorAtlas1",
		}
	)
	assert(hudDesc.custom_gpu_shaders_available == false)
	assert(#hudDesc.sprites == 4 and hudDesc.missingAtlasRegionCount == 0)

	-- Also verify 2048x2048 -> 1024x1024 pixel rect scaling on UIPackedAtlas1's rational 1/2048 region
	local emptyReg = uiPacked.regionsByName["UiMiscEmpty"]
	assert(emptyReg ~= nil)
	local scaledRect = UiAtlasHudParser.computePixelRect(emptyReg, 2048, 2048)
	assert(scaledRect.effectiveAtlasW == 1024 and scaledRect.effectiveAtlasH == 1024)

	emitTag("HUDK")
	emitU32(colorKtx.width)
	emitU32(colorKtx.height)
	emitU32(colorKtx.pixelDigestFnv1a)
	emitU32(starKtx.width)
	emitU32(starKtx.height)
	emitU32(starKtx.pixelDigestFnv1a)
	emitU32(#hudDesc.sprites)
	emitU32(scaledRect.offsetX)
	emitU32(scaledRect.offsetY)
	emitU32(scaledRect.sizeW)
	emitU32(scaledRect.sizeH)
	emitU32(hudDesc.layoutDigestFnv1a)
else
	emitTag("CION")
	emitU32(0)
end

local outStr = table.concat(chunks)
local OUT = buffer.fromstring(outStr)
return OUT
