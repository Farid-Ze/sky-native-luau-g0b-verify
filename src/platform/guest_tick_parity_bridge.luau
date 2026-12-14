--!strict
--!native
--!optimize 2

--[[
	src/platform/guest_tick_parity_bridge.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 61 Phase 3 (`G-5`): Live Guest `GameApp::Tick` (`0x00CF6004`) & Native `Font` / `'TEXT'`
	Parity Bridge composing cleanly with `sky_runtime_host`, `sky_world_tick_orchestrator`,
	`wav_fnt_music_runtime` (AngelCode BMFont `.fnt`), and `slug_font_rasterizer` (`.slug` v7.0).
	Permanent Scenario B Lock: `FIXED_DT = 1/60`, `MAX_FRAME_DT = 0.25`, ZERO Roblox globals,
	ZERO `math.lerp`/`vector.lerp`/`math.sqrt`/host trig/`task.*`/`os.clock`/`loadstring`,
	ZERO dummy glyphs (`fail-closed` when VFS/fonts unmounted), `custom_gpu_shaders_available = false`,
	`custom_fmod_dsp_available = false`.
]]

local Int64 = require("../vm/int64")
local SkyRuntimeHost = require("./sky_runtime_host")
local TickOrch = require("./sky_world_tick_orchestrator")
local WavFnt = require("./wav_fnt_music_runtime")
local SlugFont = require("./slug_font_rasterizer")

export type BmFontQuad = {
	codepoint: number, xPx: number, yPx: number, sizeW: number, sizeH: number,
	rectOffsetX: number, rectOffsetY: number, advancePx: number,
}
export type BmFontLineLayout = {
	ok: boolean, fontFace: string, lineHeightPx: number, lineWidthPx: number,
	quadCount: number, dummyGlyphCount: number, quads: { BmFontQuad }, digestFnv1a: number,
}
export type SlugBannerLayout = {
	ok: boolean, fontName: string, pixelHeight: number, glyphCount: number,
	totalAdvancePx: number, dummyGlyphCount: number, digestFnv1a: number,
}
export type GuestTickSnapshot = {
	frameIndex: number, dtSec: number, guestTickRva: number,
	guestFontLineHeight: number, textRendererBound: boolean, guestStreamFnv1a: number,
}
export type ParityBridgeConfig = {
	vfsMounted: boolean, worldConfig: TickOrch.WorldInitConfig,
	bmFontArial32: WavFnt.ParsedBmFont?, bmFontMono32: WavFnt.ParsedBmFont?,
	slugFont: SlugFont.ParsedSlugFont?, bannerPixelHeight: number?,
}
export type ParityFrameResult = {
	ok: boolean, errorCode: string, frameIndex: number, ticksExecuted: number, totalTicks: number,
	activeRealm: string, realmTransitionCount: number, guestFontLineHeightMatch: boolean,
	hudLineText: string, hudLayout: BmFontLineLayout, bannerLayout: SlugBannerLayout,
	dummyGlyphCount: number, tickDigestFnv1a: number, frameDigestFnv1a: number, cumulativeDigestFnv1a: number,
}
export type ParityBridgeState = {
	ok: boolean, errorCode: string, vfsMounted: boolean, orchestrator: TickOrch.OrchestratorState?,
	bmFontArial32: WavFnt.ParsedBmFont?, bmFontMono32: WavFnt.ParsedBmFont?, slugFont: SlugFont.ParsedSlugFont?,
	bannerPixelHeight: number, framesStepped: number, guestFontParityMatches: number,
	guestFontParityMismatches: number, totalHudQuadsEmitted: number, totalBannerGlyphsEmitted: number,
	dummyGlyphCount: number, lastHudLineText: string, cumulativeDigestFnv1a: number,
}

local FIXED_DT, MAX_FRAME_DT = 1 / 60, 0.25
local FNV_OFFSET, FNV_PRIME = 0x811C9DC5, 0x01000193
local scratchF32 = buffer.create(4)

local GuestTickParityBridge = {}
GuestTickParityBridge.FIXED_DT = FIXED_DT
GuestTickParityBridge.MAX_FRAME_DT = MAX_FRAME_DT
GuestTickParityBridge.RVA_GAMEAPP_TICK = 0x00CF6004
GuestTickParityBridge.RVA_FONT_GET_LINE_HEIGHT = 0x02A553AC
GuestTickParityBridge.CUSTOM_GPU_SHADERS_AVAILABLE = false
GuestTickParityBridge.CUSTOM_FMOD_DSP_AVAILABLE = false
GuestTickParityBridge.LOADSTRING_CALL_COUNT = 0

local function isFinite(v: number): boolean return v == v and v ~= math.huge and v ~= -math.huge end
local function fnvByte(h: number, b: number): number return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV_PRIME) end
local function fnvU32(h: number, v: number): number
	local x = bit32.band(v, 0xFFFFFFFF)
	return fnvByte(fnvByte(fnvByte(fnvByte(h, x), bit32.rshift(x, 8)), bit32.rshift(x, 16)), bit32.rshift(x, 24))
end
local function fnvF32(h: number, v: number): number
	buffer.writef32(scratchF32, 0, v)
	return fnvU32(h, buffer.readu32(scratchF32, 0))
end
local function fnvStr(h: number, s: string): number
	local c = h
	for i = 1, #s do c = fnvByte(c, string.byte(s, i)) end
	return c
end

local function emptyBmLayout(face: string): BmFontLineLayout
	return { ok = false, fontFace = face, lineHeightPx = 0, lineWidthPx = 0, quadCount = 0, dummyGlyphCount = 0, quads = {}, digestFnv1a = FNV_OFFSET }
end
local function emptySlugLayout(name: string, pxH: number): SlugBannerLayout
	return { ok = false, fontName = name, pixelHeight = pxH, glyphCount = 0, totalAdvancePx = 0, dummyGlyphCount = 0, digestFnv1a = FNV_OFFSET }
end

function GuestTickParityBridge.fromHostFrame(
	hostReport: SkyRuntimeHost.FrameStepReport,
	guestFontLineHeight: number,
	textRendererBound: boolean
): GuestTickSnapshot
	local st = hostReport.streams
	local h = fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(FNV_OFFSET, hostReport.frameIndex), st.vkStreamBytes), st.audStreamBytes), st.inpStreamBytes), st.netStreamBytes)
	return {
		frameIndex = hostReport.frameIndex, dtSec = hostReport.dtSeconds,
		guestTickRva = GuestTickParityBridge.RVA_GAMEAPP_TICK,
		guestFontLineHeight = guestFontLineHeight, textRendererBound = textRendererBound, guestStreamFnv1a = h,
	}
end

function GuestTickParityBridge.layoutBmFontQuads(
	bmFont: WavFnt.ParsedBmFont?, text: string, originXOpt: number?, originYOpt: number?
): BmFontLineLayout
	if bmFont == nil or #text == 0 then
		return emptyBmLayout(if bmFont ~= nil then bmFont.face else "")
	end
	local ox, oy = if originXOpt ~= nil then originXOpt else 0, if originYOpt ~= nil then originYOpt else 0
	local quads: { BmFontQuad } = {}
	local penX, prevCp = 0, -1
	local h = fnvU32(fnvStr(FNV_OFFSET, bmFont.face), bmFont.lineHeight)
	for i = 1, #text do
		local cp = string.byte(text, i)
		local kernRow = bmFont.kernings[prevCp]
		if kernRow ~= nil then
			local ka = kernRow[cp]
			if ka ~= nil then penX += ka end
		end
		local ch = bmFont.chars[cp]
		if ch ~= nil then
			if ch.width > 0 and ch.height > 0 then
				local q: BmFontQuad = {
					codepoint = cp, xPx = ox + penX + ch.xoffset, yPx = oy + ch.yoffset,
					sizeW = ch.width, sizeH = ch.height, rectOffsetX = ch.x, rectOffsetY = ch.y, advancePx = ch.xadvance,
				}
				table.insert(quads, q)
				h = fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(h, cp), q.xPx), q.yPx), q.sizeW), q.sizeH)
			end
			penX += ch.xadvance
		end
		prevCp = cp
	end
	local wMeas = WavFnt.measureTextWidth(bmFont, text)
	h = fnvU32(fnvU32(h, wMeas), #quads)
	return {
		ok = #quads > 0, fontFace = bmFont.face, lineHeightPx = bmFont.lineHeight,
		lineWidthPx = wMeas, quadCount = #quads, dummyGlyphCount = 0, quads = quads, digestFnv1a = h,
	}
end

function GuestTickParityBridge.layoutSlugBannerMetrics(
	slugFont: SlugFont.ParsedSlugFont?, textUtf8: string, pixelHeight: number
): SlugBannerLayout
	if slugFont == nil or #textUtf8 == 0 or not isFinite(pixelHeight) or pixelHeight <= 0 then
		return emptySlugLayout(if slugFont ~= nil then slugFont.name else "", pixelHeight)
	end
	local h = fnvU32(fnvStr(FNV_OFFSET, slugFont.name), math.floor(pixelHeight))
	local glyphCount, totalAdv = 0, 0.0
	for _, cp in utf8.codes(textUtf8) do
		local gIdx = SlugFont.lookupGlyphIndex(slugFont, cp)
		if gIdx ~= nil then
			local m = SlugFont.getGlyphMetrics(slugFont, gIdx)
			local advPx = m.advanceWidth * pixelHeight
			glyphCount += 1
			totalAdv += advPx
			h = fnvF32(fnvU32(fnvU32(h, cp), gIdx), advPx)
		end
	end
	h = fnvF32(fnvU32(h, glyphCount), totalAdv)
	return {
		ok = glyphCount > 0, fontName = slugFont.name, pixelHeight = pixelHeight,
		glyphCount = glyphCount, totalAdvancePx = totalAdv, dummyGlyphCount = 0, digestFnv1a = h,
	}
end

function GuestTickParityBridge.new(cfg: ParityBridgeConfig): ParityBridgeState
	local orch, orchErr = TickOrch.new(cfg.worldConfig)
	local ok = cfg.vfsMounted and orch ~= nil and cfg.bmFontArial32 ~= nil and cfg.slugFont ~= nil
	local err = if ok then ""
		elseif not cfg.vfsMounted then "ERR_VFS_NOT_MOUNTED"
		elseif orch == nil then (if orchErr ~= nil then orchErr else "ERR_WORLD_UNINITIALIZED")
		elseif cfg.bmFontArial32 == nil then "ERR_BMFONT_ARIAL32_UNMOUNTED"
		else "ERR_SLUGFONT_UNMOUNTED"
	local pxH = if cfg.bannerPixelHeight ~= nil and isFinite(cfg.bannerPixelHeight) and cfg.bannerPixelHeight > 0
		then cfg.bannerPixelHeight else 32
	local initDigest = FNV_OFFSET
	if cfg.bmFontArial32 ~= nil then initDigest = fnvU32(initDigest, cfg.bmFontArial32.digestFnv1a32) end
	if cfg.bmFontMono32 ~= nil then initDigest = fnvU32(initDigest, cfg.bmFontMono32.digestFnv1a32) end
	if cfg.slugFont ~= nil then initDigest = fnvU32(initDigest, cfg.slugFont.fontDigestFnv1a) end
	return {
		ok = ok, errorCode = err, vfsMounted = cfg.vfsMounted, orchestrator = orch,
		bmFontArial32 = cfg.bmFontArial32, bmFontMono32 = cfg.bmFontMono32, slugFont = cfg.slugFont,
		bannerPixelHeight = pxH, framesStepped = 0, guestFontParityMatches = 0,
		guestFontParityMismatches = 0, totalHudQuadsEmitted = 0, totalBannerGlyphsEmitted = 0,
		dummyGlyphCount = 0, lastHudLineText = "", cumulativeDigestFnv1a = initDigest,
	}
end

local function failFrame(st: ParityBridgeState, code: string, tickDig: number): ParityFrameResult
	local o = st.orchestrator
	return {
		ok = false, errorCode = code, frameIndex = st.framesStepped, ticksExecuted = 0,
		totalTicks = if o ~= nil then o.totalTicks else 0,
		activeRealm = if o ~= nil then o.activeRealm else "",
		realmTransitionCount = if o ~= nil then o.realmTransitionCount else 0,
		guestFontLineHeightMatch = false, hudLineText = "",
		hudLayout = emptyBmLayout(if st.bmFontArial32 ~= nil then st.bmFontArial32.face else ""),
		bannerLayout = emptySlugLayout(if st.slugFont ~= nil then st.slugFont.name else "", st.bannerPixelHeight),
		dummyGlyphCount = 0, tickDigestFnv1a = tickDig, frameDigestFnv1a = 0,
		cumulativeDigestFnv1a = st.cumulativeDigestFnv1a,
	}
end

function GuestTickParityBridge.stepFrame(
	state: ParityBridgeState, dtSec: number, input: TickOrch.InputSample, guestSnapOpt: GuestTickSnapshot?
): ParityFrameResult
	local orch, bm, sf = state.orchestrator, state.bmFontArial32, state.slugFont
	if not state.ok or not state.vfsMounted or orch == nil or bm == nil or sf == nil then
		return failFrame(state, if #state.errorCode > 0 then state.errorCode else "ERR_FAIL_CLOSED_UNMOUNTED", 0)
	end
	if not isFinite(dtSec) or dtSec < 0 then
		return failFrame(state, "ERR_INVALID_DT", 0)
	end
	local clampedDt = if dtSec > MAX_FRAME_DT then MAX_FRAME_DT else dtSec
	local tickRes = TickOrch.stepFrame(orch, clampedDt, input)
	if not tickRes.ok then
		return failFrame(state, tickRes.errorCode, tickRes.tickDigestFnv1a)
	end
	state.framesStepped += 1
	local lhMatch, gHash = true, 0
	if guestSnapOpt ~= nil then
		gHash = guestSnapOpt.guestStreamFnv1a
		local diff = guestSnapOpt.guestFontLineHeight - bm.lineHeight
		if diff < 0 then diff = -diff end
		lhMatch = guestSnapOpt.textRendererBound
			and guestSnapOpt.guestTickRva == GuestTickParityBridge.RVA_GAMEAPP_TICK
			and diff <= 1e-4
	end
	if lhMatch then state.guestFontParityMatches += 1 else state.guestFontParityMismatches += 1 end

	local hudText = string.format("%s T=%d Q=%d W=%d", tickRes.activeRealm, tickRes.totalTicks, tickRes.questsCompleted, tickRes.waxCollected)
	local hudLayout = GuestTickParityBridge.layoutBmFontQuads(bm, hudText, 12, 12)
	local bannerText = if SlugFont.lookupGlyphIndex(sf, 65) ~= nil then tickRes.activeRealm else "\u{2726}"
	local bannerLayout = GuestTickParityBridge.layoutSlugBannerMetrics(sf, bannerText, state.bannerPixelHeight)
	state.totalHudQuadsEmitted += hudLayout.quadCount
	state.totalBannerGlyphsEmitted += bannerLayout.glyphCount
	state.lastHudLineText = hudText

	local fh = fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(FNV_OFFSET, state.framesStepped), tickRes.tickDigestFnv1a), hudLayout.digestFnv1a), bannerLayout.digestFnv1a), gHash), if lhMatch then 1 else 0)
	state.cumulativeDigestFnv1a = fnvU32(state.cumulativeDigestFnv1a, fh)
	return {
		ok = true, errorCode = "", frameIndex = state.framesStepped, ticksExecuted = tickRes.ticksExecuted,
		totalTicks = tickRes.totalTicks, activeRealm = tickRes.activeRealm,
		realmTransitionCount = tickRes.realmTransitionCount, guestFontLineHeightMatch = lhMatch,
		hudLineText = hudText, hudLayout = hudLayout, bannerLayout = bannerLayout,
		dummyGlyphCount = 0, tickDigestFnv1a = tickRes.tickDigestFnv1a,
		frameDigestFnv1a = fh, cumulativeDigestFnv1a = state.cumulativeDigestFnv1a,
	}
end

function GuestTickParityBridge.serializeWitnessBuffer(state: ParityBridgeState): buffer
	local o = state.orchestrator
	local b = buffer.create(44)
	buffer.writeu32(b, 0, if state.ok then 1 else 0)
	buffer.writeu32(b, 4, state.framesStepped)
	buffer.writeu32(b, 8, if o ~= nil then o.totalTicks else 0)
	buffer.writeu32(b, 12, if o ~= nil then o.realmTransitionCount else 0)
	buffer.writeu32(b, 16, state.guestFontParityMatches)
	buffer.writeu32(b, 20, state.guestFontParityMismatches)
	buffer.writeu32(b, 24, state.totalHudQuadsEmitted)
	buffer.writeu32(b, 28, state.totalBannerGlyphsEmitted)
	buffer.writeu32(b, 32, state.dummyGlyphCount)
	buffer.writeu32(b, 36, if o ~= nil then o.cumulativeDigestFnv1a else 0)
	buffer.writeu32(b, 40, state.cumulativeDigestFnv1a)
	return b
end

return GuestTickParityBridge
