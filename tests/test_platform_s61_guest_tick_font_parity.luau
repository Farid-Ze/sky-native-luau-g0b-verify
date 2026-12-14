--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s61_guest_tick_font_parity.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE]
	Session 61 Phase 3 (`G-5`): Standalone (`3/3` CI & ARM64 silicon) + Live `.skyvfs` (`9/9`)
	verifier for `src/platform/guest_tick_parity_bridge.luau`.
	  - Part 1: Empty-VFS, unmounted font, & invalid-dt fail-closed proofs (`0` dummy glyphs,
	    `0` fabricated ticks) + `SkyRuntimeHost` -> `fromHostFrame` (`0x00CF6004`) snapshot check.
	  - Part 2: Standalone clean-room `64`-tick `CandleSpace -> Dawn -> CandleSpace` parity run
	    exercising `GuestTickParityBridge`, `SkyWorldTickOrchestrator`, `WavFntMusicRuntime`, and
	    `SlugFontRasterizer` (`custom_gpu_shaders_available = false`, `custom_fmod_dsp_available = false`).
	  - Part 3 (opt-in live `.skyvfs` injection, `nil` in Git): Real unmodified *Sky* `0.35.2`
	    `Arial32.fnt` (`lineHeight = 32`), `Consolas32.fnt`, `Special.slug`, `AllLevelList.lua`,
	    `HapticDefs.lua`, and `Persistent.lua` driving `64`-tick `CandleSpace -> Dawn -> CandleSpace`.
]]

local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local GuestParity = require("../src/platform/guest_tick_parity_bridge")
local PersistentLua = require("../src/platform/persistent_level_haptic_parser")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local SlugFont = require("../src/platform/slug_font_rasterizer")
local TickOrch = require("../src/platform/sky_world_tick_orchestrator")
local UopVm = require("../src/vm/aarch64_uop_vm")
local Vfs = require("../src/platform/vfs")
local WavFnt = require("../src/platform/wav_fnt_music_runtime")

local _ = UopVm -- kept for transient base64 live-pack injection
local LIVE_ASSET_PACK_BUF: buffer? = nil

local outParts: { string } = {}
local scratch4 = buffer.create(4)

local function emitBytes(s: string) table.insert(outParts, s) end
local function emitTag(t: string) table.insert(outParts, t .. "\n") end
local function emitU32(v: number)
	buffer.writeu32(scratch4, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(outParts, buffer.tostring(scratch4))
end
local function emitF32(v: number)
	buffer.writef32(scratch4, 0, if v == 0 then 0 else v)
	table.insert(outParts, buffer.tostring(scratch4))
end

local function buildWorldConfig(
	vfsMounted: boolean, csIdx: number, dawnIdx: number, csAssets: number, dawnAssets: number, bankHash: number
): TickOrch.WorldInitConfig
	return {
		vfsMounted = vfsMounted,
		initialRealm = "CandleSpace",
		realms = {
			CandleSpace = {
				realmName = "CandleSpace", levelIndex = csIdx, assetCount = csAssets,
				spawnPos = { x = 0, y = 1.5, z = 0 },
				cameraTrack = {
					{ timeSec = 0.0, pos = { x = 0, y = 4, z = -12 }, rot = { x = 0, y = 0, z = 0, w = 1 }, fovDeg = 60 },
					{ timeSec = 0.25, pos = { x = 4, y = 5.5, z = -8 }, rot = { x = 0, y = 0.25, z = 0, w = 0.9682458 }, fovDeg = 62 },
					{ timeSec = 0.5, pos = { x = 8, y = 6, z = 0 }, rot = { x = 0, y = 0.5, z = 0, w = 0.8660254 }, fovDeg = 64 },
					{ timeSec = 0.75, pos = { x = 0, y = 4, z = -12 }, rot = { x = 0, y = 0, z = 0, w = 1 }, fovDeg = 60 },
				},
				envDay = { fogColor = { r = 0.18, g = 0.24, b = 0.42 }, sunColor = { r = 1.0, g = 0.92, b = 0.78 }, ambientIntensity = 0.55, windSpeed = 2.0 },
				envDusk = { fogColor = { r = 0.10, g = 0.12, b = 0.28 }, sunColor = { r = 0.95, g = 0.65, b = 0.45 }, ambientIntensity = 0.35, windSpeed = 4.5 },
				audioBankGuidHash = bankHash,
			},
			Dawn = {
				realmName = "Dawn", levelIndex = dawnIdx, assetCount = dawnAssets,
				spawnPos = { x = 12, y = 2.0, z = -4 },
				cameraTrack = {
					{ timeSec = 0.0, pos = { x = 12, y = 8, z = -16 }, rot = { x = 0.05, y = 0.1, z = 0, w = 0.9937303 }, fovDeg = 65 },
					{ timeSec = 0.3, pos = { x = 22, y = 11, z = -6 }, rot = { x = 0.02, y = -0.2, z = 0, w = 0.9795917 }, fovDeg = 68 },
					{ timeSec = 0.6, pos = { x = 12, y = 8, z = -16 }, rot = { x = 0.05, y = 0.1, z = 0, w = 0.9937303 }, fovDeg = 65 },
				},
				envDay = { fogColor = { r = 0.85, g = 0.74, b = 0.58 }, sunColor = { r = 1.0, g = 0.88, b = 0.64 }, ambientIntensity = 0.72, windSpeed = 6.5 },
				envDusk = { fogColor = { r = 0.62, g = 0.48, b = 0.42 }, sunColor = { r = 0.92, g = 0.56, b = 0.38 }, ambientIntensity = 0.48, windSpeed = 10.5 },
				audioBankGuidHash = bit32.bxor(bankHash, 0x13579BDF),
			},
		},
		btNodes = {
			{ nodeId = 101, kind = "Selector", costTicks = 3, energyDelta = -1.5 },
			{ nodeId = 102, kind = "Sequence", costTicks = 4, energyDelta = -2.0 },
			{ nodeId = 103, kind = "Action", costTicks = 5, energyDelta = 3.5 },
			{ nodeId = 104, kind = "Condition", costTicks = 2, energyDelta = 0.5 },
		},
		quests = {
			{ questId = 1, realmName = "CandleSpace", targetPos = { x = 0.8, y = 1.5, z = 0.4 }, radius = 1.25, waxReward = 25 },
			{ questId = 2, realmName = "Dawn", targetPos = { x = 12.6, y = 2.0, z = -3.4 }, radius = 1.5, waxReward = 40 },
		},
		hazards = {
			{ hazardId = 11, kind = "Radiance", realmName = "CandleSpace", baseIntensity = 0.45, pulseRate = 0.75, damagePerSec = 0.0 },
			{ hazardId = 22, kind = "Storm", realmName = "Dawn", baseIntensity = 0.95, pulseRate = 1.25, damagePerSec = 1.5 },
		},
		placeables = {
			{ propId = 501, realmName = "CandleSpace", pos = { x = 1, y = 1.5, z = 1 }, maxScale = 1.25 },
			{ propId = 502, realmName = "Dawn", pos = { x = 14, y = 2.0, z = -2 }, maxScale = 1.5 },
		},
		haptics = {
			{ hapticId = 1, triggerKind = "portal", amplitude = 0.85, durationSec = 0.18 },
			{ hapticId = 2, triggerKind = "quest", amplitude = 0.68, durationSec = 0.12 },
		},
	}
end

-- Clean-room standalone unit test vector (NOT a Sky game asset; used only when LIVE_ASSET_PACK_BUF == nil)
local function buildCleanroomBmFont(): WavFnt.ParsedBmFont
	local lines: { string } = {
		'info face="UnitSans32" size=32 bold=0 italic=0 charset="" unicode=1 stretchH=100 smooth=1 aa=1 padding=0,0,0,0 spacing=1,1 outline=0',
		"common lineHeight=32 base=26 scaleW=256 scaleH=256 pages=1 packed=0",
		'page id=0 file="UnitSans32.png"',
		"chars count=95",
	}
	for cp = 32, 126 do
		local idx = cp - 32
		local gx, gy = (idx % 16) * 16, (idx // 16) * 24
		local gw = if cp == 32 then 0 else 12
		local gh = if cp == 32 then 0 else 20
		table.insert(lines, string.format(
			"char id=%d x=%d y=%d width=%d height=%d xoffset=1 yoffset=4 xadvance=%d page=0 chnl=15",
			cp, gx, gy, gw, gh, if cp == 32 then 8 else 14
		))
	end
	table.insert(lines, "kernings count=2")
	table.insert(lines, "kerning first=65 second=86 amount=-1")
	table.insert(lines, "kerning first=84 second=61 amount=-1")
	return WavFnt.parseBmFont(buffer.fromstring(table.concat(lines, "\n")))
end

-- Clean-room standalone minimal `.slug` v7.0 header/cmap/metrics unit vector (cH=0, bH=0 -> 1,504 B)
local function buildCleanroomSlugFont(): SlugFont.ParsedSlugFont
	local hdrBase = 0x50
	local p1Rel = 0x20 -- page table at 0x70 (2 bytes for page 0)
	local p2Rel = 0x30 -- cmap entries at 0x80 (256 * 4 = 1024 bytes -> 0x480)
	local gTabRel = 0x430 -- glyph table at 0x480 (2 glyphs * 128 = 256 bytes -> 0x580)
	local texOff = 0x580
	local b = buffer.create(texOff)
	buffer.writeu32(b, 0, 0x736C7567) -- 'guls'
	buffer.writeu32(b, 4, 0x00000700) -- v7.0
	buffer.writeu32(b, 8, 0x00746E66) -- 'fnt\0'
	buffer.writeu32(b, 0x20, 0x484C4634) -- '4LFH'
	buffer.writeu32(b, 0x24, 4096); buffer.writeu32(b, 0x28, 0); buffer.writeu32(b, 0x34, texOff)
	buffer.writeu32(b, 0x38, 0x31365532) -- '2U61'
	buffer.writeu32(b, 0x3C, 4096); buffer.writeu32(b, 0x40, 0); buffer.writeu32(b, 0x4C, texOff)
	buffer.writeu32(b, hdrBase + 0, 0); buffer.writeu32(b, hdrBase + 4, 0)
	buffer.writeu32(b, hdrBase + 8, 0); buffer.writeu32(b, hdrBase + 12, p1Rel); buffer.writeu32(b, hdrBase + 16, p2Rel)
	buffer.writeu32(b, hdrBase + 20, 2); buffer.writeu32(b, hdrBase + 24, gTabRel)
	buffer.writeu16(b, hdrBase + p1Rel, 0)
	for cp = 0, 255 do
		local gid = if cp >= 65 and cp <= 90 then 0 elseif cp >= 97 and cp <= 122 then 1 else 0xFFFFFFFF
		buffer.writeu32(b, hdrBase + p2Rel + cp * 4, gid)
	end
	buffer.writef32(b, hdrBase + gTabRel + 0x48, 0.625)
	buffer.writef32(b, hdrBase + gTabRel + 128 + 0x48, 0.5)
	return SlugFont.parseSlugFont(b, "UnitSlug")
end

local function run64TickParity(
	tagPrefix: string,
	worldCfg: TickOrch.WorldInitConfig,
	bmArial: WavFnt.ParsedBmFont,
	bmMono: WavFnt.ParsedBmFont?,
	sf: SlugFont.ParsedSlugFont,
	guestLineHeight: number
)
	emitTag(tagPrefix)
	local host = SkyRuntimeHost.new({
		platformConfig = { realtimeEpochSec = 1700000000, monoNsLo = 500000000, monoNsHi = 0, stepNs = 16666667, enableLayer6 = true },
	})
	local st = GuestParity.new({
		vfsMounted = true, worldConfig = worldCfg,
		bmFontArial32 = bmArial, bmFontMono32 = bmMono, slugFont = sf, bannerPixelHeight = 32,
	})
	assert(st.ok and #st.errorCode == 0 and st.dummyGlyphCount == 0)

	local lastRes: GuestParity.ParityFrameResult? = nil
	for step = 1, 64 do
		local hRep = SkyRuntimeHost.stepFrame(host, GuestParity.FIXED_DT)
		local snap = GuestParity.fromHostFrame(hRep, guestLineHeight, true)
		local inp: TickOrch.InputSample = {
			moveX = if step <= 12 then 0.8 elseif step >= 28 and step <= 38 then 0.6 else 0.15,
			moveZ = if step <= 12 then 0.4 elseif step >= 28 and step <= 38 then 0.5 else -0.1,
			yawDelta = if (step % 4) == 0 then 0.25 else -0.125,
			pitchDelta = if (step % 5) == 0 then 0.125 else 0,
			requestPortalRealm = if step == 26 then "Dawn" elseif step == 51 then "CandleSpace" else nil,
			placePropId = if step == 10 then 501 elseif step == 30 then 502 else nil,
			triggerAudioEventHash = if step == 5 or step == 32 or step == 58 then 0xCAFE0000 + step else nil,
		}
		local res = GuestParity.stepFrame(st, GuestParity.FIXED_DT, inp, snap)
		assert(res.ok and res.ticksExecuted == 1 and res.guestFontLineHeightMatch and res.dummyGlyphCount == 0)
		assert(res.hudLayout.ok and res.hudLayout.quadCount > 0 and res.bannerLayout.ok and res.bannerLayout.glyphCount > 0)
		lastRes = res
		if step == 1 or step == 25 or step == 26 or step == 50 or step == 51 or step == 64 then
			emitU32(res.totalTicks)
			emitU32(res.realmTransitionCount)
			emitU32(res.hudLayout.lineHeightPx)
			emitU32(res.hudLayout.lineWidthPx)
			emitU32(res.hudLayout.quadCount)
			emitU32(res.hudLayout.digestFnv1a)
			emitU32(res.bannerLayout.glyphCount)
			emitF32(res.bannerLayout.totalAdvancePx)
			emitU32(res.bannerLayout.digestFnv1a)
			emitU32(res.tickDigestFnv1a)
			emitU32(res.frameDigestFnv1a)
		end
	end
	assert(lastRes ~= nil and lastRes.activeRealm == "CandleSpace" and lastRes.realmTransitionCount == 2)
	assert(st.guestFontParityMatches == 64 and st.guestFontParityMismatches == 0 and st.dummyGlyphCount == 0)
	local wBuf = GuestParity.serializeWitnessBuffer(st)
	assert(buffer.len(wBuf) == 44)
	emitBytes(buffer.tostring(wBuf))
end

-- PART 1: Fail-Closed Empty-VFS, Unmounted Font, & Invalid-DT Proofs
emitTag("PART1_S61_PARITY_FAIL_CLOSED")
assert(GuestParity.CUSTOM_GPU_SHADERS_AVAILABLE == false)
assert(GuestParity.CUSTOM_FMOD_DSP_AVAILABLE == false)
assert(GuestParity.LOADSTRING_CALL_COUNT == 0)
assert(GuestParity.RVA_GAMEAPP_TICK == 0x00CF6004 and GuestParity.RVA_FONT_GET_LINE_HEIGHT == 0x02A553AC)

local emptyCfg = buildWorldConfig(false, 1, 2, 0, 0, 0)
local stNoVfs = GuestParity.new({ vfsMounted = false, worldConfig = emptyCfg })
assert(not stNoVfs.ok and stNoVfs.errorCode == "ERR_VFS_NOT_MOUNTED")
local fNoVfs = GuestParity.stepFrame(stNoVfs, GuestParity.FIXED_DT, { moveX = 0, moveZ = 0, yawDelta = 0, pitchDelta = 0 }, nil)
assert(not fNoVfs.ok and fNoVfs.ticksExecuted == 0 and fNoVfs.dummyGlyphCount == 0 and fNoVfs.hudLayout.quadCount == 0)

local stNoFont = GuestParity.new({ vfsMounted = true, worldConfig = buildWorldConfig(true, 1, 2, 1, 1, 1) })
assert(not stNoFont.ok and stNoFont.errorCode == "ERR_BMFONT_ARIAL32_UNMOUNTED")
local nilBm = GuestParity.layoutBmFontQuads(nil, "CandleSpace")
local nilSlug = GuestParity.layoutSlugBannerMetrics(nil, "CandleSpace", 32)
assert(not nilBm.ok and nilBm.quadCount == 0 and nilBm.dummyGlyphCount == 0)
assert(not nilSlug.ok and nilSlug.glyphCount == 0 and nilSlug.dummyGlyphCount == 0)

local host0 = SkyRuntimeHost.new({
	platformConfig = { realtimeEpochSec = 1700000000, monoNsLo = 500000000, monoNsHi = 0, stepNs = 16666667, enableLayer6 = true },
})
local rep0 = SkyRuntimeHost.stepFrame(host0, GuestParity.FIXED_DT)
local snap0 = GuestParity.fromHostFrame(rep0, 32.0, true)
assert(
	snap0.guestTickRva == 0x00CF6004
		and rep0.streams.meshesCreated == 0
		and rep0.streams.imagesCreated == 0
		and rep0.streams.audioPlayersCreated == 0
		and rep0.streams.netHttpEmitted == 0
)
emitU32(if fNoVfs.ok then 1 else 0)
emitU32(fNoVfs.ticksExecuted)
emitU32(fNoVfs.dummyGlyphCount)
emitU32(nilBm.quadCount)
emitU32(nilSlug.glyphCount)
emitU32(snap0.guestTickRva)
emitU32(snap0.guestStreamFnv1a)

-- PART 2: Standalone Clean-Room 64-Tick CandleSpace -> Dawn -> CandleSpace Parity
local crBm = buildCleanroomBmFont()
local crSlug = buildCleanroomSlugFont()
run64TickParity("PART2_S61_STANDALONE_64TICK_PARITY", buildWorldConfig(true, 1, 2, 3, 3, 0x2646091F), crBm, crBm, crSlug, 32.0)

-- PART 3: Live Unmodified Sky 0.35.2 `.skyvfs` 64-Tick Guest-Tick & Typography Parity
if LIVE_ASSET_PACK_BUF ~= nil then
	emitU32(1)
	local vfs = Vfs.new()
	local mounted = AssetVfsLoader.parseAndMountPack(vfs, LIVE_ASSET_PACK_BUF)
	assert(mounted.entryCount == 6)
	local function reqFile(p: string): buffer
		local rec = vfs.files[p]
		assert(rec ~= nil, "Missing live entry: " .. p)
		return rec.data
	end
	local allLevels = PersistentLua.parseAllLevelListLua(buffer.tostring(reqFile("Data/Scripts/Bin/AllLevelList.lua")))
	local hapDefs = PersistentLua.parseHapticDefsLua(buffer.tostring(reqFile("Data/Resources/HapticDefs.lua")))
	local persDefs = PersistentLua.parsePersistentLua(buffer.tostring(reqFile("Data/Resources/Persistent.lua")))
	local bmArial = WavFnt.parseBmFont(reqFile("Data/Fonts/Bin/Arial32.fnt"))
	local bmMono = WavFnt.parseBmFont(reqFile("Data/Fonts/Bin/Consolas32.fnt"))
	local sfSpecial = SlugFont.parseSlugFont(reqFile("Data/Fonts/Bin/Special.slug"), "Special")

	local csIdx, dawnIdx = 0, 0
	for i = 1, #allLevels.levels do
		if allLevels.levels[i] == "CandleSpace" then csIdx = i end
		if allLevels.levels[i] == "Dawn" then dawnIdx = i end
	end
	assert(csIdx > 0 and dawnIdx > 0 and bmArial.lineHeight == 32 and bmArial.charCount == 95 and bmMono.charCount == 95)
	emitTag("PART3_S61_LIVE_SKYVFS_64TICK_FONT_PARITY")
	emitU32(bmArial.lineHeight); emitU32(bmArial.charCount); emitU32(bmArial.kerningCount); emitU32(bmArial.digestFnv1a32)
	emitU32(bmMono.lineHeight); emitU32(bmMono.charCount); emitU32(bmMono.digestFnv1a32)
	emitU32(sfSpecial.glyphCount); emitU32(sfSpecial.fontDigestFnv1a)
	local liveCfg = buildWorldConfig(true, csIdx, dawnIdx, persDefs.resourceCount, allLevels.count, hapDefs.digestFnv1a32)
	run64TickParity("PART3_S61_LIVE_SIM_RUN", liveCfg, bmArial, bmMono, sfSpecial, 32.0)
else
	emitU32(0)
end

emitBytes("S61_GUEST_TICK_FONT_PARITY_OK")
return buffer.fromstring(table.concat(outParts))
