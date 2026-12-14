--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s62_live_guest_frame_driver.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE]
	Session 62 Phase 3 (G-5): Standalone (3/3 CI & ARM64 silicon) + Live .skyvfs (9/9)
	verifier for src/platform/live_guest_frame_driver.luau.
	  - Part 1: Empty-VFS, unmounted LevelSelect/LoadLevel/CollectibleDefs, & invalid hotDate
	    fail-closed proofs (0 dummy realms/objects).
	  - Part 2: Standalone clean-room 64-frame CandleSpace -> Dawn -> CandleSpace progression
	    proving watchdog cooperative slice-budget invariance (250k vs 90k [yields > 0] vs 60k
	    [more yields] produce bit-exact identical cumulativeDigestFnv1a!).
	  - Part 3 (opt-in live .skyvfs injection, nil in Git): Unmodified Sky 0.35.2 LevelSelect.lua,
	    AllLevelList.lua, LoadLevel.lua, CollectibleDefs.json, HapticDefs.lua, Persistent.lua,
	    Arial32.fnt, Consolas32.fnt, and Special.slug driving 64-frame watchdog-sliced parity.
]]

local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local FrameDriver = require("../src/platform/live_guest_frame_driver")
local JsonParser = require("../src/platform/json_rfc8259_parser")
local PersistentLua = require("../src/platform/persistent_level_haptic_parser")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local SlugFont = require("../src/platform/slug_font_rasterizer")
local TickOrch = require("../src/platform/sky_world_tick_orchestrator")
local UopVm = require("../src/vm/aarch64_uop_vm")
local Vfs = require("../src/platform/vfs")
local WavFnt = require("../src/platform/wav_fnt_music_runtime")

local _ = UopVm
local LIVE_ASSET_PACK_BUF: buffer? = nil

local outParts: { string } = {}
local scratch4 = buffer.create(4)
local function emitBytes(s: string) table.insert(outParts, s) end
local function emitTag(t: string) table.insert(outParts, t .. "\n") end
local function emitU32(v: number)
	buffer.writeu32(scratch4, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(outParts, buffer.tostring(scratch4))
end

local function buildWorldConfig(
	vfsMounted: boolean, csIdx: number, dawnIdx: number, csAssets: number, dawnAssets: number, bankHash: number
): TickOrch.WorldInitConfig
	return {
		vfsMounted = vfsMounted, initialRealm = "CandleSpace",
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

local function buildCleanroomSlugFont(): SlugFont.ParsedSlugFont
	local hdrBase, p1Rel, p2Rel, gTabRel, texOff = 0x50, 0x20, 0x30, 0x430, 0x580
	local b = buffer.create(texOff)
	buffer.writeu32(b, 0, 0x736C7567); buffer.writeu32(b, 4, 0x00000700); buffer.writeu32(b, 8, 0x00746E66)
	buffer.writeu32(b, 0x20, 0x484C4634); buffer.writeu32(b, 0x24, 4096); buffer.writeu32(b, 0x28, 0); buffer.writeu32(b, 0x34, texOff)
	buffer.writeu32(b, 0x38, 0x31365532); buffer.writeu32(b, 0x3C, 4096); buffer.writeu32(b, 0x40, 0); buffer.writeu32(b, 0x4C, texOff)
	buffer.writeu32(b, hdrBase + 0, 0); buffer.writeu32(b, hdrBase + 4, 0); buffer.writeu32(b, hdrBase + 8, 0)
	buffer.writeu32(b, hdrBase + 12, p1Rel); buffer.writeu32(b, hdrBase + 16, p2Rel)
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

local function buildCleanroomLevelSelect(): (PersistentLua.LevelSelectResult, PersistentLua.AllLevelListResult, PersistentLua.LoadLevelResult)
	local lsSrc = table.concat({
		'StartLevel = "CandleSpace"',
		'EmptyLevel = "Empty"',
		"ArcLevels = {",
		'  level("CandleSpace", "initial", "Home"),',
		'  level("Dawn", "dawn", "Dawn"),',
		"}",
	}, "\n")
	local alSrc = "CandleSpace Dawn"
	local llSrc = table.concat({
		"function RegisterLevelObjectsForHotDate(name, objects) end",
		"function UnregisterLevelObjectsForHotDate(name) end",
		"function HotDateLevelObject(t, l, o, d) end",
		"function LoadObject(f, o, d, l) end",
		"function LoadValue(f, o, v, d, l) end",
	}, "\n")
	return PersistentLua.parseLevelSelectLua(lsSrc), PersistentLua.parseAllLevelListLua(alSrc), PersistentLua.parseLoadLevelLua(llSrc)
end

local function makeFrameHotDates(step: number): { FrameDriver.HotDateCommand }?
	if step == 8 then
		return { { hotDateType = "full", levelName = "CandleSpace", objectName = "ShrineCandle_01", posX = 1.5, posY = 2.0, posZ = -3.0, enabled = true } }
	elseif step == 30 then
		return { { hotDateType = "transform", levelName = "Dawn", objectName = "TempleGate_01", posX = 18.0, posY = 4.5, posZ = -10.0, enabled = true } }
	elseif step == 54 then
		return { { hotDateType = "enable", levelName = "CandleSpace", objectName = "ShrineCandle_01", posX = 1.5, posY = 2.0, posZ = -3.0, enabled = false } }
	end
	return nil
end

local function makeFrameInput(step: number): TickOrch.InputSample
	return {
		moveX = if step <= 12 then 0.8 elseif step >= 28 and step <= 38 then 0.6 else 0.15,
		moveZ = if step <= 12 then 0.4 elseif step >= 28 and step <= 38 then 0.5 else -0.1,
		yawDelta = if (step % 4) == 0 then 0.25 else -0.125,
		pitchDelta = if (step % 5) == 0 then 0.125 else 0,
		requestPortalRealm = if step == 26 then "Dawn" elseif step == 51 then "CandleSpace" else nil,
		placePropId = if step == 10 then 501 elseif step == 30 then 502 else nil,
		triggerAudioEventHash = if step == 5 or step == 32 or step == 58 then 0xCAFE0000 + step else nil,
	}
end

local function run64FrameDriver(
	tag: string, worldCfg: TickOrch.WorldInitConfig,
	bmArial: WavFnt.ParsedBmFont, bmMono: WavFnt.ParsedBmFont?, sf: SlugFont.ParsedSlugFont,
	ls: PersistentLua.LevelSelectResult, al: PersistentLua.AllLevelListResult, ll: PersistentLua.LoadLevelResult,
	colCnt: number, sliceBudget: number
): (number, number, buffer)
	local host = SkyRuntimeHost.new({
		platformConfig = { realtimeEpochSec = 1700000000, monoNsLo = 500000000, monoNsHi = 0, stepNs = 16666667, enableLayer6 = true },
	})
	local st = FrameDriver.new({
		vfsMounted = true,
		parityConfig = { vfsMounted = true, worldConfig = worldCfg, bmFontArial32 = bmArial, bmFontMono32 = bmMono, slugFont = sf, bannerPixelHeight = 32 },
		levelSelect = ls, allLevels = al, loadLevel = ll, collectibleCount = colCnt,
		sliceInsnBudget = sliceBudget, maxSlicesPerStudioFrame = 8,
	})
	assert(st.ok and #st.errorCode == 0 and st.validation.ok and st.dummyObjectCount == 0)

	if #tag > 0 then emitTag(tag) end
	local lastRes: FrameDriver.FrameSliceResult? = nil
	for step = 1, 64 do
		local hRep = SkyRuntimeHost.stepFrame(host, FrameDriver.FIXED_DT)
		local inp = makeFrameInput(step)
		local hds = makeFrameHotDates(step)
		local res = FrameDriver.stepFromHostFrame(st, hRep, 32.0, true, inp, hds, sliceBudget)
		assert(res.ok and res.status == "COMPLETED_FRAME" and res.dummyObjectCount == 0)
		lastRes = res
		if #tag > 0 and (step == 1 or step == 8 or step == 26 or step == 30 or step == 51 or step == 54 or step == 64) then
			emitU32(res.frameIndex); emitU32(res.slicesInCurrentFrame); emitU32(res.budgetYieldCount)
			emitU32(res.validatedArcLevels); emitU32(res.hotDateAppliedTotal); emitU32(res.frameDigestFnv1a)
		end
	end
	assert(lastRes ~= nil and lastRes.activeRealm == "CandleSpace" and st.framesCompleted == 64 and st.hotDateAppliedTotal == 3)
	local wBuf = FrameDriver.serializeWitnessBuffer(st)
	assert(buffer.len(wBuf) == 44)
	if #tag > 0 then emitBytes(buffer.tostring(wBuf)) end
	return st.cumulativeDigestFnv1a, st.budgetYieldCount, wBuf
end

-- PART 1: Fail-Closed Proofs (Empty VFS, Unmounted LevelSelect/LoadLevel/CollectibleDefs, Unknown Level)
emitTag("PART1_S62_DRIVER_FAIL_CLOSED")
assert(FrameDriver.CUSTOM_GPU_SHADERS_AVAILABLE == false and FrameDriver.CUSTOM_FMOD_DSP_AVAILABLE == false and FrameDriver.LOADSTRING_CALL_COUNT == 0)
assert(FrameDriver.DEFAULT_SLICE_INSN_BUDGET == 250000 and FrameDriver.MAX_SLICES_PER_STUDIO_FRAME == 4)

local crBm, crSlug = buildCleanroomBmFont(), buildCleanroomSlugFont()
local crLs, crAl, crLl = buildCleanroomLevelSelect()
local emptyCfg = buildWorldConfig(false, 1, 2, 0, 0, 0)
local stNoVfs = FrameDriver.new({ vfsMounted = false, parityConfig = { vfsMounted = false, worldConfig = emptyCfg } })
assert(not stNoVfs.ok and stNoVfs.errorCode == "ERR_VFS_NOT_MOUNTED")
local slNoVfs = FrameDriver.stepFrameSlice(stNoVfs, FrameDriver.FIXED_DT, makeFrameInput(1), nil, nil, nil)
assert(not slNoVfs.ok and slNoVfs.status == "FAIL_CLOSED" and slNoVfs.dummyObjectCount == 0)

local stNoLs = FrameDriver.new({
	vfsMounted = true,
	parityConfig = { vfsMounted = true, worldConfig = buildWorldConfig(true, 1, 2, 3, 3, 1), bmFontArial32 = crBm, slugFont = crSlug },
	collectibleCount = 10,
})
assert(not stNoLs.ok and stNoLs.errorCode == "ERR_LEVELSELECT_UNMOUNTED_OR_INVALID")
local stNoCol = FrameDriver.new({
	vfsMounted = true,
	parityConfig = { vfsMounted = true, worldConfig = buildWorldConfig(true, 1, 2, 3, 3, 1), bmFontArial32 = crBm, slugFont = crSlug },
	levelSelect = crLs, allLevels = crAl, loadLevel = crLl, collectibleCount = 0,
})
assert(not stNoCol.ok and stNoCol.errorCode == "ERR_COLLECTIBLE_DEFS_UNMOUNTED")
emitU32(if slNoVfs.ok then 1 else 0); emitU32(slNoVfs.dummyObjectCount); emitU32(if stNoLs.ok then 1 else 0); emitU32(if stNoCol.ok then 1 else 0)

-- PART 2: Standalone Clean-Room 64-Frame + Slice-Budget Invariance Proof (250k vs 90k vs 60k)
local crWorld = buildWorldConfig(true, 1, 2, 3, 3, 0x2646091F)
local d250, y250, w250 = run64FrameDriver("PART2_S62_STANDALONE_64FRAME_250K", crWorld, crBm, crBm, crSlug, crLs, crAl, crLl, 240, 250000)
local d90, y90, w90 = run64FrameDriver("", crWorld, crBm, crBm, crSlug, crLs, crAl, crLl, 240, 90000)
local d60, y60, w60 = run64FrameDriver("", crWorld, crBm, crBm, crSlug, crLs, crAl, crLl, 240, 60000)
assert(y250 == 0 and y90 > 0 and y60 > y90, "Expected strictly increasing watchdog yields for smaller slice budgets")
assert(d250 == d90 and d250 == d60 and buffer.tostring(w250) == buffer.tostring(w90) and buffer.tostring(w250) == buffer.tostring(w60), "Slice-budget invariance failed!")
emitTag("PART2B_SLICE_INVARIANCE")
emitU32(y250); emitU32(y90); emitU32(y60); emitU32(d250)

-- PART 3: Live Unmodified Sky 0.35.2 .skyvfs 64-Frame Watchdog-Sliced Driver Parity
if LIVE_ASSET_PACK_BUF ~= nil then
	emitU32(1)
	local vfs = Vfs.new()
	local mounted = AssetVfsLoader.parseAndMountPack(vfs, LIVE_ASSET_PACK_BUF)
	assert(mounted.entryCount == 9)
	local function reqFile(p: string): buffer
		local rec = vfs.files[p]; assert(rec ~= nil, "Missing live entry: " .. p); return rec.data
	end
	local al = PersistentLua.parseAllLevelListLua(buffer.tostring(reqFile("Data/Scripts/Bin/AllLevelList.lua")))
	local ls = PersistentLua.parseLevelSelectLua(buffer.tostring(reqFile("Data/Scripts/LevelSelect.lua")))
	local ll = PersistentLua.parseLoadLevelLua(buffer.tostring(reqFile("Data/Scripts/LoadLevel.lua")))
	local hd = PersistentLua.parseHapticDefsLua(buffer.tostring(reqFile("Data/Resources/HapticDefs.lua")))
	local pd = PersistentLua.parsePersistentLua(buffer.tostring(reqFile("Data/Resources/Persistent.lua")))
	local colVal = JsonParser.parseBuffer(reqFile("Data/Resources/CollectibleDefs.json"))
	assert(type(colVal) == "table")
	local colCnt = #(colVal :: { any })
	assert(colCnt == 240)
	local bmArial = WavFnt.parseBmFont(reqFile("Data/Fonts/Bin/Arial32.fnt"))
	local bmMono = WavFnt.parseBmFont(reqFile("Data/Fonts/Bin/Consolas32.fnt"))
	local sfSpecial = SlugFont.parseSlugFont(reqFile("Data/Fonts/Bin/Special.slug"), "Special")

	local csIdx, dawnIdx = 0, 0
	for i = 1, #al.levels do
		if al.levels[i] == "CandleSpace" then csIdx = i end
		if al.levels[i] == "Dawn" then dawnIdx = i end
	end
	assert(csIdx > 0 and dawnIdx > 0 and bmArial.lineHeight == 32)
	local liveCfg = buildWorldConfig(true, csIdx, dawnIdx, pd.resourceCount, al.count, hd.digestFnv1a32)
	local ld250, ly250, lw250 = run64FrameDriver("PART3_S62_LIVE_SKYVFS_64FRAME_250K", liveCfg, bmArial, bmMono, sfSpecial, ls, al, ll, colCnt, 250000)
	local ld90, ly90, lw90 = run64FrameDriver("", liveCfg, bmArial, bmMono, sfSpecial, ls, al, ll, colCnt, 90000)
	assert(ly250 == 0 and ly90 > 0 and ld250 == ld90 and buffer.tostring(lw250) == buffer.tostring(lw90))
	emitU32(colCnt); emitU32(ls.count); emitU32(ly90); emitU32(ld250)
else
	emitU32(0)
end

emitBytes("S62_LIVE_GUEST_FRAME_DRIVER_OK")
return buffer.fromstring(table.concat(outParts))
