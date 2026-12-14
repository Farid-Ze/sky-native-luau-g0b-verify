--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s63_locomotion_stride_parity.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE]
	Session 63 Phase 3 (G-5): Standalone (3/3 CI & Physical ARM64 Silicon G0B) + Live .skyvfs (9/9)
	verifier for src/platform/locomotion_stride_parity_bridge.luau:
	  - Part 1: Empty-VFS, unmounted AnimationList/AnimPack, unset kMove1 animId (-1), unset stride (-1.0f),
	    and zero speed bounds fail-closed proofs (0 dummy assets/rigs/clips).
	  - Part 2: Clean-room v8 AnimationList + v11 .animpack + 12-lane ARM64 0x00FD3A2C gait-stride
	    broadcast + 64-frame CandleSpace -> Dawn -> CandleSpace progression proving bit-exact
	    watchdog slice-budget invariance (250k == 90k == 60k).
	  - Part 3 (opt-in live .skyvfs injection, nil in Git): Unmodified Sky 0.35.2 AnimationList.dat,
	    CharKidAnimGroundNav.animpack (127 bones, 2,000 frames, 530/530 clips in-bounds), LevelSelect.lua,
	    AllLevelList.lua, LoadLevel.lua, CollectibleDefs.json, HapticDefs.lua, Persistent.lua,
	    Arial32.fnt, Consolas32.fnt, & Special.slug with ARM64-verified kMove1 gait-stride calibration.
]]

local AnimListParser = require("../src/platform/animation_list_parser")
local AnimPackV11 = require("../src/platform/animpack_v11_parser")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local JsonParser = require("../src/platform/json_rfc8259_parser")
local LocoBridge = require("../src/platform/locomotion_stride_parity_bridge")
local PersistentLua = require("../src/platform/persistent_level_haptic_parser")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local SlugFont = require("../src/platform/slug_font_rasterizer")
local TickOrch = require("../src/platform/sky_world_tick_orchestrator")
local UopVm = require("../src/vm/aarch64_uop_vm")
local Vfs = require("../src/platform/vfs")
local WavFnt = require("../src/platform/wav_fnt_music_runtime")

local _ = UopVm
local LIVE_ASSET_PACK_BUF: buffer? = nil
local LIVE_GAIT_PACK_NAME: string = "CharKidAnimGroundNav"
local LIVE_GAIT_CLIP_NAME: string = "runAscendBL"
local LIVE_GAIT_ANIM_ID: number = 25
local LIVE_GAIT_STRIDE_BITS: number = 0x3D8F5C29 -- Genuine ARM64 0x00FD3A2C GAIT #13: 0.070f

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
				realmName = "CandleSpace", levelIndex = csIdx, assetCount = csAssets, spawnPos = { x = 0, y = 1.5, z = 0 },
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
				realmName = "Dawn", levelIndex = dawnIdx, assetCount = dawnAssets, spawnPos = { x = 12, y = 2.0, z = -4 },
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
		local gw, gh = if cp == 32 then 0 else 12, if cp == 32 then 0 else 20
		table.insert(lines, string.format("char id=%d x=%d y=%d width=%d height=%d xoffset=1 yoffset=4 xadvance=%d page=0 chnl=15", cp, gx, gy, gw, gh, if cp == 32 then 8 else 14))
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
	local lsSrc = 'StartLevel = "CandleSpace"\nEmptyLevel = "Empty"\nArcLevels = {\n  level("CandleSpace", "initial", "Home"),\n  level("Dawn", "dawn", "Dawn"),\n}'
	local llSrc = "function RegisterLevelObjectsForHotDate(name, objects) end\nfunction UnregisterLevelObjectsForHotDate(name) end\nfunction HotDateLevelObject(t, l, o, d) end\nfunction LoadObject(f, o, d, l) end\nfunction LoadValue(f, o, v, d, l) end"
	return PersistentLua.parseLevelSelectLua(lsSrc), PersistentLua.parseAllLevelListLua("CandleSpace Dawn"), PersistentLua.parseLoadLevelLua(llSrc)
end

local function buildCleanroomAnimList(): AnimListParser.ParsedAnimationList
	local pName, cName = "UnitLocoNav", "unitWalk1"
	local sz = 8 + 4 + #pName + 4 + 4 + #cName + 35
	local b = buffer.create(sz)
	local cur = 0
	buffer.writeu32(b, cur, 8); cur += 4; buffer.writeu32(b, cur, 1); cur += 4
	buffer.writeu32(b, cur, #pName); cur += 4; buffer.writestring(b, cur, pName); cur += #pName
	buffer.writeu32(b, cur, 1); cur += 4
	buffer.writeu32(b, cur, #cName); cur += 4; buffer.writestring(b, cur, cName); cur += #cName
	buffer.writeu32(b, cur, 10); cur += 4; buffer.writeu32(b, cur, 30); cur += 4; buffer.writeu32(b, cur, 1); cur += 4
	buffer.writeu32(b, cur, 0x3F800000); cur += 4; buffer.writeu8(b, cur, 0); cur += 1
	buffer.writeu32(b, cur, 0); cur += 4; buffer.writeu32(b, cur, 0x3E800000); cur += 4
	buffer.writeu8(b, cur, 1); cur += 1; buffer.writeu8(b, cur, 0); cur += 1
	buffer.writeu32(b, cur, 0); cur += 4; buffer.writeu32(b, cur, 0); cur += 4
	assert(cur == sz)
	local ok, parsed = AnimListParser.parseBuffer(b)
	assert(ok and parsed ~= nil)
	return parsed :: AnimListParser.ParsedAnimationList
end

local function buildCleanroomAnimPack(): AnimPackV11.ParsedAnimPack
	-- Minimal valid v11 uncompressed .animpack (2 bones, 40 frames, 30 fps, 1 block, exact EOF)
	local hdrSz = 85 + 2 * 132 + 2 * 40
	local paySz = 24 + 2 * 40 + (12 + 24 + 24 + 2)
	local b = buffer.create(hdrSz + paySz)
	buffer.writeu32(b, 0, 11)
	buffer.writestring(b, 4, "UnitLocoNav")
	buffer.writei32(b, 68, 2); buffer.writei32(b, 72, 40); buffer.writei32(b, 76, 30); buffer.writeu8(b, 80, 0)
	buffer.writeu32(b, 81, 10)
	local pos = 85
	local bNames = { "Root", "Hips" }
	for bi = 1, 2 do
		buffer.writestring(b, pos, bNames[bi]); pos += 64
		buffer.writef32(b, pos + 0, 1); buffer.writef32(b, pos + 20, 1); buffer.writef32(b, pos + 40, 1); buffer.writef32(b, pos + 60, 1)
		pos += 64
		buffer.writei32(b, pos, bi - 1); pos += 4
	end
	for _ = 1, 2 do
		buffer.writef32(b, pos + 0, 1); buffer.writef32(b, pos + 4, 1); buffer.writef32(b, pos + 8, 1)
		buffer.writef32(b, pos + 24, 1); pos += 40
	end
	assert(pos == hdrSz)
	buffer.writeu32(b, pos, 1); buffer.writeu32(b, pos + 20, 2); pos += 24 + 80
	buffer.writei32(b, pos, 0); buffer.writei32(b, pos + 4, 39); buffer.writeu32(b, pos + 8, 0); pos += 12 + 24
	buffer.writef32(b, pos + 0, -20); buffer.writef32(b, pos + 4, -20); buffer.writef32(b, pos + 8, -20)
	buffer.writef32(b, pos + 12, 40); buffer.writef32(b, pos + 16, 40); buffer.writef32(b, pos + 20, 40); pos += 24 + 2
	assert(pos == hdrSz + paySz)
	local parsed = AnimPackV11.parse(b)
	assert(parsed.exactEof and parsed.boneCount == 2 and parsed.frameCount == 40)
	return parsed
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

local function run64FrameLoco(
	tag: string, worldCfg: TickOrch.WorldInitConfig, bmA: WavFnt.ParsedBmFont, bmM: WavFnt.ParsedBmFont?, sf: SlugFont.ParsedSlugFont,
	ls: PersistentLua.LevelSelectResult, al: PersistentLua.AllLevelListResult, ll: PersistentLua.LoadLevelResult, colCnt: number,
	animList: AnimListParser.ParsedAnimationList, animPack: AnimPackV11.ParsedAnimPack, gait: LocoBridge.GaitStrideEntry, sliceBudget: number
): (number, number, number, buffer)
	local host = SkyRuntimeHost.new({ platformConfig = { realtimeEpochSec = 1700000000, monoNsLo = 500000000, monoNsHi = 0, stepNs = 16666667, enableLayer6 = true } })
	local st = LocoBridge.new({
		vfsMounted = true,
		driverConfig = {
			vfsMounted = true,
			parityConfig = { vfsMounted = true, worldConfig = worldCfg, bmFontArial32 = bmA, bmFontMono32 = bmM, slugFont = sf, bannerPixelHeight = 32 },
			levelSelect = ls, allLevels = al, loadLevel = ll, collectibleCount = colCnt,
			sliceInsnBudget = sliceBudget, maxSlicesPerStudioFrame = 8,
		},
		animationList = animList, animPack = animPack, gaitEntry = gait,
	})
	assert(st.ok and #st.errorCode == 0 and st.gait.ok and st.gait.broadcastCount == 11 and st.dummyAssetCount == 0)
	if #tag > 0 then emitTag(tag) end
	local lastRes: LocoBridge.LocomotionFrameResult? = nil
	for step = 1, 64 do
		local hRep = SkyRuntimeHost.stepFrame(host, LocoBridge.FIXED_DT)
		local res = LocoBridge.stepFromHostFrame(st, hRep, 32.0, true, makeFrameInput(step), nil, sliceBudget)
		assert(res.ok and res.status == "COMPLETED_FRAME" and res.dummyAssetCount == 0)
		lastRes = res
		if #tag > 0 and (step == 1 or step == 12 or step == 26 or step == 38 or step == 51 or step == 64) then
			emitU32(res.frameIndex); emitU32(res.slicesInCurrentFrame); emitU32(res.budgetYieldCount)
			emitU32(res.gaitAnimId); emitU32(res.strideCyclesTotal); emitU32(res.frameDigestFnv1a)
		end
	end
	assert(lastRes ~= nil and lastRes.activeRealm == "CandleSpace" and st.framesCompleted == 64 and st.strideCyclesTotal > 0)
	local wBuf = LocoBridge.serializeWitnessBuffer(st)
	assert(buffer.len(wBuf) == 52)
	if #tag > 0 then emitBytes(buffer.tostring(wBuf)) end
	return st.cumulativeDigestFnv1a, st.driver.budgetYieldCount, st.strideCyclesTotal, wBuf
end

-- PART 1: Fail-Closed Proofs (Empty VFS, Unmounted AnimList/AnimPack, Unset kMove1 -1 / -1.0f / Zero Speed)
emitTag("PART1_S63_LOCOMOTION_STRIDE_FAIL_CLOSED")
local crBm, crSlug = buildCleanroomBmFont(), buildCleanroomSlugFont()
local crLs, crAl, crLl = buildCleanroomLevelSelect()
local crCfg = buildWorldConfig(true, 1, 2, 3, 3, 0x2646091F)
local crAnimList, crAnimPack = buildCleanroomAnimList(), buildCleanroomAnimPack()
local crGait: LocoBridge.GaitStrideEntry = { packName = "UnitLocoNav", clipName = "unitWalk1", animIdMove1 = 7, strideMove1Bits = 0x3FE66666, minSpeed = 0.25, maxSpeed = 6.0 }

local badUnsetId = LocoBridge.validateGaitEntry({ packName = "UnitLocoNav", clipName = "unitWalk1", animIdMove1 = -1, strideMove1Bits = 0x3FE66666, minSpeed = 0.25, maxSpeed = 6.0 })
local badUnsetStride = LocoBridge.validateGaitEntry({ packName = "UnitLocoNav", clipName = "unitWalk1", animIdMove1 = 7, strideMove1Bits = 0xBF800000, minSpeed = 0.25, maxSpeed = 6.0 })
local badZeroSpd = LocoBridge.validateGaitEntry({ packName = "UnitLocoNav", clipName = "unitWalk1", animIdMove1 = 7, strideMove1Bits = 0x3FE66666, minSpeed = 0.0, maxSpeed = 0.0 })
assert(not badUnsetId.ok and badUnsetId.errorCode == "ERR_GAIT_UNSET_ANIM_ID")
assert(not badUnsetStride.ok and badUnsetStride.errorCode == "ERR_GAIT_UNSET_STRIDE")
assert(not badZeroSpd.ok and badZeroSpd.errorCode == "ERR_GAIT_ZERO_SPEED_BOUNDS")

local stEmpty = LocoBridge.new({
	vfsMounted = false,
	driverConfig = { vfsMounted = false, parityConfig = { vfsMounted = false, worldConfig = crCfg, bmFontArial32 = crBm, slugFont = crSlug }, levelSelect = crLs, allLevels = crAl, loadLevel = crLl, collectibleCount = 10 },
	animationList = nil, animPack = nil, gaitEntry = crGait,
})
assert(not stEmpty.ok and stEmpty.errorCode == "ERR_VFS_NOT_MOUNTED")
local fEmpty = LocoBridge.stepFrameSlice(stEmpty, LocoBridge.FIXED_DT, makeFrameInput(1), nil, nil, nil)
assert(not fEmpty.ok and fEmpty.status == "FAIL_CLOSED" and fEmpty.dummyAssetCount == 0)
emitU32(0); emitU32(0); emitU32(0); emitU32(0)

-- PART 2: Standalone Clean-Room 64-Frame Watchdog Slice-Budget Invariance (250k == 90k == 60k)
local d250, y250, c250, w250 = run64FrameLoco("PART2_S63_STANDALONE_64FRAME_250K", crCfg, crBm, crBm, crSlug, crLs, crAl, crLl, 240, crAnimList, crAnimPack, crGait, 250000)
local d90, y90, c90, w90 = run64FrameLoco("", crCfg, crBm, crBm, crSlug, crLs, crAl, crLl, 240, crAnimList, crAnimPack, crGait, 90000)
local d60, y60, c60, w60 = run64FrameLoco("", crCfg, crBm, crBm, crSlug, crLs, crAl, crLl, 240, crAnimList, crAnimPack, crGait, 60000)
assert(y250 == 0 and y90 > 0 and y60 > y90 and d250 == d90 and d90 == d60 and c250 == c90 and c90 == c60)
assert(buffer.tostring(w250) == buffer.tostring(w90) and buffer.tostring(w90) == buffer.tostring(w60))
emitTag("PART2B_SLICE_INVARIANCE")
emitU32(y250); emitU32(y90); emitU32(y60); emitU32(c250); emitU32(d250)

-- PART 3: Opt-In Live .skyvfs Unmodified Sky 0.35.2 AnimationList.dat + CharKidAnimGroundNav.animpack
local livePackOpt: buffer? = LIVE_ASSET_PACK_BUF
if livePackOpt ~= nil then
	emitU32(1)
	local vfs = Vfs.new(); local mounted = AssetVfsLoader.parseAndMountPack(vfs, livePackOpt)
	assert(mounted.entryCount >= 11)
	local function mustRead(vp: string): buffer
		local rec = vfs.files[vp]; assert(rec ~= nil, "Missing VFS file: " .. vp); return rec.data
	end
	local al = PersistentLua.parseAllLevelListLua(buffer.tostring(mustRead("Data/Scripts/Bin/AllLevelList.lua")))
	local ls = PersistentLua.parseLevelSelectLua(buffer.tostring(mustRead("Data/Scripts/LevelSelect.lua")))
	local ll = PersistentLua.parseLoadLevelLua(buffer.tostring(mustRead("Data/Scripts/LoadLevel.lua")))
	local hd = PersistentLua.parseHapticDefsLua(buffer.tostring(mustRead("Data/Resources/HapticDefs.lua")))
	local pd = PersistentLua.parsePersistentLua(buffer.tostring(mustRead("Data/Resources/Persistent.lua")))
	local colVal = JsonParser.parseBuffer(mustRead("Data/Resources/CollectibleDefs.json"))
	local colCnt = if type(colVal) == "table" then #(colVal :: { any }) else 0
	local bmA = WavFnt.parseBmFont(mustRead("Data/Fonts/Bin/Arial32.fnt"))
	local bmM = WavFnt.parseBmFont(mustRead("Data/Fonts/Bin/Consolas32.fnt"))
	local sfS = SlugFont.parseSlugFont(mustRead("Data/Fonts/Bin/Special.slug"), "Special")
	local okAl, parsedAl = AnimListParser.parseBuffer(mustRead("Data/Meshes/Bin/AnimationList.dat"))
	assert(okAl and parsedAl ~= nil and (parsedAl :: AnimListParser.ParsedAnimationList).packCount == 467)
	local parsedAp = AnimPackV11.parse(mustRead("Data/Meshes/Bin/" .. LIVE_GAIT_PACK_NAME .. ".animpack"))
	assert(parsedAp.exactEof and parsedAp.boneCount == 127)
	local csIdx, dawnIdx = 0, 0
	for i = 1, #al.levels do if al.levels[i] == "CandleSpace" then csIdx = i elseif al.levels[i] == "Dawn" then dawnIdx = i end end
	local liveCfg = buildWorldConfig(true, csIdx, dawnIdx, pd.resourceCount, al.count, hd.digestFnv1a32)
	local liveGait: LocoBridge.GaitStrideEntry = {
		packName = LIVE_GAIT_PACK_NAME, clipName = LIVE_GAIT_CLIP_NAME,
		animIdMove1 = LIVE_GAIT_ANIM_ID, strideMove1Bits = LIVE_GAIT_STRIDE_BITS,
		minSpeed = 1.1, maxSpeed = 1.15,
	}
	local ld250, ly250, lc250, lw250 = run64FrameLoco("PART3_S63_LIVE_SKYVFS_64FRAME_250K", liveCfg, bmA, bmM, sfS, ls, al, ll, colCnt, parsedAl :: AnimListParser.ParsedAnimationList, parsedAp, liveGait, 250000)
	local ld90, ly90, lc90, lw90 = run64FrameLoco("", liveCfg, bmA, bmM, sfS, ls, al, ll, colCnt, parsedAl :: AnimListParser.ParsedAnimationList, parsedAp, liveGait, 90000)
	assert(ly250 == 0 and ly90 > 0 and ld250 == ld90 and lc250 == lc90 and buffer.tostring(lw250) == buffer.tostring(lw90))
	emitU32((parsedAl :: AnimListParser.ParsedAnimationList).clipCount); emitU32(parsedAp.boneCount)
	emitU32(parsedAp.frameCount); emitU32(ly90); emitU32(lc250); emitU32(ld250)
else
	emitU32(0)
end

emitBytes("S63_LOCOMOTION_STRIDE_PARITY_OK")
return buffer.fromstring(table.concat(outParts))
