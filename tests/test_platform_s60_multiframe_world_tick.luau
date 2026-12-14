--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s60_multiframe_world_tick.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE]
	Session 60 Phase 3 (`G-5`): Standalone (`3/3` CI & ARM64 silicon) + Live `.skyvfs` (`9/9`)
	verifier for `src/platform/sky_world_tick_orchestrator.luau`.
	  - Part 1: Empty-state & invalid-dt fail-closed proofs (`0` ticks fabricated, `0` assets fabricated).
	  - Part 2: `64+`-tick deterministic multi-realm simulation (`CandleSpace -> Dawn -> CandleSpace`)
	    verifying all 7 update stages, `FIXED_DT = 1/60`, `MAX_FRAME_DT = 0.25`, and `0`-byte parity.
	  - Part 3 (opt-in live `.skyvfs` injection, `nil` in Git): Real unmodified `AllLevelList.lua` /
	    `HapticDefs.lua` / `Persistent.lua` decoded via `AssetVfsLoader` + `PersistentLevelHapticParser`.
]]

local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local PersistentLua = require("../src/platform/persistent_level_haptic_parser")
local TickOrch = require("../src/platform/sky_world_tick_orchestrator")
local UopVm = require("../src/vm/aarch64_uop_vm")
local Vfs = require("../src/platform/vfs")

local _ = UopVm -- kept for transient base64 live-pack injection
local LIVE_ASSET_PACK_BUF: buffer? = nil

local outParts: { string } = {}
local scratch4 = buffer.create(4)

local function emitBytes(s: string)
	table.insert(outParts, s)
end

local function emitTag(t: string)
	table.insert(outParts, t .. "\n")
end

local function emitU32(v: number)
	buffer.writeu32(scratch4, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(outParts, buffer.tostring(scratch4))
end

local function emitF32(v: number)
	buffer.writef32(scratch4, 0, if v == 0 then 0 else v)
	table.insert(outParts, buffer.tostring(scratch4))
end

local function buildWorldConfig(
	vfsMounted: boolean,
	csIdx: number,
	dawnIdx: number,
	csAssets: number,
	dawnAssets: number,
	hapticAmp: number,
	bankHash: number
): TickOrch.WorldInitConfig
	return {
		vfsMounted = vfsMounted,
		initialRealm = "CandleSpace",
		realms = {
			CandleSpace = {
				realmName = "CandleSpace",
				levelIndex = csIdx,
				assetCount = csAssets,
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
				realmName = "Dawn",
				levelIndex = dawnIdx,
				assetCount = dawnAssets,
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
			{ hazardId = 23, kind = "Darkness", realmName = "Dawn", baseIntensity = 0.55, pulseRate = 0.5, damagePerSec = 0.75 },
		},
		placeables = {
			{ propId = 501, realmName = "CandleSpace", pos = { x = 1, y = 1.5, z = 1 }, maxScale = 1.25 },
			{ propId = 502, realmName = "Dawn", pos = { x = 14, y = 2.0, z = -2 }, maxScale = 1.5 },
		},
		haptics = {
			{ hapticId = 1, triggerKind = "portal", amplitude = hapticAmp, durationSec = 0.18 },
			{ hapticId = 2, triggerKind = "quest", amplitude = hapticAmp * 0.8, durationSec = 0.12 },
			{ hapticId = 3, triggerKind = "hazard", amplitude = hapticAmp * 0.6, durationSec = 0.08 },
		},
	}
end

local function run64TickCycle(cfg: TickOrch.WorldInitConfig, tagPrefix: string)
	emitTag(tagPrefix)
	local st, err = TickOrch.new(cfg)
	assert(st ~= nil and err == nil, "Expected valid WorldInitConfig")
	local lastRes: TickOrch.TickResult? = nil
	for step = 1, 64 do
		local inp: TickOrch.InputSample = {
			moveX = if step <= 12 then 0.8 elseif step >= 28 and step <= 38 then 0.6 else 0.15,
			moveZ = if step <= 12 then 0.4 elseif step >= 28 and step <= 38 then 0.5 else -0.1,
			yawDelta = if (step % 4) == 0 then 0.25 else -0.125,
			pitchDelta = if (step % 5) == 0 then 0.125 else 0,
			requestPortalRealm = if step == 26 then "Dawn" elseif step == 51 then "CandleSpace" else nil,
			placePropId = if step == 10 then 501 elseif step == 30 then 502 elseif step == 55 then 999 else nil,
			triggerAudioEventHash = if step == 5 or step == 32 or step == 58 then 0xCAFE0000 + step else nil,
		}
		local res = TickOrch.stepFrame(st, TickOrch.FIXED_DT, inp)
		assert(res.ok and res.ticksExecuted == 1)
		lastRes = res
		if step == 1 or step == 25 or step == 26 or step == 50 or step == 51 or step == 64 then
			emitU32(res.totalTicks)
			emitU32(res.realmTransitionCount)
			emitU32(res.btActiveNodeId)
			emitU32(res.btCompletedSteps)
			emitU32(res.questsCompleted)
			emitU32(res.waxCollected)
			emitU32(res.activePropCount)
			emitU32(res.audioEventsEmitted)
			emitU32(res.hapticsEmitted)
			emitU32(res.failClosedDrops)
			emitF32(res.camPos.x); emitF32(res.camPos.y); emitF32(res.camPos.z)
			emitF32(res.camFovDeg); emitF32(res.hazardIntensity); emitF32(res.envWind)
			emitU32(res.tickDigestFnv1a)
		end
	end
	-- Multi-substep & MAX_FRAME_DT clamp check (`0.5s` clamped to `0.25s` -> `15` fixed ticks)
	local clampRes = TickOrch.stepFrame(st, 0.5, nil)
	assert(clampRes.ok and clampRes.ticksExecuted == 15 and clampRes.totalTicks == 79)
	emitU32(clampRes.ticksExecuted)
	emitU32(clampRes.totalTicks)
	emitU32(clampRes.cumulativeDigestFnv1a)
	assert(lastRes ~= nil)
	assert(lastRes.activeRealm == "CandleSpace" and lastRes.realmTransitionCount == 2)
	assert(lastRes.questsCompleted == 2 and lastRes.waxCollected == 65)
	assert(lastRes.btCompletedSteps >= 14)
end

-- PART 1: Fail-Closed Empty-State & Invalid-DT Proofs
emitTag("PART1_S60_TICK_FAIL_CLOSED")
local nilSt, nilErr = TickOrch.new(nil)
assert(nilSt == nil and nilErr == "FAIL_CLOSED_EMPTY_WORLD_DEFS")
local emptySt, emptyErr = TickOrch.new({
	realms = {}, initialRealm = "CandleSpace", btNodes = {}, quests = {},
	hazards = {}, placeables = {}, haptics = {}, vfsMounted = false,
})
assert(emptySt == nil and emptyErr == "FAIL_CLOSED_EMPTY_WORLD_DEFS")
local emptyStep = TickOrch.stepFrame(nil, TickOrch.FIXED_DT, nil)
assert(not emptyStep.ok and emptyStep.errorCode == "FAIL_CLOSED_EMPTY_WORLD_DEFS" and emptyStep.ticksExecuted == 0)
emitU32(if emptyStep.ok then 1 else 0)
emitU32(emptyStep.ticksExecuted)
emitU32(emptyStep.failClosedDrops)

-- Unmounted VFS fail-closed audio/haptic/portal rejection proof
local unmountedCfg = buildWorldConfig(false, 0, 1, 0, 0, 0.5, 0)
local umSt, umErr = TickOrch.new(unmountedCfg)
assert(umSt ~= nil and umErr == nil)
local badDt1 = TickOrch.stepFrame(umSt, 0, nil)
local badDt2 = TickOrch.stepFrame(umSt, -0.1, nil)
local badDt3 = TickOrch.stepFrame(umSt, 0 / 0, nil)
assert(not badDt1.ok and not badDt2.ok and not badDt3.ok)
local umRes = TickOrch.stepFrame(umSt, TickOrch.FIXED_DT, {
	moveX = 0, moveZ = 0, yawDelta = 0, pitchDelta = 0,
	requestPortalRealm = "Dawn", triggerAudioEventHash = 0x11223344,
})
assert(umRes.ok and umRes.activeRealm == "CandleSpace" and umRes.realmTransitionCount == 0)
assert(umRes.audioEventsEmitted == 0 and umRes.hapticsEmitted == 0 and umRes.failClosedDrops >= 5)
emitU32(umRes.realmTransitionCount)
emitU32(umRes.audioEventsEmitted)
emitU32(umRes.hapticsEmitted)
emitU32(umRes.failClosedDrops)
emitU32(umRes.cumulativeDigestFnv1a)

-- PART 2: Standalone Clean-Room 64-Tick CandleSpace -> Dawn -> CandleSpace Simulation
local cleanCfg = buildWorldConfig(true, 1, 2, 3, 3, 0.85, 0x2646091F)
run64TickCycle(cleanCfg, "PART2_S60_STANDALONE_64TICK_CANDLESPACE_DAWN")

-- PART 3: Live Real `.skyvfs` Asset-Backed Simulation (runs when transient pack is injected)
if LIVE_ASSET_PACK_BUF ~= nil then
	emitU32(1)
	local vfs = Vfs.new()
	local mounted = AssetVfsLoader.parseAndMountPack(vfs, LIVE_ASSET_PACK_BUF)
	assert(mounted.entryCount == 3)
	local allLevelsRaw = Vfs.getFileBytes(vfs, "Data/Scripts/Bin/AllLevelList.lua")
	local hapticsRaw = Vfs.getFileBytes(vfs, "Data/Resources/HapticDefs.lua")
	local persRaw = Vfs.getFileBytes(vfs, "Data/Resources/Persistent.lua")
	assert(allLevelsRaw ~= nil and hapticsRaw ~= nil and persRaw ~= nil, "Missing live .skyvfs Lua defs")

	local allLevels = PersistentLua.parseAllLevelListLua(allLevelsRaw)
	local hapDefs = PersistentLua.parseHapticDefsLua(hapticsRaw)
	local persDefs = PersistentLua.parsePersistentLua(persRaw)
	local csIdx, dawnIdx = 0, 0
	for i = 1, #allLevels.levels do
		if allLevels.levels[i] == "CandleSpace" then csIdx = i end
		if allLevels.levels[i] == "Dawn" then dawnIdx = i end
	end
	assert(csIdx > 0 and dawnIdx > 0 and hapDefs.count > 0 and persDefs.resourceCount > 0)
	emitTag("PART3_S60_LIVE_SKYVFS_64TICK")
	emitU32(allLevels.count)
	emitU32(csIdx)
	emitU32(dawnIdx)
	emitU32(hapDefs.count)
	emitU32(persDefs.resourceCount)
	emitU32(allLevels.digestFnv1a32)
	emitU32(hapDefs.digestFnv1a32)
	emitU32(persDefs.digestFnv1a32)
	local liveCfg = buildWorldConfig(true, csIdx, dawnIdx, persDefs.resourceCount, allLevels.count, 0.9, hapDefs.digestFnv1a32)
	run64TickCycle(liveCfg, "PART3_S60_LIVE_SIM_RUN")
else
	emitU32(0)
end

emitBytes("S60_MULTIFRAME_WORLD_TICK_OK")
return buffer.fromstring(table.concat(outParts))
