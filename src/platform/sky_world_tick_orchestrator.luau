--!strict
--!native
--!optimize 2

--[[
	src/platform/sky_world_tick_orchestrator.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 60 Phase 3 (`G-5`): Pure-Luau Unified Multi-Frame `Game::Update(dt)` Tick Orchestrator.
	Fixed-timestep accumulator (`FIXED_DT = 1/60`, `MAX_FRAME_DT = 0.25`) composing cleanly alongside
	`src/platform/sky_runtime_host.luau` (`GameApp::Tick` `0x00CF6004` / `stepFrame`), executing a
	deterministic 7-stage pipeline across `CandleSpace -> Dawn -> CandleSpace` with ZERO Roblox globals,
	ZERO `math.lerp`/`vector.lerp`/host trig/`task.*`/`os.clock`/`loadstring`, and `0` fabricated assets.
]]

export type Vec3 = { x: number, y: number, z: number }
export type Quat = { x: number, y: number, z: number, w: number }
export type Rgb3 = { r: number, g: number, b: number }
export type CameraKeyframe = { timeSec: number, pos: Vec3, rot: Quat, fovDeg: number }
export type BtNodeDef = { nodeId: number, kind: string, costTicks: number, energyDelta: number }
export type QuestDef = { questId: number, realmName: string, targetPos: Vec3, radius: number, waxReward: number }
export type HazardDef = { hazardId: number, kind: string, realmName: string, baseIntensity: number, pulseRate: number, damagePerSec: number }
export type EnvGradeDef = { fogColor: Rgb3, sunColor: Rgb3, ambientIntensity: number, windSpeed: number }
export type PlaceableDef = { propId: number, realmName: string, pos: Vec3, maxScale: number }
export type HapticDef = { hapticId: number, triggerKind: string, amplitude: number, durationSec: number }

export type RealmWorldDef = {
	realmName: string, levelIndex: number, assetCount: number, spawnPos: Vec3,
	cameraTrack: { CameraKeyframe }, envDay: EnvGradeDef, envDusk: EnvGradeDef, audioBankGuidHash: number,
}

export type WorldInitConfig = {
	realms: { [string]: RealmWorldDef }, initialRealm: string, btNodes: { BtNodeDef },
	quests: { QuestDef }, hazards: { HazardDef }, placeables: { PlaceableDef },
	haptics: { HapticDef }, vfsMounted: boolean,
}

export type InputSample = {
	moveX: number, moveZ: number, yawDelta: number, pitchDelta: number,
	requestPortalRealm: string?, placePropId: number?, triggerAudioEventHash: number?,
}

export type TickResult = {
	ok: boolean, errorCode: string, ticksExecuted: number, totalTicks: number, activeRealm: string,
	realmTransitionCount: number, camPos: Vec3, camRot: Quat, camFovDeg: number, btActiveNodeId: number,
	btCompletedSteps: number, questsCompleted: number, waxCollected: number, hazardIntensity: number,
	envFog: Rgb3, envWind: number, activePropCount: number, audioEventsEmitted: number,
	hapticsEmitted: number, failClosedDrops: number, tickDigestFnv1a: number, cumulativeDigestFnv1a: number,
}

export type OrchestratorState = {
	initialized: boolean, vfsMounted: boolean, realms: { [string]: RealmWorldDef }, realmCount: number,
	activeRealm: string, realmTransitionCount: number, accumulatorSec: number, totalTicks: number,
	realmLocalTicks: number, simTimeSec: number, playerPos: Vec3, camPos: Vec3, camRot: Quat,
	camFovDeg: number, btNodes: { BtNodeDef }, btCursor: number, btNodeTicks: number,
	btCompletedSteps: number, btEnergy: number, quests: { QuestDef }, questDone: { [number]: boolean },
	questsCompleted: number, waxCollected: number, hazards: { HazardDef }, hazardIntensity: number,
	envFog: Rgb3, envWind: number, placeables: { PlaceableDef }, activeProps: { number },
	haptics: { HapticDef }, audioEventsEmitted: number, hapticsEmitted: number, failClosedDrops: number,
	cumulativeDigestFnv1a: number,
}

local FIXED_DT = 1 / 60
local MAX_FRAME_DT = 0.25
local MAX_SUBSTEPS_PER_FRAME = 15
local FNV_OFFSET = 0x811C9DC5
local FNV_PRIME = 0x01000193
local scratchF32 = buffer.create(4)

local function isFinite(v: number): boolean
	return v == v and v ~= math.huge and v ~= -math.huge
end

local function clamp(v: number, lo: number, hi: number): number
	return if v < lo then lo elseif v > hi then hi else v
end

local function lerpScalar(a: number, b: number, t: number): number
	return a + (b - a) * t
end

local function fnvByte(h: number, b: number): number
	local x = bit32.bxor(h, bit32.band(b, 0xFF))
	local lo = bit32.band(x, 0xFFFF) * FNV_PRIME
	local hi = bit32.band(bit32.rshift(x, 16) * FNV_PRIME, 0xFFFF)
	return bit32.band(lo + bit32.lshift(hi, 16), 0xFFFFFFFF)
end

local function fnvU32(h: number, v: number): number
	local x = bit32.band(v, 0xFFFFFFFF)
	h = fnvByte(h, x)
	h = fnvByte(h, bit32.rshift(x, 8))
	h = fnvByte(h, bit32.rshift(x, 16))
	return fnvByte(h, bit32.rshift(x, 24))
end

local function fnvF32(h: number, v: number): number
	local clean = if isFinite(v) then v else 0
	if clean == 0 then clean = 0 end
	buffer.writef32(scratchF32, 0, clean)
	return fnvU32(h, buffer.readu32(scratchF32, 0))
end

local function fnvStr(h: number, s: string): number
	for i = 1, #s do
		h = fnvByte(h, string.byte(s, i))
	end
	return h
end

local function catmullRom1D(p0: number, p1: number, p2: number, p3: number, t: number): number
	local t2 = t * t
	local t3 = t2 * t
	return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
end

-- Pure algebraic Newton-Raphson square root (zero host math.sqrt; converges to f64 ULP for unit-quat norm^2)
local function sqrtNewton(x: number): number
	if x <= 0 then return 0 end
	local g = if x > 1 then x * 0.5 else 1.0
	for _ = 1, 8 do
		g = 0.5 * (g + x / g)
	end
	return g
end

local function nlerpQuat(a: Quat, b: Quat, t: number): Quat
	local dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
	local bx, by, bz, bw = b.x, b.y, b.z, b.w
	if dot < 0 then bx, by, bz, bw = -bx, -by, -bz, -bw end
	local rx, ry, rz, rw = lerpScalar(a.x, bx, t), lerpScalar(a.y, by, t), lerpScalar(a.z, bz, t), lerpScalar(a.w, bw, t)
	local len = sqrtNewton(rx * rx + ry * ry + rz * rz + rw * rw)
	if len <= 1e-12 then return { x = 0, y = 0, z = 0, w = 1 } end
	local inv = 1 / len
	return { x = rx * inv, y = ry * inv, z = rz * inv, w = rw * inv }
end

local function sampleCameraTrack(track: { CameraKeyframe }, tSec: number): (Vec3, Quat, number)
	local n = #track
	if n == 0 then return { x = 0, y = 0, z = 0 }, { x = 0, y = 0, z = 0, w = 1 }, 60 end
	if n == 1 then
		local k = track[1]
		return { x = k.pos.x, y = k.pos.y, z = k.pos.z }, k.rot, k.fovDeg
	end
	local span = track[n].timeSec - track[1].timeSec
	local localT = if span > 1e-6 then track[1].timeSec + (tSec % span) else track[1].timeSec
	local seg = 1
	for i = 1, n - 1 do
		if localT >= track[i].timeSec and localT <= track[i + 1].timeSec then seg = i; break end
	end
	local k0, k1 = track[if seg > 1 then seg - 1 else 1], track[seg]
	local k2, k3 = track[seg + 1], track[if seg + 2 <= n then seg + 2 else n]
	local dtSeg = k2.timeSec - k1.timeSec
	local u = if dtSeg > 1e-6 then clamp((localT - k1.timeSec) / dtSeg, 0, 1) else 0
	return {
		x = catmullRom1D(k0.pos.x, k1.pos.x, k2.pos.x, k3.pos.x, u),
		y = catmullRom1D(k0.pos.y, k1.pos.y, k2.pos.y, k3.pos.y, u),
		z = catmullRom1D(k0.pos.z, k1.pos.z, k2.pos.z, k3.pos.z, u),
	}, nlerpQuat(k1.rot, k2.rot, u), lerpScalar(k1.fovDeg, k2.fovDeg, u)
end

local function triangleWave01(phase: number): number
	local frac = phase - math.floor(phase)
	return if frac < 0.5 then frac * 2 else (1 - frac) * 2
end

local SkyWorldTickOrchestrator = {}
SkyWorldTickOrchestrator.FIXED_DT = FIXED_DT
SkyWorldTickOrchestrator.MAX_FRAME_DT = MAX_FRAME_DT

function SkyWorldTickOrchestrator.new(cfg: WorldInitConfig?): (OrchestratorState?, string?)
	if cfg == nil then return nil, "FAIL_CLOSED_EMPTY_WORLD_DEFS" end
	local realmCount = 0
	for _ in pairs(cfg.realms) do realmCount += 1 end
	if realmCount == 0 or cfg.realms[cfg.initialRealm] == nil then
		return nil, "FAIL_CLOSED_EMPTY_WORLD_DEFS"
	end
	local r0 = cfg.realms[cfg.initialRealm]
	local cPos, cRot, cFov = sampleCameraTrack(r0.cameraTrack, 0)
	local st: OrchestratorState = {
		initialized = true, vfsMounted = cfg.vfsMounted, realms = cfg.realms, realmCount = realmCount,
		activeRealm = cfg.initialRealm, realmTransitionCount = 0, accumulatorSec = 0, totalTicks = 0,
		realmLocalTicks = 0, simTimeSec = 0,
		playerPos = { x = r0.spawnPos.x, y = r0.spawnPos.y, z = r0.spawnPos.z },
		camPos = cPos, camRot = cRot, camFovDeg = cFov,
		btNodes = cfg.btNodes, btCursor = if #cfg.btNodes > 0 then 1 else 0, btNodeTicks = 0,
		btCompletedSteps = 0, btEnergy = 100, quests = cfg.quests, questDone = {},
		questsCompleted = 0, waxCollected = 0, hazards = cfg.hazards, hazardIntensity = 0,
		envFog = { r = r0.envDay.fogColor.r, g = r0.envDay.fogColor.g, b = r0.envDay.fogColor.b },
		envWind = r0.envDay.windSpeed, placeables = cfg.placeables, activeProps = {},
		haptics = cfg.haptics, audioEventsEmitted = 0, hapticsEmitted = 0, failClosedDrops = 0,
		cumulativeDigestFnv1a = FNV_OFFSET,
	}
	return st, nil
end

local function stepOneFixedTick(st: OrchestratorState, inp: InputSample?): number
	st.totalTicks += 1; st.realmLocalTicks += 1; st.simTimeSec = st.totalTicks * FIXED_DT
	-- Stage 1: Input & portal trigger sampling
	local mx = if inp ~= nil and isFinite(inp.moveX) then clamp(inp.moveX, -1, 1) else 0
	local mz = if inp ~= nil and isFinite(inp.moveZ) then clamp(inp.moveZ, -1, 1) else 0
	local yawD = if inp ~= nil and isFinite(inp.yawDelta) then clamp(inp.yawDelta, -4, 4) else 0
	local pitchD = if inp ~= nil and isFinite(inp.pitchDelta) then clamp(inp.pitchDelta, -4, 4) else 0
	local reqPortal = if inp ~= nil then inp.requestPortalRealm else nil
	local reqProp = if inp ~= nil then inp.placePropId else nil
	local reqAudio = if inp ~= nil then inp.triggerAudioEventHash else nil

	-- Stage 6a: Portal transition state machine (`LevelSelect` / `LoadLevel`)
	local switchedThisTick = false
	if reqPortal ~= nil and reqPortal ~= st.activeRealm then
		local nextRealm = st.realms[reqPortal]
		if nextRealm ~= nil and (st.vfsMounted or nextRealm.assetCount > 0) then
			st.activeRealm = reqPortal; st.realmTransitionCount += 1; st.realmLocalTicks = 0
			st.playerPos = { x = nextRealm.spawnPos.x, y = nextRealm.spawnPos.y, z = nextRealm.spawnPos.z }
			table.clear(st.activeProps); switchedThisTick = true
		else
			st.failClosedDrops += 1
		end
	end
	local realm = st.realms[st.activeRealm]

	-- Stage 2: Camera keyframe Catmull-Rom / NLERP quaternion & free-fly kinematics
	st.playerPos.x += mx * 6.0 * FIXED_DT; st.playerPos.z += mz * 6.0 * FIXED_DT
	local tLocal = st.realmLocalTicks * FIXED_DT
	local bPos, bRot, bFov = sampleCameraTrack(realm.cameraTrack, tLocal)
	st.camPos = { x = bPos.x + st.playerPos.x * 0.25 + yawD * 0.05, y = bPos.y + pitchD * 0.05, z = bPos.z + st.playerPos.z * 0.25 }
	st.camRot = bRot; st.camFovDeg = clamp(bFov + (mx * mx + mz * mz) * 1.5, 30, 110)

	-- Stage 3: NPC BehaviorTree stepping
	local activeNodeId = 0
	if #st.btNodes > 0 then
		if st.btCursor < 1 or st.btCursor > #st.btNodes then st.btCursor = 1 end
		local node = st.btNodes[st.btCursor]
		activeNodeId = node.nodeId; st.btNodeTicks += 1
		st.btEnergy = clamp(st.btEnergy + node.energyDelta * FIXED_DT, 0, 100)
		local cost = if node.costTicks > 0 then node.costTicks else 1
		if st.btNodeTicks >= cost then
			st.btNodeTicks = 0; st.btCompletedSteps += 1; st.btCursor = (st.btCursor % #st.btNodes) + 1
		end
	end

	-- Stage 4: Quest / Spirit / Constellation state evaluation
	local questDoneNow = false
	for i = 1, #st.quests do
		local q = st.quests[i]
		if q.realmName == st.activeRealm and not st.questDone[q.questId] then
			local dx, dy, dz = st.playerPos.x - q.targetPos.x, st.playerPos.y - q.targetPos.y, st.playerPos.z - q.targetPos.z
			if dx * dx + dy * dy + dz * dz <= q.radius * q.radius then
				st.questDone[q.questId] = true; st.questsCompleted += 1; st.waxCollected += q.waxReward; questDoneNow = true
			end
		end
	end

	-- Stage 5: World Hazards (`Darkness` / `Storm` / `Radiance`) & `TGCL` environment grading
	local hazSum = 0
	for i = 1, #st.hazards do
		local hz = st.hazards[i]
		if hz.realmName == st.activeRealm then
			hazSum += hz.baseIntensity * (0.5 + 0.5 * triangleWave01(st.simTimeSec * hz.pulseRate + i * 0.125))
		end
	end
	st.hazardIntensity = clamp(hazSum, 0, 10)
	local blend = clamp(triangleWave01(tLocal * 0.2) * 0.65 + clamp(st.hazardIntensity * 0.2, 0, 0.35), 0, 1)
	st.envFog = {
		r = lerpScalar(realm.envDay.fogColor.r, realm.envDusk.fogColor.r, blend),
		g = lerpScalar(realm.envDay.fogColor.g, realm.envDusk.fogColor.g, blend),
		b = lerpScalar(realm.envDay.fogColor.b, realm.envDusk.fogColor.b, blend),
	}
	st.envWind = lerpScalar(realm.envDay.windSpeed, realm.envDusk.windSpeed, blend)

	-- Stage 6b: Shared Space placeable prop placement
	if reqProp ~= nil then
		local found = false
		for i = 1, #st.placeables do
			if st.placeables[i].propId == reqProp and st.placeables[i].realmName == st.activeRealm then
				table.insert(st.activeProps, reqProp); found = true; break
			end
		end
		if not found then st.failClosedDrops += 1 end
	end

	-- Stage 7: Audio event & Haptic trigger emission (strict fail-closed)
	if reqAudio ~= nil then
		if st.vfsMounted and realm.audioBankGuidHash ~= 0 then st.audioEventsEmitted += 1 else st.failClosedDrops += 1 end
	end
	local triggerKind = if switchedThisTick then "portal" elseif questDoneNow then "quest" elseif st.hazardIntensity >= 0.75 then "hazard" else ""
	if triggerKind ~= "" then
		local matched = false
		for i = 1, #st.haptics do
			if st.haptics[i].triggerKind == triggerKind and st.vfsMounted then st.hapticsEmitted += 1; matched = true; break end
		end
		if not matched then st.failClosedDrops += 1 end
	end

	local h = FNV_OFFSET
	h = fnvU32(h, st.totalTicks); h = fnvStr(h, st.activeRealm); h = fnvU32(h, st.realmTransitionCount)
	h = fnvF32(h, st.camPos.x); h = fnvF32(h, st.camPos.y); h = fnvF32(h, st.camPos.z)
	h = fnvF32(h, st.camRot.x); h = fnvF32(h, st.camRot.y); h = fnvF32(h, st.camRot.z); h = fnvF32(h, st.camRot.w)
	h = fnvF32(h, st.camFovDeg); h = fnvU32(h, activeNodeId); h = fnvU32(h, st.btCompletedSteps); h = fnvF32(h, st.btEnergy)
	h = fnvU32(h, st.questsCompleted); h = fnvU32(h, st.waxCollected); h = fnvF32(h, st.hazardIntensity)
	h = fnvF32(h, st.envFog.r); h = fnvF32(h, st.envFog.g); h = fnvF32(h, st.envFog.b); h = fnvF32(h, st.envWind)
	h = fnvU32(h, #st.activeProps); h = fnvU32(h, st.audioEventsEmitted); h = fnvU32(h, st.hapticsEmitted); h = fnvU32(h, st.failClosedDrops)
	st.cumulativeDigestFnv1a = fnvU32(st.cumulativeDigestFnv1a, h)
	return h
end

local function makeResult(st: OrchestratorState, ok: boolean, err: string, ran: number, lastDigest: number): TickResult
	return {
		ok = ok, errorCode = err, ticksExecuted = ran, totalTicks = st.totalTicks, activeRealm = st.activeRealm,
		realmTransitionCount = st.realmTransitionCount, camPos = st.camPos, camRot = st.camRot, camFovDeg = st.camFovDeg,
		btActiveNodeId = if st.btCursor > 0 then st.btNodes[st.btCursor].nodeId else 0,
		btCompletedSteps = st.btCompletedSteps, questsCompleted = st.questsCompleted, waxCollected = st.waxCollected,
		hazardIntensity = st.hazardIntensity, envFog = st.envFog, envWind = st.envWind, activePropCount = #st.activeProps,
		audioEventsEmitted = st.audioEventsEmitted, hapticsEmitted = st.hapticsEmitted, failClosedDrops = st.failClosedDrops,
		tickDigestFnv1a = lastDigest, cumulativeDigestFnv1a = st.cumulativeDigestFnv1a,
	}
end

function SkyWorldTickOrchestrator.stepFrame(st: OrchestratorState?, frameDtSec: number, inp: InputSample?): TickResult
	if st == nil or not st.initialized or st.realmCount == 0 then
		return {
			ok = false, errorCode = "FAIL_CLOSED_EMPTY_WORLD_DEFS", ticksExecuted = 0, totalTicks = 0, activeRealm = "",
			realmTransitionCount = 0, camPos = { x = 0, y = 0, z = 0 }, camRot = { x = 0, y = 0, z = 0, w = 1 },
			camFovDeg = 0, btActiveNodeId = 0, btCompletedSteps = 0, questsCompleted = 0, waxCollected = 0,
			hazardIntensity = 0, envFog = { r = 0, g = 0, b = 0 }, envWind = 0, activePropCount = 0,
			audioEventsEmitted = 0, hapticsEmitted = 0, failClosedDrops = 1, tickDigestFnv1a = 0, cumulativeDigestFnv1a = 0,
		}
	end
	if not isFinite(frameDtSec) or frameDtSec <= 0 then
		st.failClosedDrops += 1
		return makeResult(st, false, "FAIL_CLOSED_INVALID_DT", 0, 0)
	end
	st.accumulatorSec += clamp(frameDtSec, 0, MAX_FRAME_DT)
	local ran = 0
	local lastDigest = 0
	while st.accumulatorSec >= FIXED_DT - 1e-9 and ran < MAX_SUBSTEPS_PER_FRAME do
		st.accumulatorSec = math.max(0, st.accumulatorSec - FIXED_DT)
		lastDigest = stepOneFixedTick(st, if ran == 0 then inp else nil)
		ran += 1
	end
	return makeResult(st, true, "", ran, lastDigest)
end

return SkyWorldTickOrchestrator
