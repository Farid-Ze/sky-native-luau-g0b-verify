--!strict
--!native
--!optimize 2

--[[
	src/platform/locomotion_stride_parity_bridge.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 63 Phase 3 (G-5): Deterministic Avatar Locomotion & Gait-Stride Parity Bridge composing
	`live_guest_frame_driver`, `animation_list_parser` (`AnimationList.dat` v8), and
	`animpack_v11_parser` (`.animpack` v11) with ARM64 `0x00FD3A2C` (`GaitEntry_Validate`) 12-lane
	NEON stride broadcast parity and watchdog-safe cooperative slice-budget invariance (`250k == 90k == 60k`).
	Permanent Scenario B Lock: FIXED_DT = 1/60, MAX_FRAME_DT = 0.25, ZERO Roblox globals,
	ZERO math.lerp/vector.lerp/math.sqrt/host trig/os.clock/task.*/loadstring, ZERO dummy assets/rigs.
]]

local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")
local SkyRuntimeHost = require("./sky_runtime_host")
local TickOrch = require("./sky_world_tick_orchestrator")
local ParityBridge = require("./guest_tick_parity_bridge")
local LiveFrameDriver = require("./live_guest_frame_driver")
local AnimListParser = require("./animation_list_parser")
local AnimPackV11 = require("./animpack_v11_parser")

export type GaitStrideEntry = {
	packName: string, clipName: string, animIdMove1: number, strideMove1Bits: number,
	minSpeed: number, maxSpeed: number, laneStrideBits: { number }?,
}
export type ValidatedGaitStride = {
	ok: boolean, errorCode: string, packName: string, clipName: string,
	animIdMove1: number, strideMove1Bits: number, strideMove1Meters: number,
	minSpeed: number, maxSpeed: number, broadcastLanesBits: { number }, broadcastCount: number, digestFnv1a: number,
}
export type LocomotionStrideConfig = {
	vfsMounted: boolean, driverConfig: LiveFrameDriver.FrameDriverConfig,
	animationList: AnimListParser.ParsedAnimationList?, animPack: AnimPackV11.ParsedAnimPack?, gaitEntry: GaitStrideEntry?,
}
export type LocomotionFrameResult = {
	ok: boolean, status: string, errorCode: string, frameIndex: number, slicesInCurrentFrame: number,
	budgetYieldCount: number, activeRealm: string, validatedArcLevels: number,
	gaitAnimId: number, gaitStrideMeters: number, horizontalSpeed: number, stridePhase01: number,
	strideCyclesTotal: number, clipFrameFloat: number, animBoneCount: number, dummyAssetCount: number,
	driverResult: LiveFrameDriver.FrameSliceResult?, frameDigestFnv1a: number, cumulativeDigestFnv1a: number,
}
export type LocomotionStrideState = {
	ok: boolean, errorCode: string, vfsMounted: boolean, driver: LiveFrameDriver.FrameDriverState,
	gait: ValidatedGaitStride, packCrossVal: AnimListParser.AnimPackCrossValidation?,
	clipStartFrame: number, clipEndFrame: number, animPackFps: number, animBoneCount: number, animFrameCount: number,
	lastRealm: string, prevPosX: number, prevPosZ: number, stridePhase01: number, strideCyclesTotal: number,
	lastSpeed: number, lastClipFrame: number, framesCompleted: number, dummyAssetCount: number,
	lastFrameDigestFnv1a: number, cumulativeDigestFnv1a: number,
}

local FIXED_DT, MAX_FRAME_DT = 1 / 60, 0.25
local DEFAULT_SLICE_INSN_BUDGET, MAX_SLICES_PER_STUDIO_FRAME = 250000, 4
local GAIT_STRIDE_LANE_COUNT, SENTINEL_UNSET_STRIDE_BITS = 12, 0xBF800000
local FNV_OFFSET, FNV_PRIME = 0x811C9DC5, 0x01000193
local scratchF32 = buffer.create(4)

local Bridge = {
	FIXED_DT = FIXED_DT, MAX_FRAME_DT = MAX_FRAME_DT,
	DEFAULT_SLICE_INSN_BUDGET = DEFAULT_SLICE_INSN_BUDGET, MAX_SLICES_PER_STUDIO_FRAME = MAX_SLICES_PER_STUDIO_FRAME,
	GAIT_STRIDE_LANE_COUNT = GAIT_STRIDE_LANE_COUNT, SENTINEL_UNSET_STRIDE_BITS = SENTINEL_UNSET_STRIDE_BITS,
	RVA_BARN35_ENTRY = 0x011B98E4, RVA_GAIT_VALIDATE = 0x00FD3A2C, RVA_GAIT_ASSERT_LR = 0x00FD3C94,
	CUSTOM_GPU_SHADERS_AVAILABLE = false, CUSTOM_FMOD_DSP_AVAILABLE = false, LOADSTRING_CALL_COUNT = 0,
}

local function isFinite(v: number): boolean return v == v and v ~= math.huge and v ~= -math.huge end
local function sqrtF64Exact(x: number): number
	if x <= 0 then return 0 end
	local lo, hi = Float754.f64ToBits(x)
	local rLo, rHi = Float754.sqrtF64Bits(lo, hi)
	return Float754.f64FromBits(rLo, rHi)
end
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

local function invalidGait(code: string, packName: string, clipName: string): ValidatedGaitStride
	return {
		ok = false, errorCode = code, packName = packName, clipName = clipName,
		animIdMove1 = -1, strideMove1Bits = SENTINEL_UNSET_STRIDE_BITS, strideMove1Meters = -1.0,
		minSpeed = 0, maxSpeed = 0, broadcastLanesBits = {}, broadcastCount = 0, digestFnv1a = FNV_OFFSET,
	}
end

function Bridge.validateGaitEntry(entry: GaitStrideEntry?): ValidatedGaitStride
	if entry == nil then return invalidGait("ERR_GAIT_ENTRY_MISSING", "", "") end
	if #entry.packName == 0 or #entry.clipName == 0 then return invalidGait("ERR_GAIT_CLIP_UNSPECIFIED", entry.packName, entry.clipName) end
	if not isFinite(entry.animIdMove1) or entry.animIdMove1 < 0 or math.floor(entry.animIdMove1) ~= entry.animIdMove1 then
		return invalidGait("ERR_GAIT_UNSET_ANIM_ID", entry.packName, entry.clipName)
	end
	local s0Bits = bit32.band(entry.strideMove1Bits, 0xFFFFFFFF)
	if s0Bits == SENTINEL_UNSET_STRIDE_BITS or bit32.band(s0Bits, 0x7F800000) == 0x7F800000 then
		return invalidGait("ERR_GAIT_UNSET_STRIDE", entry.packName, entry.clipName)
	end
	local s0Val = Float754.f32FromBits(s0Bits)
	if not isFinite(s0Val) or s0Val <= 0 then return invalidGait("ERR_GAIT_NONPOSITIVE_STRIDE", entry.packName, entry.clipName) end
	if not isFinite(entry.minSpeed) or not isFinite(entry.maxSpeed) or entry.minSpeed < 0 or entry.maxSpeed < entry.minSpeed then
		return invalidGait("ERR_GAIT_INVALID_SPEED_BOUNDS", entry.packName, entry.clipName)
	end
	if entry.minSpeed == 0 and entry.maxSpeed == 0 then return invalidGait("ERR_GAIT_ZERO_SPEED_BOUNDS", entry.packName, entry.clipName) end
	-- Exact 12-lane NEON default-stride broadcast matching ARM64 0x00FD3A80..0x00FD3AD0
	local lanes: { number } = table.create(GAIT_STRIDE_LANE_COUNT)
	local broadcastCount, srcLanes = 0, entry.laneStrideBits
	lanes[1] = s0Bits
	for i = 2, GAIT_STRIDE_LANE_COUNT do
		local rawBits = if srcLanes ~= nil and srcLanes[i] ~= nil then bit32.band(srcLanes[i], 0xFFFFFFFF) else SENTINEL_UNSET_STRIDE_BITS
		if rawBits == SENTINEL_UNSET_STRIDE_BITS then
			lanes[i] = s0Bits; broadcastCount += 1
		else
			if bit32.band(rawBits, 0x7F800000) == 0x7F800000 then return invalidGait("ERR_GAIT_NONFINITE_LANE", entry.packName, entry.clipName) end
			local lv = Float754.f32FromBits(rawBits)
			if not isFinite(lv) or lv <= 0 then return invalidGait("ERR_GAIT_NONPOSITIVE_LANE", entry.packName, entry.clipName) end
			lanes[i] = rawBits
		end
	end
	local h = fnvU32(fnvStr(fnvStr(FNV_OFFSET, entry.packName), entry.clipName), entry.animIdMove1)
	for i = 1, GAIT_STRIDE_LANE_COUNT do h = fnvU32(h, lanes[i]) end
	h = fnvU32(fnvF32(fnvF32(h, entry.minSpeed), entry.maxSpeed), broadcastCount)
	return {
		ok = true, errorCode = "", packName = entry.packName, clipName = entry.clipName,
		animIdMove1 = entry.animIdMove1, strideMove1Bits = s0Bits, strideMove1Meters = s0Val,
		minSpeed = entry.minSpeed, maxSpeed = entry.maxSpeed,
		broadcastLanesBits = lanes, broadcastCount = broadcastCount, digestFnv1a = h,
	}
end

function Bridge.new(cfg: LocomotionStrideConfig): LocomotionStrideState
	local drv = LiveFrameDriver.new(cfg.driverConfig)
	local gait = Bridge.validateGaitEntry(cfg.gaitEntry)
	local xval: AnimListParser.AnimPackCrossValidation? = nil
	local clipStart, clipEnd, fps, boneCnt, frameCnt = 0, 0, 30, 0, 0
	local err = ""
	if not cfg.vfsMounted then err = "ERR_VFS_NOT_MOUNTED"
	elseif not drv.ok then err = drv.errorCode
	elseif cfg.animationList == nil or not cfg.animationList.exactEof then err = "ERR_ANIMLIST_UNMOUNTED"
	elseif cfg.animPack == nil or not cfg.animPack.exactEof or cfg.animPack.boneCount <= 0 then err = "ERR_ANIMPACK_UNMOUNTED"
	elseif not gait.ok then err = gait.errorCode
	else
		local cv = AnimListParser.validateAgainstAnimPack(cfg.animationList, gait.packName, cfg.animPack)
		xval = cv
		if not cv.ok then
			err = "ERR_ANIMLIST_PACK_MISMATCH"
		else
			local clip = AnimListParser.findClip(cfg.animationList, gait.packName, gait.clipName)
			if clip == nil then err = "ERR_GAIT_CLIP_NOT_FOUND"
			elseif clip.startFrame > clip.endFrame or clip.endFrame > cfg.animPack.frameCount then err = "ERR_GAIT_CLIP_OUT_OF_BOUNDS"
			else
				clipStart, clipEnd = clip.startFrame, clip.endFrame
				fps = if cfg.animPack.fps > 0 then cfg.animPack.fps else 30
				boneCnt, frameCnt = cfg.animPack.boneCount, cfg.animPack.frameCount
			end
		end
	end
	local ok, o = (#err == 0), drv.parity.orchestrator
	local initRealm = if o ~= nil then o.activeRealm else ""
	local px, pz = if o ~= nil then o.playerPos.x else 0, if o ~= nil then o.playerPos.z else 0
	local initH = fnvU32(fnvU32(FNV_OFFSET, drv.cumulativeDigestFnv1a), gait.digestFnv1a)
	if xval ~= nil then initH = fnvU32(initH, xval.digestFnv1a) end
	if cfg.animPack ~= nil then initH = fnvU32(initH, cfg.animPack.packDigestFnv1a) end
	initH = fnvU32(fnvU32(fnvU32(initH, clipStart), clipEnd), boneCnt)
	return {
		ok = ok, errorCode = err, vfsMounted = cfg.vfsMounted, driver = drv, gait = gait, packCrossVal = xval,
		clipStartFrame = clipStart, clipEndFrame = clipEnd, animPackFps = fps, animBoneCount = boneCnt,
		animFrameCount = frameCnt, lastRealm = initRealm, prevPosX = px, prevPosZ = pz,
		stridePhase01 = 0, strideCyclesTotal = 0, lastSpeed = 0, lastClipFrame = clipStart,
		framesCompleted = 0, dummyAssetCount = 0, lastFrameDigestFnv1a = 0, cumulativeDigestFnv1a = initH,
	}
end

local function failFrame(st: LocomotionStrideState, code: string): LocomotionFrameResult
	local o = st.driver.parity.orchestrator
	return {
		ok = false, status = "FAIL_CLOSED", errorCode = code, frameIndex = st.framesCompleted,
		slicesInCurrentFrame = 0, budgetYieldCount = st.driver.budgetYieldCount,
		activeRealm = if o ~= nil then o.activeRealm else "", validatedArcLevels = st.driver.validation.validatedArcCount,
		gaitAnimId = st.gait.animIdMove1, gaitStrideMeters = st.gait.strideMove1Meters,
		horizontalSpeed = 0, stridePhase01 = st.stridePhase01, strideCyclesTotal = st.strideCyclesTotal,
		clipFrameFloat = st.lastClipFrame, animBoneCount = st.animBoneCount, dummyAssetCount = 0,
		driverResult = nil, frameDigestFnv1a = 0, cumulativeDigestFnv1a = st.cumulativeDigestFnv1a,
	}
end

function Bridge.stepFrameSlice(
	state: LocomotionStrideState, dtSec: number, input: TickOrch.InputSample,
	hotDatesOpt: { LiveFrameDriver.HotDateCommand }?, guestSnapOpt: ParityBridge.GuestTickSnapshot?, sliceBudgetOpt: number?
): LocomotionFrameResult
	if not state.ok or not state.vfsMounted then
		return failFrame(state, if #state.errorCode > 0 then state.errorCode else "ERR_FAIL_CLOSED_UNMOUNTED")
	end
	if not isFinite(dtSec) or dtSec < 0 then return failFrame(state, "ERR_INVALID_DT") end
	local drvRes = LiveFrameDriver.stepFrameSlice(state.driver, dtSec, input, hotDatesOpt, guestSnapOpt, sliceBudgetOpt)
	if not drvRes.ok then return failFrame(state, drvRes.errorCode) end
	if drvRes.status == "YIELDED_BUDGET" then
		return {
			ok = true, status = "YIELDED_BUDGET", errorCode = "", frameIndex = state.framesCompleted,
			slicesInCurrentFrame = drvRes.slicesInCurrentFrame, budgetYieldCount = drvRes.budgetYieldCount,
			activeRealm = drvRes.activeRealm, validatedArcLevels = drvRes.validatedArcLevels,
			gaitAnimId = state.gait.animIdMove1, gaitStrideMeters = state.gait.strideMove1Meters,
			horizontalSpeed = state.lastSpeed, stridePhase01 = state.stridePhase01,
			strideCyclesTotal = state.strideCyclesTotal, clipFrameFloat = state.lastClipFrame,
			animBoneCount = state.animBoneCount, dummyAssetCount = 0, driverResult = drvRes,
			frameDigestFnv1a = state.lastFrameDigestFnv1a, cumulativeDigestFnv1a = state.cumulativeDigestFnv1a,
		}
	end
	-- Atomic COMPLETED_FRAME gait-stride advance guarantees bit-exact 250k == 90k == 60k budget invariance
	local o = state.driver.parity.orchestrator :: TickOrch.OrchestratorState
	local curX, curZ = o.playerPos.x, o.playerPos.z
	local dx, dz = 0.0, 0.0
	if o.activeRealm ~= state.lastRealm then
		local rInfo = o.realms[o.activeRealm]
		dx = if rInfo ~= nil then (curX - rInfo.spawnPos.x) else 0
		dz = if rInfo ~= nil then (curZ - rInfo.spawnPos.z) else 0
		state.lastRealm = o.activeRealm
	else
		dx, dz = curX - state.prevPosX, curZ - state.prevPosZ
	end
	state.prevPosX, state.prevPosZ = curX, curZ
	local dist = sqrtF64Exact(dx * dx + dz * dz)
	local horizSpeed = dist / FIXED_DT
	local newPhase = state.stridePhase01 + (dist / state.gait.strideMove1Meters)
	local wholeCycles = math.floor(newPhase)
	state.strideCyclesTotal += wholeCycles
	state.stridePhase01 = newPhase - wholeCycles
	local clipFrame = state.clipStartFrame + state.stridePhase01 * (state.clipEndFrame - state.clipStartFrame)
	state.lastSpeed, state.lastClipFrame = horizSpeed, clipFrame
	state.framesCompleted += 1

	local fh = fnvU32(fnvU32(FNV_OFFSET, state.framesCompleted), drvRes.frameDigestFnv1a)
	fh = fnvU32(fnvU32(fh, state.gait.animIdMove1), state.gait.strideMove1Bits)
	fh = fnvF32(fnvF32(fnvF32(fh, horizSpeed), state.stridePhase01), clipFrame)
	fh = fnvU32(fnvU32(fh, state.strideCyclesTotal), state.animBoneCount)
	state.lastFrameDigestFnv1a = fh
	state.cumulativeDigestFnv1a = fnvU32(state.cumulativeDigestFnv1a, fh)
	return {
		ok = true, status = "COMPLETED_FRAME", errorCode = "", frameIndex = state.framesCompleted,
		slicesInCurrentFrame = drvRes.slicesInCurrentFrame, budgetYieldCount = drvRes.budgetYieldCount,
		activeRealm = drvRes.activeRealm, validatedArcLevels = drvRes.validatedArcLevels,
		gaitAnimId = state.gait.animIdMove1, gaitStrideMeters = state.gait.strideMove1Meters,
		horizontalSpeed = horizSpeed, stridePhase01 = state.stridePhase01,
		strideCyclesTotal = state.strideCyclesTotal, clipFrameFloat = clipFrame,
		animBoneCount = state.animBoneCount, dummyAssetCount = 0, driverResult = drvRes,
		frameDigestFnv1a = fh, cumulativeDigestFnv1a = state.cumulativeDigestFnv1a,
	}
end

function Bridge.stepFrameBounded(
	state: LocomotionStrideState, dtSec: number, input: TickOrch.InputSample,
	hotDatesOpt: { LiveFrameDriver.HotDateCommand }?, guestSnapOpt: ParityBridge.GuestTickSnapshot?,
	sliceBudgetOpt: number?, maxSlicesOpt: number?
): LocomotionFrameResult
	local maxSl = if maxSlicesOpt ~= nil and maxSlicesOpt >= 1 then math.floor(maxSlicesOpt) else state.driver.maxSlicesPerStudioFrame
	local last: LocomotionFrameResult = failFrame(state, "ERR_ZERO_SLICES")
	for _ = 1, maxSl do
		last = Bridge.stepFrameSlice(state, dtSec, input, hotDatesOpt, guestSnapOpt, sliceBudgetOpt)
		if last.status ~= "YIELDED_BUDGET" then return last end
	end
	return last
end

function Bridge.stepFromHostFrame(
	state: LocomotionStrideState, hostReport: SkyRuntimeHost.FrameStepReport,
	guestFontLineHeight: number, textRendererBound: boolean, input: TickOrch.InputSample,
	hotDatesOpt: { LiveFrameDriver.HotDateCommand }?, sliceBudgetOpt: number?
): LocomotionFrameResult
	local snap = ParityBridge.fromHostFrame(hostReport, guestFontLineHeight, textRendererBound)
	return Bridge.stepFrameBounded(state, hostReport.dtSeconds, input, hotDatesOpt, snap, sliceBudgetOpt, nil)
end

function Bridge.serializeWitnessBuffer(state: LocomotionStrideState): buffer
	local b = buffer.create(52)
	buffer.writeu32(b, 0, if state.ok then 1 else 0); buffer.writeu32(b, 4, state.framesCompleted)
	buffer.writeu32(b, 8, state.driver.validation.validatedArcCount); buffer.writeu32(b, 12, state.gait.animIdMove1)
	buffer.writeu32(b, 16, state.gait.strideMove1Bits); buffer.writeu32(b, 20, state.gait.broadcastCount)
	buffer.writeu32(b, 24, state.strideCyclesTotal); buffer.writef32(b, 28, state.stridePhase01)
	buffer.writef32(b, 32, state.lastClipFrame); buffer.writeu32(b, 36, state.animBoneCount)
	buffer.writeu32(b, 40, state.dummyAssetCount); buffer.writeu32(b, 44, state.lastFrameDigestFnv1a)
	buffer.writeu32(b, 48, state.cumulativeDigestFnv1a)
	return b
end

return Bridge
