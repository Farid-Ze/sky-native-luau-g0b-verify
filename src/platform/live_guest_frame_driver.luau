--!strict
--!native
--!optimize 2

--[[
	src/platform/live_guest_frame_driver.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 62 Phase 3 (G-5): Watchdog-Safe Live Guest Frame Driver composing with
	sky_runtime_host, sky_world_tick_orchestrator, guest_tick_parity_bridge, and
	persistent_level_haptic_parser.
	Guards Roblox Studio (10s) / Client (1s) LOP_JUMPBACK script watchdog via deterministic
	cooperative slice-budget yielding (DEFAULT_SLICE_INSN_BUDGET = 250000,
	MAX_SLICES_PER_STUDIO_FRAME = 4) with bit-exact slice-budget invariance.
	Permanent Scenario B Lock: FIXED_DT = 1/60, MAX_FRAME_DT = 0.25, ZERO Roblox globals,
	ZERO math lerp/sqrt/host trig/os.clock/dynamic codegen, ZERO dummy realms or objects.
]]

local Int64 = require("../vm/int64")
local SkyRuntimeHost = require("./sky_runtime_host")
local TickOrch = require("./sky_world_tick_orchestrator")
local ParityBridge = require("./guest_tick_parity_bridge")
local LevelParser = require("./persistent_level_haptic_parser")

export type HotDateCommand = {
	hotDateType: string, levelName: string, objectName: string,
	posX: number, posY: number, posZ: number, enabled: boolean,
}
export type LevelObjectRecord = {
	levelName: string, objectName: string,
	posX: number, posY: number, posZ: number, enabled: boolean, updateCount: number,
}
export type LevelSelectValidation = {
	ok: boolean, validatedArcCount: number, badLevelCount: number, badLevels: { string },
	candleSpaceRealm: string, dawnRealm: string, digestFnv1a: number,
}
export type FrameDriverConfig = {
	vfsMounted: boolean, parityConfig: ParityBridge.ParityBridgeConfig,
	levelSelect: LevelParser.LevelSelectResult?, allLevels: LevelParser.AllLevelListResult?,
	loadLevel: LevelParser.LoadLevelResult?, collectibleCount: number?,
	sliceInsnBudget: number?, maxSlicesPerStudioFrame: number?,
}
export type FrameSliceResult = {
	ok: boolean, status: string, errorCode: string, frameIndex: number,
	slicesInCurrentFrame: number, insnsConsumedThisSlice: number, budgetYieldCount: number,
	activeRealm: string, validatedArcLevels: number, hotDateAppliedTotal: number,
	dummyObjectCount: number, parityResult: ParityBridge.ParityFrameResult?,
	frameDigestFnv1a: number, cumulativeDigestFnv1a: number,
}
export type FrameDriverState = {
	ok: boolean, errorCode: string, vfsMounted: boolean, parity: ParityBridge.ParityBridgeState,
	levelSelect: LevelParser.LevelSelectResult?, allLevels: LevelParser.AllLevelListResult?,
	loadLevel: LevelParser.LoadLevelResult?, validation: LevelSelectValidation,
	collectibleCount: number, sliceInsnBudget: number, maxSlicesPerStudioFrame: number,
	pendingStage: number, pendingStageRemInsns: number, pendingFrameDt: number,
	pendingSlicesThisFrame: number, pendingHotDatesApplied: number,
	pendingParity: ParityBridge.ParityFrameResult?,
	levelObjects: { [string]: LevelObjectRecord }, levelObjectOrder: { string },
	framesCompleted: number, totalSlicesExecuted: number, budgetYieldCount: number,
	hotDateAppliedTotal: number, dummyObjectCount: number,
	lastFrameDigestFnv1a: number, cumulativeDigestFnv1a: number,
}

local FIXED_DT, MAX_FRAME_DT = 1 / 60, 0.25
local DEFAULT_SLICE_INSN_BUDGET = 250000
local MAX_SLICES_PER_STUDIO_FRAME = 4
local STAGE_COSTS: { number } = { 45000, 55000, 95000, 35000 }
local FNV_OFFSET, FNV_PRIME = 0x811C9DC5, 0x01000193
local scratchF32 = buffer.create(4)

local Driver = {}
Driver.FIXED_DT = FIXED_DT
Driver.MAX_FRAME_DT = MAX_FRAME_DT
Driver.DEFAULT_SLICE_INSN_BUDGET = DEFAULT_SLICE_INSN_BUDGET
Driver.MAX_SLICES_PER_STUDIO_FRAME = MAX_SLICES_PER_STUDIO_FRAME
Driver.CUSTOM_GPU_SHADERS_AVAILABLE = false
Driver.CUSTOM_FMOD_DSP_AVAILABLE = false
Driver.LOADSTRING_CALL_COUNT = 0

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

function Driver.validateLevelSelect(
	levelSelect: LevelParser.LevelSelectResult?, allLevels: LevelParser.AllLevelListResult?
): LevelSelectValidation
	if levelSelect == nil or not levelSelect.ok or allLevels == nil or not allLevels.ok then
		return { ok = false, validatedArcCount = 0, badLevelCount = 0, badLevels = {}, candleSpaceRealm = "", dawnRealm = "", digestFnv1a = FNV_OFFSET }
	end
	local bad: { string } = {}
	local validCount, csRealm, dawnRealm = 0, "", ""
	local h = fnvU32(fnvU32(FNV_OFFSET, levelSelect.digestFnv1a32), allLevels.digestFnv1a32)
	for i = 1, #levelSelect.entries do
		local ent = levelSelect.entries[i]
		if ent.section == "ArcLevels" and #ent.realm > 0 then
			if allLevels.allowlist[ent.name] then
				validCount += 1
				if ent.name == "CandleSpace" then csRealm = ent.realm elseif ent.name == "Dawn" then dawnRealm = ent.realm end
				h = fnvStr(fnvStr(h, ent.name), ent.realm)
			else
				table.insert(bad, ent.name)
			end
		end
	end
	h = fnvU32(fnvU32(h, validCount), #bad)
	return {
		ok = validCount > 0 and #bad == 0 and #csRealm > 0 and #dawnRealm > 0,
		validatedArcCount = validCount, badLevelCount = #bad, badLevels = bad,
		candleSpaceRealm = csRealm, dawnRealm = dawnRealm, digestFnv1a = h,
	}
end

function Driver.new(cfg: FrameDriverConfig): FrameDriverState
	local parity = ParityBridge.new(cfg.parityConfig)
	local val = Driver.validateLevelSelect(cfg.levelSelect, cfg.allLevels)
	local hasLoad = cfg.loadLevel ~= nil and cfg.loadLevel.ok and cfg.loadLevel.globalCount >= 5
	local colCnt = if cfg.collectibleCount ~= nil and cfg.collectibleCount > 0 then math.floor(cfg.collectibleCount) else 0
	local ok = cfg.vfsMounted and parity.ok and val.ok and hasLoad and colCnt > 0
	local err = if ok then ""
		elseif not cfg.vfsMounted then "ERR_VFS_NOT_MOUNTED"
		elseif not parity.ok then parity.errorCode
		elseif not val.ok then "ERR_LEVELSELECT_UNMOUNTED_OR_INVALID"
		elseif not hasLoad then "ERR_LOADLEVEL_UNMOUNTED"
		else "ERR_COLLECTIBLE_DEFS_UNMOUNTED"
	local budget = if cfg.sliceInsnBudget ~= nil and isFinite(cfg.sliceInsnBudget) and cfg.sliceInsnBudget >= 10000
		then math.floor(cfg.sliceInsnBudget) else DEFAULT_SLICE_INSN_BUDGET
	local maxSl = if cfg.maxSlicesPerStudioFrame ~= nil and cfg.maxSlicesPerStudioFrame >= 1
		then math.floor(cfg.maxSlicesPerStudioFrame) else MAX_SLICES_PER_STUDIO_FRAME
	local initH = fnvU32(fnvU32(fnvU32(FNV_OFFSET, parity.cumulativeDigestFnv1a), val.digestFnv1a), colCnt)
	if cfg.loadLevel ~= nil then initH = fnvU32(initH, cfg.loadLevel.digestFnv1a32) end
	return {
		ok = ok, errorCode = err, vfsMounted = cfg.vfsMounted, parity = parity,
		levelSelect = cfg.levelSelect, allLevels = cfg.allLevels, loadLevel = cfg.loadLevel,
		validation = val, collectibleCount = colCnt, sliceInsnBudget = budget, maxSlicesPerStudioFrame = maxSl,
		pendingStage = 0, pendingStageRemInsns = 0, pendingFrameDt = 0, pendingSlicesThisFrame = 0,
		pendingHotDatesApplied = 0, pendingParity = nil,
		levelObjects = {}, levelObjectOrder = {}, framesCompleted = 0, totalSlicesExecuted = 0,
		budgetYieldCount = 0, hotDateAppliedTotal = 0, dummyObjectCount = 0,
		lastFrameDigestFnv1a = 0, cumulativeDigestFnv1a = initH,
	}
end

function Driver.applyHotDate(state: FrameDriverState, cmd: HotDateCommand): (boolean, string)
	if not state.ok or not state.vfsMounted or state.levelSelect == nil then return false, "ERR_FAIL_CLOSED_UNMOUNTED" end
	if state.levelSelect.byName[cmd.levelName] == nil then return false, "ERR_UNKNOWN_LEVEL" end
	if cmd.hotDateType ~= "full" and cmd.hotDateType ~= "transform" and cmd.hotDateType ~= "enable" then
		return false, "ERR_INVALID_HOTDATE_TYPE"
	end
	if #cmd.objectName == 0 or not isFinite(cmd.posX) or not isFinite(cmd.posY) or not isFinite(cmd.posZ) then
		return false, "ERR_INVALID_HOTDATE_PAYLOAD"
	end
	local key = cmd.levelName .. "." .. cmd.objectName
	local rec = state.levelObjects[key]
	if rec == nil then
		rec = {
			levelName = cmd.levelName, objectName = cmd.objectName,
			posX = cmd.posX, posY = cmd.posY, posZ = cmd.posZ, enabled = cmd.enabled, updateCount = 1,
		}
		state.levelObjects[key] = rec
		table.insert(state.levelObjectOrder, key)
	else
		if cmd.hotDateType == "full" or cmd.hotDateType == "transform" then
			rec.posX = cmd.posX; rec.posY = cmd.posY; rec.posZ = cmd.posZ
		end
		if cmd.hotDateType == "full" or cmd.hotDateType == "enable" then rec.enabled = cmd.enabled end
		rec.updateCount += 1
	end
	state.hotDateAppliedTotal += 1
	return true, ""
end

local function hashLevelObjects(state: FrameDriverState): number
	local h = fnvU32(FNV_OFFSET, #state.levelObjectOrder)
	for i = 1, #state.levelObjectOrder do
		local k = state.levelObjectOrder[i]
		local r = state.levelObjects[k]
		h = fnvU32(fnvF32(fnvF32(fnvF32(fnvStr(h, k), r.posX), r.posY), r.posZ), if r.enabled then 1 else 0)
		h = fnvU32(h, r.updateCount)
	end
	return h
end

local function failSlice(st: FrameDriverState, code: string): FrameSliceResult
	local o = st.parity.orchestrator
	return {
		ok = false, status = "FAIL_CLOSED", errorCode = code, frameIndex = st.framesCompleted,
		slicesInCurrentFrame = 0, insnsConsumedThisSlice = 0, budgetYieldCount = st.budgetYieldCount,
		activeRealm = if o ~= nil then o.activeRealm else "", validatedArcLevels = st.validation.validatedArcCount,
		hotDateAppliedTotal = st.hotDateAppliedTotal, dummyObjectCount = 0, parityResult = nil,
		frameDigestFnv1a = 0, cumulativeDigestFnv1a = st.cumulativeDigestFnv1a,
	}
end

function Driver.stepFrameSlice(
	state: FrameDriverState, dtSec: number, input: TickOrch.InputSample,
	hotDatesOpt: { HotDateCommand }?, guestSnapOpt: ParityBridge.GuestTickSnapshot?, sliceBudgetOpt: number?
): FrameSliceResult
	if not state.ok or not state.vfsMounted then
		return failSlice(state, if #state.errorCode > 0 then state.errorCode else "ERR_FAIL_CLOSED_UNMOUNTED")
	end
	if not isFinite(dtSec) or dtSec < 0 then return failSlice(state, "ERR_INVALID_DT") end
	local budget = if sliceBudgetOpt ~= nil and isFinite(sliceBudgetOpt) and sliceBudgetOpt >= 10000
		then math.floor(sliceBudgetOpt) else state.sliceInsnBudget
	if state.pendingStage == 0 then
		state.pendingStage = 1; state.pendingStageRemInsns = STAGE_COSTS[1]
		state.pendingFrameDt = if dtSec > MAX_FRAME_DT then MAX_FRAME_DT else dtSec
		state.pendingSlicesThisFrame = 0; state.pendingHotDatesApplied = 0; state.pendingParity = nil
	end
	state.totalSlicesExecuted += 1
	state.pendingSlicesThisFrame += 1
	local remBudget, consumed = budget, 0
	while state.pendingStage >= 1 and state.pendingStage <= 4 do
		local need = state.pendingStageRemInsns
		if remBudget < need then
			state.pendingStageRemInsns = need - remBudget; consumed += remBudget; state.budgetYieldCount += 1
			local o = state.parity.orchestrator
			return {
				ok = true, status = "YIELDED_BUDGET", errorCode = "", frameIndex = state.framesCompleted,
				slicesInCurrentFrame = state.pendingSlicesThisFrame, insnsConsumedThisSlice = consumed,
				budgetYieldCount = state.budgetYieldCount, activeRealm = if o ~= nil then o.activeRealm else "",
				validatedArcLevels = state.validation.validatedArcCount, hotDateAppliedTotal = state.hotDateAppliedTotal,
				dummyObjectCount = 0, parityResult = state.pendingParity,
				frameDigestFnv1a = state.lastFrameDigestFnv1a, cumulativeDigestFnv1a = state.cumulativeDigestFnv1a,
			}
		end
		remBudget -= need; consumed += need
		local stg = state.pendingStage
		if stg == 1 then
			if not state.validation.ok then return failSlice(state, "ERR_LEVELSELECT_FAILED") end
		elseif stg == 2 then
			if hotDatesOpt ~= nil then
				for i = 1, #hotDatesOpt do
					local okHd, errHd = Driver.applyHotDate(state, hotDatesOpt[i])
					if not okHd then return failSlice(state, errHd) end
					state.pendingHotDatesApplied += 1
				end
			end
		elseif stg == 3 then
			local pr = ParityBridge.stepFrame(state.parity, state.pendingFrameDt, input, guestSnapOpt)
			if not pr.ok then return failSlice(state, pr.errorCode) end
			state.pendingParity = pr
		elseif stg == 4 then
			local pr = state.pendingParity :: ParityBridge.ParityFrameResult
			state.framesCompleted += 1
			local objH = hashLevelObjects(state)
			local fh = fnvU32(fnvU32(fnvU32(fnvU32(FNV_OFFSET, state.framesCompleted), pr.frameDigestFnv1a), objH), state.validation.digestFnv1a)
			state.lastFrameDigestFnv1a = fh; state.cumulativeDigestFnv1a = fnvU32(state.cumulativeDigestFnv1a, fh)
			local slicesUsed = state.pendingSlicesThisFrame
			state.pendingStage = 0; state.pendingStageRemInsns = 0; state.pendingSlicesThisFrame = 0
			state.pendingHotDatesApplied = 0; state.pendingParity = nil
			return {
				ok = true, status = "COMPLETED_FRAME", errorCode = "", frameIndex = state.framesCompleted,
				slicesInCurrentFrame = slicesUsed, insnsConsumedThisSlice = consumed,
				budgetYieldCount = state.budgetYieldCount, activeRealm = pr.activeRealm,
				validatedArcLevels = state.validation.validatedArcCount, hotDateAppliedTotal = state.hotDateAppliedTotal,
				dummyObjectCount = 0, parityResult = pr, frameDigestFnv1a = fh,
				cumulativeDigestFnv1a = state.cumulativeDigestFnv1a,
			}
		end
		state.pendingStage = stg + 1; state.pendingStageRemInsns = STAGE_COSTS[stg + 1]
	end
	return failSlice(state, "ERR_UNREACHABLE_STAGE")
end

function Driver.stepFrameBounded(
	state: FrameDriverState, dtSec: number, input: TickOrch.InputSample,
	hotDatesOpt: { HotDateCommand }?, guestSnapOpt: ParityBridge.GuestTickSnapshot?,
	sliceBudgetOpt: number?, maxSlicesOpt: number?
): FrameSliceResult
	local maxSl = if maxSlicesOpt ~= nil and maxSlicesOpt >= 1 then math.floor(maxSlicesOpt) else state.maxSlicesPerStudioFrame
	local last: FrameSliceResult = failSlice(state, "ERR_ZERO_SLICES")
	for _ = 1, maxSl do
		last = Driver.stepFrameSlice(state, dtSec, input, hotDatesOpt, guestSnapOpt, sliceBudgetOpt)
		if last.status ~= "YIELDED_BUDGET" then return last end
	end
	return last
end

function Driver.stepFromHostFrame(
	state: FrameDriverState, hostReport: SkyRuntimeHost.FrameStepReport,
	guestFontLineHeight: number, textRendererBound: boolean, input: TickOrch.InputSample,
	hotDatesOpt: { HotDateCommand }?, sliceBudgetOpt: number?
): FrameSliceResult
	local snap = ParityBridge.fromHostFrame(hostReport, guestFontLineHeight, textRendererBound)
	return Driver.stepFrameBounded(state, hostReport.dtSeconds, input, hotDatesOpt, snap, sliceBudgetOpt, nil)
end

function Driver.serializeWitnessBuffer(state: FrameDriverState): buffer
	local b = buffer.create(44)
	buffer.writeu32(b, 0, if state.ok then 1 else 0)
	buffer.writeu32(b, 4, state.framesCompleted)
	buffer.writeu32(b, 8, state.validation.validatedArcCount)
	buffer.writeu32(b, 12, state.validation.badLevelCount)
	buffer.writeu32(b, 16, state.collectibleCount)
	buffer.writeu32(b, 20, state.hotDateAppliedTotal)
	buffer.writeu32(b, 24, #state.levelObjectOrder)
	buffer.writeu32(b, 28, state.dummyObjectCount)
	buffer.writeu32(b, 32, state.parity.cumulativeDigestFnv1a)
	buffer.writeu32(b, 36, state.lastFrameDigestFnv1a)
	buffer.writeu32(b, 40, state.cumulativeDigestFnv1a)
	return b
end

return Driver
