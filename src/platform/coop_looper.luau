--!strict
--!native
--!optimize 2

--[[
	src/platform/coop_looper.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Layer-2 deterministic cooperative single-thread lifecycle & Android Looper subsystem:
	  - `ALooper_prepare`, `ALooper_acquire`, `ALooper_release`, `ALooper_addFd`, `ALooper_wake`,
	    `ALooper_pollOnce` backed by real `Vfs` pipe FD readiness checks & guest callback dispatch.
	  - `AConfiguration_new`, `AConfiguration_delete`, `AConfiguration_fromAssetManager`, and all
	    16 `AConfiguration_get*` deterministic getters.
	  - Cooperative `pthread_attr_*`, `pthread_create`, `pthread_join`, NDK `libc++`
	    `std::thread` / `__thread_struct` / `__thread_local_data`, and cooperative `pthread_cond_wait` /
	    `condition_variable::wait` handoff on isolated 64 KiB worker stacks (`0x7FFB0000`, `0x7FFC0000`)
	    with full parent GP/FP/SP/NZCV save/restore and strict fail-closed deadlock trapping when
	    no runnable child wakes the condition.
	  - Controlled guest process exit (`_exit`, `exit`) raising `CONTROLLED_GUEST_EXIT: code=%d`.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local ErrnoDefs = require("./errno_defs")
local PosixSync = require("./posix_sync")
local Vfs = require("./vfs")

type CpuState = AArch64Cpu.CpuState
type SyncState = PosixSync.SyncState
type VfsState = Vfs.VfsState

export type AndroidConfigParams = {
	language: string?,
	country: string?,
	mcc: number?,
	mnc: number?,
	orientation: number?,
	touchscreen: number?,
	density: number?,
	keyboard: number?,
	navigation: number?,
	keysHidden: number?,
	navHidden: number?,
	sdkVersion: number?,
	screenSize: number?,
	screenLong: number?,
	uiModeType: number?,
	uiModeNight: number?,
}

export type LooperWatcher = {
	fd: number,
	ident: number,
	events: number,
	callbackRva: number,
	dataVa: number,
}

export type CoopTask = {
	tid: number,
	handleVa: number,
	startRva: number,
	argLo: number,
	argHi: number,
	state: string, -- "READY" | "RUNNING" | "STOPPED_AT_WAIT" | "EXITED"
	retValLo: number,
	retValHi: number,
	detached: boolean,
	stackBase: number,
	stackTop: number,
	co: thread?,
	savedCtx: SavedCpuContext?,
	waitingCondVa: number?,
	waitingMtxVa: number?,
	waitingMtxRec: number?,
	waitingMtxOwner: number?,
}

export type CoopLooperState = {
	androidConfig: AndroidConfigParams,
	looperPrepared: boolean,
	looperRefCount: number,
	looperWakePending: boolean,
	watchers: { LooperWatcher },
	aconfigs: { [number]: boolean },
	nextAconfigOffset: number,
	threadAttrs: { [number]: { detached: boolean, stackSize: number } },
	tasks: { CoopTask },
	taskByHandle: { [number]: CoopTask },
	nextTid: number,
	nextStackSlot: number,
	maxCoopStacks: number,
	inCoopChild: boolean,
	childSignaledCond: boolean,
	cxxTlsKeyAllocated: boolean,
	cxxTlsKey: number,
	exited: boolean,
	exitCode: number,
	pollOnceCalls: number,
	coopHandoffCount: number,
	inputReadyHook: (() -> (number, number, number))?,
	enableS60JobBarnDrain: boolean,
	activeTask: CoopTask?,
	s60StackSlot: number,
	coopPrimedCount: number,
	coopCondYieldCount: number,
	coopCondWakeCount: number,
	coopDrainCount: number,
}

local SENTINEL_RET = 0x7FFF0000
local ALOOPER_POLL_WAKE = -1
local ALOOPER_POLL_CALLBACK = -2
local ALOOPER_POLL_TIMEOUT = -3
local ALOOPER_EVENT_INPUT = 1
local COOP_YIELD_SENTINEL = "COOP_CHILD_SUSPENDED_AT_LOOPER"

local CoopLooper = {}

CoopLooper.ALOOPER_POLL_WAKE = ALOOPER_POLL_WAKE
CoopLooper.ALOOPER_POLL_CALLBACK = ALOOPER_POLL_CALLBACK
CoopLooper.ALOOPER_POLL_TIMEOUT = ALOOPER_POLL_TIMEOUT
CoopLooper.COOP_YIELD_SENTINEL = COOP_YIELD_SENTINEL

function CoopLooper.new(cfg: AndroidConfigParams?, maxCoopStacks: number?): CoopLooperState
	local c: AndroidConfigParams = cfg or {}
	return {
		androidConfig = {
			language = c.language or "en",
			country = c.country or "US",
			mcc = c.mcc or 0,
			mnc = c.mnc or 0,
			orientation = if c.orientation ~= nil then c.orientation else 2,
			touchscreen = if c.touchscreen ~= nil then c.touchscreen else 3,
			density = if c.density ~= nil then c.density else 420,
			keyboard = c.keyboard or 0,
			navigation = c.navigation or 0,
			keysHidden = c.keysHidden or 0,
			navHidden = c.navHidden or 0,
			sdkVersion = if c.sdkVersion ~= nil then c.sdkVersion else 26,
			screenSize = if c.screenSize ~= nil then c.screenSize else 2,
			screenLong = c.screenLong or 0,
			uiModeType = if c.uiModeType ~= nil then c.uiModeType else 1,
			uiModeNight = if c.uiModeNight ~= nil then c.uiModeNight else 1,
		},
		looperPrepared = false,
		looperRefCount = 0,
		looperWakePending = false,
		watchers = {},
		aconfigs = {},
		nextAconfigOffset = 0,
		threadAttrs = {},
		tasks = {},
		taskByHandle = {},
		nextTid = 1002,
		nextStackSlot = 0,
		maxCoopStacks = if maxCoopStacks ~= nil and maxCoopStacks >= 2 then maxCoopStacks else 2,
		inCoopChild = false,
		childSignaledCond = false,
		cxxTlsKeyAllocated = false,
		cxxTlsKey = 0,
		exited = false,
		exitCode = 0,
		pollOnceCalls = 0,
		coopHandoffCount = 0,
		inputReadyHook = nil,
		enableS60JobBarnDrain = false,
		activeTask = nil,
		s60StackSlot = 0,
		coopPrimedCount = 0,
		coopCondYieldCount = 0,
		coopCondWakeCount = 0,
		coopDrainCount = 0,
	}
end

type SavedCpuContext = {
	xLo: { number },
	xHi: { number },
	spLo: number,
	spHi: number,
	q0: { number },
	q1: { number },
	q2: { number },
	q3: { number },
	n: boolean,
	z: boolean,
	c: boolean,
	v: boolean,
}

local function saveCpuContext(cpu: CpuState): SavedCpuContext
	local xLo = table.create(31, 0)
	local xHi = table.create(31, 0)
	for i = 1, 31 do
		xLo[i] = cpu.xLo[i]
		xHi[i] = cpu.xHi[i]
	end
	local q0 = table.create(32, 0)
	local q1 = table.create(32, 0)
	local q2 = table.create(32, 0)
	local q3 = table.create(32, 0)
	for i = 1, 32 do
		q0[i] = cpu.q0[i]
		q1[i] = cpu.q1[i]
		q2[i] = cpu.q2[i]
		q3[i] = cpu.q3[i]
	end
	return {
		xLo = xLo,
		xHi = xHi,
		spLo = cpu.spLo,
		spHi = cpu.spHi,
		q0 = q0,
		q1 = q1,
		q2 = q2,
		q3 = q3,
		n = cpu.n,
		z = cpu.z,
		c = cpu.c,
		v = cpu.v,
	}
end

local function restoreCpuContext(cpu: CpuState, ctx: SavedCpuContext)
	for i = 1, 31 do
		cpu.xLo[i] = ctx.xLo[i]
		cpu.xHi[i] = ctx.xHi[i]
	end
	cpu.spLo = ctx.spLo
	cpu.spHi = ctx.spHi
	for i = 1, 32 do
		cpu.q0[i] = ctx.q0[i]
		cpu.q1[i] = ctx.q1[i]
		cpu.q2[i] = ctx.q2[i]
		cpu.q3[i] = ctx.q3[i]
	end
	cpu.n = ctx.n
	cpu.z = ctx.z
	cpu.c = ctx.c
	cpu.v = ctx.v
end

local function sumCondSignals(sync: SyncState): number
	local tot = 0
	for _, rec in pairs(sync.condTable) do
		tot += rec.signalCount + rec.broadcastCount
	end
	return tot
end

local COOP_COND_YIELD_TOKEN = "COOP_COND_WAIT_YIELD"
local JOBBARN_THREAD_TRAMP_RVA = 0x02A46998
local PID_CONST = 1001

local function stepWorkerCoroutine(st: CoopLooperState, sync: SyncState, cpu: CpuState, task: CoopTask): boolean
	local parentSaved = saveCpuContext(cpu)
	local prevInChild = st.inCoopChild
	local prevSignaled = st.childSignaledCond
	local prevActive = st.activeTask
	local sigBefore = sumCondSignals(sync)

	st.inCoopChild = true
	st.childSignaledCond = false
	st.activeTask = task
	task.state = "RUNNING"
	st.coopHandoffCount += 1

	local co = task.co
	if co == nil then
		AArch64Cpu.resetRegisters(cpu, task.stackTop, 0)
		AArch64Cpu.setX(cpu, 0, task.argLo, task.argHi)
		AArch64Cpu.setX(cpu, 30, SENTINEL_RET, 0)
		local newCo = coroutine.create(function()
			AArch64Cpu.callIndirect(cpu, task.startRva, 0, SENTINEL_RET, 0)
		end)
		task.co = newCo
		co = newCo
	else
		local wCtx = task.savedCtx
		local wMtx = task.waitingMtxVa
		local wRec = task.waitingMtxRec or 1
		local wOwner = task.waitingMtxOwner or PID_CONST
		task.savedCtx = nil
		task.waitingCondVa = nil
		task.waitingMtxVa = nil
		task.waitingMtxRec = nil
		task.waitingMtxOwner = nil
		if wMtx ~= nil and wMtx ~= 0 then
			local mrec = sync.mutexTable[wMtx]
			if mrec ~= nil then
				mrec.locked = true
				mrec.recursionCount = wRec
				mrec.ownerTid = wOwner
				AArch64Cpu.storeU32(
					cpu,
					wMtx,
					bit32.bor(bit32.lshift(bit32.band(mrec.mutexType, 0x3), 14), bit32.band(wRec, 0x3FFF))
				)
			end
		end
		if wCtx ~= nil then
			restoreCpuContext(cpu, wCtx)
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end

	local ok, yieldVal = coroutine.resume(co :: thread)
	local sigAfter = sumCondSignals(sync)
	local didSignal = (sigAfter > sigBefore) or st.childSignaledCond

	if ok then
		if coroutine.status(co :: thread) == "suspended" and yieldVal == COOP_COND_YIELD_TOKEN then
			task.state = "STOPPED_AT_WAIT"
		else
			local rLo, rHi = AArch64Cpu.getX(cpu, 0)
			task.retValLo = rLo
			task.retValHi = rHi
			task.state = "EXITED"
			task.co = nil
		end
		restoreCpuContext(cpu, parentSaved)
		st.inCoopChild = prevInChild
		st.childSignaledCond = prevSignaled
		st.activeTask = prevActive
		return didSignal
	end

	local errStr = tostring(yieldVal)
	restoreCpuContext(cpu, parentSaved)
	st.inCoopChild = prevInChild
	st.childSignaledCond = prevSignaled
	st.activeTask = prevActive

	if string.find(errStr, COOP_YIELD_SENTINEL, 1, true) ~= nil then
		task.state = "STOPPED_AT_WAIT"
		task.co = nil
		return didSignal
	end
	error(errStr)
end

function CoopLooper.drainReadyWorkers(st: CoopLooperState, sync: SyncState, cpu: CpuState, maxRounds: number?): number
	if st.inCoopChild then
		return 0
	end
	local cap = if maxRounds ~= nil and maxRounds > 0 then maxRounds else 64
	local drained = 0
	for _ = 1, cap do
		local ranRound = false
		for i = 1, #st.tasks do
			local task = st.tasks[i]
			if task.state == "READY" and task.co ~= nil then
				local wMtx = task.waitingMtxVa
				local mrec = if wMtx ~= nil and wMtx ~= 0 then sync.mutexTable[wMtx] else nil
				if mrec == nil or not mrec.locked then
					st.coopDrainCount += 1
					stepWorkerCoroutine(st, sync, cpu, task)
					drained += 1
					ranRound = true
				end
			end
		end
		if not ranRound then
			break
		end
	end
	return drained
end

local function runOneCoopTask(st: CoopLooperState, sync: SyncState, cpu: CpuState, task: CoopTask): boolean
	if st.enableS60JobBarnDrain and task.co ~= nil then
		return stepWorkerCoroutine(st, sync, cpu, task)
	end
	local saved = saveCpuContext(cpu)
	local prevInChild = st.inCoopChild
	local prevSignaled = st.childSignaledCond
	local sigBefore = sumCondSignals(sync)

	st.inCoopChild = true
	st.childSignaledCond = false
	task.state = "RUNNING"
	st.coopHandoffCount += 1

	AArch64Cpu.resetRegisters(cpu, task.stackTop, 0)
	AArch64Cpu.setX(cpu, 0, task.argLo, task.argHi)
	AArch64Cpu.setX(cpu, 30, SENTINEL_RET, 0)

	local ok, err = pcall(function()
		AArch64Cpu.callIndirect(cpu, task.startRva, 0, SENTINEL_RET, 0)
	end)

	local sigAfter = sumCondSignals(sync)
	local didSignal = (sigAfter > sigBefore) or st.childSignaledCond

	if ok then
		local rLo, rHi = AArch64Cpu.getX(cpu, 0)
		task.retValLo = rLo
		task.retValHi = rHi
		task.state = "EXITED"
		restoreCpuContext(cpu, saved)
		st.inCoopChild = prevInChild
		st.childSignaledCond = prevSignaled
		return didSignal
	end

	local errStr = tostring(err)
	restoreCpuContext(cpu, saved)
	st.inCoopChild = prevInChild
	st.childSignaledCond = prevSignaled

	if string.find(errStr, COOP_YIELD_SENTINEL, 1, true) ~= nil then
		task.state = "STOPPED_AT_WAIT"
		return didSignal
	end
	-- Propagate genuine guest traps / controlled exit unaltered
	error(errStr)
end

local function pumpReadyTasks(st: CoopLooperState, sync: SyncState, cpu: CpuState): (boolean, boolean)
	local ranAny = false
	local anySignal = false
	for i = 1, #st.tasks do
		local task = st.tasks[i]
		if task.state == "READY" then
			ranAny = true
			if runOneCoopTask(st, sync, cpu, task) then
				anySignal = true
			end
		end
	end
	return ranAny, anySignal
end

function CoopLooper.registerLayer2Handlers(
	st: CoopLooperState,
	sync: SyncState,
	vfs: VfsState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	-- 1. Android ALooper (`libandroid.so`)
	regSym("ALooper_prepare", function(cpu: CpuState)
		st.looperPrepared = true
		if st.looperRefCount == 0 then
			st.looperRefCount = 1
		end
		AArch64Cpu.setX(cpu, 0, ErrnoDefs.ALOOPER_HANDLE, 0)
	end)

	regSym("ALooper_acquire", function(_cpu: CpuState)
		st.looperRefCount += 1
	end)

	regSym("ALooper_release", function(_cpu: CpuState)
		if st.looperRefCount > 0 then
			st.looperRefCount -= 1
		end
	end)

	regSym("ALooper_addFd", function(cpu: CpuState)
		local fd = AArch64Cpu.getW(cpu, 1)
		local ident = AArch64Cpu.getW(cpu, 2)
		local events = AArch64Cpu.getW(cpu, 3)
		local cbLo, _ = AArch64Cpu.getX(cpu, 4)
		local dataLo, _ = AArch64Cpu.getX(cpu, 5)
		local cbRva = bit32.band(cbLo, 0xFFFFFFFF)
		local dataVa = bit32.band(dataLo, 0xFFFFFFFF)
		-- Update existing watcher for same fd or append
		for i = 1, #st.watchers do
			if st.watchers[i].fd == fd then
				st.watchers[i].ident = ident
				st.watchers[i].events = events
				st.watchers[i].callbackRva = cbRva
				st.watchers[i].dataVa = dataVa
				AArch64Cpu.setW(cpu, 0, 1)
				return
			end
		end
		table.insert(st.watchers, {
			fd = fd,
			ident = ident,
			events = events,
			callbackRva = cbRva,
			dataVa = dataVa,
		})
		AArch64Cpu.setW(cpu, 0, 1)
	end)

	regSym("ALooper_wake", function(_cpu: CpuState)
		st.looperWakePending = true
	end)

	regSym("ALooper_pollOnce", function(cpu: CpuState)
		st.pollOnceCalls += 1
		local timeoutU32 = AArch64Cpu.getW(cpu, 0)
		local timeoutMs = if timeoutU32 >= 0x80000000 then timeoutU32 - 4294967296 else timeoutU32
		local outFdLo, outFdHi = AArch64Cpu.getX(cpu, 1)
		local outEvLo, outEvHi = AArch64Cpu.getX(cpu, 2)
		local outDataLo, outDataHi = AArch64Cpu.getX(cpu, 3)

		-- Inspect attached pipe watchers in registration order
		for i = 1, #st.watchers do
			local w = st.watchers[i]
			local avail = Vfs.pipeReadableBytes(vfs, w.fd)
			if avail > 0 then
				if w.callbackRva ~= 0 then
					local savedLrLo, savedLrHi = AArch64Cpu.getX(cpu, 30)
					AArch64Cpu.setW(cpu, 0, w.fd)
					AArch64Cpu.setW(cpu, 1, ALOOPER_EVENT_INPUT)
					AArch64Cpu.setX(cpu, 2, w.dataVa, 0)
					AArch64Cpu.callIndirect(cpu, w.callbackRva, 0, SENTINEL_RET, 0)
					AArch64Cpu.setX(cpu, 30, savedLrLo, savedLrHi)
					AArch64Cpu.setW(cpu, 0, bit32.band(ALOOPER_POLL_CALLBACK, 0xFFFFFFFF))
					return
				else
					if outFdLo ~= 0 or outFdHi ~= 0 then
						AArch64Cpu.storeU32(cpu, bit32.band(outFdLo, 0xFFFFFFFF), w.fd)
					end
					if outEvLo ~= 0 or outEvHi ~= 0 then
						AArch64Cpu.storeU32(cpu, bit32.band(outEvLo, 0xFFFFFFFF), ALOOPER_EVENT_INPUT)
					end
					if outDataLo ~= 0 or outDataHi ~= 0 then
						AArch64Cpu.storeU64(cpu, bit32.band(outDataLo, 0xFFFFFFFF), w.dataVa, 0)
					end
					AArch64Cpu.setW(cpu, 0, bit32.band(w.ident, 0xFFFFFFFF))
					return
				end
			end
		end

		-- Optional Layer-5 AInputQueue readiness hook (nil unless `enableLayer5 = true`)
		local inpHook = st.inputReadyHook
		if inpHook ~= nil then
			local inpIdent, inpCbRva, inpDataVa = inpHook()
			if inpIdent >= 0 then
				if inpCbRva ~= 0 then
					local savedLrLo, savedLrHi = AArch64Cpu.getX(cpu, 30)
					AArch64Cpu.setW(cpu, 0, 0xFFFFFFFF)
					AArch64Cpu.setW(cpu, 1, ALOOPER_EVENT_INPUT)
					AArch64Cpu.setX(cpu, 2, inpDataVa, 0)
					AArch64Cpu.callIndirect(cpu, inpCbRva, 0, SENTINEL_RET, 0)
					AArch64Cpu.setX(cpu, 30, savedLrLo, savedLrHi)
					AArch64Cpu.setW(cpu, 0, bit32.band(ALOOPER_POLL_CALLBACK, 0xFFFFFFFF))
					return
				else
					if outFdLo ~= 0 or outFdHi ~= 0 then
						AArch64Cpu.storeU32(cpu, bit32.band(outFdLo, 0xFFFFFFFF), 0xFFFFFFFF)
					end
					if outEvLo ~= 0 or outEvHi ~= 0 then
						AArch64Cpu.storeU32(cpu, bit32.band(outEvLo, 0xFFFFFFFF), ALOOPER_EVENT_INPUT)
					end
					if outDataLo ~= 0 or outDataHi ~= 0 then
						AArch64Cpu.storeU64(cpu, bit32.band(outDataLo, 0xFFFFFFFF), inpDataVa, 0)
					end
					AArch64Cpu.setW(cpu, 0, bit32.band(inpIdent, 0xFFFFFFFF))
					return
				end
			end
		end

		if st.looperWakePending then
			st.looperWakePending = false
			AArch64Cpu.setW(cpu, 0, bit32.band(ALOOPER_POLL_WAKE, 0xFFFFFFFF))
			return
		end

		if timeoutMs >= 0 then
			AArch64Cpu.setW(cpu, 0, bit32.band(ALOOPER_POLL_TIMEOUT, 0xFFFFFFFF))
			return
		end

		-- Infinite wait (`timeoutMillis < 0`) with no ready events:
		-- If we are a cooperative child that already signaled its parent condvar, cleanly suspend!
		if st.inCoopChild and (st.childSignaledCond or sumCondSignals(sync) > 0) then
			error(COOP_YIELD_SENTINEL)
		end

		local lrLo, _ = AArch64Cpu.getX(cpu, 30)
		error(string.format("FAIL_CLOSED_ALOOPER_INFINITE_WAIT_DEADLOCK: lr=0x%08X", bit32.band(lrLo, 0xFFFFFFFF)))
	end)

	-- 2. Android AConfiguration (`libandroid.so`)
	regSym("AConfiguration_new", function(cpu: CpuState)
		local h = ErrnoDefs.ACONFIG_POOL_BASE + st.nextAconfigOffset
		st.nextAconfigOffset += 16
		st.aconfigs[h] = true
		AArch64Cpu.setX(cpu, 0, h, 0)
	end)

	regSym("AConfiguration_delete", function(cpu: CpuState)
		local hLo, _ = AArch64Cpu.getX(cpu, 0)
		st.aconfigs[bit32.band(hLo, 0xFFFFFFFF)] = nil
	end)

	regSym("AConfiguration_fromAssetManager", function(_cpu: CpuState)
		-- Deterministic config already populated from `st.androidConfig`
	end)

	local cfg = st.androidConfig
	regSym("AConfiguration_getLanguage", function(cpu: CpuState)
		local dstLo, dstHi = AArch64Cpu.getX(cpu, 1)
		if dstLo ~= 0 or dstHi ~= 0 then
			local lang = cfg.language or "en"
			local dst = bit32.band(dstLo, 0xFFFFFFFF)
			AArch64Cpu.storeU8(cpu, dst, if #lang >= 1 then string.byte(lang, 1) else 0)
			AArch64Cpu.storeU8(cpu, dst + 1, if #lang >= 2 then string.byte(lang, 2) else 0)
		end
	end)

	regSym("AConfiguration_getCountry", function(cpu: CpuState)
		local dstLo, dstHi = AArch64Cpu.getX(cpu, 1)
		if dstLo ~= 0 or dstHi ~= 0 then
			local country = cfg.country or "US"
			local dst = bit32.band(dstLo, 0xFFFFFFFF)
			AArch64Cpu.storeU8(cpu, dst, if #country >= 1 then string.byte(country, 1) else 0)
			AArch64Cpu.storeU8(cpu, dst + 1, if #country >= 2 then string.byte(country, 2) else 0)
		end
	end)

	regSym("AConfiguration_getMcc", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.mcc or 0) end)
	regSym("AConfiguration_getMnc", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.mnc or 0) end)
	regSym("AConfiguration_getOrientation", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.orientation or 2) end)
	regSym("AConfiguration_getTouchscreen", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.touchscreen or 3) end)
	regSym("AConfiguration_getDensity", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.density or 420) end)
	regSym("AConfiguration_getKeyboard", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.keyboard or 0) end)
	regSym("AConfiguration_getNavigation", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.navigation or 0) end)
	regSym("AConfiguration_getKeysHidden", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.keysHidden or 0) end)
	regSym("AConfiguration_getNavHidden", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.navHidden or 0) end)
	regSym("AConfiguration_getSdkVersion", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.sdkVersion or 26) end)
	regSym("AConfiguration_getScreenSize", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.screenSize or 2) end)
	regSym("AConfiguration_getScreenLong", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.screenLong or 0) end)
	regSym("AConfiguration_getUiModeType", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.uiModeType or 1) end)
	regSym("AConfiguration_getUiModeNight", function(cpu: CpuState) AArch64Cpu.setW(cpu, 0, cfg.uiModeNight or 1) end)

	-- 3. Cooperative `pthread_attr_*`, `pthread_create`, `pthread_join`, and `libc++` `std::thread`
	regSym("pthread_attr_init", function(cpu: CpuState)
		local aLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(aLo, 0xFFFFFFFF)
		st.threadAttrs[addr] = { detached = false, stackSize = 65536 }
		AArch64Cpu.storeU32(cpu, addr, 0)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_attr_destroy", function(cpu: CpuState)
		local aLo, _ = AArch64Cpu.getX(cpu, 0)
		st.threadAttrs[bit32.band(aLo, 0xFFFFFFFF)] = nil
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_attr_setdetachstate", function(cpu: CpuState)
		local aLo, _ = AArch64Cpu.getX(cpu, 0)
		local state = AArch64Cpu.getW(cpu, 1)
		local addr = bit32.band(aLo, 0xFFFFFFFF)
		local rec = st.threadAttrs[addr]
		if rec == nil then
			rec = { detached = false, stackSize = 65536 }
			st.threadAttrs[addr] = rec
		end
		rec.detached = (state ~= 0)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_attr_setstacksize", function(cpu: CpuState)
		local aLo, _ = AArch64Cpu.getX(cpu, 0)
		local szLo, _ = AArch64Cpu.getX(cpu, 1)
		local addr = bit32.band(aLo, 0xFFFFFFFF)
		local rec = st.threadAttrs[addr]
		if rec == nil then
			rec = { detached = false, stackSize = 65536 }
			st.threadAttrs[addr] = rec
		end
		rec.stackSize = szLo
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_create", function(cpu: CpuState)
		local outLo, outHi = AArch64Cpu.getX(cpu, 0)
		local attrLo, attrHi = AArch64Cpu.getX(cpu, 1)
		local startLo, startHi = AArch64Cpu.getX(cpu, 2)
		local argLo, argHi = AArch64Cpu.getX(cpu, 3)
		if (outLo == 0 and outHi == 0) or (startLo == 0 and startHi == 0) then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local detached = false
		if attrLo ~= 0 or attrHi ~= 0 then
			local arec = st.threadAttrs[bit32.band(attrLo, 0xFFFFFFFF)]
			if arec ~= nil then
				detached = arec.detached
			end
		end
		local slot = st.nextStackSlot
		if slot >= st.maxCoopStacks then
			error(string.format("FAIL_CLOSED_COOP_WORKER_STACK_POOL_EXHAUSTED: max=%d", st.maxCoopStacks))
		end
		st.nextStackSlot += 1
		local sBase: number
		local sTop: number
		if slot == 0 then
			sBase = ErrnoDefs.COOP_STACK_0_BASE
			sTop = ErrnoDefs.COOP_STACK_0_TOP
		elseif slot == 1 then
			sBase = ErrnoDefs.COOP_STACK_1_BASE
			sTop = ErrnoDefs.COOP_STACK_1_TOP
		else
			sBase = ErrnoDefs.POST_L6_COOP_STACK_BASE + (slot - 2) * 0x10000
			sTop = sBase + 0xFF00
		end

		local tid = st.nextTid
		st.nextTid += 1
		local handleVa = ErrnoDefs.PTHREAD_SELF_HANDLE + (tid - 1001) * 0x100
		local task: CoopTask = {
			tid = tid,
			handleVa = handleVa,
			startRva = bit32.band(startLo, 0xFFFFFFFF),
			argLo = argLo,
			argHi = argHi,
			state = "READY",
			retValLo = 0,
			retValHi = 0,
			detached = detached,
			stackBase = sBase,
			stackTop = sTop,
		}
		table.insert(st.tasks, task)
		st.taskByHandle[handleVa] = task
		AArch64Cpu.storeU64(cpu, bit32.band(outLo, 0xFFFFFFFF), handleVa, 0)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_join", function(cpu: CpuState)
		local hLo, _ = AArch64Cpu.getX(cpu, 0)
		local retPtrLo, retPtrHi = AArch64Cpu.getX(cpu, 1)
		local task = st.taskByHandle[bit32.band(hLo, 0xFFFFFFFF)]
		if task == nil then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.ESRCH)
			return
		end
		if task.detached then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		if task.state == "READY" then
			runOneCoopTask(st, sync, cpu, task)
		end
		if task.state ~= "EXITED" then
			error(string.format("FAIL_CLOSED_COOP_JOIN_UNFINISHED_TASK: tid=%d state=%s", task.tid, task.state))
		end
		if retPtrLo ~= 0 or retPtrHi ~= 0 then
			AArch64Cpu.storeU64(cpu, bit32.band(retPtrLo, 0xFFFFFFFF), task.retValLo, task.retValHi)
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- Android NDK libc++ `std::thread` & `__thread_struct`
	regSym("_ZNSt6__ndk115__thread_structC1Ev", function(cpu: CpuState)
		local thisLo, _ = AArch64Cpu.getX(cpu, 0)
		if thisLo ~= 0 then
			AArch64Cpu.storeU64(cpu, bit32.band(thisLo, 0xFFFFFFFF), 0, 0)
		end
	end)
	regSym("_ZNSt6__ndk115__thread_structD1Ev", function(_cpu: CpuState) end)

	regSym("_ZNSt6__ndk119__thread_local_dataEv", function(cpu: CpuState)
		if not st.cxxTlsKeyAllocated then
			-- Allocate real 0-based slot in PosixSync 128-slot TLS table & store key index at 0x7FFD0900
			local chosen = -1
			for i = 1, #sync.tlsKeys do
				if not sync.tlsKeys[i].allocated then
					sync.tlsKeys[i].allocated = true
					chosen = i - 1
					break
				end
			end
			if chosen < 0 then
				error("FAIL_CLOSED_CXX_TLS_KEY_EXHAUSTED")
			end
			st.cxxTlsKeyAllocated = true
			st.cxxTlsKey = chosen
			AArch64Cpu.storeU32(cpu, ErrnoDefs.CXX_TLS_KEY_CELL_VA, chosen)
		end
		AArch64Cpu.setX(cpu, 0, ErrnoDefs.CXX_TLS_KEY_CELL_VA, 0)
	end)

	regSym("_ZNSt6__ndk16threadD1Ev", function(cpu: CpuState)
		local thisLo, _ = AArch64Cpu.getX(cpu, 0)
		local hLo, _ = AArch64Cpu.loadU64(cpu, bit32.band(thisLo, 0xFFFFFFFF))
		if hLo ~= 0 then
			local task = st.taskByHandle[bit32.band(hLo, 0xFFFFFFFF)]
			if task ~= nil and not task.detached and task.state ~= "EXITED" then
				error(string.format("FAIL_CLOSED_STD_THREAD_DESTROYED_JOINABLE: tid=%d", task.tid))
			end
		end
	end)

	regSym("_ZNSt6__ndk16thread6detachEv", function(cpu: CpuState)
		local thisLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(thisLo, 0xFFFFFFFF)
		local hLo, _ = AArch64Cpu.loadU64(cpu, addr)
		local task = st.taskByHandle[bit32.band(hLo, 0xFFFFFFFF)]
		if task ~= nil then
			task.detached = true
		end
		AArch64Cpu.storeU64(cpu, addr, 0, 0)
	end)

	regSym("_ZNSt6__ndk16thread4joinEv", function(cpu: CpuState)
		local thisLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(thisLo, 0xFFFFFFFF)
		local hLo, _ = AArch64Cpu.loadU64(cpu, addr)
		local task = st.taskByHandle[bit32.band(hLo, 0xFFFFFFFF)]
		if task == nil then
			error("FAIL_CLOSED_STD_THREAD_JOIN_NOT_JOINABLE")
		end
		if task.state == "READY" then
			runOneCoopTask(st, sync, cpu, task)
		end
		if task.state ~= "EXITED" then
			error(string.format("FAIL_CLOSED_COOP_JOIN_UNFINISHED_TASK: tid=%d state=%s", task.tid, task.state))
		end
		AArch64Cpu.storeU64(cpu, addr, 0, 0)
	end)

	regSym("_ZNSt6__ndk16thread20hardware_concurrencyEv", function(cpu: CpuState)
		AArch64Cpu.setW(cpu, 0, 1)
	end)

	-- 4. Upgrade `pthread_cond_wait` and `condition_variable::wait` with cooperative child handoff!
	local function doCoopCondWait(cpu: CpuState, condAddr: number, mtxAddr: number, returnZeroW0: boolean)
		local mrec = sync.mutexTable[mtxAddr]
		if mrec == nil or not mrec.locked then
			error(string.format("FAIL_CLOSED_COOP_COND_WAIT_MUTEX_NOT_HELD: cond=0x%08X mtx=0x%08X", condAddr, mtxAddr))
		end
		local savedRecCount = mrec.recursionCount
		local savedOwner = mrec.ownerTid
		-- Release parent mutex while pumping cooperative children
		mrec.locked = false
		mrec.recursionCount = 0
		mrec.ownerTid = 0
		AArch64Cpu.storeU32(cpu, mtxAddr, bit32.lshift(bit32.band(mrec.mutexType, 0x3), 14))

		local ranAny, anySignal = pumpReadyTasks(st, sync, cpu)

		-- Re-acquire parent mutex
		if mrec.locked then
			error(string.format("FAIL_CLOSED_COOP_COND_WAIT_MUTEX_STILL_HELD_BY_CHILD: mtx=0x%08X", mtxAddr))
		end
		mrec.locked = true
		mrec.recursionCount = savedRecCount
		mrec.ownerTid = savedOwner
		AArch64Cpu.storeU32(
			cpu,
			mtxAddr,
			bit32.bor(bit32.lshift(bit32.band(mrec.mutexType, 0x3), 14), bit32.band(savedRecCount, 0x3FFF))
		)

		if not ranAny or not anySignal then
			local lrLo, _ = AArch64Cpu.getX(cpu, 30)
			error(string.format("FAIL_CLOSED_COOP_COND_WAIT_BLOCKED: cond=0x%08X lr=0x%08X", condAddr, bit32.band(lrLo, 0xFFFFFFFF)))
		end
		if returnZeroW0 then
			AArch64Cpu.setW(cpu, 0, 0)
		end
	end

	regSym("pthread_cond_wait", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local mLo, _ = AArch64Cpu.getX(cpu, 1)
		doCoopCondWait(cpu, bit32.band(cLo, 0xFFFFFFFF), bit32.band(mLo, 0xFFFFFFFF), true)
	end)

	regSym("_ZNSt6__ndk118condition_variable4waitERNS_11unique_lockINS_5mutexEEE", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local ulLo, _ = AArch64Cpu.getX(cpu, 1)
		-- `std::unique_lock<std::mutex>` stores `mutex* __m_` at offset `+0x00`
		local mLo, _ = AArch64Cpu.loadU64(cpu, bit32.band(ulLo, 0xFFFFFFFF))
		doCoopCondWait(cpu, bit32.band(cLo, 0xFFFFFFFF), bit32.band(mLo, 0xFFFFFFFF), false)
	end)

	-- Mark childSignaledCond when a child signals/broadcasts any condition variable
	regSym("pthread_cond_signal", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(cLo, 0xFFFFFFFF)
		local rec = sync.condTable[addr]
		if rec == nil then
			rec = { clockId = 0, signalCount = 0, broadcastCount = 0, destroyed = false }
			sync.condTable[addr] = rec
		end
		rec.signalCount += 1
		if st.inCoopChild then
			st.childSignaledCond = true
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_cond_broadcast", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(cLo, 0xFFFFFFFF)
		local rec = sync.condTable[addr]
		if rec == nil then
			rec = { clockId = 0, signalCount = 0, broadcastCount = 0, destroyed = false }
			sync.condTable[addr] = rec
		end
		rec.broadcastCount += 1
		if st.inCoopChild then
			st.childSignaledCond = true
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("_ZNSt6__ndk118condition_variable10notify_oneEv", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(cLo, 0xFFFFFFFF)
		local rec = sync.condTable[addr]
		if rec == nil then
			rec = { clockId = 0, signalCount = 0, broadcastCount = 0, destroyed = false }
			sync.condTable[addr] = rec
		end
		rec.signalCount += 1
		if st.inCoopChild then
			st.childSignaledCond = true
		end
	end)

	regSym("_ZNSt6__ndk118condition_variable10notify_allEv", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(cLo, 0xFFFFFFFF)
		local rec = sync.condTable[addr]
		if rec == nil then
			rec = { clockId = 0, signalCount = 0, broadcastCount = 0, destroyed = false }
			sync.condTable[addr] = rec
		end
		rec.broadcastCount += 1
		if st.inCoopChild then
			st.childSignaledCond = true
		end
	end)

	-- 5. Controlled guest process exit (`_exit`, `exit`)
	local function handleControlledExit(cpu: CpuState)
		local code = AArch64Cpu.getW(cpu, 0)
		local signed = if code >= 0x80000000 then code - 4294967296 else code
		st.exited = true
		st.exitCode = signed
		error(string.format("CONTROLLED_GUEST_EXIT: code=%d", signed))
	end
	regSym("_exit", handleControlledExit)
	regSym("exit", handleControlledExit)
end

-- Opt-in Session 60 Cooperative JobBarn Worker Priming & CondVar Draining (`enableS60JobBarnDrain = true`)
function CoopLooper.registerS60JobBarnHandlers(
	st: CoopLooperState,
	sync: SyncState,
	symHandlers: { [string]: (CpuState) -> () },
	regSym: (string, (CpuState) -> ()) -> ()
)
	st.enableS60JobBarnDrain = true
	local prevSelf = symHandlers["pthread_self"]
	local prevCreate = symHandlers["pthread_create"]
	local prevCondWait = symHandlers["pthread_cond_wait"]
	local prevCondSig = symHandlers["pthread_cond_signal"]
	local prevCondBcast = symHandlers["pthread_cond_broadcast"]
	local prevMutexUnlock = symHandlers["pthread_mutex_unlock"]

	regSym("pthread_self", function(cpu: CpuState)
		if st.inCoopChild and st.activeTask ~= nil then
			AArch64Cpu.setX(cpu, 0, st.activeTask.handleVa, 0)
			return
		end
		if prevSelf ~= nil then
			prevSelf(cpu)
		end
	end)

	regSym("pthread_create", function(cpu: CpuState)
		if prevCreate ~= nil then
			prevCreate(cpu)
		end
		local retW0 = AArch64Cpu.getW(cpu, 0)
		if retW0 == 0 and not st.inCoopChild and #st.tasks > 0 then
			local task = st.tasks[#st.tasks]
			-- Prime JobBarn worker threads (`0x02A46998`) or any non-ALooper worker on isolated 512 KiB stacks
			if task.startRva == JOBBARN_THREAD_TRAMP_RVA and st.s60StackSlot < ErrnoDefs.S60_WORKER_STACK_SLOTS then
				local slot = st.s60StackSlot
				st.s60StackSlot += 1
				task.stackBase = ErrnoDefs.S60_WORKER_STACK_BASE + slot * ErrnoDefs.S60_WORKER_STACK_STRIDE
				task.stackTop = task.stackBase + ErrnoDefs.S60_WORKER_STACK_STRIDE - 0x100
				st.coopPrimedCount += 1
				stepWorkerCoroutine(st, sync, cpu, task)
				AArch64Cpu.setW(cpu, 0, 0)
			end
		end
	end)

	regSym("pthread_cond_wait", function(cpu: CpuState)
		if st.inCoopChild and st.activeTask ~= nil then
			local cLo, _ = AArch64Cpu.getX(cpu, 0)
			local mLo, _ = AArch64Cpu.getX(cpu, 1)
			local condAddr = bit32.band(cLo, 0xFFFFFFFF)
			local mtxAddr = bit32.band(mLo, 0xFFFFFFFF)
			local mrec = sync.mutexTable[mtxAddr]
			local savedRec = 1
			local savedOwner = PID_CONST
			if mrec ~= nil and mrec.locked then
				savedRec = mrec.recursionCount
				savedOwner = mrec.ownerTid
				mrec.locked = false
				mrec.recursionCount = 0
				mrec.ownerTid = 0
				AArch64Cpu.storeU32(cpu, mtxAddr, bit32.lshift(bit32.band(mrec.mutexType, 0x3), 14))
			end
			local task = st.activeTask
			task.savedCtx = saveCpuContext(cpu)
			task.waitingCondVa = condAddr
			task.waitingMtxVa = mtxAddr
			task.waitingMtxRec = savedRec
			task.waitingMtxOwner = savedOwner
			st.coopCondYieldCount += 1
			coroutine.yield(COOP_COND_YIELD_TOKEN)
			return
		end
		if prevCondWait ~= nil then
			prevCondWait(cpu)
		end
	end)

	local function wakeWaiters(condAddr: number, wakeAll: boolean)
		for i = 1, #st.tasks do
			local task = st.tasks[i]
			if task.state == "STOPPED_AT_WAIT" and task.waitingCondVa == condAddr then
				task.state = "READY"
				st.coopCondWakeCount += 1
				if not wakeAll then
					break
				end
			end
		end
	end

	regSym("pthread_cond_signal", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local condAddr = bit32.band(cLo, 0xFFFFFFFF)
		if prevCondSig ~= nil then
			prevCondSig(cpu)
		end
		wakeWaiters(condAddr, false)
		CoopLooper.drainReadyWorkers(st, sync, cpu, 64)
	end)

	regSym("pthread_cond_broadcast", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local condAddr = bit32.band(cLo, 0xFFFFFFFF)
		if prevCondBcast ~= nil then
			prevCondBcast(cpu)
		end
		wakeWaiters(condAddr, true)
		CoopLooper.drainReadyWorkers(st, sync, cpu, 64)
	end)

	regSym("pthread_mutex_unlock", function(cpu: CpuState)
		if prevMutexUnlock ~= nil then
			prevMutexUnlock(cpu)
		end
		CoopLooper.drainReadyWorkers(st, sync, cpu, 64)
	end)
end

function CoopLooper.primeTaskForTest(st: CoopLooperState, sync: SyncState, cpu: CpuState, task: CoopTask): boolean
	if st.s60StackSlot < ErrnoDefs.S60_WORKER_STACK_SLOTS then
		local slot = st.s60StackSlot
		st.s60StackSlot += 1
		task.stackBase = ErrnoDefs.S60_WORKER_STACK_BASE + slot * ErrnoDefs.S60_WORKER_STACK_STRIDE
		task.stackTop = task.stackBase + ErrnoDefs.S60_WORKER_STACK_STRIDE - 0x100
	end
	st.coopPrimedCount += 1
	return stepWorkerCoroutine(st, sync, cpu, task)
end

return CoopLooper
