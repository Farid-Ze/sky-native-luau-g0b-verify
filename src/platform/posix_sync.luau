--!strict
--!native
--!optimize 2

--[[
	src/platform/posix_sync.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Stateful single-threaded cooperative POSIX & Android NDK libc++ synchronization, TLS,
	assertion-preserving `pthread_kill`, `pthread_once` (invoking guest `init_routine` via
	`AArch64Cpu.callIndirect`), and cooperative single-thread ARM64 atomic RMW / LL-SC helpers
	at synthetic RVAs `0x7F100000..0x7F10003F`.
	ZERO stateless no-ops, ZERO host OS calls, strictly fail-closed on cooperative deadlocks.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local Int64 = require("../vm/int64")
local ErrnoDefs = require("./errno_defs")

type CpuState = AArch64Cpu.CpuState

export type MutexRecord = {
	mutexType: number, -- 0=NORMAL, 1=RECURSIVE, 2=ERRORCHECK
	locked: boolean,
	ownerTid: number,
	recursionCount: number,
	destroyed: boolean,
}

export type RwlockRecord = {
	readerCount: number,
	writerLocked: boolean,
	destroyed: boolean,
}

export type CondRecord = {
	clockId: number,
	signalCount: number,
	broadcastCount: number,
	destroyed: boolean,
}

export type TlsSlot = {
	allocated: boolean,
	dtorLo: number,
	dtorHi: number,
	valLo: number,
	valHi: number,
}

export type SyncState = {
	mainThreadHandle: number,
	mainTid: number,
	threadName: string,
	mutexAttrs: { [number]: number },
	mutexTable: { [number]: MutexRecord },
	rwlockTable: { [number]: RwlockRecord },
	condAttrs: { [number]: number },
	condTable: { [number]: CondRecord },
	tlsKeys: { TlsSlot },
	exclusiveMonitorValid: boolean,
	exclusiveAddr: number,
	exclusiveSize: number,
	exclusiveValLo: number,
	exclusiveValHi: number,
	onceExecutedCount: number,
	atomicOpCount: number,
	threadNiceValues: { [string]: number },
	lastSetPriority: number,
	onlineCpuMask: number,
	threadAffinityMask: number,
}

local PTHREAD_MUTEX_NORMAL = 0
local PTHREAD_MUTEX_RECURSIVE = 1
local PTHREAD_MUTEX_ERRORCHECK = 2
local MAX_TLS_KEYS = 128
local SENTINEL_RET = 0x7FFF0000

local PosixSync = {}

PosixSync.PTHREAD_MUTEX_NORMAL = PTHREAD_MUTEX_NORMAL
PosixSync.PTHREAD_MUTEX_RECURSIVE = PTHREAD_MUTEX_RECURSIVE
PosixSync.PTHREAD_MUTEX_ERRORCHECK = PTHREAD_MUTEX_ERRORCHECK

-- Synthetic helper RVAs (`0x7F100000..0x7F10003F`) for ARM64 outline atomics
PosixSync.ATOMIC_CAS_B = 0x7F100000
PosixSync.ATOMIC_CAS_H = 0x7F100001
PosixSync.ATOMIC_CAS_W = 0x7F100002
PosixSync.ATOMIC_CAS_X = 0x7F100003
PosixSync.ATOMIC_LDADD_B = 0x7F100004
PosixSync.ATOMIC_LDADD_H = 0x7F100005
PosixSync.ATOMIC_LDADD_W = 0x7F100006
PosixSync.ATOMIC_LDADD_X = 0x7F100007
PosixSync.ATOMIC_SWP_B = 0x7F100008
PosixSync.ATOMIC_SWP_H = 0x7F100009
PosixSync.ATOMIC_SWP_W = 0x7F10000A
PosixSync.ATOMIC_SWP_X = 0x7F10000B
PosixSync.ATOMIC_LDXR_B_X1 = 0x7F100010
PosixSync.ATOMIC_LDXR_H_X1 = 0x7F100011
PosixSync.ATOMIC_LDXR_W_X1 = 0x7F100012
PosixSync.ATOMIC_LDXR_X_X1 = 0x7F100013
PosixSync.ATOMIC_LDXR_B_X2 = 0x7F100014
PosixSync.ATOMIC_LDXR_H_X2 = 0x7F100015
PosixSync.ATOMIC_LDXR_W_X2 = 0x7F100016
PosixSync.ATOMIC_LDXR_X_X2 = 0x7F100017
PosixSync.ATOMIC_STXR_B_W17_W1_X2 = 0x7F100018
PosixSync.ATOMIC_STXR_W_W17_W1_X2 = 0x7F100019
PosixSync.ATOMIC_STXR_X_W17_X1_X2 = 0x7F10001A
PosixSync.ATOMIC_STXR_B_W15_W17_X1 = 0x7F10001B
PosixSync.ATOMIC_STXR_H_W15_W17_X1 = 0x7F10001C
PosixSync.ATOMIC_STXR_W_W15_W17_X1 = 0x7F10001D
PosixSync.ATOMIC_STXR_X_W15_X17_X1 = 0x7F10001E
PosixSync.ATOMIC_STXR_B_W17_W16_X1 = 0x7F10001F
PosixSync.ATOMIC_STXR_W_W17_W16_X1 = 0x7F100020
PosixSync.ATOMIC_CLREX = 0x7F100021

function PosixSync.new(): SyncState
	local keys: { TlsSlot } = table.create(MAX_TLS_KEYS)
	for i = 1, MAX_TLS_KEYS do
		keys[i] = {
			allocated = false,
			dtorLo = 0,
			dtorHi = 0,
			valLo = 0,
			valHi = 0,
		}
	end
	return {
		mainThreadHandle = ErrnoDefs.PTHREAD_SELF_HANDLE,
		mainTid = 1001,
		threadName = "main",
		mutexAttrs = {},
		mutexTable = {},
		rwlockTable = {},
		condAttrs = {},
		condTable = {},
		tlsKeys = keys,
		exclusiveMonitorValid = false,
		exclusiveAddr = 0,
		exclusiveSize = 0,
		exclusiveValLo = 0,
		exclusiveValHi = 0,
		onceExecutedCount = 0,
		atomicOpCount = 0,
		threadNiceValues = {},
		lastSetPriority = 0,
		onlineCpuMask = 0x3F,
		threadAffinityMask = 0x3F,
	}
end

function PosixSync.getPriority(st: SyncState, which: number, who: number): number
	local effWho = if who == 0 then st.mainTid else who
	local key = string.format("%d:%d", which, effWho)
	local v = st.threadNiceValues[key]
	return if v ~= nil then v else 0
end

local function isMainThread(st: SyncState, lo: number, hi: number): boolean
	return hi == 0 and bit32.band(lo, 0xFFFFFFFF) == st.mainThreadHandle
end

local function getOrAutoInitMutex(st: SyncState, addr: number, defaultType: number): MutexRecord
	local rec = st.mutexTable[addr]
	if rec == nil then
		-- Handles static `PTHREAD_MUTEX_INITIALIZER` / zero-initialized `std::mutex`
		rec = {
			mutexType = defaultType,
			locked = false,
			ownerTid = 0,
			recursionCount = 0,
			destroyed = false,
		}
		st.mutexTable[addr] = rec
	end
	return rec
end

local function getOrAutoInitRwlock(st: SyncState, addr: number): RwlockRecord
	local rec = st.rwlockTable[addr]
	if rec == nil then
		rec = {
			readerCount = 0,
			writerLocked = false,
			destroyed = false,
		}
		st.rwlockTable[addr] = rec
	end
	return rec
end

local function getOrAutoInitCond(st: SyncState, addr: number): CondRecord
	local rec = st.condTable[addr]
	if rec == nil then
		rec = {
			clockId = 0,
			signalCount = 0,
			broadcastCount = 0,
			destroyed = false,
		}
		st.condTable[addr] = rec
	end
	return rec
end

local function writeMutexStateWord(cpu: CpuState, addr: number, rec: MutexRecord)
	-- Low byte reflects lock count/type deterministically in guest 40-byte Bionic `pthread_mutex_t`
	local word = bit32.bor(
		bit32.lshift(bit32.band(rec.mutexType, 0x3), 14),
		if rec.locked then bit32.band(rec.recursionCount, 0x3FFF) else 0
	)
	AArch64Cpu.storeU32(cpu, addr, word)
end

local function lockMutexCore(cpu: CpuState, st: SyncState, addr: number, defaultType: number, isCppStd: boolean): number
	local rec = getOrAutoInitMutex(st, addr, defaultType)
	if rec.destroyed then
		if isCppStd then
			error(string.format("FAIL_CLOSED_COOP_MUTEX_DESTROYED: addr=0x%08X", addr))
		end
		return ErrnoDefs.EINVAL
	end
	if not rec.locked then
		rec.locked = true
		rec.ownerTid = st.mainTid
		rec.recursionCount = 1
		writeMutexStateWord(cpu, addr, rec)
		return 0
	end
	if rec.mutexType == PTHREAD_MUTEX_RECURSIVE then
		rec.recursionCount += 1
		writeMutexStateWord(cpu, addr, rec)
		return 0
	elseif rec.mutexType == PTHREAD_MUTEX_ERRORCHECK and not isCppStd then
		return ErrnoDefs.EDEADLK
	else
		error(string.format("FAIL_CLOSED_COOP_MUTEX_DEADLOCK: addr=0x%08X type=%d", addr, rec.mutexType))
	end
end

local function tryLockMutexCore(cpu: CpuState, st: SyncState, addr: number, defaultType: number): number
	local rec = getOrAutoInitMutex(st, addr, defaultType)
	if rec.destroyed then
		return ErrnoDefs.EINVAL
	end
	if not rec.locked then
		rec.locked = true
		rec.ownerTid = st.mainTid
		rec.recursionCount = 1
		writeMutexStateWord(cpu, addr, rec)
		return 0
	end
	if rec.mutexType == PTHREAD_MUTEX_RECURSIVE then
		rec.recursionCount += 1
		writeMutexStateWord(cpu, addr, rec)
		return 0
	end
	return ErrnoDefs.EBUSY
end

local function unlockMutexCore(cpu: CpuState, st: SyncState, addr: number, defaultType: number, isCppStd: boolean): number
	local rec = getOrAutoInitMutex(st, addr, defaultType)
	if rec.destroyed then
		if isCppStd then
			error(string.format("FAIL_CLOSED_COOP_MUTEX_DESTROYED: addr=0x%08X", addr))
		end
		return ErrnoDefs.EINVAL
	end
	if not rec.locked or rec.ownerTid ~= st.mainTid or rec.recursionCount <= 0 then
		if isCppStd then
			error(string.format("FAIL_CLOSED_COOP_MUTEX_UNLOCK_NOT_OWNED: addr=0x%08X", addr))
		end
		return ErrnoDefs.EPERM
	end
	rec.recursionCount -= 1
	if rec.recursionCount == 0 then
		rec.locked = false
		rec.ownerTid = 0
	end
	writeMutexStateWord(cpu, addr, rec)
	return 0
end

local function zeroSpan(cpu: CpuState, addr: number, byteLen: number)
	for i = 0, byteLen - 4, 4 do
		AArch64Cpu.storeU32(cpu, addr + i, 0)
	end
end

function PosixSync.registerHandlers(
	st: SyncState,
	regSym: (string, (CpuState) -> ()) -> (),
	regRva: (number, (CpuState) -> ()) -> ()
)
	-- Thread identity & assertion signal trap
	regSym("pthread_self", function(cpu: CpuState)
		AArch64Cpu.setX(cpu, 0, st.mainThreadHandle, 0)
	end)

	regSym("pthread_equal", function(cpu: CpuState)
		local aLo, aHi = AArch64Cpu.getX(cpu, 0)
		local bLo, bHi = AArch64Cpu.getX(cpu, 1)
		AArch64Cpu.setW(cpu, 0, if aLo == bLo and aHi == bHi then 1 else 0)
	end)

	regSym("pthread_setname_np", function(cpu: CpuState)
		local thLo, thHi = AArch64Cpu.getX(cpu, 0)
		local nameLo, nameHi = AArch64Cpu.getX(cpu, 1)
		if not isMainThread(st, thLo, thHi) then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.ESRCH)
			return
		end
		local name = ErrnoDefs.readGuestCStr(cpu, nameLo, nameHi, 256)
		if name == nil then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		if #name > 15 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.ERANGE)
			return
		end
		st.threadName = name
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_getname_np", function(cpu: CpuState)
		local thLo, thHi = AArch64Cpu.getX(cpu, 0)
		local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
		local lenLo, lenHi = AArch64Cpu.getX(cpu, 2)
		if not isMainThread(st, thLo, thHi) then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.ESRCH)
			return
		end
		local cap = if lenHi > 0 then 0xFFFFFFFF else lenLo
		if (bufLo == 0 and bufHi == 0) or cap < #st.threadName + 1 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.ERANGE)
			return
		end
		local dst = bit32.band(bufLo, 0xFFFFFFFF)
		for i = 1, #st.threadName do
			AArch64Cpu.storeU8(cpu, dst + i - 1, string.byte(st.threadName, i))
		end
		AArch64Cpu.storeU8(cpu, dst + #st.threadName, 0)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_kill", function(cpu: CpuState)
		local thLo, thHi = AArch64Cpu.getX(cpu, 0)
		local sig = AArch64Cpu.getW(cpu, 1)
		if not isMainThread(st, thLo, thHi) then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.ESRCH)
			return
		end
		if sig == 0 then
			-- POSIX liveness probe only
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local signedSig = if sig >= 0x80000000 then sig - 4294967296 else sig
		error(string.format("FAIL_CLOSED_GUEST_PTHREAD_KILL_TRAP: thread=0x%08X sig=%d", bit32.band(thLo, 0xFFFFFFFF), signedSig))
	end)

	-- pthread_mutexattr_*
	regSym("pthread_mutexattr_init", function(cpu: CpuState)
		local aLo, aHi = AArch64Cpu.getX(cpu, 0)
		if aLo == 0 and aHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(aLo, 0xFFFFFFFF)
		st.mutexAttrs[addr] = PTHREAD_MUTEX_NORMAL
		AArch64Cpu.storeU32(cpu, addr, PTHREAD_MUTEX_NORMAL)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_mutexattr_destroy", function(cpu: CpuState)
		local aLo, aHi = AArch64Cpu.getX(cpu, 0)
		if aLo == 0 and aHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		st.mutexAttrs[bit32.band(aLo, 0xFFFFFFFF)] = nil
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_mutexattr_settype", function(cpu: CpuState)
		local aLo, aHi = AArch64Cpu.getX(cpu, 0)
		local typ = AArch64Cpu.getW(cpu, 1)
		if (aLo == 0 and aHi == 0) or (typ ~= PTHREAD_MUTEX_NORMAL and typ ~= PTHREAD_MUTEX_RECURSIVE and typ ~= PTHREAD_MUTEX_ERRORCHECK) then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(aLo, 0xFFFFFFFF)
		st.mutexAttrs[addr] = typ
		AArch64Cpu.storeU32(cpu, addr, typ)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- pthread_mutex_*
	regSym("pthread_mutex_init", function(cpu: CpuState)
		local mLo, mHi = AArch64Cpu.getX(cpu, 0)
		local aLo, aHi = AArch64Cpu.getX(cpu, 1)
		if mLo == 0 and mHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(mLo, 0xFFFFFFFF)
		local typ = PTHREAD_MUTEX_NORMAL
		if aLo ~= 0 or aHi ~= 0 then
			local attrAddr = bit32.band(aLo, 0xFFFFFFFF)
			local stored = st.mutexAttrs[attrAddr]
			if stored ~= nil then
				typ = stored
			else
				typ = bit32.band(AArch64Cpu.loadU32(cpu, attrAddr), 0x3)
			end
		end
		local rec: MutexRecord = {
			mutexType = typ,
			locked = false,
			ownerTid = 0,
			recursionCount = 0,
			destroyed = false,
		}
		st.mutexTable[addr] = rec
		zeroSpan(cpu, addr, 40)
		writeMutexStateWord(cpu, addr, rec)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_mutex_destroy", function(cpu: CpuState)
		local mLo, mHi = AArch64Cpu.getX(cpu, 0)
		if mLo == 0 and mHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(mLo, 0xFFFFFFFF)
		local rec = st.mutexTable[addr]
		if rec ~= nil then
			if rec.locked then
				AArch64Cpu.setW(cpu, 0, ErrnoDefs.EBUSY)
				return
			end
			rec.destroyed = true
		end
		AArch64Cpu.storeU32(cpu, addr, 0xDEADBEEF)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_mutex_lock", function(cpu: CpuState)
		local mLo, mHi = AArch64Cpu.getX(cpu, 0)
		if mLo == 0 and mHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local rc = lockMutexCore(cpu, st, bit32.band(mLo, 0xFFFFFFFF), PTHREAD_MUTEX_NORMAL, false)
		AArch64Cpu.setW(cpu, 0, rc)
	end)

	regSym("pthread_mutex_trylock", function(cpu: CpuState)
		local mLo, mHi = AArch64Cpu.getX(cpu, 0)
		if mLo == 0 and mHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local rc = tryLockMutexCore(cpu, st, bit32.band(mLo, 0xFFFFFFFF), PTHREAD_MUTEX_NORMAL)
		AArch64Cpu.setW(cpu, 0, rc)
	end)

	regSym("pthread_mutex_unlock", function(cpu: CpuState)
		local mLo, mHi = AArch64Cpu.getX(cpu, 0)
		if mLo == 0 and mHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local rc = unlockMutexCore(cpu, st, bit32.band(mLo, 0xFFFFFFFF), PTHREAD_MUTEX_NORMAL, false)
		AArch64Cpu.setW(cpu, 0, rc)
	end)

	-- Android NDK libc++ std::__ndk1::mutex & recursive_mutex
	regSym("_ZNSt6__ndk15mutex4lockEv", function(cpu: CpuState)
		local mLo, _ = AArch64Cpu.getX(cpu, 0)
		lockMutexCore(cpu, st, bit32.band(mLo, 0xFFFFFFFF), PTHREAD_MUTEX_NORMAL, true)
	end)

	regSym("_ZNSt6__ndk15mutex8try_lockEv", function(cpu: CpuState)
		local mLo, _ = AArch64Cpu.getX(cpu, 0)
		local rc = tryLockMutexCore(cpu, st, bit32.band(mLo, 0xFFFFFFFF), PTHREAD_MUTEX_NORMAL)
		AArch64Cpu.setW(cpu, 0, if rc == 0 then 1 else 0)
	end)

	regSym("_ZNSt6__ndk15mutex6unlockEv", function(cpu: CpuState)
		local mLo, _ = AArch64Cpu.getX(cpu, 0)
		unlockMutexCore(cpu, st, bit32.band(mLo, 0xFFFFFFFF), PTHREAD_MUTEX_NORMAL, true)
	end)

	regSym("_ZNSt6__ndk15mutexD1Ev", function(cpu: CpuState)
		local mLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(mLo, 0xFFFFFFFF)
		local rec = st.mutexTable[addr]
		if rec ~= nil then
			if rec.locked then
				error(string.format("FAIL_CLOSED_COOP_MUTEX_DESTROY_BUSY: addr=0x%08X", addr))
			end
			rec.destroyed = true
		end
		AArch64Cpu.storeU32(cpu, addr, 0)
	end)

	regSym("_ZNSt6__ndk115recursive_mutexC1Ev", function(cpu: CpuState)
		local mLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(mLo, 0xFFFFFFFF)
		local rec: MutexRecord = {
			mutexType = PTHREAD_MUTEX_RECURSIVE,
			locked = false,
			ownerTid = 0,
			recursionCount = 0,
			destroyed = false,
		}
		st.mutexTable[addr] = rec
		zeroSpan(cpu, addr, 40)
		writeMutexStateWord(cpu, addr, rec)
	end)

	regSym("_ZNSt6__ndk115recursive_mutex4lockEv", function(cpu: CpuState)
		local mLo, _ = AArch64Cpu.getX(cpu, 0)
		lockMutexCore(cpu, st, bit32.band(mLo, 0xFFFFFFFF), PTHREAD_MUTEX_RECURSIVE, true)
	end)

	regSym("_ZNSt6__ndk115recursive_mutex8try_lockEv", function(cpu: CpuState)
		local mLo, _ = AArch64Cpu.getX(cpu, 0)
		local rc = tryLockMutexCore(cpu, st, bit32.band(mLo, 0xFFFFFFFF), PTHREAD_MUTEX_RECURSIVE)
		AArch64Cpu.setW(cpu, 0, if rc == 0 then 1 else 0)
	end)

	regSym("_ZNSt6__ndk115recursive_mutex6unlockEv", function(cpu: CpuState)
		local mLo, _ = AArch64Cpu.getX(cpu, 0)
		unlockMutexCore(cpu, st, bit32.band(mLo, 0xFFFFFFFF), PTHREAD_MUTEX_RECURSIVE, true)
	end)

	regSym("_ZNSt6__ndk115recursive_mutexD1Ev", function(cpu: CpuState)
		local mLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(mLo, 0xFFFFFFFF)
		local rec = st.mutexTable[addr]
		if rec ~= nil then
			if rec.locked then
				error(string.format("FAIL_CLOSED_COOP_MUTEX_DESTROY_BUSY: addr=0x%08X", addr))
			end
			rec.destroyed = true
		end
		AArch64Cpu.storeU32(cpu, addr, 0)
	end)

	-- pthread_rwlock_* & libc++ __shared_mutex_base
	local function writeRwWord(cpu: CpuState, addr: number, rec: RwlockRecord)
		local w = if rec.writerLocked then 0x80000000 else bit32.band(rec.readerCount, 0x7FFFFFFF)
		AArch64Cpu.storeU32(cpu, addr, w)
	end

	regSym("pthread_rwlock_init", function(cpu: CpuState)
		local rLo, rHi = AArch64Cpu.getX(cpu, 0)
		if rLo == 0 and rHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(rLo, 0xFFFFFFFF)
		local rec: RwlockRecord = { readerCount = 0, writerLocked = false, destroyed = false }
		st.rwlockTable[addr] = rec
		zeroSpan(cpu, addr, 56)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_rwlock_destroy", function(cpu: CpuState)
		local rLo, rHi = AArch64Cpu.getX(cpu, 0)
		if rLo == 0 and rHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(rLo, 0xFFFFFFFF)
		local rec = st.rwlockTable[addr]
		if rec ~= nil then
			if rec.writerLocked or rec.readerCount > 0 then
				AArch64Cpu.setW(cpu, 0, ErrnoDefs.EBUSY)
				return
			end
			rec.destroyed = true
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_rwlock_rdlock", function(cpu: CpuState)
		local rLo, rHi = AArch64Cpu.getX(cpu, 0)
		if rLo == 0 and rHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(rLo, 0xFFFFFFFF)
		local rec = getOrAutoInitRwlock(st, addr)
		if rec.destroyed then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		if rec.writerLocked then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EDEADLK)
			return
		end
		rec.readerCount += 1
		writeRwWord(cpu, addr, rec)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_rwlock_tryrdlock", function(cpu: CpuState)
		local rLo, rHi = AArch64Cpu.getX(cpu, 0)
		if rLo == 0 and rHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(rLo, 0xFFFFFFFF)
		local rec = getOrAutoInitRwlock(st, addr)
		if rec.destroyed then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		if rec.writerLocked then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EBUSY)
			return
		end
		rec.readerCount += 1
		writeRwWord(cpu, addr, rec)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_rwlock_wrlock", function(cpu: CpuState)
		local rLo, rHi = AArch64Cpu.getX(cpu, 0)
		if rLo == 0 and rHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(rLo, 0xFFFFFFFF)
		local rec = getOrAutoInitRwlock(st, addr)
		if rec.destroyed then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		if rec.writerLocked or rec.readerCount > 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EDEADLK)
			return
		end
		rec.writerLocked = true
		writeRwWord(cpu, addr, rec)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_rwlock_trywrlock", function(cpu: CpuState)
		local rLo, rHi = AArch64Cpu.getX(cpu, 0)
		if rLo == 0 and rHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(rLo, 0xFFFFFFFF)
		local rec = getOrAutoInitRwlock(st, addr)
		if rec.destroyed then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		if rec.writerLocked or rec.readerCount > 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EBUSY)
			return
		end
		rec.writerLocked = true
		writeRwWord(cpu, addr, rec)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_rwlock_unlock", function(cpu: CpuState)
		local rLo, rHi = AArch64Cpu.getX(cpu, 0)
		if rLo == 0 and rHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(rLo, 0xFFFFFFFF)
		local rec = getOrAutoInitRwlock(st, addr)
		if rec.writerLocked then
			rec.writerLocked = false
			writeRwWord(cpu, addr, rec)
			AArch64Cpu.setW(cpu, 0, 0)
		elseif rec.readerCount > 0 then
			rec.readerCount -= 1
			writeRwWord(cpu, addr, rec)
			AArch64Cpu.setW(cpu, 0, 0)
		else
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EPERM)
		end
	end)

	regSym("_ZNSt6__ndk119__shared_mutex_baseC1Ev", function(cpu: CpuState)
		local rLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(rLo, 0xFFFFFFFF)
		st.rwlockTable[addr] = { readerCount = 0, writerLocked = false, destroyed = false }
		zeroSpan(cpu, addr, 144)
	end)

	regSym("_ZNSt6__ndk119__shared_mutex_base4lockEv", function(cpu: CpuState)
		local rLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(rLo, 0xFFFFFFFF)
		local rec = getOrAutoInitRwlock(st, addr)
		if rec.writerLocked or rec.readerCount > 0 then
			error(string.format("FAIL_CLOSED_COOP_RWLOCK_DEADLOCK: wrlock addr=0x%08X", addr))
		end
		rec.writerLocked = true
		writeRwWord(cpu, addr, rec)
	end)

	regSym("_ZNSt6__ndk119__shared_mutex_base6unlockEv", function(cpu: CpuState)
		local rLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(rLo, 0xFFFFFFFF)
		local rec = getOrAutoInitRwlock(st, addr)
		if not rec.writerLocked then
			error(string.format("FAIL_CLOSED_COOP_RWLOCK_UNLOCK_NOT_OWNED: addr=0x%08X", addr))
		end
		rec.writerLocked = false
		writeRwWord(cpu, addr, rec)
	end)

	regSym("_ZNSt6__ndk119__shared_mutex_base11lock_sharedEv", function(cpu: CpuState)
		local rLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(rLo, 0xFFFFFFFF)
		local rec = getOrAutoInitRwlock(st, addr)
		if rec.writerLocked then
			error(string.format("FAIL_CLOSED_COOP_RWLOCK_DEADLOCK: rdlock addr=0x%08X", addr))
		end
		rec.readerCount += 1
		writeRwWord(cpu, addr, rec)
	end)

	regSym("_ZNSt6__ndk119__shared_mutex_base13unlock_sharedEv", function(cpu: CpuState)
		local rLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(rLo, 0xFFFFFFFF)
		local rec = getOrAutoInitRwlock(st, addr)
		if rec.readerCount <= 0 then
			error(string.format("FAIL_CLOSED_COOP_RWLOCK_UNLOCK_NOT_OWNED: shared addr=0x%08X", addr))
		end
		rec.readerCount -= 1
		writeRwWord(cpu, addr, rec)
	end)

	-- Condition variables (wait strictly FAILS CLOSED in single-threaded cooperative VM!)
	regSym("pthread_condattr_init", function(cpu: CpuState)
		local aLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(aLo, 0xFFFFFFFF)
		st.condAttrs[addr] = 0
		AArch64Cpu.storeU32(cpu, addr, 0)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_condattr_destroy", function(cpu: CpuState)
		local aLo, _ = AArch64Cpu.getX(cpu, 0)
		st.condAttrs[bit32.band(aLo, 0xFFFFFFFF)] = nil
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_condattr_setclock", function(cpu: CpuState)
		local aLo, _ = AArch64Cpu.getX(cpu, 0)
		local clk = AArch64Cpu.getW(cpu, 1)
		if clk ~= 0 and clk ~= 1 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(aLo, 0xFFFFFFFF)
		st.condAttrs[addr] = clk
		AArch64Cpu.storeU32(cpu, addr, clk)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_cond_init", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local aLo, aHi = AArch64Cpu.getX(cpu, 1)
		local addr = bit32.band(cLo, 0xFFFFFFFF)
		local clk = if (aLo ~= 0 or aHi ~= 0) then (st.condAttrs[bit32.band(aLo, 0xFFFFFFFF)] or 0) else 0
		st.condTable[addr] = { clockId = clk, signalCount = 0, broadcastCount = 0, destroyed = false }
		zeroSpan(cpu, addr, 48)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_cond_destroy", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local addr = bit32.band(cLo, 0xFFFFFFFF)
		local rec = st.condTable[addr]
		if rec ~= nil then
			rec.destroyed = true
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_cond_signal", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local rec = getOrAutoInitCond(st, bit32.band(cLo, 0xFFFFFFFF))
		rec.signalCount += 1
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_cond_broadcast", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local rec = getOrAutoInitCond(st, bit32.band(cLo, 0xFFFFFFFF))
		rec.broadcastCount += 1
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	local function trapCondWait(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local lrLo, _ = AArch64Cpu.getX(cpu, 30)
		error(string.format("FAIL_CLOSED_COOP_COND_WAIT_BLOCKED: cond=0x%08X lr=0x%08X", bit32.band(cLo, 0xFFFFFFFF), bit32.band(lrLo, 0xFFFFFFFF)))
	end
	regSym("pthread_cond_wait", trapCondWait)
	regSym("pthread_cond_timedwait", trapCondWait)
	regSym("_ZNSt6__ndk118condition_variable4waitERNS_11unique_lockINS_5mutexEEE", trapCondWait)
	regSym(
		"_ZNSt6__ndk118condition_variable15__do_timed_waitERNS_11unique_lockINS_5mutexEEENS_6chrono10time_pointINS5_12system_clockENS5_8durationIxNS_5ratioILl1ELl1000000000EEEEEEE",
		trapCondWait
	)

	regSym("_ZNSt6__ndk118condition_variable10notify_oneEv", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local rec = getOrAutoInitCond(st, bit32.band(cLo, 0xFFFFFFFF))
		rec.signalCount += 1
	end)

	regSym("_ZNSt6__ndk118condition_variable10notify_allEv", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local rec = getOrAutoInitCond(st, bit32.band(cLo, 0xFFFFFFFF))
		rec.broadcastCount += 1
	end)

	regSym("_ZNSt6__ndk118condition_variableD1Ev", function(cpu: CpuState)
		local cLo, _ = AArch64Cpu.getX(cpu, 0)
		local rec = st.condTable[bit32.band(cLo, 0xFFFFFFFF)]
		if rec ~= nil then
			rec.destroyed = true
		end
	end)

	-- pthread_once: actually invokes guest `init_routine` via `AArch64Cpu.callIndirect`
	regSym("pthread_once", function(cpu: CpuState)
		local onceLo, onceHi = AArch64Cpu.getX(cpu, 0)
		local initLo, initHi = AArch64Cpu.getX(cpu, 1)
		if (onceLo == 0 and onceHi == 0) or (initLo == 0 and initHi == 0) then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local addr = bit32.band(onceLo, 0xFFFFFFFF)
		local cur = AArch64Cpu.loadU32(cpu, addr)
		if cur == 2 then
			AArch64Cpu.setW(cpu, 0, 0)
			return
		elseif cur == 1 then
			error(string.format("FAIL_CLOSED_PTHREAD_ONCE_RECURSIVE: once=0x%08X", addr))
		elseif cur ~= 0 then
			error(string.format("FAIL_CLOSED_PTHREAD_ONCE_CORRUPT: once=0x%08X state=0x%08X", addr, cur))
		end
		AArch64Cpu.storeU32(cpu, addr, 1)
		local savedLrLo, savedLrHi = AArch64Cpu.getX(cpu, 30)
		AArch64Cpu.callIndirect(cpu, initLo, initHi, SENTINEL_RET, 0)
		AArch64Cpu.setX(cpu, 30, savedLrLo, savedLrHi)
		AArch64Cpu.storeU32(cpu, addr, 2)
		st.onceExecutedCount += 1
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- POSIX 128-slot TLS (`pthread_key_*`, `pthread_{get,set}specific`)
	regSym("pthread_key_create", function(cpu: CpuState)
		local keyPtrLo, keyPtrHi = AArch64Cpu.getX(cpu, 0)
		local dtorLo, dtorHi = AArch64Cpu.getX(cpu, 1)
		if keyPtrLo == 0 and keyPtrHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		for i = 1, MAX_TLS_KEYS do
			local slot = st.tlsKeys[i]
			if not slot.allocated then
				slot.allocated = true
				slot.dtorLo = dtorLo
				slot.dtorHi = dtorHi
				slot.valLo = 0
				slot.valHi = 0
				-- 0-based key id written as u32
				AArch64Cpu.storeU32(cpu, bit32.band(keyPtrLo, 0xFFFFFFFF), i - 1)
				AArch64Cpu.setW(cpu, 0, 0)
				return
			end
		end
		AArch64Cpu.setW(cpu, 0, ErrnoDefs.EAGAIN)
	end)

	regSym("pthread_key_delete", function(cpu: CpuState)
		local key = AArch64Cpu.getW(cpu, 0)
		if key >= MAX_TLS_KEYS then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local slot = st.tlsKeys[key + 1]
		if not slot.allocated then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		slot.allocated = false
		slot.dtorLo = 0
		slot.dtorHi = 0
		slot.valLo = 0
		slot.valHi = 0
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("pthread_getspecific", function(cpu: CpuState)
		local key = AArch64Cpu.getW(cpu, 0)
		if key >= MAX_TLS_KEYS then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local slot = st.tlsKeys[key + 1]
		if not slot.allocated then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		AArch64Cpu.setX(cpu, 0, slot.valLo, slot.valHi)
	end)

	regSym("pthread_setspecific", function(cpu: CpuState)
		local key = AArch64Cpu.getW(cpu, 0)
		local valLo, valHi = AArch64Cpu.getX(cpu, 1)
		if key >= MAX_TLS_KEYS then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local slot = st.tlsKeys[key + 1]
		if not slot.allocated then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		slot.valLo = valLo
		slot.valHi = valHi
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- Cooperative single-thread ARM64 LSE & LL/SC atomic helpers (`0x7F100000..0x7F10003F`)
	regRva(PosixSync.ATOMIC_CAS_B, function(cpu: CpuState)
		local exp = bit32.band(AArch64Cpu.getW(cpu, 0), 0xFF)
		local des = bit32.band(AArch64Cpu.getW(cpu, 1), 0xFF)
		local addr, _ = AArch64Cpu.getX(cpu, 2)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local old = AArch64Cpu.loadU8(cpu, a)
		if old == exp then
			AArch64Cpu.storeU8(cpu, a, des)
		end
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
		AArch64Cpu.setW(cpu, 0, old)
	end)

	regRva(PosixSync.ATOMIC_CAS_H, function(cpu: CpuState)
		local exp = bit32.band(AArch64Cpu.getW(cpu, 0), 0xFFFF)
		local des = bit32.band(AArch64Cpu.getW(cpu, 1), 0xFFFF)
		local addr, _ = AArch64Cpu.getX(cpu, 2)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local old = AArch64Cpu.loadU16(cpu, a)
		if old == exp then
			AArch64Cpu.storeU16(cpu, a, des)
		end
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
		AArch64Cpu.setW(cpu, 0, old)
	end)

	regRva(PosixSync.ATOMIC_CAS_W, function(cpu: CpuState)
		local exp = AArch64Cpu.getW(cpu, 0)
		local des = AArch64Cpu.getW(cpu, 1)
		local addr, _ = AArch64Cpu.getX(cpu, 2)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local old = AArch64Cpu.loadU32(cpu, a)
		if old == exp then
			AArch64Cpu.storeU32(cpu, a, des)
		end
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
		AArch64Cpu.setW(cpu, 0, old)
	end)

	regRva(PosixSync.ATOMIC_CAS_X, function(cpu: CpuState)
		local expLo, expHi = AArch64Cpu.getX(cpu, 0)
		local desLo, desHi = AArch64Cpu.getX(cpu, 1)
		local addr, _ = AArch64Cpu.getX(cpu, 2)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local oldLo, oldHi = AArch64Cpu.loadU64(cpu, a)
		if oldLo == expLo and oldHi == expHi then
			AArch64Cpu.storeU64(cpu, a, desLo, desHi)
		end
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
		AArch64Cpu.setX(cpu, 0, oldLo, oldHi)
	end)

	regRva(PosixSync.ATOMIC_LDADD_B, function(cpu: CpuState)
		local add = bit32.band(AArch64Cpu.getW(cpu, 0), 0xFF)
		local addr, _ = AArch64Cpu.getX(cpu, 1)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local old = AArch64Cpu.loadU8(cpu, a)
		AArch64Cpu.storeU8(cpu, a, bit32.band(old + add, 0xFF))
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
		AArch64Cpu.setW(cpu, 0, old)
	end)

	regRva(PosixSync.ATOMIC_LDADD_H, function(cpu: CpuState)
		local add = bit32.band(AArch64Cpu.getW(cpu, 0), 0xFFFF)
		local addr, _ = AArch64Cpu.getX(cpu, 1)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local old = AArch64Cpu.loadU16(cpu, a)
		AArch64Cpu.storeU16(cpu, a, bit32.band(old + add, 0xFFFF))
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
		AArch64Cpu.setW(cpu, 0, old)
	end)

	regRva(PosixSync.ATOMIC_LDADD_W, function(cpu: CpuState)
		local add = AArch64Cpu.getW(cpu, 0)
		local addr, _ = AArch64Cpu.getX(cpu, 1)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local old = AArch64Cpu.loadU32(cpu, a)
		AArch64Cpu.storeU32(cpu, a, bit32.band(old + add, 0xFFFFFFFF))
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
		AArch64Cpu.setW(cpu, 0, old)
	end)

	regRva(PosixSync.ATOMIC_LDADD_X, function(cpu: CpuState)
		local addLo, addHi = AArch64Cpu.getX(cpu, 0)
		local addr, _ = AArch64Cpu.getX(cpu, 1)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local oldLo, oldHi = AArch64Cpu.loadU64(cpu, a)
		local sumLo, sumHi = Int64.add64(oldLo, oldHi, addLo, addHi)
		AArch64Cpu.storeU64(cpu, a, sumLo, sumHi)
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
		AArch64Cpu.setX(cpu, 0, oldLo, oldHi)
	end)

	regRva(PosixSync.ATOMIC_SWP_B, function(cpu: CpuState)
		local nv = bit32.band(AArch64Cpu.getW(cpu, 0), 0xFF)
		local addr, _ = AArch64Cpu.getX(cpu, 1)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local old = AArch64Cpu.loadU8(cpu, a)
		AArch64Cpu.storeU8(cpu, a, nv)
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
		AArch64Cpu.setW(cpu, 0, old)
	end)

	regRva(PosixSync.ATOMIC_SWP_H, function(cpu: CpuState)
		local nv = bit32.band(AArch64Cpu.getW(cpu, 0), 0xFFFF)
		local addr, _ = AArch64Cpu.getX(cpu, 1)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local old = AArch64Cpu.loadU16(cpu, a)
		AArch64Cpu.storeU16(cpu, a, nv)
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
		AArch64Cpu.setW(cpu, 0, old)
	end)

	regRva(PosixSync.ATOMIC_SWP_W, function(cpu: CpuState)
		local nv = AArch64Cpu.getW(cpu, 0)
		local addr, _ = AArch64Cpu.getX(cpu, 1)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local old = AArch64Cpu.loadU32(cpu, a)
		AArch64Cpu.storeU32(cpu, a, nv)
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
		AArch64Cpu.setW(cpu, 0, old)
	end)

	regRva(PosixSync.ATOMIC_SWP_X, function(cpu: CpuState)
		local nvLo, nvHi = AArch64Cpu.getX(cpu, 0)
		local addr, _ = AArch64Cpu.getX(cpu, 1)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local oldLo, oldHi = AArch64Cpu.loadU64(cpu, a)
		AArch64Cpu.storeU64(cpu, a, nvLo, nvHi)
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
		AArch64Cpu.setX(cpu, 0, oldLo, oldHi)
	end)

	local function doLdxr(cpu: CpuState, baseReg: number, width: number)
		local addr, _ = AArch64Cpu.getX(cpu, baseReg)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local lo = 0
		local hi = 0
		if width == 1 then
			lo = AArch64Cpu.loadU8(cpu, a)
			AArch64Cpu.setW(cpu, 0, lo)
		elseif width == 2 then
			lo = AArch64Cpu.loadU16(cpu, a)
			AArch64Cpu.setW(cpu, 0, lo)
		elseif width == 4 then
			lo = AArch64Cpu.loadU32(cpu, a)
			AArch64Cpu.setW(cpu, 0, lo)
		else
			lo, hi = AArch64Cpu.loadU64(cpu, a)
			AArch64Cpu.setX(cpu, 0, lo, hi)
		end
		st.exclusiveMonitorValid = true
		st.exclusiveAddr = a
		st.exclusiveSize = width
		st.exclusiveValLo = lo
		st.exclusiveValHi = hi
		st.atomicOpCount += 1
	end

	local function doStxr(cpu: CpuState, statusReg: number, valReg: number, baseReg: number, width: number)
		local addr, _ = AArch64Cpu.getX(cpu, baseReg)
		local a = bit32.band(addr, 0xFFFFFFFF)
		local ok = st.exclusiveMonitorValid and st.exclusiveAddr == a and st.exclusiveSize == width
		if ok then
			if width == 1 then
				AArch64Cpu.storeU8(cpu, a, bit32.band(AArch64Cpu.getW(cpu, valReg), 0xFF))
			elseif width == 2 then
				AArch64Cpu.storeU16(cpu, a, bit32.band(AArch64Cpu.getW(cpu, valReg), 0xFFFF))
			elseif width == 4 then
				AArch64Cpu.storeU32(cpu, a, AArch64Cpu.getW(cpu, valReg))
			else
				local vLo, vHi = AArch64Cpu.getX(cpu, valReg)
				AArch64Cpu.storeU64(cpu, a, vLo, vHi)
			end
			AArch64Cpu.setW(cpu, statusReg, 0)
		else
			AArch64Cpu.setW(cpu, statusReg, 1)
		end
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
	end

	regRva(PosixSync.ATOMIC_LDXR_B_X1, function(cpu: CpuState) doLdxr(cpu, 1, 1) end)
	regRva(PosixSync.ATOMIC_LDXR_H_X1, function(cpu: CpuState) doLdxr(cpu, 1, 2) end)
	regRva(PosixSync.ATOMIC_LDXR_W_X1, function(cpu: CpuState) doLdxr(cpu, 1, 4) end)
	regRva(PosixSync.ATOMIC_LDXR_X_X1, function(cpu: CpuState) doLdxr(cpu, 1, 8) end)
	regRva(PosixSync.ATOMIC_LDXR_B_X2, function(cpu: CpuState) doLdxr(cpu, 2, 1) end)
	regRva(PosixSync.ATOMIC_LDXR_H_X2, function(cpu: CpuState) doLdxr(cpu, 2, 2) end)
	regRva(PosixSync.ATOMIC_LDXR_W_X2, function(cpu: CpuState) doLdxr(cpu, 2, 4) end)
	regRva(PosixSync.ATOMIC_LDXR_X_X2, function(cpu: CpuState) doLdxr(cpu, 2, 8) end)

	regRva(PosixSync.ATOMIC_STXR_B_W17_W1_X2, function(cpu: CpuState) doStxr(cpu, 17, 1, 2, 1) end)
	regRva(PosixSync.ATOMIC_STXR_W_W17_W1_X2, function(cpu: CpuState) doStxr(cpu, 17, 1, 2, 4) end)
	regRva(PosixSync.ATOMIC_STXR_X_W17_X1_X2, function(cpu: CpuState) doStxr(cpu, 17, 1, 2, 8) end)
	regRva(PosixSync.ATOMIC_STXR_B_W15_W17_X1, function(cpu: CpuState) doStxr(cpu, 15, 17, 1, 1) end)
	regRva(PosixSync.ATOMIC_STXR_H_W15_W17_X1, function(cpu: CpuState) doStxr(cpu, 15, 17, 1, 2) end)
	regRva(PosixSync.ATOMIC_STXR_W_W15_W17_X1, function(cpu: CpuState) doStxr(cpu, 15, 17, 1, 4) end)
	regRva(PosixSync.ATOMIC_STXR_X_W15_X17_X1, function(cpu: CpuState) doStxr(cpu, 15, 17, 1, 8) end)
	regRva(PosixSync.ATOMIC_STXR_B_W17_W16_X1, function(cpu: CpuState) doStxr(cpu, 17, 16, 1, 1) end)
	regRva(PosixSync.ATOMIC_STXR_W_W17_W16_X1, function(cpu: CpuState) doStxr(cpu, 17, 16, 1, 4) end)
	regRva(PosixSync.ATOMIC_CLREX, function(_cpu: CpuState)
		st.exclusiveMonitorValid = false
		st.atomicOpCount += 1
	end)
end

function PosixSync.registerPostL6TailHandlers(
	st: SyncState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	-- `setpriority(int which [W0], id_t who [W1], int prio [W2]) -> W0` (`0x02C4D180`)
	regSym("setpriority", function(cpu: CpuState)
		local whichU = AArch64Cpu.getW(cpu, 0)
		local which = if whichU >= 0x80000000 then whichU - 4294967296 else whichU
		local who = AArch64Cpu.getW(cpu, 1)
		local prioU = AArch64Cpu.getW(cpu, 2)
		local prio = if prioU >= 0x80000000 then prioU - 4294967296 else prioU
		if which ~= 0 and which ~= 1 and which ~= 2 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		if who ~= 0 and who ~= st.mainTid then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ESRCH)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		if prio < -20 then
			prio = -20
		elseif prio > 19 then
			prio = 19
		end
		local effWho = if who == 0 then st.mainTid else who
		local key = string.format("%d:%d", which, effWho)
		st.threadNiceValues[key] = prio
		st.lastSetPriority = prio
		AArch64Cpu.setX(cpu, 0, 0, 0)
	end)

	-- `sched_setaffinity(pid_t pid [W0], size_t cpusetsize [X1], const cpu_set_t *mask [X2]) -> W0` (`0x02C4C250`)
	regSym("sched_setaffinity", function(cpu: CpuState)
		local pidU = AArch64Cpu.getW(cpu, 0)
		local pid = if pidU >= 0x80000000 then pidU - 4294967296 else pidU
		local szLo, szHi = AArch64Cpu.getX(cpu, 1)
		local maskLo, maskHi = AArch64Cpu.getX(cpu, 2)
		if pid < 0 or (pid ~= 0 and pid ~= st.mainTid) then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ESRCH)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		if maskLo == 0 and maskHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		if szHi ~= 0 or szLo == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		local base = bit32.band(maskLo, 0xFFFFFFFF)
		local readBytes = if szLo < 4 then szLo else 4
		local lowMask = 0
		for i = 0, readBytes - 1 do
			lowMask = bit32.bor(lowMask, bit32.lshift(AArch64Cpu.loadU8(cpu, base + i), i * 8))
		end
		local eff = bit32.band(lowMask, st.onlineCpuMask)
		if eff == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		st.threadAffinityMask = eff
		AArch64Cpu.setX(cpu, 0, 0, 0)
	end)

	-- `sched_getaffinity(pid_t pid [W0], size_t cpusetsize [X1], cpu_set_t *mask [X2]) -> W0` (`0x02C4C240`)
	regSym("sched_getaffinity", function(cpu: CpuState)
		local pidU = AArch64Cpu.getW(cpu, 0)
		local pid = if pidU >= 0x80000000 then pidU - 4294967296 else pidU
		local szLo, szHi = AArch64Cpu.getX(cpu, 1)
		local maskLo, maskHi = AArch64Cpu.getX(cpu, 2)
		if pid < 0 or (pid ~= 0 and pid ~= st.mainTid) then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ESRCH)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		if maskLo == 0 and maskHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		if szHi ~= 0 or szLo < 8 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		local base = bit32.band(maskLo, 0xFFFFFFFF)
		local zeroN = if szLo < 128 then szLo else 128
		for i = 0, zeroN - 1 do
			AArch64Cpu.storeU8(cpu, base + i, 0)
		end
		AArch64Cpu.storeU32(cpu, base, st.threadAffinityMask)
		AArch64Cpu.setX(cpu, 0, 0, 0)
	end)
end

return PosixSync
