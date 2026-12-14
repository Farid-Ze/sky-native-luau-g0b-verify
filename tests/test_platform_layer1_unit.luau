--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_layer1_unit.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE]
	Deterministic differential unit & fail-closed negative-proof contract suite for
	`src/platform/{errno_defs,posix_clock_env,posix_sync,vfs,plt_manifest,platform_bridge}.luau`.
	Returns a single deterministic serialized `buffer` hashed byte-for-bit across all 9/9 live
	backends against Python Dual-ELF Unicorn ARM64 + `PlatformOracleTwin`.
]]

local Memory = require("../src/vm/memory")
local AArch64Cpu = require("../src/vm/aarch64_cpu")
local PlatformBridge = require("../src/platform/platform_bridge")

local ErrnoDefs = PlatformBridge.ErrnoDefs
local PosixSync = PlatformBridge.PosixSync
local Vfs = PlatformBridge.Vfs
local PltManifest = PlatformBridge.PltManifest

local ARENA_BASE = 0x60000000
local ARENA_SIZE = 0x00020000 -- 128 KiB
local HEAP_BASE = 0x68000000
local HEAP_SIZE = 0x00040000 -- 256 KiB
local STACK_INIT = 0x6001F000

-- Output deterministic binary stream writer
local outParts: { string } = {}
local scratch8 = buffer.create(8)

local function emitTag(tag: string)
	table.insert(outParts, tag .. ":")
end

local function emitU32(v: number)
	buffer.writeu32(scratch8, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(outParts, buffer.readstring(scratch8, 0, 4))
end

local function emitU64(lo: number, hi: number)
	buffer.writeu32(scratch8, 0, bit32.band(lo, 0xFFFFFFFF))
	buffer.writeu32(scratch8, 4, bit32.band(hi, 0xFFFFFFFF))
	table.insert(outParts, buffer.readstring(scratch8, 0, 8))
end

local function emitBytes(s: string)
	emitU32(#s)
	table.insert(outParts, s)
end

local function writeCStr(cpu: AArch64Cpu.CpuState, addr: number, s: string)
	for i = 1, #s do
		AArch64Cpu.storeU8(cpu, addr + i - 1, string.byte(s, i))
	end
	AArch64Cpu.storeU8(cpu, addr + #s, 0)
end

local function readMemStr(cpu: AArch64Cpu.CpuState, addr: number, len: number): string
	local t: { string } = table.create(len)
	for i = 0, len - 1 do
		t[i + 1] = string.char(AArch64Cpu.loadU8(cpu, addr + i))
	end
	return table.concat(t)
end

local function readCStr(cpu: AArch64Cpu.CpuState, addr: number): string
	if addr == 0 then
		return "<NULL>"
	end
	return ErrnoDefs.readGuestCStr(cpu, addr, 0, 4096) or "<NULL>"
end

local function containsSub(hay: string, needle: string): boolean
	return string.find(hay, needle, 1, true) ~= nil
end

-- Create fresh CpuState + opt-in PlatformBridge
local mem = Memory.createLinear(ARENA_SIZE, 0, 0x1F000)
local cpu = AArch64Cpu.create(mem, STACK_INIT, 0, ARENA_BASE)
AArch64Cpu.enableHeap(cpu, HEAP_SIZE, HEAP_BASE)

local plat = PlatformBridge.new({
	realtimeEpochSec = 1700000000,
	monoNsLo = 123456789,
	monoNsHi = 0,
	stepNs = 1000,
	sysProps = {
		["ro.build.version.sdk"] = "34",
		["ro.product.model"] = "SKY_ARM64_TEST",
	},
	env = {
		["SKY_TEST_ENV"] = "deterministic_42",
	},
})
PlatformBridge.attach(cpu, plat)

-- 0. Manifest & binding inventory
emitTag("INV")
emitU32(PltManifest.TOTAL_TERBATAS_PLT)
emitU32(plat.implementedPltBoundCount)
emitU32(plat.failClosedPltBoundCount)
emitU32(plat.implementedPltBoundCount + plat.failClosedPltBoundCount)
emitU32(plat.approvedGotBoundCount)
emitU32(plat.syntheticHelperBoundCount)

-- 1. Thread identity, equal, setname/getname, liveness pthread_kill(self, 0)
emitTag("THR")
PlatformBridge.callSymbol(cpu, plat, "pthread_self")
local selfLo, selfHi = AArch64Cpu.getX(cpu, 0)
emitU64(selfLo, selfHi)

AArch64Cpu.setX(cpu, 0, selfLo, selfHi)
AArch64Cpu.setX(cpu, 1, ErrnoDefs.PTHREAD_SELF_HANDLE, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_equal")
emitU32(AArch64Cpu.getW(cpu, 0))

AArch64Cpu.setX(cpu, 0, selfLo, selfHi)
AArch64Cpu.setX(cpu, 1, 0x1234, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_equal")
emitU32(AArch64Cpu.getW(cpu, 0))

local strBuf = ARENA_BASE + 0x1000
writeCStr(cpu, strBuf, "sky_main_loop")
AArch64Cpu.setX(cpu, 0, selfLo, selfHi)
AArch64Cpu.setX(cpu, 1, strBuf, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_setname_np")
emitU32(AArch64Cpu.getW(cpu, 0))

local nameOut = ARENA_BASE + 0x1100
AArch64Cpu.setX(cpu, 0, selfLo, selfHi)
AArch64Cpu.setX(cpu, 1, nameOut, 0)
AArch64Cpu.setX(cpu, 2, 16, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_getname_np")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readCStr(cpu, nameOut))

writeCStr(cpu, strBuf, "this_thread_name_is_too_long_1234")
AArch64Cpu.setX(cpu, 0, selfLo, selfHi)
AArch64Cpu.setX(cpu, 1, strBuf, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_setname_np")
emitU32(AArch64Cpu.getW(cpu, 0)) -- ERANGE = 34

AArch64Cpu.setX(cpu, 0, selfLo, selfHi)
AArch64Cpu.setW(cpu, 1, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_kill")
emitU32(AArch64Cpu.getW(cpu, 0)) -- 0

AArch64Cpu.setX(cpu, 0, 0xDEADC0DE, 0)
AArch64Cpu.setW(cpu, 1, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_kill")
emitU32(AArch64Cpu.getW(cpu, 0)) -- ESRCH = 3

-- 2. Mutexes: NORMAL, RECURSIVE, ERRORCHECK, and std::__ndk1::mutex
emitTag("MTX")
local attrVa = ARENA_BASE + 0x1200
local mtxNorm = ARENA_BASE + 0x1240
local mtxRec = ARENA_BASE + 0x1280
local mtxErr = ARENA_BASE + 0x12C0

AArch64Cpu.setX(cpu, 0, mtxNorm, 0)
AArch64Cpu.setX(cpu, 1, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_init")
emitU32(AArch64Cpu.getW(cpu, 0))

AArch64Cpu.setX(cpu, 0, mtxNorm, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_lock")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(AArch64Cpu.loadU32(cpu, mtxNorm))

AArch64Cpu.setX(cpu, 0, mtxNorm, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_trylock")
emitU32(AArch64Cpu.getW(cpu, 0)) -- EBUSY = 16

AArch64Cpu.setX(cpu, 0, mtxNorm, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_unlock")
emitU32(AArch64Cpu.getW(cpu, 0))

AArch64Cpu.setX(cpu, 0, mtxNorm, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_unlock")
emitU32(AArch64Cpu.getW(cpu, 0)) -- EPERM = 1

-- RECURSIVE
AArch64Cpu.setX(cpu, 0, attrVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutexattr_init")
AArch64Cpu.setX(cpu, 0, attrVa, 0)
AArch64Cpu.setW(cpu, 1, PosixSync.PTHREAD_MUTEX_RECURSIVE)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutexattr_settype")
AArch64Cpu.setX(cpu, 0, mtxRec, 0)
AArch64Cpu.setX(cpu, 1, attrVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_init")
for _ = 1, 3 do
	AArch64Cpu.setX(cpu, 0, mtxRec, 0)
	PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_lock")
	emitU32(AArch64Cpu.getW(cpu, 0))
end
emitU32(AArch64Cpu.loadU32(cpu, mtxRec))
for _ = 1, 3 do
	AArch64Cpu.setX(cpu, 0, mtxRec, 0)
	PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_unlock")
	emitU32(AArch64Cpu.getW(cpu, 0))
end
emitU32(AArch64Cpu.loadU32(cpu, mtxRec))

-- ERRORCHECK
AArch64Cpu.setX(cpu, 0, attrVa, 0)
AArch64Cpu.setW(cpu, 1, PosixSync.PTHREAD_MUTEX_ERRORCHECK)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutexattr_settype")
AArch64Cpu.setX(cpu, 0, mtxErr, 0)
AArch64Cpu.setX(cpu, 1, attrVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_init")
AArch64Cpu.setX(cpu, 0, mtxErr, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_lock")
emitU32(AArch64Cpu.getW(cpu, 0))
-- Negative proof #3a: re-locking ERRORCHECK mutex -> EDEADLK (35)
AArch64Cpu.setX(cpu, 0, mtxErr, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_lock")
emitU32(AArch64Cpu.getW(cpu, 0)) -- 35
AArch64Cpu.setX(cpu, 0, mtxErr, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_unlock")
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.setX(cpu, 0, attrVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutexattr_destroy")
emitU32(AArch64Cpu.getW(cpu, 0))

-- 3. rwlock & __shared_mutex_base
emitTag("RWL")
local rwVa = ARENA_BASE + 0x1300
AArch64Cpu.setX(cpu, 0, rwVa, 0)
AArch64Cpu.setX(cpu, 1, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_rwlock_init")
AArch64Cpu.setX(cpu, 0, rwVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_rwlock_rdlock")
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.setX(cpu, 0, rwVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_rwlock_tryrdlock")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(AArch64Cpu.loadU32(cpu, rwVa)) -- 2 readers
AArch64Cpu.setX(cpu, 0, rwVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_rwlock_trywrlock")
emitU32(AArch64Cpu.getW(cpu, 0)) -- EBUSY = 16
AArch64Cpu.setX(cpu, 0, rwVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_rwlock_wrlock")
emitU32(AArch64Cpu.getW(cpu, 0)) -- EDEADLK = 35
AArch64Cpu.setX(cpu, 0, rwVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_rwlock_unlock")
AArch64Cpu.setX(cpu, 0, rwVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_rwlock_unlock")
AArch64Cpu.setX(cpu, 0, rwVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_rwlock_wrlock")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(AArch64Cpu.loadU32(cpu, rwVa)) -- 0x80000000
AArch64Cpu.setX(cpu, 0, rwVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_rwlock_rdlock")
emitU32(AArch64Cpu.getW(cpu, 0)) -- EDEADLK = 35
AArch64Cpu.setX(cpu, 0, rwVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_rwlock_unlock")
emitU32(AArch64Cpu.getW(cpu, 0))

local smVa = ARENA_BASE + 0x1380
AArch64Cpu.setX(cpu, 0, smVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk119__shared_mutex_baseC1Ev")
AArch64Cpu.setX(cpu, 0, smVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk119__shared_mutex_base11lock_sharedEv")
emitU32(AArch64Cpu.loadU32(cpu, smVa))
AArch64Cpu.setX(cpu, 0, smVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk119__shared_mutex_base13unlock_sharedEv")
AArch64Cpu.setX(cpu, 0, smVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk119__shared_mutex_base4lockEv")
emitU32(AArch64Cpu.loadU32(cpu, smVa))
AArch64Cpu.setX(cpu, 0, smVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk119__shared_mutex_base6unlockEv")
emitU32(AArch64Cpu.loadU32(cpu, smVa))

-- 4. pthread_once (executes guest init_routine once, skips second call)
emitTag("ONCE")
local onceVa = ARENA_BASE + 0x1500
local onceCounterVa = ARENA_BASE + 0x1508
local synthInitRva = 0x7F100038
AArch64Cpu.storeU32(cpu, onceVa, 0)
AArch64Cpu.storeU32(cpu, onceCounterVa, 0)
AArch64Cpu.registerFunction(cpu, synthInitRva, function(c: AArch64Cpu.CpuState)
	local prev = AArch64Cpu.loadU32(c, onceCounterVa)
	AArch64Cpu.storeU32(c, onceCounterVa, prev + 0x11)
end)
AArch64Cpu.setX(cpu, 0, onceVa, 0)
AArch64Cpu.setX(cpu, 1, synthInitRva, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_once")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(AArch64Cpu.loadU32(cpu, onceVa))
emitU32(AArch64Cpu.loadU32(cpu, onceCounterVa))

AArch64Cpu.setX(cpu, 0, onceVa, 0)
AArch64Cpu.setX(cpu, 1, synthInitRva, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_once")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(AArch64Cpu.loadU32(cpu, onceVa))
emitU32(AArch64Cpu.loadU32(cpu, onceCounterVa)) -- still 0x11!

-- 5. pthread_key_* TLS slots
emitTag("TLS")
local keyOutVa = ARENA_BASE + 0x1520
AArch64Cpu.setX(cpu, 0, keyOutVa, 0)
AArch64Cpu.setX(cpu, 1, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_key_create")
emitU32(AArch64Cpu.getW(cpu, 0))
local k0 = AArch64Cpu.loadU32(cpu, keyOutVa)
emitU32(k0)

AArch64Cpu.setW(cpu, 0, k0)
AArch64Cpu.setX(cpu, 1, 0xCAFEBABE, 0x00000012)
PlatformBridge.callSymbol(cpu, plat, "pthread_setspecific")
emitU32(AArch64Cpu.getW(cpu, 0))

AArch64Cpu.setW(cpu, 0, k0)
PlatformBridge.callSymbol(cpu, plat, "pthread_getspecific")
local tvLo, tvHi = AArch64Cpu.getX(cpu, 0)
emitU64(tvLo, tvHi)

AArch64Cpu.setW(cpu, 0, k0)
PlatformBridge.callSymbol(cpu, plat, "pthread_key_delete")
emitU32(AArch64Cpu.getW(cpu, 0))

AArch64Cpu.setW(cpu, 0, k0)
AArch64Cpu.setX(cpu, 1, 1, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_setspecific")
emitU32(AArch64Cpu.getW(cpu, 0)) -- EINVAL = 22

-- 6. Clocks, calendar, strftime, getauxval, sysprop, getenv, sysconf, errno/strerror, log ring
emitTag("CLK")
local tsVa = ARENA_BASE + 0x1600
AArch64Cpu.setW(cpu, 0, 1) -- CLOCK_MONOTONIC
AArch64Cpu.setX(cpu, 1, tsVa, 0)
PlatformBridge.callSymbol(cpu, plat, "clock_gettime")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readMemStr(cpu, tsVa, 16))

AArch64Cpu.setW(cpu, 0, 0) -- CLOCK_REALTIME
AArch64Cpu.setX(cpu, 1, tsVa, 0)
PlatformBridge.callSymbol(cpu, plat, "clock_gettime")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readMemStr(cpu, tsVa, 16))

AArch64Cpu.setW(cpu, 0, 99) -- invalid clk_id -> -1 + EINVAL
AArch64Cpu.setX(cpu, 1, tsVa, 0)
PlatformBridge.callSymbol(cpu, plat, "clock_gettime")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(ErrnoDefs.getErrno(cpu))

local tvVa = ARENA_BASE + 0x1620
local tzVa = ARENA_BASE + 0x1630
AArch64Cpu.setX(cpu, 0, tvVa, 0)
AArch64Cpu.setX(cpu, 1, tzVa, 0)
PlatformBridge.callSymbol(cpu, plat, "gettimeofday")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readMemStr(cpu, tvVa, 24))

local tlocVa = ARENA_BASE + 0x1650
AArch64Cpu.setX(cpu, 0, tlocVa, 0)
PlatformBridge.callSymbol(cpu, plat, "time")
local tLo, tHi = AArch64Cpu.getX(cpu, 0)
emitU64(tLo, tHi)

AArch64Cpu.setW(cpu, 0, 2500) -- usleep 2.5 ms
PlatformBridge.callSymbol(cpu, plat, "usleep")
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk16chrono12steady_clock3nowEv")
local snLo, snHi = AArch64Cpu.getX(cpu, 0)
emitU64(snLo, snHi)

AArch64Cpu.setX(cpu, 0, 1700000100, 0)
AArch64Cpu.setX(cpu, 1, 1700000025, 0)
PlatformBridge.callSymbol(cpu, plat, "difftime")
local dLo, dHi = AArch64Cpu.getD(cpu, 0)
emitU64(dLo, dHi)

local tmVa = ARENA_BASE + 0x1680
AArch64Cpu.setX(cpu, 0, tlocVa, 0)
AArch64Cpu.setX(cpu, 1, tmVa, 0)
PlatformBridge.callSymbol(cpu, plat, "gmtime_r")
emitBytes(readMemStr(cpu, tmVa, 56))

local sfmtIn = ARENA_BASE + 0x1700
local sfmtOut = ARENA_BASE + 0x1740
writeCStr(cpu, sfmtIn, "%F %T %% %Y/%m/%d")
AArch64Cpu.setX(cpu, 0, sfmtOut, 0)
AArch64Cpu.setX(cpu, 1, 64, 0)
AArch64Cpu.setX(cpu, 2, sfmtIn, 0)
AArch64Cpu.setX(cpu, 3, tmVa, 0)
PlatformBridge.callSymbol(cpu, plat, "strftime")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readCStr(cpu, sfmtOut))

-- getauxval, sysprop, getenv, sysconf, __errno/strerror
emitTag("ENV")
for _, at in ipairs({ 6, 16, 26, 999 }) do
	AArch64Cpu.setX(cpu, 0, at, 0)
	PlatformBridge.callSymbol(cpu, plat, "getauxval")
	local rLo, rHi = AArch64Cpu.getX(cpu, 0)
	emitU64(rLo, rHi)
end
emitU32(ErrnoDefs.getErrno(cpu))

local propName = ARENA_BASE + 0x1800
local propVal = ARENA_BASE + 0x1840
writeCStr(cpu, propName, "ro.build.version.sdk")
AArch64Cpu.setX(cpu, 0, propName, 0)
AArch64Cpu.setX(cpu, 1, propVal, 0)
PlatformBridge.callSymbol(cpu, plat, "__system_property_get")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readCStr(cpu, propVal))

writeCStr(cpu, propName, "ro.missing.prop")
AArch64Cpu.setX(cpu, 0, propName, 0)
AArch64Cpu.setX(cpu, 1, propVal, 0)
PlatformBridge.callSymbol(cpu, plat, "__system_property_get")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readCStr(cpu, propVal))

writeCStr(cpu, propName, "SKY_TEST_ENV")
AArch64Cpu.setX(cpu, 0, propName, 0)
PlatformBridge.callSymbol(cpu, plat, "getenv")
local evLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(evLo)
emitBytes(readCStr(cpu, evLo))

writeCStr(cpu, propName, "SKY_MISSING_ENV")
AArch64Cpu.setX(cpu, 0, propName, 0)
PlatformBridge.callSymbol(cpu, plat, "getenv")
local mvLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(mvLo)

for _, sc in ipairs({ 30, 83, 84, 2, 777 }) do
	AArch64Cpu.setW(cpu, 0, sc)
	PlatformBridge.callSymbol(cpu, plat, "sysconf")
	local sLo, sHi = AArch64Cpu.getX(cpu, 0)
	emitU64(sLo, sHi)
end

PlatformBridge.callSymbol(cpu, plat, "__errno")
local epLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(epLo)
AArch64Cpu.setW(cpu, 0, ErrnoDefs.ENOENT)
PlatformBridge.callSymbol(cpu, plat, "strerror")
local seLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(seLo)
emitBytes(readCStr(cpu, seLo))

-- __android_log_print ring-buffer capture
emitTag("LOG")
local tagVa = ARENA_BASE + 0x1900
local fmtVa = ARENA_BASE + 0x1940
local argStrVa = ARENA_BASE + 0x1980
writeCStr(cpu, tagVa, "SkyBoot")
writeCStr(cpu, fmtVa, "frame=%d rate=%.2f mode=%s")
writeCStr(cpu, argStrVa, "scenario_b")
AArch64Cpu.setW(cpu, 0, 4) -- ANDROID_LOG_INFO
AArch64Cpu.setX(cpu, 1, tagVa, 0)
AArch64Cpu.setX(cpu, 2, fmtVa, 0)
AArch64Cpu.setX(cpu, 3, 39, 0)
AArch64Cpu.setX(cpu, 4, argStrVa, 0)
-- 30.25 in f64 LE = 0x403E4000_00000000
AArch64Cpu.setD(cpu, 0, 0x00000000, 0x403E4000)
PlatformBridge.callSymbol(cpu, plat, "__android_log_print")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(plat.clockEnv.logTotalCount)
emitU32(plat.clockEnv.logDigestFnv1a)
emitBytes(plat.clockEnv.logRing[1].message)

-- 7. Vfs + POSIX FD + C stdio + AAssetManager
emitTag("VFS")
local testPayload = "LINE1_HELLO\nLINE2_SKY_NATIVE\nLINE3_END"
Vfs.mountReadOnlyString(plat.vfs, "Data/Test/sample.txt", testPayload)
Vfs.mountWritableDir(plat.vfs, "/tmp/sky_out")

local pathVa = ARENA_BASE + 0x2000
local ioBuf = ARENA_BASE + 0x2100
local statVa = ARENA_BASE + 0x2300
writeCStr(cpu, pathVa, "./Data//Test/sample.txt")
AArch64Cpu.setX(cpu, 0, pathVa, 0)
AArch64Cpu.setW(cpu, 1, 0) -- O_RDONLY
PlatformBridge.callSymbol(cpu, plat, "open")
local fd = AArch64Cpu.getW(cpu, 0)
emitU32(fd)

AArch64Cpu.setW(cpu, 0, fd)
AArch64Cpu.setX(cpu, 1, statVa, 0)
PlatformBridge.callSymbol(cpu, plat, "fstat")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readMemStr(cpu, statVa, 128))

AArch64Cpu.setW(cpu, 0, fd)
AArch64Cpu.setX(cpu, 1, ioBuf, 0)
AArch64Cpu.setX(cpu, 2, 11, 0)
PlatformBridge.callSymbol(cpu, plat, "read")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readMemStr(cpu, ioBuf, 11))

AArch64Cpu.setW(cpu, 0, fd)
AArch64Cpu.setX(cpu, 1, 1, 0)
AArch64Cpu.setW(cpu, 2, 1) -- SEEK_CUR
PlatformBridge.callSymbol(cpu, plat, "lseek")
emitU32(AArch64Cpu.getW(cpu, 0))

AArch64Cpu.setW(cpu, 0, fd)
AArch64Cpu.setX(cpu, 1, ioBuf, 0)
AArch64Cpu.setX(cpu, 2, 16, 0)
PlatformBridge.callSymbol(cpu, plat, "read")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readMemStr(cpu, ioBuf, 16))

-- Negative proof #2b: invalid lseek whence 99 -> -1 + EINVAL (22)
AArch64Cpu.setW(cpu, 0, fd)
AArch64Cpu.setX(cpu, 1, 0, 0)
AArch64Cpu.setW(cpu, 2, 99)
PlatformBridge.callSymbol(cpu, plat, "lseek")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(ErrnoDefs.getErrno(cpu))

AArch64Cpu.setW(cpu, 0, fd)
PlatformBridge.callSymbol(cpu, plat, "close")
emitU32(AArch64Cpu.getW(cpu, 0))

-- Negative proof #2a: read on closed FD -> -1 + EBADF (9)
AArch64Cpu.setW(cpu, 0, fd)
AArch64Cpu.setX(cpu, 1, ioBuf, 0)
AArch64Cpu.setX(cpu, 2, 4, 0)
PlatformBridge.callSymbol(cpu, plat, "read")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(ErrnoDefs.getErrno(cpu))

-- stdio: fopen / fgets / ungetc / fread / fseek / ftell / feof / fclose
local modeVa = ARENA_BASE + 0x2080
writeCStr(cpu, pathVa, "Data/Test/sample.txt")
writeCStr(cpu, modeVa, "rb")
AArch64Cpu.setX(cpu, 0, pathVa, 0)
AArch64Cpu.setX(cpu, 1, modeVa, 0)
PlatformBridge.callSymbol(cpu, plat, "fopen")
local fpLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(fpLo)

AArch64Cpu.setX(cpu, 0, ioBuf, 0)
AArch64Cpu.setW(cpu, 1, 64)
AArch64Cpu.setX(cpu, 2, fpLo, 0)
PlatformBridge.callSymbol(cpu, plat, "fgets")
emitBytes(readCStr(cpu, ioBuf))

AArch64Cpu.setW(cpu, 0, string.byte("Z"))
AArch64Cpu.setX(cpu, 1, fpLo, 0)
PlatformBridge.callSymbol(cpu, plat, "ungetc")
emitU32(AArch64Cpu.getW(cpu, 0))

AArch64Cpu.setX(cpu, 0, ioBuf, 0)
AArch64Cpu.setX(cpu, 1, 1, 0)
AArch64Cpu.setX(cpu, 2, 6, 0)
AArch64Cpu.setX(cpu, 3, fpLo, 0)
PlatformBridge.callSymbol(cpu, plat, "fread")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readMemStr(cpu, ioBuf, 6))

AArch64Cpu.setX(cpu, 0, fpLo, 0)
AArch64Cpu.setX(cpu, 1, 0, 0)
AArch64Cpu.setW(cpu, 2, 2) -- SEEK_END
PlatformBridge.callSymbol(cpu, plat, "fseek")
AArch64Cpu.setX(cpu, 0, fpLo, 0)
PlatformBridge.callSymbol(cpu, plat, "ftell")
emitU32(AArch64Cpu.getW(cpu, 0))

AArch64Cpu.setX(cpu, 0, fpLo, 0)
PlatformBridge.callSymbol(cpu, plat, "fgetc")
emitU32(AArch64Cpu.getW(cpu, 0)) -- EOF = 0xFFFFFFFF
AArch64Cpu.setX(cpu, 0, fpLo, 0)
PlatformBridge.callSymbol(cpu, plat, "feof")
emitU32(AArch64Cpu.getW(cpu, 0)) -- 1

AArch64Cpu.setX(cpu, 0, fpLo, 0)
PlatformBridge.callSymbol(cpu, plat, "fclose")
emitU32(AArch64Cpu.getW(cpu, 0))

-- AAssetManager: open (with "assets/" strip), getLength, read, seek, getBuffer, isAllocated, close
emitTag("ASSET")
PlatformBridge.callSymbol(cpu, plat, "AAssetManager_fromJava")
local mgrLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(mgrLo)

writeCStr(cpu, pathVa, "assets/Data/Test/sample.txt")
AArch64Cpu.setX(cpu, 0, mgrLo, 0)
AArch64Cpu.setX(cpu, 1, pathVa, 0)
AArch64Cpu.setW(cpu, 2, 2)
PlatformBridge.callSymbol(cpu, plat, "AAssetManager_open")
local aLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(aLo)

AArch64Cpu.setX(cpu, 0, aLo, 0)
PlatformBridge.callSymbol(cpu, plat, "AAsset_getLength")
emitU32(AArch64Cpu.getW(cpu, 0))

AArch64Cpu.setX(cpu, 0, aLo, 0)
AArch64Cpu.setX(cpu, 1, 12, 0)
AArch64Cpu.setW(cpu, 2, 0) -- SEEK_SET
PlatformBridge.callSymbol(cpu, plat, "AAsset_seek")
emitU32(AArch64Cpu.getW(cpu, 0))

AArch64Cpu.setX(cpu, 0, aLo, 0)
AArch64Cpu.setX(cpu, 1, ioBuf, 0)
AArch64Cpu.setX(cpu, 2, 16, 0)
PlatformBridge.callSymbol(cpu, plat, "AAsset_read")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readMemStr(cpu, ioBuf, 16))

AArch64Cpu.setX(cpu, 0, aLo, 0)
PlatformBridge.callSymbol(cpu, plat, "AAsset_isAllocated")
emitU32(AArch64Cpu.getW(cpu, 0)) -- 0 before getBuffer

AArch64Cpu.setX(cpu, 0, aLo, 0)
PlatformBridge.callSymbol(cpu, plat, "AAsset_getBuffer")
local abufLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(if abufLo ~= 0 then 1 else 0)
emitBytes(readMemStr(cpu, abufLo, #testPayload))

AArch64Cpu.setX(cpu, 0, aLo, 0)
PlatformBridge.callSymbol(cpu, plat, "AAsset_isAllocated")
emitU32(AArch64Cpu.getW(cpu, 0)) -- 1 after getBuffer

AArch64Cpu.setX(cpu, 0, aLo, 0)
PlatformBridge.callSymbol(cpu, plat, "AAsset_close")

-- Writable dir + fprintf roundtrip
writeCStr(cpu, pathVa, "/tmp/sky_out/boot.log")
writeCStr(cpu, modeVa, "w")
AArch64Cpu.setX(cpu, 0, pathVa, 0)
AArch64Cpu.setX(cpu, 1, modeVa, 0)
PlatformBridge.callSymbol(cpu, plat, "fopen")
local wfpLo, _ = AArch64Cpu.getX(cpu, 0)
writeCStr(cpu, fmtVa, "ok:%d:%s")
writeCStr(cpu, argStrVa, "vfs")
AArch64Cpu.setX(cpu, 0, wfpLo, 0)
AArch64Cpu.setX(cpu, 1, fmtVa, 0)
AArch64Cpu.setX(cpu, 2, 773, 0)
AArch64Cpu.setX(cpu, 3, argStrVa, 0)
PlatformBridge.callSymbol(cpu, plat, "fprintf")
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.setX(cpu, 0, wfpLo, 0)
PlatformBridge.callSymbol(cpu, plat, "fclose")
emitBytes(Vfs.getFileBytes(plat.vfs, "/tmp/sky_out/boot.log") or "")

-- 8. Mandatory Fail-Closed Negative Proofs (#1..#6)
emitTag("NEG")

-- Proof #1: Unmounted Sky asset path -> ENOENT (2) / NULL (0)
writeCStr(cpu, pathVa, "Data/Scripts/Bin/AllLevelList.lua")
AArch64Cpu.setX(cpu, 0, pathVa, 0)
AArch64Cpu.setW(cpu, 1, 0)
PlatformBridge.callSymbol(cpu, plat, "open")
emitU32(AArch64Cpu.getW(cpu, 0)) -- 0xFFFFFFFF
emitU32(ErrnoDefs.getErrno(cpu)) -- 2

writeCStr(cpu, modeVa, "rb")
AArch64Cpu.setX(cpu, 0, pathVa, 0)
AArch64Cpu.setX(cpu, 1, modeVa, 0)
PlatformBridge.callSymbol(cpu, plat, "fopen")
local nfpLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(nfpLo) -- 0
emitU32(ErrnoDefs.getErrno(cpu)) -- 2

AArch64Cpu.setX(cpu, 0, mgrLo, 0)
AArch64Cpu.setX(cpu, 1, pathVa, 0)
AArch64Cpu.setW(cpu, 2, 2)
PlatformBridge.callSymbol(cpu, plat, "AAssetManager_open")
local naLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(naLo) -- 0

-- Proof #3b: NORMAL / std::mutex double-lock -> FAIL_CLOSED_COOP_MUTEX_DEADLOCK
local stdMtxVa = ARENA_BASE + 0x2600
AArch64Cpu.setX(cpu, 0, stdMtxVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk15mutex4lockEv")
local okMtx, errMtx = pcall(function()
	AArch64Cpu.setX(cpu, 0, stdMtxVa, 0)
	PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk15mutex4lockEv")
end)
assert(not okMtx and containsSub(tostring(errMtx), "FAIL_CLOSED_COOP_MUTEX_DEADLOCK"), "Expected deadlock trap")
emitU32(1)

-- Proof #3c: pthread_cond_wait -> FAIL_CLOSED_COOP_COND_WAIT_BLOCKED
local okCond, errCond = pcall(function()
	AArch64Cpu.setX(cpu, 0, ARENA_BASE + 0x2640, 0)
	AArch64Cpu.setX(cpu, 1, stdMtxVa, 0)
	PlatformBridge.callSymbol(cpu, plat, "pthread_cond_wait")
end)
assert(not okCond and containsSub(tostring(errCond), "FAIL_CLOSED_COOP_COND_WAIT_BLOCKED"), "Expected cond wait trap")
emitU32(1)

-- Proof #4: pthread_kill(pthread_self(), 6) -> FAIL_CLOSED_GUEST_PTHREAD_KILL_TRAP
local okKill, errKill = pcall(function()
	AArch64Cpu.setX(cpu, 0, selfLo, selfHi)
	AArch64Cpu.setW(cpu, 1, 6)
	PlatformBridge.callSymbol(cpu, plat, "pthread_kill")
end)
assert(not okKill and containsSub(tostring(errKill), "FAIL_CLOSED_GUEST_PTHREAD_KILL_TRAP: thread=0x7FFE9000 sig=6"), "Expected pthread_kill trap")
emitU32(1)

-- Proof #5: Unimplemented [TERBATAS] PLT stubs -> FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED naming sym & plt RVA
for _, sym in ipairs({ "FMOD_Memory_GetStats", "dlopen", "socket" }) do
	local prva = PltManifest.BY_SYM[sym]
	assert(prva ~= nil, "Missing PLT RVA for " .. sym)
	local okU, errU = pcall(function()
		AArch64Cpu.setX(cpu, 30, 0x00DEADB4, 0)
		AArch64Cpu.callIndirect(cpu, prva, 0, 0x00DEADB4, 0)
	end)
	local es = tostring(errU)
	local expect = string.format("FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED: sym=%s", sym)
	local expectPlt = string.format("plt=0x%08X", prva)
	assert(not okU and containsSub(es, expect) and containsSub(es, expectPlt), "Bad trap: " .. es)
	emitU32(prva)
end

-- Proof #6: Default pure [EKSAK 1:1] CpuState (WITHOUT PlatformBridge.attach) still fails closed
local pureMem = Memory.createLinear(4096, 0, 0xF00)
local pureCpu = AArch64Cpu.create(pureMem, 0xF00, 0, ARENA_BASE)
local okPure, errPure = pcall(function()
	local psRva = PltManifest.BY_SYM["pthread_self"]
	AArch64Cpu.callIndirect(pureCpu, psRva, 0, 0x7FFF0000, 0)
end)
assert(not okPure and containsSub(tostring(errPure), "FAIL_CLOSED_UNREGISTERED_INDIRECT_TARGET"), "Pure CPU must fail closed")
emitU32(1)

-- Finalize deterministic stream buffer
local full = table.concat(outParts)
local outBuf = buffer.create(#full)
buffer.writestring(outBuf, 0, full, #full)
return outBuf
