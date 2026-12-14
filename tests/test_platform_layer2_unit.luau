--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_layer2_unit.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE]
	Deterministic differential unit & fail-closed negative-proof contract suite for Layer 2:
	  - POSIX pipes (`pipe`, `pipe2`, `EPIPE`, `ESPIPE`, `EAGAIN`, EOF, blocking empty trap)
	  - Android `ALooper_*` & all 16 `AConfiguration_get*` getters + infinite wait deadlock trap
	  - Cooperative `pthread_create`/`pthread_join`/`pthread_cond_wait`/`std::thread`/`_exit`
	  - Dynamic linker (`dlopen`, `dlsym`, `dlclose`, `dlerror`) + Layer-4 `libvulkan.so` fail-closed
	  - Minimal `JavaVM` / `JNIEnv` (20 implemented + 236 fail-closed trap slots, AAPCS64 `va_list`)
	  - Domain-11 `libc++` (`__shared_weak_count` virtual dtors, `basic_ostream`, `basic_stringbuf::str`,
	    `basic_istream`, `"C"` `locale`)
	  - All 6/6 Layer-1 negative proofs re-verified under Layer 2.
	Returns a single deterministic serialized `buffer` (`OUT`) verified with 0-byte drift across 9/9 backends.
]]

local Memory = require("../src/vm/memory")
local AArch64Cpu = require("../src/vm/aarch64_cpu")
local Float754 = require("../src/vm/float754")
local PlatformBridge = require("../src/platform/platform_bridge")

local ErrnoDefs = PlatformBridge.ErrnoDefs
local JniEnv = PlatformBridge.JniEnv
local LibcxxIostream = PlatformBridge.LibcxxIostream
local PltManifest = PlatformBridge.PltManifest

local ARENA_BASE = 0x60000000
local ARENA_SIZE = 0x00020000 -- 128 KiB
local HEAP_BASE = 0x68000000
local HEAP_SIZE = 0x00040000 -- 256 KiB
local STACK_INIT = 0x6001F000
local SENTINEL_LR = 0x7FFF0000

-- Fixed synthetic callback RVAs matching Unicorn ARM64 `SYNTHETIC_CODE_PAGE` (`0x7FFE0000`)
local CB_LOOPER_RVA = 0x7FFE0100
local CB_CHILD_JOIN_RVA = 0x7FFE0140
local CB_CHILD_COND_RVA = 0x7FFE0180
local CB_ZERO_SHARED_RVA = 0x7FFE0200
local CB_ZERO_WEAK_RVA = 0x7FFE0220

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

local function readLibcxxString24(cpu: AArch64Cpu.CpuState, va: number): string
	local b0 = AArch64Cpu.loadU8(cpu, va)
	if bit32.band(b0, 1) == 0 then
		local len = bit32.rshift(b0, 1)
		return readMemStr(cpu, va + 1, len)
	end
	local sizeLo, _ = AArch64Cpu.loadU64(cpu, va + 8)
	local ptrLo, _ = AArch64Cpu.loadU64(cpu, va + 16)
	return readMemStr(cpu, ptrLo, sizeLo)
end

-- Create fresh CpuState + opt-in Layer-2 PlatformBridge
local mem = Memory.createLinear(ARENA_SIZE, 0, 0x1F000)
local cpu = AArch64Cpu.create(mem, STACK_INIT, 0, ARENA_BASE)
AArch64Cpu.enableHeap(cpu, HEAP_SIZE, HEAP_BASE)

local plat = PlatformBridge.new({
	realtimeEpochSec = 1700000000,
	monoNsLo = 500000000,
	monoNsHi = 0,
	stepNs = 1000,
	enableLayer2 = true,
	androidConfig = {
		language = "en",
		country = "US",
		mcc = 310,
		mnc = 260,
		orientation = 2,
		touchscreen = 3,
		density = 420,
		keyboard = 1,
		navigation = 1,
		keysHidden = 2,
		navHidden = 1,
		sdkVersion = 34,
		screenSize = 3,
		screenLong = 2,
		uiModeType = 1,
		uiModeNight = 2,
	},
	jniConfig = {
		buildConfig = {
			APPLICATION_ID = "com.tgc.sky.android",
			SKY_SERVER_HOSTNAME = "live.radiance.thatgamecompany.com",
			SKY_BRANCH_NAME = "live",
			SKY_STAGE_NAME = "Live",
			SKY_BUILD_ACCESS_KEY = "TEST_KEY_S40",
		},
		appVersion = "0.35.2",
		appBuildVersion = 325918,
		platformName = "Android",
		displayMaxRefreshRate = 60.0,
		forceFindClassFallback = false,
	},
	dlLibraries = {
		["libsky_test_plugin.so"] = {
			["sky_test_sym"] = 0x00123456,
		},
	},
})
PlatformBridge.attach(cpu, plat)

local jni = plat.jni
local libcxx = plat.libcxxIo
local coop = plat.coopLooper
assert(jni ~= nil and libcxx ~= nil and coop ~= nil, "Layer-2 subsystems must be initialized")

-- Register deterministic test callbacks matching Unicorn ARM64 machine code
-- 1) ALooper FD callback: writes (fd, events, dataLo) into [dataLo + 0/4/8], returns w0=1
AArch64Cpu.registerFunction(cpu, CB_LOOPER_RVA, function(c: AArch64Cpu.CpuState)
	local fd = AArch64Cpu.getW(c, 0)
	local ev = AArch64Cpu.getW(c, 1)
	local dataLo, _ = AArch64Cpu.getX(c, 2)
	AArch64Cpu.storeU32(c, dataLo + 0, fd)
	AArch64Cpu.storeU32(c, dataLo + 4, ev)
	AArch64Cpu.storeU64(c, dataLo + 8, dataLo, 0)
	AArch64Cpu.setW(c, 0, 1)
end)

-- 2) Cooperative join worker: writes 0xCAFE1234 into [x0], returns x0 = 0x4242
AArch64Cpu.registerFunction(cpu, CB_CHILD_JOIN_RVA, function(c: AArch64Cpu.CpuState)
	local argLo, _ = AArch64Cpu.getX(c, 0)
	AArch64Cpu.storeU32(c, argLo, 0xCAFE1234)
	AArch64Cpu.setX(c, 0, 0x4242, 0)
end)

-- 3) Cooperative condvar handoff worker:
--    arg (x0) points to struct { u32 flag @ +0, u64 mtxVa @ +8, u64 condVa @ +16 }
--    locks mtx, sets flag=1, broadcasts cond, unlocks mtx, then calls ALooper_pollOnce(-1) to yield!
AArch64Cpu.registerFunction(cpu, CB_CHILD_COND_RVA, function(c: AArch64Cpu.CpuState)
	local ctxLo, _ = AArch64Cpu.getX(c, 0)
	local mtxLo, _ = AArch64Cpu.loadU64(c, ctxLo + 8)
	local condLo, _ = AArch64Cpu.loadU64(c, ctxLo + 16)
	AArch64Cpu.setX(c, 0, mtxLo, 0)
	PlatformBridge.callSymbol(c, plat, "pthread_mutex_lock")
	AArch64Cpu.storeU32(c, ctxLo + 0, 1)
	AArch64Cpu.setX(c, 0, condLo, 0)
	PlatformBridge.callSymbol(c, plat, "pthread_cond_broadcast")
	AArch64Cpu.setX(c, 0, mtxLo, 0)
	PlatformBridge.callSymbol(c, plat, "pthread_mutex_unlock")
	AArch64Cpu.setW(c, 0, 0xFFFFFFFF) -- -1
	AArch64Cpu.setX(c, 1, 0, 0)
	AArch64Cpu.setX(c, 2, 0, 0)
	AArch64Cpu.setX(c, 3, 0, 0)
	PlatformBridge.callSymbol(c, plat, "ALooper_pollOnce")
end)

-- 4) __shared_weak_count virtual callbacks: write markers to [0x60004300] and [0x60004304]
local SHARED_MARK_VA = ARENA_BASE + 0x4300
AArch64Cpu.registerFunction(cpu, CB_ZERO_SHARED_RVA, function(c: AArch64Cpu.CpuState)
	AArch64Cpu.storeU32(c, SHARED_MARK_VA + 0, 0x1111)
end)
AArch64Cpu.registerFunction(cpu, CB_ZERO_WEAK_RVA, function(c: AArch64Cpu.CpuState)
	AArch64Cpu.storeU32(c, SHARED_MARK_VA + 4, 0x2222)
end)

-- ============================================================================
-- 0. INV2: Binding inventory & EPIPE strerror
-- ============================================================================
emitTag("INV2")
emitU32(PltManifest.TOTAL_TERBATAS_PLT)
emitU32(plat.implementedPltBoundCount)
emitU32(plat.failClosedPltBoundCount)
emitU32(plat.implementedPltBoundCount + plat.failClosedPltBoundCount)
emitU32(plat.approvedGotBoundCount)
emitU32(jni.implementedSlotsCount)
emitU32(jni.failClosedSlotsCount)
emitU32(jni.implementedSlotsCount + jni.failClosedSlotsCount)

AArch64Cpu.setW(cpu, 0, ErrnoDefs.EPIPE)
PlatformBridge.callSymbol(cpu, plat, "strerror")
local epipeLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(epipeLo)
emitBytes(readCStr(cpu, epipeLo))

-- ============================================================================
-- 1. PIPE: pipe / pipe2 / read / write / ESPIPE / EAGAIN / EPIPE / EOF / blocking trap
-- ============================================================================
emitTag("PIPE")
local pfdsVa = ARENA_BASE + 0x1000
local pbufVa = ARENA_BASE + 0x1100
local poutVa = ARENA_BASE + 0x1200

AArch64Cpu.setX(cpu, 0, pfdsVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pipe")
emitU32(AArch64Cpu.getW(cpu, 0))
local rfd = AArch64Cpu.loadU32(cpu, pfdsVa)
local wfd = AArch64Cpu.loadU32(cpu, pfdsVa + 4)
emitU32(rfd)
emitU32(wfd)

writeCStr(cpu, pbufVa, "SKY_CMD_1234")
AArch64Cpu.setW(cpu, 0, wfd)
AArch64Cpu.setX(cpu, 1, pbufVa, 0)
AArch64Cpu.setX(cpu, 2, 12, 0)
PlatformBridge.callSymbol(cpu, plat, "write")
emitU32(AArch64Cpu.getW(cpu, 0))

AArch64Cpu.setW(cpu, 0, rfd)
AArch64Cpu.setX(cpu, 1, poutVa, 0)
AArch64Cpu.setX(cpu, 2, 4, 0)
PlatformBridge.callSymbol(cpu, plat, "read")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readMemStr(cpu, poutVa, 4))

AArch64Cpu.setW(cpu, 0, rfd)
AArch64Cpu.setX(cpu, 1, poutVa, 0)
AArch64Cpu.setX(cpu, 2, 16, 0)
PlatformBridge.callSymbol(cpu, plat, "read")
emitU32(AArch64Cpu.getW(cpu, 0))
emitBytes(readMemStr(cpu, poutVa, 8))

-- lseek on pipe -> -1 + ESPIPE (29)
AArch64Cpu.setW(cpu, 0, rfd)
AArch64Cpu.setX(cpu, 1, 0, 0)
AArch64Cpu.setW(cpu, 2, 0)
PlatformBridge.callSymbol(cpu, plat, "lseek")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(ErrnoDefs.getErrno(cpu))

-- Negative proof: blocking read on empty open pipe traps
local okPipeTrap, errPipeTrap = pcall(function()
	AArch64Cpu.setW(cpu, 0, rfd)
	AArch64Cpu.setX(cpu, 1, poutVa, 0)
	AArch64Cpu.setX(cpu, 2, 4, 0)
	PlatformBridge.callSymbol(cpu, plat, "read")
end)
emitU32(if (not okPipeTrap) and containsSub(tostring(errPipeTrap), "FAIL_CLOSED_PIPE_READ_EMPTY_BLOCKING") then 1 else 0)

-- Close write end -> EOF (0) on read
AArch64Cpu.setW(cpu, 0, wfd)
PlatformBridge.callSymbol(cpu, plat, "close")
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.setW(cpu, 0, rfd)
AArch64Cpu.setX(cpu, 1, poutVa, 0)
AArch64Cpu.setX(cpu, 2, 4, 0)
PlatformBridge.callSymbol(cpu, plat, "read")
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.setW(cpu, 0, rfd)
PlatformBridge.callSymbol(cpu, plat, "close")
emitU32(AArch64Cpu.getW(cpu, 0))

-- pipe2 O_NONBLOCK (0x800): empty read -> -1 + EAGAIN (11); closed read end write -> -1 + EPIPE (32)
AArch64Cpu.setX(cpu, 0, pfdsVa, 0)
AArch64Cpu.setW(cpu, 1, 0x800)
PlatformBridge.callSymbol(cpu, plat, "pipe2")
emitU32(AArch64Cpu.getW(cpu, 0))
local rfd2 = AArch64Cpu.loadU32(cpu, pfdsVa)
local wfd2 = AArch64Cpu.loadU32(cpu, pfdsVa + 4)
AArch64Cpu.setW(cpu, 0, rfd2)
AArch64Cpu.setX(cpu, 1, poutVa, 0)
AArch64Cpu.setX(cpu, 2, 4, 0)
PlatformBridge.callSymbol(cpu, plat, "read")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(ErrnoDefs.getErrno(cpu))

AArch64Cpu.setW(cpu, 0, rfd2)
PlatformBridge.callSymbol(cpu, plat, "close")
AArch64Cpu.setW(cpu, 0, wfd2)
AArch64Cpu.setX(cpu, 1, pbufVa, 0)
AArch64Cpu.setX(cpu, 2, 1, 0)
PlatformBridge.callSymbol(cpu, plat, "write")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(ErrnoDefs.getErrno(cpu))
AArch64Cpu.setW(cpu, 0, wfd2)
PlatformBridge.callSymbol(cpu, plat, "close")

-- ============================================================================
-- 2. LOOP: ALooper_* & all 16 AConfiguration_get* getters + deadlock trap
-- ============================================================================
emitTag("LOOP")
AArch64Cpu.setW(cpu, 0, 1)
PlatformBridge.callSymbol(cpu, plat, "ALooper_prepare")
local looperLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(looperLo)
AArch64Cpu.setX(cpu, 0, looperLo, 0)
PlatformBridge.callSymbol(cpu, plat, "ALooper_acquire")
AArch64Cpu.setX(cpu, 0, looperLo, 0)
PlatformBridge.callSymbol(cpu, plat, "ALooper_release")
emitU32(coop.looperRefCount)

-- All 16 AConfiguration getters
PlatformBridge.callSymbol(cpu, plat, "AConfiguration_new")
local acfgLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(acfgLo)
AArch64Cpu.setX(cpu, 0, acfgLo, 0)
AArch64Cpu.setX(cpu, 1, ErrnoDefs.AASSET_MGR_HANDLE, 0)
PlatformBridge.callSymbol(cpu, plat, "AConfiguration_fromAssetManager")

local langVa = ARENA_BASE + 0x1300
local ctryVa = ARENA_BASE + 0x1308
AArch64Cpu.setX(cpu, 0, acfgLo, 0)
AArch64Cpu.setX(cpu, 1, langVa, 0)
PlatformBridge.callSymbol(cpu, plat, "AConfiguration_getLanguage")
emitBytes(readMemStr(cpu, langVa, 2))
AArch64Cpu.setX(cpu, 0, acfgLo, 0)
AArch64Cpu.setX(cpu, 1, ctryVa, 0)
PlatformBridge.callSymbol(cpu, plat, "AConfiguration_getCountry")
emitBytes(readMemStr(cpu, ctryVa, 2))

local aconfigGetters = {
	"AConfiguration_getMcc",
	"AConfiguration_getMnc",
	"AConfiguration_getOrientation",
	"AConfiguration_getTouchscreen",
	"AConfiguration_getDensity",
	"AConfiguration_getKeyboard",
	"AConfiguration_getNavigation",
	"AConfiguration_getKeysHidden",
	"AConfiguration_getNavHidden",
	"AConfiguration_getSdkVersion",
	"AConfiguration_getScreenSize",
	"AConfiguration_getScreenLong",
	"AConfiguration_getUiModeType",
	"AConfiguration_getUiModeNight",
}
for i = 1, #aconfigGetters do
	AArch64Cpu.setX(cpu, 0, acfgLo, 0)
	PlatformBridge.callSymbol(cpu, plat, aconfigGetters[i])
	emitU32(AArch64Cpu.getW(cpu, 0))
end
AArch64Cpu.setX(cpu, 0, acfgLo, 0)
PlatformBridge.callSymbol(cpu, plat, "AConfiguration_delete")

-- ALooper timeout & wake
AArch64Cpu.setW(cpu, 0, 0)
AArch64Cpu.setX(cpu, 1, 0, 0)
AArch64Cpu.setX(cpu, 2, 0, 0)
AArch64Cpu.setX(cpu, 3, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "ALooper_pollOnce")
emitU32(AArch64Cpu.getW(cpu, 0)) -- -3 (TIMEOUT)

AArch64Cpu.setX(cpu, 0, looperLo, 0)
PlatformBridge.callSymbol(cpu, plat, "ALooper_wake")
AArch64Cpu.setW(cpu, 0, 0xFFFFFFFF)
AArch64Cpu.setX(cpu, 1, 0, 0)
AArch64Cpu.setX(cpu, 2, 0, 0)
AArch64Cpu.setX(cpu, 3, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "ALooper_pollOnce")
emitU32(AArch64Cpu.getW(cpu, 0)) -- -1 (WAKE)

-- ALooper pipe ident mode & callback mode
AArch64Cpu.setX(cpu, 0, pfdsVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pipe")
local lrfd = AArch64Cpu.loadU32(cpu, pfdsVa)
local lwfd = AArch64Cpu.loadU32(cpu, pfdsVa + 4)

AArch64Cpu.setX(cpu, 0, looperLo, 0)
AArch64Cpu.setW(cpu, 1, lrfd)
AArch64Cpu.setW(cpu, 2, 7) -- ident
AArch64Cpu.setW(cpu, 3, 1) -- INPUT
AArch64Cpu.setX(cpu, 4, 0, 0) -- no cb
AArch64Cpu.setX(cpu, 5, 0x12345678, 0)
PlatformBridge.callSymbol(cpu, plat, "ALooper_addFd")
emitU32(AArch64Cpu.getW(cpu, 0))

writeCStr(cpu, pbufVa, "Q")
AArch64Cpu.setW(cpu, 0, lwfd)
AArch64Cpu.setX(cpu, 1, pbufVa, 0)
AArch64Cpu.setX(cpu, 2, 1, 0)
PlatformBridge.callSymbol(cpu, plat, "write")

local outFdVa = ARENA_BASE + 0x1320
local outEvVa = ARENA_BASE + 0x1324
local outDatVa = ARENA_BASE + 0x1328
AArch64Cpu.setW(cpu, 0, 0xFFFFFFFF)
AArch64Cpu.setX(cpu, 1, outFdVa, 0)
AArch64Cpu.setX(cpu, 2, outEvVa, 0)
AArch64Cpu.setX(cpu, 3, outDatVa, 0)
PlatformBridge.callSymbol(cpu, plat, "ALooper_pollOnce")
emitU32(AArch64Cpu.getW(cpu, 0)) -- 7
emitU32(AArch64Cpu.loadU32(cpu, outFdVa))
emitU32(AArch64Cpu.loadU32(cpu, outEvVa))
local odLo, odHi = AArch64Cpu.loadU64(cpu, outDatVa)
emitU64(odLo, odHi)

-- Re-register same FD with genuine callback CB_LOOPER_RVA
local cbOutVa = ARENA_BASE + 0x4000
AArch64Cpu.setX(cpu, 0, looperLo, 0)
AArch64Cpu.setW(cpu, 1, lrfd)
AArch64Cpu.setW(cpu, 2, 0xFFFFFFFE)
AArch64Cpu.setW(cpu, 3, 1)
AArch64Cpu.setX(cpu, 4, CB_LOOPER_RVA, 0)
AArch64Cpu.setX(cpu, 5, cbOutVa, 0)
PlatformBridge.callSymbol(cpu, plat, "ALooper_addFd")
AArch64Cpu.setW(cpu, 0, 0xFFFFFFFF)
AArch64Cpu.setX(cpu, 1, 0, 0)
AArch64Cpu.setX(cpu, 2, 0, 0)
AArch64Cpu.setX(cpu, 3, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "ALooper_pollOnce")
emitU32(AArch64Cpu.getW(cpu, 0)) -- -2 (CALLBACK)
emitU32(AArch64Cpu.loadU32(cpu, cbOutVa + 0))
emitU32(AArch64Cpu.loadU32(cpu, cbOutVa + 4))
local cbDLo, cbDHi = AArch64Cpu.loadU64(cpu, cbOutVa + 8)
emitU64(cbDLo, cbDHi)

-- Drain pipe & prove idle ALooper_pollOnce(-1) traps FAIL_CLOSED_ALOOPER_INFINITE_WAIT_DEADLOCK
AArch64Cpu.setW(cpu, 0, lrfd)
AArch64Cpu.setX(cpu, 1, poutVa, 0)
AArch64Cpu.setX(cpu, 2, 1, 0)
PlatformBridge.callSymbol(cpu, plat, "read")
local okLoopTrap, errLoopTrap = pcall(function()
	AArch64Cpu.setW(cpu, 0, 0xFFFFFFFF)
	AArch64Cpu.setX(cpu, 1, 0, 0)
	AArch64Cpu.setX(cpu, 2, 0, 0)
	AArch64Cpu.setX(cpu, 3, 0, 0)
	PlatformBridge.callSymbol(cpu, plat, "ALooper_pollOnce")
end)
emitU32(if (not okLoopTrap) and containsSub(tostring(errLoopTrap), "FAIL_CLOSED_ALOOPER_INFINITE_WAIT_DEADLOCK") then 1 else 0)
AArch64Cpu.setW(cpu, 0, lrfd)
PlatformBridge.callSymbol(cpu, plat, "close")
AArch64Cpu.setW(cpu, 0, lwfd)
PlatformBridge.callSymbol(cpu, plat, "close")

-- ============================================================================
-- 3. COOP: pthread_create/join, condvar handoff, __thread_local_data, _exit
-- ============================================================================
emitTag("COOP")
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk16thread20hardware_concurrencyEv")
emitU32(AArch64Cpu.getW(cpu, 0))

PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk119__thread_local_dataEv")
local tlsCellLo, _ = AArch64Cpu.getX(cpu, 0)
local tlsKey = AArch64Cpu.loadU32(cpu, tlsCellLo)
emitU32(tlsCellLo)
emitU32(tlsKey)
AArch64Cpu.setW(cpu, 0, tlsKey)
AArch64Cpu.setX(cpu, 1, 0x778899AA, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_setspecific")
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.setW(cpu, 0, tlsKey)
PlatformBridge.callSymbol(cpu, plat, "pthread_getspecific")
local tlsGotLo, tlsGotHi = AArch64Cpu.getX(cpu, 0)
emitU64(tlsGotLo, tlsGotHi)

-- Joinable worker #0
local th1OutVa = ARENA_BASE + 0x1400
local joinArgVa = ARENA_BASE + 0x4100
local joinRetVa = ARENA_BASE + 0x1410
AArch64Cpu.storeU32(cpu, joinArgVa, 0)
AArch64Cpu.setX(cpu, 0, th1OutVa, 0)
AArch64Cpu.setX(cpu, 1, 0, 0)
AArch64Cpu.setX(cpu, 2, CB_CHILD_JOIN_RVA, 0)
AArch64Cpu.setX(cpu, 3, joinArgVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_create")
emitU32(AArch64Cpu.getW(cpu, 0))
local th1Lo, _ = AArch64Cpu.loadU64(cpu, th1OutVa)
emitU32(th1Lo)

AArch64Cpu.setX(cpu, 0, th1Lo, 0)
AArch64Cpu.setX(cpu, 1, joinRetVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_join")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(AArch64Cpu.loadU32(cpu, joinArgVa))
local jrLo, jrHi = AArch64Cpu.loadU64(cpu, joinRetVa)
emitU64(jrLo, jrHi)

-- Detached condvar handoff worker #1
local pattrVa = ARENA_BASE + 0x1420
local mtxVa = ARENA_BASE + 0x1440
local condVa = ARENA_BASE + 0x1480
local condCtxVa = ARENA_BASE + 0x4200
local th2OutVa = ARENA_BASE + 0x14C0

AArch64Cpu.setX(cpu, 0, pattrVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_attr_init")
AArch64Cpu.setX(cpu, 0, pattrVa, 0)
AArch64Cpu.setW(cpu, 1, 1) -- PTHREAD_CREATE_DETACHED
PlatformBridge.callSymbol(cpu, plat, "pthread_attr_setdetachstate")
AArch64Cpu.setX(cpu, 0, pattrVa, 0)
AArch64Cpu.setX(cpu, 1, 65536, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_attr_setstacksize")

AArch64Cpu.setX(cpu, 0, mtxVa, 0)
AArch64Cpu.setX(cpu, 1, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_init")
AArch64Cpu.setX(cpu, 0, condVa, 0)
AArch64Cpu.setX(cpu, 1, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_cond_init")

AArch64Cpu.storeU32(cpu, condCtxVa + 0, 0)
AArch64Cpu.storeU64(cpu, condCtxVa + 8, mtxVa, 0)
AArch64Cpu.storeU64(cpu, condCtxVa + 16, condVa, 0)

AArch64Cpu.setX(cpu, 0, th2OutVa, 0)
AArch64Cpu.setX(cpu, 1, pattrVa, 0)
AArch64Cpu.setX(cpu, 2, CB_CHILD_COND_RVA, 0)
AArch64Cpu.setX(cpu, 3, condCtxVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_create")
emitU32(AArch64Cpu.getW(cpu, 0))

AArch64Cpu.setX(cpu, 0, mtxVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_lock")
AArch64Cpu.setX(cpu, 0, condVa, 0)
AArch64Cpu.setX(cpu, 1, mtxVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_cond_wait")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(AArch64Cpu.loadU32(cpu, condCtxVa + 0)) -- 1 (set by child!)
emitU32(coop.coopHandoffCount)

-- Negative proof: pthread_cond_wait with NO READY children traps FAIL_CLOSED_COOP_COND_WAIT_BLOCKED
local okCondTrap, errCondTrap = pcall(function()
	AArch64Cpu.setX(cpu, 0, condVa, 0)
	AArch64Cpu.setX(cpu, 1, mtxVa, 0)
	PlatformBridge.callSymbol(cpu, plat, "pthread_cond_wait")
end)
emitU32(if (not okCondTrap) and containsSub(tostring(errCondTrap), "FAIL_CLOSED_COOP_COND_WAIT_BLOCKED") then 1 else 0)
AArch64Cpu.setX(cpu, 0, mtxVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_unlock")
AArch64Cpu.setX(cpu, 0, pattrVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_attr_destroy")

-- Negative proof: controlled `_exit(42)` raises CONTROLLED_GUEST_EXIT
local okExitTrap, errExitTrap = pcall(function()
	AArch64Cpu.setW(cpu, 0, 42)
	PlatformBridge.callSymbol(cpu, plat, "_exit")
end)
emitU32(if (not okExitTrap) and containsSub(tostring(errExitTrap), "CONTROLLED_GUEST_EXIT: code=42") then 1 else 0)
emitU32(coop.exitCode)

-- ============================================================================
-- 4. DL: dlopen / dlsym / dlclose / dlerror (+ Layer-4 libvulkan.so fail-closed)
-- ============================================================================
emitTag("DL")
local dlNameVa = ARENA_BASE + 0x1500
local dlSymVa = ARENA_BASE + 0x1580

writeCStr(cpu, dlNameVa, "libsky_test_plugin.so")
AArch64Cpu.setX(cpu, 0, dlNameVa, 0)
AArch64Cpu.setW(cpu, 1, 2)
PlatformBridge.callSymbol(cpu, plat, "dlopen")
local dlH, _ = AArch64Cpu.getX(cpu, 0)
emitU32(dlH)

writeCStr(cpu, dlSymVa, "sky_test_sym")
AArch64Cpu.setX(cpu, 0, dlH, 0)
AArch64Cpu.setX(cpu, 1, dlSymVa, 0)
PlatformBridge.callSymbol(cpu, plat, "dlsym")
local symA, _ = AArch64Cpu.getX(cpu, 0)
emitU32(symA)

-- RTLD_DEFAULT (0) lookup
AArch64Cpu.setX(cpu, 0, 0, 0)
AArch64Cpu.setX(cpu, 1, dlSymVa, 0)
PlatformBridge.callSymbol(cpu, plat, "dlsym")
local symDef, _ = AArch64Cpu.getX(cpu, 0)
emitU32(symDef)

-- Missing symbol -> NULL + one-shot dlerror
writeCStr(cpu, dlSymVa, "missing_sym_s40")
AArch64Cpu.setX(cpu, 0, dlH, 0)
AArch64Cpu.setX(cpu, 1, dlSymVa, 0)
PlatformBridge.callSymbol(cpu, plat, "dlsym")
local missSym, _ = AArch64Cpu.getX(cpu, 0)
emitU32(missSym)
PlatformBridge.callSymbol(cpu, plat, "dlerror")
local err1Lo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(err1Lo)
emitBytes(readCStr(cpu, err1Lo))
PlatformBridge.callSymbol(cpu, plat, "dlerror")
local err2Lo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(err2Lo) -- 0 (cleared!)

-- dlclose & double-dlclose
AArch64Cpu.setX(cpu, 0, dlH, 0)
PlatformBridge.callSymbol(cpu, plat, "dlclose")
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.setX(cpu, 0, dlH, 0)
PlatformBridge.callSymbol(cpu, plat, "dlclose")
emitU32(AArch64Cpu.getW(cpu, 0))
PlatformBridge.callSymbol(cpu, plat, "dlerror")
local err3Lo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(if err3Lo ~= 0 then 1 else 0)

-- Layer-4 Vulkan fail-closed: dlopen("libvulkan.so", RTLD_NOW) -> NULL + dlerror
writeCStr(cpu, dlNameVa, "libvulkan.so")
AArch64Cpu.setX(cpu, 0, dlNameVa, 0)
AArch64Cpu.setW(cpu, 1, 2)
PlatformBridge.callSymbol(cpu, plat, "dlopen")
local vkH, _ = AArch64Cpu.getX(cpu, 0)
emitU32(vkH)
PlatformBridge.callSymbol(cpu, plat, "dlerror")
local vkErrLo, _ = AArch64Cpu.getX(cpu, 0)
emitBytes(readCStr(cpu, vkErrLo))
PlatformBridge.callSymbol(cpu, plat, "dlerror")
local vkErr2Lo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(vkErr2Lo)

-- ============================================================================
-- 5. JNI: JavaVM / JNIEnv positive + ClassLoader fallback + fail-closed traps
-- ============================================================================
emitTag("JNI")
local function callJniSlot(vtableVa: number, slotOff: number)
	local fnLo, fnHi = AArch64Cpu.loadU64(cpu, vtableVa + slotOff)
	AArch64Cpu.callIndirect(cpu, fnLo, fnHi, SENTINEL_LR, 0)
end

local actVa = JniEnv.initActivityStruct(cpu, jni)
emitU32(actVa)
local pEnvOutVa = ARENA_BASE + 0x1600
local pVmOutVa = ARENA_BASE + 0x1608

-- JavaVM::AttachCurrentThread (+0x20)
AArch64Cpu.setX(cpu, 0, ErrnoDefs.JAVAVM_OBJ_VA, 0)
AArch64Cpu.setX(cpu, 1, pEnvOutVa, 0)
AArch64Cpu.setX(cpu, 2, 0, 0)
callJniSlot(ErrnoDefs.JAVAVM_VTABLE_VA, 0x20)
emitU32(AArch64Cpu.getW(cpu, 0))
local envObjLo, _ = AArch64Cpu.loadU64(cpu, pEnvOutVa)
emitU32(envObjLo)

-- JNIEnv::GetJavaVM (+0x6D8)
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, pVmOutVa, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x6D8)
emitU32(AArch64Cpu.getW(cpu, 0))
local vmObjLo, _ = AArch64Cpu.loadU64(cpu, pVmOutVa)
emitU32(vmObjLo)

-- GetObjectClass(activity) (+0xF8)
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, jni.activityObjVa, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x0F8)
local gameActCls, _ = AArch64Cpu.getX(cpu, 0)
emitU32(gameActCls)

-- FindClass("com/tgc/sky/BuildConfig") (+0x030) & ExceptionCheck (+0x720)
local jStr1Va = ARENA_BASE + 0x1620
local jStr2Va = ARENA_BASE + 0x1680
local jStr3Va = ARENA_BASE + 0x16E0
writeCStr(cpu, jStr1Va, "com/tgc/sky/BuildConfig")
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, jStr1Va, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x030)
local bcCls, _ = AArch64Cpu.getX(cpu, 0)
emitU32(bcCls)
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x720)
emitU32(AArch64Cpu.getW(cpu, 0)) -- 0

-- GetStaticFieldID + GetStaticObjectField + GetStringUTFChars ("APPLICATION_ID")
writeCStr(cpu, jStr2Va, "APPLICATION_ID")
writeCStr(cpu, jStr3Va, "Ljava/lang/String;")
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, bcCls, 0)
AArch64Cpu.setX(cpu, 2, jStr2Va, 0)
AArch64Cpu.setX(cpu, 3, jStr3Va, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x480)
local fidAppId, _ = AArch64Cpu.getX(cpu, 0)
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, bcCls, 0)
AArch64Cpu.setX(cpu, 2, fidAppId, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x488)
local jstrAppId, _ = AArch64Cpu.getX(cpu, 0)
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, jstrAppId, 0)
AArch64Cpu.setX(cpu, 2, 0, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x548)
local utfAppId, _ = AArch64Cpu.getX(cpu, 0)
emitBytes(readCStr(cpu, utfAppId))

-- CallObjectMethodV (getAppVersion), CallIntMethodV (getAppBuildVersion), CallFloatMethodV (getDisplayMaxRefreshRate)
local vaListVa = ARENA_BASE + 0x1740
local vaGrSaveVa = ARENA_BASE + 0x1780

local function getMid(clsH: number, nm: string, sig: string): number
	writeCStr(cpu, jStr2Va, nm)
	writeCStr(cpu, jStr3Va, sig)
	AArch64Cpu.setX(cpu, 0, envObjLo, 0)
	AArch64Cpu.setX(cpu, 1, clsH, 0)
	AArch64Cpu.setX(cpu, 2, jStr2Va, 0)
	AArch64Cpu.setX(cpu, 3, jStr3Va, 0)
	callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x108)
	local mid, _ = AArch64Cpu.getX(cpu, 0)
	return mid
end

local midVer = getMid(gameActCls, "getAppVersion", "()Ljava/lang/String;")
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, jni.activityObjVa, 0)
AArch64Cpu.setX(cpu, 2, midVer, 0)
AArch64Cpu.setX(cpu, 3, vaListVa, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x118)
local jstrVer, _ = AArch64Cpu.getX(cpu, 0)
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, jstrVer, 0)
AArch64Cpu.setX(cpu, 2, 0, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x548)
local utfVer, _ = AArch64Cpu.getX(cpu, 0)
emitBytes(readCStr(cpu, utfVer))

local midBuild = getMid(gameActCls, "getAppBuildVersion", "()I")
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, jni.activityObjVa, 0)
AArch64Cpu.setX(cpu, 2, midBuild, 0)
AArch64Cpu.setX(cpu, 3, vaListVa, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x190)
emitU32(AArch64Cpu.getW(cpu, 0)) -- 325918

local midHz = getMid(gameActCls, "getDisplayMaxRefreshRate", "()F")
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, jni.activityObjVa, 0)
AArch64Cpu.setX(cpu, 2, midHz, 0)
AArch64Cpu.setX(cpu, 3, vaListVa, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x1C0)
emitU32(AArch64Cpu.getS(cpu, 0)) -- 0x42700000 (60.0f)

-- ClassLoader.loadClass(NewStringUTF("com.tgc.sky.BuildConfig")) via real ARM64 AAPCS64 va_list!
writeCStr(cpu, jStr1Va, "com/missing/Class")
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, jStr1Va, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x030)
local missCls, _ = AArch64Cpu.getX(cpu, 0)
emitU32(missCls)
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x720)
emitU32(AArch64Cpu.getW(cpu, 0)) -- 1 (pending exception!)
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x088) -- ExceptionClear
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x720)
emitU32(AArch64Cpu.getW(cpu, 0)) -- 0

writeCStr(cpu, jStr1Va, "com.tgc.sky.BuildConfig")
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, jStr1Va, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x538) -- NewStringUTF
local jstrDotBc, _ = AArch64Cpu.getX(cpu, 0)

writeCStr(cpu, jStr1Va, "java/lang/ClassLoader")
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, jStr1Va, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x030)
local clCls, _ = AArch64Cpu.getX(cpu, 0)
local midLoad = getMid(clCls, "loadClass", "(Ljava/lang/String;)Ljava/lang/Class;")
-- Construct exact ARM64 AAPCS64 va_list with arg0 = jstrDotBc at gr_top - 8
AArch64Cpu.storeU64(cpu, vaGrSaveVa + 0, jstrDotBc, 0)
AArch64Cpu.storeU64(cpu, vaListVa + 0, 0, 0) -- __stack
AArch64Cpu.storeU64(cpu, vaListVa + 8, vaGrSaveVa + 8, 0) -- __gr_top
AArch64Cpu.storeU64(cpu, vaListVa + 16, 0, 0) -- __vr_top
AArch64Cpu.storeU32(cpu, vaListVa + 24, 0xFFFFFFF8) -- __gr_offs = -8
AArch64Cpu.storeU32(cpu, vaListVa + 28, 0) -- __vr_offs
AArch64Cpu.setX(cpu, 0, envObjLo, 0)
AArch64Cpu.setX(cpu, 1, jni.classLoaderObjVa, 0)
AArch64Cpu.setX(cpu, 2, midLoad, 0)
AArch64Cpu.setX(cpu, 3, vaListVa, 0)
callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x118)
local loadedBcCls, _ = AArch64Cpu.getX(cpu, 0)
emitU32(if loadedBcCls == bcCls then 1 else 0)

-- Negative proof: unimplemented JNIEnv slot (+0x060) and JavaVM slot (+0x18) trap!
local okJniEnvTrap, errJniEnvTrap = pcall(function()
	callJniSlot(ErrnoDefs.JNIENV_VTABLE_VA, 0x060)
end)
emitU32(if (not okJniEnvTrap) and containsSub(tostring(errJniEnvTrap), "FAIL_CLOSED_JNI_SLOT_UNIMPLEMENTED") then 1 else 0)
local okJniVmTrap, errJniVmTrap = pcall(function()
	callJniSlot(ErrnoDefs.JAVAVM_VTABLE_VA, 0x018)
end)
emitU32(if (not okJniVmTrap) and containsSub(tostring(errJniVmTrap), "FAIL_CLOSED_JNI_SLOT_UNIMPLEMENTED") then 1 else 0)

-- ============================================================================
-- 6. CXX11: __shared_weak_count + basic_ostream + basic_stringbuf::str + istream + locale
-- ============================================================================
emitTag("CXX11")
local vtVa = ARENA_BASE + 0x1800
local ctrlVa = ARENA_BASE + 0x1840
AArch64Cpu.storeU32(cpu, SHARED_MARK_VA + 0, 0)
AArch64Cpu.storeU32(cpu, SHARED_MARK_VA + 4, 0)
AArch64Cpu.storeU64(cpu, vtVa + 0x10, CB_ZERO_SHARED_RVA, 0)
AArch64Cpu.storeU64(cpu, vtVa + 0x20, CB_ZERO_WEAK_RVA, 0)
AArch64Cpu.storeU64(cpu, ctrlVa + 0x00, vtVa, 0)
AArch64Cpu.storeU64(cpu, ctrlVa + 0x08, 1, 0) -- shared_owners = 1 (2 owners)
AArch64Cpu.storeU64(cpu, ctrlVa + 0x10, 0, 0) -- weak_owners = 0 (1 weak ref = shared group)

LibcxxIostream.releaseShared(libcxx, cpu, ctrlVa) -- 1 -> 0 (no callback yet)
emitU32(AArch64Cpu.loadU32(cpu, SHARED_MARK_VA + 0))
emitU32(AArch64Cpu.loadU32(cpu, SHARED_MARK_VA + 4))
LibcxxIostream.releaseShared(libcxx, cpu, ctrlVa) -- 0 -> -1 (triggers both __on_zero_shared & __on_zero_shared_weak!)
emitU32(AArch64Cpu.loadU32(cpu, SHARED_MARK_VA + 0))
emitU32(AArch64Cpu.loadU32(cpu, SHARED_MARK_VA + 4))
emitU32(libcxx.sharedZeroCalls)
emitU32(libcxx.weakZeroCalls)

-- basic_ostream -> basic_stringbuf::str() (long string > 22 B)
local sbVa = ARENA_BASE + 0x1900
local osVa = ARENA_BASE + 0x1980
local sentryVa = ARENA_BASE + 0x1A00
local sretLongVa = ARENA_BASE + 0x1A40
local sretShortVa = ARENA_BASE + 0x1A80
local sbShortVa = ARENA_BASE + 0x1AC0

AArch64Cpu.setX(cpu, 0, sbVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEEC2Ev")
AArch64Cpu.setX(cpu, 0, osVa, 0)
AArch64Cpu.setX(cpu, 1, sbVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk18ios_base4initEPv")

AArch64Cpu.setX(cpu, 0, sentryVa, 0)
AArch64Cpu.setX(cpu, 1, osVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE6sentryC1ERS3_")
emitU32(AArch64Cpu.loadU8(cpu, sentryVa))

local litVa = ARENA_BASE + 0x1B00
writeCStr(cpu, litVa, "v=")
AArch64Cpu.setX(cpu, 0, osVa, 0)
AArch64Cpu.setX(cpu, 1, litVa, 0)
AArch64Cpu.setX(cpu, 2, 2, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE5writeEPKcl")

AArch64Cpu.setX(cpu, 0, osVa, 0)
AArch64Cpu.setW(cpu, 1, 1)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEb")
AArch64Cpu.setX(cpu, 0, osVa, 0)
AArch64Cpu.setW(cpu, 1, string.byte(","))
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE3putEc")
AArch64Cpu.setX(cpu, 0, osVa, 0)
AArch64Cpu.setW(cpu, 1, 0xFFFFFFD6) -- -42
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEi")
AArch64Cpu.setX(cpu, 0, osVa, 0)
AArch64Cpu.setW(cpu, 1, string.byte(","))
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE3putEc")
AArch64Cpu.setX(cpu, 0, osVa, 0)
AArch64Cpu.setS(cpu, 0, Float754.f32ToBits(3.5))
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEf")
AArch64Cpu.setX(cpu, 0, osVa, 0)
AArch64Cpu.setW(cpu, 1, string.byte(","))
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE3putEc")
AArch64Cpu.setX(cpu, 0, osVa, 0)
local dLo, dHi = Float754.f64ToBits(-123.456)
AArch64Cpu.setD(cpu, 0, dLo, dHi)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEd")
AArch64Cpu.setX(cpu, 0, osVa, 0)
AArch64Cpu.setW(cpu, 1, string.byte(","))
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE3putEc")
AArch64Cpu.setX(cpu, 0, osVa, 0)
AArch64Cpu.setX(cpu, 1, 0x1234, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEPKv")
AArch64Cpu.setX(cpu, 0, osVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE5flushEv")

AArch64Cpu.setX(cpu, 0, sbVa, 0)
AArch64Cpu.setX(cpu, 8, sretLongVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNKSt6__ndk115basic_stringbufIcNS_11char_traitsIcEENS_9allocatorIcEEE3strEv")
emitU32(bit32.band(AArch64Cpu.loadU8(cpu, sretLongVa), 1)) -- 1 (long string)
emitBytes(readLibcxxString24(cpu, sretLongVa))

-- Short SSO string (<= 22 B)
LibcxxIostream.setStreamText(libcxx, sbShortVa, "SKY_SSO_OK")
AArch64Cpu.setX(cpu, 0, sbShortVa, 0)
AArch64Cpu.setX(cpu, 8, sretShortVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNKSt6__ndk115basic_stringbufIcNS_11char_traitsIcEENS_9allocatorIcEEE3strEv")
emitU32(bit32.band(AArch64Cpu.loadU8(cpu, sretShortVa), 1)) -- 0 (SSO)
emitBytes(readLibcxxString24(cpu, sretShortVa))

-- basic_istream: parse "  -42  3.25" + seekg(0)
local isVa = ARENA_BASE + 0x1B40
local outIntVa = ARENA_BASE + 0x1B80
local outFltVa = ARENA_BASE + 0x1B84
LibcxxIostream.setStreamText(libcxx, isVa, "  -42  3.25")
AArch64Cpu.setX(cpu, 0, isVa, 0)
AArch64Cpu.setX(cpu, 1, outIntVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERi")
emitU32(AArch64Cpu.loadU32(cpu, outIntVa))
AArch64Cpu.setX(cpu, 0, isVa, 0)
AArch64Cpu.setX(cpu, 1, outFltVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERf")
emitU32(AArch64Cpu.loadU32(cpu, outFltVa)) -- 0x40500000 (3.25f)
AArch64Cpu.setX(cpu, 0, isVa, 0)
AArch64Cpu.setX(cpu, 1, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE5seekgENS_4fposI9mbstate_tEE")
AArch64Cpu.storeU32(cpu, outIntVa, 0)
AArch64Cpu.setX(cpu, 0, isVa, 0)
AArch64Cpu.setX(cpu, 1, outIntVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERi")
emitU32(AArch64Cpu.loadU32(cpu, outIntVa)) -- -42 again

-- locale & setlocale
local locStrVa = ARENA_BASE + 0x1BC0
writeCStr(cpu, locStrVa, "C")
AArch64Cpu.setW(cpu, 0, 0)
AArch64Cpu.setX(cpu, 1, locStrVa, 0)
PlatformBridge.callSymbol(cpu, plat, "setlocale")
local locRet1, _ = AArch64Cpu.getX(cpu, 0)
emitBytes(readCStr(cpu, locRet1))
writeCStr(cpu, locStrVa, "fr_FR")
AArch64Cpu.setW(cpu, 0, 0)
AArch64Cpu.setX(cpu, 1, locStrVa, 0)
PlatformBridge.callSymbol(cpu, plat, "setlocale")
local locRet2, _ = AArch64Cpu.getX(cpu, 0)
emitU32(locRet2) -- 0

-- ============================================================================
-- 7. NEG: All 6/6 Layer-1 negative proofs + Layer-2 Domain-11/4/5 fail-closed traps
-- ============================================================================
emitTag("NEG")
local missPathVa = ARENA_BASE + 0x1C00
writeCStr(cpu, missPathVa, "Data/Scripts/Bin/AllLevelList.lua")
AArch64Cpu.setX(cpu, 0, missPathVa, 0)
AArch64Cpu.setW(cpu, 1, 0) -- O_RDONLY
PlatformBridge.callSymbol(cpu, plat, "open")
emitU32(AArch64Cpu.getW(cpu, 0)) -- 0xFFFFFFFF (-1)
emitU32(ErrnoDefs.getErrno(cpu)) -- 2 (ENOENT)

AArch64Cpu.setX(cpu, 0, ErrnoDefs.AASSET_MGR_HANDLE, 0)
AArch64Cpu.setX(cpu, 1, missPathVa, 0)
AArch64Cpu.setW(cpu, 2, 0)
PlatformBridge.callSymbol(cpu, plat, "AAssetManager_open")
local missAsset, _ = AArch64Cpu.getX(cpu, 0)
emitU32(missAsset) -- 0

-- EBADF on invalid FD 99
AArch64Cpu.setW(cpu, 0, 99)
AArch64Cpu.setX(cpu, 1, poutVa, 0)
AArch64Cpu.setX(cpu, 2, 4, 0)
PlatformBridge.callSymbol(cpu, plat, "read")
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(ErrnoDefs.getErrno(cpu)) -- 9 (EBADF)

-- Normal mutex self-deadlock trap
local dlMtxVa = ARENA_BASE + 0x1C80
AArch64Cpu.setX(cpu, 0, dlMtxVa, 0)
AArch64Cpu.setX(cpu, 1, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_init")
AArch64Cpu.setX(cpu, 0, dlMtxVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_lock")
local okMtxDl, errMtxDl = pcall(function()
	AArch64Cpu.setX(cpu, 0, dlMtxVa, 0)
	PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_lock")
end)
emitU32(if (not okMtxDl) and containsSub(tostring(errMtxDl), "FAIL_CLOSED_COOP_MUTEX_DEADLOCK") then 1 else 0)
AArch64Cpu.setX(cpu, 0, dlMtxVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_unlock")

-- pthread_kill(self, 6) trap
local okKill, errKill = pcall(function()
	AArch64Cpu.setX(cpu, 0, ErrnoDefs.PTHREAD_SELF_HANDLE, 0)
	AArch64Cpu.setW(cpu, 1, 6)
	PlatformBridge.callSymbol(cpu, plat, "pthread_kill")
end)
emitU32(if (not okKill) and containsSub(tostring(errKill), "FAIL_CLOSED_GUEST_PTHREAD_KILL_TRAP") then 1 else 0)

-- Unimplemented Layer-4/5/Domain-11 PLTs trap FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED
local unimplSyms = {
	"FMOD_Memory_GetStats",
	"socket",
	"_ZNSt6__ndk120__throw_system_errorEiPKc",
	"_ZNSt6__ndk113random_deviceclEv",
}
for i = 1, #unimplSyms do
	local sym = unimplSyms[i]
	local okU, errU = pcall(function()
		PlatformBridge.callSymbol(cpu, plat, sym)
	end)
	emitU32(if (not okU) and containsSub(tostring(errU), "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED") then 1 else 0)
end

-- Pure untouched CpuState has 0 platform PLT bindings
local pureMem = Memory.createLinear(4096, 0, 0x800)
local pureCpu = AArch64Cpu.create(pureMem, 0x60000800, 0, 0x60000000)
local dlopenPlt = PltManifest.BY_SYM["dlopen"]
emitU32(if pureCpu.fnTable[dlopenPlt] == nil then 1 else 0)

local finalStr = table.concat(outParts)
local outBuf = buffer.create(#finalStr)
buffer.writestring(outBuf, 0, finalStr, #finalStr)
return outBuf
