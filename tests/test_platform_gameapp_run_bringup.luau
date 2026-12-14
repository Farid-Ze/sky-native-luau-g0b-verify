--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_gameapp_run_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 41 Phase 3 (`G-4`): Real-binary `GameApp::Run` (`0x00CF49AC`) bring-up past Session 40's
	JNI slot `0x1F0` stop boundary under opt-in `enableLayer3 = true`:
	  - Stage A: Full `ANativeActivity_onCreate` (`0x00CE0890`) -> `android_app_entry` ->
	    `print_cur_config` -> `android_app_entry_thread` -> `GameApp::Init` (`0x00CF8570`) ->
	    `GameApp::Run` (`0x00CF49AC`) advancing past `playLogoSound()V` (`+0x1F0`, `[GameApp+0x16f]==1`)
	    and `tryReleaseLogoSound()Z` (`+0x130`, `[GameApp+0x16e]==1`), pumping `WorkerMgr` (`0x00CF94EC`),
	    and exiting cleanly on `destroyRequested` (`[android_app+0x64]==1`) -> `_exit(0)`.
	  - Stage B: Backgrounded `GameApp::Run` (`[GameApp+0x16c]==1`, `bgStartSec=1700000000`, `epoch=1700001800`)
	    executing Tick 1 (`SkyProgram+0x28` + `usleep` advancing clock `+1s`) and Tick 2 (`delta=1801 > 1800s` ->
	    `finishActivity()V` `+0x1F0` -> `[GameApp+0x16d]==1` clean return).
	  - Stage C:
	      C1: Real `WorkerMgr` ring-buffer `APP_CMD_INIT_WINDOW` (`cmd=1`) dispatch (`0x00CF94EC` ->
	          `0x00CE10E8` -> `0x00CF6374` -> `0x00CF47C0`) with `window==NULL` logging
	          `"InitWindow: No window assigned!"`.
	      C2: `GameApp::OnInitWindow` (`0x00CF47C0`) with non-NULL `ANativeWindow*` reaching exact
	          fail-closed Layer-4 boundary `PLT<ANativeWindow_getWidth@libandroid.so>` (`0x02C4B1E0`, `LR=0x00CF48D8`).
	      C3: `GameApp::SyncDisplayAndMotion` (`0x00CF6004`, `setMotionEnabled(Z)V`) &
	          `GameApp::OnResize` (`0x00CF8260`, `setDisplayWidth(1920)` / `setDisplayHeight(1080)` / `"Resize: w:1920 h:1080"`).
	      C4: `SkyProgram` vtable `+0x10` (`0x00CE2AB0`) core 10-manager allocation/init (`+0xB50..+0xB98`,
	          `"UnInitialized"` & `{"brand":"Unknown","model":"Unknown"}`) up to fail-closed `PLT<Entry>` (`0x02C4AF30`).
	Returns a single deterministic `buffer` hashed with `0`-byte drift across all `9/9` live backends.
]]

local Memory = require("../src/vm/memory")
local AArch64Cpu = require("../src/vm/aarch64_cpu")
local UopVm = require("../src/vm/aarch64_uop_vm")
local CanonicalRoElf = require("../src/core/sky_elf_canonical_ro/elf_ro_bundle")
local TierAS66Shard0 = require("../src/core/sky_uop_tier_a_ge48_4000_s66/shard_0")
local MetaShard0 = require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_0")
local ThirdPartyS69Shard0 = require("../src/core/sky_uop_3p_eksak_closure_4000_s69/shard_0")
local UnlockedBatch01 = require("../src/platform/unlocked_layer1_boot_and_vfs/uop_image")
local UnlockedAppBringup = require("../src/platform/unlocked_layer2_app_bringup/uop_image")
local UnlockedLayer3Run = require("../src/platform/unlocked_layer3_gameapp_run/uop_image")
local PlatformBridge = require("../src/platform/platform_bridge")

local ErrnoDefs = PlatformBridge.ErrnoDefs
local JniEnv = PlatformBridge.JniEnv

local ARENA_BASE = 0x60000000
local ARENA_TOTAL = 0x00400000
local SCRATCH_SPAN = 0x00080000
local SP_INIT = 0x603F8000
local STACK_CLEAR_OFF = 0x003D8000
local STACK_CLEAR_LEN = 0x00020000
local HEAP_BASE = 0x68000000
local HEAP_SIZE = 0x00400000
local SENTINEL_LR = 0x7FFF0000

local RVA_INIT_LOGGER = 0x00CE2604
local RVA_ON_CREATE = 0x00CE0890
local RVA_GAMEAPP_CTOR = 0x00CF8F58
local RVA_GAMEAPP_INIT = 0x00CF8570
local RVA_GAMEAPP_RUN = 0x00CF49AC
local RVA_WORKER_PUMP = 0x00CF94EC
local RVA_ON_INIT_WINDOW = 0x00CF47C0
local RVA_SYNC_MOTION = 0x00CF6004
local RVA_ON_RESIZE = 0x00CF8260
local RVA_SKYPROGRAM_V10 = 0x00CE2AB0
local RVA_PURE_RETURN_ZERO = 0x02AE86A4

local G_GAMEAPP_VA = 0x0308A638

local outParts: { string } = {}
local s8 = buffer.create(8)

local function emitTag(t: string)
	table.insert(outParts, t .. ":")
end

local function emitU32(v: number)
	buffer.writeu32(s8, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(outParts, buffer.readstring(s8, 0, 4))
end

local function emitBytes(s: string)
	emitU32(#s)
	table.insert(outParts, s)
end

local function containsSub(hay: string, needle: string): boolean
	return string.find(hay, needle, 1, true) ~= nil
end

local mem = Memory.createLinear(ARENA_TOTAL, 0, SP_INIT - ARENA_BASE)
local cpu = AArch64Cpu.create(mem, SP_INIT, 0, ARENA_BASE)
AArch64Cpu.enableHeap(cpu, HEAP_SIZE, HEAP_BASE)
local vm = UopVm.create(5000000)

local batchImgs: { UopVm.UopImage } = {
	CanonicalRoElf.SHARDS[1],
	CanonicalRoElf.SHARDS[2],
	CanonicalRoElf.SHARDS[3],
	TierAS66Shard0,
	MetaShard0,
	ThirdPartyS69Shard0,
	UnlockedBatch01,
	UnlockedAppBringup,
	UnlockedLayer3Run,
}
UopVm.mountImagesBatch(vm, cpu, batchImgs, true)
assert(vm.elfPageConflicts == 0, "Expected 0 ELF page conflicts")
UopVm.attachToCpu(vm, cpu)

-- Snapshot all RW ELF `.data`/`.bss` pages ONCE so every stage resets cleanly!
local rwPageVas: { number } = {}
local rwSnapshots: { [number]: buffer } = {}
for pva, pbuf in pairs(cpu.elfPages) do
	if not cpu.elfReadOnlyPages[pva] then
		table.insert(rwPageVas, pva)
		local snap = buffer.create(4096)
		buffer.copy(snap, 0, pbuf, 0, 4096)
		rwSnapshots[pva] = snap
	end
end
table.sort(rwPageVas)

local plat: PlatformBridge.PlatformState

local function resetStage(epochSec: number, destroyAfter: number, destroyFlagVa: number): PlatformBridge.PlatformState
	for i = 1, #rwPageVas do
		local pva = rwPageVas[i]
		buffer.copy(cpu.elfPages[pva], 0, rwSnapshots[pva], 0, 4096)
	end
	buffer.fill(mem.buf, 0, 0, SCRATCH_SPAN)
	buffer.fill(mem.buf, STACK_CLEAR_OFF, 0, STACK_CLEAR_LEN)
	AArch64Cpu.resetHeap(cpu)
	plat = PlatformBridge.new({
		realtimeEpochSec = epochSec,
		monoNsLo = 500000000,
		monoNsHi = 0,
		stepNs = 1000,
		enableLayer3 = true,
		androidConfig = {
			language = "en",
			country = "US",
			mcc = 310,
			mnc = 260,
			density = 420,
			sdkVersion = 34,
		},
		jniConfig = {
			buildConfig = {
				APPLICATION_ID = "com.tgc.sky.android",
				SKY_SERVER_HOSTNAME = "live.radiance.thatgamecompany.com",
				SKY_BRANCH_NAME = "live",
				SKY_STAGE_NAME = "Live",
				SKY_BUILD_ACCESS_KEY = "TEST_KEY_S41",
			},
			appVersion = "0.35.2",
			appBuildVersion = 325918,
			platformName = "Android",
			displayMaxRefreshRate = 60.0,
			logoSoundReleased = true,
			destroyAfterJniCalls = destroyAfter,
			destroyFlagVa = destroyFlagVa,
		},
	})
	PlatformBridge.attach(cpu, plat)
	local jni = plat.jni
	assert(jni ~= nil)
	JniEnv.initActivityStruct(cpu, jni)
	return plat
end

local function execFn(rva: number, a0: number?, a1: number?, a2: number?, a3: number?)
	AArch64Cpu.resetRegisters(cpu, SP_INIT, 0)
	AArch64Cpu.setX(cpu, 30, SENTINEL_LR, 0)
	if a0 ~= nil then AArch64Cpu.setX(cpu, 0, bit32.band(a0, 0xFFFFFFFF), 0) end
	if a1 ~= nil then AArch64Cpu.setX(cpu, 1, bit32.band(a1, 0xFFFFFFFF), 0) end
	if a2 ~= nil then AArch64Cpu.setX(cpu, 2, bit32.band(a2, 0xFFFFFFFF), 0) end
	if a3 ~= nil then AArch64Cpu.setX(cpu, 3, bit32.band(a3, 0xFFFFFFFF), 0) end
	UopVm.execute(vm, cpu, rva, 5000000)
end

-- ============================================================================
-- STAGE A: Full `ANativeActivity_onCreate` -> `GameApp::Init` -> `GameApp::Run`
-- advancing cleanly past `+0x1F0` (`playLogoSound`) & `+0x130` (`tryReleaseLogoSound`)
-- and exiting cleanly on `destroyRequested` -> `_exit(0)`
-- ============================================================================
emitTag("STAGE_A_ONCREATE_RUN")
resetStage(1700000000, 2, 0x68000064)
local jniA = plat.jni
assert(jniA ~= nil)
emitU32(plat.implementedPltBoundCount)
emitU32(plat.failClosedPltBoundCount)
emitU32(jniA.implementedSlotsCount) -- 22
emitU32(jniA.failClosedSlotsCount) -- 234

execFn(RVA_INIT_LOGGER)
local okA, errA = pcall(function()
	execFn(RVA_ON_CREATE, ErrnoDefs.ANATIVE_ACTIVITY_VA, 0, 0)
end)
emitU32(if (not okA) and containsSub(tostring(errA), "CONTROLLED_GUEST_EXIT") then 1 else 0)
local gaA, _ = AArch64Cpu.loadU64(cpu, G_GAMEAPP_VA)
emitU32(if gaA ~= 0 then 1 else 0)
emitU32(AArch64Cpu.loadU8(cpu, gaA + 0x16F)) -- playLogoSound completed = 1
emitU32(AArch64Cpu.loadU8(cpu, gaA + 0x16E)) -- tryReleaseLogoSound completed = 1
emitU32(#jniA.jniEvents)
for i = 1, #jniA.jniEvents do
	emitBytes(jniA.jniEvents[i])
end
emitU32(jniA.jniEventDigestFnv1a)
emitU32(plat.clockEnv.logTotalCount)
emitU32(plat.clockEnv.logDigestFnv1a)

-- ============================================================================
-- STAGE B: Backgrounded `GameApp::Run` (`usleep` tick + `> 1800s` `finishActivity()V`)
-- ============================================================================
emitTag("STAGE_B_BG_TIMEOUT")
resetStage(1700001800, 0, 0)
local jniB = plat.jni
assert(jniB ~= nil)
execFn(RVA_INIT_LOGGER)

local appVa = ARENA_BASE + 0x1000
local gaVa = ARENA_BASE + 0x2000
local pipeVa = ARENA_BASE + 0x1800
AArch64Cpu.storeU64(cpu, appVa + 0x18, ErrnoDefs.ANATIVE_ACTIVITY_VA, 0)
AArch64Cpu.setX(cpu, 0, appVa + 0x68, 0)
AArch64Cpu.setX(cpu, 1, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_init")
AArch64Cpu.setX(cpu, 0, appVa + 0x90, 0)
AArch64Cpu.setX(cpu, 1, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "pthread_cond_init")
AArch64Cpu.setX(cpu, 0, pipeVa, 0)
PlatformBridge.callSymbol(cpu, plat, "pipe")
AArch64Cpu.storeU32(cpu, appVa + 0xC0, AArch64Cpu.loadU32(cpu, pipeVa))
AArch64Cpu.storeU32(cpu, appVa + 0xC4, AArch64Cpu.loadU32(cpu, pipeVa + 4))

execFn(RVA_GAMEAPP_CTOR, gaVa)
execFn(RVA_GAMEAPP_INIT, gaVa, appVa)

-- Backgrounded at 1700000000 while clock starts at 1700001800 -> Tick 1 calls usleep (+1s), Tick 2 calls finishActivity()V!
AArch64Cpu.storeU8(cpu, gaVa + 0x16C, 1)
AArch64Cpu.storeU64(cpu, gaVa + 0x170, 1700000000, 0)
local usleepBefore = plat.callCounts["usleep"] or 0
execFn(RVA_GAMEAPP_RUN, gaVa)
local usleepDelta = (plat.callCounts["usleep"] or 0) - usleepBefore
emitU32(usleepDelta) -- 1
emitU32(AArch64Cpu.loadU8(cpu, gaVa + 0x16D)) -- 1 (clean loop exit flag)
emitU32(#jniB.jniEvents)
for i = 1, #jniB.jniEvents do
	emitBytes(jniB.jniEvents[i])
end
emitU32(jniB.jniEventDigestFnv1a)

-- ============================================================================
-- STAGE C: WorkerMgr `APP_CMD_INIT_WINDOW` (NULL & non-NULL Layer-4 boundary),
-- `SyncDisplayAndMotion`, `OnResize`, and `SkyProgram` vtable `+0x10` (`0x00CE2AB0`)
-- ============================================================================
emitTag("STAGE_C_WINDOW_AND_SKYPROGRAM")

-- C1: Push `APP_CMD_INIT_WINDOW` (`cmd = 1`) into real `WorkerMgr` ring buffer (`[ga+0x20]`) with `window == NULL`!
local workerMgrVa, _ = AArch64Cpu.loadU64(cpu, gaVa + 0x20)
AArch64Cpu.storeU64(cpu, appVa + 0x48, 0, 0) -- window = NULL
AArch64Cpu.storeU64(cpu, appVa + 0xD8, 0, 0) -- pendingWindow = NULL
-- Slot 0 at `workerMgrVa + 8`: kind=0 (AppCmd), cmd=1 (`APP_CMD_INIT_WINDOW`), write_idx=1, read_idx=0
AArch64Cpu.storeU32(cpu, workerMgrVa + 8 + 0, 0)
AArch64Cpu.storeU32(cpu, workerMgrVa + 8 + 8, 1)
AArch64Cpu.storeU32(cpu, workerMgrVa + 4, 0)
AArch64Cpu.storeU32(cpu, workerMgrVa + 0, 1)
local logCountBefore = plat.clockEnv.logTotalCount
execFn(RVA_WORKER_PUMP, workerMgrVa, gaVa)
emitU32(AArch64Cpu.loadU32(cpu, workerMgrVa + 4)) -- read_idx advanced to 1
local foundNoWinMsg = 0
for i = 1, #plat.clockEnv.logRing do
	if containsSub(plat.clockEnv.logRing[i].message, "InitWindow: No window assigned!") then
		foundNoWinMsg = 1
		break
	end
end
emitU32(if plat.clockEnv.logTotalCount > logCountBefore then 1 else 0)
emitU32(foundNoWinMsg)

-- C2: `GameApp::OnInitWindow` (`0x00CF47C0`) with non-NULL `ANativeWindow*` -> exact Layer-4 `ANativeWindow_getWidth` (`0x02C4B1E0`)!
local rendVa = ARENA_BASE + 0x3000
local rendVt = ARENA_BASE + 0x3100
AArch64Cpu.storeU64(cpu, rendVa, rendVt, 0)
for slot = 0, 0x1F8, 8 do
	AArch64Cpu.storeU64(cpu, rendVt + slot, RVA_PURE_RETURN_ZERO, 0)
end
AArch64Cpu.storeU64(cpu, gaVa + 0x10, rendVa, 0)
local okL4, errL4 = pcall(function()
	execFn(RVA_ON_INIT_WINDOW, gaVa, 0x7FFE1234)
end)
local errL4Str = tostring(errL4)
emitU32(
	if (not okL4)
		and containsSub(errL4Str, "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED")
		and containsSub(errL4Str, "ANativeWindow_getWidth")
		and containsSub(errL4Str, "0x02C4B1E0")
	then 1 else 0
)

-- C3a: `GameApp::SyncDisplayAndMotion` (`0x00CF6004`) exercising `setMotionEnabled(Z)V` (`+0x1F0`)
AArch64Cpu.storeU8(cpu, gaVa + 0x16A, 1)
AArch64Cpu.storeU8(cpu, gaVa + 0x169, 1)
local _okSync, _errSync = pcall(function()
	execFn(RVA_SYNC_MOTION, gaVa)
end)
-- C3b: `GameApp::OnResize` (`0x00CF8260`, 1920x1080) exercising `setDisplayWidth`/`setDisplayHeight` & `"Resize: w:1920 h:1080"`
local okRes, errRes = pcall(function()
	execFn(RVA_ON_RESIZE, gaVa, 1920, 1080)
end)
emitU32(if (not okRes) and containsSub(tostring(errRes), "FAIL_CLOSED_JNI_UNKNOWN_METHOD_ID") then 1 else 0)
local foundResizeMsg = 0
for i = 1, #plat.clockEnv.logRing do
	if containsSub(plat.clockEnv.logRing[i].message, "Resize: w:1920 h:1080") then
		foundResizeMsg = 1
		break
	end
end
emitU32(foundResizeMsg)
emitU32(#jniB.jniEvents)
for i = 1, #jniB.jniEvents do
	emitBytes(jniB.jniEvents[i])
end
emitU32(jniB.jniEventDigestFnv1a)

-- C4: `SkyProgram` vtable `+0x10` (`0x00CE2AB0`) core 10-manager initialization up to fail-closed `PLT<Entry>` (`0x02C4AF30`)
local skyProgVa, _ = AArch64Cpu.loadU64(cpu, gaVa + 0x18)
local okV10, errV10 = pcall(function()
	execFn(RVA_SKYPROGRAM_V10, skyProgVa)
end)
local errV10Str = tostring(errV10)
emitU32(
	if (not okV10)
		and containsSub(errV10Str, "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED")
		and containsSub(errV10Str, "Entry")
		and containsSub(errV10Str, "0x02C4AF30")
	then 1 else 0
)
local nonNullMgrs = 0
for i = 0, 9 do
	local mLo, mHi = AArch64Cpu.loadU64(cpu, skyProgVa + 0xB50 + i * 8)
	if mLo ~= 0 or mHi ~= 0 then
		nonNullMgrs += 1
	end
end
emitU32(nonNullMgrs) -- 10/10 core SkyProgram sub-managers allocated!
emitU32(plat.clockEnv.logTotalCount)
emitU32(plat.clockEnv.logDigestFnv1a)

local joined = table.concat(outParts)
local outBuf = buffer.create(#joined)
buffer.writestring(outBuf, 0, joined, #joined)
return outBuf
