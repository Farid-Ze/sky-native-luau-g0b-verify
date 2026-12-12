--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_gameapp_init_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Real-binary `libBootloader.so` Layer-2 boot & `GameApp::Init` bring-up differential suite:
	  - Stage 1: `.init_array[2]` (`0x00CE2604`) + `SetAssetManager` (`0x00D0C0E8`)
	  - Stage 2: `GameApp::GameApp` (`0x00CF8F58`) + `GameApp::Init` (`0x00CF8570`, primary `FindClass`)
	  - Stage 3: `GameApp::GameApp` + `GameApp::Init` (`forceFindClassFallback = true`, `ClassLoader.loadClass`)
	  - Stage 4: Full `ANativeActivity_onCreate` (`0x00CE0890`) -> `android_app_entry` (`0x00CE0510`) ->
	    `print_cur_config` (`0x00CE0A8C`) -> `android_app_entry_thread` (`0x00CF8DC4`) -> `GameApp::Init` ->
	    `WorkerMgr` (`0x00CF9010`/`0x00CF9130`/`0x00CFA028`) -> `GameApp::Run` (`0x00CF49AC`) -> exact
	    post-init fail-closed `FAIL_CLOSED_JNI_SLOT_UNIMPLEMENTED` (`slot_offset=0x1F0`)
	  - Stage 5: Real Layer-4 (`0x00DC1710` `VulkanLoader` -> `-3`) & Layer-3 (`0x00D05064`/`0x00D0BA8C`
	    missing `Data/Scripts/Bin/AllLevelList.lua` -> `NULL` / `-ENOENT`) boundary witnesses.
	Returns a single deterministic `buffer` hashed with 0-byte drift across all 9/9 live backends.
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
local PlatformBridge = require("../src/platform/platform_bridge")

local ErrnoDefs = PlatformBridge.ErrnoDefs
local JniEnv = PlatformBridge.JniEnv

local ARENA_BASE = 0x60000000
local ARENA_TOTAL = 0x00400000 -- 4 MiB
local SCRATCH_SPAN = 0x00080000 -- 512 KiB
local SP_INIT = 0x603F8000
local STACK_CLEAR_OFF = 0x003D8000 -- clear 128 KiB below SP (`BootloaderLog` uses ~36 KiB stack!)
local STACK_CLEAR_LEN = 0x00020000
local HEAP_BASE = 0x68000000
local HEAP_SIZE = 0x00200000 -- 2 MiB
local SENTINEL_LR = 0x7FFF0000

-- Real `libBootloader.so` RVAs
local RVA_INIT_LOGGER = 0x00CE2604
local RVA_ON_CREATE = 0x00CE0890
local RVA_SET_ASSET_MGR = 0x00D0C0E8
local RVA_GAMEAPP_CTOR = 0x00CF8F58
local RVA_GAMEAPP_INIT = 0x00CF8570
local RVA_VULKAN_LOADER = 0x00DC1710
local RVA_AASSET_STREAM_CTOR = 0x00D05064
local RVA_FILE_STREAM_CTOR = 0x00D0BA8C

local G_GAMEAPP_VA = 0x0308A638
local G_SYS_IO_PTR_VA = 0x0308AAB8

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

local function writeCStr(cpu: AArch64Cpu.CpuState, addr: number, s: string)
	for i = 1, #s do
		AArch64Cpu.storeU8(cpu, addr + i - 1, string.byte(s, i))
	end
	AArch64Cpu.storeU8(cpu, addr + #s, 0)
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

-- Mount CanonicalRoElf + 3 pure shards (17 pure callees) + Batch 01 (`0x00CE1A7C`/`0x00CE2604`/VFS) + AppBringup (17 new FDEs)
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
}
UopVm.mountImagesBatch(vm, cpu, batchImgs, true)
assert(vm.elfPageConflicts == 0, "Expected 0 ELF page conflicts")
UopVm.attachToCpu(vm, cpu)

-- Snapshot all RW ELF pages ONCE so every stage resets cleanly to initial ELF `.data`/`.bss` state!
local rwPageVas: { number } = {}
local rwPageSnapshots: { [number]: buffer } = {}
for pva, pbuf in pairs(cpu.elfPages) do
	if not cpu.elfReadOnlyPages[pva] then
		table.insert(rwPageVas, pva)
		local snap = buffer.create(4096)
		buffer.copy(snap, 0, pbuf, 0, 4096)
		rwPageSnapshots[pva] = snap
	end
end
table.sort(rwPageVas)

local plat: PlatformBridge.PlatformState = PlatformBridge.new({ enableLayer2 = true })

local function resetStage(forceFallback: boolean): PlatformBridge.PlatformState
	for i = 1, #rwPageVas do
		local pva = rwPageVas[i]
		buffer.copy(cpu.elfPages[pva], 0, rwPageSnapshots[pva], 0, 4096)
	end
	buffer.fill(mem.buf, 0, 0, SCRATCH_SPAN)
	buffer.fill(mem.buf, STACK_CLEAR_OFF, 0, STACK_CLEAR_LEN)
	AArch64Cpu.resetHeap(cpu)
	plat = PlatformBridge.new({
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
			forceFindClassFallback = forceFallback,
		},
	})
	PlatformBridge.attach(cpu, plat)
	local jni = plat.jni
	assert(jni ~= nil, "JNI must be enabled in Layer 2")
	JniEnv.initActivityStruct(cpu, jni)
	return plat
end

local function execFn(
	rva: number,
	x0Lo: number?, x0Hi: number?,
	x1Lo: number?, x1Hi: number?,
	x2Lo: number?, x2Hi: number?,
	x3Lo: number?, x3Hi: number?
)
	AArch64Cpu.resetRegisters(cpu, SP_INIT, 0)
	AArch64Cpu.setX(cpu, 30, SENTINEL_LR, 0)
	if x0Lo ~= nil then AArch64Cpu.setX(cpu, 0, x0Lo, x0Hi or 0) end
	if x1Lo ~= nil then AArch64Cpu.setX(cpu, 1, x1Lo, x1Hi or 0) end
	if x2Lo ~= nil then AArch64Cpu.setX(cpu, 2, x2Lo, x2Hi or 0) end
	if x3Lo ~= nil then AArch64Cpu.setX(cpu, 3, x3Lo, x3Hi or 0) end
	UopVm.execute(vm, cpu, rva, 5000000)
end

-- ============================================================================
-- Stage 1: `.init_array[2]` (`0x00CE2604`) + `SetAssetManager` (`0x00D0C0E8`)
-- ============================================================================
emitTag("SET_AM")
resetStage(false)
execFn(RVA_INIT_LOGGER)
local sysIoVa = ARENA_BASE + 0x4000 -- 0x2500 B zeroed buffer
AArch64Cpu.storeU64(cpu, G_SYS_IO_PTR_VA, sysIoVa, 0)
local fakeJavaAm = 0x7FFD3010
execFn(RVA_SET_ASSET_MGR, ErrnoDefs.JNIENV_OBJ_VA, 0, 0, 0, fakeJavaAm, 0)
local storedRefLo, _ = AArch64Cpu.loadU64(cpu, sysIoVa + 0x2460)
local storedAmLo, _ = AArch64Cpu.loadU64(cpu, sysIoVa + 0x2458)
emitU32(storedRefLo)
emitU32(storedAmLo) -- 0x7FFEB000 (AASSET_MGR_HANDLE)
emitU32(plat.clockEnv.logTotalCount)
emitU32(plat.clockEnv.logDigestFnv1a)

-- Helper to run Stage 2 (primary) or Stage 3 (ClassLoader.loadClass fallback)
local function runGameAppInitStage(tag: string, forceFallback: boolean)
	emitTag(tag)
	resetStage(forceFallback)
	execFn(RVA_INIT_LOGGER)

	-- Prepare valid `android_app` (`0x130 B`) with activity, real pipe FDs, mutex & cond
	local appVa = ARENA_BASE + 0x1000
	local gameAppVa = ARENA_BASE + 0x2000
	local pipeOutVa = ARENA_BASE + 0x1800
	AArch64Cpu.storeU64(cpu, appVa + 0x18, ErrnoDefs.ANATIVE_ACTIVITY_VA, 0)
	AArch64Cpu.setX(cpu, 0, appVa + 0x68, 0)
	AArch64Cpu.setX(cpu, 1, 0, 0)
	PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_init")
	AArch64Cpu.setX(cpu, 0, appVa + 0x90, 0)
	AArch64Cpu.setX(cpu, 1, 0, 0)
	PlatformBridge.callSymbol(cpu, plat, "pthread_cond_init")
	AArch64Cpu.setX(cpu, 0, pipeOutVa, 0)
	PlatformBridge.callSymbol(cpu, plat, "pipe")
	local rfd = AArch64Cpu.loadU32(cpu, pipeOutVa)
	local wfd = AArch64Cpu.loadU32(cpu, pipeOutVa + 4)
	AArch64Cpu.storeU32(cpu, appVa + 0xC0, rfd)
	AArch64Cpu.storeU32(cpu, appVa + 0xC4, wfd)

	-- 1) GameApp::GameApp (`0x00CF8F58`)
	execFn(RVA_GAMEAPP_CTOR, gameAppVa, 0)
	emitU32(AArch64Cpu.loadU32(cpu, gameAppVa + 0x180)) -- 30.0f = 0x41F00000

	-- 2) GameApp::Init (`0x00CF8570`)
	execFn(RVA_GAMEAPP_INIT, gameAppVa, 0, appVa, 0)

	local envLo, _ = AArch64Cpu.loadU64(cpu, gameAppVa + 0x28)
	local thrLo, _ = AArch64Cpu.loadU64(cpu, gameAppVa + 0x38)
	local isLive = AArch64Cpu.loadU8(cpu, gameAppVa + 0x40)
	local vrrBits = AArch64Cpu.loadU32(cpu, gameAppVa + 0x180)
	local globGaLo, _ = AArch64Cpu.loadU64(cpu, G_GAMEAPP_VA)
	local skyProgLo, _ = AArch64Cpu.loadU64(cpu, gameAppVa + 0x18)
	local workerMgrLo, _ = AArch64Cpu.loadU64(cpu, gameAppVa + 0x20)

	emitU32(envLo)
	emitU32(thrLo)
	emitU32(isLive)
	emitU32(vrrBits) -- 60.0f = 0x42700000
	emitU32(if globGaLo == gameAppVa then 1 else 0)

	-- Verify SkyProgram fields
	local vt0Lo, _ = AArch64Cpu.loadU64(cpu, skyProgLo + 0x00)
	local vt1Lo, _ = AArch64Cpu.loadU64(cpu, skyProgLo + 0x08)
	local backPtrLo, _ = AArch64Cpu.loadU64(cpu, skyProgLo + 0xBB0)
	emitU32(vt0Lo) -- 0x02C53380
	emitU32(vt1Lo) -- 0x02C51B98
	emitU32(if backPtrLo == gameAppVa then 1 else 0)
	emitU32(AArch64Cpu.loadU32(cpu, skyProgLo + 0x10)) -- 0
	emitU32(AArch64Cpu.loadU32(cpu, skyProgLo + 0x14)) -- 35
	emitU32(AArch64Cpu.loadU32(cpu, skyProgLo + 0x18)) -- 2
	emitU32(AArch64Cpu.loadU32(cpu, skyProgLo + 0x1C)) -- 325918
	emitBytes(readCStr(cpu, skyProgLo + 0x60)) -- "Android"
	emitBytes(readCStr(cpu, skyProgLo + 0x150)) -- "com.tgc.sky.android"
	emitBytes(readCStr(cpu, skyProgLo + 0x20)) -- "live.radiance.thatgamecompany.com"
	emitBytes(readCStr(cpu, skyProgLo + 0x80)) -- "live"
	emitBytes(readCStr(cpu, skyProgLo + 0xA0)) -- "Live"
	emitBytes(readCStr(cpu, skyProgLo + 0xC0)) -- "TEST_KEY_S40"

	-- Verify WorkerMgr cooperative handoff post-conditions
	local looperLo, _ = AArch64Cpu.loadU64(cpu, appVa + 0x38)
	local appRunning = AArch64Cpu.loadU32(cpu, appVa + 0x100)
	local workerInitFlag = AArch64Cpu.loadU8(cpu, workerMgrLo + 0x8E18)
	emitU32(looperLo) -- 0x7FFD0000
	emitU32(appRunning) -- 1
	emitU32(workerInitFlag) -- 0
	local cl = plat.coopLooper
	assert(cl ~= nil)
	emitU32(cl.coopHandoffCount)
	emitBytes(plat.sync.threadName)
	emitU32(plat.clockEnv.logTotalCount)
	emitU32(plat.clockEnv.logDigestFnv1a)
end

-- Stage 2 & Stage 3
runGameAppInitStage("GAMEAPP_INIT_PRIMARY", false)
runGameAppInitStage("GAMEAPP_INIT_FALLBACK", true)

-- ============================================================================
-- Stage 4: Full `ANativeActivity_onCreate` (`0x00CE0890`) -> `android_app_entry` ->
-- `print_cur_config` -> `android_app_entry_thread` -> `GameApp::Init` -> `GameApp::Run` ->
-- exact fail-closed post-init JNI boundary (`slot_offset=0x1F0`)
-- ============================================================================
emitTag("ANATIVE_ONCREATE_CHAIN")
resetStage(false)
execFn(RVA_INIT_LOGGER)
local okBoot, errBoot = pcall(function()
	execFn(RVA_ON_CREATE, ErrnoDefs.ANATIVE_ACTIVITY_VA, 0, 0, 0, 0, 0)
end)
local bootErrStr = tostring(errBoot)
emitU32(if (not okBoot) and containsSub(bootErrStr, "FAIL_CLOSED_JNI_SLOT_UNIMPLEMENTED") and containsSub(bootErrStr, "slot_offset=0x1F0") then 1 else 0)
local chainGaLo, _ = AArch64Cpu.loadU64(cpu, G_GAMEAPP_VA)
emitU32(if chainGaLo ~= 0 then 1 else 0)
emitU32(AArch64Cpu.loadU32(cpu, chainGaLo + 0x180)) -- 60.0f
local chainSkyLo, _ = AArch64Cpu.loadU64(cpu, chainGaLo + 0x18)
local chainVtLo, _ = AArch64Cpu.loadU64(cpu, chainSkyLo + 0x00)
emitU32(chainVtLo) -- 0x02C53380
emitBytes(readCStr(cpu, chainSkyLo + 0x60)) -- "Android"
emitBytes(readCStr(cpu, chainSkyLo + 0x150)) -- "com.tgc.sky.android"
local clChain = plat.coopLooper
assert(clChain ~= nil)
emitU32(clChain.coopHandoffCount) -- 2 nested cooperative workers!
emitU32(plat.clockEnv.logTotalCount)
emitU32(plat.clockEnv.logDigestFnv1a)

-- ============================================================================
-- Stage 5: Real Layer-4 (`0x00DC1710` VulkanLoader) & Layer-3 (missing Sky asset) boundaries
-- ============================================================================
emitTag("BOUNDARIES_L3_L4")
resetStage(false)

-- Layer-4 VulkanLoader (`0x00DC1710`) -> dlopen("libvulkan.so.1") NULL -> dlopen("libvulkan.so") NULL -> returns -3
execFn(RVA_VULKAN_LOADER)
emitU32(AArch64Cpu.getW(cpu, 0)) -- 0xFFFFFFFD (-3 = VK_ERROR_INITIALIZATION_FAILED)
PlatformBridge.callSymbol(cpu, plat, "dlerror")
local vkErrLo, _ = AArch64Cpu.getX(cpu, 0)
emitBytes(readCStr(cpu, vkErrLo))

-- Layer-3 Missing Sky Asset (`Data/Scripts/Bin/AllLevelList.lua`) via real Batch-01 AAsset & FILE* ctors
local missPathVa = ARENA_BASE + 0x3000
local aassetObjVa = ARENA_BASE + 0x3200
local fileObjVa = ARENA_BASE + 0x3400
local modeRbVa = ARENA_BASE + 0x3600
writeCStr(cpu, missPathVa, "Data/Scripts/Bin/AllLevelList.lua")
writeCStr(cpu, modeRbVa, "rb")

execFn(RVA_AASSET_STREAM_CTOR, aassetObjVa, 0, ErrnoDefs.AASSET_MGR_HANDLE, 0, missPathVa, 0)
local aaHandleLo, _ = AArch64Cpu.loadU64(cpu, aassetObjVa + 0x08)
emitU32(aaHandleLo) -- 0 (NULL)

execFn(RVA_FILE_STREAM_CTOR, fileObjVa, 0, missPathVa, 0, modeRbVa, 0)
local fpHandleLo, _ = AArch64Cpu.loadU64(cpu, fileObjVa + 0x08)
emitU32(fpHandleLo) -- 0 (NULL)
emitU32(ErrnoDefs.getErrno(cpu)) -- 2 (ENOENT)

local finalStr = table.concat(outParts)
local outBuf = buffer.create(#finalStr)
buffer.writestring(outBuf, 0, finalStr, #finalStr)
return outBuf
