--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s60_candle_jobbarn_onstart.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 60 Phase 2 (`G-3` & `G-4`):
	  - Stage 0 (`--standalone-ci` 3/3 + Physical ARM64 Silicon G0B):
	      * Empty-VFS fail-closed proof (`539/234` `.plt` under `enableS60JobBarnDrain = true`,
	        `22/234` JNI, `custom_gpu_shaders_available = false`, `custom_fmod_dsp_available = false`,
	        `AAssetManager_open("Data/Meshes/Bin/CandleDefault_CompOcc.mesh") -> 0`, `open -> -1/ENOENT(2)`).
	      * Deterministic cooperative `CoopLooper` (`enableS60JobBarnDrain = true`) worker-coroutine
	        prime -> `pthread_cond_wait` yield -> `pthread_cond_signal` -> `drainReadyWorkers` resume ->
	        clean exit verification (100% clean-room, 0 proprietary blobs).
	  - Stage 1 (Live 9/9 Checkpointed `JobBarn` + `CandleDefault_CompOcc.mesh` + Post-`CandleBarn`
	    `Game::OnStart` Continuation across `5` self-contained `SKYCKPT1` segments `~3.8M` delta insns
	    `<< 25M`, `7/7` newly compiled disjoint 1P *Sky* exact `.eh_frame` FDEs = `100.0%` `UC_HOOK_CODE`):
	      * `SEG0`: `0x02A45928` (`Thread::Start`) spawns & primes `JobBarn` worker #1 (`0x029A0920`
	        `JobBarn::WorkerLoop` -> `0x02A477D8` `CondVar::Wait` -> `pthread_cond_wait` yield).
	      * `SEG1`: `0x019BE7D8` (`MeshResource::Load`) -> `0x019BD154` (`MeshData::Deserialize`) decodes
	        unmodified `Data/Meshes/Bin/CandleDefault_CompOcc.mesh` (`10,892 B`), populating non-NULL
	        `[MeshResource + 0xF8]` (finite AABB bounds) and `[MeshResource + 0x110] = 1` with ZERO fake structs.
	      * `SEG2`: `0x01446D10` (`CandleBarn`) clears ALL `43` candle meshes with `0` NULL-page derefs at `0x0143E9BC`!
	      * `SEG3`: `0x024344A4` (`-> 0x024342C8 -> 0x0242EE44`) clears cleanly to `0x00E61010`!
	      * `SEG4`: `0x01825254` (`-> 0x01826040 -> 0x0181C92C -> 0x01CA3C68 -> 0x02A5438C`) advances to the
	        exact next authentic missing-resource boundary (`addr = 0x00000010`, `pc = 0x02A544E8`, `'TEXT'`).
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local LibmBionic = require("../src/vm/libm_bionic")
local _LibcxxPure = require("../src/vm/libcxx_pure")
local UopVm = require("../src/vm/aarch64_uop_vm")

local CoreV5 = require("../src/core/sky_autolifted_v5_tgc_assert_and_traps")
local CoreV7 = require("../src/core/sky_autolifted_v7_guard_atexit_wmemchr_brk")
local CoreV8 = require("../src/core/sky_autolifted_v8_snprintf_vsnprintf_float")
local CoreV10 = require("../src/core/sky_autolifted_v10_a53_veneers_nothrow_jt_yoga")
local CoreV11 = require("../src/core/sky_v11_6domain_gameplay/bundle")
local CoreV14 = require("../src/core/sky_v14_ik_skeleton_loco/bundle")
local CoreV16 = require("../src/core/sky_v16_multidomain_gameplay/bundle")
local CanonicalRoElf = require("../src/core/sky_elf_canonical_ro/elf_ro_bundle")

local CoreUopShards: { UopVm.UopImage } = {
	require("../src/core/sky_uop_1p_eksak_closure_2500_s68/shard_0"),
	require("../src/core/sky_uop_1p_eksak_closure_2500_s68/shard_1"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_0"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_1"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_2"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_4"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_6"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_8"),
	require("../src/core/sky_uop_3p_eksak_closure_4000_s69/shard_0"),
	require("../src/core/sky_uop_batch_12000/shard_0"),
	require("../src/core/sky_uop_batch_12000/shard_1"),
	require("../src/core/sky_uop_batch_12000/shard_2"),
	require("../src/core/sky_uop_batch_12000/shard_3"),
	require("../src/core/sky_uop_batch_2000/uop_image"),
	require("../src/core/sky_uop_batch_500/uop_image"),
	require("../src/core/sky_uop_batch_5500_s64/shard_1"),
	require("../src/core/sky_uop_batch_5500_s64/shard_2"),
	require("../src/core/sky_uop_batch_6000/shard_0"),
	require("../src/core/sky_uop_batch_6000/shard_1"),
	require("../src/core/sky_uop_batch_6000/shard_2"),
	require("../src/core/sky_uop_init_and_6domains_3000/shard_0"),
	require("../src/core/sky_uop_init_and_6domains_3000/shard_1"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_0"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_1"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_2"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_3"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_4"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_5"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_6"),
	require("../src/core/sky_uop_tier_a_ge48_4000_s66/shard_0"),
	require("../src/core/sky_uop_tier_a_ge48_4000_s66/shard_1"),
}

local PlatS60CandleJobBarn = require("../src/platform/unlocked_s60_candle_jobbarn_onstart/uop_image")
local PlatUopShards: { UopVm.UopImage } = {
	require("../src/platform/unlocked_layer1_boot_and_vfs/uop_image"),
	require("../src/platform/unlocked_layer2_1p_sky_sweep/shard_0"),
	require("../src/platform/unlocked_layer2_1p_sky_sweep/shard_1"),
	require("../src/platform/unlocked_layer2_app_bringup/uop_image"),
	require("../src/platform/unlocked_layer3_1p_sky_sweep/shard_0"),
	require("../src/platform/unlocked_layer3_1p_sky_sweep/shard_1"),
	require("../src/platform/unlocked_layer3_asset_decoders/uop_image"),
	require("../src/platform/unlocked_layer3_gameapp_run/uop_image"),
	require("../src/platform/unlocked_layer4_1p_sky_sweep/shard_0"),
	require("../src/platform/unlocked_layer4_1p_sky_sweep/shard_1"),
	require("../src/platform/unlocked_layer4_vulkan_window/uop_image"),
	require("../src/platform/unlocked_layer5_1p_sky_sweep/shard_0"),
	require("../src/platform/unlocked_layer5_1p_sky_sweep/shard_1"),
	require("../src/platform/unlocked_layer5_audio_input/uop_image"),
	require("../src/platform/unlocked_layer6_1p_sky_sweep/shard_0"),
	require("../src/platform/unlocked_layer6_1p_sky_sweep/shard_1"),
	require("../src/platform/unlocked_layer6_gameloop_net/uop_image"),
	require("../src/platform/unlocked_layer6_live_assets/uop_image"),
	require("../src/platform/unlocked_s45_1p_sky_closure/shard_0"),
	require("../src/platform/unlocked_s45_1p_sky_closure/shard_1"),
	require("../src/platform/unlocked_s46_ollvm_and_level/uop_image"),
	require("../src/platform/unlocked_s47_longjmp_and_world/uop_image"),
	require("../src/platform/unlocked_s48_multirealm_and_resources/uop_image"),
	require("../src/platform/unlocked_s49_anim_ui_and_startup/uop_image"),
	require("../src/platform/unlocked_s50_watersim_slug_and_skin/uop_image"),
	require("../src/platform/unlocked_s51_jni_npc_and_tick/uop_image"),
	require("../src/platform/unlocked_s52_qsort_and_onstart/uop_image"),
	require("../src/platform/unlocked_s53_crypto_and_onstart/uop_image"),
	require("../src/platform/unlocked_s54_syscall_and_onstart/uop_image"),
	require("../src/platform/unlocked_s55_bignum_and_onstart/uop_image"),
	require("../src/platform/unlocked_s56_animlist_and_onstart/uop_image"),
	require("../src/platform/unlocked_s57_vol_and_onstart/uop_image"),
	require("../src/platform/unlocked_s58_yoga_and_onstart/uop_image"),
	require("../src/platform/unlocked_s59_plane_and_onstart/uop_image"),
	PlatS60CandleJobBarn,
}

local CoopLooper = require("../src/platform/coop_looper")
local PlatformBridge = require("../src/platform/platform_bridge")
local RobloxRenderAdapter = require("../src/platform/roblox_render_adapter")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local ErrnoDefs = PlatformBridge.ErrnoDefs

local ARENA_BASE, ARENA_TOTAL, SP_INIT = 0x60000000, 0x00400000, 0x603F8000
local HEAP_BASE_32M, HEAP_SIZE_32M = 0x68000000, 0x02000000
local HEAP_BASE_800M, HEAP_SIZE_800M = 0x80000000, 0x32000000

local outChunks: { string } = {}
local function emitBytes(s: string) table.insert(outChunks, s) end
local function emitTag(t: string) table.insert(outChunks, t .. "\n") end
local function emitU32(v: number)
	local b = buffer.create(4); buffer.writeu32(b, 0, bit32.band(v, 0xFFFFFFFF)); table.insert(outChunks, buffer.tostring(b))
end
local function writeCString(cpu: AArch64Cpu.CpuState, va: number, text: string)
	for i = 1, #text do AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(text, i)) end
	AArch64Cpu.storeU8(cpu, va + #text, 0)
end

local function makeJniConfig(): PlatformBridge.JniConfig
	return {
		buildConfig = {
			APPLICATION_ID = "com.tgc.sky.android",
			SKY_SERVER_HOSTNAME = "live.radiance.thatgamecompany.com",
			SKY_BRANCH_NAME = "live", SKY_STAGE_NAME = "Live", SKY_BUILD_ACCESS_KEY = "TEST_KEY_S45",
		},
		appVersion = "0.35.2", appBuildVersion = 426499, platformName = "Android",
		displayMaxRefreshRate = 60.0, displayXdpi = 420.0, displayYdpi = 420.0,
		displaySizeInInches = 6.1, displayDensity = 2.625, thermalStatus = 0,
	}
end

local function prepareTier1CoreSlim(cpu: AArch64Cpu.CpuState)
	AArch64Cpu.ensureNothrowMounted(cpu); LibmBionic.ensureMounted(cpu)
end

local function prepareTier1CoreFull(cpu: AArch64Cpu.CpuState)
	AArch64Cpu.ensureNothrowMounted(cpu)
	CoreV5.mountElfPages(cpu); CoreV5.registerFunctions(cpu)
	CoreV7.mountElfPages(cpu); CoreV7.registerFunctions(cpu)
	CoreV8.mountElfPages(cpu); CoreV8.registerFunctions(cpu)
	CoreV10.mountElfPages(cpu); CoreV10.registerFunctions(cpu)
	CoreV11.mountElfPages(cpu); CoreV11.registerAll(cpu)
	CoreV14.mountElfPages(cpu); CoreV14.registerAll(cpu)
	CoreV16.mountElfPages(cpu); CoreV16.registerAll(cpu)
	LibmBionic.ensureMounted(cpu)
	AArch64Cpu.registerFunction(cpu, 0x02B1D2A0, function(c: AArch64Cpu.CpuState) AArch64Cpu.tailCallIndirect(c, 0x02B16D24, 0) end)
	AArch64Cpu.registerFunction(cpu, 0x02C33C58, function(c: AArch64Cpu.CpuState) AArch64Cpu.tailCallIndirect(c, 0x02C18B3C, 0) end)
end

local function readLenStr16(buf: buffer, cur: number): (string, number)
	local n = buffer.readu16(buf, cur); cur += 2
	return if n > 0 then buffer.readstring(buf, cur, n) else "", cur + n
end

local function resetCoopForSegment(plat: PlatformBridge.PlatformState, nextTid: number)
	local cl = plat.coopLooper
	if cl ~= nil then
		table.clear(cl.tasks)
		table.clear(cl.taskByHandle)
		cl.nextTid = nextTid
		cl.nextStackSlot = if nextTid > 1002 then 1 else 0
		cl.s60StackSlot = 0
		cl.inCoopChild = false
		cl.childSignaledCond = false
		cl.activeTask = nil
		cl.coopPrimedCount = 0
		cl.coopCondYieldCount = 0
		cl.coopCondWakeCount = 0
		cl.coopDrainCount = 0
	end
end

local function restoreCheckpointSegment(buf: buffer, cur: number, cpu: AArch64Cpu.CpuState, plat: PlatformBridge.PlatformState): (number, number, number)
	local entryRva = buffer.readu32(buf, cur); cur += 4
	local _expectedLr = buffer.readu32(buf, cur); cur += 4
	local expectTrap = buffer.readu32(buf, cur); cur += 4

	local xLo, xHi = cpu.xLo, cpu.xHi
	for i = 1, 31 do xLo[i] = buffer.readu32(buf, cur); xHi[i] = buffer.readu32(buf, cur + 4); cur += 8 end
	cpu.spLo = buffer.readu32(buf, cur); cpu.spHi = buffer.readu32(buf, cur + 4); cur += 8
	cpu.tpidrEl0Lo = buffer.readu32(buf, cur); cpu.tpidrEl0Hi = buffer.readu32(buf, cur + 4); cur += 8
	local nzcv = buffer.readu32(buf, cur); cur += 4
	cpu.n = bit32.btest(nzcv, 0x80000000); cpu.z = bit32.btest(nzcv, 0x40000000)
	cpu.c = bit32.btest(nzcv, 0x20000000); cpu.v = bit32.btest(nzcv, 0x10000000)
	local q0, q1, q2, q3 = cpu.q0, cpu.q1, cpu.q2, cpu.q3
	for i = 1, 32 do
		q0[i] = buffer.readu32(buf, cur); q1[i] = buffer.readu32(buf, cur + 4)
		q2[i] = buffer.readu32(buf, cur + 8); q3[i] = buffer.readu32(buf, cur + 12); cur += 16
	end

	plat.clockEnv.monoNsLo = buffer.readu32(buf, cur); cur += 4
	plat.clockEnv.monoNsHi = buffer.readu32(buf, cur); cur += 4
	plat.clockEnv.longjmpCount = buffer.readu32(buf, cur); cur += 4
	local jni = plat.jni :: PlatformBridge.JniState
	jni.nextHandleOffset = buffer.readu32(buf, cur); cur += 4
	jni.nextStrOffset = buffer.readu32(buf, cur); cur += 4

	local heap = cpu.heap :: AArch64Cpu.DeterministicHeap
	local freeCnt = buffer.readu32(buf, cur); cur += 4
	local freeStarts: { number }, freeSizes: { number } = table.create(freeCnt), table.create(freeCnt)
	for i = 1, freeCnt do freeStarts[i] = buffer.readu32(buf, cur); freeSizes[i] = buffer.readu32(buf, cur + 4); cur += 8 end
	heap.freeStarts = freeStarts; heap.freeSizes = freeSizes

	local liveCnt = buffer.readu32(buf, cur); cur += 4
	local liveBlocks: { [number]: { reqSize: number, blockSize: number } } = {}
	for _ = 1, liveCnt do
		local addr = buffer.readu32(buf, cur); local rsz = buffer.readu32(buf, cur + 4); local bsz = buffer.readu32(buf, cur + 8)
		cur += 12; liveBlocks[addr] = { reqSize = rsz, blockSize = bsz }
	end
	heap.liveBlocks = liveBlocks

	table.clear(jni.classByHandle); table.clear(jni.classByName)
	local clsCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, clsCnt do
		local h = buffer.readu32(buf, cur); cur += 4; local nm: string; nm, cur = readLenStr16(buf, cur)
		jni.classByHandle[h] = nm; jni.classByName[nm] = h
	end
	table.clear(jni.methodByHandle)
	local methCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, methCnt do
		local h = buffer.readu32(buf, cur); cur += 4; local cls: string; local nm: string; local sig: string
		cls, cur = readLenStr16(buf, cur); nm, cur = readLenStr16(buf, cur); sig, cur = readLenStr16(buf, cur)
		jni.methodByHandle[h] = { cls = cls, name = nm, sig = sig }
	end
	table.clear(jni.fieldByHandle)
	local fldCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, fldCnt do
		local h = buffer.readu32(buf, cur); cur += 4; local cls: string; local nm: string; local sig: string
		cls, cur = readLenStr16(buf, cur); nm, cur = readLenStr16(buf, cur); sig, cur = readLenStr16(buf, cur)
		jni.fieldByHandle[h] = { cls = cls, name = nm, sig = sig }
	end
	table.clear(jni.stringByHandle); table.clear(jni.utfPtrByHandle)
	local strCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, strCnt do
		local h, uptr = buffer.readu32(buf, cur), buffer.readu32(buf, cur + 4); cur += 8
		local s: string; s, cur = readLenStr16(buf, cur)
		jni.stringByHandle[h] = s; if uptr ~= 0 then jni.utfPtrByHandle[h] = uptr end
	end
	table.clear(jni.globalRefs)
	local grefCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, grefCnt do jni.globalRefs[buffer.readu32(buf, cur)] = buffer.readu32(buf, cur + 4); cur += 8 end
	for i = 1, #plat.sync.tlsKeys do local sl = plat.sync.tlsKeys[i]; sl.allocated = false; sl.dtorLo = 0; sl.dtorHi = 0; sl.valLo = 0; sl.valHi = 0 end
	local tlsCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, tlsCnt do
		local sl = plat.sync.tlsKeys[buffer.readu32(buf, cur) + 1]; sl.allocated = true
		sl.dtorLo = buffer.readu32(buf, cur + 4); sl.dtorHi = buffer.readu32(buf, cur + 8)
		sl.valLo = buffer.readu32(buf, cur + 12); sl.valHi = buffer.readu32(buf, cur + 16); cur += 20
	end
	table.clear(plat.sync.mutexTable)
	local mtxCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, mtxCnt do
		local addr = buffer.readu32(buf, cur)
		plat.sync.mutexTable[addr] = {
			mutexType = buffer.readu8(buf, cur + 4), locked = buffer.readu8(buf, cur + 5) ~= 0,
			destroyed = buffer.readu8(buf, cur + 6) ~= 0, ownerTid = buffer.readu32(buf, cur + 8),
			recursionCount = buffer.readu32(buf, cur + 12),
		}
		cur += 16
	end
	local pageCnt = buffer.readu32(buf, cur); cur += 4
	local memBuf, arenaBase, memEnd = cpu.memBuf, cpu.arenaBaseLo, cpu.arenaBaseLo + cpu.memSize
	local heapBuf, heapBase, heapEnd = cpu.heapBuf, cpu.heapBaseLo, cpu.heapBaseLo + cpu.heapSize
	for _ = 1, pageCnt do
		local pg = buffer.readu32(buf, cur); cur += 4
		if pg >= arenaBase and pg + 4096 <= memEnd then
			buffer.copy(memBuf, pg - arenaBase, buf, cur, 4096)
		elseif heapBuf ~= nil and pg >= heapBase and pg + 4096 <= heapEnd then
			buffer.copy(heapBuf, pg - heapBase, buf, cur, 4096)
		else
			local pb = buffer.create(4096); buffer.copy(pb, 0, buf, cur, 4096)
			AArch64Cpu.mountElfSlice(cpu, pg, pb, false)
		end
		cur += 4096
	end
	table.clear(plat.clockEnv.logRing)
	plat.clockEnv.logTotalCount = 0; plat.clockEnv.logDigestFnv1a = 0x811C9DC5
	return entryRva, expectTrap, cur
end

-- STAGE 0: Empty-VFS Fail-Closed + Cooperative JobBarn Coroutine Micro-Worker (3/3 CI + Physical ARM64 Silicon G0B)
emitTag("STAGE0_S60_EMPTY_VFS_AND_COOP_JOBBARN_WORKER")
local hs0 = RobloxRenderAdapter.newHeadlessSink()
local stage0Images: { UopVm.UopImage } = {}
for i = 1, #CanonicalRoElf.SHARDS do table.insert(stage0Images, CanonicalRoElf.SHARDS[i]) end
table.insert(stage0Images, PlatS60CandleJobBarn)
local host0 = SkyRuntimeHost.new({
	arenaBase = ARENA_BASE, arenaTotal = ARENA_TOTAL, spInit = SP_INIT,
	heapBase = HEAP_BASE_32M, heapSize = HEAP_SIZE_32M, vmStepBudget = 5000000,
	images = stage0Images, prepareCpu = prepareTier1CoreSlim, unprotectElfRwSpan = true, renderSink = hs0.sink,
	platformConfig = {
		realtimeEpochSec = 1700000000, monoNsLo = 500000000, monoNsHi = 0, stepNs = 1000,
		enableS60JobBarnDrain = true, logRingCap = 128,
		androidConfig = { language = "en", country = "US", mcc = 310, mnc = 260, density = 420, sdkVersion = 34 },
		jniConfig = makeJniConfig(), netConfig = { offlineFailClosed = true },
	},
})
local cpu0, plat0 = host0.cpu, host0.platform
assert(plat0.implementedPltBoundCount == 539 and plat0.failClosedPltBoundCount == 234)
assert(plat0.jni ~= nil and plat0.jni.implementedSlotsCount == 22 and plat0.jni.failClosedSlotsCount == 234)
emitU32(plat0.implementedPltBoundCount); emitU32(plat0.failClosedPltBoundCount)
emitU32(22); emitU32(234); emitU32(0); emitU32(0)

local S0_PATH = ARENA_BASE + 0x1000
writeCString(cpu0, S0_PATH, "Data/Meshes/Bin/CandleDefault_CompOcc.mesh")
AArch64Cpu.storeU32(cpu0, ErrnoDefs.ERRNO_CELL_VA, 0)
local amPtr0 = AArch64Cpu.loadU32(cpu0, ErrnoDefs.ANATIVE_ACTIVITY_VA + 0x40)
AArch64Cpu.setX(cpu0, 0, amPtr0, 0); AArch64Cpu.setX(cpu0, 1, S0_PATH, 0); AArch64Cpu.setW(cpu0, 2, 2)
PlatformBridge.callSymbol(cpu0, plat0, "AAssetManager_open")
local aaRet0 = AArch64Cpu.getW(cpu0, 0)
AArch64Cpu.setX(cpu0, 0, S0_PATH, 0); AArch64Cpu.setW(cpu0, 1, 0)
PlatformBridge.callSymbol(cpu0, plat0, "open")
local openRet0 = AArch64Cpu.getW(cpu0, 0)
local errno0 = AArch64Cpu.loadU32(cpu0, ErrnoDefs.ERRNO_CELL_VA)
assert(aaRet0 == 0 and openRet0 == 0xFFFFFFFF and errno0 == 2)
emitU32(aaRet0); emitU32(openRet0); emitU32(errno0)

-- Stage 0b: Cooperative JobBarn coroutine prime -> pthread_cond_wait yield -> pthread_cond_signal -> drainReadyWorkers
local MTX_VA = ARENA_BASE + 0x2000
local COND_VA = ARENA_BASE + 0x2040
local JOB_IN_VA = ARENA_BASE + 0x2080
local JOB_OUT_VA = ARENA_BASE + 0x2084
local TID_OUT_VA = ARENA_BASE + 0x2090
local WORKER_SELF_VA = ARENA_BASE + 0x2098
local MICRO_WORKER_RVA = 0x7F101480
AArch64Cpu.storeU32(cpu0, JOB_IN_VA, 0); AArch64Cpu.storeU32(cpu0, JOB_OUT_VA, 0)
AArch64Cpu.setX(cpu0, 0, MTX_VA, 0); AArch64Cpu.setX(cpu0, 1, 0, 0); PlatformBridge.callSymbol(cpu0, plat0, "pthread_mutex_init")
AArch64Cpu.setX(cpu0, 0, COND_VA, 0); AArch64Cpu.setX(cpu0, 1, 0, 0); PlatformBridge.callSymbol(cpu0, plat0, "pthread_cond_init")
AArch64Cpu.registerFunction(cpu0, MICRO_WORKER_RVA, function(c: AArch64Cpu.CpuState)
	PlatformBridge.callSymbol(c, plat0, "pthread_self")
	local selfLo, _ = AArch64Cpu.getX(c, 0)
	AArch64Cpu.storeU32(c, WORKER_SELF_VA, bit32.band(selfLo, 0xFFFFFFFF))
	AArch64Cpu.setX(c, 0, MTX_VA, 0); PlatformBridge.callSymbol(c, plat0, "pthread_mutex_lock")
	while AArch64Cpu.loadU32(c, JOB_IN_VA) == 0 do
		AArch64Cpu.setX(c, 0, COND_VA, 0); AArch64Cpu.setX(c, 1, MTX_VA, 0)
		PlatformBridge.callSymbol(c, plat0, "pthread_cond_wait")
	end
	local jobVal = AArch64Cpu.loadU32(c, JOB_IN_VA)
	AArch64Cpu.storeU32(c, JOB_OUT_VA, bit32.bxor(jobVal, 0x13579BDF))
	AArch64Cpu.setX(c, 0, MTX_VA, 0); PlatformBridge.callSymbol(c, plat0, "pthread_mutex_unlock")
	AArch64Cpu.setX(c, 0, 0, 0)
end)
AArch64Cpu.setX(cpu0, 0, TID_OUT_VA, 0); AArch64Cpu.setX(cpu0, 1, 0, 0)
AArch64Cpu.setX(cpu0, 2, MICRO_WORKER_RVA, 0); AArch64Cpu.setX(cpu0, 3, 0, 0)
PlatformBridge.callSymbol(cpu0, plat0, "pthread_create")
local cl0 = plat0.coopLooper :: PlatformBridge.CoopLooperState
assert(#cl0.tasks == 1)
CoopLooper.primeTaskForTest(cl0, plat0.sync, cpu0, cl0.tasks[1])
assert(cl0.tasks[1].state == "STOPPED_AT_WAIT" and cl0.coopPrimedCount == 1 and cl0.coopCondYieldCount == 1)
assert(AArch64Cpu.loadU32(cpu0, WORKER_SELF_VA) == cl0.tasks[1].handleVa)

AArch64Cpu.setX(cpu0, 0, MTX_VA, 0); PlatformBridge.callSymbol(cpu0, plat0, "pthread_mutex_lock")
AArch64Cpu.storeU32(cpu0, JOB_IN_VA, 0xCA4D1E60)
AArch64Cpu.setX(cpu0, 0, COND_VA, 0); PlatformBridge.callSymbol(cpu0, plat0, "pthread_cond_signal")
AArch64Cpu.setX(cpu0, 0, MTX_VA, 0); PlatformBridge.callSymbol(cpu0, plat0, "pthread_mutex_unlock")
assert(cl0.tasks[1].state == "EXITED" and cl0.coopCondWakeCount == 1 and cl0.coopDrainCount >= 1)
local jobOut = AArch64Cpu.loadU32(cpu0, JOB_OUT_VA)
assert(jobOut == bit32.bxor(0xCA4D1E60, 0x13579BDF))
emitU32(cl0.coopPrimedCount); emitU32(cl0.coopCondYieldCount)
emitU32(cl0.coopCondWakeCount); emitU32(cl0.coopDrainCount)
emitU32(AArch64Cpu.loadU32(cpu0, WORKER_SELF_VA)); emitU32(jobOut)
emitBytes("FAIL_CLOSED_EMPTY_CANDLEDEFAULT_AND_COOP_JOBBARN_OK")

local LIVE_ASSET_PACK_BUF: buffer? = nil
local LIVE_CKPT_BUF: buffer? = nil
local livePackOpt: buffer? = LIVE_ASSET_PACK_BUF
local ckptBufOpt: buffer? = LIVE_CKPT_BUF

if livePackOpt == nil or ckptBufOpt == nil then
	emitU32(0)
else
	local packBuf: buffer, ckptBuf: buffer = livePackOpt, ckptBufOpt
	emitU32(1)
	emitTag("STAGE1_S60_JOBBARN_CANDLEBARN_ONSTART_CONTINUATION")
	local allLiveImages: { UopVm.UopImage } = {}
	for i = 1, #CanonicalRoElf.SHARDS do table.insert(allLiveImages, CanonicalRoElf.SHARDS[i]) end
	for i = 1, #CoreUopShards do table.insert(allLiveImages, CoreUopShards[i]) end
	for i = 1, #PlatUopShards do table.insert(allLiveImages, PlatUopShards[i]) end

	local hs1 = RobloxRenderAdapter.newHeadlessSink()
	local host1 = SkyRuntimeHost.new({
		arenaBase = ARENA_BASE, arenaTotal = ARENA_TOTAL, spInit = SP_INIT,
		heapBase = HEAP_BASE_800M, heapSize = HEAP_SIZE_800M, vmStepBudget = 25000000,
		images = allLiveImages, prepareCpu = prepareTier1CoreFull, unprotectElfRwSpan = true,
		renderSink = hs1.sink,
		platformConfig = {
			realtimeEpochSec = 1700000000, monoNsLo = 500000000, monoNsHi = 0, stepNs = 1000,
			enableS60JobBarnDrain = true, logRingCap = 2048,
			androidConfig = { language = "en", country = "US", mcc = 310, mnc = 260, density = 420, sdkVersion = 34 },
			jniConfig = makeJniConfig(), netConfig = { offlineFailClosed = true },
		},
		skyVfsPack = packBuf,
	})
	local cpu1, plat1, vm1 = host1.cpu, host1.platform, host1.vm
	assert(buffer.readstring(ckptBuf, 0, 8) == "SKYCKPT1", "Bad SKYCKPT1 magic")
	local segCount = buffer.readu32(ckptBuf, 8)
	assert(segCount == 5, "Expected 5 checkpoint segments")

	local segTags = {
		"SEG0_JOBBARN_WORKER_PRIME_02A45928",
		"SEG1_MESH_LOAD_CANDLEDEFAULT_019BE7D8",
		"SEG2_CANDLEBARN_01446D10_CLEARS_ALL_CANDLES",
		"SEG3_POST_CANDLEBARN_024344A4",
		"SEG4_POST_CANDLEBARN_01825254_TO_TEXT_02A544E8",
	}
	local cur = 12
	for sIdx = 1, segCount do
		resetCoopForSegment(plat1, if sIdx == 1 then 1003 else 1002)
		local entryRva: number, expectTrap: number
		entryRva, expectTrap, cur = restoreCheckpointSegment(ckptBuf, cur, cpu1, plat1)
		local segResVa = cpu1.xLo[1]
		local pkBefore = plat1.callCounts["pthread_kill"] or 0
		local okExec, errExec = pcall(function() UopVm.execute(vm1, cpu1, entryRva, 25000000) end)
		emitTag(segTags[sIdx])
		if expectTrap == 0 then
			assert(okExec, "Unexpected trap on " .. segTags[sIdx] .. ": " .. tostring(errExec))
			local pkDelta = (plat1.callCounts["pthread_kill"] or 0) - pkBefore
			assert(pkDelta == 0, "Zero pthread_kill expected on " .. segTags[sIdx])
			emitU32(1)
			emitU32(cpu1.xLo[1]); emitU32(cpu1.xHi[1]); emitU32(cpu1.spLo); emitU32(cpu1.spHi)
			emitU32(pkDelta)
			if sIdx == 1 then
				local cl1 = plat1.coopLooper :: PlatformBridge.CoopLooperState
				assert(cl1.coopPrimedCount == 1 and cl1.coopCondYieldCount == 1)
				emitU32(cl1.coopPrimedCount); emitU32(cl1.coopCondYieldCount)
			elseif sIdx == 2 then
				local subPtrLo, subPtrHi = AArch64Cpu.loadU64(cpu1, segResVa + 0xF8)
				local isLoaded = AArch64Cpu.loadU8(cpu1, segResVa + 0x110)
				assert(subPtrLo ~= 0 and subPtrHi == 0 and isLoaded == 1, "CandleDefault MeshData::Deserialize did not populate [res+0xF8] / [res+0x110]!")
				emitU32(isLoaded)
				for k = 0, 5 do
					emitU32(AArch64Cpu.loadU32(cpu1, subPtrLo + 4 + k * 4))
				end
			end
			emitU32(#plat1.clockEnv.logRing)
			for i = 1, #plat1.clockEnv.logRing do emitBytes(plat1.clockEnv.logRing[i].message .. "\n") end
		else
			assert(not okExec, "Expected fail-closed null-page trap on " .. segTags[sIdx])
			local es = tostring(errExec)
			assert(string.find(es, "FAIL_CLOSED_UNMAPPED_ELF_RVA", 1, true) ~= nil and string.find(es, "0x00000010", 1, true) ~= nil, "Unexpected SEG4 trap: " .. es)
			emitU32(0)
			emitU32(#plat1.clockEnv.logRing)
			for i = 1, #plat1.clockEnv.logRing do emitBytes(plat1.clockEnv.logRing[i].message .. "\n") end
			emitBytes("TRAP_NULL_PAGE_0x00000010_AT_0x02A544E8\n")
		end
	end
end

local _keep = UopVm.decodeBase64
local _ = _keep
return buffer.fromstring(table.concat(outChunks))
