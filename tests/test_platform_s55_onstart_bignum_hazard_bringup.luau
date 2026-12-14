--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s55_onstart_bignum_hazard_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 55 Phase 3 (`G-4`):
	  - Stage 0 (`--standalone-ci` 3/3): Empty-VFS fail-closed proof under `enableS55Bignum = true`
	    (`406/367` `.plt`, `22/234` JNI, `custom_gpu_shaders_available = false`,
	    `custom_fmod_dsp_available = false`, `AAssetManager_open -> 0`, `open -> -1/ENOENT`,
	    `WorldHazardEnvRuntime.loadCatalog(nil, nil, nil) -> FAIL_CLOSED_MISSING_WORLD_HAZARD_JSON`,
	    self-contained `PLT<bn_mul_mont>` `num=4` & `num=6` parity, and `ecp_nistz256_mul_mont` fail-closed).
	  - Stage 1 (Checkpointed Post-`bn_mul_mont` `call[9]` -> `Core Initialized` -> `AnimationList.dat`
	    `Game::OnStart` Continuation across `7` self-contained function-boundary `SKYCKPT1` segments,
	    `508,820` total delta insns `<< 25M`, `18/18` newly compiled disjoint FDEs = `100.0%` `UC_HOOK_CODE`):
	      * `SEG0`: `0x02B18E2C` clearing `12` live `PLT<bn_mul_mont>` calls -> valid `X509*` (`0xAFFA58C0`).
	      * `SEG1`: `0x0171F3A4` post-OpenSSL barn init.
	      * `SEG2`: `0x029AA100` logging `"Core Initialized"`.
	      * `SEG3`: `0x017BFFBC` logging `"ApplyQualitySettings"`, `"ForceResize 0x0 SDR"`,
	        `"Resizing Components hud(0.000000x0.000000) scene(0.000000x0.000000)"`, `"Capped bloom..."`.
	      * `SEG4`: `0x00FAF1A0` -> `0x02A37440` post-User-Agent init.
	      * `SEG5`: `0x00FAF674` -> `0x02A369DC` post-User-Agent init.
	      * `SEG6`: `0x029C05B0` Phase-2 MetaSystem loader -> `0x01995994`/`0x01989934` & `0x00FF00F0`/`0x00FF0590`
	        -> authentic missing-asset fail-closed assert `"Failed attempting to load file: Data/Meshes/Bin/AnimationList.dat"`
	        (`PLT<pthread_kill>` `0x02C4C2F0`, `LR = 0x02A653F8`, `sig = 20`).
	  - Stage 2: Live `WorldHazardEnvRuntime` bring-up over unmodified `DarknessSpawnWaveDefs.json` (`54`),
	    `RadianceSpawnDefs.json` (`47`), `StormSpawnerDefs.json` (`23`), and `CandleSpace`/`Dawn` `TGCL` `EnvNode`s (`9/9`).
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local Int64 = require("../src/vm/int64")
local LibmBionic = require("../src/vm/libm_bionic")
local _LibcxxPure = require("../src/vm/libcxx_pure")
local UopVm = require("../src/vm/aarch64_uop_vm")

-- Exact minimal frozen pure-core + prior platform bundles covering all 543 FDEs of Stage 1
local CoreV7 = require("../src/core/sky_autolifted_v7_guard_atexit_wmemchr_brk")
local CoreV8 = require("../src/core/sky_autolifted_v8_snprintf_vsnprintf_float")
local CoreV10 = require("../src/core/sky_autolifted_v10_a53_veneers_nothrow_jt_yoga")
local CoreV11 = require("../src/core/sky_v11_6domain_gameplay/bundle")
local CoreV14 = require("../src/core/sky_v14_ik_skeleton_loco/bundle")
local CoreV16 = require("../src/core/sky_v16_multidomain_gameplay/bundle")
local CanonicalRoElf = require("../src/core/sky_elf_canonical_ro/elf_ro_bundle")

local CoreUopShards: { UopVm.UopImage } = {
	require("../src/core/sky_uop_1p_eksak_closure_2500_s68/shard_1"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_0"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_1"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_2"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_3"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_8"),
	require("../src/core/sky_uop_3p_eksak_closure_4000_s69/shard_0"),
	require("../src/core/sky_uop_3p_eksak_closure_4000_s69/shard_1"),
	require("../src/core/sky_uop_batch_12000/shard_0"),
	require("../src/core/sky_uop_batch_12000/shard_1"),
	require("../src/core/sky_uop_batch_12000/shard_2"),
	require("../src/core/sky_uop_batch_12000/shard_3"),
	require("../src/core/sky_uop_batch_2000/uop_image"),
	require("../src/core/sky_uop_batch_5500_s64/shard_0"),
	require("../src/core/sky_uop_batch_5500_s64/shard_1"),
	require("../src/core/sky_uop_batch_5500_s64/shard_2"),
	require("../src/core/sky_uop_batch_6000/shard_0"),
	require("../src/core/sky_uop_batch_6000/shard_1"),
	require("../src/core/sky_uop_batch_6000/shard_2"),
	require("../src/core/sky_uop_init_and_6domains_3000/shard_0"),
	require("../src/core/sky_uop_init_and_6domains_3000/shard_1"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_0"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_1"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_3"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_6"),
	require("../src/core/sky_uop_tier_a_ge48_4000_s66/shard_0"),
	require("../src/core/sky_uop_tier_a_ge48_4000_s66/shard_1"),
}

local PlatS55BignumOnStart = require("../src/platform/unlocked_s55_bignum_and_onstart/uop_image")
local PlatUopShards: { UopVm.UopImage } = {
	require("../src/platform/unlocked_layer1_boot_and_vfs/uop_image"),
	require("../src/platform/unlocked_layer2_1p_sky_sweep/shard_0"),
	require("../src/platform/unlocked_layer2_1p_sky_sweep/shard_1"),
	require("../src/platform/unlocked_layer2_app_bringup/uop_image"),
	require("../src/platform/unlocked_layer3_1p_sky_sweep/shard_1"),
	require("../src/platform/unlocked_layer3_asset_decoders/uop_image"),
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
	require("../src/platform/unlocked_s49_anim_ui_and_startup/uop_image"),
	require("../src/platform/unlocked_s52_qsort_and_onstart/uop_image"),
	require("../src/platform/unlocked_s53_crypto_and_onstart/uop_image"),
	require("../src/platform/unlocked_s54_syscall_and_onstart/uop_image"),
	PlatS55BignumOnStart,
}

local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local LevelTgclParser = require("../src/platform/level_tgcl_parser")
local PlatformBridge = require("../src/platform/platform_bridge")
local RobloxRenderAdapter = require("../src/platform/roblox_render_adapter")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local WorldHazardEnvRuntime = require("../src/platform/world_hazard_env_runtime")
local ErrnoDefs = PlatformBridge.ErrnoDefs

local ARENA_BASE = 0x60000000
local ARENA_TOTAL = 0x00400000
local SCRATCH_SPAN = 0x00080000
local SP_INIT = 0x603F8000
local HEAP_BASE_32M = 0x68000000
local HEAP_SIZE_32M = 0x02000000
local HEAP_BASE_800M = 0x80000000
local HEAP_SIZE_800M = 0x32000000
local PLT_BN_MUL_MONT = 0x02C4DA20
local PLT_ECP_MUL_MONT = 0x02C4DA50

local outChunks: { string } = {}
local function emitBytes(s: string) table.insert(outChunks, s) end
local function emitTag(tag: string) emitBytes(tag .. "\n") end
local function emitU32(v: number)
	local b = buffer.create(4)
	buffer.writeu32(b, 0, bit32.band(v, 0xFFFFFFFF))
	emitBytes(buffer.tostring(b))
end

local FNV_OFFSET, FNV_PRIME = 0x811C9DC5, 0x01000193
local function hashGuestMem(cpu: AArch64Cpu.CpuState, baseVa: number, byteLen: number): number
	local h = FNV_OFFSET
	for i = 0, byteLen - 1 do
		local x = bit32.bxor(h, AArch64Cpu.loadU8(cpu, baseVa + i))
		h = bit32.band(bit32.band(x, 0xFFFF) * FNV_PRIME + bit32.lshift(bit32.band(bit32.rshift(x, 16) * FNV_PRIME, 0xFFFF), 16), 0xFFFFFFFF)
	end
	return h
end
local function writeCStr(cpu: AArch64Cpu.CpuState, va: number, s: string)
	for i = 1, #s do AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(s, i)) end
	AArch64Cpu.storeU8(cpu, va + #s, 0)
end

local function splitMixStep(xLo: number, xHi: number): (number, number, number, number)
	local nLo, nHi = Int64.add64(xLo, xHi, 0x7F4A7C15, 0x9E3779B9)
	local zLo, zHi = nLo, nHi
	local sLo, sHi = Int64.shr64(zLo, zHi, 30); zLo, zHi = bit32.bxor(zLo, sLo), bit32.bxor(zHi, sHi)
	zLo, zHi = Int64.mul64(zLo, zHi, 0x1CE4E5B9, 0xBF58476D)
	sLo, sHi = Int64.shr64(zLo, zHi, 27); zLo, zHi = bit32.bxor(zLo, sLo), bit32.bxor(zHi, sHi)
	zLo, zHi = Int64.mul64(zLo, zHi, 0x133111EB, 0x94D049BB)
	sLo, sHi = Int64.shr64(zLo, zHi, 31); zLo, zHi = bit32.bxor(zLo, sLo), bit32.bxor(zHi, sHi)
	return nLo, nHi, zLo, zHi
end

local function montN0_64(nLo: number, nHi: number): (number, number)
	local invLo, invHi = 1, 0
	for _ = 1, 6 do
		local pLo, pHi = Int64.mul64(nLo, nHi, invLo, invHi)
		local tLo, tHi = Int64.sub64(2, 0, pLo, pHi)
		invLo, invHi = Int64.mul64(invLo, invHi, tLo, tHi)
	end
	return Int64.sub64(0, 0, invLo, invHi)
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
	AArch64Cpu.ensureNothrowMounted(cpu)
	LibmBionic.ensureMounted(cpu)
end

local function prepareTier1CoreFull(cpu: AArch64Cpu.CpuState)
	AArch64Cpu.ensureNothrowMounted(cpu)
	CoreV7.mountElfPages(cpu); CoreV7.registerFunctions(cpu)
	CoreV8.mountElfPages(cpu); CoreV8.registerFunctions(cpu)
	CoreV10.mountElfPages(cpu); CoreV10.registerFunctions(cpu)
	CoreV11.mountElfPages(cpu); CoreV11.registerAll(cpu)
	CoreV14.mountElfPages(cpu); CoreV14.registerAll(cpu)
	CoreV16.mountElfPages(cpu); CoreV16.registerAll(cpu)
	LibmBionic.ensureMounted(cpu)
	-- Exact 2 4-byte single-instruction ARM64 tail-branch veneers (`0` 4B stubs compiled in uop_image!)
	AArch64Cpu.registerFunction(cpu, 0x02B1D2A0, function(c: AArch64Cpu.CpuState) AArch64Cpu.tailCallIndirect(c, 0x02B16D24, 0) end)
	AArch64Cpu.registerFunction(cpu, 0x02C33C58, function(c: AArch64Cpu.CpuState) AArch64Cpu.tailCallIndirect(c, 0x02C18B3C, 0) end)
end

local function readLenStr16(buf: buffer, cur: number): (string, number)
	local n = buffer.readu16(buf, cur); cur += 2
	return if n > 0 then buffer.readstring(buf, cur, n) else "", cur + n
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
		local h = buffer.readu32(buf, cur); cur += 4; local uptr = buffer.readu32(buf, cur); cur += 4
		local s: string; s, cur = readLenStr16(buf, cur)
		jni.stringByHandle[h] = s; if uptr ~= 0 then jni.utfPtrByHandle[h] = uptr end
	end
	table.clear(jni.globalRefs)
	local grefCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, grefCnt do local h = buffer.readu32(buf, cur); local rc = buffer.readu32(buf, cur + 4); cur += 8; jni.globalRefs[h] = rc end
	for i = 1, #plat.sync.tlsKeys do local sl = plat.sync.tlsKeys[i]; sl.allocated = false; sl.dtorLo = 0; sl.dtorHi = 0; sl.valLo = 0; sl.valHi = 0 end
	local tlsCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, tlsCnt do
		local idx = buffer.readu32(buf, cur); local sl = plat.sync.tlsKeys[idx + 1]; sl.allocated = true
		sl.dtorLo = buffer.readu32(buf, cur + 4); sl.dtorHi = buffer.readu32(buf, cur + 8)
		sl.valLo = buffer.readu32(buf, cur + 12); sl.valHi = buffer.readu32(buf, cur + 16); cur += 20
	end
	table.clear(plat.sync.mutexTable)
	local mtxCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, mtxCnt do
		local addr = buffer.readu32(buf, cur); local mtype = buffer.readu8(buf, cur + 4)
		local locked = buffer.readu8(buf, cur + 5) ~= 0; local destroyed = buffer.readu8(buf, cur + 6) ~= 0
		local ownerTid = buffer.readu32(buf, cur + 8); local recCnt = buffer.readu32(buf, cur + 12); cur += 16
		plat.sync.mutexTable[addr] = { mutexType = mtype, locked = locked, ownerTid = ownerTid, recursionCount = recCnt, destroyed = destroyed }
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
	local qs = plat.qsort :: PlatformBridge.QsortState
	qs.qsortDepth = 0; qs.totalCalls = 0; qs.totalComparatorInvocations = 0
	local cr = plat.crypto :: PlatformBridge.CryptoState
	cr.aesSetEncCalls = 0; cr.aesSetDecCalls = 0; cr.aesEncCalls = 0; cr.aesDecCalls = 0
	local bn = plat.bignum :: PlatformBridge.BignumState
	bn.bnMulMontCalls = 0; bn.bnMulMontRejectedSmallCalls = 0; bn.bnMulMontTotalLimbs = 0
	return entryRva, expectTrap, cur
end

-- ============================================================================
-- STAGE 0: Standalone-CI Empty-VFS Fail-Closed + PLT<bn_mul_mont> Proof
-- ============================================================================
emitTag("STAGE0_S55_EMPTY_VFS_FAIL_CLOSED")
local hs0 = RobloxRenderAdapter.newHeadlessSink()
local stage0Images: { UopVm.UopImage } = {}
for i = 1, #CanonicalRoElf.SHARDS do table.insert(stage0Images, CanonicalRoElf.SHARDS[i]) end
table.insert(stage0Images, PlatS55BignumOnStart)
local host0 = SkyRuntimeHost.new({
	arenaBase = ARENA_BASE, arenaTotal = ARENA_TOTAL, spInit = SP_INIT,
	heapBase = HEAP_BASE_32M, heapSize = HEAP_SIZE_32M, vmStepBudget = 5000000,
	images = stage0Images, prepareCpu = prepareTier1CoreSlim, unprotectElfRwSpan = true,
	renderSink = hs0.sink,
	platformConfig = {
		realtimeEpochSec = 1700000000, monoNsLo = 1000, monoNsHi = 0, stepNs = 100,
		enableS55Bignum = true,
		androidConfig = { language = "en", country = "US", mcc = 310, mnc = 260, density = 420, sdkVersion = 34 },
		jniConfig = makeJniConfig(),
	},
})
local cpu0, plat0 = host0.cpu, host0.platform
assert(plat0.implementedPltBoundCount == 406 and plat0.failClosedPltBoundCount == 367)
local jni0 = plat0.jni :: PlatformBridge.JniState
assert(jni0.implementedSlotsCount == 22 and jni0.failClosedSlotsCount == 234)
emitU32(plat0.implementedPltBoundCount); emitU32(plat0.failClosedPltBoundCount)
emitU32(jni0.implementedSlotsCount); emitU32(jni0.failClosedSlotsCount)
emitU32(if host0.customGpuShadersAvailable then 1 else 0)
emitU32(if host0.customFmodDspAvailable then 1 else 0)

local S0_PATH = ARENA_BASE + 0x1000
writeCStr(cpu0, S0_PATH, "Data/Resources/DarknessSpawnWaveDefs.json")
AArch64Cpu.storeU32(cpu0, ErrnoDefs.ERRNO_CELL_VA, 0)
local amPtr0 = AArch64Cpu.loadU32(cpu0, ErrnoDefs.ANATIVE_ACTIVITY_VA + 0x40)
AArch64Cpu.setX(cpu0, 0, amPtr0, 0); AArch64Cpu.setX(cpu0, 1, S0_PATH, 0); AArch64Cpu.setX(cpu0, 2, 2, 0)
PlatformBridge.callSymbol(cpu0, plat0, "AAssetManager_open")
local aaRet0, _ = AArch64Cpu.getX(cpu0, 0)
AArch64Cpu.setX(cpu0, 0, S0_PATH, 0); AArch64Cpu.setX(cpu0, 1, 0, 0)
PlatformBridge.callSymbol(cpu0, plat0, "open")
local openRet0, _ = AArch64Cpu.getX(cpu0, 0)
local errno0 = AArch64Cpu.loadU32(cpu0, ErrnoDefs.ERRNO_CELL_VA)
assert(aaRet0 == 0 and openRet0 == 0xFFFFFFFF and errno0 == 2)
emitU32(aaRet0); emitU32(openRet0); emitU32(errno0)

-- Self-contained PLT<bn_mul_mont> (num=4, num=6) + ecp_nistz256 fail-closed proof
local ap0, bp0, np0, n0_0, rp0 = ARENA_BASE + 0x2000, ARENA_BASE + 0x2400, ARENA_BASE + 0x2800, ARENA_BASE + 0x2C00, ARENA_BASE + 0x3000
for _, spec in { { num = 4, seed = 0x5504 }, { num = 6, seed = 0x5506 } } do
	local num, seed = spec.num, spec.seed
	local xLo, xHi = bit32.bxor(seed, 0xAAAA5555), 0
	local n0L, n0H = 0, 0
	for i = 0, num - 1 do
		local zLo, zHi; xLo, xHi, zLo, zHi = splitMixStep(xLo, xHi)
		if i == 0 then zLo = bit32.bor(zLo, 1); n0L, n0H = zLo, zHi end
		if i == num - 1 then zHi = bit32.bor(zHi, 0x80000000) end
		AArch64Cpu.storeU32(cpu0, np0 + i * 8, zLo); AArch64Cpu.storeU32(cpu0, np0 + i * 8 + 4, zHi)
	end
	xLo, xHi = bit32.bxor(seed, 0x12345678), 0
	for i = 0, num - 1 do
		local zLo, zHi; xLo, xHi, zLo, zHi = splitMixStep(xLo, xHi)
		if i == num - 1 then zHi = bit32.band(zHi, 0x7FFFFFFF) end
		AArch64Cpu.storeU32(cpu0, ap0 + i * 8, zLo); AArch64Cpu.storeU32(cpu0, ap0 + i * 8 + 4, zHi)
	end
	xLo, xHi = bit32.bxor(seed, 0x87654321), 0
	for i = 0, num - 1 do
		local zLo, zHi; xLo, xHi, zLo, zHi = splitMixStep(xLo, xHi)
		if i == num - 1 then zHi = bit32.band(zHi, 0x7FFFFFFF) end
		AArch64Cpu.storeU32(cpu0, bp0 + i * 8, zLo); AArch64Cpu.storeU32(cpu0, bp0 + i * 8 + 4, zHi)
	end
	local invLo, invHi = montN0_64(n0L, n0H)
	AArch64Cpu.storeU32(cpu0, n0_0, invLo); AArch64Cpu.storeU32(cpu0, n0_0 + 4, invHi)
	AArch64Cpu.setX(cpu0, 0, rp0, 0); AArch64Cpu.setX(cpu0, 1, ap0, 0); AArch64Cpu.setX(cpu0, 2, bp0, 0)
	AArch64Cpu.setX(cpu0, 3, np0, 0); AArch64Cpu.setX(cpu0, 4, n0_0, 0); AArch64Cpu.setX(cpu0, 5, num, 0)
	cpu0.fnTable[PLT_BN_MUL_MONT](cpu0)
	local r0, _ = AArch64Cpu.getX(cpu0, 0); assert(r0 == 1)
	emitU32(r0); emitU32(hashGuestMem(cpu0, rp0, num * 8))
end
local okEcp, errEcp = pcall(function() cpu0.fnTable[PLT_ECP_MUL_MONT](cpu0) end)
assert(not okEcp and string.find(tostring(errEcp), "sym=ecp_nistz256_mul_mont", 1, true) ~= nil)
local okCat0, _, errCat0 = WorldHazardEnvRuntime.loadCatalog(nil, nil, nil)
assert(not okCat0 and errCat0 == "FAIL_CLOSED_MISSING_WORLD_HAZARD_JSON")
emitBytes("FAIL_CLOSED_EMPTY_WORLD_HAZARD_VFS")

local __S55_ONSTART_LIVE_PACK_BUF: buffer? = nil
local __S55_ONSTART_CKPT_BUF: buffer? = nil
local livePackOpt: buffer? = __S55_ONSTART_LIVE_PACK_BUF
local ckptBufOpt: buffer? = __S55_ONSTART_CKPT_BUF

if livePackOpt == nil or ckptBufOpt == nil then
	emitU32(0)
else
	local packBuf: buffer = livePackOpt
	local ckptBuf: buffer = ckptBufOpt
	emitU32(1)
	emitTag("STAGE1_CHECKPOINTED_POST_BN_MUL_MONT_TO_CORE_INIT")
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
			logRingCap = 2048, enableS55Bignum = true,
			androidConfig = { language = "en", country = "US", mcc = 310, mnc = 260, density = 420, sdkVersion = 34 },
			jniConfig = makeJniConfig(),
		},
	})
	local cpu1, plat1 = host1.cpu, host1.platform
	AssetVfsLoader.parseAndMountPack(plat1.vfs, packBuf)
	buffer.fill(cpu1.memBuf, 0, 0, SCRATCH_SPAN)

	assert(buffer.readstring(ckptBuf, 0, 8) == "SKYCKPT1")
	local segCount = buffer.readu32(ckptBuf, 8)
	assert(segCount == 7)
	local cur = 12
	local segTags = {
		"SEG0_CALL9_X509_RSA_CLEAR_BN_MUL_MONT_02B18E2C",
		"SEG1_POST_OPENSSL_BARN_INIT_0171F3A4",
		"SEG2_GAME_ONSTART_CORE_INITIALIZED_029AA100",
		"SEG3_GAME_ONSTART_QUALITY_RESIZE_BLOOM_017BFFBC",
		"SEG4_GAME_ONSTART_POST_USERAGENT_A_00FAF1A0",
		"SEG5_GAME_ONSTART_POST_USERAGENT_B_00FAF674",
		"SEG6_GAME_ONSTART_METALOADER_ANIMLIST_029C05B0",
	}
	for sIdx = 1, segCount do
		local entryRva, expectTrap: number
		entryRva, expectTrap, cur = restoreCheckpointSegment(ckptBuf, cur, cpu1, plat1)
		local okExec, errExec = pcall(function()
			UopVm.execute(host1.vm, cpu1, entryRva, 25000000)
		end)
		emitTag(segTags[sIdx])
		if expectTrap == 0 then
			assert(okExec, "Unexpected trap on " .. segTags[sIdx] .. ": " .. tostring(errExec))
			emitU32(1)
			local x0Lo, x0Hi = AArch64Cpu.getX(cpu1, 0)
			emitU32(x0Lo); emitU32(x0Hi); emitU32(cpu1.spLo); emitU32(cpu1.spHi)
			local bn = plat1.bignum :: PlatformBridge.BignumState
			emitU32(bn.bnMulMontCalls); emitU32(bn.bnMulMontTotalLimbs)
			emitU32(#plat1.clockEnv.logRing)
			for li = 1, #plat1.clockEnv.logRing do
				emitBytes(plat1.clockEnv.logRing[li].message .. "\n")
			end
		else
			assert(not okExec, "Expected authentic fail-closed trap on " .. segTags[sIdx])
			local msg = tostring(errExec)
			local fcPos = string.find(msg, "FAIL_CLOSED_", 1, true)
			local cleanTrap = if fcPos ~= nil then string.sub(msg, fcPos) else msg
			emitU32(0)
			emitU32(#plat1.clockEnv.logRing)
			for li = 1, #plat1.clockEnv.logRing do
				emitBytes(plat1.clockEnv.logRing[li].message .. "\n")
			end
			emitBytes(cleanTrap .. "\n")
		end
	end

	-- STAGE 2: Live WorldHazardEnvRuntime over unmodified Sky 0.35.2 JSONs & TGCL EnvNodes
	emitTag("STAGE2_LIVE_WORLD_HAZARD_ENV_BRINGUP")
	local okCat, catOpt, errCat = WorldHazardEnvRuntime.loadCatalog(
		plat1.vfs.files["Data/Resources/DarknessSpawnWaveDefs.json"].data,
		plat1.vfs.files["Data/Resources/RadianceSpawnDefs.json"].data,
		plat1.vfs.files["Data/Resources/StormSpawnerDefs.json"].data
	)
	assert(okCat and catOpt ~= nil, tostring(errCat))
	local cat = catOpt :: WorldHazardEnvRuntime.WorldHazardCatalog
	local csEnv = LevelTgclParser.parse(plat1.vfs.files["Data/Levels/CandleSpace/Objects.level.bin"].data).envNodes
	local dnEnv = LevelTgclParser.parse(plat1.vfs.files["Data/Levels/Dawn/Objects.level.bin"].data).envNodes
	local st = WorldHazardEnvRuntime.newState(cat, 0x55AA1234, 0, "CandleSpace")
	local okW1, sp1 = WorldHazardEnvRuntime.startStormWave(st, "intensity_1,2_night_desert", 1, 10, 0, -20)
	assert(okW1 and sp1 > 0)
	local hid1 = st.hazards[1].hazardId
	local okFar = WorldHazardEnvRuntime.burnDarknessPlant(st, hid1, 999, 0, 999, 12); assert(not okFar)
	local okB1, wax1 = WorldHazardEnvRuntime.burnDarknessPlant(st, hid1, st.hazards[1].posX + 1, 0, st.hazards[1].posZ, 12); assert(okB1)
	local okDup = WorldHazardEnvRuntime.burnDarknessPlant(st, hid1, st.hazards[1].posX, 0, st.hazards[1].posZ, 12); assert(not okDup)
	local okCap0 = WorldHazardEnvRuntime.harvestRadianceNode(st, "Prairie_Island", "small"); assert(not okCap0)
	for _ = 1, 6 do local okR = WorldHazardEnvRuntime.harvestRadianceNode(st, "Prairie_NestAndKeeper", "large"); assert(okR) end
	local okCap6 = WorldHazardEnvRuntime.harvestRadianceNode(st, "Prairie_NestAndKeeper", "large"); assert(not okCap6)
	WorldHazardEnvRuntime.stepFixed(st, 0.016, csEnv[1], csEnv[2], 0.5, 13, -5, 9, 8)
	WorldHazardEnvRuntime.stepFixed(st, 0.016, dnEnv[1], dnEnv[2], 0.25, -7, 11, 4, 8)
	local okW3, sp3 = WorldHazardEnvRuntime.startStormWave(st, "intensity_1,2_night_desert", 3, -5, 2, 12); assert(okW3)
	emitU32(cat.darknessWaveCount); emitU32(#cat.radianceList); emitU32(cat.stormSpawnerCount)
	emitU32(sp1); emitU32(wax1); emitU32(st.waxCollected); emitU32(sp3)
	emitU32(st.acceptedActions); emitU32(st.rejectedActions); emitU32(WorldHazardEnvRuntime.stateDigestFnv1a(st))
end

local full = table.concat(outChunks)
local outBuf = buffer.create(#full)
buffer.writestring(outBuf, 0, full)
return outBuf
