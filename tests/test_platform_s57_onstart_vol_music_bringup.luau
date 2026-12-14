--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s57_onstart_vol_music_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 57 Phase 3 (`G-4`):
	  - Stage 0 (`--standalone-ci` 3/3): Empty-VFS fail-closed proof (`406/367` `.plt`, `22/234` JNI,
	    `custom_gpu_shaders_available = false`, `custom_fmod_dsp_available = false`,
	    `AAssetManager_open("Data/Tex3D/PerlinNoise.vol") -> 0`, `open -> -1/ENOENT(2)`,
	    `Vol3dCloudParser` & `WavFntMusicRuntime` self-contained wire + fail-closed proofs).
	  - Stage 1 (Checkpointed Post-`PerlinNoise.vol`/`CloudFluffy.vol` `Game::OnStart` Continuation
	    across `9` self-contained `SKYCKPT1` segments `~1.42M` delta insns `<< 25M`, `22/22` newly
	    compiled disjoint FDEs [`21` 1P *Sky* + `1` 3P, `20,636` B] = `100.0%` `UC_HOOK_CODE`):
	      * `SEG0`: `0x01AA0278 -> LR 0x01AA4C7C` (`908,381` insns) clears BOTH `PerlinNoise.vol`
	        (`36,864` B) & `CloudFluffy.vol` (`266,240` B) via `0x01AA2490` -> clean `0x01AA0418: ret`
	        with `0` `pthread_kill` at `0x01AA29F0`!
	      * `SEG1..SEG7`: Post-`Constellations.json` Phase-2 MetaSystem barns (`0x0190AD6C`,
	        `0x017BC0B4`, `0x00F99CF0`, `0x01709924`, `0x0197B858`, `0x0291940C`, `0x0284FE2C`).
	      * `SEG8`: `0x023F47D8 -> 0x023ECABC -> 0x023D76D0 -> 0x023FA788` -> exact next authentic
	        fail-closed boundary `PLT<YGConfigNew>` (`0x02C4CD20`, `LR = 0x023D7800`, Yoga UI layout!).
	  - Stage 2: Live `Vol3dCloudParser` (`PerlinNoise.vol`, `CloudFluffy.vol` Marching Cubes) +
	    `WavFntMusicRuntime` (`7/7` `.wav`, `2/2` `.fnt`, 15-key `SFX_Instrument`/`Music_Sheets`) (`9/9`).
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local Float754 = require("../src/vm/float754")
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
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_3"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_4"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_5"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_6"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_7"),
	require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_8"),
	require("../src/core/sky_uop_3p_eksak_closure_4000_s69/shard_0"),
	require("../src/core/sky_uop_3p_eksak_closure_4000_s69/shard_1"),
	require("../src/core/sky_uop_batch_12000/shard_0"),
	require("../src/core/sky_uop_batch_12000/shard_1"),
	require("../src/core/sky_uop_batch_12000/shard_2"),
	require("../src/core/sky_uop_batch_12000/shard_3"),
	require("../src/core/sky_uop_batch_12000/shard_4"),
	require("../src/core/sky_uop_batch_12000/shard_5"),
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
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_2"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_3"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_4"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_5"),
	require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_6"),
	require("../src/core/sky_uop_tier_a_ge48_4000_s66/shard_0"),
	require("../src/core/sky_uop_tier_a_ge48_4000_s66/shard_1"),
}

local PlatS57VolOnStart = require("../src/platform/unlocked_s57_vol_and_onstart/uop_image")
local PlatUopShards: { UopVm.UopImage } = {
	require("../src/platform/unlocked_layer1_boot_and_vfs/uop_image"),
	require("../src/platform/unlocked_layer2_1p_sky_sweep/shard_0"),
	require("../src/platform/unlocked_layer2_1p_sky_sweep/shard_1"),
	require("../src/platform/unlocked_layer2_app_bringup/uop_image"),
	require("../src/platform/unlocked_layer3_1p_sky_sweep/shard_0"),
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
	require("../src/platform/unlocked_s46_ollvm_and_level/uop_image"),
	require("../src/platform/unlocked_s49_anim_ui_and_startup/uop_image"),
	require("../src/platform/unlocked_s52_qsort_and_onstart/uop_image"),
	require("../src/platform/unlocked_s53_crypto_and_onstart/uop_image"),
	require("../src/platform/unlocked_s54_syscall_and_onstart/uop_image"),
	require("../src/platform/unlocked_s55_bignum_and_onstart/uop_image"),
	require("../src/platform/unlocked_s56_animlist_and_onstart/uop_image"),
	PlatS57VolOnStart,
}

local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local FmodBankParser = require("../src/platform/fmod_bank_parser")
local PlatformBridge = require("../src/platform/platform_bridge")
local RobloxRenderAdapter = require("../src/platform/roblox_render_adapter")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local Vol3dCloudParser = require("../src/platform/vol3d_cloud_parser")
local WavFntMusicRuntime = require("../src/platform/wav_fnt_music_runtime")
local ErrnoDefs = PlatformBridge.ErrnoDefs

local ARENA_BASE, ARENA_TOTAL, SCRATCH_SPAN, SP_INIT = 0x60000000, 0x00400000, 0x00080000, 0x603F8000
local HEAP_BASE_32M, HEAP_SIZE_32M = 0x68000000, 0x02000000
local HEAP_BASE_800M, HEAP_SIZE_800M = 0x80000000, 0x32000000

local outChunks: { string } = {}
local function emitBytes(s: string) table.insert(outChunks, s) end
local function emitTag(tag: string) emitBytes(tag .. "\n") end
local function emitU32(v: number)
	local b = buffer.create(4); buffer.writeu32(b, 0, bit32.band(v, 0xFFFFFFFF)); emitBytes(buffer.tostring(b))
end
local function writeCStr(cpu: AArch64Cpu.CpuState, va: number, s: string)
	for i = 1, #s do AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(s, i)) end
	AArch64Cpu.storeU8(cpu, va + #s, 0)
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

local function buildMinimalVolCheck(): buffer
	local b = buffer.create(0x1000 + 8)
	buffer.writeu32(b, 0, 0x554C4F56); buffer.writeu32(b, 4, 4); buffer.writestring(b, 8, "CI2x2x2.vol")
	buffer.writeu32(b, 0x010C, 2); buffer.writeu32(b, 0x0110, 1); buffer.writeu32(b, 0x0114, 1)
	local vs = { 0, 32, 64, 96, 128, 160, 224, 255 }
	for i = 1, 8 do buffer.writeu8(b, 0x1000 + i - 1, vs[i]) end
	return b
end

-- ============================================================================
-- STAGE 0: Standalone-CI Empty-VFS Fail-Closed + VOLU/Music CI Proof
-- ============================================================================
emitTag("STAGE0_S57_EMPTY_VFS_FAIL_CLOSED")
local hs0 = RobloxRenderAdapter.newHeadlessSink()
local stage0Images: { UopVm.UopImage } = {}
for i = 1, #CanonicalRoElf.SHARDS do table.insert(stage0Images, CanonicalRoElf.SHARDS[i]) end
table.insert(stage0Images, PlatS57VolOnStart)
local host0 = SkyRuntimeHost.new({
	arenaBase = ARENA_BASE, arenaTotal = ARENA_TOTAL, spInit = SP_INIT,
	heapBase = HEAP_BASE_32M, heapSize = HEAP_SIZE_32M, vmStepBudget = 5000000,
	images = stage0Images, prepareCpu = prepareTier1CoreSlim, unprotectElfRwSpan = true,
	renderSink = hs0.sink,
	platformConfig = {
		realtimeEpochSec = 1700000000, monoNsLo = 1000, monoNsHi = 0, stepNs = 100, enableS55Bignum = true,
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
writeCStr(cpu0, S0_PATH, "Data/Tex3D/PerlinNoise.vol")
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

local pv0 = Vol3dCloudParser.parseVol3d(buildMinimalVolCheck())
local mc0 = Vol3dCloudParser.extractCloudSurface(pv0, 0.0, 1, 60000, 20000)
emitU32(pv0.diagNormF32Fnv1a); emitU32(mc0.meshFnv1a32)
emitBytes("FAIL_CLOSED_EMPTY_VOL_MUSIC_VFS")

local __S57_ONSTART_LIVE_PACK_BUF: buffer? = nil
local __S57_ONSTART_CKPT_BUF: buffer? = nil
local livePackOpt: buffer? = __S57_ONSTART_LIVE_PACK_BUF
local ckptBufOpt: buffer? = __S57_ONSTART_CKPT_BUF

if livePackOpt == nil or ckptBufOpt == nil then
	emitU32(0)
else
	local packBuf: buffer, ckptBuf: buffer = livePackOpt, ckptBufOpt
	emitU32(1)
	emitTag("STAGE1_CHECKPOINTED_POST_VOL_TO_YOGA_YGCONFIGNEW")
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
	assert(segCount == 9)
	local cur = 12
	local segTags = {
		"SEG0_TEX3D_PERLIN_AND_CLOUDFLUFFY_01AA0278",
		"SEG1_POST_CONSTELLATIONS_BARN_0190AD6C",
		"SEG2_POST_CONSTELLATIONS_BARN_017BC0B4",
		"SEG3_POST_CONSTELLATIONS_BARN_00F99CF0",
		"SEG4_POST_CONSTELLATIONS_BARN_01709924",
		"SEG5_POST_CONSTELLATIONS_BARN_0197B858",
		"SEG6_POST_CONSTELLATIONS_BARN_0291940C",
		"SEG7_POST_CONSTELLATIONS_BARN_0284FE2C",
		"SEG8_YOGA_UI_INIT_TO_YGCONFIGNEW_023F47D8",
	}
	for sIdx = 1, segCount do
		local entryRva, expectTrap: number
		entryRva, expectTrap, cur = restoreCheckpointSegment(ckptBuf, cur, cpu1, plat1)
		host1.vm.retSp = 0
		local okExec, errExec = pcall(function()
			UopVm.execute(host1.vm, cpu1, entryRva, 25000000)
		end)
		host1.vm.retSp = 0

		emitTag(segTags[sIdx])
		if expectTrap == 0 then
			assert(okExec, "Unexpected trap on " .. segTags[sIdx] .. ": " .. tostring(errExec))
			emitU32(1)
			local x0Lo, x0Hi = AArch64Cpu.getX(cpu1, 0)
			emitU32(x0Lo); emitU32(x0Hi); emitU32(cpu1.spLo); emitU32(cpu1.spHi)
			emitU32(#plat1.clockEnv.logRing)
			for li = 1, #plat1.clockEnv.logRing do emitBytes(plat1.clockEnv.logRing[li].message .. "\n") end
		else
			assert(not okExec, "Expected fail-closed PLT<YGConfigNew> trap on " .. segTags[sIdx])
			local errStr = tostring(errExec)
			local trapIdx = string.find(errStr, "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED", 1, true)
			assert(trapIdx ~= nil, "Unexpected trap message: " .. errStr)
			emitU32(0)
			emitU32(#plat1.clockEnv.logRing)
			for li = 1, #plat1.clockEnv.logRing do emitBytes(plat1.clockEnv.logRing[li].message .. "\n") end
			emitBytes(string.sub(errStr, trapIdx) .. "\n")
		end
	end

	-- STAGE 2: Live Vol3dCloudParser & WavFntMusicRuntime Bring-Up Digest
	emitTag("STAGE2_LIVE_VOL_WAV_FNT_MUSIC_BRINGUP")
	local vPerlin = Vol3dCloudParser.parseVol3d(plat1.vfs.files["Data/Tex3D/PerlinNoise.vol"].data)
	local vFluffy = Vol3dCloudParser.parseVol3d(plat1.vfs.files["Data/Tex3D/CloudFluffy.vol"].data)
	local mcP = Vol3dCloudParser.extractCloudSurface(vPerlin, 0.15, 2, 60000, 20000)
	local mcF = Vol3dCloudParser.extractCloudSurface(vFluffy, 0.0, 4, 60000, 20000)
	emitU32(vPerlin.diagNormF32Fnv1a); emitU32(mcP.vertexCount); emitU32(mcP.triangleCount); emitU32(mcP.meshFnv1a32)
	emitU32(vFluffy.diagNormF32Fnv1a); emitU32(mcF.vertexCount); emitU32(mcF.triangleCount); emitU32(mcF.meshFnv1a32)

	local wSil = WavFntMusicRuntime.decodeWavImaAdpcm(plat1.vfs.files["silence.wav"].data)
	local wFab = WavFntMusicRuntime.decodeWavImaAdpcm(plat1.vfs.files["fabric_rub_small_1.wav"].data)
	assert(wSil.pcmMaxAbs == 0 and wSil.nonzeroSamples == 0)
	local fAr = WavFntMusicRuntime.parseBmFont(plat1.vfs.files["Data/Fonts/Bin/Arial32.fnt"].data)
	local fCo = WavFntMusicRuntime.parseBmFont(plat1.vfs.files["Data/Fonts/Bin/Consolas32.fnt"].data)
	emitU32(wSil.pcmFnv1a32); emitU32(wFab.pcmFnv1a32); emitU32(fAr.digestFnv1a32); emitU32(fCo.digestFnv1a32)

	local sb = FmodBankParser.parseStringsBankText(plat1.vfs.files["Data/Audio/Fmod/fmodandroid/MasterBankGold.strings.bank"].data)
	local ia = WavFntMusicRuntime.parseFsb5SubsoundNames(plat1.vfs.files["Data/Audio/Fmod/fmodandroid/SFX_Instrument.assets.bank.prefix"].data)
	local is = WavFntMusicRuntime.parseFsb5SubsoundNames(plat1.vfs.files["Data/Audio/Fmod/fmodandroid/SFX_Instrument.streams.bank.prefix"].data)
	local ma = WavFntMusicRuntime.parseFsb5SubsoundNames(plat1.vfs.files["Data/Audio/Fmod/fmodandroid/Music_Sheets.assets.bank"].data)
	local mst = WavFntMusicRuntime.createMusicInstrumentState(sb, { ia, is, ma })
	assert(WavFntMusicRuntime.selectInstrument(mst, "Harp") and WavFntMusicRuntime.selectMusicSheet(mst, "AP14QuestSheet"))
	for k = 1, 15 do assert((WavFntMusicRuntime.playInstrumentNote(mst, k))) end
	assert(WavFntMusicRuntime.selectInstrument(mst, "Piano") and (WavFntMusicRuntime.playInstrumentNote(mst, 8)))
	emitU32(#mst.instrumentIds); emitU32(#mst.sheetIds); emitU32(mst.notesPlayed); emitU32(WavFntMusicRuntime.snapshotDigest(mst))
	emitU32(Float754.f32ToBits(Vol3dCloudParser.sampleTrilinearF32(vPerlin, 15.25, 16.5, 17.75, true)))
end

return buffer.fromstring(table.concat(outChunks))
