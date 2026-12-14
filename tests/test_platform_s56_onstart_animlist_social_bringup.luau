--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s56_onstart_animlist_social_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 56 Phase 3 (`G-4`):
	  - Stage 0 (`--standalone-ci` 3/3): Empty-VFS fail-closed proof (`406/367` `.plt`, `22/234` JNI,
	    `custom_gpu_shaders_available = false`, `custom_fmod_dsp_available = false`,
	    `AAssetManager_open("Data/Meshes/Bin/AnimationList.dat") -> 0`, `open -> -1/ENOENT(2)`,
	    `SocialMenuAudienceRuntime.loadCatalog(nil...) -> FAIL_CLOSED_MISSING_SOCIAL_MENU_JSON`,
	    and `AnimationListParser` fail-closed + self-contained v8 exact-EOF parse).
	  - Stage 1 (Checkpointed Post-`AnimationList.dat` `Game::OnStart` Continuation across `3`
	    self-contained `SKYCKPT1` segments `<< 25M` delta insns, `6/6` newly compiled disjoint
	    1P *Sky* FDEs [`979,744` B] = `100.0%` `UC_HOOK_CODE`):
	      * `SEG0`: `0x00FF00F0 -> 0x00FF0590 -> AAssetManager_open("Data/Meshes/Bin/AnimationList.dat")`
	        (`929,859` B) -> `0x02952AA8 -> 0x00FEDC78` prefix (`200` `0x02954B64` string reads, `0` traps).
	      * `SEG1`: `0x00FEE84C -> LR 0x00FF06A4` (`3,483,405` insns) post-parse table indexer invoking
	        `0x00FF089C`, `0x00FF7224` (`873,572` B), and `0x010CC840` (`98,804` B) to clean return!
	      * `SEG2`: `0x00E60F80 -> 0x01AA05E8 -> 0x01AA4C04 -> 0x01AA0278 -> 0x01AA2490` (`9,155` insns),
	        clearing `0x00FF00F0` with `0` `pthread_kill` at `0x02A653F8` and advancing to exact next
	        authentic missing-asset assert `Data/Tex3D/PerlinNoise.vol` (`PLT<pthread_kill>` `0x02C4C2F0`,
	        `LR = 0x01AA29F0`, `sig = 20`).
	  - Stage 2: Live `AnimationListParser` + `AnimPackV11` cross-validation + `SocialMenuAudienceRuntime`
	    over all `5` final unmodified gameplay JSONs (`9/9`).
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

local PlatS56AnimListOnStart = require("../src/platform/unlocked_s56_animlist_and_onstart/uop_image")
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
	require("../src/platform/unlocked_s49_anim_ui_and_startup/uop_image"),
	require("../src/platform/unlocked_s52_qsort_and_onstart/uop_image"),
	require("../src/platform/unlocked_s53_crypto_and_onstart/uop_image"),
	require("../src/platform/unlocked_s54_syscall_and_onstart/uop_image"),
	require("../src/platform/unlocked_s55_bignum_and_onstart/uop_image"),
	PlatS56AnimListOnStart,
}

local AnimPackV11 = require("../src/platform/animpack_v11_parser")
local AnimationListParser = require("../src/platform/animation_list_parser")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local PlatformBridge = require("../src/platform/platform_bridge")
local RobloxRenderAdapter = require("../src/platform/roblox_render_adapter")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local SocialMenuAudienceRuntime = require("../src/platform/social_menu_audience_runtime")
local ErrnoDefs = PlatformBridge.ErrnoDefs

local ARENA_BASE = 0x60000000
local ARENA_TOTAL = 0x00400000
local SCRATCH_SPAN = 0x00080000
local SP_INIT = 0x603F8000
local HEAP_BASE_32M = 0x68000000
local HEAP_SIZE_32M = 0x02000000
local HEAP_BASE_800M = 0x80000000
local HEAP_SIZE_800M = 0x32000000
local RVA_STREAM_READ_STR = 0x02954B64
local SEG0_STR_READ_LIMIT = 200

local outChunks: { string } = {}
local function emitBytes(s: string) table.insert(outChunks, s) end
local function emitTag(tag: string) emitBytes(tag .. "\n") end
local function emitU32(v: number)
	local b = buffer.create(4)
	buffer.writeu32(b, 0, bit32.band(v, 0xFFFFFFFF))
	emitBytes(buffer.tostring(b))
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
	AArch64Cpu.ensureNothrowMounted(cpu)
	LibmBionic.ensureMounted(cpu)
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
	return entryRva, expectTrap, cur
end

local function buildMinimalV8CheckBuf(): buffer
	local pName, cName = "P0", "C0"
	local b = buffer.create(8 + 4 + #pName + 4 + 4 + #cName + 35)
	local c = 0
	local function wu32(v: number) buffer.writeu32(b, c, v); c += 4 end
	local function wu8(v: number) buffer.writeu8(b, c, v); c += 1 end
	local function wstr(s: string) wu32(#s); buffer.writestring(b, c, s); c += #s end
	wu32(8); wu32(1); wstr(pName); wu32(1); wstr(cName)
	wu32(0); wu32(16); wu32(1); wu32(Float754.f32ToBits(1.0))
	wu8(0); wu32(0); wu32(Float754.f32ToBits(0.25)); wu8(0); wu8(0); wu32(0); wu32(0)
	return b
end

-- ============================================================================
-- STAGE 0: Standalone-CI Empty-VFS Fail-Closed + AnimationList/Social CI Proof
-- ============================================================================
emitTag("STAGE0_S56_EMPTY_VFS_FAIL_CLOSED")
local hs0 = RobloxRenderAdapter.newHeadlessSink()
local stage0Images: { UopVm.UopImage } = {}
for i = 1, #CanonicalRoElf.SHARDS do table.insert(stage0Images, CanonicalRoElf.SHARDS[i]) end
table.insert(stage0Images, PlatS56AnimListOnStart)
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
writeCStr(cpu0, S0_PATH, "Data/Meshes/Bin/AnimationList.dat")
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

local okW0, pw0 = AnimationListParser.parseBuffer(buildMinimalV8CheckBuf())
assert(okW0 and pw0 ~= nil and pw0.exactEof and pw0.packCount == 1 and pw0.clipCount == 1)
emitU32((pw0 :: AnimationListParser.ParsedAnimationList).digestFnv1a)
local okCat0, _, errCat0 = SocialMenuAudienceRuntime.loadCatalog(nil, nil, nil, nil, nil)
assert(not okCat0 and errCat0 == "FAIL_CLOSED_MISSING_SOCIAL_MENU_JSON")
emitBytes("FAIL_CLOSED_EMPTY_ANIMLIST_SOCIAL_VFS")

local __S56_ONSTART_LIVE_PACK_BUF: buffer? = nil
local __S56_ONSTART_CKPT_BUF: buffer? = nil
local livePackOpt: buffer? = __S56_ONSTART_LIVE_PACK_BUF
local ckptBufOpt: buffer? = __S56_ONSTART_CKPT_BUF

if livePackOpt == nil or ckptBufOpt == nil then
	emitU32(0)
else
	local packBuf: buffer = livePackOpt
	local ckptBuf: buffer = ckptBufOpt
	emitU32(1)
	emitTag("STAGE1_CHECKPOINTED_POST_ANIMLIST_TO_PERLIN_VOL")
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
	assert(segCount == 4)
	local cur = 12
	local segTags = {
		"SEG0_ANIMLIST_OPEN_AND_PARSE_PREFIX_00FF00F0",
		"SEG1_ANIMLIST_POSTPARSE_INDEXER_00FEE84C",
		"SEG2_ANIMLIST_CLIP_BINDER_00FF089C",
		"SEG3_POST_ANIMLIST_METASYSTEM_TO_PERLIN_00E60F80",
	}
	for sIdx = 1, segCount do
		local entryRva, expectTrap: number
		entryRva, expectTrap, cur = restoreCheckpointSegment(ckptBuf, cur, cpu1, plat1)
		local strHits = 0
		if sIdx == 1 then
			local seg0Hook: (AArch64Cpu.CpuState) -> ()
			seg0Hook = function(c: AArch64Cpu.CpuState)
				strHits += 1
				if strHits == SEG0_STR_READ_LIMIT then
					error("__S56_SEG0_PREFIX_BOUNDARY__")
				end
				cpu1.fnTable[RVA_STREAM_READ_STR] = nil
				UopVm.execute(host1.vm, c, RVA_STREAM_READ_STR, 25000000)
				cpu1.fnTable[RVA_STREAM_READ_STR] = seg0Hook
			end
			cpu1.fnTable[RVA_STREAM_READ_STR] = seg0Hook
		else
			cpu1.fnTable[RVA_STREAM_READ_STR] = nil
		end

		host1.vm.retSp = 0
		local okExec, errExec = pcall(function()
			UopVm.execute(host1.vm, cpu1, entryRva, 25000000)
		end)
		cpu1.fnTable[RVA_STREAM_READ_STR] = nil
		host1.vm.retSp = 0

		emitTag(segTags[sIdx])
		if expectTrap == 2 then
			-- Deterministic prefix checkpoint boundary inside 0x00FEDC78 (200th 0x02954B64 read)
			assert(not okExec and string.find(tostring(errExec), "__S56_SEG0_PREFIX_BOUNDARY__", 1, true) ~= nil,
				"Unexpected end on SEG0: " .. tostring(errExec))
			emitU32(2); emitU32(strHits)
			local x0Lo, x0Hi = AArch64Cpu.getX(cpu1, 0)
			local lrLo, lrHi = AArch64Cpu.getX(cpu1, 30)
			emitU32(x0Lo); emitU32(x0Hi); emitU32(lrLo); emitU32(lrHi)
			emitU32(cpu1.spLo); emitU32(cpu1.spHi)
			emitU32(#plat1.clockEnv.logRing)
			for li = 1, #plat1.clockEnv.logRing do emitBytes(plat1.clockEnv.logRing[li].message .. "\n") end
		elseif expectTrap == 0 then
			assert(okExec, "Unexpected trap on " .. segTags[sIdx] .. ": " .. tostring(errExec))
			emitU32(1)
			local x0Lo, x0Hi = AArch64Cpu.getX(cpu1, 0)
			emitU32(x0Lo); emitU32(x0Hi); emitU32(cpu1.spLo); emitU32(cpu1.spHi)
			emitU32(#plat1.clockEnv.logRing)
			for li = 1, #plat1.clockEnv.logRing do emitBytes(plat1.clockEnv.logRing[li].message .. "\n") end
		else
			assert(not okExec, "Expected authentic fail-closed trap on " .. segTags[sIdx])
			local msg = tostring(errExec)
			local fcPos = string.find(msg, "FAIL_CLOSED_", 1, true)
			local cleanTrap = if fcPos ~= nil then string.sub(msg, fcPos) else msg
			emitU32(0)
			emitU32(#plat1.clockEnv.logRing)
			for li = 1, #plat1.clockEnv.logRing do emitBytes(plat1.clockEnv.logRing[li].message .. "\n") end
			emitBytes(cleanTrap .. "\n")
		end
	end

	-- STAGE 2: Live AnimationListParser + AnimPackV11 + SocialMenuAudienceRuntime over unmodified Sky assets
	emitTag("STAGE2_LIVE_ANIMLIST_AND_SOCIAL_MENU_BRINGUP")
	local okAl, alOpt, errAl = AnimationListParser.parseBuffer(plat1.vfs.files["Data/Meshes/Bin/AnimationList.dat"].data)
	assert(okAl and alOpt ~= nil, tostring(errAl))
	local al = alOpt :: AnimationListParser.ParsedAnimationList
	local cv1 = AnimationListParser.validateAgainstAnimPack(al, "AP04CutsceneAnim", AnimPackV11.parse(plat1.vfs.files["Data/Meshes/Bin/AP04CutsceneAnim.animpack"].data))
	local cv2 = AnimationListParser.validateAgainstAnimPack(al, "CharAP31ArtistBlink", AnimPackV11.parse(plat1.vfs.files["Data/Meshes/Bin/CharAP31ArtistBlink.animpack"].data))
	assert(cv1.ok and cv2.ok)

	local okCat, catOpt, errCat = SocialMenuAudienceRuntime.loadCatalog(
		plat1.vfs.files["Data/Resources/DynamicMenuGroupDefs.json"].data,
		plat1.vfs.files["Data/Resources/DynamicMenuIODefs.json"].data,
		plat1.vfs.files["Data/Resources/SocialFeedPrompts.json"].data,
		plat1.vfs.files["Data/Resources/AudienceEventDefs.json"].data,
		plat1.vfs.files["Data/Resources/MessageTypes.json"].data
	)
	assert(okCat and catOpt ~= nil, tostring(errCat))
	local cat = catOpt :: SocialMenuAudienceRuntime.SocialMenuCatalog
	local st = SocialMenuAudienceRuntime.createState(cat, 0x56A1B2C3, 0, 1500)
	assert((SocialMenuAudienceRuntime.openMenuGroup(st, "howtoplay_basics")))
	assert((SocialMenuAudienceRuntime.setMenuPage(st, 6)))
	assert((SocialMenuAudienceRuntime.openMenuGroup(st, 411690234)))
	assert((SocialMenuAudienceRuntime.setMenuPage(st, 7)))
	assert((SocialMenuAudienceRuntime.triggerMenuIo(st, 1)))
	for _ = 1, 4 do assert((SocialMenuAudienceRuntime.drawShrinePrompt(st, "MainStreet", "MainStreetAviaryMemoryShrine", "RecordingShrine"))) end
	assert((SocialMenuAudienceRuntime.sendAudienceEmoji(st, "Aurora", "wow", 1000)))
	assert(not (SocialMenuAudienceRuntime.sendAudienceEmoji(st, "Aurora", "heart", 1500)))
	assert((SocialMenuAudienceRuntime.sendAudienceEmoji(st, "Aurora", "heart", 2500)))
	emitU32(al.packCount); emitU32(al.clipCount); emitU32(al.subACount); emitU32(al.subBCount); emitU32(al.digestFnv1a)
	emitU32(cv1.digestFnv1a); emitU32(cv2.digestFnv1a)
	emitU32(#cat.groups); emitU32(#cat.ioItems); emitU32(#cat.prompts); emitU32(#cat.audienceEvents); emitU32(#cat.messageTypes)
	emitU32(st.acceptedActions); emitU32(st.rejectedActions); emitU32(SocialMenuAudienceRuntime.stateDigestFnv1a(st))
end

local full = table.concat(outChunks)
local outBuf = buffer.create(#full)
buffer.writestring(outBuf, 0, full)
return outBuf
