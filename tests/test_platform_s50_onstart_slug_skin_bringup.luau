--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s50_onstart_slug_skin_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 50 Phase 3 (`G-4`):
	  - Stage 0 (`--standalone-ci` 3/3): Empty-VFS fail-closed verification (`395/378` `.plt`,
	    `22/234` JNI, `custom_gpu_shaders_available = false`, `custom_fmod_dsp_available = false`,
	    `AAssetManager_open -> 0`, `open -> -1/ENOENT`, `.slug` / skinned `.mesh` / realm fail-closed).
	  - Stage 1 (Checkpointed Post-`WaterSimReset` `Game::OnStart` Continuation, `<= 25M` delta insns):
	    Restores the Unicorn-parity-verified `SKYCKPT1` dirty-page + register + bridge checkpoint
	    right after `"Loaded resource scripts"` (with unmodified `ShaderDefs.lua`, `WaterSim*.spv/.ref`,
	    `AllLevelList.lua`, `Account.lua`, `DebugFunctions.lua`, `LevelSelect.lua`, `LoadLevel.lua`)
	    and advances `Game::OnStart` cleanly PAST `WaterSimReset` (`Resizing Components` ->
	    `WaterSim::InitRenderGraph` x2 -> `Capped bloom to 2 steps` -> 4x `Observe<Image>`) and into
	    `call[5]` (`0x01CA7CEC` -> `0x00D0AE8C` -> `0x00D16554` -> `FAIL_CLOSED_JNI_UNKNOWN_METHOD_ID`).
	  - Stage 2: Live unmodified `FontDefs.lua` + `Special.slug` / `Thai.slug` quadratic Bezier
	    atlas rasterization (`RGBA8`) + skinned `CharBirdAnim.mesh` / `CharBirdDawnAnim.mesh`
	    embedded `.animpack` v11 multi-frame 4-weight LBS deformation bring-up (`9/9` backends).
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local LibmBionic = require("../src/vm/libm_bionic")
local _LibcxxPure = require("../src/vm/libcxx_pure")
local UopVm = require("../src/vm/aarch64_uop_vm")

-- Read-only frozen Tier-1 AOT core modules
local CoreV4 = require("../src/core/sky_autolifted_v4_rbtree_and_heap_lifecycle")
local CoreV7 = require("../src/core/sky_autolifted_v7_guard_atexit_wmemchr_brk")
local CoreV8 = require("../src/core/sky_autolifted_v8_sscanf_strtol_strtok_atof")
local CoreV10 = require("../src/core/sky_autolifted_v10_a53_veneers_nothrow_jt_yoga")
local CoreV10Str = require("../src/core/sky_autolifted_v10_libcxx_string_ldexp_lldiv")
local CoreS42 = require("../src/core/sky_v11_6domain_gameplay/bundle")
local CoreS43 = require("../src/core/sky_v11_init_array/bundle")
local CoreS45 = require("../src/core/sky_v12_poly_vtable_neon/bundle")
local CoreS46 = require("../src/core/sky_v13_meshopt_codec/bundle")
local CoreS47 = require("../src/core/sky_v13_init_to_gameplay/bundle")
local CoreS48 = require("../src/core/sky_v14_ik_skeleton_loco/bundle")
local CoreS49 = require("../src/core/sky_v14_music_audio_compute/bundle")
local CoreS51 = require("../src/core/sky_v15_flight_voxel_physics/bundle")
local CoreS52 = require("../src/core/sky_v16_richtext_markup/bundle")
local CoreS53 = require("../src/core/sky_v16_multidomain_gameplay/bundle")
local CoreS55 = require("../src/core/sky_v17_fp32_transcendental_sim/bundle")

-- Read-only frozen Canonical RO ELF + Cold-uOp-VM core shards (S56..S69)
local CanonicalRoElf = require("../src/core/sky_elf_canonical_ro/elf_ro_bundle")
local S56Cold = require("../src/core/sky_uop_batch_500/uop_image")
local S57Cold = require("../src/core/sky_uop_hybrid_callgraph/uop_image")
local S58Cold = require("../src/core/sky_uop_batch_2000/uop_image")
local S59Cold = require("../src/core/sky_uop_gameplay_6domains_500/uop_image")
local S60Cold = require("../src/core/sky_uop_binary_completion_and_init/uop_image")
local S61Bundle = require("../src/core/sky_uop_batch_6000/bundle")
local S63Bundle = require("../src/core/sky_uop_init_and_6domains_3000/bundle")
local S62Bundle = require("../src/core/sky_uop_batch_12000/bundle")
local S65Bundle = require("../src/core/sky_uop_metasystem_and_vtables_24500/bundle")
local S64Bundle = require("../src/core/sky_uop_batch_5500_s64/bundle")
local S67Bundle = require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/bundle")
local S66Bundle = require("../src/core/sky_uop_tier_a_ge48_4000_s66/bundle")
local S68Bundle = require("../src/core/sky_uop_1p_eksak_closure_2500_s68/bundle")
local S69Bundle = require("../src/core/sky_uop_3p_eksak_closure_4000_s69/bundle")

-- All 18 prior segregated platform bundles + Session 50 bundle (3 newly reached disjoint FDEs)
local PlatBatch01 = require("../src/platform/unlocked_layer1_boot_and_vfs/uop_image")
local PlatGameAppInit = require("../src/platform/unlocked_layer2_app_bringup/uop_image")
local PlatBatch02 = require("../src/platform/unlocked_layer2_1p_sky_sweep/bundle")
local PlatL3Decoders = require("../src/platform/unlocked_layer3_asset_decoders/uop_image")
local PlatGameAppRun = require("../src/platform/unlocked_layer3_gameapp_run/uop_image")
local PlatBatch03 = require("../src/platform/unlocked_layer3_1p_sky_sweep/bundle")
local PlatL4Window = require("../src/platform/unlocked_layer4_vulkan_window/uop_image")
local PlatBatch04 = require("../src/platform/unlocked_layer4_1p_sky_sweep/bundle")
local PlatL5AudioInput = require("../src/platform/unlocked_layer5_audio_input/uop_image")
local PlatBatch05 = require("../src/platform/unlocked_layer5_1p_sky_sweep/bundle")
local PlatL6GameloopNet = require("../src/platform/unlocked_layer6_gameloop_net/uop_image")
local PlatBatch06 = require("../src/platform/unlocked_layer6_1p_sky_sweep/bundle")
local PlatS45LiveAssets = require("../src/platform/unlocked_layer6_live_assets/uop_image")
local PlatBatch07 = require("../src/platform/unlocked_s45_1p_sky_closure/bundle")
local PlatS46OllvmLevel = require("../src/platform/unlocked_s46_ollvm_and_level/uop_image")
local PlatS47LongjmpWorld = require("../src/platform/unlocked_s47_longjmp_and_world/uop_image")
local PlatS48MultiRealm = require("../src/platform/unlocked_s48_multirealm_and_resources/uop_image")
local PlatS49AnimUiStartup = require("../src/platform/unlocked_s49_anim_ui_and_startup/uop_image")
local PlatS50WaterSimSlugSkin = require("../src/platform/unlocked_s50_watersim_slug_and_skin/uop_image")

local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local MeshSkinningSolver = require("../src/platform/mesh_skinning_solver")
local PlatformBridge = require("../src/platform/platform_bridge")
local RobloxLevelSpawner = require("../src/platform/roblox_level_spawner")
local RobloxRenderAdapter = require("../src/platform/roblox_render_adapter")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local SlugFontRasterizer = require("../src/platform/slug_font_rasterizer")
local Vfs = require("../src/platform/vfs")
local ErrnoDefs = PlatformBridge.ErrnoDefs

local ARENA_BASE = 0x60000000
local ARENA_TOTAL = 0x00400000
local SCRATCH_SPAN = 0x00080000
local SP_INIT = 0x603F8000
local HEAP_BASE_32M = 0x68000000
local HEAP_SIZE_32M = 0x02000000
local HEAP_BASE_800M = 0x80000000
local HEAP_SIZE_800M = 0x32000000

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
			SKY_BRANCH_NAME = "live",
			SKY_STAGE_NAME = "Live",
			SKY_BUILD_ACCESS_KEY = "TEST_KEY_S45",
		},
		appVersion = "0.35.2",
		appBuildVersion = 426499,
		platformName = "Android",
		displayMaxRefreshRate = 60.0,
		displayXdpi = 420.0,
		displayYdpi = 420.0,
		displaySizeInInches = 6.1,
		displayDensity = 2.625,
	}
end

local function appendBundle(dst: { UopVm.UopImage }, b: { SHARDS: { UopVm.UopImage } })
	for i = 1, #b.SHARDS do table.insert(dst, b.SHARDS[i]) end
end

local allColdImages: { UopVm.UopImage } = {}
appendBundle(allColdImages, CanonicalRoElf)
table.insert(allColdImages, S56Cold)
table.insert(allColdImages, S57Cold)
table.insert(allColdImages, S58Cold)
table.insert(allColdImages, S59Cold)
table.insert(allColdImages, S60Cold)
table.insert(allColdImages, S61Bundle.shard0)
table.insert(allColdImages, S61Bundle.shard1)
table.insert(allColdImages, S61Bundle.shard2)
table.insert(allColdImages, S63Bundle.shard0)
table.insert(allColdImages, S63Bundle.shard1)
appendBundle(allColdImages, S62Bundle)
appendBundle(allColdImages, S65Bundle)
appendBundle(allColdImages, S64Bundle)
appendBundle(allColdImages, S67Bundle)
appendBundle(allColdImages, S66Bundle)
for _, sh in ipairs(S68Bundle.getImages()) do table.insert(allColdImages, sh) end
for _, sh in ipairs(S69Bundle.getImages()) do table.insert(allColdImages, sh) end
table.insert(allColdImages, PlatBatch01)
table.insert(allColdImages, PlatGameAppInit)
appendBundle(allColdImages, PlatBatch02)
table.insert(allColdImages, PlatL3Decoders)
table.insert(allColdImages, PlatGameAppRun)
appendBundle(allColdImages, PlatBatch03)
table.insert(allColdImages, PlatL4Window)
appendBundle(allColdImages, PlatBatch04)
table.insert(allColdImages, PlatL5AudioInput)
appendBundle(allColdImages, PlatBatch05)
table.insert(allColdImages, PlatL6GameloopNet)
appendBundle(allColdImages, PlatBatch06)
table.insert(allColdImages, PlatS45LiveAssets)
appendBundle(allColdImages, PlatBatch07)
table.insert(allColdImages, PlatS46OllvmLevel)
table.insert(allColdImages, PlatS47LongjmpWorld)
table.insert(allColdImages, PlatS48MultiRealm)
table.insert(allColdImages, PlatS49AnimUiStartup)
table.insert(allColdImages, PlatS50WaterSimSlugSkin)

local function prepareTier1Core(cpu: AArch64Cpu.CpuState)
	AArch64Cpu.ensureNothrowMounted(cpu)
	CoreV4.mountElfPages(cpu)
	CoreV7.mountElfPages(cpu)
	CoreV10.mountElfPages(cpu)
	CoreV10Str.mountElfPages(cpu)
	CoreS42.mountElfPages(cpu)
	CoreS43.mountElfPages(cpu)
	CoreS45.mountElfPages(cpu)
	CoreS46.mountElfPages(cpu)
	CoreS47.mountElfPages(cpu)
	CoreS48.mountElfPages(cpu)
	CoreS49.mountElfPages(cpu)
	CoreS51.mountElfPages(cpu)
	CoreS52.mountElfPages(cpu)
	CoreS53.mountElfPages(cpu)
	CoreS55.mountElfPages(cpu)
	CoreV4.registerFunctions(cpu)
	CoreV7.registerFunctions(cpu)
	CoreV8.registerFunctions(cpu)
	CoreV10.registerFunctions(cpu)
	CoreV10Str.registerFunctions(cpu)
	CoreS42.registerAll(cpu)
	CoreS43.registerAll(cpu)
	CoreS45.registerAll(cpu)
	CoreS46.registerAll(cpu)
	CoreS47.registerAll(cpu)
	CoreS48.registerAll(cpu)
	CoreS49.registerAll(cpu)
	CoreS51.registerAll(cpu)
	CoreS52.registerAll(cpu)
	CoreS53.registerAll(cpu)
	CoreS55.registerAll(cpu)
	LibmBionic.ensureMounted(cpu)
end

-- Helper: restore one SKYCKPT1 segment directly onto (cpu, plat) and return (entryRva, expectTrap, nextCursor)
local function readLenStr16(buf: buffer, cur: number): (string, number)
	local n = buffer.readu16(buf, cur)
	cur += 2
	local s = if n > 0 then buffer.readstring(buf, cur, n) else ""
	return s, cur + n
end

local function restoreCheckpointSegment(
	buf: buffer,
	cur: number,
	cpu: AArch64Cpu.CpuState,
	plat: PlatformBridge.PlatformState
): (number, number, number)
	local entryRva = buffer.readu32(buf, cur); cur += 4
	local _expectedLr = buffer.readu32(buf, cur); cur += 4
	local expectTrap = buffer.readu32(buf, cur); cur += 4

	-- X0..X30
	local xLo, xHi = cpu.xLo, cpu.xHi
	for i = 1, 31 do
		xLo[i] = buffer.readu32(buf, cur)
		xHi[i] = buffer.readu32(buf, cur + 4)
		cur += 8
	end
	cpu.spLo = buffer.readu32(buf, cur); cpu.spHi = buffer.readu32(buf, cur + 4); cur += 8
	cpu.tpidrEl0Lo = buffer.readu32(buf, cur); cpu.tpidrEl0Hi = buffer.readu32(buf, cur + 4); cur += 8
	local nzcv = buffer.readu32(buf, cur); cur += 4
	cpu.n = bit32.btest(nzcv, 0x80000000)
	cpu.z = bit32.btest(nzcv, 0x40000000)
	cpu.c = bit32.btest(nzcv, 0x20000000)
	cpu.v = bit32.btest(nzcv, 0x10000000)

	local q0, q1, q2, q3 = cpu.q0, cpu.q1, cpu.q2, cpu.q3
	for i = 1, 32 do
		q0[i] = buffer.readu32(buf, cur)
		q1[i] = buffer.readu32(buf, cur + 4)
		q2[i] = buffer.readu32(buf, cur + 8)
		q3[i] = buffer.readu32(buf, cur + 12)
		cur += 16
	end

	-- Bridge scalars
	plat.clockEnv.monoNsLo = buffer.readu32(buf, cur); cur += 4
	plat.clockEnv.monoNsHi = buffer.readu32(buf, cur); cur += 4
	plat.clockEnv.longjmpCount = buffer.readu32(buf, cur); cur += 4
	local jni = plat.jni :: PlatformBridge.JniState
	jni.nextHandleOffset = buffer.readu32(buf, cur); cur += 4
	jni.nextStrOffset = buffer.readu32(buf, cur); cur += 4

	-- Heap free-list + liveBlocks
	local heap = cpu.heap :: AArch64Cpu.DeterministicHeap
	local freeCnt = buffer.readu32(buf, cur); cur += 4
	local freeStarts: { number } = table.create(freeCnt)
	local freeSizes: { number } = table.create(freeCnt)
	for i = 1, freeCnt do
		freeStarts[i] = buffer.readu32(buf, cur)
		freeSizes[i] = buffer.readu32(buf, cur + 4)
		cur += 8
	end
	heap.freeStarts = freeStarts
	heap.freeSizes = freeSizes

	local liveCnt = buffer.readu32(buf, cur); cur += 4
	local liveBlocks: { [number]: { reqSize: number, blockSize: number } } = {}
	for _ = 1, liveCnt do
		local addr = buffer.readu32(buf, cur)
		local rsz = buffer.readu32(buf, cur + 4)
		local bsz = buffer.readu32(buf, cur + 8)
		cur += 12
		liveBlocks[addr] = { reqSize = rsz, blockSize = bsz }
	end
	heap.liveBlocks = liveBlocks

	-- JNI tables
	table.clear(jni.classByHandle); table.clear(jni.classByName)
	local clsCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, clsCnt do
		local h = buffer.readu32(buf, cur); cur += 4
		local nm: string
		nm, cur = readLenStr16(buf, cur)
		jni.classByHandle[h] = nm
		jni.classByName[nm] = h
	end

	table.clear(jni.methodByHandle)
	local methCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, methCnt do
		local h = buffer.readu32(buf, cur); cur += 4
		local cls: string; local nm: string; local sig: string
		cls, cur = readLenStr16(buf, cur)
		nm, cur = readLenStr16(buf, cur)
		sig, cur = readLenStr16(buf, cur)
		jni.methodByHandle[h] = { cls = cls, name = nm, sig = sig }
	end

	table.clear(jni.fieldByHandle)
	local fldCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, fldCnt do
		local h = buffer.readu32(buf, cur); cur += 4
		local cls: string; local nm: string; local sig: string
		cls, cur = readLenStr16(buf, cur)
		nm, cur = readLenStr16(buf, cur)
		sig, cur = readLenStr16(buf, cur)
		jni.fieldByHandle[h] = { cls = cls, name = nm, sig = sig }
	end

	table.clear(jni.stringByHandle); table.clear(jni.utfPtrByHandle)
	local strCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, strCnt do
		local h = buffer.readu32(buf, cur); cur += 4
		local uptr = buffer.readu32(buf, cur); cur += 4
		local s: string
		s, cur = readLenStr16(buf, cur)
		jni.stringByHandle[h] = s
		if uptr ~= 0 then jni.utfPtrByHandle[h] = uptr end
	end

	table.clear(jni.globalRefs)
	local grefCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, grefCnt do
		local h = buffer.readu32(buf, cur)
		local rc = buffer.readu32(buf, cur + 4)
		cur += 8
		jni.globalRefs[h] = rc
	end

	-- TLS slots
	for i = 1, #plat.sync.tlsKeys do
		local sl = plat.sync.tlsKeys[i]
		sl.allocated = false; sl.dtorLo = 0; sl.dtorHi = 0; sl.valLo = 0; sl.valHi = 0
	end
	local tlsCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, tlsCnt do
		local idx = buffer.readu32(buf, cur)
		local sl = plat.sync.tlsKeys[idx + 1]
		sl.allocated = true
		sl.dtorLo = buffer.readu32(buf, cur + 4)
		sl.dtorHi = buffer.readu32(buf, cur + 8)
		sl.valLo = buffer.readu32(buf, cur + 12)
		sl.valHi = buffer.readu32(buf, cur + 16)
		cur += 20
	end

	-- Mutex table
	table.clear(plat.sync.mutexTable)
	local mtxCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, mtxCnt do
		local addr = buffer.readu32(buf, cur)
		local mtype = buffer.readu8(buf, cur + 4)
		local locked = buffer.readu8(buf, cur + 5) ~= 0
		local destroyed = buffer.readu8(buf, cur + 6) ~= 0
		local ownerTid = buffer.readu32(buf, cur + 8)
		local recCnt = buffer.readu32(buf, cur + 12)
		cur += 16
		plat.sync.mutexTable[addr] = {
			mutexType = mtype,
			locked = locked,
			ownerTid = ownerTid,
			recursionCount = recCnt,
			destroyed = destroyed,
		}
	end

	-- Dirty 4 KiB RW pages
	local pageCnt = buffer.readu32(buf, cur); cur += 4
	local memBuf = cpu.memBuf
	local arenaBase = cpu.arenaBaseLo
	local memEnd = arenaBase + cpu.memSize
	local heapBuf = cpu.heapBuf
	local heapBase = cpu.heapBaseLo
	local heapEnd = heapBase + cpu.heapSize
	for _ = 1, pageCnt do
		local pg = buffer.readu32(buf, cur); cur += 4
		if pg >= arenaBase and pg + 4096 <= memEnd then
			buffer.copy(memBuf, pg - arenaBase, buf, cur, 4096)
		elseif heapBuf ~= nil and pg >= heapBase and pg + 4096 <= heapEnd then
			buffer.copy(heapBuf, pg - heapBase, buf, cur, 4096)
		else
			local pb = buffer.create(4096)
			buffer.copy(pb, 0, buf, cur, 4096)
			AArch64Cpu.mountElfSlice(cpu, pg, pb, false)
		end
		cur += 4096
	end

	-- Reset delta log ring cleanly
	table.clear(plat.clockEnv.logRing)
	plat.clockEnv.logTotalCount = 0
	plat.clockEnv.logDigestFnv1a = 0x811C9DC5

	return entryRva, expectTrap, cur
end

-- ============================================================================
-- STAGE 0: Standalone-CI Empty-VFS Fail-Closed Proof (Always Runs)
-- ============================================================================
emitTag("STAGE0_S50_EMPTY_VFS_FAIL_CLOSED")
local hs0 = RobloxRenderAdapter.newHeadlessSink()
local host0 = SkyRuntimeHost.new({
	arenaBase = ARENA_BASE, arenaTotal = ARENA_TOTAL, spInit = SP_INIT,
	heapBase = HEAP_BASE_32M, heapSize = HEAP_SIZE_32M, vmStepBudget = 5000000,
	images = allColdImages, prepareCpu = prepareTier1Core, unprotectElfRwSpan = true,
	renderSink = hs0.sink,
	platformConfig = {
		realtimeEpochSec = 1700000000, monoNsLo = 1000, monoNsHi = 0, stepNs = 100,
		enableS47Unwind = true,
		androidConfig = { language = "en", country = "US", mcc = 310, mnc = 260, density = 420, sdkVersion = 34 },
		jniConfig = makeJniConfig(),
	},
})
local cpu0, plat0 = host0.cpu, host0.platform
local jni0 = plat0.jni :: PlatformBridge.JniState
assert(plat0.implementedPltBoundCount == 395 and plat0.failClosedPltBoundCount == 378)
assert(jni0.implementedSlotsCount == 22 and jni0.failClosedSlotsCount == 234)
emitU32(plat0.implementedPltBoundCount)
emitU32(plat0.failClosedPltBoundCount)
emitU32(jni0.implementedSlotsCount)
emitU32(jni0.failClosedSlotsCount)
emitU32(if host0.customGpuShadersAvailable then 1 else 0)
emitU32(if host0.customFmodDspAvailable then 1 else 0)

buffer.fill(host0.mem.buf, 0, 0, SCRATCH_SPAN)
local S0_PATH = ARENA_BASE + 0x1000
writeCStr(cpu0, S0_PATH, "Data/Shaders/Bin/WaterSimReset.android.cs.spv")
ErrnoDefs.setErrno(cpu0, 0)
local amPtr0, _ = AArch64Cpu.loadU64(cpu0, ErrnoDefs.ANATIVE_ACTIVITY_VA + 0x40)
AArch64Cpu.setX(cpu0, 0, amPtr0, 0); AArch64Cpu.setX(cpu0, 1, S0_PATH, 0); AArch64Cpu.setW(cpu0, 2, 2)
PlatformBridge.callSymbol(cpu0, plat0, "AAssetManager_open")
local aaRet0, _ = AArch64Cpu.getX(cpu0, 0)
assert(aaRet0 == 0)
AArch64Cpu.setX(cpu0, 0, S0_PATH, 0); AArch64Cpu.setW(cpu0, 1, 0)
PlatformBridge.callSymbol(cpu0, plat0, "open")
local openRet0 = AArch64Cpu.getW(cpu0, 0)
assert(openRet0 == 0xFFFFFFFF and ErrnoDefs.getErrno(cpu0) == 2)
emitU32(aaRet0); emitU32(openRet0); emitU32(ErrnoDefs.getErrno(cpu0))

local emptyVfs0: RobloxLevelSpawner.VfsProvider = {
	readFile = function(_p: string): buffer? return nil end,
	hasFile = function(_p: string): boolean return false end,
}
local emptySw0 = RobloxLevelSpawner.switchRealm("CandleSpace", emptyVfs0, hs0.sink, nil, nil)
assert((not emptySw0.ok) and emptySw0.status == "EMPTY_VFS_FAIL_CLOSED" and emptySw0.report.totalMeshParts == 0 and emptySw0.dummyGeometryCount == 0 and emptySw0.unbackedAudioPlayerCount == 0)
emitBytes(emptySw0.status)
emitU32(emptySw0.report.totalMeshParts)
emitU32(emptySw0.dummyGeometryCount)
emitU32(emptySw0.unbackedAudioPlayerCount)

local okBadSlug, errBadSlug = pcall(function() SlugFontRasterizer.parseSlugFont(buffer.create(0)) end)
assert((not okBadSlug) and string.find(tostring(errBadSlug), "ERR_SLUG_TRUNCATED", 1, true) ~= nil)
local okBadSkin, errBadSkin = pcall(function() MeshSkinningSolver.decodeSkinnedMeshV32(buffer.create(0)) end)
assert((not okBadSkin) and string.find(tostring(errBadSkin), "FAIL_CLOSED_TERBATAS_MESH", 1, true) ~= nil)
emitBytes("ERR_SLUG_TRUNCATED")
emitBytes("FAIL_CLOSED_TERBATAS_MESH")

-- Dynamic live-pack & verified SKYCKPT1 checkpoint sentinels (stay nil in `--standalone-ci` 3/3 mode!)
local __S50_ONSTART_LIVE_PACK_BUF: buffer? = nil
local __S50_ONSTART_CKPT_BUF: buffer? = nil
local livePackOpt: buffer? = __S50_ONSTART_LIVE_PACK_BUF
local ckptBufOpt: buffer? = __S50_ONSTART_CKPT_BUF
emitU32(if livePackOpt ~= nil and ckptBufOpt ~= nil then 1 else 0)

if livePackOpt ~= nil and ckptBufOpt ~= nil then
	local livePack: buffer = livePackOpt
	local ckptBuf: buffer = ckptBufOpt

	-- =========================================================================
	-- STAGE 1: Checkpointed Real-Binary `Game::OnStart` Continuation Past
	--          `WaterSimReset` (`call[4]` + `call[5]`, `<= 25M` Delta Insns!)
	-- =========================================================================
	emitTag("STAGE1_CHECKPOINTED_ONSTART_PAST_WATERSIMRESET")
	assert(buffer.readstring(ckptBuf, 0, 8) == "SKYCKPT1", "BAD_CKPT_MAGIC")
	local segCount = buffer.readu32(ckptBuf, 8)
	assert(segCount == 2, "EXPECTED_2_CKPT_SEGMENTS")

	local host1 = SkyRuntimeHost.new({
		arenaBase = ARENA_BASE, arenaTotal = ARENA_TOTAL, spInit = SP_INIT,
		heapBase = HEAP_BASE_800M, heapSize = HEAP_SIZE_800M, vmStepBudget = 25000000,
		images = allColdImages, prepareCpu = prepareTier1Core, unprotectElfRwSpan = true,
		skyVfsPack = livePack,
		platformConfig = {
			realtimeEpochSec = 1700000000, monoNsLo = 500000000, monoNsHi = 0, stepNs = 1000,
			logRingCap = 2048,
			enableS47Unwind = true,
			androidConfig = { language = "en", country = "US", mcc = 310, mnc = 260, density = 420, sdkVersion = 34 },
			jniConfig = makeJniConfig(),
		},
	})
	local cpu1, plat1 = host1.cpu, host1.platform
	local cur = 12

	-- Segment 0: call[4] (`Resizing Components` -> `WaterSimReset` x2 -> `Capped bloom` -> 4x `Observe<Image>`)
	local entry0, expectTrap0: number
	entry0, expectTrap0, cur = restoreCheckpointSegment(ckptBuf, cur, cpu1, plat1)
	assert(entry0 == 0x00E60F80 and expectTrap0 == 0)
	local ok0, err0 = pcall(function()
		UopVm.execute(host1.vm, cpu1, entry0, 25000000)
	end)
	assert(ok0, "Segment 0 (call[4] past WaterSimReset) trapped unexpectedly: " .. tostring(err0))
	assert(plat1.clockEnv.logTotalCount == 6, "Expected 6 logs in call[4]")
	emitTag("SEG0_CALL4_PAST_WATERSIMRESET")
	emitU32(1)
	emitU32(plat1.clockEnv.logTotalCount)
	emitU32(plat1.clockEnv.logDigestFnv1a)
	for i = 0, 3 do
		local rLo, rHi = AArch64Cpu.getX(cpu1, i)
		emitU32(rLo); emitU32(rHi)
	end
	emitU32(cpu1.spLo); emitU32(cpu1.spHi)
	for i = 1, #plat1.clockEnv.logRing do
		local ent = plat1.clockEnv.logRing[i]
		assert(string.find(ent.message, "No shader called WaterSimReset", 1, true) == nil, "WaterSimReset assert still hit!")
		emitU32(ent.priority)
		emitBytes(ent.message .. "\n")
	end

	-- Segment 1: call[5] (`0x01CA7CEC` -> `0x00D0AE8C` -> `0x00D16554` -> `FAIL_CLOSED_JNI_UNKNOWN_METHOD_ID`)
	local entry1, expectTrap1: number
	entry1, expectTrap1, cur = restoreCheckpointSegment(ckptBuf, cur, cpu1, plat1)
	assert(entry1 == 0x00E60F80 and expectTrap1 == 1)
	local ok1, err1 = pcall(function()
		UopVm.execute(host1.vm, cpu1, entry1, 25000000)
	end)
	assert(not ok1, "Segment 1 (call[5]) must fail closed on unknown JNI method ID!")
	local errStr1 = tostring(err1)
	assert(string.find(errStr1, "FAIL_CLOSED_JNI_UNKNOWN_METHOD_ID: 0x00000000", 1, true) ~= nil, "Unexpected trap: " .. errStr1)
	local lr1Lo, _ = AArch64Cpu.getX(cpu1, 30)
	emitTag("SEG1_CALL5_AUTH_JNI_BOUNDARY")
	emitU32(1)
	emitU32(lr1Lo)
	emitBytes("FAIL_CLOSED_JNI_UNKNOWN_METHOD_ID: 0x00000000\n")

	-- =========================================================================
	-- STAGE 2: Real `.slug` v7.0 + `FontDefs.lua` + Skinned `CharBird*.mesh` LBS
	-- =========================================================================
	emitTag("STAGE2_LIVE_SLUG_AND_SKINNED_MESH_BRINGUP")
	local vfs2 = Vfs.new()
	local summary2 = AssetVfsLoader.parseAndMountPack(vfs2, livePack)
	assert(summary2.entryCount >= 5)
	local function readLive(path: string): buffer
		local rec = vfs2.files[path]
		assert(rec ~= nil, "Missing live asset: " .. path)
		return rec.data
	end

	local fdBuf = readLive("Data/Resources/FontDefs.lua")
	local fontDefs = SlugFontRasterizer.parseFontDefsLua(buffer.readstring(fdBuf, 0, buffer.len(fdBuf)))
	assert(#fontDefs.entries == 17)
	emitU32(#fontDefs.entries)
	emitU32(fontDefs.digestFnv1a)

	local spParsed = SlugFontRasterizer.parseSlugFont(readLive("Data/Fonts/Bin/Special.slug"), "Special")
	local spA = SlugFontRasterizer.rasterizeGlyphAtlas(spParsed, { 0x2726, 0x0020 }, 24)
	assert(spA.glyphCount == 2 and spA.custom_gpu_shaders_available == false)
	emitU32(spParsed.glyphCount); emitU32(spA.width); emitU32(spA.height); emitU32(spA.glyphCount); emitU32(spA.atlasDigestFnv1a)

	local thParsed = SlugFontRasterizer.parseSlugFont(readLive("Data/Fonts/Bin/Thai.slug"), "Thai")
	local thA = SlugFontRasterizer.rasterizeGlyphAtlas(thParsed, { 0x53, 0x6B, 0x79, 0x35, 0x30, 0x0E01 }, 20)
	assert(thA.glyphCount == 6 and thA.custom_gpu_shaders_available == false)
	emitU32(thParsed.glyphCount); emitU32(thA.width); emitU32(thA.height); emitU32(thA.glyphCount); emitU32(thA.atlasDigestFnv1a)

	for _, meshPath in ipairs({ "Data/Meshes/Bin/CharBirdAnim.mesh", "Data/Meshes/Bin/CharBirdDawnAnim.mesh" }) do
		local sk = MeshSkinningSolver.decodeSkinnedMeshV32(readLive(meshPath))
		assert(sk.hasEmbeddedAnimClip and sk.vertexCount > 0 and sk.boneCount == 14)
		local r0 = MeshSkinningSolver.deformMeshLbsAtTime(sk, nil, 0.0, nil, nil)
		local r1 = MeshSkinningSolver.deformMeshLbsAtTime(sk, nil, 0.25, nil, nil)
		local r2 = MeshSkinningSolver.deformMeshLbsAtTime(sk, nil, 0.60, nil, nil)
		assert(r0.skinningDigestFnv1a ~= r1.skinningDigestFnv1a, "Multi-frame LBS must deform vertices over time!")
		emitU32(sk.vertexCount); emitU32(sk.boneCount); emitU32(sk.maxActiveJointIndex)
		emitU32(r0.skinningDigestFnv1a); emitU32(r1.skinningDigestFnv1a); emitU32(r2.skinningDigestFnv1a)
	end

	emitTag("S50_ONSTART_SLUG_SKIN_BRINGUP_DONE")
end

return buffer.fromstring(table.concat(outChunks))
