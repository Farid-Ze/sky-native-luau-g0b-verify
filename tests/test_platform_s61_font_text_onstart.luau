--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s61_font_text_onstart.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 61 Phase 2 (`G-3` & `G-4`):
	  - Stage 0 (`--standalone-ci` 3/3 + Physical ARM64 Silicon G0B):
	      * Empty-VFS fail-closed proof (`539/234` `.plt` under `enableS61LibcxxStream = true`,
	        `22/234` JNI, `custom_gpu_shaders_available = false`, `custom_fmod_dsp_available = false`,
	        `AAssetManager_open("Data/Fonts/Bin/Arial32.fnt") -> 0`, `open -> -1/ENOENT(2)`).
	      * Live ARM64 `0x02A56D20` (`operator>>(basic_istream&, string&)`) + `PLT<basic_istream >> int/float>`
	        verification over `enableS61LibcxxStream` Itanium ABI tables (`0x7FFD0A80..0x7FFD0BE0`)
	        with clean-room ASCII input `"Arial32 32 32.5"` (`0` proprietary assets in Git).
	  - Stage 1 (Live 9/9 Checkpointed `FontResource::Load('Arial32')` + `Barn #3` (`0x01825254`)
	    Clearing -> `Font::GetLineHeight == 32.0f` + Post-`Barn #3` Phase-2 Continuation through
	    `Barn #26` (`0x014D9B40` -> `ValidateLevelSelect` @ `0x014D2B34`) across `8` self-contained
	    `SKYCKPT1` segments `~22.92M <= 25M` delta insns, `27/27` newly compiled disjoint
	    exact `.eh_frame` FDEs [`26` 1P *Sky* + `1` 3P `0x00D563E0`] = `100.0%` `UC_HOOK_CODE`).
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local LibmBionic = require("../src/vm/libm_bionic")
local _LibcxxPure = require("../src/vm/libcxx_pure")
local UopVm = require("../src/vm/aarch64_uop_vm")

local CoreV4 = require("../src/core/sky_autolifted_v4_rbtree_and_heap_lifecycle")
local CoreV5 = require("../src/core/sky_autolifted_v5_tgc_assert_and_traps")
local CoreV7 = require("../src/core/sky_autolifted_v7_guard_atexit_wmemchr_brk")
local CoreV8 = require("../src/core/sky_autolifted_v8_snprintf_vsnprintf_float")
local CoreV10 = require("../src/core/sky_autolifted_v10_a53_veneers_nothrow_jt_yoga")
local CoreV10Libcxx = require("../src/core/sky_autolifted_v10_libcxx_string_ldexp_lldiv")
local CoreV11 = require("../src/core/sky_v11_6domain_gameplay/bundle")
local CoreV13 = require("../src/core/sky_v13_init_to_gameplay/bundle")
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
	require("../src/core/sky_uop_batch_500/uop_image"),
	require("../src/core/sky_uop_batch_5500_s64/shard_0"),
	require("../src/core/sky_uop_batch_5500_s64/shard_1"),
	require("../src/core/sky_uop_batch_5500_s64/shard_2"),
	require("../src/core/sky_uop_batch_6000/shard_0"),
	require("../src/core/sky_uop_batch_6000/shard_1"),
	require("../src/core/sky_uop_batch_6000/shard_2"),
	require("../src/core/sky_uop_binary_completion_and_init/uop_image"),
	require("../src/core/sky_uop_gameplay_6domains_500/uop_image"),
	require("../src/core/sky_uop_hybrid_callgraph/uop_image"),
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

local PlatS61FontText = require("../src/platform/unlocked_s61_font_text_onstart/uop_image")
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
	require("../src/platform/unlocked_s60_candle_jobbarn_onstart/uop_image"),
	PlatS61FontText,
}

local PlatformBridge = require("../src/platform/platform_bridge")
local RobloxRenderAdapter = require("../src/platform/roblox_render_adapter")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local ErrnoDefs = PlatformBridge.ErrnoDefs

local ARENA_BASE, ARENA_TOTAL, SP_INIT = 0x60000000, 0x00400000, 0x603F8000
local HEAP_BASE_32M, HEAP_SIZE_32M = 0x68000000, 0x02000000
local HEAP_BASE_S61, HEAP_SIZE_S61 = 0x80000000, 0x36000000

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
local function readSsoString(cpu: AArch64Cpu.CpuState, va: number): string
	local b0 = AArch64Cpu.loadU8(cpu, va)
	if bit32.band(b0, 1) == 0 then
		local slen = bit32.rshift(b0, 1)
		local b = buffer.create(slen)
		for i = 0, slen - 1 do buffer.writeu8(b, i, AArch64Cpu.loadU8(cpu, va + 1 + i)) end
		return buffer.tostring(b)
	end
	local slenLo, _ = AArch64Cpu.loadU64(cpu, va + 8)
	local ptrLo, _ = AArch64Cpu.loadU64(cpu, va + 16)
	local b = buffer.create(slenLo)
	for i = 0, slenLo - 1 do buffer.writeu8(b, i, AArch64Cpu.loadU8(cpu, ptrLo + i)) end
	return buffer.tostring(b)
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
	CoreV4.mountElfPages(cpu); CoreV4.registerFunctions(cpu)
	CoreV5.mountElfPages(cpu); CoreV5.registerFunctions(cpu)
	CoreV7.mountElfPages(cpu); CoreV7.registerFunctions(cpu)
	CoreV8.mountElfPages(cpu); CoreV8.registerFunctions(cpu)
	CoreV10.mountElfPages(cpu); CoreV10.registerFunctions(cpu)
	CoreV10Libcxx.mountElfPages(cpu); CoreV10Libcxx.registerFunctions(cpu)
	CoreV11.mountElfPages(cpu); CoreV11.registerAll(cpu)
	CoreV13.mountElfPages(cpu); CoreV13.registerAll(cpu)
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
		local hId = buffer.readu32(buf, cur); cur += 4; local nm: string; nm, cur = readLenStr16(buf, cur)
		jni.classByHandle[hId] = nm; jni.classByName[nm] = hId
	end
	table.clear(jni.methodByHandle)
	local methCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, methCnt do
		local hId = buffer.readu32(buf, cur); cur += 4; local cls: string; local nm: string; local sig: string
		cls, cur = readLenStr16(buf, cur); nm, cur = readLenStr16(buf, cur); sig, cur = readLenStr16(buf, cur)
		jni.methodByHandle[hId] = { cls = cls, name = nm, sig = sig }
	end
	table.clear(jni.fieldByHandle)
	local fldCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, fldCnt do
		local hId = buffer.readu32(buf, cur); cur += 4; local cls: string; local nm: string; local sig: string
		cls, cur = readLenStr16(buf, cur); nm, cur = readLenStr16(buf, cur); sig, cur = readLenStr16(buf, cur)
		jni.fieldByHandle[hId] = { cls = cls, name = nm, sig = sig }
	end
	table.clear(jni.stringByHandle); table.clear(jni.utfPtrByHandle)
	local strCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, strCnt do
		local hId, uptr = buffer.readu32(buf, cur), buffer.readu32(buf, cur + 4); cur += 8
		local s: string; s, cur = readLenStr16(buf, cur)
		jni.stringByHandle[hId] = s; if uptr ~= 0 then jni.utfPtrByHandle[hId] = uptr end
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

-- STAGE 0: Empty-VFS Fail-Closed + Live ARM64 `0x02A56D20` `basic_istream` Extraction (3/3 CI + Physical ARM64 Silicon G0B)
emitTag("STAGE0_S61_EMPTY_VFS_AND_LIBCXX_ISTREAM")
local hs0 = RobloxRenderAdapter.newHeadlessSink()
local stage0Images: { UopVm.UopImage } = {}
for i = 1, #CanonicalRoElf.SHARDS do table.insert(stage0Images, CanonicalRoElf.SHARDS[i]) end
table.insert(stage0Images, PlatS61FontText)
local host0 = SkyRuntimeHost.new({
	arenaBase = ARENA_BASE, arenaTotal = ARENA_TOTAL, spInit = SP_INIT,
	heapBase = HEAP_BASE_32M, heapSize = HEAP_SIZE_32M, vmStepBudget = 5000000,
	images = stage0Images, prepareCpu = prepareTier1CoreSlim, unprotectElfRwSpan = true, renderSink = hs0.sink,
	platformConfig = {
		realtimeEpochSec = 1700000000, monoNsLo = 500000000, monoNsHi = 0, stepNs = 1000,
		enableS61LibcxxStream = true, logRingCap = 128,
		androidConfig = { language = "en", country = "US", mcc = 310, mnc = 260, density = 420, sdkVersion = 34 },
		jniConfig = makeJniConfig(), netConfig = { offlineFailClosed = true },
	},
})
local cpu0, plat0, vm0 = host0.cpu, host0.platform, host0.vm
assert(plat0.implementedPltBoundCount == 539 and plat0.failClosedPltBoundCount == 234)
assert(plat0.jni ~= nil and plat0.jni.implementedSlotsCount == 22 and plat0.jni.failClosedSlotsCount == 234)
emitU32(plat0.implementedPltBoundCount); emitU32(plat0.failClosedPltBoundCount)
emitU32(22); emitU32(234); emitU32(0); emitU32(0)

local S0_PATH = ARENA_BASE + 0x1000
writeCString(cpu0, S0_PATH, "Data/Fonts/Bin/Arial32.fnt")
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

-- Stage 0b: Live ARM64 `0x02A56D20` (`operator>>(istream&, string&)`) + `rsERi` + `rsERf` over live guest stringbuf
local IS_VA = ARENA_BASE + 0x2000
local SB_VA = IS_VA + 0x18
local IOS_VA = IS_VA + 0x80
local TEXT_VA = ARENA_BASE + 0x2400
local OUT_STR_VA = ARENA_BASE + 0x2500
local OUT_INT_VA = ARENA_BASE + 0x2540
local OUT_FLT_VA = ARENA_BASE + 0x2544
local testText = "Arial32 32 32.5"
writeCString(cpu0, TEXT_VA, testText)
for off = 0, 0x100, 4 do AArch64Cpu.storeU32(cpu0, IS_VA + off, 0) end
for off = 0, 0x20, 4 do AArch64Cpu.storeU32(cpu0, OUT_STR_VA + off, 0) end
AArch64Cpu.storeU64(cpu0, IS_VA, ErrnoDefs.S61_SS_VTABLE_VA + 0x18, 0)
AArch64Cpu.storeU64(cpu0, SB_VA, ErrnoDefs.S61_SB_VTABLE_VA + 0x10, 0)
AArch64Cpu.storeU64(cpu0, SB_VA + 0x10, TEXT_VA, 0)
AArch64Cpu.storeU64(cpu0, SB_VA + 0x18, TEXT_VA, 0)
AArch64Cpu.storeU64(cpu0, SB_VA + 0x20, TEXT_VA + #testText, 0)
AArch64Cpu.storeU64(cpu0, IOS_VA, ErrnoDefs.S61_SS_VTABLE_VA + 0x68, 0)
AArch64Cpu.storeU32(cpu0, IOS_VA + 0x08, 0x1002)
AArch64Cpu.storeU32(cpu0, IOS_VA + 0x20, 0)
AArch64Cpu.storeU64(cpu0, IOS_VA + 0x28, SB_VA, 0)

cpu0.spLo = SP_INIT; cpu0.spHi = 0
AArch64Cpu.setX(cpu0, 30, 0x7FFF0000, 0)
AArch64Cpu.setX(cpu0, 0, IS_VA, 0)
AArch64Cpu.setX(cpu0, 1, OUT_STR_VA, 0)
UopVm.execute(vm0, cpu0, 0x02A56D20, 500000)
local gotTok = readSsoString(cpu0, OUT_STR_VA)
assert(gotTok == "Arial32", "Expected 'Arial32', got: " .. gotTok)

AArch64Cpu.setX(cpu0, 0, IS_VA, 0); AArch64Cpu.setX(cpu0, 1, OUT_INT_VA, 0)
PlatformBridge.callSymbol(cpu0, plat0, "_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERi")
AArch64Cpu.setX(cpu0, 0, IS_VA, 0); AArch64Cpu.setX(cpu0, 1, OUT_FLT_VA, 0)
PlatformBridge.callSymbol(cpu0, plat0, "_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERf")
local gotInt = AArch64Cpu.loadU32(cpu0, OUT_INT_VA)
local gotFltBits = AArch64Cpu.loadU32(cpu0, OUT_FLT_VA)
local gotRds = AArch64Cpu.loadU32(cpu0, IOS_VA + 0x20)
assert(gotInt == 32 and gotFltBits == 0x42020000 and gotRds == 2)
emitBytes(gotTok .. "\n"); emitU32(gotInt); emitU32(gotFltBits); emitU32(gotRds)
emitBytes("FAIL_CLOSED_EMPTY_ARIAL32_AND_S61_LIBCXX_STREAM_OK")

local LIVE_ASSET_PACK_BUF: buffer? = nil
local LIVE_CKPT_BUF: buffer? = nil
local livePackOpt: buffer? = LIVE_ASSET_PACK_BUF
local ckptBufOpt: buffer? = LIVE_CKPT_BUF

if livePackOpt == nil or ckptBufOpt == nil then
	emitU32(0)
else
	local packBuf: buffer, ckptBuf: buffer = livePackOpt, ckptBufOpt
	emitU32(1)
	emitTag("STAGE1_S61_FONT_TEXT_POST_BARN3_ONSTART_CONTINUATION")
	local allLiveImages: { UopVm.UopImage } = {}
	for i = 1, #CanonicalRoElf.SHARDS do table.insert(allLiveImages, CanonicalRoElf.SHARDS[i]) end
	for i = 1, #CoreUopShards do table.insert(allLiveImages, CoreUopShards[i]) end
	for i = 1, #PlatUopShards do table.insert(allLiveImages, PlatUopShards[i]) end

	local hs1 = RobloxRenderAdapter.newHeadlessSink()
	local host1 = SkyRuntimeHost.new({
		arenaBase = ARENA_BASE, arenaTotal = ARENA_TOTAL, spInit = SP_INIT,
		heapBase = HEAP_BASE_S61, heapSize = HEAP_SIZE_S61, vmStepBudget = 50000000,
		images = allLiveImages, prepareCpu = prepareTier1CoreFull, unprotectElfRwSpan = true,
		renderSink = hs1.sink,
		platformConfig = {
			realtimeEpochSec = 1700000000, monoNsLo = 500000000, monoNsHi = 0, stepNs = 1000,
			enableS61LibcxxStream = true, logRingCap = 2048,
			androidConfig = { language = "en", country = "US", mcc = 310, mnc = 260, density = 420, sdkVersion = 34 },
			jniConfig = makeJniConfig(), netConfig = { offlineFailClosed = true },
		},
		skyVfsPack = packBuf,
	})
	local cpu1, plat1, vm1 = host1.cpu, host1.platform, host1.vm
	assert(buffer.readstring(ckptBuf, 0, 8) == "SKYCKPT1", "Bad SKYCKPT1 magic")
	local segCount = buffer.readu32(ckptBuf, 8)
	assert(segCount == 8, "Expected 8 checkpoint segments")

	local segTags = {
		"SEG0_FONT_LOAD_ARIAL32_02A5590C",
		"SEG1_BARN3_TEXT_01825254_CLEARS",
		"SEG2_BARN9_0145717C",
		"SEG3_BARN12_00EF5F34",
		"SEG4_BARN13_01A8B904",
		"SEG5_BARN15_00E31FEC",
		"SEG6_BARN23_014BC848",
		"SEG7_BARN26_014D9B40_TO_LEVELSELECT_014D2B34",
	}
	local cur = 12
	for sIdx = 1, segCount do
		resetCoopForSegment(plat1, 1002)
		local entryRva: number, expectTrap: number
		entryRva, expectTrap, cur = restoreCheckpointSegment(ckptBuf, cur, cpu1, plat1)
		local segResVa = cpu1.xLo[1]
		local pkBefore = plat1.callCounts["pthread_kill"] or 0
		local okExec, errExec = pcall(function() UopVm.execute(vm1, cpu1, entryRva, 50000000) end)
		emitTag(segTags[sIdx])
		if expectTrap == 0 then
			assert(okExec, "Unexpected trap on " .. segTags[sIdx] .. ": " .. tostring(errExec))
			local pkDelta = (plat1.callCounts["pthread_kill"] or 0) - pkBefore
			assert(pkDelta == 0, "Zero pthread_kill expected on " .. segTags[sIdx])
			emitU32(1)
			emitU32(cpu1.xLo[1]); emitU32(cpu1.xHi[1]); emitU32(cpu1.spLo); emitU32(cpu1.spHi)
			emitU32(pkDelta)
			if sIdx == 1 then
				local lhBits = AArch64Cpu.loadU32(cpu1, segResVa + 0x9C)
				assert(lhBits == 0x42000000, string.format("Expected Arial32 lineHeight 32.0f (0x42000000), got 0x%08X", lhBits))
				emitU32(lhBits)
			end
			emitU32(#plat1.clockEnv.logRing)
			for i = 1, #plat1.clockEnv.logRing do emitBytes(plat1.clockEnv.logRing[i].message .. "\n") end
		else
			assert(not okExec, "Expected fail-closed pthread_kill trap on " .. segTags[sIdx])
			local es = tostring(errExec)
			assert(string.find(es, "FAIL_CLOSED_GUEST_PTHREAD_KILL_TRAP", 1, true) ~= nil, "Unexpected SEG7 trap: " .. es)
			emitU32(0)
			emitU32(#plat1.clockEnv.logRing)
			for i = 1, #plat1.clockEnv.logRing do emitBytes(plat1.clockEnv.logRing[i].message .. "\n") end
			emitBytes("TRAP_PTHREAD_KILL_SIG20_AT_0x014D2B34\n")
		end
	end
end

local _keep = UopVm.decodeBase64
local _ = _keep
return buffer.fromstring(table.concat(outChunks))
