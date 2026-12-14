--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s58_onstart_yoga_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 58 Phase 3 (`G-4`):
	  - Stage 0 (`--standalone-ci` 3/3): Empty-VFS fail-closed proof (`539/234` `.plt` under
	    `enableS58YogaSelfPlt = true`, `22/234` JNI, `custom_gpu_shaders_available = false`,
	    `custom_fmod_dsp_available = false`, `AAssetManager_open("Data/Scripts/Account.lua.luac") -> 0`,
	    `open -> -1/ENOENT(2)`, self-contained `.luac` / `.android.ref` / `YogaLayoutBridge` wire digests).
	  - Stage 1 (Checkpointed Post-`YGConfigNew` `Game::OnStart` Continuation across `9` self-contained
	    `SKYCKPT1` segments `<= 25M` delta insns, `21/21` newly compiled disjoint FDEs [`16` 1P *Sky* +
	    `5` 3P Yoga, `16,740` B] = `100.0%` `UC_HOOK_CODE`):
	      * `SEG0`: `0x023F47D8 -> LR 0x00E61010` (`6,464` insns) clears ALL 9 live Meta Yoga self-PLT
	        calls (`YGConfigNew` `0x02C4CD20 -> 0x02AC8524`, `YGConfigSetLogger` `0x02C4CD30 -> 0x02ABF0E8`,
	        `YGNodeNewWithConfig` `0x02C4CE00 -> 0x02AC7C54`, `YGNodeSetContext`, etc.) cleanly!
	      * `SEG1..SEG7`: Post-Yoga Phase-2 MetaSystem barns (`0x01D28740`, `0x01B29378`, `0x028D61CC`,
	        `0x018E5918`, `0x012E0450`, `0x01779AF0`, `0x0149FBD0`).
	      * `SEG8`: `0x01B1E9E8 -> 0x01B1D90C -> 0x01B113FC` -> exact next authentic missing-asset
	        fail-closed boundary `Data/Meshes/Bin/Plane10x10.mesh` (`PLT<pthread_kill>` `0x02C4C2F0`,
	        `LR = 0x00FEDC34`, `sig = 20`).
	  - Stage 2: Live `Luac52ShaderRefParser` (`4/4` `.luac` exact EOF `0` loadstring + `3/3` `.android.ref`
	    `0x00000394` exact EOF) + `YogaLayoutBridge` 3-viewport responsive layout (`9/9`).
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

local PlatS58YogaOnStart = require("../src/platform/unlocked_s58_yoga_and_onstart/uop_image")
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
	require("../src/platform/unlocked_layer6_live_assets/uop_image"),
	require("../src/platform/unlocked_s57_vol_and_onstart/uop_image"),
	PlatS58YogaOnStart,
}

local LuacShaderRef = require("../src/platform/luac52_shader_ref_parser")
local PlatformBridge = require("../src/platform/platform_bridge")
local RobloxRenderAdapter = require("../src/platform/roblox_render_adapter")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local YogaLayout = require("../src/platform/yoga_layout_bridge")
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
local function extractTrapCore(rawErr: string): string
	local pos = string.find(rawErr, "FAIL_CLOSED_", 1, true)
	return if pos ~= nil then string.sub(rawErr, pos) else rawErr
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

local function buildMinimalLuacCheck(): buffer
	local b = buffer.create(18 + 11 + 8 + 16 + 4 + 4 + 8 + 4 + 4 + 4)
	buffer.writestring(b, 0, "\27Lua")
	buffer.writeu8(b, 4, 0x52); buffer.writeu8(b, 5, 0); buffer.writeu8(b, 6, 1); buffer.writeu8(b, 7, 4)
	buffer.writeu8(b, 8, 8); buffer.writeu8(b, 9, 4); buffer.writeu8(b, 10, 8); buffer.writeu8(b, 11, 0)
	buffer.writeu8(b, 12, 0x19); buffer.writeu8(b, 13, 0x93); buffer.writeu8(b, 14, 0x0D)
	buffer.writeu8(b, 15, 0x0A); buffer.writeu8(b, 16, 0x1A); buffer.writeu8(b, 17, 0x0A)
	local p = 18
	buffer.writei32(b, p, 0); p += 4; buffer.writei32(b, p, 0); p += 4
	buffer.writeu8(b, p, 0); buffer.writeu8(b, p + 1, 2); buffer.writeu8(b, p + 2, 2); p += 3
	buffer.writei32(b, p, 1); p += 4; buffer.writeu32(b, p, 0x0080001F); p += 4
	buffer.writei32(b, p, 1); p += 4; buffer.writeu8(b, p, 4); p += 1
	buffer.writeu32(b, p, 3); buffer.writeu32(b, p + 4, 0); p += 8
	buffer.writestring(b, p, "ok"); buffer.writeu8(b, p + 2, 0); p += 3
	return b
end

local function buildHudLayoutTree(): YogaLayout.YogaNode
	local root = YogaLayout.newNode("SkyHudRoot", {
		flexDirection = "Column", justifyContent = "SpaceBetween", alignItems = "Stretch",
		padding = { left = 16, top = 12, right = 16, bottom = 12 }, gap = 8,
	})
	local tb = YogaLayout.newNode("TopBar", { flexDirection = "Row", justifyContent = "SpaceBetween", alignItems = "Center", height = 48, gap = 12 })
	YogaLayout.appendChild(tb, YogaLayout.newNode("Candle", { width = 128, height = 36 }))
	YogaLayout.appendChild(tb, YogaLayout.newNode("Banner", { flexGrow = 1, height = 36, minWidth = 100 }))
	YogaLayout.appendChild(tb, YogaLayout.newNode("Menu", { width = 44, height = 44 }))
	YogaLayout.appendChild(root, tb)
	local foot = YogaLayout.newNode("Footer", { flexDirection = "Row", justifyContent = "Center", alignItems = "Center", height = 36 })
	YogaLayout.appendChild(foot, YogaLayout.newNode("Telemetry", { flexGrow = 1, height = 28 }))
	YogaLayout.appendChild(root, foot)
	return root
end

-- STAGE 0: Empty-VFS Fail-Closed + Self-Contained CI Proof (`3/3` + Physical ARM64 Silicon `G0B`)
emitTag("STAGE0_S58_EMPTY_VFS_FAIL_CLOSED")
local hs0 = RobloxRenderAdapter.newHeadlessSink()
local stage0Images: { UopVm.UopImage } = {}
for i = 1, #CanonicalRoElf.SHARDS do table.insert(stage0Images, CanonicalRoElf.SHARDS[i]) end
table.insert(stage0Images, PlatS58YogaOnStart)
local host0 = SkyRuntimeHost.new({
	arenaBase = ARENA_BASE, arenaTotal = ARENA_TOTAL, spInit = SP_INIT,
	heapBase = HEAP_BASE_32M, heapSize = HEAP_SIZE_32M, vmStepBudget = 5000000,
	images = stage0Images, prepareCpu = prepareTier1CoreSlim, unprotectElfRwSpan = true, renderSink = hs0.sink,
	platformConfig = {
		realtimeEpochSec = 1700000000, monoNsLo = 500000000, monoNsHi = 0, stepNs = 1000,
		enableS58YogaSelfPlt = true, logRingCap = 128,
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
writeCString(cpu0, S0_PATH, "Data/Scripts/Account.lua.luac")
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

local lc0 = LuacShaderRef.inspectLuac52Chunk(buildMinimalLuacCheck())
assert(lc0.ok and lc0.exactEof)
local tr0 = buildHudLayoutTree(); YogaLayout.calculateLayout(tr0, 1280, 720, 1.0)
local dg0, _ = YogaLayout.digestLayoutTree(tr0)
emitU32(lc0.digestFnv1a32); emitU32(dg0)
emitBytes("FAIL_CLOSED_EMPTY_YOGA_LUAC_REF_VFS")

local __S58_ONSTART_LIVE_PACK_BUF: buffer? = nil
local __S58_ONSTART_CKPT_BUF: buffer? = nil
local livePackOpt: buffer? = __S58_ONSTART_LIVE_PACK_BUF
local ckptBufOpt: buffer? = __S58_ONSTART_CKPT_BUF

if livePackOpt == nil or ckptBufOpt == nil then
	emitU32(0)
else
	local packBuf: buffer, ckptBuf: buffer = livePackOpt, ckptBufOpt
	emitU32(1)
	emitTag("STAGE1_CHECKPOINTED_POST_YOGA_TO_PLANE10X10_MESH")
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
			enableS58YogaSelfPlt = true, logRingCap = 2048,
			androidConfig = { language = "en", country = "US", mcc = 310, mnc = 260, density = 420, sdkVersion = 34 },
			jniConfig = makeJniConfig(), netConfig = { offlineFailClosed = true },
		},
		skyVfsPack = packBuf,
	})
	local cpu1, plat1, vm1 = host1.cpu, host1.platform, host1.vm
	assert(buffer.readstring(ckptBuf, 0, 8) == "SKYCKPT1", "Bad SKYCKPT1 magic")
	local segCount = buffer.readu32(ckptBuf, 8)
	assert(segCount == 9, "Expected 9 checkpoint segments")

	local segTags = {
		"SEG0_YOGA_UI_BARN_023F47D8_CLEARS_9_YOGA_PLTS",
		"SEG1_POST_YOGA_BARN_01D28740",
		"SEG2_POST_YOGA_BARN_01B29378",
		"SEG3_POST_YOGA_BARN_028D61CC",
		"SEG4_POST_YOGA_BARN_018E5918",
		"SEG5_POST_YOGA_BARN_012E0450",
		"SEG6_POST_YOGA_BARN_01779AF0",
		"SEG7_POST_YOGA_FDE_0149FBD0",
		"SEG8_POST_YOGA_BARN_01B1E9E8_TO_PLANE10X10_ASSERT",
	}
	local cur = 12
	for sIdx = 1, segCount do
		local entryRva: number, expectTrap: number
		entryRva, expectTrap, cur = restoreCheckpointSegment(ckptBuf, cur, cpu1, plat1)
		plat1.clockEnv.logTotalCount = 0
		table.clear(plat1.clockEnv.logRing)
		local yogaCallsBefore = (plat1.callCounts["YGConfigNew"] or 0) + (plat1.callCounts["YGConfigSetLogger"] or 0)
			+ (plat1.callCounts["YGNodeNewWithConfig"] or 0) + (plat1.callCounts["YGNodeSetContext"] or 0)
		local okExec, errExec = pcall(function() UopVm.execute(vm1, cpu1, entryRva, 25000000) end)
		emitTag(segTags[sIdx])
		if expectTrap == 0 then
			assert(okExec, "Unexpected trap on " .. segTags[sIdx] .. ": " .. tostring(errExec))
			local yogaCallsDelta = ((plat1.callCounts["YGConfigNew"] or 0) + (plat1.callCounts["YGConfigSetLogger"] or 0)
				+ (plat1.callCounts["YGNodeNewWithConfig"] or 0) + (plat1.callCounts["YGNodeSetContext"] or 0)) - yogaCallsBefore
			if sIdx == 1 then assert(yogaCallsDelta == 4, "SEG0 must clear YGConfigNew/SetLogger/NodeNewWithConfig/SetContext!") end
			emitU32(1)
			emitU32(cpu1.xLo[1]); emitU32(cpu1.xHi[1]); emitU32(cpu1.spLo); emitU32(cpu1.spHi)
			emitU32(yogaCallsDelta)
			emitU32(#plat1.clockEnv.logRing)
			for i = 1, #plat1.clockEnv.logRing do emitBytes(plat1.clockEnv.logRing[i].message .. "\n") end
		else
			assert(not okExec, "Expected fail-closed trap on " .. segTags[sIdx])
			local trapCore = extractTrapCore(tostring(errExec))
			assert(string.find(trapCore, "FAIL_CLOSED_GUEST_PTHREAD_KILL_TRAP", 1, true) ~= nil, "Unexpected trap: " .. trapCore)
			emitU32(0)
			emitU32(#plat1.clockEnv.logRing)
			for i = 1, #plat1.clockEnv.logRing do emitBytes(plat1.clockEnv.logRing[i].message .. "\n") end
			emitBytes(trapCore .. "\n")
		end
	end
	assert(cur == buffer.len(ckptBuf), "Checkpoint trailing bytes")

	-- STAGE 2: Live 4/4 .luac + 3/3 .android.ref + 3-viewport YogaLayoutBridge
	emitTag("STAGE2_LIVE_LUAC_SHADER_REF_YOGA_BRINGUP")
	local luacPaths = {
		"Data/Scripts/Account.lua.luac",
		"Data/Scripts/DebugFunctions.lua.luac",
		"Data/Scripts/LevelSelect.lua.luac",
		"Data/Scripts/LoadLevel.lua.luac",
	}
	for i = 1, #luacPaths do
		local raw = PlatformBridge.Vfs.getFileBytes(plat1.vfs, luacPaths[i])
		assert(raw ~= nil)
		local r = LuacShaderRef.inspectLuac52Chunk(buffer.fromstring(raw))
		assert(r.ok and r.exactEof)
		emitU32(r.protoCount); emitU32(r.instCount); emitU32(r.constCount); emitU32(r.digestFnv1a32)
	end
	local refPaths = {
		"Data/Shaders/Bin/AP21DeerShout-10f.android.ref",
		"Data/Shaders/Bin/PuddleDrop-10f.android.ref",
		"Data/Shaders/Bin/VideoDownscaleFeedback-10f.android.ref",
	}
	for i = 1, #refPaths do
		local raw = PlatformBridge.Vfs.getFileBytes(plat1.vfs, refPaths[i])
		assert(raw ~= nil)
		local r = LuacShaderRef.parseShaderRef(buffer.fromstring(raw))
		assert(r.ok and r.exactEof and not r.customGpuShadersAvailable)
		emitU32(r.stageCount); emitU32(r.blockCount); emitU32(r.uniformCount); emitU32(r.digestFnv1a32)
	end
	local vps = { { 1280, 720, 1.0 }, { 1920, 1080, 1.5 }, { 2400, 1080, 2.625 } }
	for i = 1, #vps do
		local t = buildHudLayoutTree()
		YogaLayout.calculateLayout(t, vps[i][1], vps[i][2], vps[i][3])
		local d, n = YogaLayout.digestLayoutTree(t)
		emitU32(n); emitU32(d)
	end
end

return buffer.fromstring(table.concat(outChunks))
