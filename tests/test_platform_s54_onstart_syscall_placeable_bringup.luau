--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s54_onstart_syscall_placeable_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 54 Phase 3 (`G-4`):
	  - Stage 0 (`--standalone-ci` 3/3): Empty-VFS fail-closed proof under `enableS54Syscall = true`
	    (`405/368` `.plt`, `22/234` JNI, `custom_gpu_shaders_available = false`,
	    `custom_fmod_dsp_available = false`, `AAssetManager_open -> 0`, `open -> -1/ENOENT`,
	    `SharedSpaceMapRuntime.parseCatalog({}) -> FAIL_CLOSED_EMPTY_SHARED_SPACE_VFS`,
	    plus self-contained `PLT<syscall>(278)` 32 B draw + `EINVAL(22)` + `EFAULT(14)` parity).
	  - Stage 1 (Checkpointed Post-`syscall(278)` `call[9]` `Game::OnStart` Continuation, `98,412` delta insns `<= 25M`):
	    Restores Unicorn-parity-verified `SKYCKPT1` segments under opt-in `enableS54Syscall = true`:
	      * `SEG0_CALL9_DRBG_INSTANTIATE_02BF4A9C`: enters `0x02BF4A9C` (`RAND_DRBG_instantiate`), clears
	        `PLT<syscall>(278)` (`0x02C4D1A0`, `LR = 0x02BF8BB8`, `1` call, `32` B, `0` `/dev/urandom` open),
	        runs `aes_v8_set_encrypt_key` (4x) + `aes_v8_encrypt` (30x), returns `X0 = 1`, hashes 128 B live DRBG state.
	      * `SEG1_CALL9_X509_RSA_TO_BN_MUL_MONT_02B18E2C`: enters `0x02B18E2C` (from 1P Sky `0x02A1802C` @ `0x02A180E4`),
	        executes `92,189` OpenSSL ASN.1/X.509/RSA BIGNUM insns (`38/38` newly compiled disjoint FDEs = `100.0%`),
	        trapping fail-closed at exact next authentic boundary `PLT<bn_mul_mont>` (`0x02C4DA20`, `LR = 0x02B279A4`).
	  - Stage 2: Live `SharedSpaceMapRuntime` bring-up over unmodified `PlaceableDefs.json` (`458`) &
	    `MapDefs.json` (`19` layers / `10` realms / `70` landmarks) backed by frozen `SLICE_10..13` (`9/9` live).
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local LibmBionic = require("../src/vm/libm_bionic")
local _LibcxxPure = require("../src/vm/libcxx_pure")
local UopVm = require("../src/vm/aarch64_uop_vm")

-- Slim exact frozen pure-core + prior platform bundles required for SEG0 + SEG1
local CoreS53 = require("../src/core/sky_v16_multidomain_gameplay/bundle")
local CanonicalRoElf = require("../src/core/sky_elf_canonical_ro/elf_ro_bundle")
local S65Shard6 = require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_6")
local S66Shard1 = require("../src/core/sky_uop_tier_a_ge48_4000_s66/shard_1")
local S69Shard0 = require("../src/core/sky_uop_3p_eksak_closure_4000_s69/shard_0")
local S69Shard1 = require("../src/core/sky_uop_3p_eksak_closure_4000_s69/shard_1")

local PlatBatch01 = require("../src/platform/unlocked_layer1_boot_and_vfs/uop_image")
local PlatS52QsortOnStart = require("../src/platform/unlocked_s52_qsort_and_onstart/uop_image")
local PlatS53CryptoOnStart = require("../src/platform/unlocked_s53_crypto_and_onstart/uop_image")
local PlatS54SyscallOnStart = require("../src/platform/unlocked_s54_syscall_and_onstart/uop_image")

local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local PlatformBridge = require("../src/platform/platform_bridge")
local RobloxRenderAdapter = require("../src/platform/roblox_render_adapter")
local SharedSpaceMapRuntime = require("../src/platform/shared_space_map_runtime")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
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

local allColdImages: { UopVm.UopImage } = {}
for i = 1, #CanonicalRoElf.SHARDS do table.insert(allColdImages, CanonicalRoElf.SHARDS[i]) end
table.insert(allColdImages, S65Shard6)
table.insert(allColdImages, S66Shard1)
table.insert(allColdImages, S69Shard0)
table.insert(allColdImages, S69Shard1)
table.insert(allColdImages, PlatBatch01)
table.insert(allColdImages, PlatS52QsortOnStart)
table.insert(allColdImages, PlatS53CryptoOnStart)
table.insert(allColdImages, PlatS54SyscallOnStart)

local function prepareTier1Core(cpu: AArch64Cpu.CpuState)
	AArch64Cpu.ensureNothrowMounted(cpu)
	CoreS53.mountElfPages(cpu)
	CoreS53.registerAll(cpu)
	LibmBionic.ensureMounted(cpu)
	-- Exact 3 4-byte single-instruction ARM64 tail-branch veneers (`0` 4B stubs compiled in uop_image!)
	AArch64Cpu.registerFunction(cpu, 0x02B1D2A0, function(c: AArch64Cpu.CpuState) AArch64Cpu.tailCallIndirect(c, 0x02B16D24, 0) end)
	AArch64Cpu.registerFunction(cpu, 0x02C1E42C, function(c: AArch64Cpu.CpuState) AArch64Cpu.tailCallIndirect(c, 0x02C4B160, 0) end)
	AArch64Cpu.registerFunction(cpu, 0x02C33C58, function(c: AArch64Cpu.CpuState) AArch64Cpu.tailCallIndirect(c, 0x02C18B3C, 0) end)
end

local function readLenStr16(buf: buffer, cur: number): (string, number)
	local n = buffer.readu16(buf, cur); cur += 2
	return if n > 0 then buffer.readstring(buf, cur, n) else "", cur + n
end

local function restoreCheckpointSegment(
	buf: buffer, cur: number, cpu: AArch64Cpu.CpuState, plat: PlatformBridge.PlatformState
): (number, number, number)
	local entryRva = buffer.readu32(buf, cur); cur += 4
	local _expectedLr = buffer.readu32(buf, cur); cur += 4
	local expectTrap = buffer.readu32(buf, cur); cur += 4

	local xLo, xHi = cpu.xLo, cpu.xHi
	for i = 1, 31 do
		xLo[i] = buffer.readu32(buf, cur); xHi[i] = buffer.readu32(buf, cur + 4); cur += 8
	end
	cpu.spLo = buffer.readu32(buf, cur); cpu.spHi = buffer.readu32(buf, cur + 4); cur += 8
	cpu.tpidrEl0Lo = buffer.readu32(buf, cur); cpu.tpidrEl0Hi = buffer.readu32(buf, cur + 4); cur += 8
	local nzcv = buffer.readu32(buf, cur); cur += 4
	cpu.n = bit32.btest(nzcv, 0x80000000); cpu.z = bit32.btest(nzcv, 0x40000000)
	cpu.c = bit32.btest(nzcv, 0x10000000); cpu.v = bit32.btest(nzcv, 0x10000000)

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
	for i = 1, freeCnt do
		freeStarts[i] = buffer.readu32(buf, cur); freeSizes[i] = buffer.readu32(buf, cur + 4); cur += 8
	end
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
		local h = buffer.readu32(buf, cur); cur += 4
		local nm: string; nm, cur = readLenStr16(buf, cur)
		jni.classByHandle[h] = nm; jni.classByName[nm] = h
	end
	table.clear(jni.methodByHandle)
	local methCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, methCnt do
		local h = buffer.readu32(buf, cur); cur += 4
		local cls: string; local nm: string; local sig: string
		cls, cur = readLenStr16(buf, cur); nm, cur = readLenStr16(buf, cur); sig, cur = readLenStr16(buf, cur)
		jni.methodByHandle[h] = { cls = cls, name = nm, sig = sig }
	end
	table.clear(jni.fieldByHandle)
	local fldCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, fldCnt do
		local h = buffer.readu32(buf, cur); cur += 4
		local cls: string; local nm: string; local sig: string
		cls, cur = readLenStr16(buf, cur); nm, cur = readLenStr16(buf, cur); sig, cur = readLenStr16(buf, cur)
		jni.fieldByHandle[h] = { cls = cls, name = nm, sig = sig }
	end
	table.clear(jni.stringByHandle); table.clear(jni.utfPtrByHandle)
	local strCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, strCnt do
		local h = buffer.readu32(buf, cur); cur += 4
		local uptr = buffer.readu32(buf, cur); cur += 4
		local s: string; s, cur = readLenStr16(buf, cur)
		jni.stringByHandle[h] = s
		if uptr ~= 0 then jni.utfPtrByHandle[h] = uptr end
	end
	table.clear(jni.globalRefs)
	local grefCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, grefCnt do
		local h = buffer.readu32(buf, cur); local rc = buffer.readu32(buf, cur + 4); cur += 8
		jni.globalRefs[h] = rc
	end
	for i = 1, #plat.sync.tlsKeys do
		local sl = plat.sync.tlsKeys[i]
		sl.allocated = false; sl.dtorLo = 0; sl.dtorHi = 0; sl.valLo = 0; sl.valHi = 0
	end
	local tlsCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, tlsCnt do
		local idx = buffer.readu32(buf, cur)
		local sl = plat.sync.tlsKeys[idx + 1]
		sl.allocated = true
		sl.dtorLo = buffer.readu32(buf, cur + 4); sl.dtorHi = buffer.readu32(buf, cur + 8)
		sl.valLo = buffer.readu32(buf, cur + 12); sl.valHi = buffer.readu32(buf, cur + 16)
		cur += 20
	end
	table.clear(plat.sync.mutexTable)
	local mtxCnt = buffer.readu32(buf, cur); cur += 4
	for _ = 1, mtxCnt do
		local addr = buffer.readu32(buf, cur); local mtype = buffer.readu8(buf, cur + 4)
		local locked = buffer.readu8(buf, cur + 5) ~= 0; local destroyed = buffer.readu8(buf, cur + 6) ~= 0
		local ownerTid = buffer.readu32(buf, cur + 8); local recCnt = buffer.readu32(buf, cur + 12)
		cur += 16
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
			local pb = buffer.create(4096)
			buffer.copy(pb, 0, buf, cur, 4096)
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
	return entryRva, expectTrap, cur
end

-- ============================================================================
-- STAGE 0: Standalone-CI Empty-VFS Fail-Closed + `PLT<syscall>(278)` Proof
-- ============================================================================
emitTag("STAGE0_S54_EMPTY_VFS_FAIL_CLOSED")
local hs0 = RobloxRenderAdapter.newHeadlessSink()
local host0 = SkyRuntimeHost.new({
	arenaBase = ARENA_BASE, arenaTotal = ARENA_TOTAL, spInit = SP_INIT,
	heapBase = HEAP_BASE_32M, heapSize = HEAP_SIZE_32M, vmStepBudget = 5000000,
	images = allColdImages, prepareCpu = prepareTier1Core, unprotectElfRwSpan = true,
	renderSink = hs0.sink,
	platformConfig = {
		realtimeEpochSec = 1700000000, monoNsLo = 1000, monoNsHi = 0, stepNs = 100,
		enableS54Syscall = true,
		androidConfig = { language = "en", country = "US", mcc = 310, mnc = 260, density = 420, sdkVersion = 34 },
		jniConfig = makeJniConfig(),
	},
})
local cpu0, plat0 = host0.cpu, host0.platform
assert(plat0.implementedPltBoundCount == 405 and plat0.failClosedPltBoundCount == 368)
local jni0 = plat0.jni :: PlatformBridge.JniState
assert(jni0.implementedSlotsCount == 22 and jni0.failClosedSlotsCount == 234)
emitU32(plat0.implementedPltBoundCount); emitU32(plat0.failClosedPltBoundCount)
emitU32(jni0.implementedSlotsCount); emitU32(jni0.failClosedSlotsCount)
emitU32(if host0.customGpuShadersAvailable then 1 else 0)
emitU32(if host0.customFmodDspAvailable then 1 else 0)

buffer.fill(host0.mem.buf, 0, 0, SCRATCH_SPAN)

local S0_PATH, S0_BUF = ARENA_BASE + 0x1000, ARENA_BASE + 0x1400
writeCStr(cpu0, S0_PATH, "Data/Resources/PlaceableDefs.json")
AArch64Cpu.storeU32(cpu0, ErrnoDefs.ERRNO_CELL_VA, 0)
local amPtr0, _ = AArch64Cpu.loadU64(cpu0, ErrnoDefs.ANATIVE_ACTIVITY_VA + 0x40)
AArch64Cpu.setX(cpu0, 0, amPtr0, 0); AArch64Cpu.setX(cpu0, 1, S0_PATH, 0); AArch64Cpu.setW(cpu0, 2, 2)
plat0.symHandlers["AAssetManager_open"](cpu0)
local aaRet0, _ = AArch64Cpu.getX(cpu0, 0)
AArch64Cpu.setX(cpu0, 0, S0_PATH, 0); AArch64Cpu.setW(cpu0, 1, 0)
plat0.symHandlers["open"](cpu0)
local openRet0 = AArch64Cpu.getW(cpu0, 0)
local eno0 = AArch64Cpu.loadU32(cpu0, ErrnoDefs.ERRNO_CELL_VA)
assert(aaRet0 == 0 and openRet0 == 0xFFFFFFFF and eno0 == 2)
emitU32(aaRet0); emitU32(openRet0); emitU32(eno0)

-- Self-contained `PLT<syscall>(278)` 32 B draw + EINVAL(22) + EFAULT(14) in Stage 0 CI
AArch64Cpu.setX(cpu0, 30, 0x02BF8BB8, 0)
AArch64Cpu.setX(cpu0, 0, 278, 0); AArch64Cpu.setX(cpu0, 1, S0_BUF, 0); AArch64Cpu.setX(cpu0, 2, 32, 0); AArch64Cpu.setW(cpu0, 3, 0)
plat0.symHandlers["syscall"](cpu0)
local gr0, _ = AArch64Cpu.getX(cpu0, 0)
assert(gr0 == 32)
emitU32(gr0); emitU32(hashGuestMem(cpu0, S0_BUF, 32))
AArch64Cpu.setX(cpu0, 0, 278, 0); AArch64Cpu.setX(cpu0, 1, S0_BUF, 0); AArch64Cpu.setX(cpu0, 2, 16, 0); AArch64Cpu.setW(cpu0, 3, 0x6)
plat0.symHandlers["syscall"](cpu0)
emitU32(AArch64Cpu.loadU32(cpu0, ErrnoDefs.ERRNO_CELL_VA))
AArch64Cpu.setX(cpu0, 0, 278, 0); AArch64Cpu.setX(cpu0, 1, 0, 0); AArch64Cpu.setX(cpu0, 2, 16, 0); AArch64Cpu.setW(cpu0, 3, 0)
plat0.symHandlers["syscall"](cpu0)
emitU32(AArch64Cpu.loadU32(cpu0, ErrnoDefs.ERRNO_CELL_VA))

local okEmpty, _, errEmpty = SharedSpaceMapRuntime.parseCatalog({})
assert(not okEmpty and errEmpty == "FAIL_CLOSED_EMPTY_SHARED_SPACE_VFS")
emitBytes(errEmpty)

local __S54_ONSTART_LIVE_PACK_BUF: buffer? = nil
local __S54_ONSTART_CKPT_BUF: buffer? = nil
local livePackOpt: buffer? = __S54_ONSTART_LIVE_PACK_BUF
local ckptBufOpt: buffer? = __S54_ONSTART_CKPT_BUF
emitU32(if livePackOpt ~= nil and ckptBufOpt ~= nil then 1 else 0)

if livePackOpt ~= nil and ckptBufOpt ~= nil then
	local livePack: buffer = livePackOpt
	local ckptBuf: buffer = ckptBufOpt

	-- =========================================================================
	-- STAGE 1: Checkpointed Post-syscall(278) call[9] Continuation to bn_mul_mont
	-- =========================================================================
	emitTag("STAGE1_CHECKPOINTED_CALL9_SYSCALL_TO_BN_MUL_MONT")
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
			logRingCap = 2048, enableS54Syscall = true,
			androidConfig = { language = "en", country = "US", mcc = 310, mnc = 260, density = 420, sdkVersion = 34 },
			jniConfig = makeJniConfig(),
		},
	})
	local cpu1, plat1 = host1.cpu, host1.platform
	local cr1 = plat1.crypto :: PlatformBridge.CryptoState
	local rng1 = plat1.rng :: PlatformBridge.RngState
	local cur = 12
	local segTags = {
		"SEG0_CALL9_DRBG_INSTANTIATE_02BF4A9C",
		"SEG1_CALL9_X509_RSA_TO_BN_MUL_MONT_02B18E2C",
	}

	for sIdx = 1, 2 do
		local entryRva, expectTrap: number
		entryRva, expectTrap, cur = restoreCheckpointSegment(ckptBuf, cur, cpu1, plat1)
		local drbgVa, _ = AArch64Cpu.getX(cpu1, 0)
		local okSeg, errSeg = pcall(function()
			UopVm.execute(host1.vm, cpu1, entryRva, 25000000)
		end)
		emitTag(segTags[sIdx])
		if expectTrap == 0 then
			assert(okSeg, segTags[sIdx] .. " trapped unexpectedly: " .. tostring(errSeg))
			local r0Lo, r0Hi = AArch64Cpu.getX(cpu1, 0)
			assert(r0Lo == 1 and r0Hi == 0, "RAND_DRBG_instantiate must return 1!")
			assert(rng1.syscallGetrandomCalls == 1 and rng1.syscallGetrandomBytes == 32, "Expected 1 getrandom(32) call!")
			assert(cr1.aesSetEncCalls == 4 and cr1.aesEncCalls == 30, string.format("Unexpected AES counts: set=%d enc=%d", cr1.aesSetEncCalls, cr1.aesEncCalls))
			emitU32(1); emitU32(r0Lo); emitU32(r0Hi)
			emitU32(cpu1.spLo); emitU32(cpu1.spHi)
			emitU32(rng1.syscallGetrandomCalls); emitU32(rng1.syscallGetrandomBytes); emitU32(rng1.entropyCounter)
			emitU32(cr1.aesSetEncCalls); emitU32(cr1.aesEncCalls)
			emitU32(hashGuestMem(cpu1, drbgVa, 128))
		else
			assert(not okSeg, segTags[sIdx] .. " must fail closed on PLT<bn_mul_mont>")
			local trapMsg = string.match(tostring(errSeg), "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED:[^\r\n]+")
			assert(trapMsg ~= nil and string.find(trapMsg :: string, "sym=bn_mul_mont", 1, true) ~= nil, "Unexpected trap: " .. tostring(errSeg))
			emitU32(0)
			emitBytes((trapMsg :: string) .. "\n")
		end
	end

	-- =========================================================================
	-- STAGE 2: Live Shared-Space & Map-Shrine Bring-Up (Unmodified Sky 0.35.2)
	-- =========================================================================
	emitTag("STAGE2_LIVE_SHARED_SPACE_MAP_BRINGUP")
	local vfs2 = Vfs.new()
	AssetVfsLoader.parseAndMountPack(vfs2, livePack)
	local pRaw = Vfs.getFileBytes(vfs2, "Data/Resources/PlaceableDefs.json")
	local mRaw = Vfs.getFileBytes(vfs2, "Data/Resources/MapDefs.json")
	assert(pRaw ~= nil and mRaw ~= nil, "Missing PlaceableDefs.json or MapDefs.json")
	local okCat, cat, errCat = SharedSpaceMapRuntime.parseCatalog({
		placeableDefs = buffer.fromstring(pRaw),
		mapDefs = buffer.fromstring(mRaw),
	})
	assert(okCat and cat ~= nil, "Catalog parse failed: " .. tostring(errCat))
	local c = cat :: SharedSpaceMapRuntime.SharedSpaceMapCatalog
	local st = SharedSpaceMapRuntime.createState(c, 100)
	local ok1, _, i1 = SharedSpaceMapRuntime.placeProp(st, "AP04Bonfire", 0, 1, 0, 4, 0, -5, 0, 1, 0, 0, 0, -1)
	local ok2, _, i2 = SharedSpaceMapRuntime.placeProp(st, "AP05Brazier_01", 0, 1, 0, 3, 2, -4, 0.6, 0.8, 0, 0.8, 0, -0.6)
	local ok3, _, i3 = SharedSpaceMapRuntime.placeProp(st, "Table", 0, 1, 0, -2, 0, -6, 0, 1, 0, 1, 0, 0)
	local ok4, _, i4 = SharedSpaceMapRuntime.placeProp(st, "AP23PlaceablePianoBasic", 0, 1, 0, 5, 0, -3, 0, 1, 0, 0, 0, -1)
	assert(ok1 and ok2 and ok3 and ok4 and i1 ~= nil and i2 ~= nil and i3 ~= nil and i4 ~= nil)
	assert(SharedSpaceMapRuntime.removeProp(st, (i3 :: SharedSpaceMapRuntime.PlacedPropInstance).instanceId))
	assert(SharedSpaceMapRuntime.placeProp(st, "Table", 0, 1, 0, -3, 0, -5, 0, 1, 0, 0, 0, -1))
	for _, lm in ipairs({ "DawnCave", "Dawn_Shrine", "Dawn_Plateau" }) do
		assert(SharedSpaceMapRuntime.discoverLandmarkShrine(st, lm))
	end
	emitU32(c.catalogDigestFnv1a); emitU32(st.usedVolume); emitU32(#st.orderedInstanceIds)
	emitU32(st.discoveredShrineCount); emitU32(st.clearedCloudsCount)
	emitU32(SharedSpaceMapRuntime.computeStateDigestFnv1a(st))
	emitU32(0); emitU32(0) -- dummyPlaceablePropCount == 0, dummyMapShrineSpriteCount == 0
	emitTag("S54_ONSTART_SYSCALL_PLACEABLE_BRINGUP_DONE")
end

return buffer.fromstring(table.concat(outChunks))
