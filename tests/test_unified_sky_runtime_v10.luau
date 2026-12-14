--!strict
--!native
--!optimize 2

--[[
	tests/test_unified_sky_runtime_v10.luau
	Unified Multi-Subsystem Hybrid Native Sky Engine Runtime v10 Integration Proof
	(101,308 Simultaneously Mounted Native Functions, uOp-VM v1.5 Zero-LuaNode Flat-Buffer Hash Tables,
	Superops 160..181, Fast B64_BUF + buffer.copy LZSS, Balanced Binary-Range Dispatch, O(N) Batch, & Canonical RO ELF):
	Mounts TWENTY-FOUR independently verified native ARM64 subsystems (10 Tier-1 AOT-Hot + 3 Canonical RO ELF
	shards + 41 Tier-2 Cold-uOp-VM code shards S56..S69 = 44 batch images) simultaneously into ONE shared
	`CpuState` + `LinearMemory` (2 MiB @ `0x60000000`) + `DeterministicHeap` + `UopVmState` (`CpuState.coldFallback`),
	asserting ZERO byte conflicts across EVERY shared ELF page overlap:
	  [Tier-1 AOT-Hot (v12..v17) — 10 Subsystems, 303 Native Functions]
	   1. Slice #44 (`sky_v12_qrcodegen`, 17 FDEs): Sky Friend-Invite QR matrix encoder
	   2. Slice #46 (`sky_v13_meshopt_codec`, 13 FDEs): `.init_array[798]` + 3D vertex/index codec
	   3. Slice #47 (`sky_v13_init_to_gameplay`, 35 FDEs): 1P Sky `.init_array` ctors + heap consumers
	   4. Slice #48 (`sky_v14_ik_skeleton_loco`, 27 FDEs): 1P Sky Heavy-NEON 3D flight/locomotion physics
	   5. Slice #50 (`sky_v15_mqtt_codec`, 34 FDEs): Eclipse Paho MQTT v3.1.1 wire packet codec
	   6. Slice #51 (`sky_v15_flight_voxel_physics`, 35 FDEs): 1P Sky Heavy-NEON 3D camera-distance sorter
	   7. Slice #52 (`sky_v16_richtext_markup`, 45 FDEs): Sky Native Rich-Text & OpenType Markup Engine
	   8. Slice #53 (`sky_v16_multidomain_gameplay`, 33 FDEs): 5-Domain 1P Gameplay + Polymorphic Vtable BLR + Base64
	   9. Slice #54 (`sky_v17_openssl_crypto_hashes`, 31 FDEs): OpenSSL 1.1.1 7-Algorithm Crypto Hash & MAC Suite
	  10. Slice #55 (`sky_v17_fp32_transcendental_sim`, 33 FDEs): 1P Sky Heavy-FP32 / NEON / 11-Bionic-libm Engine
	  [Tier-2 Cold-uOp-VM — 41 Code Shards (S56..S69) + 3 Canonical RO ELF Shards, 101,005 Cold FDEs, 3,236,964 Packed uOps, 0 Closures/FDE, 0 LuaNodes]
	  11..24. Slices #56..#69 (`500 + 105 + 2,000 + 500 + 300 + 6,000 + 12,000 + 3,100 + 5,500 + 24,500 + 4,000 + 36,000 + 2,500 + 4,000 = 101,005` Cold FDEs)
	  TOTAL SIMULTANEOUSLY MOUNTED ON ONE `CpuState`: `303 + 101,005 = 101,308` NATIVE FUNCTIONS!
]]

local Memory = require("../src/vm/memory")
local Cpu = require("../src/vm/aarch64_cpu")
local Int64 = require("../src/vm/int64")
local Float754 = require("../src/vm/float754")
local LibmBionic = require("../src/vm/libm_bionic")
local _LibcxxPure = require("../src/vm/libcxx_pure")
local HeapAllocator = require("../src/vm/heap_allocator")
local UopVm = require("../src/vm/aarch64_uop_vm")
local S44 = require("../src/core/sky_v12_qrcodegen/bundle")
local S46 = require("../src/core/sky_v13_meshopt_codec/bundle")
local S47 = require("../src/core/sky_v13_init_to_gameplay/bundle")
local S48 = require("../src/core/sky_v14_ik_skeleton_loco/bundle")
local S50 = require("../src/core/sky_v15_mqtt_codec/bundle")
local S51 = require("../src/core/sky_v15_flight_voxel_physics/bundle")
local S52 = require("../src/core/sky_v16_richtext_markup/bundle")
local S53 = require("../src/core/sky_v16_multidomain_gameplay/bundle")
local S54 = require("../src/core/sky_v17_openssl_crypto_hashes/bundle")
local S55 = require("../src/core/sky_v17_fp32_transcendental_sim/bundle")
local S56Cold = require("../src/core/sky_uop_batch_500/uop_image")
local S57Cold = require("../src/core/sky_uop_hybrid_callgraph/uop_image")
local S58Cold = require("../src/core/sky_uop_batch_2000/uop_image")
local S59Cold = require("../src/core/sky_uop_gameplay_6domains_500/uop_image")
local S60Cold = require("../src/core/sky_uop_binary_completion_and_init/uop_image")
local CanonicalRoElf = require("../src/core/sky_elf_canonical_ro/elf_ro_bundle")
local S61Bundle = require("../src/core/sky_uop_batch_6000/bundle")
local S63Bundle = require("../src/core/sky_uop_init_and_6domains_3000/bundle")
local S62Bundle = require("../src/core/sky_uop_batch_12000/bundle")
local S65Bundle = require("../src/core/sky_uop_metasystem_and_vtables_24500/bundle")
local S64Bundle = require("../src/core/sky_uop_batch_5500_s64/bundle")
local S67Bundle = require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/bundle")
local S66Bundle = require("../src/core/sky_uop_tier_a_ge48_4000_s66/bundle")
local S68Bundle = require("../src/core/sky_uop_1p_eksak_closure_2500_s68/bundle")
local S69Bundle = require("../src/core/sky_uop_3p_eksak_closure_4000_s69/bundle")

local ARENA_BASE = 0x60000000
local ARENA_SIZE = 2 * 1024 * 1024 -- 2 MiB
local SP_INIT = ARENA_BASE + ARENA_SIZE - 0x1000 -- 0x601FF000

-- Disjoint regions inside the 2 MiB shared arena
local WORLD_MGR = 0x60000000
local OBJ_BUF = 0x60001000
local LOCO_CFG = 0x60004000
local LOCO_AVT = 0x60005000
local LOCO_X5 = 0x60006000
local LOCO_X5_SUB = 0x60007000
local LOCO_X6 = 0x6000B000
local LOCO_X6_SUB = 0x6000C000
local LOCO_SCR = 0x6000D000
local MESH_VSRC = 0x60010000
local MESH_VENC = 0x60011000
local MESH_VDEC = 0x60012000
local MESH_ISRC = 0x60013000
local MESH_IENC = 0x60014000
local MESH_IDEC = 0x60015000
local QR_TEXT = 0x60018000
local QR_TEMP = 0x60019000
local QR_BUF = 0x6001A000
local MQTT_OPT = 0x6001C000
local MQTT_STR = 0x6001D000
local MQTT_PAY = 0x6001E000
local MQTT_WIRE = 0x60020000
local MQTT_DES = 0x60023000

-- Dedicated S52 Rich-Text & S53 Gameplay/Vtable/Base64 arena regions
local RT_ENGINE = 0x60028000
local RT_DEF = 0x60028200
local RT_STATE = 0x60028400
local RT_FLAGS = 0x60028600
local RT_STR = 0x60028800
local S53_A = 0x6002A000
local S53_B = 0x60030000
local S53_C = 0x60032000
local S53_VEC = 0x60034000
local S53_OUT = 0x60035000
local S53_VOBJ = 0x60036000

local CAM_POS = 0x6005A000
local COMP_CTX = 0x6005A100
local IDX_ARR = 0x6005A200
local ENTITY_ARR = 0x60060000

-- Stage 6 dedicated arena regions (0x60080000..0x600FFFFF)
local S55_ATMO = 0x60080000
local S55_OBJ = 0x600FA000
local S55_V1 = 0x600FC000
local S55_V2 = 0x600FC100
local S55_TELEM = 0x600FD000
local S54_CTX = 0x600FE000
local S54_KEY = 0x600FE400
local S54_OUT = 0x600FE800

-- Stage 7 dedicated Tier-2 Cold-uOp-VM arena regions (0x60100000..0x60120000; stack at 0x60180000..0x601FF000)
local UOP_OBJ = 0x60100000
local UOP_OBJ_OFF = UOP_OBJ - ARENA_BASE
local UOP_BANK_BYTES = 8 * 0x800
local UOP_DIGEST_IN = 0x60110000
local S60_PART_A = 0x60120000
local S60_PART_A_OFF = S60_PART_A - ARENA_BASE

local f32Scratch = buffer.create(4)
local function f32Bits(v: number): number
	buffer.writef32(f32Scratch, 0, v)
	return buffer.readu32(f32Scratch, 0)
end

local function writeF32(cpu: Cpu.CpuState, va: number, v: number)
	Cpu.storeU32(cpu, va, f32Bits(v))
end

local function writeVec4(cpu: Cpu.CpuState, va: number, x: number, y: number, z: number, w: number)
	writeF32(cpu, va + 0, x)
	writeF32(cpu, va + 4, y)
	writeF32(cpu, va + 8, z)
	writeF32(cpu, va + 12, w)
end

local function zeroSpan(cpu: Cpu.CpuState, va: number, nbytes: number)
	local i = 0
	while i + 4 <= nbytes do
		Cpu.storeU32(cpu, va + i, 0)
		i += 4
	end
	while i < nbytes do
		Cpu.storeU8(cpu, va + i, 0)
		i += 1
	end
end

local function writeCString(cpu: Cpu.CpuState, va: number, s: string): number
	for i = 1, #s do
		Cpu.storeU8(cpu, va + i - 1, string.byte(s, i))
	end
	Cpu.storeU8(cpu, va + #s, 0)
	return va + #s + 1
end

local function writeMQTTString(cpu: Cpu.CpuState, va: number, cstrPtr: number, lenLen: number, lenDataPtr: number)
	Cpu.storeU64(cpu, va + 0x00, cstrPtr, 0)
	Cpu.storeU32(cpu, va + 0x08, lenLen)
	Cpu.storeU32(cpu, va + 0x0C, 0)
	Cpu.storeU64(cpu, va + 0x10, lenDataPtr, 0)
end

local function fnv1aGuest(cpu: Cpu.CpuState, va: number, nbytes: number): number
	local h = 0x811C9DC5
	for i = 0, nbytes - 1 do
		local b = Cpu.loadU8(cpu, va + i)
		h = bit32.bxor(h, b)
		local lo = bit32.band(h, 0xFFFF)
		local hi = bit32.rshift(h, 16)
		local pLo = lo * 0x0193
		local pMid = (hi * 0x0193 + lo * 0x0100) % 65536
		h = (pLo + pMid * 65536) % 4294967296
	end
	return h
end

local function fnv1aWords(buf: buffer, startOff: number, byteLen: number): number
	local h: number = 0x811C9DC5
	for off = startOff, startOff + byteLen - 4, 4 do
		local w: number = buffer.readu32(buf, off)
		h = Int64.mul32(bit32.bxor(h, w), 0x01000193)
	end
	return h
end

local outWords: { number } = {}
local function emitU32(v: number)
	table.insert(outWords, bit32.band(v, 0xFFFFFFFF))
end

-- =========================================================================
-- Stage 0: Mount ALL 14 Subsystems (10 AOT-Hot + 4 Cold-uOp-VM) & Audit 0 Conflicts!
-- =========================================================================
local mem = Memory.createLinear(ARENA_SIZE, 0x00180000, 0x001FF000)
local cpu = Cpu.create(mem, SP_INIT, 0, ARENA_BASE)
S47.enableHeap(cpu)

local sharedPageOverlaps = 0
local sharedPageConflicts = 0

local function mountAndAudit(mountFn: (Cpu.CpuState) -> ())
	local probeCpu = Cpu.create(Memory.createLinear(64), nil, nil, ARENA_BASE)
	mountFn(probeCpu)
	for rva, probeBuf in pairs(probeCpu.elfPages) do
		local existingBuf = cpu.elfPages[rva]
		if existingBuf ~= nil then
			sharedPageOverlaps += 1
			local exRo = cpu.elfReadOnlyPages[rva] == true
			local prRo = probeCpu.elfReadOnlyPages[rva] == true
			if exRo ~= prRo then
				sharedPageConflicts += 1
			elseif buffer.len(existingBuf) ~= buffer.len(probeBuf) then
				sharedPageConflicts += 1
			elseif Memory.memcmp(existingBuf, 0, probeBuf, 0, buffer.len(probeBuf)) ~= 0 then
				sharedPageConflicts += 1
			end
		end
	end
	mountFn(cpu)
end

mountAndAudit(S44.mountElfPages)
mountAndAudit(S46.mountElfPages)
mountAndAudit(S47.mountElfPages)
mountAndAudit(S48.mountElfPages)
mountAndAudit(S50.mountElfPages)
mountAndAudit(S51.mountElfPages)
mountAndAudit(S52.mountElfPages)
mountAndAudit(S53.mountElfPages)
mountAndAudit(S54.mountElfPages)
mountAndAudit(S55.mountElfPages)

assert(sharedPageConflicts == 0, "AOT-HOT SHARED ELF PAGE CONFLICT: " .. tostring(sharedPageConflicts))

S44.registerAll(cpu)
S46.registerAll(cpu)
S47.registerAll(cpu)
S48.registerAll(cpu)
S50.registerAll(cpu)
S51.registerAll(cpu)
S52.registerAll(cpu)
S53.registerAll(cpu)
S54.registerAll(cpu)
S55.registerAll(cpu)
LibmBionic.ensureMounted(cpu)

local aotHotFnCount = 0
for _ in pairs(cpu.fnTable) do
	aotHotFnCount += 1
end
assert(aotHotFnCount == 303, "Expected 303 AOT-Hot functions, got " .. tostring(aotHotFnCount))

-- Mount ALL 40 Tier-2 Cold-uOp-VM images (3 Canonical RO ELF + 37 code shards S56..S67 = 94,505 Cold FDEs, 3,162,970 packed uOps!)
Cpu.ensureNothrowMounted(cpu)
local vm = UopVm.create(200000)
local allColdImages: { UopVm.UopImage } = {}
for _, sh in ipairs(CanonicalRoElf.SHARDS) do table.insert(allColdImages, sh) end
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
for _, sh in ipairs(S62Bundle.SHARDS) do table.insert(allColdImages, sh) end
for _, sh in ipairs(S65Bundle.SHARDS) do table.insert(allColdImages, sh) end
for _, sh in ipairs(S64Bundle.SHARDS) do table.insert(allColdImages, sh) end
for _, sh in ipairs(S67Bundle.SHARDS) do table.insert(allColdImages, sh) end
for _, sh in ipairs(S66Bundle.SHARDS) do table.insert(allColdImages, sh) end
for _, sh in ipairs(S68Bundle.getImages()) do table.insert(allColdImages, sh) end
for _, sh in ipairs(S69Bundle.getImages()) do table.insert(allColdImages, sh) end
UopVm.mountImagesBatch(vm, cpu, allColdImages, false)
assert(vm.elfPageConflicts == 0, "HYBRID COLD-UOP-VM ELF PAGE CONFLICT DETECTED!")
assert(vm.mountedImages == 44, "Expected 44 mounted Cold+RO images, got " .. tostring(vm.mountedImages))
assert(vm.mountedFunctions == 101005, "Expected 101,005 Cold-uOp-VM FDEs (S56..S69), got " .. tostring(vm.mountedFunctions))
assert(vm.uopCount == 3236964, "Expected 3,236,964 packed uOps, got " .. tostring(vm.uopCount))
assert(buffer.len(vm.codeBuf) == 3236964 * 16 and buffer.len(vm.codeBuf) < 64 * 1024 * 1024, "codeBuf size invariant failed!")
assert(next(vm.entryByRva) == nil and next(vm.pcByRva) == nil, "Expected 0 LuaNodes in uOp-VM v1.5 flat-buffer hash tables!")
local hashEntryCap, hashEntryBytes, hashPcCap, hashPcBytes = UopVm.getHashTableStats(vm)
local hashTotalBytes = hashEntryBytes + hashPcBytes
assert(hashEntryCap == 262144 and hashEntryBytes == 2097152 and hashPcCap == 262144 and hashTotalBytes == 4194304, "Expected zero hash-table doublings (4.000 MiB) across 100K+ FDEs!")

-- Verify 0 overlap between AOT-Hot fnTable (303) and Cold-uOp-VM flat hash table (94,505)
for rva in pairs(cpu.fnTable) do
	assert(not UopVm.hasFunction(vm, rva), string.format("AOT-Hot / Cold-uOp-VM overlap at 0x%08X", rva))
end

UopVm.attachToCpu(vm, cpu)

local totalUniqueElfPages = 0
for _ in pairs(cpu.elfPages) do
	totalUniqueElfPages += 1
end
local totalMountedFns = aotHotFnCount + vm.mountedFunctions
local totalSharedOverlaps = sharedPageOverlaps + vm.sharedElfOverlaps
assert(totalMountedFns == 101308, "Expected 101,308 total mounted native functions, got " .. tostring(totalMountedFns))

Cpu.resetTlbStats(cpu, true)
Cpu.resetIndirectCounters(cpu)
emitU32(totalMountedFns)
emitU32(aotHotFnCount)
emitU32(vm.mountedFunctions)
emitU32(vm.uopCount)
emitU32(sharedPageConflicts + vm.elfPageConflicts)

local function resetSp()
	Cpu.resetRegisters(cpu, SP_INIT, 0)
end

-- =========================================================================
-- Stage 1: Unified Process Boot (`.init_array[798]` #46 + 10 `.init_array` ctors #47)
-- =========================================================================
resetSp()
S46.meshopt_init_array_798_decode_tables(cpu)
local meshoptInitFlag = Cpu.loadU8(cpu, 0x037C5088)
assert(meshoptInitFlag == 1, "Stage 1: MeshOpt .init_array[798] failed")
local meshoptLutHash = fnv1aGuest(cpu, 0x037C5088, 513)

local s47Ctors: { (Cpu.CpuState) -> () } = {
	S47.s47_base_ctor36_acct_event,
	S47.s47_base_ctor37_acct_helper,
	S47.s47_base_ctor247_sky_object,
	S47.s47_base_ctor407_sky_rpc,
	S47.s47_base_ctor765_sky_clump,
	S47.s47_base_ctor766_sky_clump_net,
	S47.s47_c1_ctor7_abtesting,
	S47.s47_c3_ctor26_invites,
	S47.s47_c7_ctor88_loco_teleport,
	S47.s47_c8_ctor192_constellation,
}
for _, fn in ipairs(s47Ctors) do
	resetSp()
	fn(cpu)
end

zeroSpan(cpu, OBJ_BUF, 256)
resetSp()
Cpu.setX(cpu, 0, 0, 0)
Cpu.setX(cpu, 1, OBJ_BUF, 0)
S47.s47_c3_cons_invites_a(cpu)
local invitesObjHash = fnv1aGuest(cpu, OBJ_BUF, 64)

resetSp()
Cpu.setX(cpu, 0, 0, 0)
S47.s47_c1_cons_abtesting_new(cpu)
local abPtrLo = Cpu.getX(cpu, 0)
assert(abPtrLo ~= 0, "Stage 1: ABTestingBarn factory returned NULL")

local heap = cpu.heap
assert(heap ~= nil, "Expected DeterministicHeap")
emitU32(meshoptInitFlag)
emitU32(meshoptLutHash)
emitU32(Cpu.loadU32(cpu, 0x030A5E88))
emitU32(Cpu.loadU32(cpu, 0x03135830))
emitU32(invitesObjHash)
emitU32(abPtrLo)
emitU32(heap.allocCount)
emitU32(heap.liveBytes)

-- =========================================================================
-- Stage 2: 1P Sky Flight/Locomotion (#48) + CollisionGeoBarn + Bounce/Shout/Damp + Vtable BLR (#53)
-- =========================================================================
local flightCases: { { number } } = {
	{ 0, 0, 0, 0, 0, 0, 0, 0.016, 12.0, 4.0, -3.0 },
	{ 1, 0, 0, 0, 0, 0, 0, 0.033, -8.5, 11.2, 6.4 },
	{ 0, 1, 0, 0, 0, 0, 0, 0.016, 2.0, -1.5, 1.0 },
	{ 0, 0, 1, 1, 0, 0, 0, 0.020, 25.0, 18.0, -14.0 },
	{ 1, 1, 0, 0, 1, 0, 0, 0.016, -3.2, 2.8, -0.5 },
	{ 0, 0, 0, 0, 0, 1, 0, 0.025, 16.4, -7.0, 9.2 },
	{ 0, 0, 0, 0, 0, 0, 1, 0.016, 0.5, 0.25, 0.75 },
	{ 1, 0, 1, 1, 1, 1, 1, 0.033, -19.0, 6.5, 12.0 },
}

Cpu.storeU64(cpu, WORLD_MGR + 0x59948, ENTITY_ARR, 0)
Cpu.storeU64(cpu, COMP_CTX + 0x00, WORLD_MGR, 0)
Cpu.storeU64(cpu, COMP_CTX + 0x08, CAM_POS, 0)
writeVec4(cpu, CAM_POS, 0.0, 0.0, 0.0, 1.0)

for idx = 1, #flightCases do
	local fc = flightCases[idx]
	zeroSpan(cpu, LOCO_CFG, 0x700)
	zeroSpan(cpu, LOCO_AVT, 0xC00)
	zeroSpan(cpu, LOCO_X5, 0x100)
	zeroSpan(cpu, LOCO_X5_SUB, 0x3400)
	zeroSpan(cpu, LOCO_X6, 0x600)
	zeroSpan(cpu, LOCO_X6_SUB, 0xB00)

	Cpu.storeU8(cpu, 0x034800E7, 1)
	Cpu.storeU8(cpu, 0x02FF5312, 1)
	Cpu.storeU8(cpu, 0x02FF5770, 1)

	Cpu.storeU8(cpu, LOCO_CFG + 0x100, fc[1])
	Cpu.storeU8(cpu, LOCO_CFG + 0x84, fc[3])
	Cpu.storeU8(cpu, LOCO_CFG + 0x201, fc[7])
	writeVec4(cpu, LOCO_CFG + 0x70, 0.4, 0.8, -0.2, 0.0)
	writeF32(cpu, LOCO_CFG + 0x80, 1.2)
	writeVec4(cpu, LOCO_CFG + 0x110, 0.6, 0.7, 0.3, 0.0)
	writeF32(cpu, LOCO_CFG + 0x188, 2.5)
	Cpu.storeU32(cpu, LOCO_CFG + 0x650, 1)

	writeVec4(cpu, LOCO_AVT + 0x40, fc[9], fc[10], fc[11], 0.0)
	Cpu.storeU32(cpu, LOCO_AVT + 0xB0, fc[4])
	Cpu.storeU8(cpu, LOCO_AVT + 0x560, fc[2])
	Cpu.storeU8(cpu, LOCO_AVT + 0x562, fc[5])
	writeF32(cpu, LOCO_AVT + 0x57C, 1.5)
	Cpu.storeU8(cpu, LOCO_AVT + 0x600, fc[6])
	Cpu.storeU8(cpu, LOCO_AVT + 0x6B0, 1)
	writeF32(cpu, LOCO_AVT + 0x738, 0.85)
	Cpu.storeU8(cpu, LOCO_AVT + 0xB54, 0)

	local x3Vec, x4Vec, x5Vec, x5Flg = LOCO_SCR, LOCO_SCR + 0x10, LOCO_SCR + 0x20, LOCO_SCR + 0x40
	writeVec4(cpu, x3Vec, 0.3, 0.9, -0.4, 0.0)
	writeVec4(cpu, x4Vec, 1.1, 0.4, 0.6, 0.0)
	writeVec4(cpu, x5Vec, 0.2, 1.0, 0.1, 0.0)
	zeroSpan(cpu, x5Flg, 0x40)
	Cpu.storeU64(cpu, LOCO_X5 + 0x18, x5Vec, 0)
	Cpu.storeU64(cpu, LOCO_X5 + 0x20, LOCO_X5_SUB, 0)
	Cpu.storeU64(cpu, LOCO_X5 + 0x58, x5Flg, 0)
	Cpu.storeU32(cpu, LOCO_X5_SUB + 0x3398, 2)
	Cpu.storeU64(cpu, LOCO_X6 + 0x10, LOCO_X6_SUB, 0)
	Cpu.storeU64(cpu, LOCO_X6 + 0x578, LOCO_X6_SUB, 0)

	resetSp()
	Cpu.setX(cpu, 0, LOCO_CFG, 0)
	Cpu.setX(cpu, 1, LOCO_AVT, 0)
	Cpu.setX(cpu, 3, x3Vec, 0)
	Cpu.setX(cpu, 4, x4Vec, 0)
	Cpu.setX(cpu, 5, LOCO_X5, 0)
	Cpu.setX(cpu, 6, LOCO_X6, 0)
	Cpu.setS(cpu, 0, f32Bits(fc[8]))
	S48.loco_flight_neon_022ECD88(cpu)

	local entPosVa = ENTITY_ARR + (idx - 1) * 0x240 + 0x1D0
	for w = 0, 3 do
		local bits = Cpu.loadU32(cpu, LOCO_AVT + 0x40 + w * 4)
		Cpu.storeU32(cpu, entPosVa + w * 4, bits)
		emitU32(bits)
	end
	Cpu.storeU32(cpu, IDX_ARR + (idx - 1) * 4, idx - 1)
end

zeroSpan(cpu, S53_A, 0x200)
zeroSpan(cpu, S53_B, 0x80)
zeroSpan(cpu, S53_C, 0x200)
writeVec4(cpu, S53_A + 0xB0, 1.0, 0.0, 0.0, 0.0)
writeVec4(cpu, S53_A + 0xC0, 0.0, 1.0, 0.0, 0.0)
writeVec4(cpu, S53_A + 0xD0, 0.0, 0.0, 1.0, 0.0)
writeVec4(cpu, S53_A + 0xE0, 0.0, 0.0, 0.0, 0.0)
writeVec4(cpu, S53_A + 0x160, 1.0, 1.0, 1.0, 0.0)
writeVec4(cpu, S53_A + 0x180, 1.0, 1.0, 1.0, 0.0)
Cpu.storeU8(cpu, S53_A + 0x18D, 1)
Cpu.storeU64(cpu, S53_A + 0x190, S53_B, 0)
Cpu.storeU64(cpu, S53_B + 0x38, S53_C, 0)
Cpu.storeU32(cpu, S53_B + 0x40, 2)
Cpu.storeU16(cpu, S53_B + 0x46, 1)
Cpu.storeU64(cpu, S53_B + 0x50, S53_C + 0x100, 0)
writeVec4(cpu, S53_C + 0x00, -30.0, -30.0, -30.0, 0.0)
Cpu.storeU32(cpu, S53_C + 0x0C, 0)
writeVec4(cpu, S53_C + 0x10, 30.0, 30.0, 30.0, 0.0)
Cpu.storeU32(cpu, S53_C + 0x1C, bit32.bor(bit32.lshift(2, 29), 0x1FFFFFFF))
writeVec4(cpu, S53_C + 0x20, 100.0, 100.0, 100.0, 0.0)
Cpu.storeU32(cpu, S53_C + 0x2C, 2)
writeVec4(cpu, S53_C + 0x30, 110.0, 110.0, 110.0, 0.0)
Cpu.storeU32(cpu, S53_C + 0x3C, bit32.bor(bit32.lshift(1, 29), 0x1FFFFFFF))
Cpu.storeU8(cpu, S53_C + 0x100, 42)
Cpu.storeU8(cpu, S53_C + 0x101, 99)
Cpu.storeU8(cpu, S53_C + 0x102, 77)
zeroSpan(cpu, S53_OUT, 0x40)
resetSp()
Cpu.setX(cpu, 0, S53_A, 0)
Cpu.setX(cpu, 1, ENTITY_ARR + 0x1D0, 0)
Cpu.setS(cpu, 0, f32Bits(2.5))
Cpu.setX(cpu, 3, S53_OUT, 0)
Cpu.setW(cpu, 4, 8)
Cpu.setX(cpu, 5, S53_OUT + 0x30, 0)
S53.sky_sphere_broadphase_0296FCC0(cpu)
local barnHits = Cpu.loadU32(cpu, S53_OUT + 0x30)
local barnPrim0 = Cpu.loadU32(cpu, S53_OUT + 0x00)
assert(barnHits == 2 and barnPrim0 == 42, "Stage 2b: CollisionGeoBarn unexpected hits")

zeroSpan(cpu, S53_A, 0xF00)
writeVec4(cpu, S53_A + 0x40, 0.5, 0.25, -0.5, 0.0)
writeVec4(cpu, S53_A + 0x130, 1.0, -2.0, 0.5, 0.0)
writeVec4(cpu, S53_VEC, 3.0, 4.0, 0.0, 0.0)
resetSp()
Cpu.setX(cpu, 0, S53_A, 0); Cpu.setX(cpu, 1, S53_VEC, 0)
Cpu.setS(cpu, 0, f32Bits(8.0)); Cpu.setS(cpu, 1, f32Bits(0.6))
S53.sky_bounce_balloon_0122E8B0(cpu)
local bounceImpX = Cpu.loadU32(cpu, S53_A + 0x40)
local bounceSpd = Cpu.loadU32(cpu, S53_A + 0xD0)

resetSp()
Cpu.setW(cpu, 0, 3); Cpu.setS(cpu, 0, f32Bits(1.25)); Cpu.setS(cpu, 1, f32Bits(2.5)); Cpu.setS(cpu, 2, f32Bits(0.75))
S53.sky_shout_overlay_029D4EA0(cpu)
local shoutWaveBits = Cpu.getS(cpu, 0)

zeroSpan(cpu, S53_A, 0x4C00); zeroSpan(cpu, S53_B, 0x800); zeroSpan(cpu, S53_C, 0x800)
Cpu.storeU8(cpu, S53_A + 0xD71, 1)
writeF32(cpu, S53_A + 0x80, 3.5); writeF32(cpu, S53_A + 0xCB4, 3.5)
Cpu.storeU64(cpu, S53_A + 0x20, S53_A, 0); writeF32(cpu, S53_A + 0x1324, -1.0)
Cpu.storeU64(cpu, S53_A + 0x28, S53_C, 0); Cpu.storeU64(cpu, S53_C + 0x18, S53_C, 0)
Cpu.storeU64(cpu, S53_C + 0x20, S53_A + 0x1600, 0); Cpu.storeU64(cpu, S53_C + 0x58, S53_C + 0x400, 0)
writeVec4(cpu, S53_C + 0x3B0, 1.0, 2.0, 3.0, 0.0)
writeVec4(cpu, S53_B + 0x40, 11.0, 5.0, 15.0, 0.0)
writeF32(cpu, S53_B + 0x754, 1.0); writeF32(cpu, S53_B + 0x758, 3.0)
resetSp()
Cpu.setX(cpu, 0, S53_A, 0); Cpu.setX(cpu, 2, S53_B, 0); Cpu.setS(cpu, 0, f32Bits(0.5))
S53.sky_candlespace_damp_022D82E0(cpu)
local dampXBits = Cpu.loadU32(cpu, S53_B + 0x40)

local VOBJ_0 = S53_VOBJ + 0x00
local VOBJ_1 = S53_VOBJ + 0x20
local VCONT = S53_VOBJ + 0x100
local VCH1 = S53_VOBJ + 0x200
local VCH2 = S53_VOBJ + 0x240
zeroSpan(cpu, S53_VOBJ, 0x300)
Cpu.storeU64(cpu, VOBJ_0, 0x02C525D8, 0)
Cpu.storeU64(cpu, VOBJ_1, 0x02C52868, 0)
Cpu.storeU64(cpu, VCH1, 0x02DBF950, 0)
Cpu.storeU64(cpu, VCH2, 0x02DBF9E0, 0)
Cpu.storeU64(cpu, VCONT, 0x02DBF880, 0)
Cpu.storeU64(cpu, VCONT + 0x10, VCH1, 0)
Cpu.storeU64(cpu, VCONT + 0x18, VCH2, 0)
Cpu.storeU32(cpu, VCONT + 0x30, 2)

resetSp(); Cpu.setX(cpu, 0, VOBJ_0, 0); S53.sky_vcall_slot7_00CE4C54(cpu)
local vr0 = Cpu.getW(cpu, 0)
resetSp(); Cpu.setX(cpu, 0, VOBJ_1, 0); S53.sky_vcall_slot7_00CE4C54(cpu)
local vr1 = Cpu.getW(cpu, 0)
resetSp(); Cpu.setX(cpu, 0, VCONT, 0); Cpu.setW(cpu, 1, 2); S53.sky_vcall_02A65E10(cpu)
local vFoundLo, _ = Cpu.getX(cpu, 0)
local indCallsHot, _, _ = Cpu.getIndirectCounts(cpu)
assert(vr0 == 0 and vr1 == 1 and vFoundLo == VCH2 and indCallsHot == 4, "Stage 2d: Polymorphic BLR dispatch mismatch")

emitU32(barnHits); emitU32(barnPrim0); emitU32(bounceImpX); emitU32(bounceSpd)
emitU32(shoutWaveBits); emitU32(dampXBits); emitU32(vFoundLo); emitU32(indCallsHot)

-- =========================================================================
-- Stage 3: 1P Sky Heavy-NEON 3D Camera-Distance Spatial Ordering (#51)
-- =========================================================================
resetSp()
Cpu.setX(cpu, 0, IDX_ARR, 0); Cpu.setX(cpu, 1, IDX_ARR + 8 * 4, 0)
Cpu.setX(cpu, 2, COMP_CTX, 0); Cpu.setX(cpu, 3, 16, 0); Cpu.setW(cpu, 4, 1)
S51.sky_flight_cam_dist_sort_01114300(cpu)

local sortedIds: { number } = {}
for i = 0, 7 do
	local id = Cpu.loadU32(cpu, IDX_ARR + i * 4)
	table.insert(sortedIds, id)
	emitU32(id)
end

-- =========================================================================
-- Stage 4: MeshOptimizer Lossless 3D Vertex & Index Round-Trip (#46)
-- =========================================================================
for v = 0, 31 do
	local entId = sortedIds[(v % 8) + 1]
	local srcPos = ENTITY_ARR + entId * 0x240 + 0x1D0
	local dstVtx = MESH_VSRC + v * 16
	for w = 0, 3 do
		local b = Cpu.loadU32(cpu, srcPos + w * 4)
		if w == 3 then
			b = bit32.bxor(b, v * 0x00010001)
		end
		Cpu.storeU32(cpu, dstVtx + w * 4, b)
	end
end
local vSrcHash = fnv1aGuest(cpu, MESH_VSRC, 32 * 16)

zeroSpan(cpu, MESH_VENC, 2048)
resetSp()
Cpu.setX(cpu, 0, MESH_VENC, 0); Cpu.setX(cpu, 1, 2048, 0)
Cpu.setX(cpu, 2, MESH_VSRC, 0); Cpu.setX(cpu, 3, 32, 0); Cpu.setX(cpu, 4, 16, 0)
S46.meshopt_encodeVertexBuffer(cpu)
local vEncLen = Cpu.getW(cpu, 0)
local vEncHash = fnv1aGuest(cpu, MESH_VENC, vEncLen)

zeroSpan(cpu, MESH_VDEC, 32 * 16)
resetSp()
Cpu.setX(cpu, 0, MESH_VDEC, 0); Cpu.setX(cpu, 1, 32, 0)
Cpu.setX(cpu, 2, 16, 0); Cpu.setX(cpu, 3, MESH_VENC, 0); Cpu.setX(cpu, 4, vEncLen, 0)
S46.meshopt_decodeVertexBuffer(cpu)
assert(Cpu.getW(cpu, 0) == 0, "Stage 4: vertex decode failed")
local vDecHash = fnv1aGuest(cpu, MESH_VDEC, 32 * 16)
assert(vDecHash == vSrcHash, "Stage 4: vertex round-trip mismatch")

for t = 0, 11 do
	Cpu.storeU32(cpu, MESH_ISRC + (t * 3 + 0) * 4, t)
	Cpu.storeU32(cpu, MESH_ISRC + (t * 3 + 1) * 4, t + 1)
	Cpu.storeU32(cpu, MESH_ISRC + (t * 3 + 2) * 4, t + 2)
end
zeroSpan(cpu, MESH_IENC, 512)
resetSp()
Cpu.setX(cpu, 0, MESH_IENC, 0); Cpu.setX(cpu, 1, 512, 0)
Cpu.setX(cpu, 2, MESH_ISRC, 0); Cpu.setX(cpu, 3, 36, 0)
S46.meshopt_encodeIndexBuffer(cpu)
local iEncLen = Cpu.getW(cpu, 0)
local iEncHash = fnv1aGuest(cpu, MESH_IENC, iEncLen)

zeroSpan(cpu, MESH_IDEC, 36 * 4)
resetSp()
Cpu.setX(cpu, 0, MESH_IDEC, 0); Cpu.setX(cpu, 1, 36, 0)
Cpu.setX(cpu, 2, 4, 0); Cpu.setX(cpu, 3, MESH_IENC, 0); Cpu.setX(cpu, 4, iEncLen, 0)
S46.meshopt_decodeIndexBuffer(cpu)
assert(Cpu.getW(cpu, 0) == 0, "Stage 4: index decode failed")
local iDecHash = fnv1aGuest(cpu, MESH_IDEC, 36 * 4)

emitU32(vEncLen); emitU32(vEncHash); emitU32(vDecHash)
emitU32(iEncLen); emitU32(iEncHash); emitU32(iDecHash)

-- =========================================================================
-- Stage 5: Sky Rich-Text (#52) + Base64 (#53) + QR (#44) + MQTT v3.1.1 (#50)
-- =========================================================================
zeroSpan(cpu, RT_ENGINE, 0x100); zeroSpan(cpu, RT_DEF, 0x100); zeroSpan(cpu, RT_STATE, 0x100)
Cpu.storeU32(cpu, RT_DEF + 0x64, 0xFFFFFFFF); Cpu.storeU32(cpu, RT_STATE + 0x64, 0xFFFFFFFF)
Cpu.storeU64(cpu, RT_ENGINE + 0xF0, RT_DEF, 0); Cpu.storeU32(cpu, RT_FLAGS, 0)
writeCString(
	cpu,
	RT_STR,
	"{#color(255, 220, 120, 255); outline_color(16, 24, 48); shadow_offset(2.0, -1.5); size(24.0); center(); smallcap(true); frac(true)}Sky HybridV4"
)
resetSp()
Cpu.setX(cpu, 0, RT_ENGINE, 0); Cpu.setX(cpu, 1, RT_STR, 0); Cpu.setX(cpu, 2, RT_STATE, 0); Cpu.setX(cpu, 3, RT_FLAGS, 0)
S52.sky_richtext_parse_tags(cpu)
local rtConsumed = Cpu.getW(cpu, 0)
local rtDirty = Cpu.loadU32(cpu, RT_FLAGS)
local rtStateHash = fnv1aGuest(cpu, RT_STATE, 0xF8)
assert(rtConsumed > 100 and rtDirty ~= 0, "Stage 5a: Rich-text parser failed")

local B64_IN = S53_OUT + 0x100
local B64_EST = S53_OUT + 0x120
local B64_DST = S53_OUT + 0x140
local B64_ENC = S53_OUT + 0x200
local B64_DEC = S53_OUT + 0x300
zeroSpan(cpu, B64_IN, 0x300)
Cpu.storeU32(cpu, B64_IN + 0, rtStateHash); Cpu.storeU32(cpu, B64_IN + 4, vEncHash)
Cpu.storeU32(cpu, B64_IN + 8, shoutWaveBits); Cpu.storeU32(cpu, B64_IN + 12, dampXBits)
resetSp(); Cpu.setX(cpu, 0, B64_IN, 0); Cpu.setW(cpu, 1, 16); Cpu.setX(cpu, 2, B64_ENC, 0); Cpu.setX(cpu, 3, B64_EST, 0)
S53.sky_base64_02951D70(cpu)
local b64N1 = Cpu.getW(cpu, 0)
resetSp(); Cpu.setX(cpu, 0, B64_ENC + b64N1, 0); Cpu.setX(cpu, 1, B64_EST, 0)
S53.sky_base64_029521DC(cpu)
local b64EncLen = b64N1 + Cpu.getW(cpu, 0)
assert(b64EncLen == 24, "Stage 5b: Expected 24 Base64 chars")
resetSp(); Cpu.setX(cpu, 0, B64_ENC, 0); Cpu.setW(cpu, 1, b64EncLen); Cpu.setX(cpu, 2, B64_DEC, 0); Cpu.setX(cpu, 3, B64_DST, 0)
S53.sky_base64_02951EF4(cpu)
assert(Cpu.getW(cpu, 0) == 16 and fnv1aGuest(cpu, B64_DEC, 16) == fnv1aGuest(cpu, B64_IN, 16), "Stage 5b: Base64 mismatch")
local b64EncHash = fnv1aGuest(cpu, B64_ENC, b64EncLen)

zeroSpan(cpu, QR_TEMP, 4096); zeroSpan(cpu, QR_BUF, 4096)
writeCString(cpu, QR_TEXT, "https://sky.thatg.co/?i=SKY0352_HYBRIDV4")
resetSp()
Cpu.setX(cpu, 0, QR_TEXT, 0); Cpu.setX(cpu, 1, QR_TEMP, 0); Cpu.setX(cpu, 2, QR_BUF, 0)
Cpu.setW(cpu, 3, 1); Cpu.setW(cpu, 4, 1); Cpu.setW(cpu, 5, 10); Cpu.setW(cpu, 6, 0xFFFFFFFF); Cpu.setW(cpu, 7, 1)
S44.qrcodegen_encodeText(cpu)
assert(bit32.band(Cpu.getW(cpu, 0), 1) == 1, "Stage 5c: QR encode failed")
resetSp(); Cpu.setX(cpu, 0, QR_BUF, 0); S44.qrcodegen_getSize(cpu)
local qrSize = Cpu.getW(cpu, 0)

local qrByteLen = (qrSize * qrSize + 7) // 8
local totalPayloadLen = b64EncLen + qrByteLen + vEncLen
zeroSpan(cpu, MQTT_PAY, totalPayloadLen + 16)
for i = 0, b64EncLen - 1 do
	Cpu.storeU8(cpu, MQTT_PAY + i, Cpu.loadU8(cpu, B64_ENC + i))
end
local bitIdx = 0
for y = 0, qrSize - 1 do
	for x = 0, qrSize - 1 do
		resetSp(); Cpu.setX(cpu, 0, QR_BUF, 0); Cpu.setW(cpu, 1, x); Cpu.setW(cpu, 2, y)
		S44.qrcodegen_getModule(cpu)
		if bit32.band(Cpu.getW(cpu, 0), 1) ~= 0 then
			local byteOff = b64EncLen + (bitIdx // 8)
			local bitOff = bitIdx % 8
			Cpu.storeU8(cpu, MQTT_PAY + byteOff, bit32.bor(Cpu.loadU8(cpu, MQTT_PAY + byteOff), bit32.lshift(1, bitOff)))
		end
		bitIdx += 1
	end
end
for i = 0, vEncLen - 1 do
	Cpu.storeU8(cpu, MQTT_PAY + b64EncLen + qrByteLen + i, Cpu.loadU8(cpu, MESH_VENC + i))
end
local origPayloadHash = fnv1aGuest(cpu, MQTT_PAY, totalPayloadLen)

zeroSpan(cpu, MQTT_OPT, 0xA0); zeroSpan(cpu, MQTT_WIRE, 4096)
local sp = MQTT_STR
local cidPtr = sp; sp = writeCString(cpu, sp, "sky_hybridv4_0352")
local topPtr = sp; sp = writeCString(cpu, sp, "sky/live/hybridv4/aot_uop_908")
Cpu.storeU8(cpu, MQTT_OPT + 0, 77); Cpu.storeU8(cpu, MQTT_OPT + 1, 81)
Cpu.storeU8(cpu, MQTT_OPT + 2, 84); Cpu.storeU8(cpu, MQTT_OPT + 3, 67)
Cpu.storeU8(cpu, MQTT_OPT + 8, 4)
writeMQTTString(cpu, MQTT_OPT + 0x10, cidPtr, 0, 0)
Cpu.storeU16(cpu, MQTT_OPT + 0x28, 60); Cpu.storeU8(cpu, MQTT_OPT + 0x2A, 1)

resetSp(); Cpu.setX(cpu, 0, MQTT_WIRE, 0); Cpu.setW(cpu, 1, 2048); Cpu.setX(cpu, 2, MQTT_OPT, 0)
S50.mqtt_serialize_connect_02A79044(cpu)
local connWireLen = Cpu.getW(cpu, 0)
local connWireHash = fnv1aGuest(cpu, MQTT_WIRE, connWireLen)

local topicStructVa = MQTT_OPT + 0xC0
writeMQTTString(cpu, topicStructVa, topPtr, 0, 0)
zeroSpan(cpu, MQTT_WIRE, 4096)
resetSp()
Cpu.storeU32(cpu, Cpu.getXOrSP(cpu, 31), totalPayloadLen)
Cpu.setX(cpu, 0, MQTT_WIRE, 0); Cpu.setW(cpu, 1, 4096); Cpu.setW(cpu, 2, 0); Cpu.setW(cpu, 3, 1)
Cpu.setW(cpu, 4, 1); Cpu.setW(cpu, 5, 0x0352); Cpu.setX(cpu, 6, topicStructVa, 0); Cpu.setX(cpu, 7, MQTT_PAY, 0)
S50.mqtt_serialize_publish_02A7A1E8(cpu)
local pubWireLen = Cpu.getW(cpu, 0)
local pubWireHash = fnv1aGuest(cpu, MQTT_WIRE, pubWireLen)

zeroSpan(cpu, MQTT_DES, 64)
resetSp()
Cpu.storeU32(cpu, Cpu.getXOrSP(cpu, 31), pubWireLen)
Cpu.setX(cpu, 0, MQTT_DES + 0, 0); Cpu.setX(cpu, 1, MQTT_DES + 4, 0)
Cpu.setX(cpu, 2, MQTT_DES + 8, 0); Cpu.setX(cpu, 3, MQTT_DES + 12, 0)
Cpu.setX(cpu, 4, MQTT_DES + 16, 0); Cpu.setX(cpu, 5, MQTT_DES + 40, 0)
Cpu.setX(cpu, 6, MQTT_DES + 48, 0); Cpu.setX(cpu, 7, MQTT_WIRE, 0)
S50.mqtt_deserialize_publish_02A7959C(cpu)
assert(Cpu.getW(cpu, 0) == 1, "Stage 5d: MQTT deserialize failed")
local desPayPtr = Cpu.loadU64(cpu, MQTT_DES + 40)
local desPayLen = Cpu.loadU32(cpu, MQTT_DES + 48)
assert(desPayLen == totalPayloadLen and fnv1aGuest(cpu, desPayPtr, desPayLen) == origPayloadHash, "Stage 5d: MQTT lossless mismatch")

emitU32(rtConsumed); emitU32(rtDirty); emitU32(rtStateHash)
emitU32(b64EncLen); emitU32(b64EncHash); emitU32(qrSize); emitU32(totalPayloadLen)
emitU32(origPayloadHash); emitU32(connWireLen); emitU32(connWireHash); emitU32(pubWireLen); emitU32(pubWireHash)

-- =========================================================================
-- Stage 6: 1P Sky Heavy-FP32/11-libm Lighting (#55) -> OpenSSL Crypto Envelope (#54)
-- =========================================================================
writeVec4(cpu, S55_ATMO + 0x20, 0.85, 0.92, 1.0, 1.0)
writeF32(cpu, S55_ATMO + 0x50, 0.35); writeF32(cpu, S55_ATMO + 0xC0, 1.25); writeF32(cpu, S55_ATMO + 0xC4, 0.75)
writeF32(cpu, S55_ATMO + 0x204, 0.65); writeF32(cpu, S55_ATMO + 0x208, 1.50)
writeVec4(cpu, S55_ATMO + 0x69430, 0.3, -0.7, 0.64, 0.0)
writeVec4(cpu, S55_ATMO + 0x69980, 0.9, 0.6, 0.4, 1.0)
writeVec4(cpu, S55_ATMO + 0x69A30, 0.25, 0.5, 0.85, 1.0)
writeF32(cpu, S55_ATMO + 0x69A40, 2.0)
for i = 0, 63 do
	local t = i / 63.0
	writeVec4(cpu, S55_ATMO + 0x69A50 + i * 16, 0.1 + 0.8 * t, 0.2 + 0.6 * t, 0.5 + 0.45 * t, 1.0)
end
writeVec4(cpu, S55_ATMO + 0x79BC0, 0.0, -6371000.0, 0.0, 6431000.0)

writeVec4(cpu, S55_V1, 0.0, 100.0, 0.0, 0.0); writeVec4(cpu, S55_V2, 0.3, 0.6, 0.74, 0.0)
resetSp(); Cpu.setX(cpu, 0, S55_ATMO, 0); Cpu.setX(cpu, 1, S55_V1, 0); Cpu.setX(cpu, 2, S55_V2, 0)
S55.sky_fp32_00FA0B6C(cpu)
local atmo0, atmo1, atmo2, atmo3 = cpu.q0[1], cpu.q1[1], cpu.q2[1], cpu.q3[1]

zeroSpan(cpu, S55_OBJ, 0x130)
writeVec4(cpu, S55_OBJ + 0xD0, 0.9, 0.3, 0.1, 1.0); writeVec4(cpu, S55_OBJ + 0xE0, 0.2, 0.8, 0.4, 1.0)
writeVec4(cpu, S55_OBJ + 0xF0, 0.1, 0.4, 0.9, 1.0); writeVec4(cpu, S55_OBJ + 0x100, 0.8, 0.7, 0.2, 1.0)
writeVec4(cpu, S55_OBJ + 0x110, 0.5, 0.2, 0.8, 1.0)
resetSp(); Cpu.setX(cpu, 0, S55_OBJ, 0)
cpu.q0[1] = f32Bits(0.5); cpu.q0[2] = f32Bits(2.0); cpu.q0[3] = f32Bits(1.0)
S55.sky_fp32_00F9B884(cpu)
local pal0, pal1, pal2 = cpu.q0[1], cpu.q1[1], cpu.q2[1]

writeVec4(cpu, S55_V1, 0.90, 0.35, 0.55, 1.0)
resetSp(); Cpu.setX(cpu, 0, S55_V1, 0); S55.sky_fp32_02976B10(cpu)
local hsv0, hsv1, hsv2 = cpu.q0[1], cpu.q1[1], cpu.q2[1]

resetSp()
cpu.q0[1] = f32Bits(0.2); cpu.q1[1] = f32Bits(0.7); cpu.q2[1] = f32Bits(0.6); cpu.q3[1] = 0
cpu.q0[2] = f32Bits(-0.5); cpu.q1[2] = f32Bits(0.3); cpu.q2[2] = f32Bits(0.8); cpu.q3[2] = 0
cpu.q0[3] = f32Bits(0.35)
S55.sky_fp32_01B0618C(cpu)
local arc0, arc1 = cpu.q0[1], cpu.q1[1]

local telemWords = { atmo0, atmo1, atmo2, atmo3, pal0, pal1, pal2, hsv0, hsv1, hsv2, arc0, arc1 }
for ti = 1, 12 do
	Cpu.storeU32(cpu, S55_TELEM + (ti - 1) * 4, telemWords[ti])
	emitU32(telemWords[ti])
end

-- Stage 6b (#54): OpenSSL BLAKE2s-256 -> SipHash-2-4 128-bit MAC over live MQTT_WIRE
zeroSpan(cpu, S54_CTX, 0x200); zeroSpan(cpu, S54_OUT, 0x100)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); S54.BLAKE2s_Init(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, MQTT_WIRE, 0); Cpu.setX(cpu, 2, pubWireLen, 0); S54.BLAKE2s_Update(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, S55_TELEM, 0); Cpu.setX(cpu, 2, 48, 0); S54.BLAKE2s_Update(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_OUT, 0); Cpu.setX(cpu, 1, S54_CTX, 0); S54.BLAKE2s_Final(cpu)
for wi = 0, 7 do
	local w = Cpu.loadU32(cpu, S54_OUT + wi * 4)
	emitU32(w)
	if wi < 4 then
		Cpu.storeU32(cpu, S54_KEY + wi * 4, w)
	end
end

zeroSpan(cpu, S54_CTX, 0x100); zeroSpan(cpu, S54_OUT, 0x40)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, 16, 0); S54.SipHash_set_hash_size(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, S54_KEY, 0); Cpu.setW(cpu, 2, 2); Cpu.setW(cpu, 3, 4); S54.SipHash_Init(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, MQTT_WIRE, 0); Cpu.setX(cpu, 2, pubWireLen, 0); S54.SipHash_Update(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, S54_OUT, 0); Cpu.setX(cpu, 2, 16, 0); S54.SipHash_Final(cpu)
for wi = 0, 3 do
	emitU32(Cpu.loadU32(cpu, S54_OUT + wi * 4))
end

-- Stage 6c (#54): OpenSSL WHIRLPOOL-512 over S55_TELEM (48 B, exercising 16 KiB .rodata T-box!)
zeroSpan(cpu, S54_CTX, 0x200); zeroSpan(cpu, S54_OUT, 0x100)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); S54.WHIRLPOOL_Init(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, S55_TELEM, 0); Cpu.setX(cpu, 2, 48, 0); S54.WHIRLPOOL_Update(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_OUT, 0); Cpu.setX(cpu, 1, S54_CTX, 0); S54.WHIRLPOOL_Final(cpu)
for wi = 0, 15 do
	emitU32(Cpu.loadU32(cpu, S54_OUT + wi * 4))
end

-- =========================================================================
-- Stage 7: Live Tier-2 Cold-uOp-VM (#56 + #57 + #58 v2 + #59 6-Domain v2) + 4-Way Hybrid Interop ->
--          Tier-1 AOT-Hot OpenSSL BLAKE2b-512 (#54) Cryptographic Seal!
-- =========================================================================
local function buildUopSeedBank(fvals: { number }): buffer
	local buf = buffer.create(UOP_BANK_BYTES)
	for slot = 0, 7 do
		local baseOff: number = slot * 0x800
		local nxtPtr: number = UOP_OBJ + ((slot + 1) % 8) * 0x800
		for off = 0, 0x800 - 8, 8 do
			if (off % 0x20) == 0 then
				buffer.writeu32(buf, baseOff + off, nxtPtr)
				buffer.writeu32(buf, baseOff + off + 4, 0)
			else
				local idx0: number = (slot + (off // 8)) % 8 + 1
				local idx1: number = (slot + (off // 8) + 3) % 8 + 1
				buffer.writeu32(buf, baseOff + off, Float754.f32ToBits(fvals[idx0]))
				buffer.writeu32(buf, baseOff + off + 4, Float754.f32ToBits(fvals[idx1]))
			end
		end
	end
	return buf
end

local uopSeedBankS56: buffer = buildUopSeedBank({ 1.25, -0.75, 2.5, 0.5, 0.125, -1.5, 3.0, 0.25 })
local uopSeedBankS57: buffer = buildUopSeedBank({ 0.5, 0.25, 0.75, 0.375, 0.125, -0.25, 0.625, 0.875 })
local uopSeedXS56: { number } = {
	UOP_OBJ + 0 * 0x800, UOP_OBJ + 1 * 0x800, 3, UOP_OBJ + 2 * 0x800,
	4, UOP_OBJ + 3 * 0x800, 2, UOP_OBJ + 4 * 0x800,
}
local uopSeedSS56: { number } = {
	Float754.f32ToBits(0.75), Float754.f32ToBits(-1.25), Float754.f32ToBits(2.5), Float754.f32ToBits(0.5),
	Float754.f32ToBits(1.5), Float754.f32ToBits(-0.25), Float754.f32ToBits(3.25), Float754.f32ToBits(0.125),
}
local uopSeedXS57: { number } = {
	UOP_OBJ + 0 * 0x800, UOP_OBJ + 1 * 0x800, UOP_OBJ + 2 * 0x800, UOP_OBJ + 3 * 0x800,
	UOP_OBJ + 4 * 0x800, UOP_OBJ + 5 * 0x800, UOP_OBJ + 6 * 0x800, UOP_OBJ + 7 * 0x800,
}
local uopSeedSS57: { number } = {
	Float754.f32ToBits(0.25), Float754.f32ToBits(0.5), Float754.f32ToBits(0.75), Float754.f32ToBits(0.125),
	Float754.f32ToBits(0.375), Float754.f32ToBits(0.625), Float754.f32ToBits(0.875), Float754.f32ToBits(0.5),
}

local stage7Words: { number } = {}
local function seedUopCase(isS56: boolean)
	local bank = if isS56 then uopSeedBankS56 else uopSeedBankS57
	local xs = if isS56 then uopSeedXS56 else uopSeedXS57
	local ss = if isS56 then uopSeedSS56 else uopSeedSS57
	buffer.copy(mem.buf, UOP_OBJ_OFF, bank, 0, UOP_BANK_BYTES)
	Cpu.resetRegisters(cpu, SP_INIT, 0)
	for r = 0, 7 do
		Cpu.setX(cpu, r, xs[r + 1], 0)
		Cpu.setS(cpu, r, ss[r + 1])
	end
end
local function recordUopCase()
	assert(cpu.spLo == SP_INIT and cpu.spHi == 0, "Stage 7: SP imbalance")
	local x0l, x0h = Cpu.getX(cpu, 0)
	local x1l, x1h = Cpu.getX(cpu, 1)
	local d0l, d0h = Cpu.getD(cpu, 0)
	local d1l, d1h = Cpu.getD(cpu, 1)
	table.insert(stage7Words, x0l); table.insert(stage7Words, x0h)
	table.insert(stage7Words, x1l); table.insert(stage7Words, x1h)
	table.insert(stage7Words, d0l); table.insert(stage7Words, d0h)
	table.insert(stage7Words, d1l); table.insert(stage7Words, d1h)
	table.insert(stage7Words, fnv1aWords(mem.buf, UOP_OBJ_OFF, UOP_BANK_BYTES))
end

-- 7a (#56): 24 stratified 1P Sky Tier-2 Cold-uOp-VM FDEs spanning 0x00DF..0x025B
local S56_SAMPLE_RVAS: { number } = {
	0x00DF2140, 0x00E472EC, 0x00EAEDE8, 0x00F1580C, 0x00FAA99C, 0x010E4F10,
	0x0118577C, 0x0121D140, 0x012735EC, 0x012BB340, 0x013E1078, 0x014BD6A0,
	0x01575BD0, 0x01605D2C, 0x01700880, 0x017A1A94, 0x018954A8, 0x01968B98,
	0x01A35748, 0x01B1AC80, 0x01C75C14, 0x01DFD840, 0x01F70F94, 0x025BED24,
}
for i = 1, #S56_SAMPLE_RVAS do
	seedUopCase(true)
	UopVm.execute(vm, cpu, S56_SAMPLE_RVAS[i], 12000)
	recordUopCase()
end

-- 7b (#57): 10 Cold -> Cold multi-function call graphs via VM retStack (max depth 20!)
local S57_CG_SAMPLE: { number } = {
	0x00E339F8, 0x01168D88, 0x01288640, 0x01544A18, 0x0164B9B4,
	0x01988764, 0x01BB88F8, 0x01D7C368, 0x02379E68, 0x025D4E74,
}
for i = 1, #S57_CG_SAMPLE do
	seedUopCase(false)
	UopVm.execute(vm, cpu, S57_CG_SAMPLE[i], 12000)
	recordUopCase()
end

-- 7c (#57): 10 Cold -> Bionic libm + 6 Cold -> libc_pure live bridge calls
local S57_BRIDGE_SAMPLE: { number } = {
	0x00F9BBE0, 0x00FD4EB4, 0x01230818, 0x012A14E0, 0x01373910,
	0x014B8400, 0x015A23F4, 0x015C712C, 0x0178F410, 0x022C37F4,
	0x00FF1268, 0x00FF6F10, 0x012512BC, 0x015F8864, 0x01D9A8CC, 0x0247D320,
}
for i = 1, #S57_BRIDGE_SAMPLE do
	seedUopCase(false)
	UopVm.execute(vm, cpu, S57_BRIDGE_SAMPLE[i], 12000)
	recordUopCase()
end

-- 7d (#57): Real mounted .data.rel.ro C++ Vtables -> AOT-Hot callIndirect/tailCallIndirect -> coldFallback!
local S57_VTBL_SLOTS: { { number } } = {
	{ 0x02CAA908, 0x012A27E8 },
	{ 0x02CAA910, 0x012A152C },
	{ 0x02D4EB60, 0x01DFD688 },
	{ 0x02D4EB68, 0x01E06734 },
	{ 0x02C62538, 0x00E17DA0 },
}
for i = 1, #S57_VTBL_SLOTS do
	local vVa = S57_VTBL_SLOTS[i][1]
	local expRva = S57_VTBL_SLOTS[i][2]
	local pLo, pHi = Cpu.loadU64(cpu, vVa)
	assert(pLo == expRva and pHi == 0, "Stage 7d: Real .data.rel.ro vtable pointer mismatch")
	seedUopCase(false)
	Cpu.callIndirect(cpu, pLo, pHi, 0x02DEAD10, 0)
	recordUopCase()
end

-- Tail-call indirect (`BR`) from AOT-Hot into Cold-uOp-VM preserving caller X30 untouched!
seedUopCase(false)
Cpu.setX(cpu, 30, 0x02DEAD04, 0)
Cpu.tailCallIndirect(cpu, 0x012A27E8, 0)
local tailLrLo, tailLrHi = Cpu.getX(cpu, 30)
assert(tailLrLo == 0x02DEAD04 and tailLrHi == 0, "Stage 7d: tailCallIndirect X30 preservation failed!")
recordUopCase()


-- 7d2 (#58 LZSS v2): 7 v1.1-exercising FDEs + 8 Cold->Cold BL Callers (15 vectors!)
local S58_V11_AND_CG_SAMPLE: { number } = {
	0x00E162D8, 0x0159AEB8, 0x01905370, 0x01BD40C4, 0x01DD243C, 0x028D27A8, 0x029FC520,
	0x00E83A1C, 0x01186188, 0x012DEC2C, 0x015D8480, 0x019FE3C4, 0x01BD7050, 0x02005EF0, 0x02976578,
}
for i = 1, #S58_V11_AND_CG_SAMPLE do
	seedUopCase(false)
	UopVm.execute(vm, cpu, S58_V11_AND_CG_SAMPLE[i], 20000)
	recordUopCase()
end

-- 7d3 (#59 LZSS v2): 17 6-Domain Cold->Cold CG + Bionic libm + libc/libcxx direct roots!
local S59_DIRECT_SAMPLE: { number } = {
	0x014D444C, 0x014D4638, 0x01C0EC98,
	0x029213EC, 0x012A296C, 0x012A2B40, 0x0178FF00,
	0x0250AC64, 0x011E1598, 0x00FB1CAC, 0x02A39E60, 0x017D1940,
	0x01A86414, 0x0143069C, 0x01A35694, 0x00FEEC80, 0x01A8237C,
}
for i = 1, #S59_DIRECT_SAMPLE do
	seedUopCase(false)
	UopVm.execute(vm, cpu, S59_DIRECT_SAMPLE[i], 20000)
	recordUopCase()
end

-- 7d4 (#59 LZSS v2): 12 Real Mounted .data.rel.ro C++ Vtable Dispatches Spanning ALL 6 Sky Gameplay Domains (2/domain)!
local S59_VTBL_SLOTS: { { number } } = {
	{ 0x02CC19D0, 0x013F3C54 }, -- AUDIO_EVENT_LOGIC_VS_FMOD_BOUNDARY #1
	{ 0x02CC1AA8, 0x013F4AF4 }, -- AUDIO_EVENT_LOGIC_VS_FMOD_BOUNDARY #2
	{ 0x02C9A270, 0x010F29E8 }, -- AVATAR_ENERGY_FLIGHT_HEALTH #1
	{ 0x02CAA760, 0x012A2904 }, -- AVATAR_ENERGY_FLIGHT_HEALTH #2
	{ 0x02C95CC8, 0x00F8A5B8 }, -- ECONOMY_WAX_CANDLE_COLLECTIBLES #1
	{ 0x02CC57B0, 0x0144EAA4 }, -- ECONOMY_WAX_CANDLE_COLLECTIBLES #2
	{ 0x02C9DB70, 0x01175434 }, -- LEVEL_PORTAL_WORLD_STATE #1
	{ 0x02C9DC10, 0x01175E9C }, -- LEVEL_PORTAL_WORLD_STATE #2
	{ 0x02C9A680, 0x010F42B0 }, -- LOCOMOTION_RAIL_PHYSICS_TRANSFORM #1
	{ 0x02CBAC70, 0x01376F88 }, -- LOCOMOTION_RAIL_PHYSICS_TRANSFORM #2
	{ 0x02C746A8, 0x00E6A940 }, -- SPIRIT_QUEST_EMOTE_SOCIAL #1
	{ 0x02C747E8, 0x00E6B29C }, -- SPIRIT_QUEST_EMOTE_SOCIAL #2
}
for i = 1, #S59_VTBL_SLOTS do
	local vVa = S59_VTBL_SLOTS[i][1]
	local expRva = S59_VTBL_SLOTS[i][2]
	local pLo, pHi = Cpu.loadU64(cpu, vVa)
	assert(pLo == expRva and pHi == 0, "Stage 7d4: Real .data.rel.ro 6-domain vtable mismatch")
	seedUopCase(false)
	Cpu.callIndirect(cpu, pLo, pHi, 0x02DEAD59, 0)
	recordUopCase()
end

-- Second tailCallIndirect (`BR`) into SLICE_59 LZSS v2 Cold-uOp-VM preserving caller X30 untouched!
seedUopCase(false)
Cpu.setX(cpu, 30, 0x02BEEF59, 0)
Cpu.tailCallIndirect(cpu, 0x013F3C54, 0)
local tail2Lo, tail2Hi = Cpu.getX(cpu, 30)
assert(tail2Lo == 0x02BEEF59 and tail2Hi == 0, "Stage 7d4: S59 tailCallIndirect X30 preservation failed!")
recordUopCase()


-- =========================================================================
-- Stage 8 (#60 Binary-Completion Final NEON + .init_array + #61 3-Shard Sweep!)
-- =========================================================================
local function zeroS60PartA()
	buffer.fill(mem.buf, S60_PART_A_OFF, 0, 0x20000)
end
local function packS60PartA(memVa: number, memLen: number)
	assert(cpu.spLo == SP_INIT and cpu.spHi == 0, "Stage 8a: SP imbalance")
	local x0l, x0h = Cpu.getX(cpu, 0)
	local x1l, x1h = Cpu.getX(cpu, 1)
	local d0l, d0h = Cpu.getD(cpu, 0)
	local d1l, d1h = Cpu.getD(cpu, 1)
	table.insert(stage7Words, x0l); table.insert(stage7Words, x0h)
	table.insert(stage7Words, x1l); table.insert(stage7Words, x1h)
	table.insert(stage7Words, d0l); table.insert(stage7Words, d0h)
	table.insert(stage7Words, d1l); table.insert(stage7Words, d1h)
	table.insert(stage7Words, fnv1aGuest(cpu, memVa, memLen))
end

-- 8a (#60 Part A): ALL 7/7 final binary-completion NEON roots (ssra, uhadd, uqsub, umlsl/umlsl2, mls)!
zeroS60PartA()
for m = 0, 19 do
	Cpu.storeU64(cpu, S60_PART_A + 0x38 + m * 8, S60_PART_A + 0x4000 + m * 0x400, 0)
end
local s60MipDims: { number } = { 32, 16, 8, 4, 2, 1, 1, 1 }
for m = 0, 7 do
	local d: number = s60MipDims[m + 1]
	Cpu.storeU32(cpu, S60_PART_A + 0xD8 + m * 4, d)
	Cpu.storeU32(cpu, S60_PART_A + 0xD8 + 0x50 + m * 4, d)
	writeF32(cpu, S60_PART_A + 0xD8 + 0xA0 + m * 4, d)
	writeF32(cpu, S60_PART_A + 0xD8 + 0xF0 + m * 4, d)
end
Cpu.storeU32(cpu, S60_PART_A + 0xD8 + 0x140, 6)
for i = 0, (0x2000 // 4) - 1 do
	writeF32(cpu, S60_PART_A + 0x4000 + i * 4, 0.25 + ((i * 7) % 31) * 0.02)
end
writeVec4(cpu, S60_PART_A + 0x1000, -0.5, -0.25, 0.0, 0.125)
writeVec4(cpu, S60_PART_A + 0x1020, 0.25, 0.5, 0.75, 0.625)
writeVec4(cpu, S60_PART_A + 0x1040, -0.5, 0.0, -0.25, 0.1)
writeVec4(cpu, S60_PART_A + 0x1060, 0.5, 0.4, 0.6, 0.8)
writeVec4(cpu, S60_PART_A + 0x2000, 0.3, 0.6, 0.45, 0.9)
resetSp()
Cpu.setX(cpu, 0, S60_PART_A, 0); Cpu.setX(cpu, 1, S60_PART_A + 0x1000, 0)
Cpu.setX(cpu, 2, S60_PART_A + 0x1020, 0); Cpu.setX(cpu, 3, S60_PART_A + 0x1040, 0)
Cpu.setX(cpu, 4, S60_PART_A + 0x1060, 0); Cpu.setX(cpu, 5, S60_PART_A + 0x2000, 0)
Cpu.setX(cpu, 6, S60_PART_A + 0x2020, 0)
UopVm.execute(vm, cpu, 0x028B281C, 200000)
packS60PartA(S60_PART_A + 0x2000, 0x100)

zeroS60PartA()
for i = 0, 4 * 128 - 1 do Cpu.storeU8(cpu, S60_PART_A + i, bit32.band(i * 37 + 13, 0xFF)) end
resetSp()
Cpu.setX(cpu, 0, S60_PART_A, 0); Cpu.setX(cpu, 1, 128, 0); Cpu.setX(cpu, 2, 4, 0); Cpu.setX(cpu, 3, 4, 0)
Cpu.setX(cpu, 4, 1, 0); Cpu.setX(cpu, 5, 32, 0); Cpu.setX(cpu, 6, 3, 0); Cpu.setX(cpu, 7, S60_PART_A + 0x2000, 0)
UopVm.execute(vm, cpu, 0x029FF334, 200000)
packS60PartA(S60_PART_A + 0x2000, 0x400)

local S60_UQ_RVAS: { number } = { 0x02A70A60, 0x02A730E4, 0x02A74868 }
for _, rva in ipairs(S60_UQ_RVAS) do
	zeroS60PartA()
	for off = 0, 0x3FFC, 4 do Cpu.storeU32(cpu, S60_PART_A + off, bit32.band(0x7FFF0000 + off * 17, 0xFFFFFFFF)) end
	Cpu.storeU32(cpu, S60_PART_A + 0x4000, 0x80020000); Cpu.storeU32(cpu, S60_PART_A + 0x4004, 0)
	Cpu.storeU64(cpu, S60_PART_A + 0x4008, S60_PART_A + 0x8000, 0); Cpu.storeU32(cpu, S60_PART_A + 0x4018, 0)
	resetSp()
	Cpu.setX(cpu, 0, S60_PART_A, 0); Cpu.setX(cpu, 1, S60_PART_A + 0x8000, 0)
	Cpu.setX(cpu, 2, S60_PART_A + 0x9000, 0); Cpu.setX(cpu, 3, 0, 0)
	UopVm.execute(vm, cpu, rva, 200000)
	packS60PartA(S60_PART_A, 0x4000)
end

zeroS60PartA()
for i = 0, 255 do
	Cpu.storeU8(cpu, S60_PART_A + 0x100 + i, bit32.band(i * 53 + 7, 0xFF))
	Cpu.storeU8(cpu, S60_PART_A + 0x200 + i, bit32.band(i * 97 + 29, 0xFF))
end
resetSp()
Cpu.setX(cpu, 0, S60_PART_A, 0); Cpu.setX(cpu, 1, S60_PART_A + 0x100, 0); Cpu.setX(cpu, 2, S60_PART_A + 0x200, 0)
UopVm.execute(vm, cpu, 0x02B9EED4, 200000)
packS60PartA(S60_PART_A, 0x100)

zeroS60PartA()
Cpu.storeU32(cpu, S60_PART_A, 0); Cpu.storeU32(cpu, S60_PART_A + 4, 0)
Cpu.storeU64(cpu, S60_PART_A + 8, S60_PART_A + 0x100, 0)
Cpu.storeU32(cpu, S60_PART_A + 0x114, 16)
Cpu.storeU64(cpu, S60_PART_A + 0x118, S60_PART_A + 0x200, 0)
for i = 0, 255 do Cpu.storeU8(cpu, S60_PART_A + 0x200 + i, bit32.band(i * 23 + 11, 0xFF)) end
resetSp()
Cpu.setX(cpu, 0, S60_PART_A, 0)
UopVm.execute(vm, cpu, 0x02BE6A44, 200000)
packS60PartA(S60_PART_A, 0x300)

-- 8b (#60 Part B): 24 brand-new .init_array ctors calling Tier-1 AOT-Hot S47 helpers!
local S60_CTOR_SAMPLE: { number } = {
	0x00DD7888, 0x00FECC58, 0x0149EF2C, 0x02A43FF8, 0x02A4F158, 0x0297A734, 0x0297E288, 0x02A17DA0,
	0x02A40B80, 0x02A5D090, 0x023C47F4, 0x026016E4, 0x02986B54, 0x017D6BD0, 0x0295627C, 0x029EEDFC,
	0x02A5E524, 0x01CA34E4, 0x029D63AC, 0x02A59778, 0x018AF604, 0x01A86F54, 0x01D63C90, 0x01DBC4C8,
}
for i = 1, #S60_CTOR_SAMPLE do
	resetSp()
	UopVm.execute(vm, cpu, S60_CTOR_SAMPLE[i], 200000)
	assert(cpu.spLo == SP_INIT and cpu.spHi == 0, "Stage 8b: SP imbalance")
	local x0l = Cpu.getX(cpu, 0)
	table.insert(stage7Words, x0l)
	table.insert(stage7Words, Cpu.getAtExitCount(cpu))
end

-- 8c (#61 3-Shard Sweep): 36 stratified P0 1P Sky FDEs across ALL 3 shards (12/shard)!
local uopSeedXS61: { number } = {
	UOP_OBJ, UOP_OBJ + 0x800, UOP_OBJ + 0x1000, UOP_OBJ + 0x1800, 4, 2, 1, 0,
}
local uopSeedSS61: { number } = {
	0x3F000000, 0x3E800000, 0x3F400000, 0x3EC00000, 0x3F800000, 0x3E000000, 0xBF000000, 0x3FA00000,
}
local S61_SHARD_SAMPLE: { number } = {
	0x00DDD284, 0x00F3A40C, 0x01204C28, 0x014AA200, 0x01725E04, 0x019F7924,
	0x01C2DB48, 0x01E0FDC4, 0x0200FB84, 0x024DEFAC, 0x026CC648, 0x0286AB84,
	0x00DD994C, 0x00F68BFC, 0x012DF77C, 0x01502F24, 0x0182849C, 0x01AE47D0,
	0x01D18040, 0x01F6E7C8, 0x02385ED0, 0x02578678, 0x027581A8, 0x028539D4,
	0x00DD8910, 0x00F6D98C, 0x012BA194, 0x014F2328, 0x017A9A8C, 0x01A5523C,
	0x01CA4DFC, 0x01E951AC, 0x0204DFC0, 0x024B7528, 0x026962B4, 0x0282EB6C,
}
for i = 1, #S61_SHARD_SAMPLE do
	buffer.copy(mem.buf, UOP_OBJ_OFF, uopSeedBankS57, 0, UOP_BANK_BYTES)
	Cpu.resetRegisters(cpu, SP_INIT, 0)
	for r = 0, 7 do
		Cpu.setX(cpu, r, uopSeedXS61[r + 1], 0)
		Cpu.setS(cpu, r, uopSeedSS61[r + 1])
	end
	Cpu.setX(cpu, 8, UOP_OBJ + 0x3800, 0)
	UopVm.execute(vm, cpu, S61_SHARD_SAMPLE[i], 20000)
	recordUopCase()
end


-- =========================================================================
-- Stage 9 (#63 Pure .init_array + TypeInfo + 6-Domain/Vtable BLR + #62 6-Shard 12,000-FDE Sweep!)
-- =========================================================================
local function runStage9()
	-- Unlatch writable ELF `.data`/`.bss` pages (>= 0x02DFA000) before Stage 9a `.init_array` ctors
	local mutPages: { number } = {
		0x02DFC000, 0x02DFD000, 0x02DFE000, 0x02DFF000, 0x02E00000, 0x02E01000, 0x02E02000, 0x02E03000, 0x02F3D000, 0x02F3E000,
		0x02F3F000, 0x02F40000, 0x02F41000, 0x02F42000, 0x02F43000, 0x02F44000, 0x02F45000, 0x02F46000, 0x02F47000, 0x02F48000,
		0x02F49000, 0x02F4A000, 0x02F4B000, 0x02F4C000, 0x02F4D000, 0x02F4E000, 0x02F4F000, 0x02F50000, 0x02F51000, 0x02F52000,
		0x02F53000, 0x02F54000, 0x02F55000, 0x02F56000, 0x02F57000, 0x02F58000, 0x02F59000, 0x02F5A000, 0x02F5B000, 0x02F5C000,
		0x02F5D000, 0x02F5E000, 0x02F5F000, 0x02F60000, 0x02F61000, 0x02F62000, 0x02F63000, 0x02F64000, 0x02F65000, 0x02F66000,
		0x02F67000, 0x02F68000, 0x02F69000, 0x02F6A000, 0x02F9B000, 0x02F9C000, 0x02F9D000, 0x02F9E000, 0x02F9F000, 0x02FA0000,
		0x02FA1000, 0x02FA2000, 0x02FA3000, 0x02FA4000, 0x02FA5000, 0x02FA6000, 0x02FA7000, 0x02FA8000, 0x02FA9000, 0x02FAA000,
		0x02FAB000, 0x02FAC000, 0x02FAD000, 0x02FAE000, 0x02FAF000, 0x02FB0000, 0x02FB1000, 0x02FB2000, 0x02FB3000, 0x02FB4000,
		0x02FB5000, 0x02FB6000, 0x02FB7000, 0x02FB8000, 0x02FB9000, 0x02FBA000, 0x02FBB000, 0x02FBC000, 0x02FBD000, 0x02FBE000,
		0x02FBF000, 0x02FC0000, 0x02FC1000, 0x02FC2000, 0x02FC3000, 0x02FC4000, 0x02FC5000, 0x02FC6000, 0x02FC7000, 0x02FC8000,
		0x02FC9000, 0x02FCA000, 0x02FCB000, 0x02FCC000, 0x02FCD000, 0x02FCE000, 0x02FCF000, 0x02FD0000, 0x02FD1000, 0x02FD2000,
		0x02FD3000, 0x02FD4000, 0x02FD5000, 0x02FD6000, 0x02FD7000, 0x02FD8000, 0x02FD9000, 0x02FDA000, 0x02FDB000, 0x02FDC000,
		0x02FDD000, 0x02FDE000, 0x02FDF000, 0x02FE0000, 0x02FE1000, 0x02FE2000, 0x02FE3000, 0x02FE4000, 0x02FE5000, 0x02FE6000,
		0x02FE7000, 0x02FE8000, 0x02FE9000, 0x02FEA000, 0x02FEB000, 0x02FEC000, 0x02FED000, 0x02FEE000, 0x02FEF000, 0x02FF0000,
		0x02FF1000, 0x02FF2000, 0x02FF3000, 0x02FF4000, 0x02FF5000, 0x02FF6000, 0x02FF7000, 0x02FF8000, 0x02FF9000, 0x02FFA000,
		0x02FFB000, 0x02FFC000, 0x02FFD000, 0x02FFE000, 0x02FFF000, 0x03000000, 0x03001000, 0x03002000, 0x03003000, 0x03004000,
		0x03005000, 0x03006000, 0x03007000, 0x03008000, 0x03009000, 0x0300A000, 0x0300B000, 0x0300C000, 0x0300D000, 0x0308B000,
		0x0308C000, 0x0308D000, 0x0308E000, 0x0308F000, 0x03090000, 0x03091000, 0x03092000, 0x03093000, 0x03094000, 0x03095000,
		0x03096000, 0x03097000, 0x03098000, 0x03099000, 0x0309A000, 0x0309B000, 0x0309C000, 0x0309D000, 0x0309E000, 0x0309F000,
		0x030A0000, 0x030A1000, 0x030A2000, 0x030A3000, 0x030A4000, 0x030A5000, 0x030A6000, 0x030A7000, 0x030A8000, 0x030A9000,
		0x030AA000, 0x030AB000, 0x030AC000, 0x030AD000, 0x030AE000, 0x030AF000, 0x030B0000, 0x030B1000, 0x030B2000, 0x030B3000,
		0x030B4000, 0x030B5000, 0x030B6000, 0x030B7000, 0x03118000, 0x03119000, 0x03126000, 0x03127000, 0x03128000, 0x03129000,
		0x0312A000, 0x0312B000, 0x0312C000, 0x0312D000, 0x0312E000, 0x0312F000, 0x03130000, 0x03131000, 0x03132000, 0x03133000,
		0x03134000, 0x03135000, 0x03136000, 0x03137000, 0x03138000, 0x03139000, 0x0313A000, 0x0313B000, 0x0313C000, 0x0313D000,
		0x0313E000, 0x0313F000, 0x03140000, 0x03141000, 0x03142000, 0x03143000, 0x03144000, 0x03145000, 0x03146000, 0x03147000,
		0x03148000, 0x03149000, 0x0314A000, 0x0314B000, 0x0314C000, 0x0314D000, 0x0314E000, 0x0314F000, 0x03150000, 0x03151000,
		0x03152000, 0x03153000, 0x03154000, 0x03155000, 0x03156000, 0x03157000, 0x03158000, 0x03159000, 0x0315A000, 0x0315B000,
		0x0315C000, 0x0315D000, 0x0315E000, 0x0315F000, 0x03160000, 0x03161000, 0x03165000, 0x03166000, 0x03167000, 0x03168000,
		0x03169000, 0x0316A000, 0x0316B000, 0x0316C000, 0x0316D000, 0x0316E000, 0x0316F000, 0x03170000, 0x03171000, 0x03172000,
		0x03173000, 0x03174000, 0x03175000, 0x03176000, 0x03177000, 0x03178000, 0x03179000, 0x0317A000, 0x0317B000, 0x0317C000,
		0x0317D000, 0x0317E000, 0x0317F000, 0x03182000, 0x03183000, 0x03184000, 0x03185000, 0x03186000, 0x03187000, 0x03188000,
		0x03189000, 0x0318A000, 0x0318B000, 0x0318C000, 0x0318D000, 0x0318E000, 0x0318F000, 0x03190000, 0x03191000, 0x03192000,
		0x03193000, 0x03194000, 0x03195000, 0x03196000, 0x03197000, 0x031A0000, 0x031A1000, 0x031A2000, 0x031A3000, 0x031A4000,
		0x031A5000, 0x033A5000, 0x033A6000, 0x033A7000, 0x033A8000, 0x033A9000, 0x033AA000, 0x033AB000, 0x033AC000, 0x033AD000,
		0x033AE000, 0x033AF000, 0x033B0000, 0x033B1000, 0x033B2000, 0x033B3000, 0x033B4000, 0x033B5000, 0x033B6000, 0x033B7000,
		0x033B8000, 0x033B9000, 0x033BA000, 0x033BB000, 0x033BC000, 0x033BD000, 0x033BE000, 0x033BF000, 0x033C0000, 0x033C1000,
		0x033C2000, 0x033C3000, 0x033C4000, 0x033C5000, 0x033C6000, 0x033C7000, 0x033C8000, 0x033C9000, 0x033CA000, 0x033CB000,
		0x033CC000, 0x033CD000, 0x033CE000, 0x033CF000, 0x033D0000, 0x033D1000, 0x033D2000, 0x033D3000, 0x033D4000, 0x033D5000,
		0x033D6000, 0x033D7000, 0x033D8000, 0x033D9000, 0x033DA000, 0x033DB000, 0x033DC000, 0x033DD000, 0x033DE000, 0x033DF000,
		0x033E0000, 0x033E1000, 0x033E2000, 0x033E3000, 0x033E4000, 0x033E5000, 0x033E6000, 0x033E7000, 0x033E8000, 0x033E9000,
		0x033EA000, 0x033EB000, 0x033EC000, 0x033ED000, 0x033EE000, 0x033EF000, 0x033F0000, 0x033F1000, 0x033F2000, 0x033F3000,
		0x033F4000, 0x033F5000, 0x033F6000, 0x033F7000, 0x033F8000, 0x033F9000, 0x033FA000, 0x033FB000, 0x033FC000, 0x033FD000,
		0x033FE000, 0x033FF000, 0x03400000, 0x03401000, 0x03402000, 0x03403000, 0x03404000, 0x03405000, 0x03406000, 0x03407000,
		0x03408000, 0x03409000, 0x0340A000, 0x0340B000, 0x0340C000, 0x0340D000, 0x0340E000, 0x0340F000, 0x03410000, 0x03411000,
		0x03412000, 0x03413000, 0x03414000, 0x03415000, 0x03416000, 0x03417000, 0x03418000, 0x03419000, 0x0341A000, 0x0341B000,
		0x0341C000, 0x0341D000, 0x0341E000, 0x0341F000, 0x03420000, 0x03421000, 0x03422000, 0x03423000, 0x03424000, 0x03425000,
		0x03426000, 0x03427000, 0x03449000, 0x0344A000, 0x0344B000, 0x0344C000, 0x0344D000, 0x0344E000, 0x0344F000, 0x03450000,
		0x03451000, 0x03452000, 0x03453000, 0x03454000, 0x03455000, 0x03456000, 0x03457000, 0x03458000, 0x03459000, 0x0345A000,
		0x0345B000, 0x0345C000, 0x0345D000, 0x0345E000, 0x0345F000, 0x03460000, 0x03461000, 0x03462000, 0x03463000, 0x03464000,
		0x03465000, 0x03466000, 0x03467000, 0x03468000, 0x03469000, 0x0346A000, 0x0346B000, 0x0346C000, 0x0346D000, 0x0346E000,
		0x0346F000, 0x03470000, 0x03471000, 0x03472000, 0x03473000, 0x03474000, 0x03475000, 0x03476000, 0x03477000, 0x03478000,
		0x03479000, 0x0347A000, 0x0347B000, 0x0347C000, 0x0347D000, 0x0347E000, 0x0347F000, 0x03480000, 0x03484000, 0x03485000,
		0x03486000, 0x03487000, 0x03488000, 0x03489000, 0x0348A000, 0x0348B000, 0x0348C000, 0x0348D000, 0x034A5000, 0x034A6000,
		0x034A7000, 0x034A8000, 0x034A9000, 0x034AC000, 0x034AD000, 0x034AE000, 0x034AF000, 0x034B0000, 0x034B1000, 0x034B2000,
		0x034B3000, 0x034B4000, 0x034B5000, 0x034B6000, 0x034B7000, 0x034B8000, 0x034B9000, 0x034BC000, 0x034BD000, 0x034BE000,
		0x034BF000, 0x034C0000, 0x034C2000, 0x034D0000, 0x034D1000, 0x034D2000, 0x034D5000, 0x034D6000, 0x034DD000, 0x034DF000,
		0x034E0000, 0x034E1000, 0x034E2000, 0x034E4000, 0x034E5000, 0x034E6000, 0x034E8000, 0x034E9000, 0x03502000, 0x03503000,
		0x03504000, 0x03505000, 0x03506000, 0x03507000, 0x03508000, 0x03509000, 0x0350A000, 0x0350B000, 0x0350C000, 0x0350D000,
		0x0350E000, 0x0350F000, 0x03510000, 0x03511000, 0x03512000, 0x03513000, 0x03514000, 0x0351B000, 0x0351C000, 0x0362D000,
		0x0362E000, 0x0362F000, 0x03630000, 0x03631000, 0x03632000, 0x037C5000,
	}
	for _, pg in ipairs(mutPages) do
		if cpu.elfPages[pg] ~= nil then
			cpu.elfReadOnlyPages[pg] = false
		end
	end

	-- 9a (#63 Part A): 32 brand-new `.init_array` ctors + 12 `GetTypeInfo()` reflection accessors!
	local s63Ctors: { number } = {
		0x00D6743C, 0x00E51CA4, 0x00E7974C, 0x00EEF7AC, 0x00F78FE0, 0x00F8E7AC, 0x00FA5FB4, 0x00FB5200,
		0x00FC06D8, 0x00FF3A5C, 0x010F2C0C, 0x010F440C, 0x0117F908, 0x01222698, 0x01241C04, 0x0124FAE8,
		0x0126A2B8, 0x012A20E4, 0x012C9814, 0x012E2988, 0x012EA2B8, 0x012EF240, 0x0132C134, 0x01345290,
		0x0134D000, 0x01369400, 0x01377518, 0x0137F0C8, 0x01383A08, 0x013881D8, 0x013A868C, 0x01402B98,
	}
	for i = 1, #s63Ctors do
		resetSp()
		UopVm.execute(vm, cpu, s63Ctors[i], 200000)
		assert(cpu.spLo == SP_INIT and cpu.spHi == 0, "Stage 9a ctor SP imbalance")
		local x0l = Cpu.getX(cpu, 0)
		table.insert(stage7Words, x0l)
		table.insert(stage7Words, Cpu.getAtExitCount(cpu))
	end

	local s63Getters: { number } = {
		0x017BC1F0, 0x013C5DA4, 0x029B6820, 0x01327F40, 0x02947598, 0x011F9254,
		0x00EDEB3C, 0x019A6C44, 0x018C4944, 0x0299C530, 0x01431DCC, 0x029E9770,
	}
	for i = 1, #s63Getters do
		resetSp()
		UopVm.execute(vm, cpu, s63Getters[i], 5000)
		local gl, gh = Cpu.getX(cpu, 0)
		table.insert(stage7Words, gl)
		table.insert(stage7Words, gh)
	end

	-- Shared post-boot Stage 9b/9c banks at UOP_OBJ (0x60100000) + VTABLE_VA (0x60104000)
	local VTABLE_VA = UOP_OBJ + 0x4000
	local VTABLE_OFF = VTABLE_VA - ARENA_BASE
	local VTABLE_LEAF_RVA = 0x02951784
	local HEAP_BASE = 0x68000000
	local heap = cpu.heap
	assert(heap ~= nil, "Stage 9 requires enabled DeterministicHeap")

	local b0 = buffer.create(UOP_BANK_BYTES)
	local b1 = buffer.create(UOP_BANK_BYTES)
	local b2 = buffer.create(UOP_BANK_BYTES)
	local b3 = buffer.create(UOP_BANK_BYTES)
	local b12 = buffer.create(UOP_BANK_BYTES)
	for s = 0, 7 do
		local base: number = s * 0x800
		local nxt: number = UOP_OBJ + ((s + 1) % 8) * 0x800
		buffer.writeu32(b1, base, VTABLE_VA)
		buffer.writeu32(b2, base, VTABLE_VA)
		buffer.writeu32(b3, base, VTABLE_VA)
		buffer.writeu32(b12, base, VTABLE_VA)
		for o = 8, 0x800 - 8, 8 do
			buffer.writeu32(b2, base + o, if (o % 16) == 8 then nxt else 1)
			buffer.writeu32(b3, base + o, nxt)
			buffer.writeu32(b12, base + o, if (o % 16) == 8 then 1 else nxt)
		end
	end
	local vtBuf = buffer.create(2048)
	for k = 0, 255 do
		buffer.writeu32(vtBuf, k * 8, VTABLE_LEAF_RVA)
	end
	local s9Banks: { [number]: buffer } = { [0] = b0, [1] = b1, [2] = b2, [3] = b3, [12] = b12 }

	local function runS9Case(rva: number, pid: number)
		local x0: number = UOP_OBJ
		local x1: number = UOP_OBJ + 0x800
		local x2: number = UOP_OBJ + 0x1000
		local x3: number = UOP_OBJ + 0x1800
		local x4: number = UOP_OBJ + 0x2000
		local x5: number = UOP_OBJ + 0x2800
		local x6: number = UOP_OBJ + 0x3000
		local x7: number = UOP_OBJ + 0x3800
		if pid == 0 or pid == 1 or pid == 2 or pid == 3 or pid == 12 then
			buffer.copy(mem.buf, UOP_OBJ_OFF, s9Banks[pid], 0, UOP_BANK_BYTES)
		elseif pid == 18 then
			buffer.fill(mem.buf, UOP_OBJ_OFF, 0, UOP_BANK_BYTES)
			buffer.writeu32(mem.buf, UOP_OBJ_OFF, VTABLE_VA)
			for k = 0, 63 do
				local hp: number = HeapAllocator.malloc(heap, 32, 0)
				buffer.fill(heap.buf, hp - HEAP_BASE, 0, 32)
				buffer.writeu32(mem.buf, UOP_OBJ_OFF + 8 + k * 8, hp)
			end
		elseif pid == 32 then
			buffer.fill(mem.buf, UOP_OBJ_OFF, 0, UOP_BANK_BYTES)
			local hp0: number = HeapAllocator.malloc(heap, 256, 0)
			buffer.fill(heap.buf, hp0 - HEAP_BASE, 0, 256)
			x0, x1, x2, x3, x4, x5, x6, x7 = hp0, 0, 0, 0, 0, 0, 0, 0
		end
		buffer.copy(mem.buf, VTABLE_OFF, vtBuf, 0, 2048)
		Cpu.resetRegisters(cpu, SP_INIT, 0)
		Cpu.setX(cpu, 0, x0, 0); Cpu.setX(cpu, 1, x1, 0); Cpu.setX(cpu, 2, x2, 0); Cpu.setX(cpu, 3, x3, 0)
		Cpu.setX(cpu, 4, x4, 0); Cpu.setX(cpu, 5, x5, 0); Cpu.setX(cpu, 6, x6, 0); Cpu.setX(cpu, 7, x7, 0)
		Cpu.setX(cpu, 8, UOP_OBJ + 0x3800, 0)
		for r = 0, 7 do
			Cpu.setS(cpu, r, 0x3F000000)
		end
		UopVm.execute(vm, cpu, rva, 20000)
		recordUopCase()
	end

	-- 9b (#63 Part B): 24 stratified 6-domain & live vtable_blr roots across BOTH shards (12/shard, 12 BLR!)
	local s63PartB: { { number } } = {
		{ 0x00E43270, 3 }, { 0x00E63EA4, 2 }, { 0x00E6B918, 1 }, { 0x00E6FC80, 1 },
		{ 0x00E776F8, 3 }, { 0x00E78A80, 2 }, { 0x00DEF19C, 0 }, { 0x00E243D0, 0 },
		{ 0x00E54DD8, 2 }, { 0x00E56D44, 0 }, { 0x00E83E90, 0 }, { 0x00EABA68, 0 },
		{ 0x014DF25C, 1 }, { 0x014FF858, 2 }, { 0x0150E310, 1 }, { 0x01514D78, 1 },
		{ 0x01519144, 3 }, { 0x015195D8, 1 }, { 0x014D3128, 3 }, { 0x00DEB67C, 0 },
		{ 0x014E0D04, 0 }, { 0x014F4C18, 2 }, { 0x01517698, 0 }, { 0x01529394, 0 },
	}
	for i = 1, #s63PartB do
		runS9Case(s63PartB[i][1], s63PartB[i][2])
	end

	-- 9c (#62 6-Shard Sweep): 36 stratified 1P Sky >=48B roots across ALL 6 shards (6/shard, incl. heap_vt & deleting dtors!)
	local s62Sweep: { { number } } = {
		{ 0x00DD8008, 0 }, { 0x00E8D8CC, 0 }, { 0x00F3BA54, 0 }, { 0x00FC2230, 0 },
		{ 0x0112FC00, 0 }, { 0x011FDD94, 0 }, { 0x00E2917C, 0 }, { 0x00F089F0, 0 },
		{ 0x00F91458, 0 }, { 0x01147348, 3 }, { 0x011D68C0, 0 }, { 0x012E7D34, 0 },
		{ 0x00E3AB94, 0 }, { 0x00E6F48C, 2 }, { 0x0123B4E4, 2 }, { 0x014617D8, 0 },
		{ 0x015ED3DC, 0 }, { 0x0163F530, 0 }, { 0x00DF16AC, 12 }, { 0x00ECD3A4, 18 },
		{ 0x00F12B14, 12 }, { 0x00F55944, 18 }, { 0x01370F50, 18 }, { 0x0158BDE4, 18 },
		{ 0x00DEB67C, 18 }, { 0x00EAA6F0, 18 }, { 0x00EFC58C, 18 }, { 0x00F67284, 18 },
		{ 0x00FA4A20, 18 }, { 0x0124705C, 18 }, { 0x00DD9860, 32 }, { 0x00E605E8, 32 },
		{ 0x00EA99E4, 32 }, { 0x00EEFBBC, 32 }, { 0x00F39D6C, 32 }, { 0x00F55E9C, 32 },
	}
	for i = 1, #s62Sweep do
		runS9Case(s62Sweep[i][1], s62Sweep[i][2])
	end
end
runStage9()

-- =========================================================================
-- Stage 10 (#65 Live MetaSystem + 7-Shard .data.rel.ro Vtable BLR + #64 3-Shard >=48B 1P Sky Tier-A!)
-- =========================================================================
local function runStage10()
	local VTABLE_VA = UOP_OBJ + 0x4000
	local VTABLE_OFF = VTABLE_VA - ARENA_BASE
	local SRET_VA = UOP_OBJ + 0x5000
	local vtBuf = buffer.create(2048)
	for k = 0, 255 do
		buffer.writeu32(vtBuf, k * 8, 0x02951784)
	end

	-- 10a (#65 Part A): 8 stratified MetaSystem reflection functions!
	local s65Meta: { number } = {
		0x00DD7AE8, 0x00EFFD78, 0x00FA7FE4, 0x012049F0,
		0x01316010, 0x013D6658, 0x014ED6D8, 0x0161E1F8,
	}
	for i = 1, #s65Meta do
		buffer.fill(mem.buf, UOP_OBJ_OFF, 0, UOP_BANK_BYTES)
		Cpu.resetRegisters(cpu, SP_INIT, 0)
		Cpu.setX(cpu, 0, UOP_OBJ, 0)
		UopVm.execute(vm, cpu, s65Meta[i], 5000)
		recordUopCase()
	end

	-- 10b (#65 Part B): 14 real mounted .data.rel.ro polymorphic C++ vtable BLR dispatches across ALL 7 shards (2/shard)!
	local s65VtSlots: { { number } } = {
		{ 0x00E7C0C4, 0x02C75F70, 160 }, { 0x00F20E74, 0x02C87CB0, 144 },
		{ 0x00F84438, 0x02C958C8, 48 },  { 0x01204854, 0x02CA39F0, 208 },
		{ 0x0131AAD4, 0x02CB2618, 56 },  { 0x013EB848, 0x02CC0888, 48 },
		{ 0x014ED918, 0x02CD00C0, 208 }, { 0x015DD7C0, 0x02CDDB78, 216 },
		{ 0x0178CEC8, 0x02CEA7A0, 48 },  { 0x018B0FA8, 0x02CFF0F8, 56 },
		{ 0x01A0F674, 0x02D0DDC8, 48 },  { 0x01AF73CC, 0x02D18CE0, 152 },
		{ 0x01BF97B0, 0x02D2CDC0, 208 }, { 0x01DA35F8, 0x02D47A80, 32 },
	}
	for i = 1, #s65VtSlots do
		local expRva = s65VtSlots[i][1]
		local vtVa = s65VtSlots[i][2]
		local slotOff = s65VtSlots[i][3]
		local pLo, pHi = Cpu.loadU64(cpu, vtVa + slotOff)
		assert(pLo == expRva and pHi == 0, "Stage 10b: SLICE_65 .data.rel.ro vtable mismatch")
		buffer.fill(mem.buf, UOP_OBJ_OFF, 0, UOP_BANK_BYTES)
		buffer.writeu32(mem.buf, UOP_OBJ_OFF, vtVa)
		buffer.writeu32(mem.buf, UOP_OBJ_OFF + 0x800, vtVa)
		Cpu.resetRegisters(cpu, SP_INIT, 0)
		Cpu.setX(cpu, 0, UOP_OBJ, 0)
		Cpu.setX(cpu, 1, UOP_OBJ + 0x800, 0)
		Cpu.setX(cpu, 8, SRET_VA, 0)
		for r = 0, 7 do
			Cpu.setS(cpu, r, 0x3F000000)
		end
		Cpu.callIndirect(cpu, pLo, pHi, 0x02DEAD65, 0)
		recordUopCase()
	end

	-- 10c (#64 3-Shard Tier-A >=48B 1P Sky Sweep): 12 stratified roots across ALL 3 shards (4/shard)!
	local s64Roots: { number } = {
		0x00DE8B54, 0x00ECCED4, 0x00F96610, 0x01134580,
		0x01DD4D28, 0x0176092C, 0x01783ACC, 0x01783FBC,
		0x01F3A50C, 0x01F755B4, 0x01FC7378, 0x0200662C,
	}
	for i = 1, #s64Roots do
		buffer.fill(mem.buf, UOP_OBJ_OFF, 0, UOP_BANK_BYTES)
		buffer.writeu32(mem.buf, UOP_OBJ_OFF, VTABLE_VA)
		buffer.writeu32(mem.buf, UOP_OBJ_OFF + 0x800, VTABLE_VA)
		buffer.copy(mem.buf, VTABLE_OFF, vtBuf, 0, 2048)
		Cpu.resetRegisters(cpu, SP_INIT, 0)
		for r = 0, 7 do
			Cpu.setX(cpu, r, UOP_OBJ + r * 0x800, 0)
			Cpu.setS(cpu, r, 0x3F000000)
		end
		Cpu.setX(cpu, 8, SRET_VA, 0)
		UopVm.execute(vm, cpu, s64Roots[i], 10000)
		recordUopCase()
	end
end
runStage10()

-- =========================================================================
-- Stage 11 (#66 2-Shard Strict >=48 B Tier-A 1P+3P Sweep + #67 9-Shard Live .data.rel.ro Vtable BLR!)
-- =========================================================================
local function runStage11()
	local VTABLE_VA = UOP_OBJ + 0x4000
	local VTABLE_OFF = VTABLE_VA - ARENA_BASE
	local SRET_VA = UOP_OBJ + 0x5000
	local vtBuf = buffer.create(2048)
	for k = 0, 255 do
		buffer.writeu32(vtBuf, k * 8, 0x02951784)
	end

	-- 11a (#66 2-Shard Strict >=48 B Tier-A Sweep): 6 1P Sky (shard 0) + 6 3P (shard 1) = 12 roots!
	local s66Roots: { number } = {
		0x00CE1FAC, 0x00D18ED4, 0x00D643DC, 0x00D8AC84, 0x00DB53E4, 0x00DD4228,
		0x02BCD270, 0x02B9C4C4, 0x02AB1CA8, 0x02AF6FA8, 0x02B5D7F8, 0x02BE2E18,
	}
	for i = 1, #s66Roots do
		buffer.fill(mem.buf, UOP_OBJ_OFF, 0, UOP_BANK_BYTES)
		buffer.writeu32(mem.buf, UOP_OBJ_OFF, VTABLE_VA)
		buffer.writeu32(mem.buf, UOP_OBJ_OFF + 0x800, VTABLE_VA)
		buffer.copy(mem.buf, VTABLE_OFF, vtBuf, 0, 2048)
		Cpu.resetRegisters(cpu, SP_INIT, 0)
		for r = 0, 7 do
			Cpu.setX(cpu, r, UOP_OBJ + r * 0x800, 0)
			Cpu.setS(cpu, r, 0x3F000000)
		end
		Cpu.setX(cpu, 8, SRET_VA, 0)
		UopVm.execute(vm, cpu, s66Roots[i], 10000)
		recordUopCase()
	end

	-- 11b (#67 9-Shard 1P Sky 8..44 B): 18 live mounted .data.rel.ro polymorphic C++ vtable BLR dispatches (2/shard across ALL 9 shards)!
	local s67VtSlots: { { number } } = {
		{ 0x00E9716C, 0x02C78788, 24 },  { 0x011DC138, 0x02CA1578, 24 },
		{ 0x013FDC14, 0x02CC14F8, 24 },  { 0x0152DCA8, 0x02CD4358, 40 },
		{ 0x01B4FB30, 0x02D22198, 56 },  { 0x01B611C8, 0x02D254A8, 168 },
		{ 0x01BD18F0, 0x02D2A030, 56 },  { 0x01C96104, 0x02D39180, 264 },
		{ 0x01D8A054, 0x02D46940, 208 }, { 0x01E46C9C, 0x02D52728, 48 },
		{ 0x01EF029C, 0x02D5C8C0, 144 }, { 0x02028FEC, 0x02D750D8, 216 },
		{ 0x02374500, 0x02D84608, 56 },  { 0x024D8290, 0x02D90188, 208 },
		{ 0x02615850, 0x02D9B200, 32 },  { 0x0276AED8, 0x02DA4E58, 32 },
		{ 0x0287CFA0, 0x02DB04D0, 160 }, { 0x029339B8, 0x02DBA160, 144 },
	}
	for i = 1, #s67VtSlots do
		local expRva = s67VtSlots[i][1]
		local vtVa = s67VtSlots[i][2]
		local slotOff = s67VtSlots[i][3]
		local pLo, pHi = Cpu.loadU64(cpu, vtVa + slotOff)
		assert(pLo == expRva and pHi == 0, "Stage 11b: SLICE_67 .data.rel.ro vtable mismatch")
		buffer.fill(mem.buf, UOP_OBJ_OFF, 0, UOP_BANK_BYTES)
		buffer.writeu32(mem.buf, UOP_OBJ_OFF, vtVa)
		buffer.writeu32(mem.buf, UOP_OBJ_OFF + 0x800, vtVa)
		Cpu.resetRegisters(cpu, SP_INIT, 0)
		Cpu.setX(cpu, 0, UOP_OBJ, 0)
		Cpu.setX(cpu, 1, UOP_OBJ + 0x800, 0)
		Cpu.setX(cpu, 8, SRET_VA, 0)
		for r = 0, 7 do
			Cpu.setS(cpu, r, 0x3F000000)
		end
		Cpu.callIndirect(cpu, pLo, pHi, 0x02DEAD67, 0)
		recordUopCase()
	end
end
runStage11()

-- =========================================================================
-- Stage 12 (#68 2-Shard 1P Sky Closure + #69 2-Shard 3P [EKSAK 1:1] Closure = 101,308 Mounted!)
-- =========================================================================
local function runStage12()
	local SRET_VA = UOP_OBJ + 0x5000

	-- 12a-1 (#68 1P Sky Standalone across both shards: 2 ge48 + 2 8..44B sh0 + 4 8..44B sh1 = 8 roots)
	local s68Roots: { number } = {
		0x012FABC8, 0x00E1DDCC, 0x00E24B34, 0x00E019EC,
		0x0236DD40, 0x0236E204, 0x0236E258, 0x0236E2D4,
	}
	for i = 1, #s68Roots do
		buffer.fill(mem.buf, UOP_OBJ_OFF, 0, UOP_BANK_BYTES)
		Cpu.resetRegisters(cpu, SP_INIT, 0)
		for r = 0, 7 do
			Cpu.setX(cpu, r, UOP_OBJ + r * 0x800, 0)
		end
		Cpu.setX(cpu, 8, SRET_VA, 0)
		UopVm.execute(vm, cpu, s68Roots[i], 25000)
		recordUopCase()
	end

	-- 12a-2 (#68 1P Sky Live .data.rel.ro Vtable BLRs across both shards: 4/shard = 8 live BLRs!)
	local VTABLE_VA = UOP_OBJ + 0x4000
	local VTABLE_OFF = VTABLE_VA - ARENA_BASE
	local vtZeroBuf = buffer.create(2048)
	for k = 0, 255 do
		buffer.writeu32(vtZeroBuf, k * 8, 0x00DD8EC0)
	end
	local denseBuf = buffer.create(UOP_BANK_BYTES)
	for s = 0, 7 do
		local nxt = UOP_OBJ + ((s + 1) % 8) * 0x800
		buffer.writeu32(denseBuf, s * 0x800, VTABLE_VA)
		for o = 8, 0x800 - 8, 8 do
			buffer.writeu32(denseBuf, s * 0x800 + o, nxt)
		end
	end
	local s68VtSlots: { { number } } = {
		{ 0x019868AC, 0x02D06E88, 64 },  { 0x01432394, 0x02CC4020, 72 },
		{ 0x0147C82C, 0x02CC9B20, 64 },  { 0x0148771C, 0x02CC90C8, 48 },
		{ 0x0236F884, 0x02D84938, 200 }, { 0x02427730, 0x02D87748, 200 },
		{ 0x024280EC, 0x02D87840, 200 }, { 0x0242FF34, 0x02D87DE8, 200 },
	}
	for i = 1, #s68VtSlots do
		local expRva = s68VtSlots[i][1]
		local vtVa = s68VtSlots[i][2]
		local slotOff = s68VtSlots[i][3]
		local pLo, pHi = Cpu.loadU64(cpu, vtVa + slotOff)
		assert(pLo == expRva and pHi == 0, "Stage 12a: SLICE_68 .data.rel.ro vtable mismatch")
		buffer.copy(mem.buf, VTABLE_OFF, vtZeroBuf, 0, 2048)
		buffer.copy(mem.buf, UOP_OBJ_OFF, denseBuf, 0, UOP_BANK_BYTES)
		buffer.writeu32(mem.buf, UOP_OBJ_OFF, vtVa)
		Cpu.resetRegisters(cpu, SP_INIT, 0)
		Cpu.setX(cpu, 0, UOP_OBJ, 0)
		Cpu.setX(cpu, 1, UOP_OBJ + 0x800, 0)
		Cpu.setX(cpu, 2, UOP_OBJ + 0x1000, 0)
		Cpu.setX(cpu, 3, UOP_OBJ + 0x1800, 0)
		Cpu.setX(cpu, 8, SRET_VA, 0)
		for r = 0, 7 do
			Cpu.setS(cpu, r, 0x3F000000)
		end
		Cpu.callIndirect(cpu, pLo, pHi, 0x02DEAD68, 0)
		recordUopCase()
	end

	-- 12b-1 (#69 3P [EKSAK 1:1] Standalone across both shards: 4 ge48 + 2 8..44B per shard = 12 roots)
	local s69Roots: { number } = {
		0x00DD397C, 0x02AA724C, 0x02AA7884, 0x02AA8648, 0x00CE0010, 0x00CE0018,
		0x02B1DEFC, 0x02B1E170, 0x02B27EF0, 0x02B27F8C, 0x02B1D490, 0x02B1D49C,
	}
	for i = 1, #s69Roots do
		buffer.fill(mem.buf, UOP_OBJ_OFF, 0, UOP_BANK_BYTES)
		Cpu.resetRegisters(cpu, SP_INIT, 0)
		for r = 0, 7 do
			Cpu.setX(cpu, r, UOP_OBJ + r * 0x800, 0)
		end
		Cpu.setX(cpu, 8, SRET_VA, 0)
		UopVm.execute(vm, cpu, s69Roots[i], 25000)
		recordUopCase()
	end

	-- 12b-2 (#69 3P [EKSAK 1:1] Live .data.rel.ro Vtable BLRs across both shards: 4/shard = 8 live BLRs!)
	local s69VtSlots: { { number } } = {
		{ 0x02ACEDF4, 0x02DC0E20, 16 }, { 0x02AF2850, 0x02DC6CA8, 0 },
		{ 0x02AF2888, 0x02DC6CE0, 0 },  { 0x02AF358C, 0x02DC6CE0, 32 },
		{ 0x02B3CF88, 0x02DCA500, 8 },  { 0x02B3D1BC, 0x02DCA500, 24 },
		{ 0x02B3D22C, 0x02DCA500, 40 }, { 0x02B3D268, 0x02DCA500, 48 },
	}
	for i = 1, #s69VtSlots do
		local expRva = s69VtSlots[i][1]
		local vtVa = s69VtSlots[i][2]
		local slotOff = s69VtSlots[i][3]
		local pLo, pHi = Cpu.loadU64(cpu, vtVa + slotOff)
		assert(pLo == expRva and pHi == 0, "Stage 12b: SLICE_69 .data.rel.ro vtable mismatch")
		buffer.fill(mem.buf, UOP_OBJ_OFF, 0, UOP_BANK_BYTES)
		buffer.writeu32(mem.buf, UOP_OBJ_OFF, vtVa)
		buffer.writeu32(mem.buf, UOP_OBJ_OFF + 0x800, vtVa)
		Cpu.resetRegisters(cpu, SP_INIT, 0)
		Cpu.setX(cpu, 0, UOP_OBJ, 0)
		Cpu.setX(cpu, 1, UOP_OBJ + 0x800, 0)
		Cpu.setX(cpu, 2, UOP_OBJ + 0x1000, 0)
		Cpu.setX(cpu, 3, UOP_OBJ + 0x1800, 0)
		Cpu.setX(cpu, 8, SRET_VA, 0)
		for r = 0, 7 do
			Cpu.setS(cpu, r, 0x3F000000)
		end
		Cpu.callIndirect(cpu, pLo, pHi, 0x02DEAD69, 0)
		recordUopCase()
	end
end
runStage12()

-- 7e (Tier-2 Cold-uOp-VM -> Tier-1 AOT-Hot OpenSSL BLAKE2b-512 Cryptographic Seal!)
local stage7Bytes = #stage7Words * 4
for wi = 1, #stage7Words do
	Cpu.storeU32(cpu, UOP_DIGEST_IN + (wi - 1) * 4, stage7Words[wi])
end
zeroSpan(cpu, S54_CTX, 0x200); zeroSpan(cpu, S54_OUT, 0x100)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); S54.BLAKE2b_Init(cpu)
assert(Cpu.getW(cpu, 0) == 1, "Stage 7e: BLAKE2b_Init failed")
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, MQTT_WIRE, 0); Cpu.setX(cpu, 2, pubWireLen, 0); S54.BLAKE2b_Update(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, S55_TELEM, 0); Cpu.setX(cpu, 2, 48, 0); S54.BLAKE2b_Update(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, UOP_DIGEST_IN, 0); Cpu.setX(cpu, 2, stage7Bytes, 0); S54.BLAKE2b_Update(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_OUT, 0); Cpu.setX(cpu, 1, S54_CTX, 0); S54.BLAKE2b_Final(cpu)
assert(Cpu.getW(cpu, 0) == 1, "Stage 7e: BLAKE2b_Final failed")
for wi = 0, 15 do
	emitU32(Cpu.loadU32(cpu, S54_OUT + wi * 4))
end

local uopsExec, coldCalls, hotBridgeCalls, maxCallDepth = UopVm.getStats(vm)
local indCallsTot, tailIndTot, _jtTot = Cpu.getIndirectCounts(cpu)
local tlbHits, tlbMisses = Cpu.getTlbStats(cpu)
assert(maxCallDepth >= 2, "Expected Cold->Cold call depth >= 2")
assert(hotBridgeCalls >= 25, "Expected Cold->libm/libc/libcxx bridge calls >= 25")
assert(indCallsTot >= 81, "Expected >= 81 indirect calls (65 from v9 + 8 SLICE_68 + 8 SLICE_69 live .data.rel.ro vtable BLRs!)")
assert(tailIndTot >= 2, "Expected >= 2 tailCallIndirect AOT-Hot->Cold / Cold->Cold tail calls (S57 + S59 + Stage 9)")
assert(tlbHits > 0, "Expected non-zero 2-Tier Software TLB hits")

local outBuf = buffer.create(#outWords * 4)
for i = 1, #outWords do
	buffer.writeu32(outBuf, (i - 1) * 4, outWords[i])
end

local superExec = UopVm.getSuperOpCount(vm)
local statsBuf = buffer.create(56)
buffer.writeu32(statsBuf, 0, uopsExec)
buffer.writeu32(statsBuf, 4, superExec)
buffer.writeu32(statsBuf, 8, coldCalls)
buffer.writeu32(statsBuf, 12, hotBridgeCalls)
buffer.writeu32(statsBuf, 16, maxCallDepth)
buffer.writeu32(statsBuf, 20, indCallsTot)
buffer.writeu32(statsBuf, 24, tailIndTot)
buffer.writeu32(statsBuf, 28, tlbHits)
buffer.writeu32(statsBuf, 32, tlbMisses)
buffer.writeu32(statsBuf, 36, totalUniqueElfPages)
buffer.writeu32(statsBuf, 40, totalSharedOverlaps)
buffer.writeu32(statsBuf, 44, hashEntryCap)
buffer.writeu32(statsBuf, 48, hashPcCap)
buffer.writeu32(statsBuf, 52, hashTotalBytes)

return outBuf, statsBuf
