--!strict
--!optimize 2

--[[
	tests/test_unified_sky_runtime_v6.luau
	Unified Multi-Subsystem Hybrid Native Sky Engine Runtime v6 Integration Proof (9,808 Mounted Native Functions):
	Mounts SIXTEEN independently verified native ARM64 subsystems (18 bundles/shards) simultaneously into ONE
	shared `CpuState` + `LinearMemory` (2 MiB @ `0x60000000`) + `DeterministicHeap` +
	`UopVmState` (`CpuState.coldFallback`), asserting ZERO byte conflicts across EVERY
	shared ELF page overlap across ALL 14 subsystems (`9,808` live native ARM64 functions):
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
	  [Tier-2 Cold-uOp-VM — 4 Packed-uOp Images (v1 + LZSS v2), 3,105 Native Functions, 0 Luau Closures/FDE]
	  11. Slice #56 (`sky_uop_batch_500`, v1, 500 FDEs): 500 Brand-New Non-Trivial Tier-A 1P Sky Cold FDEs
	  12. Slice #57 (`sky_uop_hybrid_callgraph`, v1, 105 FDEs): 18 Cold->Cold CGs + 31 Bionic libm + 17 libc_pure + 13 C++ Vtables
	  13. Slice #58 (`sky_uop_batch_2000`, LZSS v2, 2,000 FDEs): 2,000 Brand-New Tier-A 1P Sky Cold FDEs (106 v1.1 + 216 CG callers)
	  14. Slice #59 (`sky_uop_gameplay_6domains_500`, LZSS v2, 500 FDEs): 6-Domain 1P Sky Call-Graphs + Bionic libm/libc/libcxx + 419 C++ Vtables
	  TOTAL SIMULTANEOUSLY MOUNTED ON ONE `CpuState`: `303 + 3,105 = 3,408` NATIVE FUNCTIONS!
]]

local Memory = require("../src/vm/memory")
local Cpu = require("../src/vm/aarch64_cpu")
local Int64 = require("../src/vm/int64")
local Float754 = require("../src/vm/float754")
local LibmBionic = require("../src/vm/libm_bionic")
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
local S61Bundle = require("../src/core/sky_uop_batch_6000/bundle")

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

-- Mount ALL FOUR Tier-2 Cold-uOp-VM packed images (S56 500 v1 + S57 105 v1 + S58 2,000 LZSS v2 + S59 500 LZSS v2 = 3,105 Cold FDEs!)
local vm = UopVm.create(200000)
UopVm.mountImage(vm, cpu, S56Cold)
UopVm.mountImage(vm, cpu, S57Cold)
UopVm.mountImage(vm, cpu, S58Cold)
UopVm.mountImage(vm, cpu, S59Cold)
UopVm.mountImage(vm, cpu, S60Cold)
S61Bundle.mountAll(vm, cpu)
assert(vm.elfPageConflicts == 0, "HYBRID COLD-UOP-VM ELF PAGE CONFLICT DETECTED!")
assert(vm.mountedFunctions == 9505, "Expected 9,505 Cold-uOp-VM FDEs (500+105+2000+500+400+6000), got " .. tostring(vm.mountedFunctions))
assert(vm.uopCount == 725485, "Expected 725,485 packed uOps, got " .. tostring(vm.uopCount))

-- Verify 0 overlap between AOT-Hot fnTable (303) and Cold-uOp-VM entryByRva (3,105)
for rva in pairs(vm.entryByRva) do
	assert(cpu.fnTable[rva] == nil, string.format("AOT-Hot / Cold-uOp-VM overlap at 0x%08X", rva))
end

UopVm.attachToCpu(vm, cpu)

local totalUniqueElfPages = 0
for _ in pairs(cpu.elfPages) do
	totalUniqueElfPages += 1
end
local totalMountedFns = aotHotFnCount + vm.mountedFunctions
local totalSharedOverlaps = sharedPageOverlaps + vm.sharedElfOverlaps
assert(totalMountedFns == 9808, "Expected 9,808 total mounted native functions, got " .. tostring(totalMountedFns))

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
assert(indCallsTot == 21, "Expected 21 indirect calls (4 AOT-Hot S53 + 5 S57 vtable + 12 S59 6-domain vtable)")
assert(tailIndTot == 2, "Expected 2 tailCallIndirect AOT-Hot->Cold calls (S57 + S59)")
assert(tlbHits > 0, "Expected non-zero 2-Tier Software TLB hits")

local outBuf = buffer.create(#outWords * 4)
for i = 1, #outWords do
	buffer.writeu32(outBuf, (i - 1) * 4, outWords[i])
end

local superExec = UopVm.getSuperOpCount(vm)
local statsBuf = buffer.create(44)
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

return outBuf, statsBuf
