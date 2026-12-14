--!strict
--!optimize 2

--[[
	tests/test_unified_sky_runtime_v3.luau
	Unified Multi-Subsystem Native Sky Engine Runtime v3 Integration Proof:
	Mounts TEN independently verified native ARM64 subsystems simultaneously into ONE
	shared `CpuState` + `LinearMemory` (2 MiB @ `0x60000000`) + `DeterministicHeap`,
	asserting ZERO byte conflicts across all 128 shared ELF page overlaps (`259` unique
	deduplicated `libBootloader.so` ELF pages, `303` live native ARM64 functions):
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
]]

local Memory = require("../src/vm/memory")
local Cpu = require("../src/vm/aarch64_cpu")
local LibmBionic = require("../src/vm/libm_bionic")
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

local ARENA_BASE = 0x60000000
local ARENA_SIZE = 2 * 1024 * 1024 -- 2 MiB

-- Disjoint regions inside the 1 MiB shared arena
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

-- Dedicated S52 Rich-Text & S53 Gameplay/Vtable/Base64 arena regions (0x60028000..0x60038000)
local RT_ENGINE = 0x60028000
local RT_DEF = 0x60028200
local RT_STATE = 0x60028400
local RT_FLAGS = 0x60028600
local RT_STR = 0x60028800
local S53_A = 0x6002A000 -- 0x5000 B
local S53_B = 0x60030000 -- 0x2000 B
local S53_C = 0x60032000 -- 0x2000 B
local S53_VEC = 0x60034000
local S53_OUT = 0x60035000
local S53_VOBJ = 0x60036000

local CAM_POS = 0x6005A000
local COMP_CTX = 0x6005A100
local IDX_ARR = 0x6005A200
local ENTITY_ARR = 0x60060000

-- Stage 6 dedicated arena regions (0x60080000..0x600FFFFF; stack at 0x60180000..0x601FF000)
local S55_ATMO = 0x60080000 -- 0x7A000 B Sky Atmosphere params
local S55_OBJ = 0x600FA000
local S55_V1 = 0x600FC000
local S55_V2 = 0x600FC100
local S55_TELEM = 0x600FD000
local S54_CTX = 0x600FE000
local S54_KEY = 0x600FE400
local S54_OUT = 0x600FE800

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

local outWords: { number } = {}
local function emitU32(v: number)
	table.insert(outWords, bit32.band(v, 0xFFFFFFFF))
end

-- =========================================================================
-- Stage 0: Mount ALL 10 Subsystems into ONE CpuState & Audit 0 Page Conflicts!
-- =========================================================================
local mem = Memory.createLinear(ARENA_SIZE, 0x00180000, 0x001FF000)
local cpu = Cpu.create(mem, nil, nil, ARENA_BASE)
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

assert(sharedPageConflicts == 0, "SHARED ELF PAGE BYTE CONFLICT DETECTED: " .. tostring(sharedPageConflicts))
local uniqueElfPageCount = 0
for _ in pairs(cpu.elfPages) do
	uniqueElfPageCount += 1
end
assert(uniqueElfPageCount == 259, "Expected 259 unique libBootloader.so ELF pages across 10 subsystems, got " .. tostring(uniqueElfPageCount))
assert(sharedPageOverlaps == 128, "Expected 128 shared ELF page overlaps, got " .. tostring(sharedPageOverlaps))

-- Register ALL 10 subsystem function tables + mount companion Bionic libm RO data pages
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

local mountedFnCount = 0
for _ in pairs(cpu.fnTable) do
	mountedFnCount += 1
end
assert(mountedFnCount == 303, "Expected 303 unique mounted native functions across 10 subsystems, got " .. tostring(mountedFnCount))

Cpu.resetTlbStats(cpu, true)
Cpu.resetIndirectCounters(cpu)
emitU32(mountedFnCount)
emitU32(uniqueElfPageCount)
emitU32(sharedPageOverlaps)
emitU32(sharedPageConflicts)

local function resetSp()
	Cpu.resetRegisters(cpu)
	Cpu.setXOrSP(cpu, 31, ARENA_BASE + ARENA_SIZE - 0x1000, 0)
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
-- Stage 2: 1P Sky Flight/Locomotion (#48) + CollisionGeoBarn SphereBroadPhase +
--          BounceBalloon + ShoutOverlay + CandleSpace Damping + Live Vtable BLR (#53)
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

-- Stage 2b (#53): CollisionGeoBarn::SphereBroadPhase querying live entity 0!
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
Cpu.setX(cpu, 1, ENTITY_ARR + 0x1D0, 0) -- live entity 0 position from #48!
Cpu.setS(cpu, 0, f32Bits(2.5))
Cpu.setX(cpu, 3, S53_OUT, 0)
Cpu.setW(cpu, 4, 8)
Cpu.setX(cpu, 5, S53_OUT + 0x30, 0)
S53.sky_sphere_broadphase_0296FCC0(cpu)
local barnHits = Cpu.loadU32(cpu, S53_OUT + 0x30)
local barnPrim0 = Cpu.loadU32(cpu, S53_OUT + 0x00)
local barnPrim1 = Cpu.loadU32(cpu, S53_OUT + 0x04)
assert(barnHits == 2 and barnPrim0 == 42 and barnPrim1 == 99, "Stage 2b: CollisionGeoBarn unexpected hits")

-- Stage 2c (#53): BounceBalloon + ShoutOverlay (Bionic cosf) + CandleSpace Damping (Bionic expf)
zeroSpan(cpu, S53_A, 0xF00)
writeVec4(cpu, S53_A + 0x40, 0.5, 0.25, -0.5, 0.0)
writeVec4(cpu, S53_A + 0x130, 1.0, -2.0, 0.5, 0.0)
writeVec4(cpu, S53_VEC, 3.0, 4.0, 0.0, 0.0)
resetSp()
Cpu.setX(cpu, 0, S53_A, 0)
Cpu.setX(cpu, 1, S53_VEC, 0)
Cpu.setS(cpu, 0, f32Bits(8.0))
Cpu.setS(cpu, 1, f32Bits(0.6))
S53.sky_bounce_balloon_0122E8B0(cpu)
local bounceImpX = Cpu.loadU32(cpu, S53_A + 0x40)
local bounceSpd = Cpu.loadU32(cpu, S53_A + 0xD0)

resetSp()
Cpu.setW(cpu, 0, 3)
Cpu.setS(cpu, 0, f32Bits(1.25))
Cpu.setS(cpu, 1, f32Bits(2.5))
Cpu.setS(cpu, 2, f32Bits(0.75))
S53.sky_shout_overlay_029D4EA0(cpu)
local shoutWaveBits = Cpu.getS(cpu, 0)

zeroSpan(cpu, S53_A, 0x4C00)
zeroSpan(cpu, S53_B, 0x800)
zeroSpan(cpu, S53_C, 0x800)
Cpu.storeU8(cpu, S53_A + 0xD71, 1)
writeF32(cpu, S53_A + 0x80, 3.5)
writeF32(cpu, S53_A + 0xCB4, 3.5)
Cpu.storeU64(cpu, S53_A + 0x20, S53_A, 0)
writeF32(cpu, S53_A + 0x1324, -1.0)
Cpu.storeU64(cpu, S53_A + 0x28, S53_C, 0)
Cpu.storeU64(cpu, S53_C + 0x18, S53_C, 0)
Cpu.storeU64(cpu, S53_C + 0x20, S53_A + 0x1600, 0)
Cpu.storeU64(cpu, S53_C + 0x58, S53_C + 0x400, 0)
writeVec4(cpu, S53_C + 0x3B0, 1.0, 2.0, 3.0, 0.0)
writeVec4(cpu, S53_B + 0x40, 11.0, 5.0, 15.0, 0.0)
writeF32(cpu, S53_B + 0x754, 1.0)
writeF32(cpu, S53_B + 0x758, 3.0)
resetSp()
Cpu.setX(cpu, 0, S53_A, 0)
Cpu.setX(cpu, 2, S53_B, 0)
Cpu.setS(cpu, 0, f32Bits(0.5))
S53.sky_candlespace_damp_022D82E0(cpu)
local dampXBits = Cpu.loadU32(cpu, S53_B + 0x40)

-- Stage 2d (#53): Live Polymorphic C++ Vtable `BLR` Dispatch across concrete subclass vtables!
local VOBJ_0 = S53_VOBJ + 0x00
local VOBJ_1 = S53_VOBJ + 0x20
local VCONT = S53_VOBJ + 0x100
local VCH1 = S53_VOBJ + 0x200
local VCH2 = S53_VOBJ + 0x240
zeroSpan(cpu, S53_VOBJ, 0x300)
Cpu.storeU64(cpu, VOBJ_0, 0x02C525D8, 0) -- -> 0x00CE48A4 -> returns 0
Cpu.storeU64(cpu, VOBJ_1, 0x02C52868, 0) -- -> 0x00CE5550 -> returns 1
Cpu.storeU64(cpu, VCH1, 0x02DBF950, 0)   -- -> 0x02A6980C -> kind 1
Cpu.storeU64(cpu, VCH2, 0x02DBF9E0, 0)   -- -> 0x02A69248 -> kind 2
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
local indCallsUnified, _, _ = Cpu.getIndirectCounts(cpu)
assert(vr0 == 0 and vr1 == 1 and vFoundLo == VCH2 and indCallsUnified == 4, "Stage 2d: Polymorphic BLR dispatch mismatch")

emitU32(barnHits)
emitU32(barnPrim0)
emitU32(bounceImpX)
emitU32(bounceSpd)
emitU32(shoutWaveBits)
emitU32(dampXBits)
emitU32(vFoundLo)
emitU32(indCallsUnified)

-- =========================================================================
-- Stage 3: 1P Sky Heavy-NEON 3D Camera-Distance Spatial Ordering (#51)
-- =========================================================================
resetSp()
Cpu.setX(cpu, 0, IDX_ARR, 0)
Cpu.setX(cpu, 1, IDX_ARR + 8 * 4, 0)
Cpu.setX(cpu, 2, COMP_CTX, 0)
Cpu.setX(cpu, 3, 16, 0)
Cpu.setW(cpu, 4, 1)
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

emitU32(vEncLen)
emitU32(vEncHash)
emitU32(vDecHash)
emitU32(iEncLen)
emitU32(iEncHash)
emitU32(iDecHash)

-- =========================================================================
-- Stage 5: Sky Rich-Text HUD Tag Parser (#52) + Base64 Codec (#53) +
--          QR Friend-Invite Matrix (#44) + Paho MQTT v3.1.1 Round-Trip (#50)
-- =========================================================================

-- 5a (#52): Parse Sky Rich-Text HUD markup tag string via `sky_richtext_parse_tags` (`0x02A85D70`)!
zeroSpan(cpu, RT_ENGINE, 0x100)
zeroSpan(cpu, RT_DEF, 0x100)
zeroSpan(cpu, RT_STATE, 0x100)
-- Enable full Rich-Text tag permission mask at LayoutData+0x64 (color/size/outline/shadow/OpenType)
Cpu.storeU32(cpu, RT_DEF + 0x64, 0xFFFFFFFF)
Cpu.storeU32(cpu, RT_STATE + 0x64, 0xFFFFFFFF)
local rtZeroHash = fnv1aGuest(cpu, RT_STATE, 0xF8)
Cpu.storeU64(cpu, RT_ENGINE + 0xF0, RT_DEF, 0)
Cpu.storeU32(cpu, RT_FLAGS, 0)
writeCString(
	cpu,
	RT_STR,
	"{#color(255, 220, 120, 255); outline_color(16, 24, 48); shadow_offset(2.0, -1.5); size(24.0); center(); smallcap(true); frac(true)}Sky Unified8"
)
resetSp()
Cpu.setX(cpu, 0, RT_ENGINE, 0)
Cpu.setX(cpu, 1, RT_STR, 0)
Cpu.setX(cpu, 2, RT_STATE, 0)
Cpu.setX(cpu, 3, RT_FLAGS, 0)
S52.sky_richtext_parse_tags(cpu)
local rtConsumed = Cpu.getW(cpu, 0)
local rtDirty = Cpu.loadU32(cpu, RT_FLAGS)
local rtStateHash = fnv1aGuest(cpu, RT_STATE, 0xF8)
assert(
	rtConsumed > 100 and rtDirty ~= 0 and rtStateHash ~= rtZeroHash,
	string.format("Stage 5a: Rich-text parser failed (consumed=%u, dirty=%u, hash=%08X, zero=%08X)", rtConsumed, rtDirty, rtStateHash, rtZeroHash)
)

-- 5b (#53): Native Base64 encode + lossless decode of live 16-byte frame telemetry header!
local B64_IN = S53_OUT + 0x100
local B64_EST = S53_OUT + 0x120
local B64_DST = S53_OUT + 0x140
local B64_ENC = S53_OUT + 0x200
local B64_DEC = S53_OUT + 0x300
zeroSpan(cpu, B64_IN, 0x300)
Cpu.storeU32(cpu, B64_IN + 0, rtStateHash)
Cpu.storeU32(cpu, B64_IN + 4, vEncHash)
Cpu.storeU32(cpu, B64_IN + 8, shoutWaveBits)
Cpu.storeU32(cpu, B64_IN + 12, dampXBits)
resetSp()
Cpu.setX(cpu, 0, B64_IN, 0); Cpu.setW(cpu, 1, 16); Cpu.setX(cpu, 2, B64_ENC, 0); Cpu.setX(cpu, 3, B64_EST, 0)
S53.sky_base64_02951D70(cpu)
local b64N1 = Cpu.getW(cpu, 0)
resetSp()
Cpu.setX(cpu, 0, B64_ENC + b64N1, 0); Cpu.setX(cpu, 1, B64_EST, 0)
S53.sky_base64_029521DC(cpu)
local b64EncLen = b64N1 + Cpu.getW(cpu, 0)
assert(b64EncLen == 24, "Stage 5b: Expected 24 Base64 chars for 16-byte header")
resetSp()
Cpu.setX(cpu, 0, B64_ENC, 0); Cpu.setW(cpu, 1, b64EncLen); Cpu.setX(cpu, 2, B64_DEC, 0); Cpu.setX(cpu, 3, B64_DST, 0)
S53.sky_base64_02951EF4(cpu)
local b64DecLen = Cpu.getW(cpu, 0)
assert(b64DecLen == 16 and fnv1aGuest(cpu, B64_DEC, 16) == fnv1aGuest(cpu, B64_IN, 16), "Stage 5b: Base64 round-trip mismatch")
local b64EncHash = fnv1aGuest(cpu, B64_ENC, b64EncLen)

-- 5c (#44): QR Friend-Invite Matrix
zeroSpan(cpu, QR_TEMP, 4096)
zeroSpan(cpu, QR_BUF, 4096)
writeCString(cpu, QR_TEXT, "https://sky.thatg.co/?i=SKY0352_UNIFIED8")
resetSp()
Cpu.setX(cpu, 0, QR_TEXT, 0); Cpu.setX(cpu, 1, QR_TEMP, 0); Cpu.setX(cpu, 2, QR_BUF, 0)
Cpu.setW(cpu, 3, 1); Cpu.setW(cpu, 4, 1); Cpu.setW(cpu, 5, 10); Cpu.setW(cpu, 6, 0xFFFFFFFF); Cpu.setW(cpu, 7, 1)
S44.qrcodegen_encodeText(cpu)
assert(bit32.band(Cpu.getW(cpu, 0), 1) == 1, "Stage 5c: QR encode failed")
resetSp(); Cpu.setX(cpu, 0, QR_BUF, 0); S44.qrcodegen_getSize(cpu)
local qrSize = Cpu.getW(cpu, 0)

-- Pack Base64 24B token + QR bitmap + MeshOpt vertex stream into unified MQTT payload!
local qrByteLen = (qrSize * qrSize + 7) // 8
local totalPayloadLen = b64EncLen + qrByteLen + vEncLen
zeroSpan(cpu, MQTT_PAY, totalPayloadLen + 16)
for i = 0, b64EncLen - 1 do
	Cpu.storeU8(cpu, MQTT_PAY + i, Cpu.loadU8(cpu, B64_ENC + i))
end
local bitIdx = 0
for y = 0, qrSize - 1 do
	for x = 0, qrSize - 1 do
		resetSp()
		Cpu.setX(cpu, 0, QR_BUF, 0); Cpu.setW(cpu, 1, x); Cpu.setW(cpu, 2, y)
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

-- 5d (#50): MQTT v3.1.1 CONNECT + QoS-1 PUBLISH lossless round-trip!
zeroSpan(cpu, MQTT_OPT, 0xA0)
zeroSpan(cpu, MQTT_WIRE, 4096)
local sp = MQTT_STR
local cidPtr = sp; sp = writeCString(cpu, sp, "sky_unified8_0352")
local topPtr = sp; sp = writeCString(cpu, sp, "sky/live/unified8/hud_mesh_qr")
Cpu.storeU8(cpu, MQTT_OPT + 0, 77); Cpu.storeU8(cpu, MQTT_OPT + 1, 81)
Cpu.storeU8(cpu, MQTT_OPT + 2, 84); Cpu.storeU8(cpu, MQTT_OPT + 3, 67)
Cpu.storeU8(cpu, MQTT_OPT + 8, 4)
writeMQTTString(cpu, MQTT_OPT + 0x10, cidPtr, 0, 0)
Cpu.storeU16(cpu, MQTT_OPT + 0x28, 60)
Cpu.storeU8(cpu, MQTT_OPT + 0x2A, 1)

resetSp()
Cpu.setX(cpu, 0, MQTT_WIRE, 0); Cpu.setW(cpu, 1, 2048); Cpu.setX(cpu, 2, MQTT_OPT, 0)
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
assert(desPayLen == totalPayloadLen, "Stage 5d: payload len mismatch")
local desPayHash = fnv1aGuest(cpu, desPayPtr, desPayLen)
assert(desPayHash == origPayloadHash, "Stage 5d: MQTT lossless payload mismatch!")

emitU32(rtConsumed)
emitU32(rtDirty)
emitU32(rtStateHash)
emitU32(b64EncLen)
emitU32(b64EncHash)
emitU32(qrSize)
emitU32(totalPayloadLen)
emitU32(origPayloadHash)
emitU32(connWireLen)
emitU32(connWireHash)
emitU32(pubWireLen)
emitU32(pubWireHash)
emitU32(desPayHash)

-- =========================================================================
-- Stage 6: 1P Sky Heavy-FP32/11-libm Lighting (#55) -> OpenSSL Crypto Envelope (#54)
-- =========================================================================
-- 6a (#55): Atmospheric Skybox (7x exp2f) + Gaussian Palette (7x expf) + sRGB->HSV (3x powf + fmod) + Arc/Yaw (acosf/atan2f/sincosf)
writeVec4(cpu, S55_ATMO + 0x20, 0.85, 0.92, 1.0, 1.0)
writeF32(cpu, S55_ATMO + 0x50, 0.35)
writeF32(cpu, S55_ATMO + 0xC0, 1.25)
writeF32(cpu, S55_ATMO + 0xC4, 0.75)
writeF32(cpu, S55_ATMO + 0x204, 0.65)
writeF32(cpu, S55_ATMO + 0x208, 1.50)
writeVec4(cpu, S55_ATMO + 0x69430, 0.3, -0.7, 0.64, 0.0)
writeVec4(cpu, S55_ATMO + 0x69980, 0.9, 0.6, 0.4, 1.0)
writeVec4(cpu, S55_ATMO + 0x69A30, 0.25, 0.5, 0.85, 1.0)
writeF32(cpu, S55_ATMO + 0x69A40, 2.0)
for i = 0, 63 do
	local t = i / 63.0
	writeVec4(cpu, S55_ATMO + 0x69A50 + i * 16, 0.1 + 0.8 * t, 0.2 + 0.6 * t, 0.5 + 0.45 * t, 1.0)
end
writeVec4(cpu, S55_ATMO + 0x79BC0, 0.0, -6371000.0, 0.0, 6431000.0)

writeVec4(cpu, S55_V1, 0.0, 100.0, 0.0, 0.0)
writeVec4(cpu, S55_V2, 0.3, 0.6, 0.74, 0.0)
resetSp()
Cpu.setX(cpu, 0, S55_ATMO, 0); Cpu.setX(cpu, 1, S55_V1, 0); Cpu.setX(cpu, 2, S55_V2, 0)
S55.sky_fp32_00FA0B6C(cpu)
local atmo0, atmo1, atmo2, atmo3 = cpu.q0[1], cpu.q1[1], cpu.q2[1], cpu.q3[1]

zeroSpan(cpu, S55_OBJ, 0x130)
writeVec4(cpu, S55_OBJ + 0xD0, 0.9, 0.3, 0.1, 1.0)
writeVec4(cpu, S55_OBJ + 0xE0, 0.2, 0.8, 0.4, 1.0)
writeVec4(cpu, S55_OBJ + 0xF0, 0.1, 0.4, 0.9, 1.0)
writeVec4(cpu, S55_OBJ + 0x100, 0.8, 0.7, 0.2, 1.0)
writeVec4(cpu, S55_OBJ + 0x110, 0.5, 0.2, 0.8, 1.0)
resetSp()
Cpu.setX(cpu, 0, S55_OBJ, 0)
cpu.q0[1] = f32Bits(0.5); cpu.q0[2] = f32Bits(2.0); cpu.q0[3] = f32Bits(1.0)
S55.sky_fp32_00F9B884(cpu)
local pal0, pal1, pal2 = cpu.q0[1], cpu.q1[1], cpu.q2[1]

writeVec4(cpu, S55_V1, 0.90, 0.35, 0.55, 1.0)
resetSp()
Cpu.setX(cpu, 0, S55_V1, 0)
S55.sky_fp32_02976B10(cpu)
local hsv0, hsv1, hsv2 = cpu.q0[1], cpu.q1[1], cpu.q2[1]

resetSp()
cpu.q0[1] = f32Bits(0.2); cpu.q1[1] = f32Bits(0.7); cpu.q2[1] = f32Bits(0.6); cpu.q3[1] = 0
cpu.q0[2] = f32Bits(-0.5); cpu.q1[2] = f32Bits(0.3); cpu.q2[2] = f32Bits(0.8); cpu.q3[2] = 0
cpu.q0[3] = f32Bits(0.35)
S55.sky_fp32_01B0618C(cpu)
local arc0, arc1 = cpu.q0[1], cpu.q1[1]

-- Pack 48-byte live FP32 Sky atmosphere & lighting telemetry block at S55_TELEM
local telemWords = { atmo0, atmo1, atmo2, atmo3, pal0, pal1, pal2, hsv0, hsv1, hsv2, arc0, arc1 }
for ti = 1, 12 do
	Cpu.storeU32(cpu, S55_TELEM + (ti - 1) * 4, telemWords[ti])
	emitU32(telemWords[ti])
end

-- 6b (#54): OpenSSL BLAKE2b-512 over (MQTT_WIRE || MESH_VENC || S55_TELEM)
zeroSpan(cpu, S54_CTX, 0x200)
zeroSpan(cpu, S54_OUT, 0x100)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); S54.BLAKE2b_Init(cpu)
assert(Cpu.getW(cpu, 0) == 1, "Stage 6b: BLAKE2b_Init failed")
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, MQTT_WIRE, 0); Cpu.setX(cpu, 2, pubWireLen, 0); S54.BLAKE2b_Update(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, MESH_VENC, 0); Cpu.setX(cpu, 2, vEncLen, 0); S54.BLAKE2b_Update(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, S55_TELEM, 0); Cpu.setX(cpu, 2, 48, 0); S54.BLAKE2b_Update(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_OUT, 0); Cpu.setX(cpu, 1, S54_CTX, 0); S54.BLAKE2b_Final(cpu)
assert(Cpu.getW(cpu, 0) == 1, "Stage 6b: BLAKE2b_Final failed")
for wi = 0, 15 do
	emitU32(Cpu.loadU32(cpu, S54_OUT + wi * 4))
end

-- 6c (#54): OpenSSL BLAKE2s-256 over (MQTT_WIRE || S55_TELEM) -> derive 16-byte SipHash key!
zeroSpan(cpu, S54_CTX, 0x200)
zeroSpan(cpu, S54_OUT, 0x100)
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

-- 6d (#54): OpenSSL SipHash-2-4 (128-bit keyed MAC) authenticating live MQTT_WIRE frame!
zeroSpan(cpu, S54_CTX, 0x100)
zeroSpan(cpu, S54_OUT, 0x40)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, 16, 0); S54.SipHash_set_hash_size(cpu)
assert(Cpu.getW(cpu, 0) == 1, "Stage 6d: SipHash_set_hash_size failed")
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, S54_KEY, 0); Cpu.setW(cpu, 2, 2); Cpu.setW(cpu, 3, 4); S54.SipHash_Init(cpu)
assert(Cpu.getW(cpu, 0) == 1, "Stage 6d: SipHash_Init failed")
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, MQTT_WIRE, 0); Cpu.setX(cpu, 2, pubWireLen, 0); S54.SipHash_Update(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, S54_OUT, 0); Cpu.setX(cpu, 2, 16, 0); S54.SipHash_Final(cpu)
assert(Cpu.getW(cpu, 0) == 1, "Stage 6d: SipHash_Final failed")
for wi = 0, 3 do
	emitU32(Cpu.loadU32(cpu, S54_OUT + wi * 4))
end

-- 6e (#54): OpenSSL WHIRLPOOL-512 over S55_TELEM (48 B, exercising 16 KiB .rodata T-box inside 259-page space!)
zeroSpan(cpu, S54_CTX, 0x200)
zeroSpan(cpu, S54_OUT, 0x100)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); S54.WHIRLPOOL_Init(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_CTX, 0); Cpu.setX(cpu, 1, S55_TELEM, 0); Cpu.setX(cpu, 2, 48, 0); S54.WHIRLPOOL_Update(cpu)
resetSp(); Cpu.setX(cpu, 0, S54_OUT, 0); Cpu.setX(cpu, 1, S54_CTX, 0); S54.WHIRLPOOL_Final(cpu)
for wi = 0, 15 do
	emitU32(Cpu.loadU32(cpu, S54_OUT + wi * 4))
end

-- =========================================================================
-- Stage 7: Serialize OUT stream + 2-Tier Generation-Tagged Software TLB Telemetry
-- =========================================================================
local outBuf = buffer.create(#outWords * 4)
for i = 1, #outWords do
	buffer.writeu32(outBuf, (i - 1) * 4, outWords[i])
end

local tlbHits, tlbMisses = Cpu.getTlbStats(cpu)
assert(tlbHits > 0, "Expected non-zero 2-Tier Software TLB hits across 10-subsystem runtime")
local tlbBuf = buffer.create(8)
buffer.writeu32(tlbBuf, 0, tlbHits)
buffer.writeu32(tlbBuf, 4, tlbMisses)

return outBuf, tlbBuf
