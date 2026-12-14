--!strict
--!native
--!optimize 2

--[[
	src/core/sky_cloud_voxel_and_marching_cubes.luau
	Session-11 Clean-Room Deterministic Reconstruction of Sky 0.35.2 First-Party
	Cloud Sparse Voxel Grid Stepper & Marching Cubes Grid Descriptor Builder:
	  Slice #15 (`SLICE_15_SKY_CLOUD_VOXEL_AND_MARCHING_CUBES`, domain: `VOXEL_CLOUD_AND_MARCHING_CUBES`)

	Source Binary: `bin/libBootloader.so` (ELF64 AArch64, Android API 26 / NDK r28c, Clang 19.0.1)
	Combined 2-FDE Module (512 B, 128 insns, 0 PLT, 0 BLR, 0 SVC):
	  1. `cloudSparseGridStep_014A8F10` (`0x014A8F10..0x014A9010`, 256 B, 64 insns, FDE `0x008B4A90`)
	     .text SHA-256: `75627FB8615ECCB2E1E8C804E6C4621D7D6870E5EF15DDC4E6D1295CDE1BEEB2`
	  2. `marchingCubesBuildGrid_01953BBC` (`0x01953BBC..0x01953CBC`, 256 B, 64 insns, FDE `0x00997DE4`)
	     .text SHA-256: `6E0E75944E0C762B82BEDB5269781DD142A4DA7ADDD301CD965DD83FA171BACE`

	Mounted `.rodata` Constant (`0x0059A4B8..0x0059A4C0`, 8 B, `u32[2] = {12, 24}`,
	hex `0c00000018000000`, SHA-256 `8EE4EA39EA4CA5EC608882816A228B775F0824E23FF30C4EA6B2710DA59AD54B`).

	Classification: [EKSAK 1:1] (exercises ALL FOUR ARMv8 rounding modes FRINTA/FRINTM/FRINTP/FRINTZ,
	scalar & vector FCVTZS, non-trapping UDIV W, exact 32-bit MUL/MADD/MSUB, BIC ASR #31,
	NEON SUB/SMAX/MUL.2S, USHLL.2D, FNEG.4S, and exact 136-byte x8 sret padding preservation).
]]

local Memory = require("../vm/memory")
local Int64 = require("../vm/int64")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")
local ElfImage = require("../vm/elf_image")

export type LinearMemory = Memory.LinearMemory
export type Q128 = Neon128.Q128

export type RodataLayout = {
	baseAddr: number,
	mcScaleAddr: number,
	totalMountedBytes: number,
}

local F32_ONE: number = 0x3F800000
local F32_TWO: number = 0x40000000
local F32_NEG_TWO: number = 0xC0000000

-- Exact 8-byte `.rodata` constant at `0x0059A4B8..0x0059A4C0`: `{ 12, 24 }` (`0c00000018000000`)
local RODATA_MC_SCALE_WORDS: { number } = { 0x0000000C, 0x00000018 }

local SkyCloudAndMC = {}
SkyCloudAndMC.RODATA_MC_SCALE_RVA = 0x0059A4B8
SkyCloudAndMC.RODATA_MC_SCALE_BYTES = 8
SkyCloudAndMC.GRID_DESC_SIZE_BYTES = 0x88

function SkyCloudAndMC.mountRodata(mem: LinearMemory, baseAddr: number): RodataLayout
	local written: number = ElfImage.mountU32Words(mem, baseAddr, RODATA_MC_SCALE_WORDS)
	return {
		baseAddr = baseAddr,
		mcScaleAddr = baseAddr,
		totalMountedBytes = written,
	}
end

local function cloudSparseGridStepImpl(
	mem: LinearMemory,
	cellPtr: number,
	dimsPtr: number,
	subPtr: number,
	strideW: number,
	useFrintzControl: boolean
): number
	local buf: buffer = mem.buf
	local strideU32: number = bit32.band(strideW, 0xFFFFFFFF)
	local s1StrideF: number = Float754.ucvtfF32FromU32Bits(strideU32)

	-- 0x014A8F18..0x014A8F40 (axis 0): scvtf(sub[0]) / ucvtf(stride) -> frintm -> + scvtf(cell[0]) -> fcvtzs w10
	local sub0: number = buffer.readu32(buf, subPtr)
	local cell0: number = buffer.readu32(buf, cellPtr)
	local cell1: number = buffer.readu32(buf, cellPtr + 4)
	local q0F: number = Float754.divF32Bits(Float754.scvtfF32FromI32Bits(sub0), s1StrideF)
	q0F = if useFrintzControl then Float754.frintzF32Bits(q0F) else Float754.frintmF32Bits(q0F)
	local w10: number = Float754.fcvtzsI32FromF32Bits(Float754.addF32Bits(q0F, Float754.scvtfF32FromI32Bits(cell0)))
	buffer.writeu32(buf, cellPtr, w10)

	-- 0x014A8F44..0x014A8F5C (axis 1)
	local sub1: number = buffer.readu32(buf, subPtr + 4)
	local q1F: number = Float754.divF32Bits(Float754.scvtfF32FromI32Bits(sub1), s1StrideF)
	q1F = if useFrintzControl then Float754.frintzF32Bits(q1F) else Float754.frintmF32Bits(q1F)
	local w9: number = Float754.fcvtzsI32FromF32Bits(Float754.addF32Bits(q1F, Float754.scvtfF32FromI32Bits(cell1)))
	buffer.writeu32(buf, cellPtr + 4, w9)

	-- 0x014A8F60..0x014A8F80 (axis 2)
	local sub2: number = buffer.readu32(buf, subPtr + 8)
	local cell2: number = buffer.readu32(buf, cellPtr + 8)
	local q2F: number = Float754.divF32Bits(Float754.scvtfF32FromI32Bits(sub2), s1StrideF)
	q2F = if useFrintzControl then Float754.frintzF32Bits(q2F) else Float754.frintmF32Bits(q2F)
	local w8: number = Float754.fcvtzsI32FromF32Bits(Float754.addF32Bits(q2F, Float754.scvtfF32FromI32Bits(cell2)))
	buffer.writeu32(buf, cellPtr + 8, w8)

	-- 0x014A8F84..0x014A900C: unsigned bounds check after rejecting bit-31 negative cells
	local oob0: number = if bit32.btest(w10, 0x80000000)
		then 1
		else (if buffer.readu32(buf, dimsPtr) <= w10 then 1 else 0)
	local oob1: number = if bit32.btest(w9, 0x80000000)
		then 1
		else (if buffer.readu32(buf, dimsPtr + 4) <= w9 then 1 else 0)
	if bit32.btest(w8, 0x80000000) then
		return 0
	end
	if bit32.bor(oob0, oob1) ~= 0 then
		return 0
	end
	if buffer.readu32(buf, dimsPtr + 8) <= w8 then
		return 0
	end

	-- 0x014A8FC0..0x014A8FE8: in-bounds sub[i] = sub[i] - udiv(sub[i], stride) * stride (non-trapping on stride==0!)
	local curS0: number = buffer.readu32(buf, subPtr)
	local curS1: number = buffer.readu32(buf, subPtr + 4)
	local curS2: number = buffer.readu32(buf, subPtr + 8)
	local rem0: number = Int64.msub32(Int64.aarch64Udiv32(curS0, strideU32), strideU32, curS0)
	local rem1: number = Int64.msub32(Int64.aarch64Udiv32(curS1, strideU32), strideU32, curS1)
	local rem2: number = Int64.msub32(Int64.aarch64Udiv32(curS2, strideU32), strideU32, curS2)
	buffer.writeu32(buf, subPtr, rem0)
	buffer.writeu32(buf, subPtr + 4, rem1)
	buffer.writeu32(buf, subPtr + 8, rem2)
	return 1
end

-- Exact `[EKSAK 1:1]` reconstruction of `cloudSparseGridStep_014A8F10` (`0x014A8F10..0x014A9010`)
function SkyCloudAndMC.cloudSparseGridStep_014A8F10(
	mem: LinearMemory,
	cellPtr: number,
	dimsPtr: number,
	subPtr: number,
	strideW: number
): number
	return cloudSparseGridStepImpl(mem, cellPtr, dimsPtr, subPtr, strideW, false)
end

-- Negative control for `0x014A8F10`: replaces `FRINTM` (floor) with `FRINTZ` (trunc)
function SkyCloudAndMC.cloudSparseGridStep_frintzControl(
	mem: LinearMemory,
	cellPtr: number,
	dimsPtr: number,
	subPtr: number,
	strideW: number
): number
	return cloudSparseGridStepImpl(mem, cellPtr, dimsPtr, subPtr, strideW, true)
end

local function marchingCubesBuildGridImpl(
	mem: LinearMemory,
	rodata: RodataLayout,
	outPtr: number,
	minP: Q128,
	maxP: Q128,
	cellSizeBits: number,
	invScaleBits: number,
	useFrintnControl: boolean
)
	local buf: buffer = mem.buf
	local s2Raw: number = bit32.band(cellSizeBits, 0xFFFFFFFF)
	local s3InvScale: number = bit32.band(invScaleBits, 0xFFFFFFFF)

	-- 0x01953BC4..0x01953BDC: s2 = frinta(s3 * s2) / s3
	local s2: number = Float754.mulF32Bits(s3InvScale, s2Raw)
	local v5Neg2: Q128 = Neon128.movi2sLsl24(0xC0)
	local v6Pos2: Q128 = Neon128.movi2sLsl24(0x40)
	s2 = if useFrintnControl then Float754.frintnF32Bits(s2) else Float754.frintaF32Bits(s2)
	s2 = Float754.divF32Bits(s2, s3InvScale)

	-- 0x01953BE0..0x01953C1C: scale minP/maxP by s2, apply FRINTM/FRINTP and +/-2.0 margin
	local v2Scalar: Q128 = Neon128.fromU32Lanes(s2, 0, 0, 0)
	local v3: Q128 = Neon128.fmul2sLane(minP, v2Scalar, 0)
	local v4: Q128 = Neon128.fmul2sLane(maxP, v2Scalar, 0)
	local s0: number = Float754.mulF32Bits(s2, minP.s2)
	local s1: number = Float754.mulF32Bits(s2, maxP.s2)

	v3 = Neon128.fadd2s(Neon128.frintm2s(v3), v5Neg2)
	v4 = Neon128.fadd2s(Neon128.frintp2s(v4), v6Pos2)
	s1 = Float754.addF32Bits(Float754.frintpF32Bits(s1), F32_TWO)
	local s5: number = Float754.addF32Bits(Float754.frintmF32Bits(s0), F32_NEG_TWO)

	-- 0x01953C14..0x01953C74: FCVTZS, FRINTZ, signed >= 0 clamp (SMAX.2S & BIC ASR #31), USHLL.2D
	local v6Int: Q128 = Neon128.fcvtzs2s(v3)
	local v4Int: Q128 = Neon128.smax2s(Neon128.sub2s(Neon128.fcvtzs2s(v4), v6Int), Neon128.zero())
	local w9: number = (Float754.fcvtzsI32FromF32Bits(s1) - Float754.fcvtzsI32FromF32Bits(s5)) % Int64.TWO32
	w9 = bit32.band(w9, bit32.bnot(bit32.arshift(w9, 31)))

	local v3Origin: Q128 = Neon128.setLaneS(Neon128.frintz2s(v3), 2, Float754.frintzF32Bits(s5))
	local s1InvStep: number = Float754.divF32Bits(F32_ONE, s2)
	local w10DimX: number = v4Int.s0
	local w11DimY: number = v4Int.s1
	local v4DimsXY: Q128 = Neon128.ushll2dFrom2sZero(v4Int)

	-- 0x01953C74..0x01953CB0: compute surface-area index bounds & store GridDesc (0x88 B; [0x04..0x0F] untouched!)
	local q2Col3: Q128 = Neon128.setLaneS(Neon128.fneg4s(v3Origin), 3, F32_ONE)
	local q7Col0: Q128 = Neon128.fromU32Lanes(s2, 0, 0, 0)
	local q16Col1: Q128 = Neon128.fromU32Lanes(0, s2, 0, 0)
	local q0Col2: Q128 = Neon128.fromU32Lanes(0, 0, s2, 0)

	local w12SumYZ: number = (w11DimY + w9) % Int64.TWO32
	local w11ProdYZ: number = Int64.mul32(w11DimY, w9)
	local w10Area: number = Int64.madd32(w12SumYZ, w10DimX, w11ProdYZ)

	local d1Scale: Q128 = Neon128.fromU32Lanes(
		buffer.readu32(buf, rodata.mcScaleAddr),
		buffer.readu32(buf, rodata.mcScaleAddr + 4),
		0,
		0
	)
	local v1Counts: Q128 = Neon128.mul2s(Neon128.dup2sU32(w10Area), d1Scale)

	-- Exact store layout matching 0x01953C74..0x01953CB0 (leaving [outPtr+0x04..0x0F] untouched!)
	buffer.writeu32(buf, outPtr, s1InvStep)
	Neon128.storeQ128(mem, outPtr + 0x10, v3Origin)
	Neon128.storeQ128(mem, outPtr + 0x20, v4DimsXY)
	buffer.writeu32(buf, outPtr + 0x30, w9)
	buffer.writeu32(buf, outPtr + 0x34, 0)
	buffer.writeu32(buf, outPtr + 0x38, v1Counts.s0)
	buffer.writeu32(buf, outPtr + 0x3C, v1Counts.s1)
	Neon128.storeQ128(mem, outPtr + 0x40, q7Col0)
	Neon128.storeQ128(mem, outPtr + 0x50, q16Col1)
	Neon128.storeQ128(mem, outPtr + 0x60, q0Col2)
	Neon128.storeQ128(mem, outPtr + 0x70, q2Col3)
	buffer.writeu32(buf, outPtr + 0x80, 0)
	buffer.writeu32(buf, outPtr + 0x84, 0)
end

-- Exact `[EKSAK 1:1]` reconstruction of `marchingCubesBuildGrid_01953BBC` (`0x01953BBC..0x01953CBC`)
function SkyCloudAndMC.marchingCubesBuildGrid_01953BBC(
	mem: LinearMemory,
	rodata: RodataLayout,
	outPtr: number,
	minP: Q128,
	maxP: Q128,
	cellSizeBits: number,
	invScaleBits: number
)
	marchingCubesBuildGridImpl(mem, rodata, outPtr, minP, maxP, cellSizeBits, invScaleBits, false)
end

-- Negative control for `0x01953BBC`: replaces `FRINTA` (ties away from zero) with `FRINTN` (ties to even)
function SkyCloudAndMC.marchingCubesBuildGrid_frintnControl(
	mem: LinearMemory,
	rodata: RodataLayout,
	outPtr: number,
	minP: Q128,
	maxP: Q128,
	cellSizeBits: number,
	invScaleBits: number
)
	marchingCubesBuildGridImpl(mem, rodata, outPtr, minP, maxP, cellSizeBits, invScaleBits, true)
end

return SkyCloudAndMC
