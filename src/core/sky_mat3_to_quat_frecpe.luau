--!strict
--!native
--!optimize 2

--[[
	src/core/sky_mat3_to_quat_frecpe.luau
	Session-9 Clean-Room Deterministic Reconstruction of Sky 0.35.2 Core Math Kernel:
	  Slice #11 (`SLICE_11_SKY_MAT3_TO_QUAT_FRECPE`, domain: `TRANSFORM_ROTATION_MATH`)

	Source Binary: `bin/libBootloader.so` (ELF64 AArch64, Android API 26 / NDK r28c, Clang 19.0.1)
	Target FDE (480 B, 120 instructions, 0 PLT, 0 BLR, 0 SVC, 4 FRECPE, 8 FRECPS, 1 FCCMP):
	  `mat3ToQuat_00DEF8A0` (`0x00DEF8A0..0x00DEFA80`, FDE `0x0075EAA8`, CIE `0x0072E160`)
	  AAPCS64 ABI:
	    X0 = `SkyQuat4f *outQuat` (16-byte aligned store `[X0 + 0..15]`)
	    Q0 = `col0` (`m00, m10, m20, w0`)
	    Q1 = `col1` (`m01, m11, m21, w1`)
	    Q2 = `col2` (`m02, m12, m22, w2`)
	  Algorithm:
	    4-branch Shepperd 3x3 rotation matrix -> quaternion extraction using ARMv8 hardware
	    2-step Newton-Raphson reciprocal (`FRECPE V.2S` + 2x `FRECPS V.2S`) and conditional
	    floating-point compare (`FCCMP S0, S4, #8, ge`).

	Also exports `mat3ToQuat_fdivControl` (negative control replacing `FRECPE`+2x`FRECPS`
	with exact IEEE-754 `FDIV(1.0f, s+s)` to prove mandatory 1-ULP hardware NR divergence
	across all 4 Shepperd branches).

	Classification: [EKSAK 1:1] (zero host FP approximations, zero `math.lerp`, zero FMA drift).
]]

local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")

export type Q128 = Neon128.Q128

local F32_ONE: number = 0x3F800000
local F32_HALF: number = 0x3F000000
local F32_ZERO: number = 0x00000000
local V2S_HALF: Q128 = Neon128.fromU32Lanes(F32_HALF, F32_HALF, 0, 0)

local SkyMat3ToQuat = {}

-- Exact ARMv8 2-step hardware Newton-Raphson reciprocal sequence (`0x00DEF8F0..0x00DEF910` etc.):
--   fadd   s4, s3, s3
--   frecpe v5.2s, v4.2s
--   frecps v6.2s, v4.2s, v5.2s
--   fmul   v5.2s, v6.2s, v5.2s
--   frecps v4.2s, v4.2s, v5.2s
--   fmul   v4.2s, v5.2s, v4.2s
local function recip2StepNr(s3: number): Q128
	local s4: number = Float754.addF32Bits(s3, s3)
	local v4: Q128 = Neon128.fromU32Lanes(s4, 0, 0, 0)
	local v5: Q128 = Neon128.frecpe2s(v4)
	local v6: Q128 = Neon128.frecps2s(v4, v5)
	v5 = Neon128.fmul2s(v6, v5)
	v4 = Neon128.frecps2s(v4, v5)
	return Neon128.fmul2s(v5, v4)
end

-- Negative-control reciprocal: replaces `FRECPE` + 2x `FRECPS` with exact `FDIV(1.0f, s3 + s3)`.
local function recipExactFdiv(s3: number): Q128
	local s4: number = Float754.addF32Bits(s3, s3)
	return Neon128.fromU32Lanes(Float754.divF32Bits(F32_ONE, s4), 0, 0, 0)
end

local function mat3ToQuatImpl(
	mem: Memory.LinearMemory,
	outQuatPtr: number,
	col0: Q128,
	col1: Q128,
	col2: Q128,
	useHardwareNr: boolean
): Q128
	-- Common prologue (`0x00DEF8A8..0x00DEF8D0`)
	local s0: number = col0.s0
	local s3: number = col1.s1
	local s4: number = col2.s2
	local s5: number = Float754.addF32Bits(s0, s3)
	local s6: number = Float754.addF32Bits(s5, s4)

	local qOut: Q128

	if Float754.aarch64FcmpGeF32(s6, F32_ZERO) then
		-- Branch A (`0x00DEF93C..0x00DEF99C`): trace >= 0.0 -> largest component is w
		local v7: Q128 = Neon128.ext16b(col0, col0, 8)
		local m10: number = col0.s1
		local sRad: number = Float754.addF32Bits(s6, F32_ONE)
		local sSqrt: number = Float754.sqrtF32Bits(sRad)
		local v4: Q128 = if useHardwareNr then recip2StepNr(sSqrt) else recipExactFdiv(sSqrt)
		local v6Ext: Q128 = Neon128.ext16b(col1, col1, 8)
		local diff10_01: number = Float754.subF32Bits(m10, col1.s0)
		local v6Zip: Q128 = Neon128.zip1_2s(v6Ext, col2)
		local v2Ext: Q128 = Neon128.ext8b(col2, v7, 4)
		local v2Sub: Q128 = Neon128.fsub2s(v6Zip, v2Ext)
		local v0Low: Q128 = Neon128.fmul2sLane(v2Sub, v4, 0)
		local v4Pair: Q128 = Neon128.fromU32Lanes(v4.s0, sSqrt, 0, 0)
		local v5Pair: Q128 = Neon128.fromU32Lanes(diff10_01, V2S_HALF.s1, 0, 0)
		local v1High: Q128 = Neon128.fmul2s(v4Pair, v5Pair)
		qOut = Neon128.movD1FromD0(v0Low, v1High)
	else
		-- `fcmp s0, s3; fccmp s0, s4, #8, ge; b.ge #0xdef9a0`
		local n0: boolean, z0: boolean, c0: boolean, v0f: boolean = Float754.aarch64FcmpF32NZCV(s0, s3)
		local n1: boolean, z1: boolean, c1: boolean, v1f: boolean =
			Float754.aarch64FccmpF32NZCV(n0, z0, c0, v0f, "ge", s0, s4, 8)

		if Float754.aarch64CondHolds(n1, z1, c1, v1f, "ge") then
			-- Branch B (`0x00DEF9A0..0x00DEFA0C`): m00 >= m11 && m00 >= m22 -> largest component is x
			local sum11_22: number = Float754.addF32Bits(s3, s4)
			local sRad: number = Float754.addF32Bits(Float754.subF32Bits(F32_ONE, sum11_22), s0)
			local sSqrt: number = Float754.sqrtF32Bits(sRad)
			local v4: Q128 = if useHardwareNr then recip2StepNr(sSqrt) else recipExactFdiv(sSqrt)
			local m10: number = col0.s1
			local v0Ext: Q128 = Neon128.ext16b(col0, col0, 8)
			local v7Add: Q128 = Neon128.fadd2s(v0Ext, col2)
			local v5Dup: Q128 = Neon128.dup2sLane(col1, 2)
			local sum10_01: number = Float754.addF32Bits(m10, col1.s0)
			local v6Dup: Q128 = Neon128.dup2sLane(v4, 0)
			local v0Sub: Q128 = Neon128.fsub2s(v5Dup, col2)
			local v6Pair: Q128 = Neon128.fromU32Lanes(sSqrt, v6Dup.s1, 0, 0)
			local v2Pair: Q128 = Neon128.fromU32Lanes(V2S_HALF.s0, sum10_01, 0, 0)
			local v7Pair: Q128 = Neon128.fromU32Lanes(v7Add.s0, v0Sub.s1, 0, 0)
			local v0Low: Q128 = Neon128.fmul2s(v6Pair, v2Pair)
			local v1High: Q128 = Neon128.fmul2sLane(v7Pair, v4, 0)
			qOut = Neon128.movD1FromD0(v0Low, v1High)
		elseif Float754.aarch64FcmpGeF32(s3, s4) then
			-- Branch C (`0x00DEFA10..0x00DEFA7C`): m11 >= m22 -> largest component is y
			local sum00_22: number = Float754.addF32Bits(s0, s4)
			local v7Dup: Q128 = Neon128.dup2sLane(col1, 2)
			local sRad: number = Float754.addF32Bits(Float754.subF32Bits(F32_ONE, sum00_22), s3)
			local sSqrt: number = Float754.sqrtF32Bits(sRad)
			local v4: Q128 = if useHardwareNr then recip2StepNr(sSqrt) else recipExactFdiv(sSqrt)
			local m10: number = col0.s1
			local v0Ext: Q128 = Neon128.ext16b(col0, col0, 8)
			local sum10_01: number = Float754.addF32Bits(m10, col1.s0)
			local v6Add: Q128 = Neon128.fadd2s(col2, v7Dup)
			local v0Sub: Q128 = Neon128.fsub2s(col2, v0Ext)
			local v0Pair: Q128 = Neon128.ext8b(v6Add, v0Sub, 4)
			local v2Pair: Q128 = Neon128.fromU32Lanes(v4.s0, sSqrt, 0, 0)
			local v5Pair: Q128 = Neon128.fromU32Lanes(sum10_01, V2S_HALF.s1, 0, 0)
			local v1High: Q128 = Neon128.fmul2sLane(v0Pair, v4, 0)
			local v0Low: Q128 = Neon128.fmul2s(v2Pair, v5Pair)
			qOut = Neon128.movD1FromD0(v0Low, v1High)
		else
			-- Branch D (`0x00DEF8D4..0x00DEF938`): fallthrough -> largest component is z
			local v7: Q128 = Neon128.ext16b(col0, col0, 8)
			local m10: number = col0.s1
			local sRad: number = Float754.subF32Bits(Float754.addF32Bits(s4, F32_ONE), s5)
			local diff10_01: number = Float754.subF32Bits(m10, col1.s0)
			local sSqrt: number = Float754.sqrtF32Bits(sRad)
			local v4: Q128 = if useHardwareNr then recip2StepNr(sSqrt) else recipExactFdiv(sSqrt)
			local v6Ext: Q128 = Neon128.ext16b(col1, col1, 8)
			local v1Pair: Q128 = Neon128.fromU32Lanes(V2S_HALF.s0, diff10_01, 0, 0)
			local v5Zip: Q128 = Neon128.zip1_2s(v7, v6Ext)
			local v6Dup: Q128 = Neon128.dup2sLane(v4, 0)
			local v2Add: Q128 = Neon128.fadd2s(v5Zip, col2)
			local v6Pair: Q128 = Neon128.fromU32Lanes(sSqrt, v6Dup.s1, 0, 0)
			local v0Low: Q128 = Neon128.fmul2sLane(v2Add, v4, 0)
			local v1High: Q128 = Neon128.fmul2s(v6Pair, v1Pair)
			qOut = Neon128.movD1FromD0(v0Low, v1High)
		end
	end

	Neon128.storeQ128(mem, outQuatPtr, qOut)
	return qOut
end

function SkyMat3ToQuat.mat3ToQuat_00DEF8A0(
	mem: Memory.LinearMemory,
	outQuatPtr: number,
	col0: Q128,
	col1: Q128,
	col2: Q128
): Q128
	return mat3ToQuatImpl(mem, outQuatPtr, col0, col1, col2, true)
end

function SkyMat3ToQuat.mat3ToQuat_fdivControl(
	mem: Memory.LinearMemory,
	outQuatPtr: number,
	col0: Q128,
	col1: Q128,
	col2: Q128
): Q128
	return mat3ToQuatImpl(mem, outQuatPtr, col0, col1, col2, false)
end

return SkyMat3ToQuat
