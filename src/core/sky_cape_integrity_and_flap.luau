--!strict
--!native
--!optimize 2

--[[
	src/core/sky_cape_integrity_and_flap.luau
	[EKSAK 1:1] Deterministic Luau reconstruction of Sky 0.35.2 Core Gameplay Slice #6
	(`SLICE_06_SKY_CAPE_INTEGRITY_AND_FLAP`, domain `AVATAR_ENERGY_FLIGHT_HEALTH`)
	from `bin/libBootloader.so` (AArch64 / AAPCS64):

	  1. `evalCapeIntegrityCurve_01827824` (`0x01827824..0x018278D4`, 176 B, 44 insns, FDE `0x00960700`)
	     Dual-branch quintic Perlin smootherstep (`6t^5 - 15t^4 + 10t^3`) using 6 scalar
	     `FMADD`, `FDIV` by `0x3FE66666`, `FCMP/B.LE`, and `FMAXNM`/`FMINNM`, returning scalar `S0`.
	  2. `flapNormalizedCross3_022DADB8` (`0x022DADB8..0x022DAE24`, 108 B, 27 insns, FDE `0x00B487B8`)
	     NEON 3D normalized cross-product kernel executing exact `UZP1`/`EXT #0xC`/`FMUL`/
	     `FMLS`/`FSQRT`/`FCMP(#0x3727C5AC)/DUP/FDIV V.4S` sequence (preserving exact lane-3 bits),
	     returning 128-bit `Q0`.

	Also exports `*_unfusedControl` negative-control mirrors that replace hardware `FMADD`/`FMLS`
	with unfused `FMUL` + `FADD`/`FSUB` to prove FMA divergence on mandatory proof vectors.
]]

local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")

type LinearMemory = Memory.LinearMemory
type Q128 = Neon128.Q128

local SkyCapeAndFlap = {}

-- Exact IEEE-754 binary32 bit constants embedded in `0x01827824` & `0x022DADB8`
local F32_ZERO: number = 0x00000000
local F32_POS_HALF: number = 0x3F000000 -- +0.5f
local F32_NEG_QUARTER: number = 0xBE800000 -- -0.25f
local F32_POS_ONE: number = 0x3F800000 -- +1.0f
local F32_POS_SIX: number = 0x40C00000 -- +6.0f
local F32_NEG_SIX: number = 0xC0C00000 -- -6.0f
local F32_POS_TEN: number = 0x41200000 -- +10.0f
local F32_NEG_TEN: number = 0xC1200000 -- -10.0f
local F32_POS_FIFTEEN: number = 0x41700000 -- +15.0f
local F32_NEG_FIFTEEN: number = 0xC1700000 -- -15.0f
local F32_DIV_1_8: number = 0x3FE66666 -- 1.7999999523162842f (`mov w8,#0x6666; movk w8,#0x3fe6,lsl #16`)
local F32_EPS_1E_5: number = 0x3727C5AC -- 9.999999747378752e-6f (`mov w8,#0xc5ac; movk w8,#0x3727,lsl #16`)

SkyCapeAndFlap.CAPE_FADE_OUT_TIMER_OFF = 0x1C
SkyCapeAndFlap.CAPE_FADE_IN_TIMER_OFF = 0x20
SkyCapeAndFlap.CONST_DIV_1_8_BITS = F32_DIV_1_8
SkyCapeAndFlap.CONST_EPS_1E_5_BITS = F32_EPS_1E_5

-- FDE 1 (`[EKSAK 1:1]`): `0x01827824..0x018278D4` (`176` B, `44` insns, `6` scalar `FMADD`)
function SkyCapeAndFlap.evalCapeIntegrityCurve_01827824(mem: LinearMemory, statePtr: number): number
	local buf: buffer = mem.buf
	local s0: number = buffer.readu32(buf, statePtr + 0x1C)
	-- `0x01827830: fcmp s0, #0.0; b.le #0x182787c` (branches on `<= 0.0` OR any NaN)
	if not Float754.aarch64FcmpLeF32(s0, F32_ZERO) then
		-- Branch 1 (`+0x1C > 0.0`): descending quintic smootherstep `1 - t^3*(t*(6t - 15) + 10)`
		s0 = Float754.fmaF32Bits(s0, F32_POS_HALF, F32_NEG_QUARTER) -- `0x01827844: fmadd s0, s0, #0.5, #-0.25`
		s0 = Float754.aarch64FmaxnmF32Bits(s0, F32_ZERO) -- `0x01827850: fmaxnm s0, s0, #0.0`
		s0 = Float754.aarch64FminnmF32Bits(s0, F32_POS_ONE) -- `0x01827858: fminnm s0, s0, #1.0`
		local s4: number = Float754.mulF32Bits(s0, s0) -- `0x0182785C: fmul s4, s0, s0`
		local s2: number = Float754.fmaF32Bits(s0, F32_NEG_SIX, F32_POS_FIFTEEN) -- `0x01827860: fmadd s2, s0, #-6.0, #15.0`
		s4 = Float754.mulF32Bits(s4, s0) -- `0x01827868: fmul s4, s4, s0`
		s0 = Float754.fmaF32Bits(s2, s0, F32_NEG_TEN) -- `0x0182786C: fmadd s0, s2, s0, #-10.0`
		s0 = Float754.fmaF32Bits(s4, s0, F32_POS_ONE) -- `0x01827870: fmadd s0, s4, s0, #1.0`
		return s0
	end

	-- Branch 2 (`+0x1C <= 0.0` or NaN): check `[x0 + 0x20]`
	local s1: number = buffer.readu32(buf, statePtr + 0x20)
	if Float754.aarch64FcmpLeF32(s1, F32_ZERO) then
		return F32_ZERO -- `0x01827880: movi d0, #0`
	end

	-- Ascending quintic smootherstep `t^3*(t*(6t - 15) + 10)` over `t = clamp([+0x20] / 1.8f, 0, 1)`
	s0 = Float754.divF32Bits(s1, F32_DIV_1_8) -- `0x0182789C: fdiv s0, s1, #0x3FE66666`
	s0 = Float754.aarch64FmaxnmF32Bits(s0, F32_ZERO) -- `0x018278A4: fmaxnm s0, s0, #0.0`
	s0 = Float754.aarch64FminnmF32Bits(s0, F32_POS_ONE) -- `0x018278AC: fminnm s0, s0, #1.0`
	local s3: number = Float754.mulF32Bits(s0, s0) -- `0x018278B4: fmul s3, s0, s0`
	local p1: number = Float754.fmaF32Bits(s0, F32_POS_SIX, F32_NEG_FIFTEEN) -- `0x018278B8: fmadd s1, s0, #6.0, #-15.0`
	s3 = Float754.mulF32Bits(s3, s0) -- `0x018278C0: fmul s3, s3, s0`
	s0 = Float754.fmaF32Bits(p1, s0, F32_POS_TEN) -- `0x018278C4: fmadd s0, s1, s0, #10.0`
	s0 = Float754.mulF32Bits(s3, s0) -- `0x018278C8: fmul s0, s3, s0`
	return s0
end

-- Negative-control mirror for FDE 1 replacing every `FMADD` with unfused `FMUL + FADD`
function SkyCapeAndFlap.evalCapeIntegrityCurve_unfusedControl(mem: LinearMemory, statePtr: number): number
	local buf: buffer = mem.buf
	local s0: number = buffer.readu32(buf, statePtr + 0x1C)
	if not Float754.aarch64FcmpLeF32(s0, F32_ZERO) then
		s0 = Float754.addF32Bits(Float754.mulF32Bits(s0, F32_POS_HALF), F32_NEG_QUARTER)
		s0 = Float754.aarch64FmaxnmF32Bits(s0, F32_ZERO)
		s0 = Float754.aarch64FminnmF32Bits(s0, F32_POS_ONE)
		local s4: number = Float754.mulF32Bits(s0, s0)
		local s2: number = Float754.addF32Bits(Float754.mulF32Bits(s0, F32_NEG_SIX), F32_POS_FIFTEEN)
		s4 = Float754.mulF32Bits(s4, s0)
		s0 = Float754.addF32Bits(Float754.mulF32Bits(s2, s0), F32_NEG_TEN)
		s0 = Float754.addF32Bits(Float754.mulF32Bits(s4, s0), F32_POS_ONE)
		return s0
	end

	local s1: number = buffer.readu32(buf, statePtr + 0x20)
	if Float754.aarch64FcmpLeF32(s1, F32_ZERO) then
		return F32_ZERO
	end

	s0 = Float754.divF32Bits(s1, F32_DIV_1_8)
	s0 = Float754.aarch64FmaxnmF32Bits(s0, F32_ZERO)
	s0 = Float754.aarch64FminnmF32Bits(s0, F32_POS_ONE)
	local s3: number = Float754.mulF32Bits(s0, s0)
	local p1: number = Float754.addF32Bits(Float754.mulF32Bits(s0, F32_POS_SIX), F32_NEG_FIFTEEN)
	s3 = Float754.mulF32Bits(s3, s0)
	s0 = Float754.addF32Bits(Float754.mulF32Bits(p1, s0), F32_POS_TEN)
	s0 = Float754.mulF32Bits(s3, s0)
	return s0
end

-- FDE 2 (`[EKSAK 1:1]`): `0x022DADB8..0x022DAE24` (`108` B, `27` insns)
-- NEON 3D normalized cross product preserving exact instruction order and lane-3 propagation.
function SkyCapeAndFlap.flapNormalizedCross3_022DADB8(mem: LinearMemory, ptrU: number, ptrV: number): Q128
	local v0: Q128 = Neon128.loadQ128(mem, ptrU) -- `0x022DADC0: ldr q0, [x0]`
	local v2: Q128 = Neon128.loadQ128(mem, ptrV) -- `0x022DADC4: ldr q2, [x1]`

	local v1: Q128 = Neon128.uzp1_4s(v0, v0) -- `0x022DADD0: uzp1 v1.4s, v0.4s, v0.4s`
	local v3: Q128 = Neon128.uzp1_4s(v2, v2) -- `0x022DADD4: uzp1 v3.4s, v2.4s, v2.4s`
	v1 = Neon128.ext16b(v1, v0, 12) -- `0x022DADD8: ext v1.16b, v1.16b, v0.16b, #0xc`
	local v4: Q128 = Neon128.fmul4s(v2, v1) -- `0x022DADDC: fmul v4.4s, v2.4s, v1.4s`
	v1 = Neon128.ext16b(v3, v2, 12) -- `0x022DADE0: ext v1.16b, v3.16b, v2.16b, #0xc`
	v4 = Neon128.fmls4s(v4, v1, v0) -- `0x022DADE8: fmls v4.4s, v1.4s, v0.4s`

	local sq: Q128 = Neon128.fmul4s(v4, v4) -- `0x022DADEC: fmul v0.4s, v4.4s, v4.4s`
	-- Exact scalar addition order: `(v0.s[2] + v0.s[0]) + v0.s[1]`
	local sumXY: number = Float754.addF32Bits(sq.s2, sq.s0) -- `0x022DADF4: fadd s1, s1, s0`
	local sumXYZ: number = Float754.addF32Bits(sumXY, sq.s1) -- `0x022DADFC: fadd s0, s1, s0`
	local magBits: number = Float754.sqrtF32Bits(sumXYZ) -- `0x022DAE00: fsqrt s1, s0`

	local out: Q128 = Neon128.uzp1_4s(v4, v4) -- `0x022DAE04: uzp1 v0.4s, v4.4s, v4.4s`
	out = Neon128.ext16b(out, v4, 12) -- `0x022DAE08: ext v0.16b, v0.16b, v4.16b, #0xc`

	-- `0x022DAE0C: fcmp s1, s2(#0x3727C5AC); b.le #0x22dae1c`
	if not Float754.aarch64FcmpLeF32(magBits, F32_EPS_1E_5) then
		local magBroadcast: Q128 = Neon128.dup4sLane(Neon128.fromU32Lanes(magBits, 0, 0, 0), 0) -- `0x022DAE14: dup v1.4s, v1.s[0]`
		out = Neon128.fdiv4s(out, magBroadcast) -- `0x022DAE18: fdiv v0.4s, v0.4s, v1.4s`
	end
	return out
end

-- Negative-control mirror for FDE 2 replacing `FMLS` with unfused `FSUB(v4, FMUL(v1, v0))`
function SkyCapeAndFlap.flapNormalizedCross3_unfusedControl(mem: LinearMemory, ptrU: number, ptrV: number): Q128
	local v0: Q128 = Neon128.loadQ128(mem, ptrU)
	local v2: Q128 = Neon128.loadQ128(mem, ptrV)

	local v1: Q128 = Neon128.uzp1_4s(v0, v0)
	local v3: Q128 = Neon128.uzp1_4s(v2, v2)
	v1 = Neon128.ext16b(v1, v0, 12)
	local v4: Q128 = Neon128.fmul4s(v2, v1)
	v1 = Neon128.ext16b(v3, v2, 12)
	v4 = Neon128.fsub4s(v4, Neon128.fmul4s(v1, v0)) -- Unfused control!

	local sq: Q128 = Neon128.fmul4s(v4, v4)
	local sumXY: number = Float754.addF32Bits(sq.s2, sq.s0)
	local sumXYZ: number = Float754.addF32Bits(sumXY, sq.s1)
	local magBits: number = Float754.sqrtF32Bits(sumXYZ)

	local out: Q128 = Neon128.uzp1_4s(v4, v4)
	out = Neon128.ext16b(out, v4, 12)

	if not Float754.aarch64FcmpLeF32(magBits, F32_EPS_1E_5) then
		local magBroadcast: Q128 = Neon128.dup4sLane(Neon128.fromU32Lanes(magBits, 0, 0, 0), 0)
		out = Neon128.fdiv4s(out, magBroadcast)
	end
	return out
end

return SkyCapeAndFlap
