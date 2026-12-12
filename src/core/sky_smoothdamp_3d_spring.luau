--!strict
--!native
--!optimize 2

--[[
	src/core/sky_smoothdamp_3d_spring.luau
	[EKSAK 1:1] Deterministic Luau reconstruction of Sky 0.35.2 Core Gameplay Slice #7
	(`SLICE_07_SKY_SMOOTHDAMP_3D_SPRING`, domain `ECONOMY_WAX_CANDLE_COLLECTIBLES` / shared 3D spring)
	from `bin/libBootloader.so` (AArch64 / AAPCS64):

	  - `smoothDamp3D_0298454C` (`0x0298454C..0x02984644`, 248 B, 62 insns, FDE `0x00C60B00`)
	    Critically damped 3D spring (`0.48f`/`0.235f` cubic Padé denominator) proving:
	      * Scalar FP args `S0` (smoothTime), `S1` (maxSpeed), `S2` (deltaTime),
	      * 64-bit ASIMD `V.2S` ops (`FADDP`, `FMUL`, `FADD`, `FSUB`, `FDIV`, `FMLA`, `FMLS`,
	        `DUP`, `FMOV D`) with strict architectural upper-64-bit zeroing (`s2 = 0, s3 = 0`),
	      * `FCMP + FCSEL ..., mi` (`N == 1`, strictly FALSE on NaN!),
	      * In-place 16-byte `Q3` velocity writeback to `[velPtr]` (`s3 == 0x00000000`),
	      * 9 hardware fused-multiply-add/sub instructions (`4` scalar `FMADD`, `1` scalar `FMSUB`,
	        `1` scalar indexed `FMLA`, `2` NEON `FMLA V.2S`, `1` NEON `FMLS V.2S`).

	Also exports `smoothDamp3D_unfusedControl` replacing all 9 FMA instructions with unfused
	`FMUL` + `FADD`/`FSUB` to witness hardware FMA divergence on mandatory proof vectors.
]]

local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")

type LinearMemory = Memory.LinearMemory
type Q128 = Neon128.Q128

local SkySmoothDamp = {}

local F32_MIN_SMOOTH_TIME: number = 0x38D1B717 -- 1e-4f (0.00009999999747378752)
local F32_TWO: number = 0x40000000 -- 2.0f
local F32_ONE: number = 0x3F800000 -- 1.0f
local F32_CUBIC_C3: number = 0x3E70A3D7 -- 0.235f
local F32_QUAD_C2: number = 0x3EF5C28F -- 0.48f

SkySmoothDamp.CONST_MIN_SMOOTH_TIME_BITS = F32_MIN_SMOOTH_TIME
SkySmoothDamp.CONST_CUBIC_C3_BITS = F32_CUBIC_C3
SkySmoothDamp.CONST_QUAD_C2_BITS = F32_QUAD_C2

-- `[EKSAK 1:1]` 1:1 instruction-order reconstruction of `0x0298454C..0x02984644`
function SkySmoothDamp.smoothDamp3D_0298454C(
	mem: LinearMemory,
	curPtr: number,
	targetPtr: number,
	velPtr: number,
	smoothTimeBits: number,
	maxSpeedBits: number,
	deltaTimeBits: number
): Q128
	local v3: Q128 = Neon128.loadQ128(mem, curPtr) -- `0x02984558: ldr q3, [x0]`
	local v4: Q128 = Neon128.loadQ128(mem, targetPtr) -- `0x0298455C: ldr q4, [x1]`
	local s0: number = bit32.band(smoothTimeBits, 0xFFFFFFFF)
	local s1: number = bit32.band(maxSpeedBits, 0xFFFFFFFF)
	local s2: number = bit32.band(deltaTimeBits, 0xFFFFFFFF)
	local s5: number = F32_MIN_SMOOTH_TIME

	v4 = Neon128.fsub4s(v3, v4) -- `0x02984568: fsub v4.4s, v3.4s, v4.4s`
	-- `0x0298456C: fcmp s0, s5; 0x02984574: fcsel s0, s5, s0, mi` (`N==1`, FALSE on NaN)
	s0 = Float754.aarch64FcselF32(Float754.aarch64FcmpMiF32(s0, s5), s5, s0)
	local v6: Q128 = Neon128.fmul2s(v4, v4) -- `0x02984570: fmul v6.2s, v4.2s, v4.2s`
	s5 = v4.s2 -- `0x02984578: mov s5, v4.s[2]`
	local s6: number = Neon128.faddpS_2s(v6) -- `0x0298457C: faddp s6, v6.2s`
	s1 = Float754.mulF32Bits(s0, s1) -- `0x02984580: fmul s1, s0, s1`
	s6 = Float754.fmaF32Bits(s5, v4.s2, s6) -- `0x02984584: fmla s6, s5, v4.s[2]` (FMA #1)
	local s7: number = Float754.mulF32Bits(s1, s1) -- `0x02984588: fmul s7, s1, s1`

	-- `0x0298458C: fcmp s6, s7; 0x02984590: b.le #0x29845ac`
	if not Float754.aarch64FcmpLeF32(s6, s7) then
		s6 = Float754.sqrtF32Bits(s6) -- `0x02984594: fsqrt s6, s6`
		local qMaxC: Q128 = Neon128.fromU32Lanes(s1, 0, 0, 0)
		v4 = Neon128.fmul2sLane(v4, qMaxC, 0) -- `0x02984598: fmul v4.2s, v4.2s, v1.s[0]`
		s1 = Float754.mulF32Bits(s5, s1) -- `0x0298459C: fmul s1, s5, s1`
		local v7: Q128 = Neon128.dup2sLane(Neon128.fromU32Lanes(s6, 0, 0, 0), 0) -- `0x029845A0: dup v7.2s, v6.s[0]`
		v4 = Neon128.fdiv2s(v4, v7) -- `0x029845A4: fdiv v4.2s, v4.2s, v7.2s`
		s5 = Float754.divF32Bits(s1, s6) -- `0x029845A8: fdiv s5, s1, s6`
	end

	-- `0x029845AC..0x029845F4`: Padé cubic exp(-omega*dt) approximation
	local s18: number = Float754.subF32Bits(v3.s2, s5) -- `0x029845CC/D4: s18 = v3.s[2] - s5`
	local omega: number = Float754.divF32Bits(F32_TWO, s0) -- `0x029845D0: fdiv s1, #2.0, s0`
	local x: number = Float754.mulF32Bits(omega, s2) -- `0x029845D8: fmul s0, s1, s2`
	local x2: number = Float754.mulF32Bits(x, x) -- `0x029845DC: fmul s17, s0, s0`
	local poly: number = Float754.fmaF32Bits(x, F32_CUBIC_C3, F32_QUAD_C2) -- `0x029845E0: fmadd s7, s0, #0.235, #0.48` (FMA #2)
	local onePlusX: number = Float754.addF32Bits(x, F32_ONE) -- `0x029845E4: fadd s0, s0, #1.0`
	local v16: Q128 = Neon128.loadQ128(mem, velPtr) -- `0x029845E8: ldr q16, [x2]`
	local denom: number = Float754.fmaF32Bits(x2, poly, onePlusX) -- `0x029845EC: fmadd s0, s17, s7, s0` (FMA #3)
	local velZ: number = v16.s2 -- `0x029845F0: mov s7, v16.s[2]`
	local expFactor: number = Float754.divF32Bits(F32_ONE, denom) -- `0x029845F4: fdiv s6, #1.0, s0`

	-- `0x029845F8..0x02984638`: coupled 2S (X,Y) + scalar (Z) spring update with upper-64-bit zeroing
	local qOmega: Q128 = Neon128.fromU32Lanes(omega, 0, 0, 0)
	local qDt: Q128 = Neon128.fromU32Lanes(s2, 0, 0, 0)
	local qExp: Q128 = Neon128.fromU32Lanes(expFactor, 0, 0, 0)

	local v0: Q128 = Neon128.fmovD(v16) -- `0x029845F8: fmov d0, d16`
	local s17: number = Float754.fmaF32Bits(s5, omega, velZ) -- `0x029845FC: fmadd s17, s5, s1, s7` (FMA #4)
	v0 = Neon128.fmla2sLane(v0, v4, qOmega, 0) -- `0x02984600: fmla v0.2s, v4.2s, v1.s[0]` (FMA #5)
	s17 = Float754.mulF32Bits(s17, s2) -- `0x02984604: fmul s17, s17, s2`
	local v2: Q128 = Neon128.fmul2sLane(v0, qDt, 0) -- `0x02984608: fmul v2.2s, v0.2s, v2.s[0]`
	v0 = Neon128.fsub2s(v3, v4) -- `0x0298460C: fsub v0.2s, v3.2s, v4.2s`
	v3 = Neon128.fadd2s(v2, v4) -- `0x02984610: fadd v3.2s, v2.2s, v4.2s`
	v16 = Neon128.fmls2sLane(v16, v2, qOmega, 0) -- `0x02984614: fmls v16.2s, v2.2s, v1.s[0]` (FMA #6)
	local newVelZPre: number = Float754.aarch64FmsubF32(s17, omega, velZ) -- `0x02984618: fmsub s1, s17, s1, s7` (FMA #7)
	local s4: number = Float754.addF32Bits(s17, s5) -- `0x0298461C: fadd s4, s17, s5`
	v0 = Neon128.fmla2sLane(v0, v3, qExp, 0) -- `0x02984620: fmla v0.2s, v3.2s, v6.s[0]` (FMA #8)
	v3 = Neon128.fmul2sLane(v16, qExp, 0) -- `0x02984624: fmul v3.2s, v16.2s, v6.s[0]`
	local newVelZ: number = Float754.mulF32Bits(newVelZPre, expFactor) -- `0x02984628: fmul s1, s1, s6`
	local newPosZ: number = Float754.fmaF32Bits(s4, expFactor, s18) -- `0x0298462C: fmadd s2, s4, s6, s18` (FMA #9)
	-- `0x02984630: mov v3.s[2], v1.s[0]`; `0x02984634: mov v0.s[2], v2.s[0]` (lane 3 remains 0x00000000!)
	v3 = Neon128.setLaneS(v3, 2, newVelZ)
	v0 = Neon128.setLaneS(v0, 2, newPosZ)
	Neon128.storeQ128(mem, velPtr, v3) -- `0x02984638: str q3, [x2]`
	return v0
end

-- Negative-control mirror replacing all 9 FMA ops with unfused `FMUL` + `FADD`/`FSUB`
function SkySmoothDamp.smoothDamp3D_unfusedControl(
	mem: LinearMemory,
	curPtr: number,
	targetPtr: number,
	velPtr: number,
	smoothTimeBits: number,
	maxSpeedBits: number,
	deltaTimeBits: number
): Q128
	local v3: Q128 = Neon128.loadQ128(mem, curPtr)
	local v4: Q128 = Neon128.loadQ128(mem, targetPtr)
	local s0: number = bit32.band(smoothTimeBits, 0xFFFFFFFF)
	local s1: number = bit32.band(maxSpeedBits, 0xFFFFFFFF)
	local s2: number = bit32.band(deltaTimeBits, 0xFFFFFFFF)
	local s5: number = F32_MIN_SMOOTH_TIME

	v4 = Neon128.fsub4s(v3, v4)
	s0 = Float754.aarch64FcselF32(Float754.aarch64FcmpMiF32(s0, s5), s5, s0)
	local v6: Q128 = Neon128.fmul2s(v4, v4)
	s5 = v4.s2
	local s6: number = Neon128.faddpS_2s(v6)
	s1 = Float754.mulF32Bits(s0, s1)
	s6 = Float754.addF32Bits(s6, Float754.mulF32Bits(s5, v4.s2)) -- unfused #1
	local s7: number = Float754.mulF32Bits(s1, s1)

	if not Float754.aarch64FcmpLeF32(s6, s7) then
		s6 = Float754.sqrtF32Bits(s6)
		local qMaxC: Q128 = Neon128.fromU32Lanes(s1, 0, 0, 0)
		v4 = Neon128.fmul2sLane(v4, qMaxC, 0)
		s1 = Float754.mulF32Bits(s5, s1)
		local v7: Q128 = Neon128.dup2sLane(Neon128.fromU32Lanes(s6, 0, 0, 0), 0)
		v4 = Neon128.fdiv2s(v4, v7)
		s5 = Float754.divF32Bits(s1, s6)
	end

	local s18: number = Float754.subF32Bits(v3.s2, s5)
	local omega: number = Float754.divF32Bits(F32_TWO, s0)
	local x: number = Float754.mulF32Bits(omega, s2)
	local x2: number = Float754.mulF32Bits(x, x)
	local poly: number = Float754.addF32Bits(Float754.mulF32Bits(x, F32_CUBIC_C3), F32_QUAD_C2) -- unfused #2
	local onePlusX: number = Float754.addF32Bits(x, F32_ONE)
	local v16: Q128 = Neon128.loadQ128(mem, velPtr)
	local denom: number = Float754.addF32Bits(Float754.mulF32Bits(x2, poly), onePlusX) -- unfused #3
	local velZ: number = v16.s2
	local expFactor: number = Float754.divF32Bits(F32_ONE, denom)

	local qOmega: Q128 = Neon128.fromU32Lanes(omega, 0, 0, 0)
	local qDt: Q128 = Neon128.fromU32Lanes(s2, 0, 0, 0)
	local qExp: Q128 = Neon128.fromU32Lanes(expFactor, 0, 0, 0)

	local v0: Q128 = Neon128.fmovD(v16)
	local s17: number = Float754.addF32Bits(Float754.mulF32Bits(s5, omega), velZ) -- unfused #4
	v0 = Neon128.fadd2s(v0, Neon128.fmul2sLane(v4, qOmega, 0)) -- unfused #5
	s17 = Float754.mulF32Bits(s17, s2)
	local v2: Q128 = Neon128.fmul2sLane(v0, qDt, 0)
	v0 = Neon128.fsub2s(v3, v4)
	v3 = Neon128.fadd2s(v2, v4)
	v16 = Neon128.fsub2s(v16, Neon128.fmul2sLane(v2, qOmega, 0)) -- unfused #6
	local newVelZPre: number = Float754.subF32Bits(velZ, Float754.mulF32Bits(s17, omega)) -- unfused #7
	local s4: number = Float754.addF32Bits(s17, s5)
	v0 = Neon128.fadd2s(v0, Neon128.fmul2sLane(v3, qExp, 0)) -- unfused #8
	v3 = Neon128.fmul2sLane(v16, qExp, 0)
	local newVelZ: number = Float754.mulF32Bits(newVelZPre, expFactor)
	local newPosZ: number = Float754.addF32Bits(Float754.mulF32Bits(s4, expFactor), s18) -- unfused #9
	v3 = Neon128.setLaneS(v3, 2, newVelZ)
	v0 = Neon128.setLaneS(v0, 2, newPosZ)
	Neon128.storeQ128(mem, velPtr, v3)
	return v0
end

return SkySmoothDamp
