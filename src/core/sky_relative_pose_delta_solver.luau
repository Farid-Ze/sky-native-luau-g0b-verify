--!strict
--!native
--!optimize 2

--[[
	src/core/sky_relative_pose_delta_solver.luau
	Session-10 Clean-Room Deterministic Reconstruction of Sky 0.35.2 Flagship Multi-Function
	Physics / Locomotion Pose Delta Solver Cluster:
	  Slice #13 (`SLICE_13_SKY_RELATIVE_POSE_DELTA_SOLVER`, domain: `LOCOMOTION_RAIL_PHYSICS_TRANSFORM`)

	Source Binary: `bin/libBootloader.so` (ELF64 AArch64, Android API 26 / NDK r28c, Clang 19.0.1)
	Combined Multi-Function Cluster (2,116 B, 529 insns, 0 PLT, 0 BLR, 0 SVC):
	  - Root FDE   : `computeRelativePoseDelta_022B5A1C` (`0x022B5A1C..0x022B6080`, 1,636 B, 409 insns, FDE `0x00B44DB8`)
	  - Callee FDE : `mat3ToQuat_00DEF8A0`               (`0x00DEF8A0..0x00DEFA80`,   480 B, 120 insns, FDE `0x0075EAA8`)
	    Reused directly via `require("./sky_mat3_to_quat_frecpe")` at `0x022B5C58` and `0x022B5D04`.

	AAPCS64 ABI:
	  X0 = `const SkyPoseMat4f *matA` (64 B, 4 x vec4)
	  X1 = `const SkyPoseMat4f *matB` (64 B, 4 x vec4)
	  X2 = `uint8_t *outHasDelta`     (1 B write: 0 = identity/no-delta/invalid, 1 = valid delta)
	  Return: 4-register AAPCS64 HFA `SkyPoseMat4f` `(Q0, Q1, Q2, Q3)` (64 B)

	Mounted `.rodata` Constants (9 distinct vec4 = 144 B, SHA-256 `EAFCC1E755D1EFE9AB6B56937E83CF3FABCE0FC97DC9267B376A66A88EB31260`):
	  0x005A0300, 0x005A4AB0, 0x005A1860, 0x005A0310, 0x0059DF70,
	  0x005A2F40, 0x005A54F0, 0x005A2530, 0x005A1050.

	Classification: [EKSAK 1:1] (all 4 ARMv8 NR opcodes FRECPE/FRECPS/FRSQRTE/FRSQRTS,
	35 NEON FMAs, CMLT #0 vs FCMLT #0.0, BIF/BIT, UMINV, B.VS; zero approximations).
]]

local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")
local ElfImage = require("../vm/elf_image")
local SkyMat3ToQuat = require("./sky_mat3_to_quat_frecpe")

export type Q128 = Neon128.Q128

export type RodataLayout = {
	baseAddr: number,
	id0Addr: number,
	id1Addr: number,
	id2Addr: number,
	id3Addr: number,
	conjMaskAddr: number,
	negId0Addr: number,
	negId1Addr: number,
	negId2Addr: number,
	negId3Addr: number,
	totalMountedBytes: number,
}

local F32_ONE: number = 0x3F800000
local F32_EPS_1E4: number = 0x38D1B717
local F32_EPS_1E6: number = 0x358637BD
local F32_MAX_DET_1E10: number = 0x501502F9

local V4S_ZERO: Q128 = Neon128.zero()
local V4S_ONE: Q128 = Neon128.fromU32Lanes(F32_ONE, F32_ONE, F32_ONE, F32_ONE)
local V4S_SIGN: Q128 = Neon128.fromU32Lanes(0x80000000, 0x80000000, 0x80000000, 0x80000000)
local V4S_EPS_1E4: Q128 = Neon128.fromU32Lanes(F32_EPS_1E4, F32_EPS_1E4, F32_EPS_1E4, F32_EPS_1E4)
local V2S_EPS_1E4: Q128 = Neon128.fromU32Lanes(F32_EPS_1E4, F32_EPS_1E4, 0, 0)
local V4S_EPS_1E6: Q128 = Neon128.fromU32Lanes(F32_EPS_1E6, F32_EPS_1E6, F32_EPS_1E6, F32_EPS_1E6)

-- Exact 9 `.rodata` `vec4` constants (`144` bytes) from `bin/libBootloader.so`
local RODATA_WORDS_36: { number } = {
	-- 0x005A0300: id0 = { 1, 0, 0, 0 }
	0x3F800000, 0x00000000, 0x00000000, 0x00000000,
	-- 0x005A4AB0: id1 = { 0, 1, 0, 0 }
	0x00000000, 0x3F800000, 0x00000000, 0x00000000,
	-- 0x005A1860: id2 = { 0, 0, 1, 0 }
	0x00000000, 0x00000000, 0x3F800000, 0x00000000,
	-- 0x005A0310: id3 = { 0, 0, 0, 1 }
	0x00000000, 0x00000000, 0x00000000, 0x3F800000,
	-- 0x0059DF70: conjMask = { -1, -1, -1, +1 }
	0xBF800000, 0xBF800000, 0xBF800000, 0x3F800000,
	-- 0x005A2F40: negId0 = { -1, -0, -0, -0 }
	0xBF800000, 0x80000000, 0x80000000, 0x80000000,
	-- 0x005A54F0: negId1 = { -0, -1, -0, -0 }
	0x80000000, 0xBF800000, 0x80000000, 0x80000000,
	-- 0x005A2530: negId2 = { -0, -0, -1, -0 }
	0x80000000, 0x80000000, 0xBF800000, 0x80000000,
	-- 0x005A1050: negId3 = { -0, -0, -0, -1 }
	0x80000000, 0x80000000, 0x80000000, 0xBF800000,
}

local SkyPoseDelta = {}

function SkyPoseDelta.mountRodata(mem: Memory.LinearMemory, baseAddr: number): RodataLayout
	ElfImage.mountU32Words(mem, baseAddr, RODATA_WORDS_36)
	return {
		baseAddr = baseAddr,
		id0Addr = baseAddr + 0x00,
		id1Addr = baseAddr + 0x10,
		id2Addr = baseAddr + 0x20,
		id3Addr = baseAddr + 0x30,
		conjMaskAddr = baseAddr + 0x40,
		negId0Addr = baseAddr + 0x50,
		negId1Addr = baseAddr + 0x60,
		negId2Addr = baseAddr + 0x70,
		negId3Addr = baseAddr + 0x80,
		totalMountedBytes = 144,
	}
end

-- Unfused / FMA helper switch for exact lift vs negative control
local function fmla4sOpt(acc: Q128, a: Q128, b: Q128, useHw: boolean): Q128
	if useHw then
		return Neon128.fmla4s(acc, a, b)
	end
	return Neon128.fadd4s(acc, Neon128.fmul4s(a, b))
end

local function fmla4sLaneOpt(acc: Q128, a: Q128, b: Q128, laneIdx: number, useHw: boolean): Q128
	if useHw then
		return Neon128.fmla4sLane(acc, a, b, laneIdx)
	end
	return Neon128.fadd4s(acc, Neon128.fmul4sLane(a, b, laneIdx))
end

local function fmls4sOpt(acc: Q128, a: Q128, b: Q128, useHw: boolean): Q128
	if useHw then
		return Neon128.fmls4s(acc, a, b)
	end
	return Neon128.fsub4s(acc, Neon128.fmul4s(a, b))
end

local function fmls4sLaneOpt(acc: Q128, a: Q128, b: Q128, laneIdx: number, useHw: boolean): Q128
	if useHw then
		return Neon128.fmls4sLane(acc, a, b, laneIdx)
	end
	return Neon128.fsub4s(acc, Neon128.fmul4sLane(a, b, laneIdx))
end

-- Stage 1 (`0x022B5A60..0x022B5AE0`): fast-path near-equal Mat4 check (`< 1e-4f` per element)
local function isNearEqualMat4(
	mem: Memory.LinearMemory,
	matAPtr: number,
	matBPtr: number,
	a0: Q128,
	a1: Q128,
	a2: Q128,
	b0: Q128,
	b1: Q128,
	b2: Q128
): boolean
	local m0: number = Neon128.uminv4s(Neon128.fcmgt4s(V4S_EPS_1E4, Neon128.fabd4s(a0, b0)))
	if not bit32.btest(m0, 0x80000000) then
		return false
	end
	local m1: number = Neon128.uminv4s(Neon128.fcmgt4s(V4S_EPS_1E4, Neon128.fabd4s(a1, b1)))
	if not bit32.btest(m1, 0x80000000) then
		return false
	end
	local d2: Q128 = Neon128.fabs4s(Neon128.fsub4s(a2, b2))
	local m2: number = Neon128.uminv4s(Neon128.fcmgt4s(V4S_EPS_1E4, d2))
	if not bit32.btest(m2, 0x80000000) then
		return false
	end
	local a3: Q128 = Neon128.loadQ128(mem, matAPtr + 0x30)
	local b3: Q128 = Neon128.loadQ128(mem, matBPtr + 0x30)
	local d3: Q128 = Neon128.fabs4s(Neon128.fsub4s(a3, b3))
	local m3: number = Neon128.uminv4s(Neon128.fcmgt4s(V4S_EPS_1E4, d3))
	return bit32.btest(m3, 0x80000000)
end

-- Stage 2a (`0x022B5AE4..0x022B5B2C`, `0x022B5B64..0x022B5BAC`, `0x022B5C68..0x022B5CA8`):
-- Computes `{ |c0|, |c1|, |c2|, 0.0 }` via `FMUL`/`ZIP1.2S`/`ZIP2.2S`/`EXT #8`/`FADD.2S`/`FADDP`/`FSQRT.4S`.
local function computeColLengths(c0: Q128, c1: Q128, c2: Q128): Q128
	local sq0: Q128 = Neon128.fmul4s(c0, c0)
	local sq1: Q128 = Neon128.fmul4s(c1, c1)
	local sq2: Q128 = Neon128.fmul4s(c2, c2)
	local z1: Q128 = Neon128.zip1_2s(sq0, sq1)
	local z2: Q128 = Neon128.zip2_2s(sq0, sq1)
	local e1: Q128 = Neon128.ext16b(sq1, sq1, 8)
	local e0: Q128 = Neon128.ext16b(sq0, sq0, 8)
	local xy: Q128 = Neon128.fadd2s(z1, z2)
	local zz: Q128 = Neon128.zip1_2s(e0, e1)
	local s2: number = Float754.addF32Bits(Neon128.faddpS_2s(sq2), sq2.s2)
	local lenSq01: Q128 = Neon128.fadd2s(xy, zz)
	local lenSq: Q128 = Neon128.fromU32Lanes(lenSq01.s0, lenSq01.s1, s2, 0)
	return Neon128.fsqrt4s(lenSq)
end

-- Stage 2b (`0x022B5B30..0x022B5B60`, `0x022B5BB0..0x022B5BD8`):
-- True iff any of `|c0|, |c1|, |c2| < 1e-4f` (strictly FALSE on NaN!).
local function hasSingularScale(lens: Q128): boolean
	if Float754.aarch64FcmpMiF32(Float754.absF32Bits(lens.s0), F32_EPS_1E4) then
		return true
	end
	local abs12: Q128 = Neon128.fabs2s(Neon128.ext16b(lens, lens, 4))
	local cmp12: Q128 = Neon128.fcmgt2s(V2S_EPS_1E4, abs12)
	return bit32.btest(cmp12.s0, 1) or bit32.btest(cmp12.s1, 1)
end

-- Stage 3 (`0x022B5BDC..0x022B5C58` & `0x022B5CA4..0x022B5D04`):
-- Clamps column lengths with `1e-6f` safe denominator (`FCMGT #0.0`/`FCMLT #0.0`/`BIF`/`CMLT #0`/`BIF|BIT`),
-- computes 2-step `FRECPE.4S`/`FRECPS.4S` reciprocal, normalizes 3 columns, and calls Slice #11 `mat3ToQuat_00DEF8A0`!
local function polarExtractQuat(
	mem: Memory.LinearMemory,
	quatBufPtr: number,
	c0: Q128,
	c1: Q128,
	c2: Q128,
	lens: Q128,
	useBitSelect: boolean,
	useHw: boolean
): Q128
	local gt0: Q128 = Neon128.fcmgtZero4s(lens)
	local absL: Q128 = Neon128.fabs4s(lens)
	local signedOne: Q128 = Neon128.orr16b(Neon128.and16b(lens, V4S_SIGN), V4S_ONE)
	local lt0: Q128 = Neon128.fcmltZero4s(lens)
	local signedEps: Q128 = Neon128.fmul4s(signedOne, V4S_EPS_1E6)
	local nzMask: Q128 = Neon128.orr16b(lt0, gt0)
	local smallMask: Q128 = Neon128.fcmgt4s(V4S_EPS_1E6, absL)
	local clampedEps: Q128 = Neon128.bif16b(signedEps, V4S_ZERO, nzMask)
	local selMask: Q128 = Neon128.cmltZero4s(smallMask)

	local denom: Q128 = if useBitSelect
		then Neon128.bit16b(lens, clampedEps, selMask)
		else Neon128.bif16b(clampedEps, lens, selMask)

	local invScale: Q128
	if useHw then
		local e0: Q128 = Neon128.frecpe4s(denom)
		local st1: Q128 = Neon128.frecps4s(denom, e0)
		local e1: Q128 = Neon128.fmul4s(st1, e0)
		local st2: Q128 = Neon128.frecps4s(denom, e1)
		invScale = Neon128.fmul4s(e1, st2)
	else
		invScale = Neon128.fdiv4s(V4S_ONE, denom)
	end

	local n0: Q128 = Neon128.fmul4sLane(c0, invScale, 0)
	local n1: Q128 = Neon128.fmul4sLane(c1, invScale, 1)
	local n2: Q128 = Neon128.fmul4sLane(c2, invScale, 2)

	if useHw then
		return SkyMat3ToQuat.mat3ToQuat_00DEF8A0(mem, quatBufPtr, n0, n1, n2)
	end
	return SkyMat3ToQuat.mat3ToQuat_fdivControl(mem, quatBufPtr, n0, n1, n2)
end

-- Stage 4 (`0x022B5D08..0x022B5D94`):
-- Computes `conj(quatB) * quatA` via `FNEG`/`REV64`/`TRN1`/`TRN2`/`EXT #8`/`FMUL`/`FMLA`/`FADD`,
-- then normalizes via 2-step `FRSQRTE.2S`/`FRSQRTS.2S` (or returns `roId3` if `|q|^2 == 0.0`).
local function computeRelativeQuat(
	quatA: Q128,
	quatB: Q128,
	roConjMask: Q128,
	roId3: Q128,
	useHw: boolean
): Q128
	local qConj: Q128 = Neon128.fmul4s(quatB, roConjMask)
	local qNeg: Q128 = Neon128.fneg4s(qConj)
	local v2: Q128 = Neon128.rev64_4s(qConj)
	local v3: Q128 = Neon128.trn1_4s(qConj, qNeg)
	v2 = Neon128.setLaneS(v2, 0, qNeg.s1)
	local v4: Q128 = Neon128.ext16b(qConj, qNeg, 8)
	v3 = Neon128.trn2_4s(qConj, v3)
	v2 = Neon128.setLaneS(v2, 3, qNeg.s2)

	local v0: Q128 = Neon128.fmul4sLane(qConj, quatA, 3)
	local v1: Q128 = Neon128.ext16b(v3, v3, 8)
	local t3: Q128 = Neon128.fmul4sLane(v4, quatA, 1)
	v0 = fmla4sLaneOpt(v0, v2, quatA, 2, useHw)
	t3 = fmla4sLaneOpt(t3, v1, quatA, 0, useHw)
	local qRel: Q128 = Neon128.fadd4s(t3, v0)

	local sq: Q128 = Neon128.fmul4s(qRel, qRel)
	local sqHi: Q128 = Neon128.ext16b(sq, sq, 8)
	local sumPair: Q128 = Neon128.fadd2s(sq, sqHi)
	local normSq: number = Neon128.faddpS_2s(sumPair)
	if Float754.aarch64FcmpEqF32(normSq, 0) then
		return roId3
	end

	local dup1: Q128 = Neon128.dup2sLane(sumPair, 1)
	local vLen2: Q128 = Neon128.fadd2s(sumPair, dup1)
	local invLen: Q128
	if useHw then
		local e0: Q128 = Neon128.frsqrte2s(vLen2)
		local st1: Q128 = Neon128.frsqrts2s(vLen2, Neon128.fmul2s(e0, e0))
		local e1: Q128 = Neon128.fmul2s(st1, e0)
		local st2: Q128 = Neon128.frsqrts2s(vLen2, Neon128.fmul2s(e1, e1))
		invLen = Neon128.fmul2s(e1, st2)
	else
		local exactInv: number = Float754.divF32Bits(F32_ONE, Float754.sqrtF32Bits(vLen2.s0))
		invLen = Neon128.fromU32Lanes(exactInv, 0, 0, 0)
	end
	return Neon128.fmul4sLane(qRel, invLen, 0)
end

-- Stage 5a (`0x022B5D98..0x022B5E70`): converts normalized `qRel` into unscaled rotation columns + `T_A` with `w=1`.
local function quatToRotColumns(
	q: Q128,
	matATrans: Q128,
	roId0: Q128,
	roId1: Q128,
	roId2: Q128,
	useHw: boolean
): (Q128, Q128, Q128, Q128)
	local qx: number, qy: number, qz: number, qw: number = q.s0, q.s1, q.s2, q.s3
	local xx: number = Float754.mulF32Bits(qx, qx)
	local xy: number = Float754.mulF32Bits(qx, qy)
	local xz: number = Float754.mulF32Bits(qx, qz)
	local xw: number = Float754.mulF32Bits(qx, qw)
	local yy: number = Float754.mulF32Bits(qy, qy)
	local zz: number = Float754.mulF32Bits(qz, qz)
	local zw: number = Float754.mulF32Bits(qz, qw)
	local yw: number = Float754.mulF32Bits(qy, qw)
	local yz: number = Float754.mulF32Bits(qy, qz)

	local d5: number = Float754.addF32Bits(yy, zz)
	local d19: number = Float754.addF32Bits(xy, zw)
	local d6: number = Float754.subF32Bits(xy, zw)
	local d7: number = Float754.addF32Bits(zz, xx)
	local d21: number = Float754.subF32Bits(xz, yw)
	local d17: number = Float754.addF32Bits(xz, yw)
	local d18: number = Float754.addF32Bits(yz, xw)
	local d2: number = Float754.subF32Bits(yz, xw)
	local d3: number = Float754.addF32Bits(yy, xx)

	d5 = Float754.subF32Bits(F32_ONE, Float754.addF32Bits(d5, d5))
	d19 = Float754.addF32Bits(d19, d19)
	d6 = Float754.addF32Bits(d6, d6)
	d7 = Float754.subF32Bits(F32_ONE, Float754.addF32Bits(d7, d7))
	local d16: number = Float754.addF32Bits(d21, d21)
	d17 = Float754.addF32Bits(d17, d17)
	d18 = Float754.addF32Bits(d18, d18)
	d2 = Float754.addF32Bits(d2, d2)
	local d1: number = Float754.subF32Bits(F32_ONE, Float754.addF32Bits(d3, d3))

	local v0Trans: Q128 = Neon128.setLaneS(matATrans, 3, F32_ONE)

	local col2: Q128 = Neon128.fmul4sLane(roId0, Neon128.fromU32Lanes(d17, 0, 0, 0), 0)
	local col0: Q128 = Neon128.fmul4sLane(roId0, Neon128.fromU32Lanes(d5, 0, 0, 0), 0)
	col2 = fmla4sLaneOpt(col2, roId1, Neon128.fromU32Lanes(d2, 0, 0, 0), 0, useHw)
	col0 = fmla4sLaneOpt(col0, roId1, Neon128.fromU32Lanes(d19, 0, 0, 0), 0, useHw)
	local col1: Q128 = Neon128.fmul4sLane(roId0, Neon128.fromU32Lanes(d6, 0, 0, 0), 0)
	col2 = fmla4sLaneOpt(col2, roId2, Neon128.fromU32Lanes(d1, 0, 0, 0), 0, useHw)
	col0 = fmla4sLaneOpt(col0, roId2, Neon128.fromU32Lanes(d16, 0, 0, 0), 0, useHw)
	col1 = fmla4sLaneOpt(col1, roId1, Neon128.fromU32Lanes(d7, 0, 0, 0), 0, useHw)
	col2 = fmla4sOpt(col2, V4S_ZERO, v0Trans, useHw)
	col0 = fmla4sOpt(col0, V4S_ZERO, v0Trans, useHw)
	col1 = fmla4sLaneOpt(col1, roId2, Neon128.fromU32Lanes(d18, 0, 0, 0), 0, useHw)
	col1 = fmla4sOpt(col1, V4S_ZERO, v0Trans, useHw)

	return col0, col1, col2, v0Trans
end

-- Stage 5b (`0x022B5E74..0x022B5ED8` + `0x022B5F04..0x022B5F2C`):
-- Applies `scaleRatio` and `-matBTrans` preserving EVERY `V4S_ZERO` (`v27`) FMA/FMUL for bit-exact `-0.0`/`Inf`/`NaN`.
local function composeScaledTranslatedMat4(
	v22: Q128,
	v19: Q128,
	v20: Q128,
	v0Trans: Q128,
	scaleRatio: Q128,
	matBTrans: Q128,
	useHw: boolean
): (Q128, Q128, Q128, Q128)
	local v1NegB: Q128 = Neon128.fneg4s(matBTrans)

	local v7: Q128 = Neon128.fmul4sLane(v22, scaleRatio, 0)
	local v2: Q128 = Neon128.fmul4s(v22, V4S_ZERO)
	v7 = fmla4sOpt(v7, V4S_ZERO, v19, useHw)
	local v16: Q128 = v2
	v2 = fmla4sOpt(v2, V4S_ZERO, v19, useHw)
	v16 = fmla4sLaneOpt(v16, v19, scaleRatio, 1, useHw)
	v7 = fmla4sOpt(v7, V4S_ZERO, v20, useHw)
	local v17: Q128 = v2
	v2 = fmla4sOpt(v2, V4S_ZERO, v20, useHw)
	v16 = fmla4sOpt(v16, V4S_ZERO, v20, useHw)
	v17 = fmla4sLaneOpt(v17, v20, scaleRatio, 2, useHw)
	v7 = fmla4sOpt(v7, V4S_ZERO, v0Trans, useHw)
	local v20t: Q128 = Neon128.fadd4s(v2, v0Trans)
	v16 = fmla4sOpt(v16, V4S_ZERO, v0Trans, useHw)
	v17 = fmla4sOpt(v17, V4S_ZERO, v0Trans, useHw)

	local v18: Q128 = Neon128.fmul4s(v7, V4S_ZERO)
	local v19t: Q128 = Neon128.fmul4sLane(v7, v1NegB, 0)
	local out1: Q128 = Neon128.fadd4s(v18, v16)
	v18 = fmla4sOpt(v18, V4S_ZERO, v16, useHw)
	v19t = fmls4sLaneOpt(v19t, v16, matBTrans, 1, useHw)
	local out2: Q128 = Neon128.fadd4s(v18, v17)
	v19t = fmls4sLaneOpt(v19t, v17, matBTrans, 2, useHw)
	out1 = fmla4sOpt(out1, V4S_ZERO, v17, useHw)
	out2 = fmla4sOpt(out2, V4S_ZERO, v20t, useHw)
	local out3: Q128 = Neon128.fadd4s(v19t, v20t)
	out1 = fmla4sOpt(out1, V4S_ZERO, v20t, useHw)

	local out0: Q128 = fmla4sOpt(v7, V4S_ZERO, v16, useHw)
	out0 = fmla4sOpt(out0, V4S_ZERO, v17, useHw)
	out0 = fmla4sOpt(out0, V4S_ZERO, v20t, useHw)

	return out0, out1, out2, out3
end

-- Stage 6a (`0x022B5EDC..0x022B5F84`): 4x4 determinant + `B.VS` / `|det| > 1e10f` / `|det| < 1e-4f` check
local function isDeterminantOutOfRange(
	out0: Q128,
	out1: Q128,
	out2: Q128,
	out3: Q128,
	useHw: boolean
): boolean
	local v18: Q128 = Neon128.ext16b(out2, out2, 12)
	local v19: Q128 = Neon128.ext16b(out3, out3, 4)
	local v21: Q128 = Neon128.ext16b(out2, out2, 8)
	local v0e: Q128 = Neon128.ext16b(out3, out3, 12)
	local v23: Q128 = Neon128.ext16b(out2, out2, 4)
	local v25: Q128 = Neon128.ext16b(out3, out3, 8)
	local v26: Q128 = Neon128.ext16b(out1, out1, 8)

	local v22: Q128 = fmls4sOpt(Neon128.fmul4s(v19, v18), v0e, v23, useHw)
	local v24: Q128 = fmls4sOpt(Neon128.fmul4s(v0e, v21), v25, v18, useHw)
	local v7e: Q128 = Neon128.ext16b(out1, out1, 4)
	local v18b: Q128 = fmls4sOpt(Neon128.fmul4s(v25, v23), v19, v21, useHw)
	local v16d: Q128 = Neon128.fmul4s(v22, v26)
	v16d = fmla4sOpt(v16d, v24, v7e, useHw)
	local v7f: Q128 = Neon128.ext16b(out1, out1, 12)
	v16d = fmla4sOpt(v16d, v18b, v7f, useHw)

	local v7p: Q128 = Neon128.fmul4s(v16d, out0)
	local v16p: Q128 = Neon128.ext16b(v7p, v7p, 8)
	local v17p: Q128 = Neon128.zip1_2s(v7p, v16p)
	local v7q: Q128 = Neon128.zip2_2s(v7p, v16p)
	local det: number = Neon128.faddpS_2s(Neon128.fsub2s(v17p, v7q))

	-- `fcmp s7, s7; b.vs #0x22b5f6c`
	if Float754.aarch64FcmpVsF32(det, det) then
		return true
	end
	local absDet: number = Float754.absF32Bits(det)
	-- `fcmp s7, 1e10f; b.le #0x22b5f74`
	if not Float754.aarch64FcmpLeF32(absDet, F32_MAX_DET_1E10) then
		return true
	end
	-- `fcmp s7, 1e-4f; cset w8, mi`
	return Float754.aarch64FcmpMiF32(absDet, F32_EPS_1E4)
end

-- Stage 6b (`0x022B5F88..0x022B6058`): tests one column against negated-identity `.rodata` mask `< 1e-4f`
local function isColNearIdentity(col: Q128, roNegIdCol: Q128): boolean
	local diffAbs: Q128 = Neon128.fabs4s(Neon128.fadd4s(col, roNegIdCol))
	local minMask: number = Neon128.uminv4s(Neon128.fcmgt4s(V4S_EPS_1E4, diffAbs))
	return bit32.btest(minMask, 0x80000000)
end

local function computeRelativePoseDeltaImpl(
	mem: Memory.LinearMemory,
	rodata: RodataLayout,
	matAPtr: number,
	matBPtr: number,
	outHasDeltaPtr: number,
	useHw: boolean
): (Q128, Q128, Q128, Q128)
	local roId0: Q128 = Neon128.loadQ128(mem, rodata.id0Addr)
	local roId1: Q128 = Neon128.loadQ128(mem, rodata.id1Addr)
	local roId2: Q128 = Neon128.loadQ128(mem, rodata.id2Addr)
	local roId3: Q128 = Neon128.loadQ128(mem, rodata.id3Addr)

	local b0: Q128 = Neon128.loadQ128(mem, matBPtr + 0x00)
	local b1: Q128 = Neon128.loadQ128(mem, matBPtr + 0x10)
	local b2: Q128 = Neon128.loadQ128(mem, matBPtr + 0x20)
	local a0: Q128 = Neon128.loadQ128(mem, matAPtr + 0x00)
	local a1: Q128 = Neon128.loadQ128(mem, matAPtr + 0x10)
	local a2: Q128 = Neon128.loadQ128(mem, matAPtr + 0x20)

	-- Fast-path near-equal exit (`0x022B5A60..0x022B5AE0` -> `0x022B601C`)
	if isNearEqualMat4(mem, matAPtr, matBPtr, a0, a1, a2, b0, b1, b2) then
		buffer.writeu8(mem.buf, outHasDeltaPtr, 0)
		return roId0, roId1, roId2, roId3
	end

	-- Singular/zero-scale checks on MatB then MatA (`0x022B5AE4..0x022B5BD8`)
	local lensB: Q128 = computeColLengths(b0, b1, b2)
	if hasSingularScale(lensB) then
		buffer.writeu8(mem.buf, outHasDeltaPtr, 0)
		return roId0, roId1, roId2, roId3
	end
	local lensA: Q128 = computeColLengths(a0, a1, a2)
	if hasSingularScale(lensA) then
		buffer.writeu8(mem.buf, outHasDeltaPtr, 0)
		return roId0, roId1, roId2, roId3
	end

	-- Scale ratio `lensA / lensB` (`0x022B5C3C`) and two stack-buffered `bl 0x00DEF8A0` calls
	local scaleRatio: Q128 = Neon128.fdiv4s(lensA, lensB)
	local savedSp: number = mem.sp
	local quatBufPtr: number = Memory.spAlloc(mem, 16)
	local quatA: Q128 = polarExtractQuat(mem, quatBufPtr, a0, a1, a2, lensA, false, useHw)
	local lensB2: Q128 = computeColLengths(b0, b1, b2)
	local quatB: Q128 = polarExtractQuat(mem, quatBufPtr, b0, b1, b2, lensB2, true, useHw)
	Memory.spRestore(mem, savedSp)

	-- Relative quaternion `conj(quatB) * quatA` + normalization (`0x022B5D08..0x022B5D94`)
	local roConjMask: Q128 = Neon128.loadQ128(mem, rodata.conjMaskAddr)
	local qRel: Q128 = computeRelativeQuat(quatA, quatB, roConjMask, roId3, useHw)

	-- Compose scaled + translated delta Mat4 (`0x022B5D98..0x022B5F2C`)
	local matATrans: Q128 = Neon128.loadQ128(mem, matAPtr + 0x30)
	local matBTrans: Q128 = Neon128.loadQ128(mem, matBPtr + 0x30)
	local r0: Q128, r1: Q128, r2: Q128, v0Trans: Q128 = quatToRotColumns(qRel, matATrans, roId0, roId1, roId2, useHw)
	local out0: Q128, out1: Q128, out2: Q128, out3: Q128 =
		composeScaledTranslatedMat4(r0, r1, r2, v0Trans, scaleRatio, matBTrans, useHw)

	-- 4x4 determinant sanity check + final near-identity gate (`0x022B5EDC..0x022B6060`)
	local isBadDet: boolean = isDeterminantOutOfRange(out0, out1, out2, out3, useHw)
	local isNearId: boolean = false
	if
		isColNearIdentity(out0, Neon128.loadQ128(mem, rodata.negId0Addr))
		and isColNearIdentity(out1, Neon128.loadQ128(mem, rodata.negId1Addr))
		and isColNearIdentity(out2, Neon128.loadQ128(mem, rodata.negId2Addr))
	then
		if isColNearIdentity(out3, Neon128.loadQ128(mem, rodata.negId3Addr)) then
			isNearId = true
		end
	end

	if isBadDet or isNearId then
		buffer.writeu8(mem.buf, outHasDeltaPtr, 0)
		return roId0, roId1, roId2, roId3
	end
	buffer.writeu8(mem.buf, outHasDeltaPtr, 1)
	return out0, out1, out2, out3
end

function SkyPoseDelta.computeRelativePoseDelta_022B5A1C(
	mem: Memory.LinearMemory,
	rodata: RodataLayout,
	matAPtr: number,
	matBPtr: number,
	outHasDeltaPtr: number
): (Q128, Q128, Q128, Q128)
	return computeRelativePoseDeltaImpl(mem, rodata, matAPtr, matBPtr, outHasDeltaPtr, true)
end

function SkyPoseDelta.computeRelativePoseDelta_unfusedExactControl(
	mem: Memory.LinearMemory,
	rodata: RodataLayout,
	matAPtr: number,
	matBPtr: number,
	outHasDeltaPtr: number
): (Q128, Q128, Q128, Q128)
	return computeRelativePoseDeltaImpl(mem, rodata, matAPtr, matBPtr, outHasDeltaPtr, false)
end

return SkyPoseDelta
