--!strict
--!native
--!optimize 2

--[[
	src/core/sky_mat3_normalize_and_disp_frsqrte.luau
	Session-9 Clean-Room Deterministic Reconstruction of Sky 0.35.2 Core Math & Physics Kernels:
	  Slice #12 (`SLICE_12_SKY_MAT3_NORMALIZE_AND_DISP_FRSQRTE`, domain: `TRANSFORM_PHYSICS_MATH`)

	Source Binary: `bin/libBootloader.so` (ELF64 AArch64, Android API 26 / NDK r28c, Clang 19.0.1)
	Two Target FDEs (340 B total, 85 insns, 0 PLT, 0 BLR, 0 SVC, 4 FRSQRTE, 7 FRSQRTS, 1 indexed FMLA):
	  1. `normalizeMat3Columns_012702FC` (`0x012702FC..0x012703B4`, 184 B, 46 insns, FDE `0x00836D90`):
	     AAPCS64 HFA `(Q0, Q1, Q2) -> (Q0, Q1, Q2)`. Normalizes each 3D column using ARMv8 2-step
	     `FRSQRTE V.2S` + 2x `FRSQRTS V.2S` while preserving input `s[3]` lanes verbatim.
	  2. `clampDisplacement3D_010F1AA4` (`0x010F1AA4..0x010F1B40`, 156 B, 39 insns, FDE `0x007F1484`):
	     AAPCS64 `(X0=statePtr, W1=signedIndex, Q0=dirVec) -> Q0`. Normalizes `dirVec` via 1-step
	     `FRSQRTE V.2S` + `FRSQRTS V.2S`, reads `targetScale` (`[X0+0x3C]`), `maxClampDist`
	     (`[X0+0x40]`), `auxVecZ` (`[X0+0x44]`), and `anchorArrayPtr` (`[X0+0x60]`), indexes
	     `q3 = anchorArray[sxtw(W1)]`, computes `disp = (-q3) + dirVec * (targetScale * rsqrt)`
	     via indexed NEON `FMLA V.4S`, normalizes if `|disp| > 1e-5f (0x3727C5AC)` (`FCMP`/`B.LE`
	     + `FDIV V.4S`), and rescales by `clamp(dist, 0.0f, maxClampDist)` via `FMAXNM` + `FCSEL mi`.

	Also exports `normalizeMat3Columns_exactSqrtControl` and `clampDisplacement3D_exactSqrtControl`
	(negative controls replacing hardware `FRSQRTE`/`FRSQRTS` with exact `1.0f / sqrtf(lenSq)`).

	Classification: [EKSAK 1:1] (zero host FP approximations, zero `math.lerp`, zero FMA drift).
]]

local Memory = require("../vm/memory")
local Int64 = require("../vm/int64")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")

export type Q128 = Neon128.Q128

local F32_ONE: number = 0x3F800000
local F32_ZERO: number = 0x00000000
local F32_EPS_1E5: number = 0x3727C5AC

local SkyMat3NormDisp = {}

-- Exact ARMv8 2-step `FRSQRTE` + `FRSQRTS` column normalizer (`0x01270304..0x012703A8`):
--   e0   = frsqrte.2s(lenSq)
--   e1   = fmul.2s(frsqrts.2s(lenSq, fmul.2s(e0, e0)), e0)
--   e2   = fmul.2s(e1, frsqrts.2s(lenSq, fmul.2s(e1, e1)))
--   out  = fmul.4s(v, e2.s[0]); out.s[3] = v.s[3]
local function normalizeCol2Step(col: Q128, useHardwareNr: boolean): Q128
	local sq: Q128 = Neon128.fmul4s(col, col)
	local lenSq: number = Float754.addF32Bits(Neon128.faddpS_2s(sq), sq.s2)
	local rVec: Q128
	if useHardwareNr then
		local vLen: Q128 = Neon128.fromU32Lanes(lenSq, 0, 0, 0)
		local e0: Q128 = Neon128.frsqrte2s(vLen)
		local e0sq: Q128 = Neon128.fmul2s(e0, e0)
		local st1: Q128 = Neon128.frsqrts2s(vLen, e0sq)
		local e1: Q128 = Neon128.fmul2s(st1, e0)
		local e1sq: Q128 = Neon128.fmul2s(e1, e1)
		local st2: Q128 = Neon128.frsqrts2s(vLen, e1sq)
		rVec = Neon128.fmul2s(e1, st2)
	else
		local exactInv: number = Float754.divF32Bits(F32_ONE, Float754.sqrtF32Bits(lenSq))
		rVec = Neon128.fromU32Lanes(exactInv, 0, 0, 0)
	end
	local scaled: Q128 = Neon128.fmul4sLane(col, rVec, 0)
	return Neon128.fromU32Lanes(scaled.s0, scaled.s1, scaled.s2, col.s3)
end

function SkyMat3NormDisp.normalizeMat3Columns_012702FC(
	col0: Q128,
	col1: Q128,
	col2: Q128
): (Q128, Q128, Q128)
	return normalizeCol2Step(col0, true), normalizeCol2Step(col1, true), normalizeCol2Step(col2, true)
end

function SkyMat3NormDisp.normalizeMat3Columns_exactSqrtControl(
	col0: Q128,
	col1: Q128,
	col2: Q128
): (Q128, Q128, Q128)
	return normalizeCol2Step(col0, false), normalizeCol2Step(col1, false), normalizeCol2Step(col2, false)
end

-- Exact ARMv8 1-step `FRSQRTE` + `FRSQRTS` + indexed `FMLA` + `FSQRT`/`FDIV` + `FMAXNM`/`FCSEL mi`
-- displacement solver (`0x010F1AA4..0x010F1B40`).
local function clampDisplacement3DImpl(
	mem: Memory.LinearMemory,
	statePtr: number,
	signedIndex: number,
	dirVec: Q128,
	useHardwareNr: boolean
): Q128
	local sq0: Q128 = Neon128.fmul4s(dirVec, dirVec)
	local targetScale: number = buffer.readu32(mem.buf, statePtr + 0x3C)
	local maxClampDist: number = buffer.readu32(mem.buf, statePtr + 0x40)
	local anchorPtrLo: number, anchorPtrHi: number = Memory.readu64(mem.buf, statePtr + 0x60)
	if anchorPtrHi ~= 0 then
		error("SkyDispSolverState.anchorArrayPtr high 32 bits must be 0 in LinearMemory")
	end

	local lenSq0: number = Float754.addF32Bits(Neon128.faddpS_2s(sq0), sq0.s2)
	local v1Rsqrt: Q128
	if useHardwareNr then
		local vLen: Q128 = Neon128.fromU32Lanes(lenSq0, 0, 0, 0)
		local e0: Q128 = Neon128.frsqrte2s(vLen)
		local e0sq: Q128 = Neon128.fmul2s(e0, e0)
		local st1: Q128 = Neon128.frsqrts2s(vLen, e0sq)
		v1Rsqrt = Neon128.fmul2s(st1, e0)
	else
		local exactInv: number = Float754.divF32Bits(F32_ONE, Float754.sqrtF32Bits(lenSq0))
		v1Rsqrt = Neon128.fromU32Lanes(exactInv, 0, 0, 0)
	end

	-- `ldr q3, [x8, w1, sxtw #4]`
	local idxSigned: number = Int64.sext32(signedIndex)
	local anchorAddr: number = anchorPtrLo + idxSigned * 16
	local q3Anchor: Q128 = Neon128.loadQ128(mem, anchorAddr)

	-- `fmov d2, x9; fmul v4.4s, v2.4s, v1.4s`
	local v2State: Q128 = Neon128.fromU32Lanes(targetScale, maxClampDist, 0, 0)
	local v4Scale: Q128 = Neon128.fmul4s(v2State, v1Rsqrt)

	-- `fneg v1.4s, v3.4s; fmla v1.4s, v0.4s, v4.s[0]`
	local v1Disp: Q128 = Neon128.fmla4sLane(Neon128.fneg4s(q3Anchor), dirVec, v4Scale, 0)

	-- `fmul v0.4s, v1.4s, v1.4s; faddp s3, v0.2s; mov s0, v0.s[2]; fadd s0, s3, s0`
	local sq1: Q128 = Neon128.fmul4s(v1Disp, v1Disp)
	local lenSq1: number = Float754.addF32Bits(Neon128.faddpS_2s(sq1), sq1.s2)

	-- `ld1 {v2.s}[2], [x0 + #0x44]` (validate memory readability of [statePtr + 0x44])
	local _auxZ: number = buffer.readu32(mem.buf, statePtr + 0x44)
	local dist: number = Float754.sqrtF32Bits(lenSq1)

	-- `fcmp s0, s3 (0x3727C5AC); b.le #0x10f1b20`
	if not Float754.aarch64FcmpLeF32(dist, F32_EPS_1E5) then
		local v3Dist: Q128 = Neon128.fromU32Lanes(dist, dist, dist, dist)
		v1Disp = Neon128.fdiv4s(v1Disp, v3Dist)
	end

	-- `movi d3, #0; mov s2, v2.s[1]; fmaxnm s0, s0, s3; fcmp s0, s2; fcsel s0, s0, s2, mi`
	local sClamped: number = Float754.aarch64FmaxnmF32Bits(dist, F32_ZERO)
	sClamped = Float754.aarch64FcselF32(Float754.aarch64FcmpMiF32(sClamped, maxClampDist), sClamped, maxClampDist)

	-- `fmul v0.4s, v1.4s, v0.s[0]`
	return Neon128.fmul4sLane(v1Disp, Neon128.fromU32Lanes(sClamped, 0, 0, 0), 0)
end

function SkyMat3NormDisp.clampDisplacement3D_010F1AA4(
	mem: Memory.LinearMemory,
	statePtr: number,
	signedIndex: number,
	dirVec: Q128
): Q128
	return clampDisplacement3DImpl(mem, statePtr, signedIndex, dirVec, true)
end

function SkyMat3NormDisp.clampDisplacement3D_exactSqrtControl(
	mem: Memory.LinearMemory,
	statePtr: number,
	signedIndex: number,
	dirVec: Q128
): Q128
	return clampDisplacement3DImpl(mem, statePtr, signedIndex, dirVec, false)
end

return SkyMat3NormDisp
