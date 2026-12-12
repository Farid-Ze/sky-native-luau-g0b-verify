--!strict
--!native
--!optimize 2

--[[
	src/core/sky_blobnoise_3d_perlin_neon.luau
	[EKSAK 1:1] Clean-Room Deterministic Reconstruction of Sky: Children of the Light 0.35.2 (426499)
	First-Party 3D Periodic Perlin/Value BlobNoise NEON Shader/Procedural Leaf (Slice #20):
	  - `evalBlobNoise3D_01AA1D50` (`0x01AA1D50..0x01AA2194`, 1,092 B, 273 insns, FDE `0x009D4E7C`, CIE `0x0072E160`)
	  - 0 `.plt` calls, 0 `BLR`, 0 `SVC`, 0 `.rodata` loads (100% pure register AAPCS64 `(Q0, W0) -> Q0`).

	Architectural Fidelity Notes:
	  1. Unsigned directional float->int conversions: `FRINTM V.2S` -> `FCVTZU W, S` for X/Y and `FCVTMU W, S` for Z.
	  2. Non-trapping ARMv8 `UDIV W` + `MSUB W` periodic lattice wrapping (`period == 0` yields `udiv = 0`, `rem = idx`).
	  3. Exact 32-bit wrapping polynomial hash `(t * t * 0x3D73 + 0x000C0AE5) * t + 0x5208DD0D` with `t = n ^ (n << 13)`
	     masked to 31 bits (`& 0x7FFFFFFF` / `BIC V.2S, #0x80, LSL #24`).
	  4. Asymmetric hardware lane pipelines preserved verbatim:
	     - Lanes 0 & 1: `UCVTF V.2S` + single-rounded `FMLS V.2S` against `(1.0, 1.0)` and `(2^-30, 2^-30)` (`0x30800000`).
	     - Lane 2: scalar fixed-point `UCVTF S, W, #0x1e` (30 fractional bits) + unfused `FSUB S, #1.0, S`.
	     - Lane 3: zeroed (`0x00000000`) by 64-bit `V.2S` writes and carried through all 7 `FMUL.4S` + `FMLA.4S` blends.
]]

local Int64 = require("../vm/int64")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")

type Q128 = Neon128.Q128

local TWO32: number = Int64.TWO32
local PRIME_X: number = 0x65
local PRIME_Y: number = 0x89
local PRIME_Z: number = 0xBF
local HASH_A: number = 0x00003D73
local HASH_B: number = 0x000C0AE5
local HASH_C: number = 0x5208DD0D

local F32_ONE: number = 0x3F800000
local F32_THREE: number = 0x40400000
local F32_INV_2P30: number = 0x30800000

local V4_THREE: Q128 = Neon128.fromU32Lanes(F32_THREE, F32_THREE, F32_THREE, F32_THREE)
local V2_ONE: Q128 = Neon128.fromU32Lanes(F32_ONE, F32_ONE, 0, 0)
local V2_INV_2P30: Q128 = Neon128.fromU32Lanes(F32_INV_2P30, F32_INV_2P30, 0, 0)
local V2_HASH_A: Q128 = Neon128.dup2sU32(HASH_A)
local V2_HASH_B: Q128 = Neon128.dup2sU32(HASH_B)
local V2_HASH_C: Q128 = Neon128.dup2sU32(HASH_C)

local SkyBlobNoise3D = {}

local function wrapLatticeAxis(idxU32: number, periodU32: number, prime: number): (number, number)
	local q: number = Int64.aarch64Udiv32(idxU32, periodU32)
	local rem: number = Int64.msub32(q, periodU32, idxU32)
	local c0: number = Int64.mul32(rem, prime)
	local nextIdx: number = (rem + 1) % TWO32
	local c1: number = if nextIdx == periodU32 then 0 else (c0 + prime) % TWO32
	return c0, c1
end

local function evalNoiseCornerExact(seedU32: number): Q128
	local n0: number = bit32.band(seedU32, 0xFFFFFFFF)
	local n1: number = (n0 + 1) % TWO32
	local n2: number = (n0 + 2) % TWO32

	-- Lanes 0..1: SHL.2S #13 -> EOR.8B -> MUL.2S -> MLA.2S -> MLA.2S -> BIC.2S #0x80<<24 -> UCVTF.2S -> FMLS.2S
	local vN: Q128 = Neon128.fromU32Lanes(n0, n1, 0, 0)
	local t2: Q128 = Neon128.eor8b(Neon128.shl2sImm(vN, 13), vN)
	local t2Sq: Q128 = Neon128.mul2s(t2, t2)
	local poly2: Q128 = Neon128.mla2s(V2_HASH_B, t2Sq, V2_HASH_A)
	local h2: Q128 = Neon128.bic2sImm(Neon128.mla2s(V2_HASH_C, poly2, t2), 0x80000000)
	local xy: Q128 = Neon128.fmls2s(V2_ONE, Neon128.ucvtf2s(h2), V2_INV_2P30)

	-- Lane 2: EOR -> MUL -> MADD -> MADD -> AND #0x7FFFFFFF -> UCVTF S,W,#0x1e -> unfused FSUB(1.0, S)
	local tZ: number = bit32.bxor(n2, bit32.lshift(n2, 13))
	local tZSq: number = Int64.mul32(tZ, tZ)
	local polyZ: number = Int64.madd32(tZSq, HASH_A, HASH_B)
	local hZ: number = bit32.band(Int64.madd32(polyZ, tZ, HASH_C), 0x7FFFFFFF)
	local zVal: number = Float754.subF32Bits(F32_ONE, Float754.ucvtfF32FromU32FixedBits(hZ, 30))

	return Neon128.setLaneS(xy, 2, zVal)
end

local function lerp4sExact(a: Q128, b: Q128, oneMinusW: Q128, wVec: Q128, wLane: number): Q128
	return Neon128.fmla4sLane(Neon128.fmul4sLane(a, oneMinusW, 0), b, wVec, wLane)
end

-- Exact 1:1 reconstruction of `evalBlobNoise3D_01AA1D50` (`0x01AA1D50..0x01AA2194`)
function SkyBlobNoise3D.evalBlobNoise3D_01AA1D50(pos: Q128, periodU32: number): Q128
	local pU32: number = bit32.band(periodU32, 0xFFFFFFFF)
	local pF32: Q128 = Neon128.fromU32Lanes(Float754.ucvtfF32FromU32Bits(pU32), 0, 0, 0)
	local scaled: Q128 = Neon128.fmul4sLane(pos, pF32, 0)
	local floorXY: Q128 = Neon128.frintm2s(scaled)
	local zScaled: number = scaled.s2

	local w15: number = Float754.fcvtzuU32FromF32Bits(floorXY.s0)
	local w12: number = Float754.fcvtmuU32FromF32Bits(zScaled)
	local w16: number = Float754.fcvtzuU32FromF32Bits(floorXY.s1)

	-- 64-bit FSUB.2S zeroes lanes s2 & s3; MOV V7.S[2] installs fz leaving s3 == +0.0
	local frac: Q128 = Neon128.fsub2s(scaled, floorXY)
	local zFloor: number = Float754.frintmF32Bits(zScaled)
	frac = Neon128.setLaneS(frac, 2, Float754.subF32Bits(zScaled, zFloor))

	-- Hermite smoothstep weights w = f * f * (3.0 - (f + f))
	local twoF: Q128 = Neon128.fadd4s(frac, frac)
	local fSq: Q128 = Neon128.fmul4s(frac, frac)
	local wVec: Q128 = Neon128.fmul4s(fSq, Neon128.fsub4s(V4_THREE, twoF))

	local x0: number, x1: number = wrapLatticeAxis(w15, pU32, PRIME_X)
	local y0: number, y1: number = wrapLatticeAxis(w16, pU32, PRIME_Y)
	local z0: number, z1: number = wrapLatticeAxis(w12, pU32, PRIME_Z)

	local xy00: number = (y0 + x0) % TWO32
	local xy10: number = (x1 + y0) % TWO32
	local xy01: number = (y1 + x0) % TWO32
	local xy11: number = (y1 + x1) % TWO32

	local omx: Q128 = Neon128.fromU32Lanes(Float754.subF32Bits(F32_ONE, wVec.s0), 0, 0, 0)
	local omy: Q128 = Neon128.fromU32Lanes(Float754.subF32Bits(F32_ONE, wVec.s1), 0, 0, 0)
	local omz: Q128 = Neon128.fromU32Lanes(Float754.subF32Bits(F32_ONE, wVec.s2), 0, 0, 0)

	local cx00: Q128 = lerp4sExact(evalNoiseCornerExact((xy00 + z0) % TWO32), evalNoiseCornerExact((xy10 + z0) % TWO32), omx, wVec, 0)
	local cx10: Q128 = lerp4sExact(evalNoiseCornerExact((xy01 + z0) % TWO32), evalNoiseCornerExact((xy11 + z0) % TWO32), omx, wVec, 0)
	local cxy0: Q128 = lerp4sExact(cx00, cx10, omy, wVec, 1)

	local cx01: Q128 = lerp4sExact(evalNoiseCornerExact((xy00 + z1) % TWO32), evalNoiseCornerExact((xy10 + z1) % TWO32), omx, wVec, 0)
	local cx11: Q128 = lerp4sExact(evalNoiseCornerExact((xy01 + z1) % TWO32), evalNoiseCornerExact((xy11 + z1) % TWO32), omx, wVec, 0)
	local cxy1: Q128 = lerp4sExact(cx01, cx11, omy, wVec, 1)

	return lerp4sExact(cxy0, cxy1, omz, wVec, 2)
end

-- ============================================================================
-- Negative Control #1: Unfused `FMUL + FSUB` / `FMUL + FADD` (proves hardware FMA necessity)
-- ============================================================================

local function evalNoiseCornerUnfused(seedU32: number): Q128
	local n0: number = bit32.band(seedU32, 0xFFFFFFFF)
	local n1: number = (n0 + 1) % TWO32
	local n2: number = (n0 + 2) % TWO32

	local vN: Q128 = Neon128.fromU32Lanes(n0, n1, 0, 0)
	local t2: Q128 = Neon128.eor8b(Neon128.shl2sImm(vN, 13), vN)
	local t2Sq: Q128 = Neon128.mul2s(t2, t2)
	local poly2: Q128 = Neon128.mla2s(V2_HASH_B, t2Sq, V2_HASH_A)
	local h2: Q128 = Neon128.bic2sImm(Neon128.mla2s(V2_HASH_C, poly2, t2), 0x80000000)
	local prod2: Q128 = Neon128.fmul2s(Neon128.ucvtf2s(h2), V2_INV_2P30)
	local xy: Q128 = Neon128.fsub2s(V2_ONE, prod2)

	local tZ: number = bit32.bxor(n2, bit32.lshift(n2, 13))
	local tZSq: number = Int64.mul32(tZ, tZ)
	local polyZ: number = Int64.madd32(tZSq, HASH_A, HASH_B)
	local hZ: number = bit32.band(Int64.madd32(polyZ, tZ, HASH_C), 0x7FFFFFFF)
	local zVal: number = Float754.subF32Bits(F32_ONE, Float754.ucvtfF32FromU32FixedBits(hZ, 30))

	return Neon128.setLaneS(xy, 2, zVal)
end

local function lerp4sUnfused(a: Q128, b: Q128, oneMinusW: Q128, wVec: Q128, wLane: number): Q128
	return Neon128.fadd4s(Neon128.fmul4sLane(a, oneMinusW, 0), Neon128.fmul4sLane(b, wVec, wLane))
end

function SkyBlobNoise3D.evalBlobNoise3D_unfusedFmaControl(pos: Q128, periodU32: number): Q128
	local pU32: number = bit32.band(periodU32, 0xFFFFFFFF)
	local pF32: Q128 = Neon128.fromU32Lanes(Float754.ucvtfF32FromU32Bits(pU32), 0, 0, 0)
	local scaled: Q128 = Neon128.fmul4sLane(pos, pF32, 0)
	local floorXY: Q128 = Neon128.frintm2s(scaled)
	local zScaled: number = scaled.s2

	local w15: number = Float754.fcvtzuU32FromF32Bits(floorXY.s0)
	local w12: number = Float754.fcvtmuU32FromF32Bits(zScaled)
	local w16: number = Float754.fcvtzuU32FromF32Bits(floorXY.s1)

	local frac: Q128 = Neon128.fsub2s(scaled, floorXY)
	local zFloor: number = Float754.frintmF32Bits(zScaled)
	frac = Neon128.setLaneS(frac, 2, Float754.subF32Bits(zScaled, zFloor))

	local twoF: Q128 = Neon128.fadd4s(frac, frac)
	local fSq: Q128 = Neon128.fmul4s(frac, frac)
	local wVec: Q128 = Neon128.fmul4s(fSq, Neon128.fsub4s(V4_THREE, twoF))

	local x0: number, x1: number = wrapLatticeAxis(w15, pU32, PRIME_X)
	local y0: number, y1: number = wrapLatticeAxis(w16, pU32, PRIME_Y)
	local z0: number, z1: number = wrapLatticeAxis(w12, pU32, PRIME_Z)

	local xy00: number = (y0 + x0) % TWO32
	local xy10: number = (x1 + y0) % TWO32
	local xy01: number = (y1 + x0) % TWO32
	local xy11: number = (y1 + x1) % TWO32

	local omx: Q128 = Neon128.fromU32Lanes(Float754.subF32Bits(F32_ONE, wVec.s0), 0, 0, 0)
	local omy: Q128 = Neon128.fromU32Lanes(Float754.subF32Bits(F32_ONE, wVec.s1), 0, 0, 0)
	local omz: Q128 = Neon128.fromU32Lanes(Float754.subF32Bits(F32_ONE, wVec.s2), 0, 0, 0)

	local cx00: Q128 = lerp4sUnfused(evalNoiseCornerUnfused((xy00 + z0) % TWO32), evalNoiseCornerUnfused((xy10 + z0) % TWO32), omx, wVec, 0)
	local cx10: Q128 = lerp4sUnfused(evalNoiseCornerUnfused((xy01 + z0) % TWO32), evalNoiseCornerUnfused((xy11 + z0) % TWO32), omx, wVec, 0)
	local cxy0: Q128 = lerp4sUnfused(cx00, cx10, omy, wVec, 1)

	local cx01: Q128 = lerp4sUnfused(evalNoiseCornerUnfused((xy00 + z1) % TWO32), evalNoiseCornerUnfused((xy10 + z1) % TWO32), omx, wVec, 0)
	local cx11: Q128 = lerp4sUnfused(evalNoiseCornerUnfused((xy01 + z1) % TWO32), evalNoiseCornerUnfused((xy11 + z1) % TWO32), omx, wVec, 0)
	local cxy1: Q128 = lerp4sUnfused(cx01, cx11, omy, wVec, 1)

	return lerp4sUnfused(cxy0, cxy1, omz, wVec, 2)
end

-- ============================================================================
-- Negative Control #2: Naive Luau f64 32-bit Hash Product (proves 53-bit truncation drift!)
-- ============================================================================

local function hashNaiveF64(n: number): number
	local t: number = bit32.bxor(n, bit32.lshift(n, 13))
	-- Intentionally unsplit f64 products lose low bits when t * t or poly * t exceeds 2^53
	local tSq: number = (t * t) % TWO32
	local poly: number = (tSq * HASH_A + HASH_B) % TWO32
	return bit32.band((poly * t + HASH_C) % TWO32, 0x7FFFFFFF)
end

local function evalNoiseCornerNaiveF64Hash(seedU32: number): Q128
	local n0: number = bit32.band(seedU32, 0xFFFFFFFF)
	local n1: number = (n0 + 1) % TWO32
	local n2: number = (n0 + 2) % TWO32
	local h2: Q128 = Neon128.fromU32Lanes(hashNaiveF64(n0), hashNaiveF64(n1), 0, 0)
	local xy: Q128 = Neon128.fmls2s(V2_ONE, Neon128.ucvtf2s(h2), V2_INV_2P30)
	local zVal: number = Float754.subF32Bits(F32_ONE, Float754.ucvtfF32FromU32FixedBits(hashNaiveF64(n2), 30))
	return Neon128.setLaneS(xy, 2, zVal)
end

function SkyBlobNoise3D.evalBlobNoise3D_f64HashMulControl(pos: Q128, periodU32: number): Q128
	local pU32: number = bit32.band(periodU32, 0xFFFFFFFF)
	local pF32: Q128 = Neon128.fromU32Lanes(Float754.ucvtfF32FromU32Bits(pU32), 0, 0, 0)
	local scaled: Q128 = Neon128.fmul4sLane(pos, pF32, 0)
	local floorXY: Q128 = Neon128.frintm2s(scaled)
	local zScaled: number = scaled.s2

	local w15: number = Float754.fcvtzuU32FromF32Bits(floorXY.s0)
	local w12: number = Float754.fcvtmuU32FromF32Bits(zScaled)
	local w16: number = Float754.fcvtzuU32FromF32Bits(floorXY.s1)

	local frac: Q128 = Neon128.fsub2s(scaled, floorXY)
	local zFloor: number = Float754.frintmF32Bits(zScaled)
	frac = Neon128.setLaneS(frac, 2, Float754.subF32Bits(zScaled, zFloor))

	local twoF: Q128 = Neon128.fadd4s(frac, frac)
	local fSq: Q128 = Neon128.fmul4s(frac, frac)
	local wVec: Q128 = Neon128.fmul4s(fSq, Neon128.fsub4s(V4_THREE, twoF))

	local x0: number, x1: number = wrapLatticeAxis(w15, pU32, PRIME_X)
	local y0: number, y1: number = wrapLatticeAxis(w16, pU32, PRIME_Y)
	local z0: number, z1: number = wrapLatticeAxis(w12, pU32, PRIME_Z)

	local xy00: number = (y0 + x0) % TWO32
	local xy10: number = (x1 + y0) % TWO32
	local xy01: number = (y1 + x0) % TWO32
	local xy11: number = (y1 + x1) % TWO32

	local omx: Q128 = Neon128.fromU32Lanes(Float754.subF32Bits(F32_ONE, wVec.s0), 0, 0, 0)
	local omy: Q128 = Neon128.fromU32Lanes(Float754.subF32Bits(F32_ONE, wVec.s1), 0, 0, 0)
	local omz: Q128 = Neon128.fromU32Lanes(Float754.subF32Bits(F32_ONE, wVec.s2), 0, 0, 0)

	local cx00: Q128 = lerp4sExact(evalNoiseCornerNaiveF64Hash((xy00 + z0) % TWO32), evalNoiseCornerNaiveF64Hash((xy10 + z0) % TWO32), omx, wVec, 0)
	local cx10: Q128 = lerp4sExact(evalNoiseCornerNaiveF64Hash((xy01 + z0) % TWO32), evalNoiseCornerNaiveF64Hash((xy11 + z0) % TWO32), omx, wVec, 0)
	local cxy0: Q128 = lerp4sExact(cx00, cx10, omy, wVec, 1)

	local cx01: Q128 = lerp4sExact(evalNoiseCornerNaiveF64Hash((xy00 + z1) % TWO32), evalNoiseCornerNaiveF64Hash((xy10 + z1) % TWO32), omx, wVec, 0)
	local cx11: Q128 = lerp4sExact(evalNoiseCornerNaiveF64Hash((xy01 + z1) % TWO32), evalNoiseCornerNaiveF64Hash((xy11 + z1) % TWO32), omx, wVec, 0)
	local cxy1: Q128 = lerp4sExact(cx01, cx11, omy, wVec, 1)

	return lerp4sExact(cxy0, cxy1, omz, wVec, 2)
end

return SkyBlobNoise3D
