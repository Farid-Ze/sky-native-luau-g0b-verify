--!strict
--!native
--!optimize 2

--[[
	src/vm/float754.luau
	Exact IEEE-754 u32/u64 bit-view transport, signbit, explicit comparison-branch min/max/clamp,
	C99 fmin/fmax, AArch64 FMINNM/FMAXNM, unfused lerp (zero math.lerp/vector.lerp), and
	bit-exact software single-rounding FMA (`fma_f32_bits` via Boldo-Melquiond Round-to-Odd
	and `fma_f64_bits` via 128-bit integer significand + sticky rounding) matching AArch64
	FMADD/FMSUB/FNMADD/FNMSUB and C11 fmaf/fma.
]]

local Int64 = require("./int64")

local TWO32: number = 4294967296
local SCRATCH: buffer = buffer.create(16)

local Float754 = {}

-- ============================================================================
-- Bit-View Transport & Signbit Helpers
-- ============================================================================

function Float754.f32FromBits(bits: number): number
	buffer.writeu32(SCRATCH, 0, bits)
	return buffer.readf32(SCRATCH, 0)
end

function Float754.f32ToBits(v: number): number
	buffer.writef32(SCRATCH, 0, v)
	return buffer.readu32(SCRATCH, 0)
end

function Float754.f32Round(v: number): number
	buffer.writef32(SCRATCH, 0, v)
	return buffer.readf32(SCRATCH, 0)
end

function Float754.f64FromBits(lo: number, hi: number): number
	buffer.writeu32(SCRATCH, 0, lo)
	buffer.writeu32(SCRATCH, 4, hi)
	return buffer.readf64(SCRATCH, 0)
end

function Float754.f64ToBits(v: number): (number, number)
	buffer.writef64(SCRATCH, 0, v)
	return buffer.readu32(SCRATCH, 0), buffer.readu32(SCRATCH, 4)
end

function Float754.signbitF32Bits(bits: number): number
	return bit32.rshift(bits, 31)
end

function Float754.signbitF64Bits(hi: number): number
	return bit32.rshift(hi, 31)
end

function Float754.signbitF64(v: number): number
	buffer.writef64(SCRATCH, 0, v)
	return bit32.rshift(buffer.readu32(SCRATCH, 4), 31)
end

function Float754.isNaNF32Bits(bits: number): boolean
	return bit32.band(bits, 0x7FFFFFFF) > 0x7F800000
end

function Float754.isSignalingNaNF32Bits(bits: number): boolean
	local absBits: number = bit32.band(bits, 0x7FFFFFFF)
	return absBits > 0x7F800000 and bit32.band(bits, 0x00400000) == 0
end

function Float754.isNaNF64Bits(lo: number, hi: number): boolean
	local absHi: number = bit32.band(hi, 0x7FFFFFFF)
	return absHi > 0x7FF00000 or (absHi == 0x7FF00000 and lo ~= 0)
end

function Float754.isSignalingNaNF64Bits(lo: number, hi: number): boolean
	local absHi: number = bit32.band(hi, 0x7FFFFFFF)
	if absHi < 0x7FF00000 then
		return false
	end
	if bit32.band(hi, 0x00080000) ~= 0 then
		return false
	end
	return bit32.band(hi, 0x0007FFFF) ~= 0 or lo ~= 0
end

-- ============================================================================
-- Unfused Linear Interpolation (Zero math.lerp / vector.lerp FMA Drift)
-- ============================================================================

function Float754.lerpUnfusedF64(a: number, b: number, t: number): number
	return a + (b - a) * t
end

function Float754.lerpUnfusedF32Bits(aBits: number, bBits: number, tBits: number): number
	local a: number = Float754.f32FromBits(aBits)
	local b: number = Float754.f32FromBits(bBits)
	local t: number = Float754.f32FromBits(tBits)
	local diff: number = Float754.f32Round(b - a)
	local prod: number = Float754.f32Round(diff * t)
	return Float754.f32ToBits(a + prod)
end

function Float754.lerpUnfusedVec3(a: vector, b: vector, t: vector): vector
	return a + (b - a) * t
end

-- ============================================================================
-- Explicit IEEE-754 Comparison-Branch Min/Max/Clamp & AArch64 FMINNM/FMAXNM
-- ============================================================================

function Float754.branchMinF32Bits(aBits: number, bBits: number): number
	local a: number = Float754.f32FromBits(aBits)
	local b: number = Float754.f32FromBits(bBits)
	if a < b then
		return aBits
	else
		return bBits
	end
end

function Float754.branchMaxF32Bits(aBits: number, bBits: number): number
	local a: number = Float754.f32FromBits(aBits)
	local b: number = Float754.f32FromBits(bBits)
	if a > b then
		return aBits
	else
		return bBits
	end
end

function Float754.branchClampF32Bits(xBits: number, loBits: number, hiBits: number): number
	local minXH: number = Float754.branchMinF32Bits(xBits, hiBits)
	return Float754.branchMaxF32Bits(minXH, loBits)
end

function Float754.c99FminF32Bits(aBits: number, bBits: number): number
	local aNaN: boolean = Float754.isNaNF32Bits(aBits)
	local bNaN: boolean = Float754.isNaNF32Bits(bBits)
	if aNaN and bNaN then
		return 0x7FC00000
	elseif aNaN then
		return bBits
	elseif bNaN then
		return aBits
	end
	if bit32.band(aBits, 0x7FFFFFFF) == 0 and bit32.band(bBits, 0x7FFFFFFF) == 0 then
		return bit32.bor(aBits, bBits)
	end
	return Float754.branchMinF32Bits(aBits, bBits)
end

function Float754.aarch64FminnmF32Bits(aBits: number, bBits: number): number
	-- ARMv8 FMINNM (FPCR.DN=0): signaling NaN quietizes and propagates; single quiet NaN returns numeric operand
	if Float754.isSignalingNaNF32Bits(aBits) then
		return bit32.bor(aBits, 0x00400000)
	elseif Float754.isSignalingNaNF32Bits(bBits) then
		return bit32.bor(bBits, 0x00400000)
	end
	local aNaN: boolean = Float754.isNaNF32Bits(aBits)
	local bNaN: boolean = Float754.isNaNF32Bits(bBits)
	if aNaN and bNaN then
		return bit32.bor(aBits, 0x00400000)
	elseif aNaN then
		return bBits
	elseif bNaN then
		return aBits
	end
	if bit32.band(aBits, 0x7FFFFFFF) == 0 and bit32.band(bBits, 0x7FFFFFFF) == 0 then
		return bit32.bor(aBits, bBits)
	end
	return Float754.branchMinF32Bits(aBits, bBits)
end

function Float754.aarch64FmaxnmF32Bits(aBits: number, bBits: number): number
	if Float754.isSignalingNaNF32Bits(aBits) then
		return bit32.bor(aBits, 0x00400000)
	elseif Float754.isSignalingNaNF32Bits(bBits) then
		return bit32.bor(bBits, 0x00400000)
	end
	local aNaN: boolean = Float754.isNaNF32Bits(aBits)
	local bNaN: boolean = Float754.isNaNF32Bits(bBits)
	if aNaN and bNaN then
		return bit32.bor(aBits, 0x00400000)
	elseif aNaN then
		return bBits
	elseif bNaN then
		return aBits
	end
	if bit32.band(aBits, 0x7FFFFFFF) == 0 and bit32.band(bBits, 0x7FFFFFFF) == 0 then
		return bit32.band(aBits, bBits)
	end
	return Float754.branchMaxF32Bits(aBits, bBits)
end

-- ============================================================================
-- Exact AArch64 2-Source Scalar f32 Arithmetic (FADD / FSUB / FMUL, FPCR=0)
-- Enforces ARMv8 FPProcessNaNs (sNaN quietized first, op1 NaN precedence,
-- FSUB NaN sign preservation prior to op2 negation, and Default NaN 0x7FC00000
-- on Inf - Inf and 0 * Inf without x86 -Indefinite 0xFFC00000 leakage).
-- ============================================================================

local function fpProcessNaNs2F32(op1Bits: number, op2Bits: number): number
	if Float754.isSignalingNaNF32Bits(op1Bits) then
		return bit32.bor(op1Bits, 0x00400000)
	elseif Float754.isSignalingNaNF32Bits(op2Bits) then
		return bit32.bor(op2Bits, 0x00400000)
	elseif Float754.isNaNF32Bits(op1Bits) then
		return bit32.bor(op1Bits, 0x00400000)
	else
		return bit32.bor(op2Bits, 0x00400000)
	end
end

function Float754.addF32Bits(aBits: number, bBits: number): number
	if Float754.isNaNF32Bits(aBits) or Float754.isNaNF32Bits(bBits) then
		return fpProcessNaNs2F32(aBits, bBits)
	end
	local aAbs: number = bit32.band(aBits, 0x7FFFFFFF)
	local bAbs: number = bit32.band(bBits, 0x7FFFFFFF)
	local aSign: number = bit32.rshift(aBits, 31)
	local bSign: number = bit32.rshift(bBits, 31)

	if aAbs == 0x7F800000 and bAbs == 0x7F800000 then
		if aSign ~= bSign then
			return 0x7FC00000 -- +Inf + -Inf -> ARMv8 Default NaN
		end
		return aBits
	end
	if aAbs == 0 and bAbs == 0 then
		return bit32.lshift(bit32.band(aSign, bSign), 31)
	end
	-- Exact in 53-bit f64 (53 >= 2*24 + 2 = 50 eliminates double rounding for all finite f32 sums)
	return Float754.f32ToBits(Float754.f32FromBits(aBits) + Float754.f32FromBits(bBits))
end

function Float754.subF32Bits(aBits: number, bBits: number): number
	-- ARMv8 FPSub runs FPProcessNaNs BEFORE negating op2, preserving bBits NaN sign!
	if Float754.isNaNF32Bits(aBits) or Float754.isNaNF32Bits(bBits) then
		return fpProcessNaNs2F32(aBits, bBits)
	end
	return Float754.addF32Bits(aBits, bit32.bxor(bBits, 0x80000000))
end

function Float754.mulF32Bits(aBits: number, bBits: number): number
	if Float754.isNaNF32Bits(aBits) or Float754.isNaNF32Bits(bBits) then
		return fpProcessNaNs2F32(aBits, bBits)
	end
	local aAbs: number = bit32.band(aBits, 0x7FFFFFFF)
	local bAbs: number = bit32.band(bBits, 0x7FFFFFFF)
	local pSign: number = bit32.bxor(bit32.rshift(aBits, 31), bit32.rshift(bBits, 31))

	if (aAbs == 0 and bAbs == 0x7F800000) or (aAbs == 0x7F800000 and bAbs == 0) then
		return 0x7FC00000 -- 0 * Inf -> ARMv8 Default NaN
	end
	if aAbs == 0x7F800000 or bAbs == 0x7F800000 then
		return bit32.bor(bit32.lshift(pSign, 31), 0x7F800000)
	end
	if aAbs == 0 or bAbs == 0 then
		return bit32.lshift(pSign, 31)
	end
	-- 24-bit x 24-bit = 48-bit product is 100% exact in f64 before single rounding to f32
	return Float754.f32ToBits(Float754.f32FromBits(aBits) * Float754.f32FromBits(bBits))
end

-- ARMv8 `FNEG Sd, Sn`: pure IEEE-754 sign-bit flip (preserves sNaN/qNaN payloads without quietizing)
function Float754.negF32Bits(aBits: number): number
	return bit32.bxor(aBits, 0x80000000)
end

-- ARMv8 `FABD Sd, Sn, Sm` (`|a - b|`, FPCR=0):
-- Verified live on Unicorn ARM64: executes ARMv8 `FPSub(a, b)` (with sNaN/qNaN precedence and
-- `0x7FC00000` on `Inf - Inf`), then unconditionally clears sign bit 31 on every result including NaNs.
function Float754.abdF32Bits(aBits: number, bBits: number): number
	return bit32.band(Float754.subF32Bits(aBits, bBits), 0x7FFFFFFF)
end

-- ARMv8 `FCVT Sd, Dn` (IEEE-754 binary64 `(lo, hi)` -> binary32 `u32` bits, FPCR=0):
-- Verified live on Unicorn ARM64: preserves exact `FPConvertNaN` sign bit, sets quiet bit `0x00400000`,
-- and maps top 22 binary64 payload bits `(hi[18:0] << 3) | (lo >> 29)` for both qNaN and sNaN;
-- all non-NaN inputs (normals, subnormals, tie-to-even boundaries, overflow, +-0.0, +-Inf) round once.
function Float754.fcvtF64ToF32Bits(lo: number, hi: number): number
	if Float754.isNaNF64Bits(lo, hi) then
		local signBit: number = bit32.band(hi, 0x80000000)
		local payload22: number = bit32.bor(
			bit32.lshift(bit32.band(hi, 0x0007FFFF), 3),
			bit32.rshift(lo, 29)
		)
		return bit32.bor(signBit, 0x7FC00000, payload22)
	end
	return Float754.f32ToBits(Float754.f64FromBits(lo, hi))
end

-- ARMv8 `FDIV Sd, Sn, Sm` (`a / b`):
-- Enforces ARMv8 `FPProcessNaNs` priority (`sNaN(a) -> sNaN(b) -> qNaN(a) -> qNaN(b)`),
-- ARMv8 Default NaN `0x7FC00000` on `0/0` and `Inf/Inf`, exact IEEE-754 sign XOR on zero/Inf,
-- and zero double-rounding for all finite non-zero binary32 quotients via binary64 (`53 >= 2*24 + 2 = 50`).
function Float754.divF32Bits(aBits: number, bBits: number): number
	if Float754.isNaNF32Bits(aBits) or Float754.isNaNF32Bits(bBits) then
		return fpProcessNaNs2F32(aBits, bBits)
	end
	local aAbs: number = bit32.band(aBits, 0x7FFFFFFF)
	local bAbs: number = bit32.band(bBits, 0x7FFFFFFF)
	local qSign: number = bit32.bxor(bit32.rshift(aBits, 31), bit32.rshift(bBits, 31))

	if (aAbs == 0 and bAbs == 0) or (aAbs == 0x7F800000 and bAbs == 0x7F800000) then
		return 0x7FC00000 -- 0/0 or Inf/Inf -> ARMv8 Default NaN (never x86 0xFFC00000)
	end
	if aAbs == 0x7F800000 or bAbs == 0 then
		return bit32.bor(bit32.lshift(qSign, 31), 0x7F800000)
	end
	if aAbs == 0 or bAbs == 0x7F800000 then
		return bit32.lshift(qSign, 31)
	end
	return Float754.f32ToBits(Float754.f32FromBits(aBits) / Float754.f32FromBits(bBits))
end

-- ============================================================================
-- Bit-Exact Software Single-Rounding FMA (f32: Boldo-Melquiond Round-to-Odd)
-- Computes `a * b + c` rounded ONCE to IEEE-754 binary32 (AArch64 FMADD Rd=c+a*b)
-- ============================================================================

local function fpProcessNaNs3F32(cBits: number, aBits: number, bBits: number): number
	-- ARMv8 FPProcessNaNs3(op1=Ra/c, op2=Rn/a, op3=Rm/b): sNaN priority first, then qNaN
	if Float754.isSignalingNaNF32Bits(cBits) then
		return bit32.bor(cBits, 0x00400000)
	elseif Float754.isSignalingNaNF32Bits(aBits) then
		return bit32.bor(aBits, 0x00400000)
	elseif Float754.isSignalingNaNF32Bits(bBits) then
		return bit32.bor(bBits, 0x00400000)
	end
	-- Invalid 0 * Inf (when c is not sNaN): ARMv8 returns default NaN 0x7FC00000 even if c is qNaN!
	local aAbs: number = bit32.band(aBits, 0x7FFFFFFF)
	local bAbs: number = bit32.band(bBits, 0x7FFFFFFF)
	if (aAbs == 0 and bAbs == 0x7F800000) or (aAbs == 0x7F800000 and bAbs == 0) then
		return 0x7FC00000
	end
	if Float754.isNaNF32Bits(cBits) then
		return bit32.bor(cBits, 0x00400000)
	elseif Float754.isNaNF32Bits(aBits) then
		return bit32.bor(aBits, 0x00400000)
	else
		return bit32.bor(bBits, 0x00400000)
	end
end

function Float754.fmaF32Bits(aBits: number, bBits: number, cBits: number): number
	local aAbs: number = bit32.band(aBits, 0x7FFFFFFF)
	local bAbs: number = bit32.band(bBits, 0x7FFFFFFF)
	local cAbs: number = bit32.band(cBits, 0x7FFFFFFF)

	if aAbs > 0x7F800000 or bAbs > 0x7F800000 or cAbs > 0x7F800000 then
		return fpProcessNaNs3F32(cBits, aBits, bBits)
	end
	local pSign: number = bit32.bxor(bit32.rshift(aBits, 31), bit32.rshift(bBits, 31))
	local cSign: number = bit32.rshift(cBits, 31)

	-- Handle +-Inf operands
	if aAbs == 0x7F800000 or bAbs == 0x7F800000 then
		if aAbs == 0 or bAbs == 0 then
			return 0x7FC00000 -- 0 * Inf -> Invalid default qNaN
		end
		if cAbs == 0x7F800000 and pSign ~= cSign then
			return 0x7FC00000 -- Inf + (-Inf) -> Invalid default qNaN
		end
		return bit32.bor(bit32.lshift(pSign, 31), 0x7F800000)
	end
	if cAbs == 0x7F800000 then
		return cBits
	end

	-- Handle zero product
	if aAbs == 0 or bAbs == 0 then
		if cAbs == 0 then
			local zSign: number = bit32.band(pSign, cSign)
			return bit32.lshift(zSign, 31)
		end
		return cBits
	end

	-- Finite non-zero a, b: exact 48-bit product in f64 (never overflows/underflows f64 normal range)
	local a64: number = Float754.f32FromBits(aBits)
	local b64: number = Float754.f32FromBits(bBits)
	local p: number = a64 * b64
	if cAbs == 0 then
		return Float754.f32ToBits(p)
	end

	local c64: number = Float754.f32FromBits(cBits)
	-- Knuth exact TwoSum: hi + err == p + c64 mathematically
	local hi: number = p + c64
	local v: number = hi - p
	local err: number = (p - (hi - v)) + (c64 - v)

	if err ~= 0.0 and hi ~= 0.0 then
		-- Boldo-Melquiond Round-to-Odd on f64 `hi` before f64 -> f32 conversion:
		-- If LSB of `hi` is 0 (even), step 1 f64-ULP toward `hi + err` so LSB becomes 1 (odd).
		local hlo: number, hhi: number = Float754.f64ToBits(hi)
		if bit32.band(hlo, 1) == 0 and bit32.band(hhi, 0x7FF00000) ~= 0x7FF00000 then
			local sameSign: boolean = (hi > 0.0) == (err > 0.0)
			if sameSign then
				hlo, hhi = Int64.add64(hlo, hhi, 1, 0)
			else
				hlo, hhi = Int64.sub64(hlo, hhi, 1, 0)
			end
			hi = Float754.f64FromBits(hlo, hhi)
		end
	end

	return Float754.f32ToBits(hi)
end

-- ============================================================================
-- Bit-Exact Software Single-Rounding FMA (f64: 128-Bit Integer Significand)
-- Computes `a * b + c` rounded ONCE to IEEE-754 binary64
-- ============================================================================

local function unpackFiniteNonZeroF64(lo: number, hi: number): (number, number, number, number)
	local sign: number = bit32.rshift(hi, 31)
	local rawExp: number = bit32.band(bit32.rshift(hi, 20), 0x7FF)
	local fracHi: number = bit32.band(hi, 0x000FFFFF)
	if rawExp == 0 then
		-- Normalize subnormal so bit 52 (bit 20 of hi limb) is 1
		local lz: number = Int64.clz64(lo, fracHi)
		-- Bit 52 corresponds to clz64 == 11
		local shift: number = lz - 11
		local nlo: number, nhi: number = Int64.shl64(lo, fracHi, shift)
		return sign, 1 - 1023 - 52 - shift, nlo, nhi
	else
		return sign, rawExp - 1023 - 52, lo, bit32.bor(fracHi, 0x00100000)
	end
end

local function clz128(x0: number, x1: number, x2: number, x3: number): number
	if x3 ~= 0 then
		return bit32.countlz(x3)
	elseif x2 ~= 0 then
		return 32 + bit32.countlz(x2)
	elseif x1 ~= 0 then
		return 64 + bit32.countlz(x1)
	else
		return 96 + bit32.countlz(x0)
	end
end

local function shl128Small(x0: number, x1: number, x2: number, x3: number, s: number): (number, number, number, number)
	-- 0 <= s < 32
	if s == 0 then
		return x0, x1, x2, x3
	end
	local inv: number = 32 - s
	return bit32.lshift(x0, s),
		bit32.bor(bit32.lshift(x1, s), bit32.rshift(x0, inv)),
		bit32.bor(bit32.lshift(x2, s), bit32.rshift(x1, inv)),
		bit32.bor(bit32.lshift(x3, s), bit32.rshift(x2, inv))
end

local function shl128(x0: number, x1: number, x2: number, x3: number, s: number): (number, number, number, number)
	if s <= 0 then
		return x0, x1, x2, x3
	elseif s >= 128 then
		return 0, 0, 0, 0
	end
	while s >= 32 do
		x0, x1, x2, x3 = 0, x0, x1, x2
		s -= 32
	end
	return shl128Small(x0, x1, x2, x3, s)
end

local function shr128Sticky(x0: number, x1: number, x2: number, x3: number, s: number): (number, number, number, number)
	if s <= 0 then
		return x0, x1, x2, x3
	end
	if s >= 128 then
		local nz: number = if (x0 ~= 0 or x1 ~= 0 or x2 ~= 0 or x3 ~= 0) then 1 else 0
		return nz, 0, 0, 0
	end
	local sticky: number = 0
	while s >= 32 do
		if x0 ~= 0 then
			sticky = 1
		end
		x0, x1, x2, x3 = x1, x2, x3, 0
		s -= 32
	end
	if s > 0 then
		local mask: number = bit32.lshift(1, s) - 1
		if bit32.band(x0, mask) ~= 0 then
			sticky = 1
		end
		local inv: number = 32 - s
		x0 = bit32.bor(bit32.rshift(x0, s), bit32.lshift(x1, inv))
		x1 = bit32.bor(bit32.rshift(x1, s), bit32.lshift(x2, inv))
		x2 = bit32.bor(bit32.rshift(x2, s), bit32.lshift(x3, inv))
		x3 = bit32.rshift(x3, s)
	end
	x0 = bit32.bor(x0, sticky)
	return x0, x1, x2, x3
end

local function add128(
	a0: number,
	a1: number,
	a2: number,
	a3: number,
	b0: number,
	b1: number,
	b2: number,
	b3: number
): (number, number, number, number)
	local s0: number = a0 + b0
	local c0: number = if s0 >= TWO32 then 1 else 0
	if c0 == 1 then
		s0 -= TWO32
	end
	local s1: number = a1 + b1 + c0
	local c1: number = if s1 >= TWO32 then 1 else 0
	if c1 == 1 then
		s1 -= TWO32
	end
	local s2: number = a2 + b2 + c1
	local c2: number = if s2 >= TWO32 then 1 else 0
	if c2 == 1 then
		s2 -= TWO32
	end
	local s3: number = (a3 + b3 + c2) % TWO32
	return s0, s1, s2, s3
end

local function sub128(
	a0: number,
	a1: number,
	a2: number,
	a3: number,
	b0: number,
	b1: number,
	b2: number,
	b3: number
): (number, number, number, number)
	local d0: number = a0 - b0
	local bw0: number = if d0 < 0 then 1 else 0
	if bw0 == 1 then
		d0 += TWO32
	end
	local d1: number = a1 - b1 - bw0
	local bw1: number = if d1 < 0 then 1 else 0
	if bw1 == 1 then
		d1 += TWO32
	end
	local d2: number = a2 - b2 - bw1
	local bw2: number = if d2 < 0 then 1 else 0
	if bw2 == 1 then
		d2 += TWO32
	end
	local d3: number = a3 - b3 - bw2
	if d3 < 0 then
		d3 += TWO32
	end
	return d0, d1, d2, d3
end

local function cmp128(
	a0: number,
	a1: number,
	a2: number,
	a3: number,
	b0: number,
	b1: number,
	b2: number,
	b3: number
): number
	if a3 ~= b3 then
		return if a3 < b3 then -1 else 1
	elseif a2 ~= b2 then
		return if a2 < b2 then -1 else 1
	elseif a1 ~= b1 then
		return if a1 < b1 then -1 else 1
	elseif a0 ~= b0 then
		return if a0 < b0 then -1 else 1
	end
	return 0
end

local function fpProcessNaNs3F64(
	clo: number,
	chi: number,
	alo: number,
	ahi: number,
	blo: number,
	bhi: number
): (number, number)
	if Float754.isSignalingNaNF64Bits(clo, chi) then
		return clo, bit32.bor(chi, 0x00080000)
	elseif Float754.isSignalingNaNF64Bits(alo, ahi) then
		return alo, bit32.bor(ahi, 0x00080000)
	elseif Float754.isSignalingNaNF64Bits(blo, bhi) then
		return blo, bit32.bor(bhi, 0x00080000)
	end
	local aAbsHi: number = bit32.band(ahi, 0x7FFFFFFF)
	local bAbsHi: number = bit32.band(bhi, 0x7FFFFFFF)
	local aZero: boolean = aAbsHi == 0 and alo == 0
	local bZero: boolean = bAbsHi == 0 and blo == 0
	local aInf: boolean = aAbsHi == 0x7FF00000 and alo == 0
	local bInf: boolean = bAbsHi == 0x7FF00000 and blo == 0
	if (aZero and bInf) or (aInf and bZero) then
		return 0x00000000, 0x7FF80000
	end
	if Float754.isNaNF64Bits(clo, chi) then
		return clo, bit32.bor(chi, 0x00080000)
	elseif Float754.isNaNF64Bits(alo, ahi) then
		return alo, bit32.bor(ahi, 0x00080000)
	else
		return blo, bit32.bor(bhi, 0x00080000)
	end
end

local function roundPack128ToF64(
	sign: number,
	expLsb: number,
	r0: number,
	r1: number,
	r2: number,
	r3: number
): (number, number)
	-- Value is (-1)^sign * R * 2^expLsb, R > 0
	local lz: number = clz128(r0, r1, r2, r3)
	local msbIdx: number = 127 - lz
	local unbiasedExp: number = expLsb + msbIdx

	if unbiasedExp > 1023 then
		return 0x00000000, bit32.bor(bit32.lshift(sign, 31), 0x7FF00000)
	end

	-- Place MSB at bit 125 so the 53-bit significand occupies bits [125..73],
	-- round bit (0.5 ULP) is bit 72 (bit 8 of r2), and sticky bits are bits [71..0].
	local shiftTo125: number = 125 - msbIdx
	if shiftTo125 > 0 then
		r0, r1, r2, r3 = shl128(r0, r1, r2, r3, shiftTo125)
	elseif shiftTo125 < 0 then
		r0, r1, r2, r3 = shr128Sticky(r0, r1, r2, r3, -shiftTo125)
	end

	local biasedExp: number = unbiasedExp + 1023
	if biasedExp <= 0 then
		-- Subnormal / underflow: shift right by (1 - biasedExp) with sticky preservation
		local subShift: number = 1 - biasedExp
		r0, r1, r2, r3 = shr128Sticky(r0, r1, r2, r3, subShift)
		biasedExp = 0
	end

	-- Extract 53-bit significand from bits [125..73]:
	-- bit 73 is bit 9 of r2; bit 125 is bit 29 of r3
	local mantLo: number = bit32.bor(bit32.rshift(r2, 9), bit32.lshift(r3, 23))
	local mantHi: number = bit32.rshift(r3, 9) -- bits [20..0], where bit 20 is implicit 1 if normal

	local roundBit: number = bit32.band(bit32.rshift(r2, 8), 1)
	local sticky: boolean = (bit32.band(r2, 0xFF) ~= 0) or (r1 ~= 0) or (r0 ~= 0)

	if roundBit == 1 and (sticky or bit32.band(mantLo, 1) == 1) then
		mantLo, mantHi = Int64.add64(mantLo, mantHi, 1, 0)
		if biasedExp == 0 then
			-- Subnormal rounded up into smallest normal (bit 20 of mantHi became 1)
			if bit32.band(mantHi, 0x00100000) ~= 0 then
				biasedExp = 1
			end
		elseif bit32.band(mantHi, 0x00200000) ~= 0 then
			-- Carry out of bit 52 -> increment exponent
			mantLo, mantHi = Int64.shr64(mantLo, mantHi, 1)
			biasedExp += 1
			if biasedExp >= 0x7FF then
				return 0x00000000, bit32.bor(bit32.lshift(sign, 31), 0x7FF00000)
			end
		end
	end

	if biasedExp == 0 and mantLo == 0 and mantHi == 0 then
		return 0x00000000, bit32.lshift(sign, 31)
	end

	local outHi: number = bit32.bor(
		bit32.lshift(sign, 31),
		bit32.lshift(biasedExp, 20),
		bit32.band(mantHi, 0x000FFFFF)
	)
	return mantLo, outHi
end

function Float754.fmaF64Bits(
	alo: number,
	ahi: number,
	blo: number,
	bhi: number,
	clo: number,
	chi: number
): (number, number)
	if
		Float754.isNaNF64Bits(alo, ahi)
		or Float754.isNaNF64Bits(blo, bhi)
		or Float754.isNaNF64Bits(clo, chi)
	then
		return fpProcessNaNs3F64(clo, chi, alo, ahi, blo, bhi)
	end

	local aAbsHi: number = bit32.band(ahi, 0x7FFFFFFF)
	local bAbsHi: number = bit32.band(bhi, 0x7FFFFFFF)
	local cAbsHi: number = bit32.band(chi, 0x7FFFFFFF)
	local aZero: boolean = aAbsHi == 0 and alo == 0
	local bZero: boolean = bAbsHi == 0 and blo == 0
	local cZero: boolean = cAbsHi == 0 and clo == 0
	local aInf: boolean = aAbsHi == 0x7FF00000 and alo == 0
	local bInf: boolean = bAbsHi == 0x7FF00000 and blo == 0
	local cInf: boolean = cAbsHi == 0x7FF00000 and clo == 0

	local pSign: number = bit32.bxor(bit32.rshift(ahi, 31), bit32.rshift(bhi, 31))
	local cSign: number = bit32.rshift(chi, 31)

	if aInf or bInf then
		if aZero or bZero then
			return 0x00000000, 0x7FF80000 -- 0 * Inf -> default qNaN
		end
		if cInf and pSign ~= cSign then
			return 0x00000000, 0x7FF80000 -- Inf + (-Inf) -> default qNaN
		end
		return 0x00000000, bit32.bor(bit32.lshift(pSign, 31), 0x7FF00000)
	end
	if cInf then
		return clo, chi
	end
	if aZero or bZero then
		if cZero then
			return 0x00000000, bit32.lshift(bit32.band(pSign, cSign), 31)
		end
		return clo, chi
	end

	-- Finite non-zero a, b
	local sa: number, ea: number, malo: number, mahi: number = unpackFiniteNonZeroF64(alo, ahi)
	local sb: number, eb: number, mblo: number, mbhi: number = unpackFiniteNonZeroF64(blo, bhi)
	local prodSign: number = bit32.bxor(sa, sb)
	local prodExp: number = ea + eb

	-- Exact 106-bit product P = Ma * Mb (MSB at bit 104 or 105)
	local p0: number, p1: number, p2: number, p3: number = Int64.mul64To128(malo, mahi, mblo, mbhi)
	if cZero then
		return roundPack128ToF64(prodSign, prodExp, p0, p1, p2, p3)
	end

	-- Normalize P so its MSB sits at bit 125
	local pShift: number = 125 - (127 - clz128(p0, p1, p2, p3))
	p0, p1, p2, p3 = shl128(p0, p1, p2, p3, pShift)
	prodExp -= pShift

	-- Unpack c (MSB at bit 52) and shift left by 73 so its MSB also sits at bit 125
	local sc: number, ec: number, mclo: number, mchi: number = unpackFiniteNonZeroF64(clo, chi)
	local c0: number, c1: number, c2: number, c3: number = shl128(mclo, mchi, 0, 0, 73)
	local cExp: number = ec - 73

	-- Order (A, expA, signA) and (B, expB, signB) so expA >= expB (with magnitude tie-break if expA == expB)
	local a0: number, a1: number, a2: number, a3: number = p0, p1, p2, p3
	local b0: number, b1: number, b2: number, b3: number = c0, c1, c2, c3
	local expA: number, expB: number = prodExp, cExp
	local signA: number, signB: number = prodSign, sc

	if expA < expB or (expA == expB and cmp128(a0, a1, a2, a3, b0, b1, b2, b3) < 0) then
		a0, a1, a2, a3, b0, b1, b2, b3 = b0, b1, b2, b3, a0, a1, a2, a3
		expA, expB = expB, expA
		signA, signB = signB, signA
	end

	local delta: number = expA - expB
	if delta > 0 then
		b0, b1, b2, b3 = shr128Sticky(b0, b1, b2, b3, delta)
	end

	local r0: number, r1: number, r2: number, r3: number
	if signA == signB then
		r0, r1, r2, r3 = add128(a0, a1, a2, a3, b0, b1, b2, b3)
	else
		if cmp128(a0, a1, a2, a3, b0, b1, b2, b3) == 0 then
			-- Exact cancellation under round-to-nearest-even -> +0.0
			return 0x00000000, 0x00000000
		end
		r0, r1, r2, r3 = sub128(a0, a1, a2, a3, b0, b1, b2, b3)
	end

	return roundPack128ToF64(signA, expA, r0, r1, r2, r3)
end

-- ============================================================================
-- Exact AArch64 3-Source Scalar Floating-Point Instruction Helpers
-- Note ARMv8 operand convention `(Rn, Rm, Ra)`:
--   FMADD  Rd =  Ra + Rn * Rm
--   FMSUB  Rd =  Ra + (-Rn) * Rm
--   FNMADD Rd = -Ra + (-Rn) * Rm
--   FNMSUB Rd = -Ra + Rn * Rm
-- ============================================================================

function Float754.aarch64FmaddF32(rnBits: number, rmBits: number, raBits: number): number
	return Float754.fmaF32Bits(rnBits, rmBits, raBits)
end

function Float754.aarch64FmsubF32(rnBits: number, rmBits: number, raBits: number): number
	return Float754.fmaF32Bits(bit32.bxor(rnBits, 0x80000000), rmBits, raBits)
end

function Float754.aarch64FnmaddF32(rnBits: number, rmBits: number, raBits: number): number
	return Float754.fmaF32Bits(bit32.bxor(rnBits, 0x80000000), rmBits, bit32.bxor(raBits, 0x80000000))
end

function Float754.aarch64FnmsubF32(rnBits: number, rmBits: number, raBits: number): number
	return Float754.fmaF32Bits(rnBits, rmBits, bit32.bxor(raBits, 0x80000000))
end

-- ARMv8 ASIMD `FMLS Vd.4S, Vn.4S, Vm.4S` lane operation: `acc + (-a) * b` single-rounded.
-- Verified live on Unicorn ARM64: ARMv8 executes `FPNeg(a)` (flipping sign bit even on NaNs)
-- BEFORE `FPMulAdd(acc, -a, b)`, matching `fmaF32Bits(bxor(aBits, 0x80000000), bBits, accBits)`.
function Float754.aarch64FmlsF32(accBits: number, aBits: number, bBits: number): number
	return Float754.fmaF32Bits(bit32.bxor(aBits, 0x80000000), bBits, accBits)
end

function Float754.aarch64FmaddF64(
	rnLo: number,
	rnHi: number,
	rmLo: number,
	rmHi: number,
	raLo: number,
	raHi: number
): (number, number)
	return Float754.fmaF64Bits(rnLo, rnHi, rmLo, rmHi, raLo, raHi)
end

function Float754.aarch64FmsubF64(
	rnLo: number,
	rnHi: number,
	rmLo: number,
	rmHi: number,
	raLo: number,
	raHi: number
): (number, number)
	return Float754.fmaF64Bits(rnLo, bit32.bxor(rnHi, 0x80000000), rmLo, rmHi, raLo, raHi)
end

function Float754.aarch64FnmaddF64(
	rnLo: number,
	rnHi: number,
	rmLo: number,
	rmHi: number,
	raLo: number,
	raHi: number
): (number, number)
	return Float754.fmaF64Bits(
		rnLo,
		bit32.bxor(rnHi, 0x80000000),
		rmLo,
		rmHi,
		raLo,
		bit32.bxor(raHi, 0x80000000)
	)
end

function Float754.aarch64FnmsubF64(
	rnLo: number,
	rnHi: number,
	rmLo: number,
	rmHi: number,
	raLo: number,
	raHi: number
): (number, number)
	return Float754.fmaF64Bits(rnLo, rnHi, rmLo, rmHi, raLo, bit32.bxor(raHi, 0x80000000))
end

-- ============================================================================
-- Exact ARMv8 `FCMP Sn, Sm` / `FCMP Sn, #0.0` NZCV Flags & Branch Predicates
-- ============================================================================

-- Zero-buffer exact IEEE-754 binary32 total-order key for non-NaN bit patterns (`+0.0 == -0.0 -> 0x80000000`):
--   -Inf .. -min_sub -> [0x007FFFFF .. 0x7FFFFFFE]
--   -0.0 / +0.0      ->  0x80000000
--   +min_sub .. +Inf -> [0x80000001 .. 0xFF800000]
local function f32OrdKey(u: number): number
	if bit32.band(u, 0x7FFFFFFF) == 0 then
		return 0x80000000
	end
	if u >= 0x80000000 then
		return bit32.bnot(u)
	end
	return bit32.bor(u, 0x80000000)
end

-- Returns `(N, Z, C, V)` matching ARMv8 `FPCompare(a, b)`:
--   Unordered (any NaN): `N=false, Z=false, C=true,  V=true`  (NZCV=0011)
--   Equal (`+0 == -0`) : `N=false, Z=true,  C=true,  V=false` (NZCV=0110)
--   Less (`a < b`)     : `N=true,  Z=false, C=false, V=false` (NZCV=1000)
--   Greater (`a > b`)  : `N=false, Z=false, C=true,  V=false` (NZCV=0010)
function Float754.aarch64FcmpF32NZCV(aBits: number, bBits: number): (boolean, boolean, boolean, boolean)
	local a: number = bit32.band(aBits, 0xFFFFFFFF)
	local b: number = bit32.band(bBits, 0xFFFFFFFF)
	local au: number = bit32.band(a, 0x7FFFFFFF)
	local bu: number = bit32.band(b, 0x7FFFFFFF)
	if au > 0x7F800000 or bu > 0x7F800000 then
		return false, false, true, true
	end
	local ka: number = if au == 0 then 0x80000000 elseif a >= 0x80000000 then bit32.bnot(a) else bit32.bor(a, 0x80000000)
	local kb: number = if bu == 0 then 0x80000000 elseif b >= 0x80000000 then bit32.bnot(b) else bit32.bor(b, 0x80000000)
	if ka == kb then
		return false, true, true, false
	elseif ka < kb then
		return true, false, false, false
	else
		return false, false, true, false
	end
end

-- Auto-Lifter v15 direct 1-call zero-buffer ARMv8 `FCMP S` + `B.<cc>` condition predicates
-- (100% bit-exact match with ARMv8 NZCV truth table across +0/-0/+-Inf/qNaN/sNaN):
function Float754.fcmp32Eq(aBits: number, bBits: number): boolean
	local a: number = bit32.band(aBits, 0xFFFFFFFF)
	local b: number = bit32.band(bBits, 0xFFFFFFFF)
	local au: number = bit32.band(a, 0x7FFFFFFF)
	local bu: number = bit32.band(b, 0x7FFFFFFF)
	if au > 0x7F800000 or bu > 0x7F800000 then
		return false
	end
	return (a == b) or (au == 0 and bu == 0)
end

function Float754.fcmp32Ne(aBits: number, bBits: number): boolean
	local a: number = bit32.band(aBits, 0xFFFFFFFF)
	local b: number = bit32.band(bBits, 0xFFFFFFFF)
	local au: number = bit32.band(a, 0x7FFFFFFF)
	local bu: number = bit32.band(b, 0x7FFFFFFF)
	if au > 0x7F800000 or bu > 0x7F800000 then
		return true
	end
	return (a ~= b) and not (au == 0 and bu == 0)
end

function Float754.fcmp32Gt(aBits: number, bBits: number): boolean
	local a: number = bit32.band(aBits, 0xFFFFFFFF)
	local b: number = bit32.band(bBits, 0xFFFFFFFF)
	if bit32.band(a, 0x7FFFFFFF) > 0x7F800000 or bit32.band(b, 0x7FFFFFFF) > 0x7F800000 then
		return false
	end
	return f32OrdKey(a) > f32OrdKey(b)
end

function Float754.fcmp32Ge(aBits: number, bBits: number): boolean
	local a: number = bit32.band(aBits, 0xFFFFFFFF)
	local b: number = bit32.band(bBits, 0xFFFFFFFF)
	if bit32.band(a, 0x7FFFFFFF) > 0x7F800000 or bit32.band(b, 0x7FFFFFFF) > 0x7F800000 then
		return false
	end
	return f32OrdKey(a) >= f32OrdKey(b)
end

function Float754.fcmp32Lt(aBits: number, bBits: number): boolean
	local a: number = bit32.band(aBits, 0xFFFFFFFF)
	local b: number = bit32.band(bBits, 0xFFFFFFFF)
	if bit32.band(a, 0x7FFFFFFF) > 0x7F800000 or bit32.band(b, 0x7FFFFFFF) > 0x7F800000 then
		return true
	end
	return f32OrdKey(a) < f32OrdKey(b)
end

function Float754.fcmp32Le(aBits: number, bBits: number): boolean
	local a: number = bit32.band(aBits, 0xFFFFFFFF)
	local b: number = bit32.band(bBits, 0xFFFFFFFF)
	if bit32.band(a, 0x7FFFFFFF) > 0x7F800000 or bit32.band(b, 0x7FFFFFFF) > 0x7F800000 then
		return true
	end
	return f32OrdKey(a) <= f32OrdKey(b)
end

function Float754.fcmp32Hi(aBits: number, bBits: number): boolean
	local a: number = bit32.band(aBits, 0xFFFFFFFF)
	local b: number = bit32.band(bBits, 0xFFFFFFFF)
	if bit32.band(a, 0x7FFFFFFF) > 0x7F800000 or bit32.band(b, 0x7FFFFFFF) > 0x7F800000 then
		return true
	end
	return f32OrdKey(a) > f32OrdKey(b)
end

function Float754.fcmp32Hs(aBits: number, bBits: number): boolean
	local a: number = bit32.band(aBits, 0xFFFFFFFF)
	local b: number = bit32.band(bBits, 0xFFFFFFFF)
	if bit32.band(a, 0x7FFFFFFF) > 0x7F800000 or bit32.band(b, 0x7FFFFFFF) > 0x7F800000 then
		return true
	end
	return f32OrdKey(a) >= f32OrdKey(b)
end
Float754.fcmp32Cs = Float754.fcmp32Hs

function Float754.fcmp32Lo(aBits: number, bBits: number): boolean
	local a: number = bit32.band(aBits, 0xFFFFFFFF)
	local b: number = bit32.band(bBits, 0xFFFFFFFF)
	if bit32.band(a, 0x7FFFFFFF) > 0x7F800000 or bit32.band(b, 0x7FFFFFFF) > 0x7F800000 then
		return false
	end
	return f32OrdKey(a) < f32OrdKey(b)
end
Float754.fcmp32Cc = Float754.fcmp32Lo

function Float754.fcmp32Ls(aBits: number, bBits: number): boolean
	local a: number = bit32.band(aBits, 0xFFFFFFFF)
	local b: number = bit32.band(bBits, 0xFFFFFFFF)
	if bit32.band(a, 0x7FFFFFFF) > 0x7F800000 or bit32.band(b, 0x7FFFFFFF) > 0x7F800000 then
		return false
	end
	return f32OrdKey(a) <= f32OrdKey(b)
end

Float754.fcmp32Mi = Float754.fcmp32Lo
Float754.fcmp32Pl = Float754.fcmp32Hs

function Float754.fcmp32Vs(aBits: number, bBits: number): boolean
	return bit32.band(aBits, 0x7FFFFFFF) > 0x7F800000 or bit32.band(bBits, 0x7FFFFFFF) > 0x7F800000
end

function Float754.fcmp32Vc(aBits: number, bBits: number): boolean
	return bit32.band(aBits, 0x7FFFFFFF) <= 0x7F800000 and bit32.band(bBits, 0x7FFFFFFF) <= 0x7F800000
end

-- ARMv8 `B.GT`: `Z == 0 and N == V` (true iff `a > b`, false on NaN)
function Float754.aarch64FcmpGtF32(aBits: number, bBits: number): boolean
	local n: boolean, z: boolean, _c: boolean, v: boolean = Float754.aarch64FcmpF32NZCV(aBits, bBits)
	return (not z) and (n == v)
end

-- ARMv8 `B.LE`: `Z == 1 or N ~= V` (true iff `a <= b` OR unordered/NaN!)
function Float754.aarch64FcmpLeF32(aBits: number, bBits: number): boolean
	local n: boolean, z: boolean, _c: boolean, v: boolean = Float754.aarch64FcmpF32NZCV(aBits, bBits)
	return z or (n ~= v)
end

-- ARMv8 `B.GE`: `N == V` (true iff `a >= b`, false on NaN)
function Float754.aarch64FcmpGeF32(aBits: number, bBits: number): boolean
	local n: boolean, _z: boolean, _c: boolean, v: boolean = Float754.aarch64FcmpF32NZCV(aBits, bBits)
	return n == v
end

-- ARMv8 `B.LT`: `N ~= V` (true iff `a < b` OR unordered/NaN)
function Float754.aarch64FcmpLtF32(aBits: number, bBits: number): boolean
	local n: boolean, _z: boolean, _c: boolean, v: boolean = Float754.aarch64FcmpF32NZCV(aBits, bBits)
	return n ~= v
end

-- ARMv8 `B.EQ`: `Z == 1` (true iff `a == b`, false on NaN)
function Float754.aarch64FcmpEqF32(aBits: number, bBits: number): boolean
	local _n: boolean, z: boolean, _c: boolean, _v: boolean = Float754.aarch64FcmpF32NZCV(aBits, bBits)
	return z
end

-- ARMv8 `MI` condition (`FCSEL ..., mi` / `B.MI`): `N == 1` (true iff `a < b`, strictly FALSE on NaN!)
function Float754.aarch64FcmpMiF32(aBits: number, bBits: number): boolean
	local n: boolean, _z: boolean, _c: boolean, _v: boolean = Float754.aarch64FcmpF32NZCV(aBits, bBits)
	return n
end

-- ARMv8 `PL` condition (`B.PL` / `FCSEL ..., pl`): `N == 0` (true iff `a >= b` OR unordered/NaN!)
function Float754.aarch64FcmpPlF32(aBits: number, bBits: number): boolean
	local n: boolean, _z: boolean, _c: boolean, _v: boolean = Float754.aarch64FcmpF32NZCV(aBits, bBits)
	return not n
end

-- ARMv8 `VS` condition (`B.VS`): `V == 1` (true iff unordered, i.e., either operand is NaN!)
function Float754.aarch64FcmpVsF32(aBits: number, bBits: number): boolean
	local _n: boolean, _z: boolean, _c: boolean, v: boolean = Float754.aarch64FcmpF32NZCV(aBits, bBits)
	return v
end

-- ARMv8 `FABS Sd, Sn`: pure bit-31 clear; clears sign on `-0.0`, `-Inf`, `-qNaN`, `-sNaN` without quieting `sNaN`!
function Float754.absF32Bits(aBits: number): number
	return bit32.band(aBits, 0x7FFFFFFF)
end

-- ARMv8 `FCSEL Sd, Sn, Sm, cond`: bitwise select preserving exact sign/NaN payload bits
function Float754.aarch64FcselF32(cond: boolean, trueBits: number, falseBits: number): number
	return if cond then bit32.band(trueBits, 0xFFFFFFFF) else bit32.band(falseBits, 0xFFFFFFFF)
end

-- Evaluates an ARMv8 condition code on explicit `(N, Z, C, V)` flags.
function Float754.aarch64CondHolds(n: boolean, z: boolean, c: boolean, v: boolean, cond: string): boolean
	if cond == "eq" then
		return z
	elseif cond == "ne" then
		return not z
	elseif cond == "cs" or cond == "hs" then
		return c
	elseif cond == "cc" or cond == "lo" then
		return not c
	elseif cond == "mi" then
		return n
	elseif cond == "pl" then
		return not n
	elseif cond == "vs" then
		return v
	elseif cond == "vc" then
		return not v
	elseif cond == "hi" then
		return c and (not z)
	elseif cond == "ls" then
		return (not c) or z
	elseif cond == "ge" then
		return n == v
	elseif cond == "lt" then
		return n ~= v
	elseif cond == "gt" then
		return (not z) and (n == v)
	elseif cond == "le" then
		return z or (n ~= v)
	end
	error("Unsupported ARMv8 condition code: " .. cond)
end

-- ARMv8 `FCCMP Sn, Sm, #nzcvImm4, cond`:
-- If `cond` holds on prior `(n, z, c, v)`, evaluates `FCMP(aBits, bBits)`;
-- otherwise sets `(N, Z, C, V)` directly from the 4-bit immediate `nzcvImm4` (`8=N, 4=Z, 2=C, 1=V`).
function Float754.aarch64FccmpF32NZCV(
	n: boolean,
	z: boolean,
	c: boolean,
	v: boolean,
	cond: string,
	aBits: number,
	bBits: number,
	nzcvImm4: number
): (boolean, boolean, boolean, boolean)
	if Float754.aarch64CondHolds(n, z, c, v, cond) then
		return Float754.aarch64FcmpF32NZCV(aBits, bBits)
	end
	return bit32.band(nzcvImm4, 8) ~= 0,
		bit32.band(nzcvImm4, 4) ~= 0,
		bit32.band(nzcvImm4, 2) ~= 0,
		bit32.band(nzcvImm4, 1) ~= 0
end

-- ============================================================================
-- Exact ARMv8 Hardware Newton-Raphson Estimates & Fused Steps (`FPCR=0`)
--   FRECPE  : Architectural 256-entry `RecipEstimate` (incl. subnormal 2^-128..2^-126 & exp 253..254)
--   FRECPS  : Fused `2.0 + (-a) * b` (`0 * Inf -> +2.0`, negates `op1` prior to `FPProcessNaNs`)
--   FRSQRTE : Architectural 256-bucket (128 even + 128 odd exp) `RecipSqrtEstimate` (512 parity-indexed)
--   FRSQRTS : Fused `(3.0 + (-a) * b) * 0.5` (`0 * Inf -> +1.5`, negates `op1` prior to `FPProcessNaNs`,
--             exact Boldo-Melquiond Round-to-Odd before exact `* 0.5` scaling)
-- Verified live against Unicorn 2.1.4 ARM64 with 0 mismatches across all buckets & corner cases.
-- ============================================================================

local RECIP_EST_LUT: { number } = table.create(256)
for i = 0, 255 do
	local a: number = 256 + i
	local b: number = 524288 // (a * 2 + 1)
	RECIP_EST_LUT[i + 1] = bit32.rshift(b + 1, 1) -- in [256..511]
end

local RSQRT_EST_EVEN_LUT: { number } = table.create(128)
local RSQRT_EST_ODD_LUT: { number } = table.create(128)
for idx7 = 0, 127 do
	local aEven: number = (128 + idx7) * 2 + 1
	local bEven: number = 512
	while aEven * (bEven + 1) * (bEven + 1) < 268435456 do
		bEven += 1
	end
	RSQRT_EST_EVEN_LUT[idx7 + 1] = bit32.rshift(bEven + 1, 1) -- in [256..511]

	local aOdd: number = (256 + idx7 * 2 + 1) * 2
	local bOdd: number = 512
	while aOdd * (bOdd + 1) * (bOdd + 1) < 268435456 do
		bOdd += 1
	end
	RSQRT_EST_ODD_LUT[idx7 + 1] = bit32.rshift(bOdd + 1, 1) -- in [256..511]
end

function Float754.aarch64FrecpeF32Bits(aBits: number): number
	local signBit: number = bit32.band(aBits, 0x80000000)
	local exp: number = bit32.band(bit32.rshift(aBits, 23), 0xFF)
	local frac: number = bit32.band(aBits, 0x007FFFFF)
	if exp == 0xFF then
		if frac ~= 0 then
			return bit32.bor(aBits, 0x00400000)
		end
		return signBit -- +-Inf -> +-0.0
	end
	local idx8: number
	local effExp: number
	if exp == 0 then
		if frac < 0x00200000 then
			return bit32.bor(signBit, 0x7F800000) -- +-0 or |x| < 2^-128 -> +-Inf
		elseif frac < 0x00400000 then
			idx8 = bit32.band(bit32.rshift(frac, 13), 0xFF)
			effExp = -1
		else
			idx8 = bit32.band(bit32.rshift(frac, 14), 0xFF)
			effExp = 0
		end
	else
		idx8 = bit32.rshift(frac, 15)
		effExp = exp
	end
	local est: number = RECIP_EST_LUT[idx8 + 1]
	local outExp: number = 253 - effExp
	if outExp > 0 then
		return bit32.bor(signBit, bit32.lshift(outExp, 23), bit32.lshift(est - 256, 15))
	elseif outExp == 0 then
		return bit32.bor(signBit, bit32.lshift(est, 14))
	else
		return bit32.bor(signBit, bit32.lshift(est, 13))
	end
end

function Float754.aarch64FrecpsF32Bits(aBits: number, bBits: number): number
	local op1: number = bit32.bxor(aBits, 0x80000000)
	local aAbs: number = bit32.band(op1, 0x7FFFFFFF)
	local bAbs: number = bit32.band(bBits, 0x7FFFFFFF)
	if aAbs > 0x7F800000 or bAbs > 0x7F800000 then
		return fpProcessNaNs2F32(op1, bBits)
	end
	if (aAbs == 0 and bAbs == 0x7F800000) or (aAbs == 0x7F800000 and bAbs == 0) then
		return 0x40000000 -- ARMv8 FPRecipStepFused: 0 * Inf -> +2.0
	end
	return Float754.fmaF32Bits(op1, bBits, 0x40000000)
end

function Float754.aarch64FrsqrteF32Bits(aBits: number): number
	local signBit: number = bit32.band(aBits, 0x80000000)
	local exp: number = bit32.band(bit32.rshift(aBits, 23), 0xFF)
	local frac: number = bit32.band(aBits, 0x007FFFFF)
	if exp == 0xFF and frac ~= 0 then
		return bit32.bor(aBits, 0x00400000)
	end
	if exp == 0 and frac == 0 then
		return bit32.bor(signBit, 0x7F800000) -- +-0.0 -> +-Inf
	end
	if signBit ~= 0 then
		return 0x7FC00000 -- negative non-zero (incl. -Inf) -> ARMv8 Default NaN
	end
	if exp == 0xFF then
		return 0x00000000 -- +Inf -> +0.0
	end
	local effExp: number
	local idx7: number
	if exp == 0 then
		local lz: number = bit32.countlz(frac)
		local shift: number = lz - 8 -- bit 23 corresponds to clz == 8
		local normM: number = bit32.lshift(frac, shift)
		effExp = 1 - shift
		idx7 = bit32.band(bit32.rshift(normM, 16), 0x7F)
	else
		effExp = exp
		idx7 = bit32.band(bit32.rshift(frac, 16), 0x7F)
	end
	local est: number
	if (effExp % 2) ~= 0 then
		est = RSQRT_EST_EVEN_LUT[idx7 + 1]
	else
		est = RSQRT_EST_ODD_LUT[idx7 + 1]
	end
	local outExp: number = (380 - effExp) // 2
	return bit32.bor(bit32.lshift(outExp, 23), bit32.lshift(est - 256, 15))
end

function Float754.aarch64FrsqrtsF32Bits(aBits: number, bBits: number): number
	local op1: number = bit32.bxor(aBits, 0x80000000)
	local aAbs: number = bit32.band(op1, 0x7FFFFFFF)
	local bAbs: number = bit32.band(bBits, 0x7FFFFFFF)
	if aAbs > 0x7F800000 or bAbs > 0x7F800000 then
		return fpProcessNaNs2F32(op1, bBits)
	end
	if (aAbs == 0 and bAbs == 0x7F800000) or (aAbs == 0x7F800000 and bAbs == 0) then
		return 0x3FC00000 -- ARMv8 FPRSqrtStepFused: 0 * Inf -> +1.5
	end
	local pSign: number = bit32.bxor(bit32.rshift(op1, 31), bit32.rshift(bBits, 31))
	if aAbs == 0x7F800000 or bAbs == 0x7F800000 then
		return bit32.bor(bit32.lshift(pSign, 31), 0x7F800000)
	end
	if aAbs == 0 or bAbs == 0 then
		return 0x3FC00000 -- (3.0 + 0.0) * 0.5 = +1.5
	end
	local p: number = Float754.f32FromBits(op1) * Float754.f32FromBits(bBits)
	local hi: number = p + 3.0
	local v: number = hi - p
	local err: number = (p - (hi - v)) + (3.0 - v)
	if err ~= 0.0 and hi ~= 0.0 then
		local hlo: number, hhi: number = Float754.f64ToBits(hi)
		if bit32.band(hlo, 1) == 0 and bit32.band(hhi, 0x7FF00000) ~= 0x7FF00000 then
			local sameSign: boolean = (hi > 0.0) == (err > 0.0)
			if sameSign then
				hlo, hhi = Int64.add64(hlo, hhi, 1, 0)
			else
				hlo, hhi = Int64.sub64(hlo, hhi, 1, 0)
			end
			hi = Float754.f64FromBits(hlo, hhi)
		end
	end
	return Float754.f32ToBits(hi * 0.5)
end

-- ============================================================================
-- Bit-Exact IEEE-754 Binary32 `FSQRT` & Exact Remainder `fmodf`
-- ============================================================================

-- ARMv8 `FSQRT Sd, Sn`: Figueroa/Boldo-Melquiond theorem proves binary64 `math.sqrt`
-- rounded to binary32 has zero double-rounding across all 2^31 positive binary32 inputs.
function Float754.sqrtF32Bits(aBits: number): number
	local aAbs: number = bit32.band(aBits, 0x7FFFFFFF)
	if aAbs > 0x7F800000 then
		return bit32.bor(aBits, 0x00400000) -- ARMv8 FPProcessNaN: quietize sNaN, preserve qNaN sign & payload
	end
	if aAbs == 0 then
		return aBits -- sqrt(+0.0) = +0.0, sqrt(-0.0) = -0.0
	end
	if bit32.rshift(aBits, 31) == 1 then
		return 0x7FC00000 -- sqrt(negative) = ARMv8 Default NaN (never x86 0xFFC00000)
	end
	if aAbs == 0x7F800000 then
		return 0x7F800000 -- sqrt(+Inf) = +Inf
	end
	return Float754.f32ToBits(math.sqrt(Float754.f32FromBits(aBits)))
end

-- Exact IEEE-754 binary32 `fmodf(x, y) = x - trunc(x / y) * y` via exact integer binary long division
-- (zero floating-point rounding error; handles subnormals, huge exponent gaps, and `-0.0` sign of `x`).
function Float754.fmodF32Bits(xBits: number, yBits: number): number
	local xAbs: number = bit32.band(xBits, 0x7FFFFFFF)
	local yAbs: number = bit32.band(yBits, 0x7FFFFFFF)
	if xAbs > 0x7F800000 or yAbs > 0x7F800000 then
		-- ARMv8 FPProcessNaNs two-operand priority: sNaN(x) -> sNaN(y) -> qNaN(x) -> qNaN(y)
		if xAbs > 0x7F800000 and bit32.band(xBits, 0x00400000) == 0 then
			return bit32.bor(xBits, 0x00400000)
		end
		if yAbs > 0x7F800000 and bit32.band(yBits, 0x00400000) == 0 then
			return bit32.bor(yBits, 0x00400000)
		end
		if xAbs > 0x7F800000 then
			return bit32.bor(xBits, 0x00400000)
		end
		return bit32.bor(yBits, 0x00400000)
	end
	if xAbs == 0x7F800000 or yAbs == 0 then
		return 0x7FC00000 -- fmod(+-Inf, y) or fmod(x, +-0.0) -> ARMv8 Default NaN
	end
	local xSignBit: number = bit32.band(xBits, 0x80000000)
	if xAbs == 0 or yAbs == 0x7F800000 or xAbs < yAbs then
		return xBits
	end
	if xAbs == yAbs then
		return xSignBit
	end

	local xExp: number = bit32.rshift(xAbs, 23)
	local xFrac: number = bit32.band(xAbs, 0x007FFFFF)
	local yExp: number = bit32.rshift(yAbs, 23)
	local yFrac: number = bit32.band(yAbs, 0x007FFFFF)

	local mx: number = if xExp == 0 then xFrac else bit32.bor(xFrac, 0x00800000)
	local ex: number = if xExp == 0 then -126 else (xExp - 127)
	local my: number = if yExp == 0 then yFrac else bit32.bor(yFrac, 0x00800000)
	local ey: number = if yExp == 0 then -126 else (yExp - 127)

	local rem: number = mx % my
	for _ = 1, ex - ey do
		rem *= 2
		if rem >= my then
			rem -= my
		end
	end
	if rem == 0 then
		return xSignBit
	end
	if ey == -126 and rem < 0x00800000 then
		return bit32.bor(xSignBit, rem)
	end

	local lz: number = bit32.countlz(rem)
	local msb: number = 31 - lz
	local shift: number = 23 - msb
	if ey - shift >= -126 then
		rem = bit32.lshift(rem, shift)
		ey -= shift
		return bit32.bor(xSignBit, bit32.lshift(ey + 127, 23), bit32.band(rem, 0x007FFFFF))
	else
		local subShift: number = ey + 126
		rem = bit32.lshift(rem, subShift)
		return bit32.bor(xSignBit, rem)
	end
end

-- ============================================================================
-- Session-11 ARMv8 Integer <-> Float Conversions, FRINTA/M/P/Z/N,
-- Bitwise `FCVT D, S`, and ARMv8 `FMUL D` (`FPCR = 0`, verified live on Unicorn)
-- ============================================================================

-- ARMv8 `SCVTF Sd, Wn` / `SCVTF Sd, Sn`: signed 32-bit integer -> IEEE-754 binary32 (tie-to-even)
function Float754.scvtfF32FromI32Bits(wBits: number): number
	local s32: number = Int64.sext32(bit32.band(wBits, 0xFFFFFFFF))
	return Float754.f32ToBits(s32)
end

-- ARMv8 `UCVTF Sd, Wn` / `UCVTF Sd, Sn`: unsigned 32-bit integer -> IEEE-754 binary32 (tie-to-even)
function Float754.ucvtfF32FromU32Bits(wBits: number): number
	local u32: number = bit32.band(wBits, 0xFFFFFFFF)
	return Float754.f32ToBits(u32)
end

-- ARMv8 `FCVTZS Wd, Sn`: saturating signed 32-bit integer toward zero (`NaN -> 0`, returns `u32`)
function Float754.fcvtzsI32FromF32Bits(sBits: number): number
	if Float754.isNaNF32Bits(sBits) then
		return 0
	end
	local sign: number = bit32.rshift(sBits, 31)
	local exp: number = bit32.band(bit32.rshift(sBits, 23), 0xFF)
	if exp < 127 then
		return 0
	end
	if exp >= 158 then
		return if sign == 0 then 0x7FFFFFFF else 0x80000000
	end
	local sig: number = bit32.bor(bit32.band(sBits, 0x007FFFFF), 0x00800000)
	local e: number = exp - 127
	local mag: number = if e >= 23 then bit32.lshift(sig, e - 23) else bit32.rshift(sig, 23 - e)
	if sign == 0 then
		return mag
	end
	return (TWO32 - mag) % TWO32
end

-- ARMv8 `FCVTZS Xd, Sn`: saturating signed 64-bit integer toward zero (`NaN -> (0, 0)`, returns `(lo, hi)`)
function Float754.fcvtzsI64FromF32Bits(sBits: number): (number, number)
	if Float754.isNaNF32Bits(sBits) then
		return 0, 0
	end
	local sign: number = bit32.rshift(sBits, 31)
	local exp: number = bit32.band(bit32.rshift(sBits, 23), 0xFF)
	if exp < 127 then
		return 0, 0
	end
	if exp >= 190 then
		if sign == 0 then
			return 0xFFFFFFFF, 0x7FFFFFFF
		end
		return 0x00000000, 0x80000000
	end
	local sig: number = bit32.bor(bit32.band(sBits, 0x007FFFFF), 0x00800000)
	local e: number = exp - 127
	local magLo: number, magHi: number
	if e < 23 then
		magLo, magHi = bit32.rshift(sig, 23 - e), 0
	else
		magLo, magHi = Int64.shl64(sig, 0, e - 23)
	end
	if sign == 0 then
		return magLo, magHi
	end
	return Int64.sub64(0, 0, magLo, magHi)
end

-- ARMv8 `FRINTA Sd, Sn`: round to integral, ties away from zero (`-0.0` preserved, `sNaN -> qNaN`)
function Float754.frintaF32Bits(sBits: number): number
	local exp: number = bit32.band(bit32.rshift(sBits, 23), 0xFF)
	local frac: number = bit32.band(sBits, 0x007FFFFF)
	local signBit: number = bit32.band(sBits, 0x80000000)
	if exp == 0xFF then
		if frac ~= 0 then
			return bit32.bor(sBits, 0x00400000)
		end
		return sBits
	end
	if (exp == 0 and frac == 0) or exp >= 150 then
		return sBits
	end
	if exp < 127 then
		if exp == 126 then
			return bit32.bor(signBit, 0x3F800000)
		end
		return signBit
	end
	local fracBits: number = 150 - exp
	local fracMask: number = bit32.lshift(1, fracBits) - 1
	local rem: number = bit32.band(sBits, fracMask)
	if rem == 0 then
		return sBits
	end
	local truncBits: number = bit32.band(sBits, bit32.bnot(fracMask))
	local halfBit: number = bit32.lshift(1, fracBits - 1)
	if rem >= halfBit then
		return truncBits + bit32.lshift(1, fracBits)
	end
	return truncBits
end

-- ARMv8 `FRINTN Sd, Sn`: round to integral, ties to even (also used as negative control against `FRINTA`)
function Float754.frintnF32Bits(sBits: number): number
	local exp: number = bit32.band(bit32.rshift(sBits, 23), 0xFF)
	local frac: number = bit32.band(sBits, 0x007FFFFF)
	local signBit: number = bit32.band(sBits, 0x80000000)
	if exp == 0xFF then
		if frac ~= 0 then
			return bit32.bor(sBits, 0x00400000)
		end
		return sBits
	end
	if (exp == 0 and frac == 0) or exp >= 150 then
		return sBits
	end
	if exp < 127 then
		if exp == 126 and frac ~= 0 then
			return bit32.bor(signBit, 0x3F800000)
		end
		return signBit
	end
	local fracBits: number = 150 - exp
	local fracMask: number = bit32.lshift(1, fracBits) - 1
	local rem: number = bit32.band(sBits, fracMask)
	if rem == 0 then
		return sBits
	end
	local truncBits: number = bit32.band(sBits, bit32.bnot(fracMask))
	local unit: number = bit32.lshift(1, fracBits)
	local halfBit: number = bit32.lshift(1, fracBits - 1)
	if rem > halfBit or (rem == halfBit and bit32.btest(truncBits, unit)) then
		return truncBits + unit
	end
	return truncBits
end

-- ARMv8 `FRINTM Sd, Sn`: round to integral toward `-Inf` (floor; `-0.0` preserved, `sNaN -> qNaN`)
function Float754.frintmF32Bits(sBits: number): number
	local exp: number = bit32.band(bit32.rshift(sBits, 23), 0xFF)
	local frac: number = bit32.band(sBits, 0x007FFFFF)
	local signBit: number = bit32.band(sBits, 0x80000000)
	if exp == 0xFF then
		if frac ~= 0 then
			return bit32.bor(sBits, 0x00400000)
		end
		return sBits
	end
	if (exp == 0 and frac == 0) or exp >= 150 then
		return sBits
	end
	if exp < 127 then
		return if signBit ~= 0 then 0xBF800000 else 0x00000000
	end
	local fracBits: number = 150 - exp
	local fracMask: number = bit32.lshift(1, fracBits) - 1
	local rem: number = bit32.band(sBits, fracMask)
	if rem == 0 then
		return sBits
	end
	local truncBits: number = bit32.band(sBits, bit32.bnot(fracMask))
	if signBit ~= 0 then
		return truncBits + bit32.lshift(1, fracBits)
	end
	return truncBits
end

-- ARMv8 `FRINTP Sd, Sn`: round to integral toward `+Inf` (ceil; `-0.0` preserved, `sNaN -> qNaN`)
function Float754.frintpF32Bits(sBits: number): number
	local exp: number = bit32.band(bit32.rshift(sBits, 23), 0xFF)
	local frac: number = bit32.band(sBits, 0x007FFFFF)
	local signBit: number = bit32.band(sBits, 0x80000000)
	if exp == 0xFF then
		if frac ~= 0 then
			return bit32.bor(sBits, 0x00400000)
		end
		return sBits
	end
	if (exp == 0 and frac == 0) or exp >= 150 then
		return sBits
	end
	if exp < 127 then
		return if signBit == 0 then 0x3F800000 else 0x80000000
	end
	local fracBits: number = 150 - exp
	local fracMask: number = bit32.lshift(1, fracBits) - 1
	local rem: number = bit32.band(sBits, fracMask)
	if rem == 0 then
		return sBits
	end
	local truncBits: number = bit32.band(sBits, bit32.bnot(fracMask))
	if signBit == 0 then
		return truncBits + bit32.lshift(1, fracBits)
	end
	return truncBits
end

-- ARMv8 `FRINTZ Sd, Sn`: round to integral toward zero (trunc; `-0.0` preserved, `sNaN -> qNaN`)
function Float754.frintzF32Bits(sBits: number): number
	local exp: number = bit32.band(bit32.rshift(sBits, 23), 0xFF)
	local frac: number = bit32.band(sBits, 0x007FFFFF)
	local signBit: number = bit32.band(sBits, 0x80000000)
	if exp == 0xFF then
		if frac ~= 0 then
			return bit32.bor(sBits, 0x00400000)
		end
		return sBits
	end
	if (exp == 0 and frac == 0) or exp >= 150 then
		return sBits
	end
	if exp < 127 then
		return signBit
	end
	local fracBits: number = 150 - exp
	local fracMask: number = bit32.lshift(1, fracBits) - 1
	return bit32.band(sBits, bit32.bnot(fracMask))
end

-- ARMv8 `FCVT Dd, Sn`: pure bitwise binary32 -> binary64 widening (`FPConvertNaN` `payload << 29`)
function Float754.fcvtF32ToF64Bits(sBits: number): (number, number)
	local signBit: number = bit32.band(sBits, 0x80000000)
	local exp: number = bit32.band(bit32.rshift(sBits, 23), 0xFF)
	local frac: number = bit32.band(sBits, 0x007FFFFF)
	if exp == 0xFF then
		if frac == 0 then
			return 0x00000000, bit32.bor(signBit, 0x7FF00000)
		end
		local payload22: number = bit32.band(frac, 0x003FFFFF)
		local hi: number = bit32.bor(signBit, 0x7FF80000, bit32.rshift(payload22, 3))
		local lo: number = bit32.lshift(bit32.band(payload22, 0x7), 29)
		return lo, hi
	end
	if exp == 0 then
		if frac == 0 then
			return 0x00000000, signBit
		end
		local shift: number = bit32.countlz(frac) - 8
		local exp64: number = 897 - shift
		local normFrac: number = bit32.band(bit32.lshift(frac, shift), 0x007FFFFF)
		local hi: number = bit32.bor(signBit, bit32.lshift(exp64, 20), bit32.rshift(normFrac, 3))
		local lo: number = bit32.lshift(bit32.band(normFrac, 0x7), 29)
		return lo, hi
	end
	local exp64: number = exp + 896
	local hi: number = bit32.bor(signBit, bit32.lshift(exp64, 20), bit32.rshift(frac, 3))
	local lo: number = bit32.lshift(bit32.band(frac, 0x7), 29)
	return lo, hi
end

local function fpProcessNaNs2F64(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	if Float754.isSignalingNaNF64Bits(alo, ahi) then
		return alo, bit32.bor(ahi, 0x00080000)
	elseif Float754.isSignalingNaNF64Bits(blo, bhi) then
		return blo, bit32.bor(bhi, 0x00080000)
	elseif Float754.isNaNF64Bits(alo, ahi) then
		return alo, bit32.bor(ahi, 0x00080000)
	else
		return blo, bit32.bor(bhi, 0x00080000)
	end
end

-- ARMv8 `FMUL Dd, Dn, Dm`: exact ARMv8 `FPProcessNaNs2F64` priority & `0x7FF80000_00000000` Default NaN
function Float754.mulF64Bits(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	if Float754.isNaNF64Bits(alo, ahi) or Float754.isNaNF64Bits(blo, bhi) then
		return fpProcessNaNs2F64(alo, ahi, blo, bhi)
	end
	local aAbsHi: number = bit32.band(ahi, 0x7FFFFFFF)
	local bAbsHi: number = bit32.band(bhi, 0x7FFFFFFF)
	local aZero: boolean = aAbsHi == 0 and alo == 0
	local bZero: boolean = bAbsHi == 0 and blo == 0
	local aInf: boolean = aAbsHi == 0x7FF00000 and alo == 0
	local bInf: boolean = bAbsHi == 0x7FF00000 and blo == 0
	local pSign: number = bit32.bxor(bit32.rshift(ahi, 31), bit32.rshift(bhi, 31))
	if (aZero and bInf) or (aInf and bZero) then
		return 0x00000000, 0x7FF80000
	end
	if aInf or bInf then
		return 0x00000000, bit32.bor(bit32.lshift(pSign, 31), 0x7FF00000)
	end
	if aZero or bZero then
		return 0x00000000, bit32.lshift(pSign, 31)
	end
	return Float754.f64ToBits(Float754.f64FromBits(alo, ahi) * Float754.f64FromBits(blo, bhi))
end

-- ARMv8 `FADD Dd, Dn, Dm`: exact ARMv8 `FPProcessNaNs2F64` priority & `0x7FF80000_00000000` Default NaN
function Float754.addF64Bits(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	if Float754.isNaNF64Bits(alo, ahi) or Float754.isNaNF64Bits(blo, bhi) then
		return fpProcessNaNs2F64(alo, ahi, blo, bhi)
	end
	local aAbsHi: number = bit32.band(ahi, 0x7FFFFFFF)
	local bAbsHi: number = bit32.band(bhi, 0x7FFFFFFF)
	local aZero: boolean = aAbsHi == 0 and alo == 0
	local bZero: boolean = bAbsHi == 0 and blo == 0
	local aInf: boolean = aAbsHi == 0x7FF00000 and alo == 0
	local bInf: boolean = bAbsHi == 0x7FF00000 and blo == 0
	if aInf and bInf then
		if bit32.rshift(ahi, 31) ~= bit32.rshift(bhi, 31) then
			return 0x00000000, 0x7FF80000
		end
		return alo, ahi
	end
	if aInf then
		return alo, ahi
	end
	if bInf then
		return blo, bhi
	end
	if aZero and bZero then
		if bit32.rshift(ahi, 31) == 1 and bit32.rshift(bhi, 31) == 1 then
			return 0x00000000, 0x80000000
		end
		return 0x00000000, 0x00000000
	end
	return Float754.f64ToBits(Float754.f64FromBits(alo, ahi) + Float754.f64FromBits(blo, bhi))
end

-- ARMv8 `FSUB Dd, Dn, Dm`: checks NaNs on un-negated inputs before negating `b` sign
function Float754.subF64Bits(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	if Float754.isNaNF64Bits(alo, ahi) or Float754.isNaNF64Bits(blo, bhi) then
		return fpProcessNaNs2F64(alo, ahi, blo, bhi)
	end
	return Float754.addF64Bits(alo, ahi, blo, bit32.bxor(bhi, 0x80000000))
end

-- ARMv8 `FDIV Dd, Dn, Dm`: exact ARMv8 `FPProcessNaNs2F64` priority & `0x7FF80000_00000000` Default NaN
function Float754.divF64Bits(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	if Float754.isNaNF64Bits(alo, ahi) or Float754.isNaNF64Bits(blo, bhi) then
		return fpProcessNaNs2F64(alo, ahi, blo, bhi)
	end
	local aAbsHi: number = bit32.band(ahi, 0x7FFFFFFF)
	local bAbsHi: number = bit32.band(bhi, 0x7FFFFFFF)
	local aZero: boolean = aAbsHi == 0 and alo == 0
	local bZero: boolean = bAbsHi == 0 and blo == 0
	local aInf: boolean = aAbsHi == 0x7FF00000 and alo == 0
	local bInf: boolean = bAbsHi == 0x7FF00000 and blo == 0
	local qSign: number = bit32.bxor(bit32.rshift(ahi, 31), bit32.rshift(bhi, 31))
	if (aZero and bZero) or (aInf and bInf) then
		return 0x00000000, 0x7FF80000
	end
	if aInf or bZero then
		return 0x00000000, bit32.bor(bit32.lshift(qSign, 31), 0x7FF00000)
	end
	if aZero or bInf then
		return 0x00000000, bit32.lshift(qSign, 31)
	end
	return Float754.f64ToBits(Float754.f64FromBits(alo, ahi) / Float754.f64FromBits(blo, bhi))
end

-- ARMv8 `FMAXNM Dd, Dn, Dm`: sNaN quietizes; qNaN yields other operand; `(-0.0, +0.0) -> +0.0`
function Float754.aarch64FmaxnmF64Bits(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	if Float754.isSignalingNaNF64Bits(alo, ahi) then
		return alo, bit32.bor(ahi, 0x00080000)
	end
	if Float754.isSignalingNaNF64Bits(blo, bhi) then
		return blo, bit32.bor(bhi, 0x00080000)
	end
	local aNaN: boolean = Float754.isNaNF64Bits(alo, ahi)
	local bNaN: boolean = Float754.isNaNF64Bits(blo, bhi)
	if aNaN and bNaN then
		return alo, bit32.bor(ahi, 0x00080000)
	elseif aNaN then
		return blo, bhi
	elseif bNaN then
		return alo, ahi
	end
	local aZero: boolean = bit32.band(ahi, 0x7FFFFFFF) == 0 and alo == 0
	local bZero: boolean = bit32.band(bhi, 0x7FFFFFFF) == 0 and blo == 0
	if aZero and bZero then
		if bit32.rshift(ahi, 31) == 1 and bit32.rshift(bhi, 31) == 1 then
			return 0x00000000, 0x80000000
		end
		return 0x00000000, 0x00000000
	end
	if Float754.f64FromBits(alo, ahi) >= Float754.f64FromBits(blo, bhi) then
		return alo, ahi
	end
	return blo, bhi
end

-- ARMv8 `FMINNM Dd, Dn, Dm`: sNaN quietizes; qNaN yields other operand; `(-0.0, +0.0) -> -0.0`
function Float754.aarch64FminnmF64Bits(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	if Float754.isSignalingNaNF64Bits(alo, ahi) then
		return alo, bit32.bor(ahi, 0x00080000)
	end
	if Float754.isSignalingNaNF64Bits(blo, bhi) then
		return blo, bit32.bor(bhi, 0x00080000)
	end
	local aNaN: boolean = Float754.isNaNF64Bits(alo, ahi)
	local bNaN: boolean = Float754.isNaNF64Bits(blo, bhi)
	if aNaN and bNaN then
		return alo, bit32.bor(ahi, 0x00080000)
	elseif aNaN then
		return blo, bhi
	elseif bNaN then
		return alo, ahi
	end
	local aZero: boolean = bit32.band(ahi, 0x7FFFFFFF) == 0 and alo == 0
	local bZero: boolean = bit32.band(bhi, 0x7FFFFFFF) == 0 and blo == 0
	if aZero and bZero then
		if bit32.rshift(ahi, 31) == 1 or bit32.rshift(bhi, 31) == 1 then
			return 0x00000000, 0x80000000
		end
		return 0x00000000, 0x00000000
	end
	if Float754.f64FromBits(alo, ahi) <= Float754.f64FromBits(blo, bhi) then
		return alo, ahi
	end
	return blo, bhi
end

-- ARMv8 `FCMP Dn, Dm` NZCV flags: Unordered=0011, EQ=0110, LT=1000, GT=0010
function Float754.aarch64FcmpF64NZCV(
	alo: number,
	ahi: number,
	blo: number,
	bhi: number
): (boolean, boolean, boolean, boolean)
	if Float754.isNaNF64Bits(alo, ahi) or Float754.isNaNF64Bits(blo, bhi) then
		return false, false, true, true
	end
	local a: number = Float754.f64FromBits(alo, ahi)
	local b: number = Float754.f64FromBits(blo, bhi)
	if a == b then
		return false, true, true, false
	elseif a < b then
		return true, false, false, false
	else
		return false, false, true, false
	end
end

function Float754.aarch64FcmpGtF64(alo: number, ahi: number, blo: number, bhi: number): boolean
	local n: boolean, z: boolean, _c: boolean, v: boolean = Float754.aarch64FcmpF64NZCV(alo, ahi, blo, bhi)
	return (not z) and (n == v)
end

function Float754.aarch64FcmpGeF64(alo: number, ahi: number, blo: number, bhi: number): boolean
	local n: boolean, _z: boolean, _c: boolean, v: boolean = Float754.aarch64FcmpF64NZCV(alo, ahi, blo, bhi)
	return n == v
end

function Float754.aarch64FcmpLtF64(alo: number, ahi: number, blo: number, bhi: number): boolean
	local n: boolean, _z: boolean, _c: boolean, v: boolean = Float754.aarch64FcmpF64NZCV(alo, ahi, blo, bhi)
	return n ~= v
end

function Float754.aarch64FcmpLeF64(alo: number, ahi: number, blo: number, bhi: number): boolean
	local n: boolean, z: boolean, _c: boolean, v: boolean = Float754.aarch64FcmpF64NZCV(alo, ahi, blo, bhi)
	return z or (n ~= v)
end

function Float754.aarch64FcmpEqF64(alo: number, ahi: number, blo: number, bhi: number): boolean
	local _n: boolean, z: boolean, _c: boolean, _v: boolean = Float754.aarch64FcmpF64NZCV(alo, ahi, blo, bhi)
	return z
end

function Float754.aarch64FcmpMiF64(alo: number, ahi: number, blo: number, bhi: number): boolean
	local n: boolean, _z: boolean, _c: boolean, _v: boolean = Float754.aarch64FcmpF64NZCV(alo, ahi, blo, bhi)
	return n
end

function Float754.aarch64FcmpPlF64(alo: number, ahi: number, blo: number, bhi: number): boolean
	local n: boolean, _z: boolean, _c: boolean, _v: boolean = Float754.aarch64FcmpF64NZCV(alo, ahi, blo, bhi)
	return not n
end

function Float754.aarch64FcmpLsF64(alo: number, ahi: number, blo: number, bhi: number): boolean
	local _n: boolean, z: boolean, c: boolean, _v: boolean = Float754.aarch64FcmpF64NZCV(alo, ahi, blo, bhi)
	return (not c) or z
end

function Float754.aarch64FcselF64(
	cond: boolean,
	tLo: number,
	tHi: number,
	fLo: number,
	fHi: number
): (number, number)
	if cond then
		return bit32.band(tLo, 0xFFFFFFFF), bit32.band(tHi, 0xFFFFFFFF)
	end
	return bit32.band(fLo, 0xFFFFFFFF), bit32.band(fHi, 0xFFFFFFFF)
end

-- ARMv8 `SCVTF Dd, Wn`: exact signed 32-bit integer -> IEEE-754 binary64
function Float754.scvtfF64FromI32Bits(wBits: number): (number, number)
	local u32: number = bit32.band(wBits, 0xFFFFFFFF)
	local s32: number = if u32 >= 0x80000000 then u32 - 4294967296 else u32
	return Float754.f64ToBits(s32)
end

-- ARMv8 `UCVTF Dd, Wn`: exact unsigned 32-bit integer -> IEEE-754 binary64
function Float754.ucvtfF64FromU32Bits(wBits: number): (number, number)
	return Float754.f64ToBits(bit32.band(wBits, 0xFFFFFFFF))
end

-- ============================================================================
-- Session-14 ARMv8 Unsigned Directional Float->Int (`FCVTZU`, `FCVTMU`) &
-- Fixed-Point `UCVTF Sd, Wn, #fbits` (`fbits` in `1..32`, verified live on Unicorn)
-- ============================================================================

-- ARMv8 `FCVTZU Wd, Sn`: saturating unsigned 32-bit integer toward zero
-- (`NaN -> 0`, `< 1.0` / negative / `-0.0` / `-Inf -> 0`, `>= 2^32` / `+Inf -> 0xFFFFFFFF`)
function Float754.fcvtzuU32FromF32Bits(sBits: number): number
	if Float754.isNaNF32Bits(sBits) then
		return 0
	end
	if bit32.rshift(sBits, 31) ~= 0 then
		return 0
	end
	local exp: number = bit32.band(bit32.rshift(sBits, 23), 0xFF)
	if exp < 127 then
		return 0
	end
	if exp >= 159 then
		return 0xFFFFFFFF
	end
	local sig: number = bit32.bor(bit32.band(sBits, 0x007FFFFF), 0x00800000)
	local e: number = exp - 127
	return if e >= 23 then bit32.lshift(sig, e - 23) else bit32.rshift(sig, 23 - e)
end

-- ARMv8 `FCVTMU Wd, Sn`: saturating unsigned 32-bit integer toward `-Inf` (floor)
-- In the unsigned `[0, 2^32 - 1]` integer output domain, `floor(x) == trunc(x)` for all `x >= 0`,
-- and all negative finite values, `-0.0`, `-Inf`, and `NaN` clamp to `0`.
function Float754.fcvtmuU32FromF32Bits(sBits: number): number
	return Float754.fcvtzuU32FromF32Bits(sBits)
end

-- ARMv8 `UCVTF Sd, Wn, #fbits` (`1 <= fbits <= 32`): unsigned fixed-point `u32 * 2^(-fbits)` -> IEEE-754 binary32.
-- For every `u32` in `[1, 2^32 - 1]`, `f32ToBits(u32)` has biased exponent in `[127, 159]`; subtracting `fbits`
-- keeps the biased exponent in `[95, 158]` (strictly normal, zero subnormal double-rounding), yielding exact
-- single-rounded IEEE-754 tie-to-even parity with AArch64 `UCVTF Sd, Wn, #fbits`.
function Float754.ucvtfF32FromU32FixedBits(wBits: number, fbits: number): number
	if fbits < 0 or fbits > 32 then
		error("Invalid UCVTF fixed-point fbits (expected 0..32)")
	end
	local u32: number = bit32.band(wBits, 0xFFFFFFFF)
	if u32 == 0 then
		return 0x00000000
	end
	local rawBits: number = Float754.f32ToBits(u32)
	if fbits == 0 then
		return rawBits
	end
	return rawBits - bit32.lshift(fbits, 23)
end

-- ============================================================================
-- Session-16 ARMv8 64-Bit Int<->Float Conversions, FNMUL, FMIN/FMAX, FCVTMS/AU
-- (All edge cases live-probed on Unicorn 2.1.4 ARM64)
-- ============================================================================

-- ARMv8 `UCVTF Dd, Dn` / `UCVTF Dd, Xn`: exact single-rounded u64 -> IEEE-754 binary64
function Float754.ucvtfF64FromU64Bits(lo: number, hi: number): (number, number)
	local uLo: number = bit32.band(lo, 0xFFFFFFFF)
	local uHi: number = bit32.band(hi, 0xFFFFFFFF)
	if uLo == 0 and uHi == 0 then
		return 0, 0
	end
	local msb: number = if uHi ~= 0 then (63 - bit32.countlz(uHi)) else (31 - bit32.countlz(uLo))
	local exp: number = 1023 + msb
	if msb <= 52 then
		local mLo: number, mHi: number = Int64.shl64(uLo, uHi, 52 - msb)
		return mLo, bit32.bor(bit32.lshift(exp, 20), bit32.band(mHi, 0x000FFFFF))
	end
	local k: number = msb - 52 -- 1..11
	local mLo: number, mHi: number = Int64.shr64(uLo, uHi, k)
	local halfBit: number = bit32.lshift(1, k - 1)
	local guard: boolean = bit32.btest(uLo, halfBit)
	local sticky: boolean = (k > 1) and (bit32.band(uLo, halfBit - 1) ~= 0)
	local lsb: boolean = bit32.btest(mLo, 1)
	if guard and (sticky or lsb) then
		mLo, mHi = Int64.add64(mLo, mHi, 1, 0)
		if bit32.btest(mHi, 0x00200000) then
			exp += 1
			mLo = 0
			mHi = 0
		end
	end
	return mLo, bit32.bor(bit32.lshift(exp, 20), bit32.band(mHi, 0x000FFFFF))
end

-- ARMv8 `SCVTF Dd, Dn` / `SCVTF Dd, Xn`: exact single-rounded i64 -> IEEE-754 binary64
function Float754.scvtfF64FromI64Bits(lo: number, hi: number): (number, number)
	local uLo: number = bit32.band(lo, 0xFFFFFFFF)
	local uHi: number = bit32.band(hi, 0xFFFFFFFF)
	if bit32.btest(uHi, 0x80000000) then
		local aLo: number, aHi: number = Int64.neg64(uLo, uHi)
		local dLo: number, dHi: number = Float754.ucvtfF64FromU64Bits(aLo, aHi)
		return dLo, bit32.bor(dHi, 0x80000000)
	end
	return Float754.ucvtfF64FromU64Bits(uLo, uHi)
end

-- ARMv8 `UCVTF Sd, Xn`: exact single-rounded u64 -> IEEE-754 binary32 (ZERO f64 double-rounding!)
function Float754.ucvtfF32FromU64Bits(lo: number, hi: number): number
	local uLo: number = bit32.band(lo, 0xFFFFFFFF)
	local uHi: number = bit32.band(hi, 0xFFFFFFFF)
	if uLo == 0 and uHi == 0 then
		return 0
	end
	local msb: number = if uHi ~= 0 then (63 - bit32.countlz(uHi)) else (31 - bit32.countlz(uLo))
	local exp: number = 127 + msb
	if msb <= 23 then
		local sig: number = bit32.lshift(uLo, 23 - msb)
		return bit32.bor(bit32.lshift(exp, 23), bit32.band(sig, 0x007FFFFF))
	end
	local k: number = msb - 23 -- 1..40
	local mLo: number, _mHi: number = Int64.shr64(uLo, uHi, k)
	local guard: boolean
	local sticky: boolean
	if k <= 32 then
		local halfBit: number = bit32.lshift(1, k - 1)
		guard = bit32.btest(uLo, halfBit)
		sticky = (k > 1) and (bit32.band(uLo, halfBit - 1) ~= 0)
	else
		local hb: number = k - 33 -- 0..7
		local halfBit: number = bit32.lshift(1, hb)
		guard = bit32.btest(uHi, halfBit)
		sticky = (uLo ~= 0) or ((hb > 0) and (bit32.band(uHi, halfBit - 1) ~= 0))
	end
	if guard and (sticky or bit32.btest(mLo, 1)) then
		mLo += 1
		if mLo == 0x01000000 then
			mLo = 0x00800000
			exp += 1
		end
	end
	return bit32.bor(bit32.lshift(exp, 23), bit32.band(mLo, 0x007FFFFF))
end

-- ARMv8 `SCVTF Sd, Xn`: exact single-rounded i64 -> IEEE-754 binary32
function Float754.scvtfF32FromI64Bits(lo: number, hi: number): number
	local uLo: number = bit32.band(lo, 0xFFFFFFFF)
	local uHi: number = bit32.band(hi, 0xFFFFFFFF)
	if bit32.btest(uHi, 0x80000000) then
		local aLo: number, aHi: number = Int64.neg64(uLo, uHi)
		return bit32.bor(Float754.ucvtfF32FromU64Bits(aLo, aHi), 0x80000000)
	end
	return Float754.ucvtfF32FromU64Bits(uLo, uHi)
end

-- ARMv8 `FCVTZS Xd, Dn`: saturating signed 64-bit integer toward zero from f64
function Float754.fcvtzsI64FromF64Bits(dLo: number, dHi: number): (number, number)
	local lo: number = bit32.band(dLo, 0xFFFFFFFF)
	local hi: number = bit32.band(dHi, 0xFFFFFFFF)
	if Float754.isNaNF64Bits(lo, hi) then
		return 0, 0
	end
	local sign: number = bit32.rshift(hi, 31)
	local exp: number = bit32.band(bit32.rshift(hi, 20), 0x7FF)
	if exp < 1023 then
		return 0, 0
	end
	if exp >= 1086 then -- |x| >= 2^63
		if sign == 1 then
			return 0, 0x80000000
		end
		return 0xFFFFFFFF, 0x7FFFFFFF
	end
	local sigLo: number = lo
	local sigHi: number = bit32.bor(bit32.band(hi, 0x000FFFFF), 0x00100000)
	local e: number = exp - 1023 -- 0..62
	local magLo: number, magHi: number
	if e >= 52 then
		magLo, magHi = Int64.shl64(sigLo, sigHi, e - 52)
	else
		magLo, magHi = Int64.shr64(sigLo, sigHi, 52 - e)
	end
	if sign == 1 then
		return Int64.neg64(magLo, magHi)
	end
	return magLo, magHi
end

-- ARMv8 `FCVTZU Xd, Dn`: saturating unsigned 64-bit integer toward zero from f64
function Float754.fcvtzuU64FromF64Bits(dLo: number, dHi: number): (number, number)
	local lo: number = bit32.band(dLo, 0xFFFFFFFF)
	local hi: number = bit32.band(dHi, 0xFFFFFFFF)
	if Float754.isNaNF64Bits(lo, hi) or bit32.btest(hi, 0x80000000) then
		return 0, 0
	end
	local exp: number = bit32.band(bit32.rshift(hi, 20), 0x7FF)
	if exp < 1023 then
		return 0, 0
	end
	if exp >= 1087 then -- x >= 2^64
		return 0xFFFFFFFF, 0xFFFFFFFF
	end
	local sigLo: number = lo
	local sigHi: number = bit32.bor(bit32.band(hi, 0x000FFFFF), 0x00100000)
	local e: number = exp - 1023 -- 0..63
	if e >= 52 then
		return Int64.shl64(sigLo, sigHi, e - 52)
	end
	return Int64.shr64(sigLo, sigHi, 52 - e)
end

-- ARMv8 `FCVTZS Wd, Dn`: saturating signed 32-bit integer toward zero from f64
function Float754.fcvtzsI32FromF64Bits(dLo: number, dHi: number): number
	local lo: number = bit32.band(dLo, 0xFFFFFFFF)
	local hi: number = bit32.band(dHi, 0xFFFFFFFF)
	if Float754.isNaNF64Bits(lo, hi) then
		return 0
	end
	local sign: number = bit32.rshift(hi, 31)
	local exp: number = bit32.band(bit32.rshift(hi, 20), 0x7FF)
	if exp < 1023 then
		return 0
	end
	if exp >= 1054 then -- |x| >= 2^31
		return if sign == 1 then 0x80000000 else 0x7FFFFFFF
	end
	local sigLo: number = lo
	local sigHi: number = bit32.bor(bit32.band(hi, 0x000FFFFF), 0x00100000)
	local e: number = exp - 1023 -- 0..30
	local magLo: number, _magHi: number = Int64.shr64(sigLo, sigHi, 52 - e)
	if sign == 1 then
		return (0 - magLo) % Int64.TWO32
	end
	return magLo
end

-- ARMv8 `FCVTZU Wd, Dn`: saturating unsigned 32-bit integer toward zero from f64
function Float754.fcvtzuU32FromF64Bits(dLo: number, dHi: number): number
	local lo: number = bit32.band(dLo, 0xFFFFFFFF)
	local hi: number = bit32.band(dHi, 0xFFFFFFFF)
	if Float754.isNaNF64Bits(lo, hi) or bit32.btest(hi, 0x80000000) then
		return 0
	end
	local exp: number = bit32.band(bit32.rshift(hi, 20), 0x7FF)
	if exp < 1023 then
		return 0
	end
	if exp >= 1055 then -- x >= 2^32
		return 0xFFFFFFFF
	end
	local sigLo: number = lo
	local sigHi: number = bit32.bor(bit32.band(hi, 0x000FFFFF), 0x00100000)
	local e: number = exp - 1023 -- 0..31
	local magLo: number, _magHi: number = Int64.shr64(sigLo, sigHi, 52 - e)
	return magLo
end

-- ARMv8 `FCVTMS Wd, Sn` (floor to signed 32-bit saturating) & `FCVTAU Wd, Sn` (ties-away to u32)
function Float754.fcvtmsI32FromF32Bits(sBits: number): number
	return Float754.fcvtzsI32FromF32Bits(Float754.frintmF32Bits(sBits))
end

function Float754.fcvtauU32FromF32Bits(sBits: number): number
	return Float754.fcvtzuU32FromF32Bits(Float754.frintaF32Bits(sBits))
end

-- ARMv8 `FNMUL Sd, Sn, Sm` & `FNMUL Dd, Dn, Dm` (live-probed: `FPNeg(FPMul(a, b))`, flips sign bit even on NaNs!)
function Float754.aarch64FnmulF32Bits(aBits: number, bBits: number): number
	return bit32.bxor(Float754.mulF32Bits(aBits, bBits), 0x80000000)
end

function Float754.aarch64FnmulF64Bits(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	local rLo: number, rHi: number = Float754.mulF64Bits(alo, ahi, blo, bhi)
	return rLo, bit32.bxor(rHi, 0x80000000)
end

-- ARMv8 `FMIN Sd, Sn, Sm` & `FMAX Sd, Sn, Sm` (NaN-propagating via FPProcessNaNs, `-0.0 < +0.0`)
function Float754.aarch64FminF32Bits(aBits: number, bBits: number): number
	if Float754.isNaNF32Bits(aBits) or Float754.isNaNF32Bits(bBits) then
		return fpProcessNaNs2F32(aBits, bBits)
	end
	if bit32.band(aBits, 0x7FFFFFFF) == 0 and bit32.band(bBits, 0x7FFFFFFF) == 0 then
		return bit32.bor(aBits, bBits)
	end
	return Float754.branchMinF32Bits(aBits, bBits)
end

function Float754.aarch64FmaxF32Bits(aBits: number, bBits: number): number
	if Float754.isNaNF32Bits(aBits) or Float754.isNaNF32Bits(bBits) then
		return fpProcessNaNs2F32(aBits, bBits)
	end
	if bit32.band(aBits, 0x7FFFFFFF) == 0 and bit32.band(bBits, 0x7FFFFFFF) == 0 then
		return bit32.band(aBits, bBits)
	end
	return Float754.branchMaxF32Bits(aBits, bBits)
end

-- ============================================================================
-- Session-20 Exact IEEE-754 binary64 `fmod`, binary16 <-> binary32 (`FCVTN`/`FCVTL`),
-- Complete Directional `FCVT{P,M,A,Z}{S,U}` & `FRINT{A,N,M,P,Z} D`, Fixed-Point `UCVTF`/`SCVTF`
-- (All edge cases live-probed on Unicorn 2.1.4 ARM64 with FPCR = 0)
-- ============================================================================

function Float754.absF64Bits(lo: number, hi: number): (number, number)
	return bit32.band(lo, 0xFFFFFFFF), bit32.band(hi, 0x7FFFFFFF)
end

function Float754.negF64Bits(lo: number, hi: number): (number, number)
	return bit32.band(lo, 0xFFFFFFFF), bit32.bxor(bit32.band(hi, 0xFFFFFFFF), 0x80000000)
end

function Float754.abdF64Bits(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	local dLo: number, dHi: number = Float754.subF64Bits(alo, ahi, blo, bhi)
	return dLo, bit32.band(dHi, 0x7FFFFFFF)
end

function Float754.sqrtF64Bits(lo: number, hi: number): (number, number)
	local uLo: number = bit32.band(lo, 0xFFFFFFFF)
	local uHi: number = bit32.band(hi, 0xFFFFFFFF)
	if Float754.isNaNF64Bits(uLo, uHi) then
		return uLo, bit32.bor(uHi, 0x00080000)
	end
	local absHi: number = bit32.band(uHi, 0x7FFFFFFF)
	if absHi == 0 and uLo == 0 then
		return uLo, uHi -- sqrt(+-0.0) == +-0.0
	end
	if bit32.btest(uHi, 0x80000000) then
		return 0x00000000, 0x7FF80000 -- sqrt(negative) -> ARMv8 Default NaN
	end
	if absHi == 0x7FF00000 and uLo == 0 then
		return 0x00000000, 0x7FF00000 -- sqrt(+Inf) == +Inf
	end
	return Float754.f64ToBits(math.sqrt(Float754.f64FromBits(uLo, uHi)))
end

-- Exact IEEE-754 binary64 remainder `fmod(x, y)` via 53-bit shift-subtract binary long division (0-ULP, ZERO Luau `%`)
function Float754.fmodF64Bits(xlo: number, xhi: number, ylo: number, yhi: number): (number, number)
	local uxLo: number = bit32.band(xlo, 0xFFFFFFFF)
	local uxHi: number = bit32.band(xhi, 0xFFFFFFFF)
	local uyLo: number = bit32.band(ylo, 0xFFFFFFFF)
	local uyHi: number = bit32.band(yhi, 0xFFFFFFFF)
	if Float754.isNaNF64Bits(uxLo, uxHi) or Float754.isNaNF64Bits(uyLo, uyHi) then
		return fpProcessNaNs2F64(uxLo, uxHi, uyLo, uyHi)
	end
	local xAbsHi: number = bit32.band(uxHi, 0x7FFFFFFF)
	local yAbsHi: number = bit32.band(uyHi, 0x7FFFFFFF)
	local xInf: boolean = xAbsHi == 0x7FF00000 and uxLo == 0
	local yZero: boolean = yAbsHi == 0 and uyLo == 0
	if xInf or yZero then
		return 0x00000000, 0x7FF80000
	end
	local xSignHi: number = bit32.band(uxHi, 0x80000000)
	local xZero: boolean = xAbsHi == 0 and uxLo == 0
	local yInf: boolean = yAbsHi == 0x7FF00000 and uyLo == 0
	if xZero or yInf or (xAbsHi < yAbsHi) or (xAbsHi == yAbsHi and uxLo < uyLo) then
		return uxLo, uxHi
	end
	if xAbsHi == yAbsHi and uxLo == uyLo then
		return 0x00000000, xSignHi
	end

	-- Unpack & normalize x significand to [2^52, 2^53)
	local xExpRaw: number = bit32.rshift(xAbsHi, 20)
	local mxLo: number = uxLo
	local mxHi: number = bit32.band(xAbsHi, 0x000FFFFF)
	local ex: number
	if xExpRaw == 0 then
		local msb: number = if mxHi ~= 0 then (63 - bit32.countlz(mxHi)) else (31 - bit32.countlz(mxLo))
		local sh: number = 52 - msb
		mxLo, mxHi = Int64.shl64(mxLo, mxHi, sh)
		ex = -1022 - sh
	else
		mxHi = bit32.bor(mxHi, 0x00100000)
		ex = xExpRaw - 1023
	end

	-- Unpack & normalize y significand to [2^52, 2^53)
	local yExpRaw: number = bit32.rshift(yAbsHi, 20)
	local myLo: number = uyLo
	local myHi: number = bit32.band(yAbsHi, 0x000FFFFF)
	local ey: number
	if yExpRaw == 0 then
		local msb: number = if myHi ~= 0 then (63 - bit32.countlz(myHi)) else (31 - bit32.countlz(myLo))
		local sh: number = 52 - msb
		myLo, myHi = Int64.shl64(myLo, myHi, sh)
		ey = -1022 - sh
	else
		myHi = bit32.bor(myHi, 0x00100000)
		ey = yExpRaw - 1023
	end

	-- Exact binary shift-subtract long division: remainder = (mx * 2^(ex - ey)) mod my
	local rLo: number = mxLo
	local rHi: number = mxHi
	if rHi > myHi or (rHi == myHi and rLo >= myLo) then
		rLo, rHi = Int64.sub64(rLo, rHi, myLo, myHi)
	end
	local nSteps: number = ex - ey
	for _ = 1, nSteps do
		-- r = r * 2 (always < 2^54, fits cleanly in 64 bits)
		local carry: number = bit32.rshift(rLo, 31)
		rLo = bit32.lshift(rLo, 1)
		rHi = bit32.bor(bit32.lshift(rHi, 1), carry)
		if rHi > myHi or (rHi == myHi and rLo >= myLo) then
			rLo, rHi = Int64.sub64(rLo, rHi, myLo, myHi)
		end
	end

	if rLo == 0 and rHi == 0 then
		return 0x00000000, xSignHi
	end

	local msb: number = if rHi ~= 0 then (63 - bit32.countlz(rHi)) else (31 - bit32.countlz(rLo))
	local shift: number = 52 - msb
	local rExp: number = ey - shift
	if rExp >= -1022 then
		if shift > 0 then
			rLo, rHi = Int64.shl64(rLo, rHi, shift)
		end
		return rLo, bit32.bor(xSignHi, bit32.lshift(rExp + 1023, 20), bit32.band(rHi, 0x000FFFFF))
	else
		local subShift: number = ey + 1022
		local sLo: number, sHi: number
		if subShift >= 0 then
			sLo, sHi = Int64.shl64(rLo, rHi, subShift)
		else
			sLo, sHi = Int64.shr64(rLo, rHi, -subShift)
		end
		return sLo, bit32.bor(xSignHi, sHi)
	end
end

-- ARMv8 IEEE-754 binary32 -> binary16 (`FCVTN`/`FCVTN2`, `FPCR.AHP=0, DN=0`, round-to-nearest-ties-to-even)
function Float754.f32ToF16Bits(sBits: number): number
	local u: number = bit32.band(sBits, 0xFFFFFFFF)
	local sign16: number = bit32.band(bit32.rshift(u, 16), 0x8000)
	local exp: number = bit32.band(bit32.rshift(u, 23), 0xFF)
	local frac: number = bit32.band(u, 0x007FFFFF)
	if exp == 0xFF then
		if frac == 0 then
			return bit32.bor(sign16, 0x7C00)
		end
		return bit32.bor(sign16, 0x7E00, bit32.band(bit32.rshift(frac, 13), 0x01FF))
	end
	if exp == 0 then
		return sign16
	end
	local e16: number = exp - 112
	if e16 >= 31 then
		return bit32.bor(sign16, 0x7C00)
	end
	if e16 >= 1 then
		local mant: number = bit32.rshift(frac, 13)
		local rem: number = bit32.band(frac, 0x1FFF)
		if rem > 0x1000 or (rem == 0x1000 and bit32.btest(mant, 1)) then
			mant += 1
			if mant == 0x400 then
				mant = 0
				e16 += 1
				if e16 >= 31 then
					return bit32.bor(sign16, 0x7C00)
				end
			end
		end
		return bit32.bor(sign16, bit32.lshift(e16, 10), mant)
	end
	-- Subnormal or underflow (`e16 <= 0`, `sh = 14 - e16 = 126 - exp >= 14`)
	local sh: number = 126 - exp
	if sh >= 25 then
		return sign16
	end
	local sig: number = bit32.bor(0x00800000, frac)
	local mant: number = bit32.rshift(sig, sh)
	local halfBit: number = bit32.lshift(1, sh - 1)
	local remMask: number = bit32.lshift(1, sh) - 1
	local rem: number = bit32.band(sig, remMask)
	if rem > halfBit or (rem == halfBit and bit32.btest(mant, 1)) then
		mant += 1
	end
	return bit32.bor(sign16, mant)
end

-- ARMv8 IEEE-754 binary16 -> binary32 (`FCVTL`/`FCVTL2`, `FPCR.AHP=0, DN=0`, exact NaN payload propagation)
function Float754.f16ToF32Bits(hBits: number): number
	local h: number = bit32.band(hBits, 0xFFFF)
	local sign32: number = bit32.lshift(bit32.band(h, 0x8000), 16)
	local exp: number = bit32.band(bit32.rshift(h, 10), 0x1F)
	local frac: number = bit32.band(h, 0x03FF)
	if exp == 0x1F then
		if frac == 0 then
			return bit32.bor(sign32, 0x7F800000)
		end
		return bit32.bor(sign32, 0x7FC00000, bit32.lshift(bit32.band(frac, 0x01FF), 13))
	end
	if exp == 0 then
		if frac == 0 then
			return sign32
		end
		local msb: number = 31 - bit32.countlz(frac)
		local shift: number = 10 - msb
		local exp32: number = 103 + msb
		local normFrac: number = bit32.lshift(bit32.band(bit32.lshift(frac, shift), 0x03FF), 13)
		return bit32.bor(sign32, bit32.lshift(exp32, 23), normFrac)
	end
	return bit32.bor(sign32, bit32.lshift(exp + 112, 23), bit32.lshift(frac, 13))
end

-- ARMv8 `FRINT{Z,M,P,A,N} Dd, Dn`: exact binary64 round-to-integral (`-0.0` preserved, `sNaN -> qNaN`)
local function frintF64Core(dLo: number, dHi: number, mode: number): (number, number)
	-- mode: 0=Z(trunc), 1=M(floor), 2=P(ceil), 3=A(ties-away), 4=N(ties-even)
	local lo: number = bit32.band(dLo, 0xFFFFFFFF)
	local hi: number = bit32.band(dHi, 0xFFFFFFFF)
	local signBit: number = bit32.band(hi, 0x80000000)
	local exp: number = bit32.band(bit32.rshift(hi, 20), 0x7FF)
	local fracHi: number = bit32.band(hi, 0x000FFFFF)
	if exp == 0x7FF then
		if fracHi ~= 0 or lo ~= 0 then
			return lo, bit32.bor(hi, 0x00080000)
		end
		return lo, hi
	end
	if (exp == 0 and fracHi == 0 and lo == 0) or exp >= 1075 then
		return lo, hi
	end
	if exp < 1023 then
		if mode == 0 then
			return 0, signBit
		elseif mode == 1 then
			if signBit ~= 0 then
				return 0, 0xBFF00000
			end
			return 0, 0
		elseif mode == 2 then
			if signBit == 0 then
				return 0, 0x3FF00000
			end
			return 0, 0x80000000
		elseif mode == 3 then
			if exp == 1022 then
				return 0, bit32.bor(signBit, 0x3FF00000)
			end
			return 0, signBit
		else
			if exp == 1022 and (fracHi ~= 0 or lo ~= 0) then
				return 0, bit32.bor(signBit, 0x3FF00000)
			end
			return 0, signBit
		end
	end
	local fracBits: number = 1075 - exp -- 1..52
	local fMaskLo: number, fMaskHi: number
	if fracBits >= 32 then
		fMaskLo = 0xFFFFFFFF
		fMaskHi = if fracBits == 32 then 0 else (bit32.lshift(1, fracBits - 32) - 1)
	else
		fMaskLo = bit32.lshift(1, fracBits) - 1
		fMaskHi = 0
	end
	local remLo: number = bit32.band(lo, fMaskLo)
	local remHi: number = bit32.band(hi, fMaskHi)
	if remLo == 0 and remHi == 0 then
		return lo, hi
	end
	local tLo: number = bit32.band(lo, bit32.bnot(fMaskLo))
	local tHi: number = bit32.band(hi, bit32.bnot(fMaskHi))
	local inc: boolean = false
	if mode == 1 then
		inc = signBit ~= 0
	elseif mode == 2 then
		inc = signBit == 0
	elseif mode == 3 or mode == 4 then
		local hbLo: number, hbHi: number = Int64.shl64(1, 0, fracBits - 1)
		local gtHalf: boolean = (remHi > hbHi) or (remHi == hbHi and remLo > hbLo)
		local eqHalf: boolean = (remHi == hbHi and remLo == hbLo)
		if mode == 3 then
			inc = gtHalf or eqHalf
		else
			local uLo: number, uHi: number = Int64.shl64(1, 0, fracBits)
			local isOdd: boolean = bit32.band(tLo, uLo) ~= 0 or bit32.band(tHi, uHi) ~= 0
			inc = gtHalf or (eqHalf and isOdd)
		end
	end
	if inc then
		local uLo: number, uHi: number = Int64.shl64(1, 0, fracBits)
		tLo, tHi = Int64.add64(tLo, tHi, uLo, uHi)
	end
	return tLo, tHi
end

function Float754.frintzF64Bits(lo: number, hi: number): (number, number)
	return frintF64Core(lo, hi, 0)
end

function Float754.frintmF64Bits(lo: number, hi: number): (number, number)
	return frintF64Core(lo, hi, 1)
end

function Float754.frintpF64Bits(lo: number, hi: number): (number, number)
	return frintF64Core(lo, hi, 2)
end

function Float754.frintaF64Bits(lo: number, hi: number): (number, number)
	return frintF64Core(lo, hi, 3)
end

function Float754.frintnF64Bits(lo: number, hi: number): (number, number)
	return frintF64Core(lo, hi, 4)
end

-- ARMv8 `FCVTZU Xd, Sn`: saturating unsigned 64-bit integer toward zero from f32
function Float754.fcvtzuU64FromF32Bits(sBits: number): (number, number)
	if Float754.isNaNF32Bits(sBits) or bit32.btest(sBits, 0x80000000) then
		return 0, 0
	end
	local exp: number = bit32.band(bit32.rshift(sBits, 23), 0xFF)
	if exp < 127 then
		return 0, 0
	end
	if exp >= 191 then
		return 0xFFFFFFFF, 0xFFFFFFFF
	end
	local sig: number = bit32.bor(bit32.band(sBits, 0x007FFFFF), 0x00800000)
	local e: number = exp - 127 -- 0..63
	if e < 23 then
		return bit32.rshift(sig, 23 - e), 0
	end
	return Int64.shl64(sig, 0, e - 23)
end

-- Complete ARMv8 directional saturating Float -> Int conversions (`FCVT{P,M,A}{S,U}` across f32/f64 -> i32/u32/i64/u64)
function Float754.fcvtpuU32FromF32Bits(sBits: number): number
	return Float754.fcvtzuU32FromF32Bits(Float754.frintpF32Bits(sBits))
end

function Float754.fcvtpuU64FromF32Bits(sBits: number): (number, number)
	return Float754.fcvtzuU64FromF32Bits(Float754.frintpF32Bits(sBits))
end

function Float754.fcvtpsI32FromF32Bits(sBits: number): number
	return Float754.fcvtzsI32FromF32Bits(Float754.frintpF32Bits(sBits))
end

function Float754.fcvtpsI64FromF32Bits(sBits: number): (number, number)
	return Float754.fcvtzsI64FromF32Bits(Float754.frintpF32Bits(sBits))
end

function Float754.fcvtasI32FromF32Bits(sBits: number): number
	return Float754.fcvtzsI32FromF32Bits(Float754.frintaF32Bits(sBits))
end

function Float754.fcvtasI64FromF32Bits(sBits: number): (number, number)
	return Float754.fcvtzsI64FromF32Bits(Float754.frintaF32Bits(sBits))
end

function Float754.fcvtauU64FromF32Bits(sBits: number): (number, number)
	return Float754.fcvtzuU64FromF32Bits(Float754.frintaF32Bits(sBits))
end

function Float754.fcvtmsI64FromF32Bits(sBits: number): (number, number)
	return Float754.fcvtzsI64FromF32Bits(Float754.frintmF32Bits(sBits))
end

function Float754.fcvtmuU64FromF32Bits(sBits: number): (number, number)
	return Float754.fcvtzuU64FromF32Bits(Float754.frintmF32Bits(sBits))
end

function Float754.fcvtpuU32FromF64Bits(lo: number, hi: number): number
	local rLo: number, rHi: number = Float754.frintpF64Bits(lo, hi)
	return Float754.fcvtzuU32FromF64Bits(rLo, rHi)
end

function Float754.fcvtpuU64FromF64Bits(lo: number, hi: number): (number, number)
	local rLo: number, rHi: number = Float754.frintpF64Bits(lo, hi)
	return Float754.fcvtzuU64FromF64Bits(rLo, rHi)
end

function Float754.fcvtpsI32FromF64Bits(lo: number, hi: number): number
	local rLo: number, rHi: number = Float754.frintpF64Bits(lo, hi)
	return Float754.fcvtzsI32FromF64Bits(rLo, rHi)
end

function Float754.fcvtpsI64FromF64Bits(lo: number, hi: number): (number, number)
	local rLo: number, rHi: number = Float754.frintpF64Bits(lo, hi)
	return Float754.fcvtzsI64FromF64Bits(rLo, rHi)
end

function Float754.fcvtasI32FromF64Bits(lo: number, hi: number): number
	local rLo: number, rHi: number = Float754.frintaF64Bits(lo, hi)
	return Float754.fcvtzsI32FromF64Bits(rLo, rHi)
end

function Float754.fcvtasI64FromF64Bits(lo: number, hi: number): (number, number)
	local rLo: number, rHi: number = Float754.frintaF64Bits(lo, hi)
	return Float754.fcvtzsI64FromF64Bits(rLo, rHi)
end

function Float754.fcvtauU32FromF64Bits(lo: number, hi: number): number
	local rLo: number, rHi: number = Float754.frintaF64Bits(lo, hi)
	return Float754.fcvtzuU32FromF64Bits(rLo, rHi)
end

function Float754.fcvtauU64FromF64Bits(lo: number, hi: number): (number, number)
	local rLo: number, rHi: number = Float754.frintaF64Bits(lo, hi)
	return Float754.fcvtzuU64FromF64Bits(rLo, rHi)
end

function Float754.fcvtmsI32FromF64Bits(lo: number, hi: number): number
	local rLo: number, rHi: number = Float754.frintmF64Bits(lo, hi)
	return Float754.fcvtzsI32FromF64Bits(rLo, rHi)
end

function Float754.fcvtmsI64FromF64Bits(lo: number, hi: number): (number, number)
	local rLo: number, rHi: number = Float754.frintmF64Bits(lo, hi)
	return Float754.fcvtzsI64FromF64Bits(rLo, rHi)
end

function Float754.fcvtmuU32FromF64Bits(lo: number, hi: number): number
	local rLo: number, rHi: number = Float754.frintmF64Bits(lo, hi)
	return Float754.fcvtzuU32FromF64Bits(rLo, rHi)
end

function Float754.fcvtmuU64FromF64Bits(lo: number, hi: number): (number, number)
	local rLo: number, rHi: number = Float754.frintmF64Bits(lo, hi)
	return Float754.fcvtzuU64FromF64Bits(rLo, rHi)
end

-- ARMv8 fixed-point `SCVTF`/`UCVTF` with `#fbits` (`1..32` for `w`, `1..64` for `x`)
function Float754.scvtfF32FromI32FixedBits(wBits: number, fbits: number): number
	local s32: number = Int64.sext32(bit32.band(wBits, 0xFFFFFFFF))
	if s32 == 0 then
		return 0x00000000
	end
	local rawBits: number = Float754.f32ToBits(s32)
	if fbits == 0 then
		return rawBits
	end
	return rawBits - bit32.lshift(fbits, 23)
end

function Float754.ucvtfF64FromU32FixedBits(wBits: number, fbits: number): (number, number)
	local u32: number = bit32.band(wBits, 0xFFFFFFFF)
	if u32 == 0 then
		return 0, 0
	end
	local lo: number, hi: number = Float754.f64ToBits(u32)
	if fbits == 0 then
		return lo, hi
	end
	return lo, hi - bit32.lshift(fbits, 20)
end

function Float754.scvtfF64FromI32FixedBits(wBits: number, fbits: number): (number, number)
	local s32: number = Int64.sext32(bit32.band(wBits, 0xFFFFFFFF))
	if s32 == 0 then
		return 0, 0
	end
	local lo: number, hi: number = Float754.f64ToBits(s32)
	if fbits == 0 then
		return lo, hi
	end
	return lo, hi - bit32.lshift(fbits, 20)
end

function Float754.ucvtfF32FromU64FixedBits(lo: number, hi: number, fbits: number): number
	local rawBits: number = Float754.ucvtfF32FromU64Bits(lo, hi)
	if rawBits == 0 or fbits == 0 then
		return rawBits
	end
	return rawBits - bit32.lshift(fbits, 23)
end

function Float754.scvtfF32FromI64FixedBits(lo: number, hi: number, fbits: number): number
	local rawBits: number = Float754.scvtfF32FromI64Bits(lo, hi)
	if bit32.band(rawBits, 0x7FFFFFFF) == 0 or fbits == 0 then
		return rawBits
	end
	return rawBits - bit32.lshift(fbits, 23)
end

function Float754.ucvtfF64FromU64FixedBits(lo: number, hi: number, fbits: number): (number, number)
	local dLo: number, dHi: number = Float754.ucvtfF64FromU64Bits(lo, hi)
	if (dLo == 0 and dHi == 0) or fbits == 0 then
		return dLo, dHi
	end
	return dLo, dHi - bit32.lshift(fbits, 20)
end

function Float754.scvtfF64FromI64FixedBits(lo: number, hi: number, fbits: number): (number, number)
	local dLo: number, dHi: number = Float754.scvtfF64FromI64Bits(lo, hi)
	if (dLo == 0 and bit32.band(dHi, 0x7FFFFFFF) == 0) or fbits == 0 then
		return dLo, dHi
	end
	return dLo, dHi - bit32.lshift(fbits, 20)
end

-- Session 21: Exact ARMv8 fixed-point `FCVTZS`/`FCVTZU` with `#fbits` (zero double-rounding)
local function unpackF32Normalized(bits: number): (boolean, boolean, number, number, number)
	local b: number = bit32.band(bits, 0xFFFFFFFF)
	local sign: number = bit32.rshift(b, 31)
	local expField: number = bit32.extract(b, 23, 8)
	local frac: number = bit32.band(b, 0x7FFFFF)
	if expField == 0xFF then
		if frac ~= 0 then
			return true, false, sign, 0, 0
		end
		return false, true, sign, 0, 0
	end
	if expField == 0 then
		if frac == 0 then
			return false, false, sign, -10000, 0
		end
		local lz: number = bit32.countlz(frac) - 8 -- frac < 2^23 -> shift so bit 23 is set
		local sig: number = bit32.lshift(frac, lz)
		local exp: number = -126 - lz
		return false, false, sign, exp, sig
	end
	return false, false, sign, expField - 127, bit32.bor(frac, 0x800000)
end

local function unpackF64Normalized(lo: number, hi: number): (boolean, boolean, number, number, number, number)
	local l: number = bit32.band(lo, 0xFFFFFFFF)
	local h: number = bit32.band(hi, 0xFFFFFFFF)
	local sign: number = bit32.rshift(h, 31)
	local expField: number = bit32.extract(h, 20, 11)
	local fracHi: number = bit32.band(h, 0xFFFFF)
	if expField == 0x7FF then
		if fracHi ~= 0 or l ~= 0 then
			return true, false, sign, 0, 0, 0
		end
		return false, true, sign, 0, 0, 0
	end
	if expField == 0 then
		if fracHi == 0 and l == 0 then
			return false, false, sign, -10000, 0, 0
		end
		local lz: number
		if fracHi ~= 0 then
			lz = bit32.countlz(fracHi) - 11
		else
			lz = 21 + bit32.countlz(l)
		end
		local sLo: number, sHi: number = Int64.shl64(l, fracHi, lz)
		local exp: number = -1022 - lz
		return false, false, sign, exp, sLo, sHi
	end
	return false, false, sign, expField - 1023, l, bit32.bor(fracHi, 0x100000)
end

local function fcvtzFixed32Core(
	isNaN: boolean,
	isInf: boolean,
	sign: number,
	effExp: number,
	sigLo: number,
	sigHi: number,
	magBits: number,
	isSigned: boolean
): number
	if isNaN then
		return 0
	end
	if not isSigned then
		if sign == 1 then
			return 0
		end
		if isInf or effExp >= 32 then
			return 0xFFFFFFFF
		end
		if effExp < 0 or (sigLo == 0 and sigHi == 0) then
			return 0
		end
		local sh: number = effExp - magBits
		if sh >= 0 then
			local mLo: number, _ = Int64.shl64(sigLo, sigHi, sh)
			return mLo
		end
		local mLo: number, _ = Int64.shr64(sigLo, sigHi, -sh)
		return mLo
	end
	if isInf then
		return if sign == 1 then 0x80000000 else 0x7FFFFFFF
	end
	if effExp >= 31 then
		return if sign == 1 then 0x80000000 else 0x7FFFFFFF
	end
	if effExp < 0 or (sigLo == 0 and sigHi == 0) then
		return 0
	end
	local sh: number = effExp - magBits
	local mag: number
	if sh >= 0 then
		local mLo: number, _ = Int64.shl64(sigLo, sigHi, sh)
		mag = mLo
	else
		local mLo: number, _ = Int64.shr64(sigLo, sigHi, -sh)
		mag = mLo
	end
	if sign == 1 and mag ~= 0 then
		return bit32.band(0x100000000 - mag, 0xFFFFFFFF)
	end
	return mag
end

local function fcvtzFixed64Core(
	isNaN: boolean,
	isInf: boolean,
	sign: number,
	effExp: number,
	sigLo: number,
	sigHi: number,
	magBits: number,
	isSigned: boolean
): (number, number)
	if isNaN then
		return 0, 0
	end
	if not isSigned then
		if sign == 1 then
			return 0, 0
		end
		if isInf or effExp >= 64 then
			return 0xFFFFFFFF, 0xFFFFFFFF
		end
		if effExp < 0 or (sigLo == 0 and sigHi == 0) then
			return 0, 0
		end
		local sh: number = effExp - magBits
		if sh >= 0 then
			return Int64.shl64(sigLo, sigHi, sh)
		end
		return Int64.shr64(sigLo, sigHi, -sh)
	end
	if isInf then
		if sign == 1 then
			return 0x00000000, 0x80000000
		end
		return 0xFFFFFFFF, 0x7FFFFFFF
	end
	if effExp >= 63 then
		if sign == 1 then
			return 0x00000000, 0x80000000
		end
		return 0xFFFFFFFF, 0x7FFFFFFF
	end
	if effExp < 0 or (sigLo == 0 and sigHi == 0) then
		return 0, 0
	end
	local sh: number = effExp - magBits
	local mLo: number, mHi: number
	if sh >= 0 then
		mLo, mHi = Int64.shl64(sigLo, sigHi, sh)
	else
		mLo, mHi = Int64.shr64(sigLo, sigHi, -sh)
	end
	if sign == 1 and (mLo ~= 0 or mHi ~= 0) then
		return Int64.neg64(mLo, mHi)
	end
	return mLo, mHi
end

function Float754.fcvtzsI32FromF32FixedBits(bits: number, fbits: number): number
	local isNaN, isInf, sign, exp, sig = unpackF32Normalized(bits)
	return fcvtzFixed32Core(isNaN, isInf, sign, exp + fbits, sig, 0, 23, true)
end

function Float754.fcvtzuU32FromF32FixedBits(bits: number, fbits: number): number
	local isNaN, isInf, sign, exp, sig = unpackF32Normalized(bits)
	return fcvtzFixed32Core(isNaN, isInf, sign, exp + fbits, sig, 0, 23, false)
end

function Float754.fcvtzsI64FromF32FixedBits(bits: number, fbits: number): (number, number)
	local isNaN, isInf, sign, exp, sig = unpackF32Normalized(bits)
	return fcvtzFixed64Core(isNaN, isInf, sign, exp + fbits, sig, 0, 23, true)
end

function Float754.fcvtzuU64FromF32FixedBits(bits: number, fbits: number): (number, number)
	local isNaN, isInf, sign, exp, sig = unpackF32Normalized(bits)
	return fcvtzFixed64Core(isNaN, isInf, sign, exp + fbits, sig, 0, 23, false)
end

function Float754.fcvtzsI32FromF64FixedBits(lo: number, hi: number, fbits: number): number
	local isNaN, isInf, sign, exp, sLo, sHi = unpackF64Normalized(lo, hi)
	return fcvtzFixed32Core(isNaN, isInf, sign, exp + fbits, sLo, sHi, 52, true)
end

function Float754.fcvtzuU32FromF64FixedBits(lo: number, hi: number, fbits: number): number
	local isNaN, isInf, sign, exp, sLo, sHi = unpackF64Normalized(lo, hi)
	return fcvtzFixed32Core(isNaN, isInf, sign, exp + fbits, sLo, sHi, 52, false)
end

function Float754.fcvtzsI64FromF64FixedBits(lo: number, hi: number, fbits: number): (number, number)
	local isNaN, isInf, sign, exp, sLo, sHi = unpackF64Normalized(lo, hi)
	return fcvtzFixed64Core(isNaN, isInf, sign, exp + fbits, sLo, sHi, 52, true)
end

function Float754.fcvtzuU64FromF64FixedBits(lo: number, hi: number, fbits: number): (number, number)
	local isNaN, isInf, sign, exp, sLo, sHi = unpackF64Normalized(lo, hi)
	return fcvtzFixed64Core(isNaN, isInf, sign, exp + fbits, sLo, sHi, 52, false)
end

-- ARMv8 `FRINTX` under default FPCR.RMode=0 (RN) is bit-identical to `FRINTN` (ties-to-even)
function Float754.frintxF32Bits(bits: number): number
	return Float754.frintnF32Bits(bits)
end

function Float754.frintxF64Bits(lo: number, hi: number): (number, number)
	return Float754.frintnF64Bits(lo, hi)
end

-- ARMv8 `FACGT` (Floating-point absolute compare greater than: |a| > |b|, false on any NaN)
function Float754.facgtF32Bits(aBits: number, bBits: number): boolean
	if Float754.isNaNF32Bits(aBits) or Float754.isNaNF32Bits(bBits) then
		return false
	end
	local aa: number = bit32.band(aBits, 0x7FFFFFFF)
	local bb: number = bit32.band(bBits, 0x7FFFFFFF)
	return aa > bb
end

function Float754.facgtF64Bits(aLo: number, aHi: number, bLo: number, bHi: number): boolean
	if Float754.isNaNF64Bits(aLo, aHi) or Float754.isNaNF64Bits(bLo, bHi) then
		return false
	end
	local aaHi: number = bit32.band(aHi, 0x7FFFFFFF)
	local bbHi: number = bit32.band(bHi, 0x7FFFFFFF)
	if aaHi ~= bbHi then
		return aaHi > bbHi
	end
	return bit32.band(aLo, 0xFFFFFFFF) > bit32.band(bLo, 0xFFFFFFFF)
end

return Float754
