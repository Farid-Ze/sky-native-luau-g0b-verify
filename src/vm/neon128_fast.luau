--!strict
--!native
--!optimize 2

--[[
	src/vm/neon128_fast.luau
	Zero-Allocation In-Place 128-bit AArch64 ASIMD / NEON Engine (Auto-Lifter v12).

	Operates directly on the flat pre-allocated Structure-of-Arrays (SoA) register file
	(`cpu.q0, cpu.q1, cpu.q2, cpu.q3 : { number }`, 1-based indices `1..32` for `v0..v31`)
	with ZERO heap table allocations per instruction and 100% `vd == vn` / `vd == vm`
	aliasing safety (all source lanes are read into scalar locals before writing `q0[d]..q3[d]`).

	Invariants:
	  - Strictly 0 host `math.*` transcendentals and 0 non-Roblox / Lune-only APIs.
	  - Exact 0-ULP / 0-byte ARMv8 parity with `src/vm/neon128.luau` and Unicorn Engine ARM64.
	  - 64-bit D-register vector forms (`.8b`, `.4h`, `.2s`, `.1d`) strictly zero lanes `q2[d], q3[d]`.
]]

local Float754 = require("./float754")
local Int64 = require("./int64")

type Lanes = { number }

local band = bit32.band
local bor = bit32.bor
local bxor = bit32.bxor
local bnot = bit32.bnot
local btest = bit32.btest
local lshift = bit32.lshift
local rshift = bit32.rshift
local arshift = bit32.arshift
local lrotate = bit32.lrotate
local extract = bit32.extract

local fadd32 = Float754.addF32Bits
local fsub32 = Float754.subF32Bits
local fmul32 = Float754.mulF32Bits
local fdiv32 = Float754.divF32Bits
local fma32 = Float754.fmaF32Bits
local fmls32 = Float754.aarch64FmlsF32
local fneg32 = Float754.negF32Bits
local fabs32 = Float754.absF32Bits
local fabd32 = Float754.abdF32Bits
local fsqrt32 = Float754.sqrtF32Bits
local fmin32 = Float754.aarch64FminF32Bits
local fmax32 = Float754.aarch64FmaxF32Bits
local fminnm32 = Float754.aarch64FminnmF32Bits
local fmaxnm32 = Float754.aarch64FmaxnmF32Bits
local frecpe32 = Float754.aarch64FrecpeF32Bits
local frecps32 = Float754.aarch64FrecpsF32Bits
local frsqrte32 = Float754.aarch64FrsqrteF32Bits
local frsqrts32 = Float754.aarch64FrsqrtsF32Bits
local fcmpEq32 = Float754.aarch64FcmpEqF32
local fcmpGe32 = Float754.aarch64FcmpGeF32
local fcmpGt32 = Float754.aarch64FcmpGtF32
local fcmpMi32 = Float754.aarch64FcmpMiF32
local fcvtzs32 = Float754.fcvtzsI32FromF32Bits
local fcvtzu32 = Float754.fcvtzuU32FromF32Bits
local scvtf32 = Float754.scvtfF32FromI32Bits
local ucvtf32 = Float754.ucvtfF32FromU32Bits
local frinta32 = Float754.frintaF32Bits
local frintm32 = Float754.frintmF32Bits
local frintn32 = Float754.frintnF32Bits
local frintp32 = Float754.frintpF32Bits
local frintz32 = Float754.frintzF32Bits

local fadd64 = Float754.addF64Bits
local fsub64 = Float754.subF64Bits
local fmul64 = Float754.mulF64Bits
local fdiv64 = Float754.divF64Bits
local fma64 = Float754.fmaF64Bits
local fmsub64 = Float754.aarch64FmsubF64
local fneg64 = Float754.negF64Bits
local fabs64 = Float754.absF64Bits
local fsqrt64 = Float754.sqrtF64Bits
local fminnm64 = Float754.aarch64FminnmF64Bits
local fmaxnm64 = Float754.aarch64FmaxnmF64Bits
local fcmpGt64 = Float754.aarch64FcmpGtF64
local fcmpMi64 = Float754.aarch64FcmpMiF64

local mul32 = Int64.mul32
local madd32 = Int64.madd32
local sext8 = Int64.sext8
local sext16 = Int64.sext16
local sext32 = Int64.sext32
local add64 = Int64.add64
local sub64 = Int64.sub64
local neg64 = Int64.neg64
local shl64 = Int64.shl64
local shr64 = Int64.shr64
local sar64 = Int64.sar64
local cmpu64 = Int64.cmpu64
local cmps64 = Int64.cmps64

local NeonFast = {}

-- =========================================================================
-- Internal Zero-Alloc Word/Lane Helpers
-- =========================================================================

local function bswap32(w: number): number
	return bor(
		lshift(band(w, 0xFF), 24),
		lshift(band(w, 0xFF00), 8),
		rshift(band(w, 0xFF0000), 8),
		rshift(w, 24)
	)
end

local function add8bWord(a: number, b: number): number
	local b0: number = band(band(a, 0xFF) + band(b, 0xFF), 0xFF)
	local b1: number = band(extract(a, 8, 8) + extract(b, 8, 8), 0xFF)
	local b2: number = band(extract(a, 16, 8) + extract(b, 16, 8), 0xFF)
	local b3: number = band(rshift(a, 24) + rshift(b, 24), 0xFF)
	return bor(b0, lshift(b1, 8), lshift(b2, 16), lshift(b3, 24))
end

local function sub8bWord(a: number, b: number): number
	local b0: number = band(band(a, 0xFF) - band(b, 0xFF), 0xFF)
	local b1: number = band(extract(a, 8, 8) - extract(b, 8, 8), 0xFF)
	local b2: number = band(extract(a, 16, 8) - extract(b, 16, 8), 0xFF)
	local b3: number = band(rshift(a, 24) - rshift(b, 24), 0xFF)
	return bor(b0, lshift(b1, 8), lshift(b2, 16), lshift(b3, 24))
end

local function mul8bWord(a: number, b: number): number
	local b0: number = band(band(a, 0xFF) * band(b, 0xFF), 0xFF)
	local b1: number = band(extract(a, 8, 8) * extract(b, 8, 8), 0xFF)
	local b2: number = band(extract(a, 16, 8) * extract(b, 16, 8), 0xFF)
	local b3: number = band(rshift(a, 24) * rshift(b, 24), 0xFF)
	return bor(b0, lshift(b1, 8), lshift(b2, 16), lshift(b3, 24))
end

local function mla8bWord(d: number, a: number, b: number): number
	local b0: number = band(band(d, 0xFF) + band(a, 0xFF) * band(b, 0xFF), 0xFF)
	local b1: number = band(extract(d, 8, 8) + extract(a, 8, 8) * extract(b, 8, 8), 0xFF)
	local b2: number = band(extract(d, 16, 8) + extract(a, 16, 8) * extract(b, 16, 8), 0xFF)
	local b3: number = band(rshift(d, 24) + rshift(a, 24) * rshift(b, 24), 0xFF)
	return bor(b0, lshift(b1, 8), lshift(b2, 16), lshift(b3, 24))
end

local function add4hWord(a: number, b: number): number
	local h0: number = band(band(a, 0xFFFF) + band(b, 0xFFFF), 0xFFFF)
	local h1: number = band(rshift(a, 16) + rshift(b, 16), 0xFFFF)
	return bor(h0, lshift(h1, 16))
end

local function sub4hWord(a: number, b: number): number
	local h0: number = band(band(a, 0xFFFF) - band(b, 0xFFFF), 0xFFFF)
	local h1: number = band(rshift(a, 16) - rshift(b, 16), 0xFFFF)
	return bor(h0, lshift(h1, 16))
end

local function mul4hWord(a: number, b: number): number
	local h0: number = band(band(a, 0xFFFF) * band(b, 0xFFFF), 0xFFFF)
	local h1: number = band(rshift(a, 16) * rshift(b, 16), 0xFFFF)
	return bor(h0, lshift(h1, 16))
end

local function mla4hWord(d: number, a: number, b: number): number
	local h0: number = band(band(d, 0xFFFF) + band(a, 0xFFFF) * band(b, 0xFFFF), 0xFFFF)
	local h1: number = band(rshift(d, 16) + rshift(a, 16) * rshift(b, 16), 0xFFFF)
	return bor(h0, lshift(h1, 16))
end

local function popcnt8(b: number): number
	local c: number = b - band(rshift(b, 1), 0x55)
	c = band(c, 0x33) + band(rshift(c, 2), 0x33)
	return band(c + rshift(c, 4), 0x0F)
end

local function cntWordBytes(w: number): number
	return bor(
		popcnt8(band(w, 0xFF)),
		lshift(popcnt8(extract(w, 8, 8)), 8),
		lshift(popcnt8(extract(w, 16, 8)), 16),
		lshift(popcnt8(rshift(w, 24)), 24)
	)
end

local function sumWordBytes(w: number): number
	return band(w, 0xFF) + extract(w, 8, 8) + extract(w, 16, 8) + rshift(w, 24)
end

local function getByte4(w0: number, w1: number, w2: number, w3: number, idx: number): number
	local wi: number = rshift(idx, 2)
	local sh: number = lshift(band(idx, 3), 3)
	local w: number = if wi == 0 then w0 elseif wi == 1 then w1 elseif wi == 2 then w2 else w3
	return extract(w, sh, 8)
end

local function getHalf4(w0: number, w1: number, w2: number, w3: number, idx: number): number
	local wi: number = rshift(idx, 1)
	local sh: number = lshift(band(idx, 1), 4)
	local w: number = if wi == 0 then w0 elseif wi == 1 then w1 elseif wi == 2 then w2 else w3
	return extract(w, sh, 16)
end

local function cmpByte(x: number, y: number, kind: string): number
	local ok: boolean
	if kind == "eq" then
		ok = (x == y)
	elseif kind == "eq0" then
		ok = (x == 0)
	elseif kind == "lt0" then
		ok = (x >= 128)
	elseif kind == "hi" then
		ok = (x > y)
	elseif kind == "hs" then
		ok = (x >= y)
	elseif kind == "gt" then
		ok = (sext8(x) > sext8(y))
	elseif kind == "gt0" then
		ok = (x > 0 and x < 128)
	elseif kind == "ge" then
		ok = (sext8(x) >= sext8(y))
	elseif kind == "ge0" then
		ok = (x < 128)
	else
		ok = false
	end
	return if ok then 0xFF else 0
end

local function cmpByteWord(a: number, b: number, kind: string): number
	return bor(
		cmpByte(band(a, 0xFF), band(b, 0xFF), kind),
		lshift(cmpByte(extract(a, 8, 8), extract(b, 8, 8), kind), 8),
		lshift(cmpByte(extract(a, 16, 8), extract(b, 16, 8), kind), 16),
		lshift(cmpByte(rshift(a, 24), rshift(b, 24), kind), 24)
	)
end

local function cmpHalf(x: number, y: number, kind: string): number
	local ok: boolean
	if kind == "eq" then
		ok = (x == y)
	elseif kind == "eq0" then
		ok = (x == 0)
	elseif kind == "lt0" then
		ok = (x >= 32768)
	elseif kind == "hi" then
		ok = (x > y)
	elseif kind == "hs" then
		ok = (x >= y)
	elseif kind == "gt" then
		ok = (sext16(x) > sext16(y))
	elseif kind == "gt0" then
		ok = (x > 0 and x < 32768)
	elseif kind == "ge" then
		ok = (sext16(x) >= sext16(y))
	elseif kind == "ge0" then
		ok = (x < 32768)
	else
		ok = false
	end
	return if ok then 0xFFFF else 0
end

local function cmpHalfWord(a: number, b: number, kind: string): number
	return bor(
		cmpHalf(band(a, 0xFFFF), band(b, 0xFFFF), kind),
		lshift(cmpHalf(rshift(a, 16), rshift(b, 16), kind), 16)
	)
end

local function cmpWord(x: number, y: number, kind: string): number
	local ok: boolean
	if kind == "eq" then
		ok = (x == y)
	elseif kind == "eq0" then
		ok = (x == 0)
	elseif kind == "lt0" then
		ok = (x >= 0x80000000)
	elseif kind == "hi" then
		ok = (x > y)
	elseif kind == "hs" then
		ok = (x >= y)
	elseif kind == "gt" then
		ok = (sext32(x) > sext32(y))
	elseif kind == "gt0" then
		ok = (x > 0 and x < 0x80000000)
	elseif kind == "ge" then
		ok = (sext32(x) >= sext32(y))
	elseif kind == "ge0" then
		ok = (x < 0x80000000)
	else
		ok = false
	end
	return if ok then 0xFFFFFFFF else 0
end

local function cmpDword(xL: number, xH: number, yL: number, yH: number, kind: string): (number, number)
	local ok: boolean
	if kind == "eq" then
		ok = (xL == yL and xH == yH)
	elseif kind == "eq0" then
		ok = (xL == 0 and xH == 0)
	elseif kind == "lt0" then
		ok = btest(xH, 0x80000000)
	elseif kind == "hi" then
		ok = (cmpu64(xL, xH, yL, yH) > 0)
	elseif kind == "hs" then
		ok = (cmpu64(xL, xH, yL, yH) >= 0)
	elseif kind == "gt" then
		ok = (cmps64(xL, xH, yL, yH) > 0)
	elseif kind == "gt0" then
		ok = (cmps64(xL, xH, 0, 0) > 0)
	elseif kind == "ge" then
		ok = (cmps64(xL, xH, yL, yH) >= 0)
	elseif kind == "ge0" then
		ok = not btest(xH, 0x80000000)
	else
		ok = false
	end
	if ok then
		return 0xFFFFFFFF, 0xFFFFFFFF
	end
	return 0, 0
end

-- =========================================================================
-- 1. FP32 4-Lane (.4s) & 2-Lane (.2s) Arithmetic, FMA, NR, Compare, Rounding
-- =========================================================================

function NeonFast.fadd4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fadd32(q0[n], q0[m])
	local r1 = fadd32(q1[n], q1[m])
	local r2 = fadd32(q2[n], q2[m])
	local r3 = fadd32(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fsub4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fsub32(q0[n], q0[m])
	local r1 = fsub32(q1[n], q1[m])
	local r2 = fsub32(q2[n], q2[m])
	local r3 = fsub32(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fmul4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fmul32(q0[n], q0[m])
	local r1 = fmul32(q1[n], q1[m])
	local r2 = fmul32(q2[n], q2[m])
	local r3 = fmul32(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fdiv4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fdiv32(q0[n], q0[m])
	local r1 = fdiv32(q1[n], q1[m])
	local r2 = fdiv32(q2[n], q2[m])
	local r3 = fdiv32(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fadd2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fadd32(q0[n], q0[m])
	local r1 = fadd32(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fsub2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fsub32(q0[n], q0[m])
	local r1 = fsub32(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fmul2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fmul32(q0[n], q0[m])
	local r1 = fmul32(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fdiv2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fdiv32(q0[n], q0[m])
	local r1 = fdiv32(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fmla4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fma32(q0[n], q0[m], q0[d])
	local r1 = fma32(q1[n], q1[m], q1[d])
	local r2 = fma32(q2[n], q2[m], q2[d])
	local r3 = fma32(q3[n], q3[m], q3[d])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fmls4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fmls32(q0[d], q0[n], q0[m])
	local r1 = fmls32(q1[d], q1[n], q1[m])
	local r2 = fmls32(q2[d], q2[n], q2[m])
	local r3 = fmls32(q3[d], q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fmla2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fma32(q0[n], q0[m], q0[d])
	local r1 = fma32(q1[n], q1[m], q1[d])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fmls2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fmls32(q0[d], q0[n], q0[m])
	local r1 = fmls32(q1[d], q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fmul4sLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, lane: number)
	local s: number = if lane == 0 then q0[m] elseif lane == 1 then q1[m] elseif lane == 2 then q2[m] else q3[m]
	local r0 = fmul32(q0[n], s)
	local r1 = fmul32(q1[n], s)
	local r2 = fmul32(q2[n], s)
	local r3 = fmul32(q3[n], s)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fmul2sLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, lane: number)
	local s: number = if lane == 0 then q0[m] elseif lane == 1 then q1[m] elseif lane == 2 then q2[m] else q3[m]
	local r0 = fmul32(q0[n], s)
	local r1 = fmul32(q1[n], s)
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fmla4sLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, lane: number)
	local s: number = if lane == 0 then q0[m] elseif lane == 1 then q1[m] elseif lane == 2 then q2[m] else q3[m]
	local r0 = fma32(q0[n], s, q0[d])
	local r1 = fma32(q1[n], s, q1[d])
	local r2 = fma32(q2[n], s, q2[d])
	local r3 = fma32(q3[n], s, q3[d])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fmls4sLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, lane: number)
	local s: number = if lane == 0 then q0[m] elseif lane == 1 then q1[m] elseif lane == 2 then q2[m] else q3[m]
	local r0 = fmls32(q0[d], q0[n], s)
	local r1 = fmls32(q1[d], q1[n], s)
	local r2 = fmls32(q2[d], q2[n], s)
	local r3 = fmls32(q3[d], q3[n], s)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fmla2sLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, lane: number)
	local s: number = if lane == 0 then q0[m] elseif lane == 1 then q1[m] elseif lane == 2 then q2[m] else q3[m]
	local r0 = fma32(q0[n], s, q0[d])
	local r1 = fma32(q1[n], s, q1[d])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fmls2sLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, lane: number)
	local s: number = if lane == 0 then q0[m] elseif lane == 1 then q1[m] elseif lane == 2 then q2[m] else q3[m]
	local r0 = fmls32(q0[d], q0[n], s)
	local r1 = fmls32(q1[d], q1[n], s)
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fneg4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = fneg32(q0[n])
	local r1 = fneg32(q1[n])
	local r2 = fneg32(q2[n])
	local r3 = fneg32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fneg2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = fneg32(q0[n])
	local r1 = fneg32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fabs4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = fabs32(q0[n])
	local r1 = fabs32(q1[n])
	local r2 = fabs32(q2[n])
	local r3 = fabs32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fabs2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = fabs32(q0[n])
	local r1 = fabs32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fsqrt4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = fsqrt32(q0[n])
	local r1 = fsqrt32(q1[n])
	local r2 = fsqrt32(q2[n])
	local r3 = fsqrt32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fsqrt2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = fsqrt32(q0[n])
	local r1 = fsqrt32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fabd4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fabd32(q0[n], q0[m])
	local r1 = fabd32(q1[n], q1[m])
	local r2 = fabd32(q2[n], q2[m])
	local r3 = fabd32(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fabd2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fabd32(q0[n], q0[m])
	local r1 = fabd32(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fmin4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fmin32(q0[n], q0[m])
	local r1 = fmin32(q1[n], q1[m])
	local r2 = fmin32(q2[n], q2[m])
	local r3 = fmin32(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fmax4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fmax32(q0[n], q0[m])
	local r1 = fmax32(q1[n], q1[m])
	local r2 = fmax32(q2[n], q2[m])
	local r3 = fmax32(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fmin2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fmin32(q0[n], q0[m])
	local r1 = fmin32(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fmax2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fmax32(q0[n], q0[m])
	local r1 = fmax32(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fminnm4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fminnm32(q0[n], q0[m])
	local r1 = fminnm32(q1[n], q1[m])
	local r2 = fminnm32(q2[n], q2[m])
	local r3 = fminnm32(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fmaxnm4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fmaxnm32(q0[n], q0[m])
	local r1 = fmaxnm32(q1[n], q1[m])
	local r2 = fmaxnm32(q2[n], q2[m])
	local r3 = fmaxnm32(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fminnm2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fminnm32(q0[n], q0[m])
	local r1 = fminnm32(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fmaxnm2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fmaxnm32(q0[n], q0[m])
	local r1 = fmaxnm32(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.frecpe4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frecpe32(q0[n])
	local r1 = frecpe32(q1[n])
	local r2 = frecpe32(q2[n])
	local r3 = frecpe32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.frecpe2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frecpe32(q0[n])
	local r1 = frecpe32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.frecps4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = frecps32(q0[n], q0[m])
	local r1 = frecps32(q1[n], q1[m])
	local r2 = frecps32(q2[n], q2[m])
	local r3 = frecps32(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.frecps2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = frecps32(q0[n], q0[m])
	local r1 = frecps32(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.frsqrte4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frsqrte32(q0[n])
	local r1 = frsqrte32(q1[n])
	local r2 = frsqrte32(q2[n])
	local r3 = frsqrte32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.frsqrte2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frsqrte32(q0[n])
	local r1 = frsqrte32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.frsqrts4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = frsqrts32(q0[n], q0[m])
	local r1 = frsqrts32(q1[n], q1[m])
	local r2 = frsqrts32(q2[n], q2[m])
	local r3 = frsqrts32(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.frsqrts2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = frsqrts32(q0[n], q0[m])
	local r1 = frsqrts32(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fcmeq4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if fcmpEq32(q0[n], q0[m]) then 0xFFFFFFFF else 0
	local r1 = if fcmpEq32(q1[n], q1[m]) then 0xFFFFFFFF else 0
	local r2 = if fcmpEq32(q2[n], q2[m]) then 0xFFFFFFFF else 0
	local r3 = if fcmpEq32(q3[n], q3[m]) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fcmge4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if fcmpGe32(q0[n], q0[m]) then 0xFFFFFFFF else 0
	local r1 = if fcmpGe32(q1[n], q1[m]) then 0xFFFFFFFF else 0
	local r2 = if fcmpGe32(q2[n], q2[m]) then 0xFFFFFFFF else 0
	local r3 = if fcmpGe32(q3[n], q3[m]) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fcmgt4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if fcmpGt32(q0[n], q0[m]) then 0xFFFFFFFF else 0
	local r1 = if fcmpGt32(q1[n], q1[m]) then 0xFFFFFFFF else 0
	local r2 = if fcmpGt32(q2[n], q2[m]) then 0xFFFFFFFF else 0
	local r3 = if fcmpGt32(q3[n], q3[m]) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fcmgt2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if fcmpGt32(q0[n], q0[m]) then 0xFFFFFFFF else 0
	local r1 = if fcmpGt32(q1[n], q1[m]) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fcmeq2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if fcmpEq32(q0[n], q0[m]) then 0xFFFFFFFF else 0
	local r1 = if fcmpEq32(q1[n], q1[m]) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fcmge2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if fcmpGe32(q0[n], q0[m]) then 0xFFFFFFFF else 0
	local r1 = if fcmpGe32(q1[n], q1[m]) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fcmgtZero4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = if fcmpGt32(q0[n], 0) then 0xFFFFFFFF else 0
	local r1 = if fcmpGt32(q1[n], 0) then 0xFFFFFFFF else 0
	local r2 = if fcmpGt32(q2[n], 0) then 0xFFFFFFFF else 0
	local r3 = if fcmpGt32(q3[n], 0) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fcmgtZero2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = if fcmpGt32(q0[n], 0) then 0xFFFFFFFF else 0
	local r1 = if fcmpGt32(q1[n], 0) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fcmgeZero4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = if fcmpGe32(q0[n], 0) then 0xFFFFFFFF else 0
	local r1 = if fcmpGe32(q1[n], 0) then 0xFFFFFFFF else 0
	local r2 = if fcmpGe32(q2[n], 0) then 0xFFFFFFFF else 0
	local r3 = if fcmpGe32(q3[n], 0) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fcvtl2d_2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local l0, h0 = Float754.fcvtF32ToF64Bits(q0[n])
	local l1, h1 = Float754.fcvtF32ToF64Bits(q1[n])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fcmltZero4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = if fcmpMi32(q0[n], 0) then 0xFFFFFFFF else 0
	local r1 = if fcmpMi32(q1[n], 0) then 0xFFFFFFFF else 0
	local r2 = if fcmpMi32(q2[n], 0) then 0xFFFFFFFF else 0
	local r3 = if fcmpMi32(q3[n], 0) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fcmltZero2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = if fcmpMi32(q0[n], 0) then 0xFFFFFFFF else 0
	local r1 = if fcmpMi32(q1[n], 0) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.faddp4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fadd32(q0[n], q1[n])
	local r1 = fadd32(q2[n], q3[n])
	local r2 = fadd32(q0[m], q1[m])
	local r3 = fadd32(q2[m], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.faddp2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = fadd32(q0[n], q1[n])
	local r1 = fadd32(q0[m], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fcvtzs4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = fcvtzs32(q0[n])
	local r1 = fcvtzs32(q1[n])
	local r2 = fcvtzs32(q2[n])
	local r3 = fcvtzs32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fcvtzs2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = fcvtzs32(q0[n])
	local r1 = fcvtzs32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.fcvtzu4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = fcvtzu32(q0[n])
	local r1 = fcvtzu32(q1[n])
	local r2 = fcvtzu32(q2[n])
	local r3 = fcvtzu32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.fcvtzu2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = fcvtzu32(q0[n])
	local r1 = fcvtzu32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.scvtf4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = scvtf32(q0[n])
	local r1 = scvtf32(q1[n])
	local r2 = scvtf32(q2[n])
	local r3 = scvtf32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.scvtf2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = scvtf32(q0[n])
	local r1 = scvtf32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.ucvtf4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = ucvtf32(q0[n])
	local r1 = ucvtf32(q1[n])
	local r2 = ucvtf32(q2[n])
	local r3 = ucvtf32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.ucvtf2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = ucvtf32(q0[n])
	local r1 = ucvtf32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.frinta4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frinta32(q0[n]); local r1 = frinta32(q1[n]); local r2 = frinta32(q2[n]); local r3 = frinta32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.frintm4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frintm32(q0[n]); local r1 = frintm32(q1[n]); local r2 = frintm32(q2[n]); local r3 = frintm32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.frintn4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frintn32(q0[n]); local r1 = frintn32(q1[n]); local r2 = frintn32(q2[n]); local r3 = frintn32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.frintp4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frintp32(q0[n]); local r1 = frintp32(q1[n]); local r2 = frintp32(q2[n]); local r3 = frintp32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.frintz4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frintz32(q0[n]); local r1 = frintz32(q1[n]); local r2 = frintz32(q2[n]); local r3 = frintz32(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.frinta2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frinta32(q0[n]); local r1 = frinta32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.frintm2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frintm32(q0[n]); local r1 = frintm32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.frintn2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frintn32(q0[n]); local r1 = frintn32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.frintp2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frintp32(q0[n]); local r1 = frintp32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.frintz2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = frintz32(q0[n]); local r1 = frintz32(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

-- =========================================================================
-- 2. FP64 2-Lane (.2d) Arithmetic & FMA
-- =========================================================================

function NeonFast.fadd2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local l0, h0 = fadd64(q0[n], q1[n], q0[m], q1[m])
	local l1, h1 = fadd64(q2[n], q3[n], q2[m], q3[m])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fsub2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local l0, h0 = fsub64(q0[n], q1[n], q0[m], q1[m])
	local l1, h1 = fsub64(q2[n], q3[n], q2[m], q3[m])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fmul2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local l0, h0 = fmul64(q0[n], q1[n], q0[m], q1[m])
	local l1, h1 = fmul64(q2[n], q3[n], q2[m], q3[m])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fdiv2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local l0, h0 = fdiv64(q0[n], q1[n], q0[m], q1[m])
	local l1, h1 = fdiv64(q2[n], q3[n], q2[m], q3[m])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fneg2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local l0, h0 = fneg64(q0[n], q1[n])
	local l1, h1 = fneg64(q2[n], q3[n])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fabs2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local l0, h0 = fabs64(q0[n], q1[n])
	local l1, h1 = fabs64(q2[n], q3[n])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fsqrt2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local l0, h0 = fsqrt64(q0[n], q1[n])
	local l1, h1 = fsqrt64(q2[n], q3[n])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fmla2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local l0, h0 = fma64(q0[n], q1[n], q0[m], q1[m], q0[d], q1[d])
	local l1, h1 = fma64(q2[n], q3[n], q2[m], q3[m], q2[d], q3[d])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fmls2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local l0, h0 = fmsub64(q0[n], q1[n], q0[m], q1[m], q0[d], q1[d])
	local l1, h1 = fmsub64(q2[n], q3[n], q2[m], q3[m], q2[d], q3[d])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fmul2dLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, lane: number)
	local blo: number = if lane == 0 then q0[m] else q2[m]
	local bhi: number = if lane == 0 then q1[m] else q3[m]
	local l0, h0 = fmul64(q0[n], q1[n], blo, bhi)
	local l1, h1 = fmul64(q2[n], q3[n], blo, bhi)
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fmla2dLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, lane: number)
	local blo: number = if lane == 0 then q0[m] else q2[m]
	local bhi: number = if lane == 0 then q1[m] else q3[m]
	local l0, h0 = fma64(q0[n], q1[n], blo, bhi, q0[d], q1[d])
	local l1, h1 = fma64(q2[n], q3[n], blo, bhi, q2[d], q3[d])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fmls2dLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, lane: number)
	local blo: number = if lane == 0 then q0[m] else q2[m]
	local bhi: number = if lane == 0 then q1[m] else q3[m]
	local l0, h0 = fmsub64(q0[n], q1[n], blo, bhi, q0[d], q1[d])
	local l1, h1 = fmsub64(q2[n], q3[n], blo, bhi, q2[d], q3[d])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fcmgt2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local m0 = if fcmpGt64(q0[n], q1[n], q0[m], q1[m]) then 0xFFFFFFFF else 0
	local m1 = if fcmpGt64(q2[n], q3[n], q2[m], q3[m]) then 0xFFFFFFFF else 0
	q0[d] = m0; q1[d] = m0; q2[d] = m1; q3[d] = m1
end

function NeonFast.fcmgtZero2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local m0 = if fcmpGt64(q0[n], q1[n], 0, 0) then 0xFFFFFFFF else 0
	local m1 = if fcmpGt64(q2[n], q3[n], 0, 0) then 0xFFFFFFFF else 0
	q0[d] = m0; q1[d] = m0; q2[d] = m1; q3[d] = m1
end

function NeonFast.fcmltZero2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local m0 = if fcmpMi64(q0[n], q1[n], 0, 0) then 0xFFFFFFFF else 0
	local m1 = if fcmpMi64(q2[n], q3[n], 0, 0) then 0xFFFFFFFF else 0
	q0[d] = m0; q1[d] = m0; q2[d] = m1; q3[d] = m1
end

-- =========================================================================
-- 3. Bitwise & Select Ops (.16b / .8b / .2s / .4s)
-- =========================================================================

function NeonFast.and16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = band(q0[n], q0[m]); local r1 = band(q1[n], q1[m])
	local r2 = band(q2[n], q2[m]); local r3 = band(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.and8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = band(q0[n], q0[m]); local r1 = band(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.orr16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = bor(q0[n], q0[m]); local r1 = bor(q1[n], q1[m])
	local r2 = bor(q2[n], q2[m]); local r3 = bor(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.orr8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = bor(q0[n], q0[m]); local r1 = bor(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.eor16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = bxor(q0[n], q0[m]); local r1 = bxor(q1[n], q1[m])
	local r2 = bxor(q2[n], q2[m]); local r3 = bxor(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.eor8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = bxor(q0[n], q0[m]); local r1 = bxor(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.bic16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = band(q0[n], bnot(q0[m])); local r1 = band(q1[n], bnot(q1[m]))
	local r2 = band(q2[n], bnot(q2[m])); local r3 = band(q3[n], bnot(q3[m]))
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.bic8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = band(q0[n], bnot(q0[m])); local r1 = band(q1[n], bnot(q1[m]))
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.orn16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = bor(q0[n], bnot(q0[m])); local r1 = bor(q1[n], bnot(q1[m]))
	local r2 = bor(q2[n], bnot(q2[m])); local r3 = bor(q3[n], bnot(q3[m]))
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.orn8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = bor(q0[n], bnot(q0[m])); local r1 = bor(q1[n], bnot(q1[m]))
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.not16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = bnot(q0[n]); local r1 = bnot(q1[n]); local r2 = bnot(q2[n]); local r3 = bnot(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.not8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = bnot(q0[n]); local r1 = bnot(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.bit16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, src: number, mask: number)
	local r0 = bor(band(q0[d], bnot(q0[mask])), band(q0[src], q0[mask]))
	local r1 = bor(band(q1[d], bnot(q1[mask])), band(q1[src], q1[mask]))
	local r2 = bor(band(q2[d], bnot(q2[mask])), band(q2[src], q2[mask]))
	local r3 = bor(band(q3[d], bnot(q3[mask])), band(q3[src], q3[mask]))
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.bit8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, src: number, mask: number)
	local r0 = bor(band(q0[d], bnot(q0[mask])), band(q0[src], q0[mask]))
	local r1 = bor(band(q1[d], bnot(q1[mask])), band(q1[src], q1[mask]))
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.bif16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, src: number, mask: number)
	local r0 = bor(band(q0[d], q0[mask]), band(q0[src], bnot(q0[mask])))
	local r1 = bor(band(q1[d], q1[mask]), band(q1[src], bnot(q1[mask])))
	local r2 = bor(band(q2[d], q2[mask]), band(q2[src], bnot(q2[mask])))
	local r3 = bor(band(q3[d], q3[mask]), band(q3[src], bnot(q3[mask])))
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.bif8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, src: number, mask: number)
	local r0 = bor(band(q0[d], q0[mask]), band(q0[src], bnot(q0[mask])))
	local r1 = bor(band(q1[d], q1[mask]), band(q1[src], bnot(q1[mask])))
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.bsl16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, ifTrue: number, ifFalse: number)
	local r0 = bor(band(q0[ifTrue], q0[d]), band(q0[ifFalse], bnot(q0[d])))
	local r1 = bor(band(q1[ifTrue], q1[d]), band(q1[ifFalse], bnot(q1[d])))
	local r2 = bor(band(q2[ifTrue], q2[d]), band(q2[ifFalse], bnot(q2[d])))
	local r3 = bor(band(q3[ifTrue], q3[d]), band(q3[ifFalse], bnot(q3[d])))
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.bsl8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, ifTrue: number, ifFalse: number)
	local r0 = bor(band(q0[ifTrue], q0[d]), band(q0[ifFalse], bnot(q0[d])))
	local r1 = bor(band(q1[ifTrue], q1[d]), band(q1[ifFalse], bnot(q1[d])))
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.bic2sImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, mask32: number)
	local inv = bnot(mask32)
	local r0 = band(q0[n], inv); local r1 = band(q1[n], inv)
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.bic4sImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, mask32: number)
	local inv = bnot(mask32)
	local r0 = band(q0[n], inv); local r1 = band(q1[n], inv)
	local r2 = band(q2[n], inv); local r3 = band(q3[n], inv)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.orr2sImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, mask32: number)
	local r0 = bor(q0[n], mask32); local r1 = bor(q1[n], mask32)
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.orr4sImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, mask32: number)
	local r0 = bor(q0[n], mask32); local r1 = bor(q1[n], mask32)
	local r2 = bor(q2[n], mask32); local r3 = bor(q3[n], mask32)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

-- =========================================================================
-- 4. Integer Vector Arithmetic & Multiply-Accumulate (incl. v12 mla8b/16b/4h/8h)
-- =========================================================================

function NeonFast.add8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = add8bWord(q0[n], q0[m]); local r1 = add8bWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.add16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = add8bWord(q0[n], q0[m]); local r1 = add8bWord(q1[n], q1[m])
	local r2 = add8bWord(q2[n], q2[m]); local r3 = add8bWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.add4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = add4hWord(q0[n], q0[m]); local r1 = add4hWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.add8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = add4hWord(q0[n], q0[m]); local r1 = add4hWord(q1[n], q1[m])
	local r2 = add4hWord(q2[n], q2[m]); local r3 = add4hWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.add2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = band(q0[n] + q0[m], 0xFFFFFFFF); local r1 = band(q1[n] + q1[m], 0xFFFFFFFF)
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.add4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = band(q0[n] + q0[m], 0xFFFFFFFF); local r1 = band(q1[n] + q1[m], 0xFFFFFFFF)
	local r2 = band(q2[n] + q2[m], 0xFFFFFFFF); local r3 = band(q3[n] + q3[m], 0xFFFFFFFF)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.add2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local l0, h0 = add64(q0[n], q1[n], q0[m], q1[m])
	local l1, h1 = add64(q2[n], q3[n], q2[m], q3[m])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.sub8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = sub8bWord(q0[n], q0[m]); local r1 = sub8bWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.sub16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = sub8bWord(q0[n], q0[m]); local r1 = sub8bWord(q1[n], q1[m])
	local r2 = sub8bWord(q2[n], q2[m]); local r3 = sub8bWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.sub4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = sub4hWord(q0[n], q0[m]); local r1 = sub4hWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.sub8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = sub4hWord(q0[n], q0[m]); local r1 = sub4hWord(q1[n], q1[m])
	local r2 = sub4hWord(q2[n], q2[m]); local r3 = sub4hWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.sub2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = band(q0[n] - q0[m], 0xFFFFFFFF); local r1 = band(q1[n] - q1[m], 0xFFFFFFFF)
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.sub4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = band(q0[n] - q0[m], 0xFFFFFFFF); local r1 = band(q1[n] - q1[m], 0xFFFFFFFF)
	local r2 = band(q2[n] - q2[m], 0xFFFFFFFF); local r3 = band(q3[n] - q3[m], 0xFFFFFFFF)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.sub2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local l0, h0 = sub64(q0[n], q1[n], q0[m], q1[m])
	local l1, h1 = sub64(q2[n], q3[n], q2[m], q3[m])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.mul8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = mul8bWord(q0[n], q0[m]); local r1 = mul8bWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.mul16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = mul8bWord(q0[n], q0[m]); local r1 = mul8bWord(q1[n], q1[m])
	local r2 = mul8bWord(q2[n], q2[m]); local r3 = mul8bWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.mul4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = mul4hWord(q0[n], q0[m]); local r1 = mul4hWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.mul8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = mul4hWord(q0[n], q0[m]); local r1 = mul4hWord(q1[n], q1[m])
	local r2 = mul4hWord(q2[n], q2[m]); local r3 = mul4hWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.mul2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = mul32(q0[n], q0[m]); local r1 = mul32(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.mul4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = mul32(q0[n], q0[m]); local r1 = mul32(q1[n], q1[m])
	local r2 = mul32(q2[n], q2[m]); local r3 = mul32(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.mla8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = mla8bWord(q0[d], q0[n], q0[m])
	local r1 = mla8bWord(q1[d], q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.mla16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = mla8bWord(q0[d], q0[n], q0[m])
	local r1 = mla8bWord(q1[d], q1[n], q1[m])
	local r2 = mla8bWord(q2[d], q2[n], q2[m])
	local r3 = mla8bWord(q3[d], q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.mla4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = mla4hWord(q0[d], q0[n], q0[m])
	local r1 = mla4hWord(q1[d], q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.mla8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = mla4hWord(q0[d], q0[n], q0[m])
	local r1 = mla4hWord(q1[d], q1[n], q1[m])
	local r2 = mla4hWord(q2[d], q2[n], q2[m])
	local r3 = mla4hWord(q3[d], q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.mla2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = madd32(q0[n], q0[m], q0[d])
	local r1 = madd32(q1[n], q1[m], q1[d])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.mla4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = madd32(q0[n], q0[m], q0[d])
	local r1 = madd32(q1[n], q1[m], q1[d])
	local r2 = madd32(q2[n], q2[m], q2[d])
	local r3 = madd32(q3[n], q3[m], q3[d])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.smax2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if sext32(q0[n]) >= sext32(q0[m]) then q0[n] else q0[m]
	local r1 = if sext32(q1[n]) >= sext32(q1[m]) then q1[n] else q1[m]
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.smax4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if sext32(q0[n]) >= sext32(q0[m]) then q0[n] else q0[m]
	local r1 = if sext32(q1[n]) >= sext32(q1[m]) then q1[n] else q1[m]
	local r2 = if sext32(q2[n]) >= sext32(q2[m]) then q2[n] else q2[m]
	local r3 = if sext32(q3[n]) >= sext32(q3[m]) then q3[n] else q3[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.smin2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if sext32(q0[n]) <= sext32(q0[m]) then q0[n] else q0[m]
	local r1 = if sext32(q1[n]) <= sext32(q1[m]) then q1[n] else q1[m]
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.smin4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if sext32(q0[n]) <= sext32(q0[m]) then q0[n] else q0[m]
	local r1 = if sext32(q1[n]) <= sext32(q1[m]) then q1[n] else q1[m]
	local r2 = if sext32(q2[n]) <= sext32(q2[m]) then q2[n] else q2[m]
	local r3 = if sext32(q3[n]) <= sext32(q3[m]) then q3[n] else q3[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.umax2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if q0[n] >= q0[m] then q0[n] else q0[m]
	local r1 = if q1[n] >= q1[m] then q1[n] else q1[m]
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.umax4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if q0[n] >= q0[m] then q0[n] else q0[m]
	local r1 = if q1[n] >= q1[m] then q1[n] else q1[m]
	local r2 = if q2[n] >= q2[m] then q2[n] else q2[m]
	local r3 = if q3[n] >= q3[m] then q3[n] else q3[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.umin2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if q0[n] <= q0[m] then q0[n] else q0[m]
	local r1 = if q1[n] <= q1[m] then q1[n] else q1[m]
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.umin4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if q0[n] <= q0[m] then q0[n] else q0[m]
	local r1 = if q1[n] <= q1[m] then q1[n] else q1[m]
	local r2 = if q2[n] <= q2[m] then q2[n] else q2[m]
	local r3 = if q3[n] <= q3[m] then q3[n] else q3[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.neg2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = band(0 - q0[n], 0xFFFFFFFF); local r1 = band(0 - q1[n], 0xFFFFFFFF)
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.neg4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = band(0 - q0[n], 0xFFFFFFFF); local r1 = band(0 - q1[n], 0xFFFFFFFF)
	local r2 = band(0 - q2[n], 0xFFFFFFFF); local r3 = band(0 - q3[n], 0xFFFFFFFF)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

-- =========================================================================
-- 5. Permutes, EXT, REV64 (incl. v12 .8b/.16b/.4h/.8h), DUP, Lane Setters
-- =========================================================================

function NeonFast.ext16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, byteShift: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b1, b2 = q0[m], q1[m], q2[m]
	if byteShift == 0 then
		q0[d] = a0; q1[d] = a1; q2[d] = a2; q3[d] = a3
	elseif byteShift == 4 then
		q0[d] = a1; q1[d] = a2; q2[d] = a3; q3[d] = b0
	elseif byteShift == 8 then
		q0[d] = a2; q1[d] = a3; q2[d] = b0; q3[d] = b1
	elseif byteShift == 12 then
		q0[d] = a3; q1[d] = b0; q2[d] = b1; q3[d] = b2
	else
		error("Unsupported NeonFast.ext16b byteShift")
	end
end

function NeonFast.ext8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, byteShift: number)
	local a0, a1 = q0[n], q1[n]
	local b0 = q0[m]
	if byteShift == 0 then
		q0[d] = a0; q1[d] = a1; q2[d] = 0; q3[d] = 0
	elseif byteShift == 4 then
		q0[d] = a1; q1[d] = b0; q2[d] = 0; q3[d] = 0
	else
		error("Unsupported NeonFast.ext8b byteShift")
	end
end

function NeonFast.ext16bAny(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, idx: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
	local r0, r1, r2, r3 = 0, 0, 0, 0
	for i = 0, 15 do
		local pos = idx + i
		local bv = if pos < 16 then getByte4(a0, a1, a2, a3, pos) else getByte4(b0, b1, b2, b3, pos - 16)
		local sh = lshift(band(i, 3), 3)
		local wi = rshift(i, 2)
		if wi == 0 then
			r0 = bor(r0, lshift(bv, sh))
		elseif wi == 1 then
			r1 = bor(r1, lshift(bv, sh))
		elseif wi == 2 then
			r2 = bor(r2, lshift(bv, sh))
		else
			r3 = bor(r3, lshift(bv, sh))
		end
	end
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.ext8bAny(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, idx: number)
	local a0, a1 = q0[n], q1[n]
	local b0, b1 = q0[m], q1[m]
	local r0, r1 = 0, 0
	for i = 0, 7 do
		local pos = idx + i
		local bv = if pos < 8 then getByte4(a0, a1, 0, 0, pos) else getByte4(b0, b1, 0, 0, pos - 8)
		local sh = lshift(band(i, 3), 3)
		if i < 4 then
			r0 = bor(r0, lshift(bv, sh))
		else
			r1 = bor(r1, lshift(bv, sh))
		end
	end
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.rev64_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = bswap32(q1[n]); local r1 = bswap32(q0[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.rev64_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = bswap32(q1[n]); local r1 = bswap32(q0[n])
	local r2 = bswap32(q3[n]); local r3 = bswap32(q2[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.rev64_4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = lrotate(q1[n], 16); local r1 = lrotate(q0[n], 16)
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.rev64_8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = lrotate(q1[n], 16); local r1 = lrotate(q0[n], 16)
	local r2 = lrotate(q3[n], 16); local r3 = lrotate(q2[n], 16)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.rev64_2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = q1[n]; local r1 = q0[n]
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.rev64_4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = q1[n]; local r1 = q0[n]; local r2 = q3[n]; local r3 = q2[n]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.zip1_2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q0[n]; local r1 = q0[m]
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.zip2_2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q1[n]; local r1 = q1[m]
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.zip1_4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q0[n]; local r1 = q0[m]; local r2 = q1[n]; local r3 = q1[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.zip2_4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q2[n]; local r1 = q2[m]; local r2 = q3[n]; local r3 = q3[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.zip1_2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q0[n]; local r1 = q1[n]; local r2 = q0[m]; local r3 = q1[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.zip2_2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q2[n]; local r1 = q3[n]; local r2 = q2[m]; local r3 = q3[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.uzp1_2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q0[n]; local r1 = q0[m]
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.uzp2_2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q1[n]; local r1 = q1[m]
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.uzp1_4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q0[n]; local r1 = q2[n]; local r2 = q0[m]; local r3 = q2[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.uzp2_4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q1[n]; local r1 = q3[n]; local r2 = q1[m]; local r3 = q3[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.uzp1_2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q0[n]; local r1 = q1[n]; local r2 = q0[m]; local r3 = q1[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.uzp2_2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q2[n]; local r1 = q3[n]; local r2 = q2[m]; local r3 = q3[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.trn1_2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q0[n]; local r1 = q0[m]
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.trn2_2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q1[n]; local r1 = q1[m]
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.trn1_4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q0[n]; local r1 = q0[m]; local r2 = q2[n]; local r3 = q2[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.trn2_4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q1[n]; local r1 = q1[m]; local r2 = q3[n]; local r3 = q3[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.trn1_2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q0[n]; local r1 = q1[n]; local r2 = q0[m]; local r3 = q1[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.trn2_2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = q2[n]; local r1 = q3[n]; local r2 = q2[m]; local r3 = q3[m]
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.dup4sLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, lane: number)
	local v = if lane == 0 then q0[n] elseif lane == 1 then q1[n] elseif lane == 2 then q2[n] else q3[n]
	q0[d] = v; q1[d] = v; q2[d] = v; q3[d] = v
end

function NeonFast.dup2sLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, lane: number)
	local v = if lane == 0 then q0[n] elseif lane == 1 then q1[n] elseif lane == 2 then q2[n] else q3[n]
	q0[d] = v; q1[d] = v; q2[d] = 0; q3[d] = 0
end

function NeonFast.dup2dLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, lane: number)
	local lo = if lane == 0 then q0[n] else q2[n]
	local hi = if lane == 0 then q1[n] else q3[n]
	q0[d] = lo; q1[d] = hi; q2[d] = lo; q3[d] = hi
end

function NeonFast.dup4hLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, lane: number)
	local h = getHalf4(q0[n], q1[n], q2[n], q3[n], lane)
	local w = bor(h, lshift(h, 16))
	q0[d] = w; q1[d] = w; q2[d] = 0; q3[d] = 0
end

function NeonFast.dup8hLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, lane: number)
	local h = getHalf4(q0[n], q1[n], q2[n], q3[n], lane)
	local w = bor(h, lshift(h, 16))
	q0[d] = w; q1[d] = w; q2[d] = w; q3[d] = w
end

function NeonFast.dup8bLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, lane: number)
	local b = getByte4(q0[n], q1[n], q2[n], q3[n], lane)
	local w = bor(b, lshift(b, 8), lshift(b, 16), lshift(b, 24))
	q0[d] = w; q1[d] = w; q2[d] = 0; q3[d] = 0
end

function NeonFast.dup16bLane(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, lane: number)
	local b = getByte4(q0[n], q1[n], q2[n], q3[n], lane)
	local w = bor(b, lshift(b, 8), lshift(b, 16), lshift(b, 24))
	q0[d] = w; q1[d] = w; q2[d] = w; q3[d] = w
end

function NeonFast.dup4sU32(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, wBits: number)
	local w = band(wBits, 0xFFFFFFFF)
	q0[d] = w; q1[d] = w; q2[d] = w; q3[d] = w
end

function NeonFast.dup2sU32(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, wBits: number)
	local w = band(wBits, 0xFFFFFFFF)
	q0[d] = w; q1[d] = w; q2[d] = 0; q3[d] = 0
end

function NeonFast.dup4hU16(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, v: number)
	local h = band(v, 0xFFFF)
	local w = bor(h, lshift(h, 16))
	q0[d] = w; q1[d] = w; q2[d] = 0; q3[d] = 0
end

function NeonFast.dup8hU16(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, v: number)
	local h = band(v, 0xFFFF)
	local w = bor(h, lshift(h, 16))
	q0[d] = w; q1[d] = w; q2[d] = w; q3[d] = w
end

function NeonFast.dup8bU8(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, v: number)
	local b = band(v, 0xFF)
	local w = bor(b, lshift(b, 8), lshift(b, 16), lshift(b, 24))
	q0[d] = w; q1[d] = w; q2[d] = 0; q3[d] = 0
end

function NeonFast.dup16bU8(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, v: number)
	local b = band(v, 0xFF)
	local w = bor(b, lshift(b, 8), lshift(b, 16), lshift(b, 24))
	q0[d] = w; q1[d] = w; q2[d] = w; q3[d] = w
end

function NeonFast.setLaneH(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, lane: number, val: number)
	local wi = rshift(lane, 1)
	local sh = lshift(band(lane, 1), 4)
	local mask = bnot(lshift(0xFFFF, sh))
	local ins = lshift(band(val, 0xFFFF), sh)
	if wi == 0 then
		q0[d] = bor(band(q0[d], mask), ins)
	elseif wi == 1 then
		q1[d] = bor(band(q1[d], mask), ins)
	elseif wi == 2 then
		q2[d] = bor(band(q2[d], mask), ins)
	else
		q3[d] = bor(band(q3[d], mask), ins)
	end
end

function NeonFast.setLaneB(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, lane: number, val: number)
	local wi = rshift(lane, 2)
	local sh = lshift(band(lane, 3), 3)
	local mask = bnot(lshift(0xFF, sh))
	local ins = lshift(band(val, 0xFF), sh)
	if wi == 0 then
		q0[d] = bor(band(q0[d], mask), ins)
	elseif wi == 1 then
		q1[d] = bor(band(q1[d], mask), ins)
	elseif wi == 2 then
		q2[d] = bor(band(q2[d], mask), ins)
	else
		q3[d] = bor(band(q3[d], mask), ins)
	end
end

-- =========================================================================
-- 6. Shifts, Widening, Bit-Count, Reductions & Integer Vector Comparisons
-- =========================================================================

function NeonFast.shl2sImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local r0 = lshift(q0[n], sh); local r1 = lshift(q1[n], sh)
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.shl4sImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local r0 = lshift(q0[n], sh); local r1 = lshift(q1[n], sh)
	local r2 = lshift(q2[n], sh); local r3 = lshift(q3[n], sh)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.ushr2sImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local r0 = if sh >= 32 then 0 else rshift(q0[n], sh)
	local r1 = if sh >= 32 then 0 else rshift(q1[n], sh)
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.ushr4sImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local r0 = if sh >= 32 then 0 else rshift(q0[n], sh)
	local r1 = if sh >= 32 then 0 else rshift(q1[n], sh)
	local r2 = if sh >= 32 then 0 else rshift(q2[n], sh)
	local r3 = if sh >= 32 then 0 else rshift(q3[n], sh)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.sshr2sImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local s = if sh >= 32 then 31 else sh
	local r0 = arshift(q0[n], s); local r1 = arshift(q1[n], s)
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.sshr4sImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local s = if sh >= 32 then 31 else sh
	local r0 = arshift(q0[n], s); local r1 = arshift(q1[n], s)
	local r2 = arshift(q2[n], s); local r3 = arshift(q3[n], s)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.usra2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local s0 = if sh >= 32 then 0 else rshift(q0[n], sh)
	local s1 = if sh >= 32 then 0 else rshift(q1[n], sh)
	local r0 = band(q0[d] + s0, 0xFFFFFFFF)
	local r1 = band(q1[d] + s1, 0xFFFFFFFF)
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.usra4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local s0 = if sh >= 32 then 0 else rshift(q0[n], sh)
	local s1 = if sh >= 32 then 0 else rshift(q1[n], sh)
	local s2 = if sh >= 32 then 0 else rshift(q2[n], sh)
	local s3 = if sh >= 32 then 0 else rshift(q3[n], sh)
	local r0 = band(q0[d] + s0, 0xFFFFFFFF)
	local r1 = band(q1[d] + s1, 0xFFFFFFFF)
	local r2 = band(q2[d] + s2, 0xFFFFFFFF)
	local r3 = band(q3[d] + s3, 0xFFFFFFFF)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.sshll4s_4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1 = q0[n], q1[n]
	local r0 = lshift(band(sext16(band(a0, 0xFFFF)), 0xFFFFFFFF), sh)
	local r1 = lshift(band(sext16(rshift(a0, 16)), 0xFFFFFFFF), sh)
	local r2 = lshift(band(sext16(band(a1, 0xFFFF)), 0xFFFFFFFF), sh)
	local r3 = lshift(band(sext16(rshift(a1, 16)), 0xFFFFFFFF), sh)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.ushll4s_4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1 = q0[n], q1[n]
	local r0 = lshift(band(a0, 0xFFFF), sh)
	local r1 = lshift(rshift(a0, 16), sh)
	local r2 = lshift(band(a1, 0xFFFF), sh)
	local r3 = lshift(rshift(a1, 16), sh)
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.ushll8h_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1 = q0[n], q1[n]
	local r0 = bor(band(lshift(band(a0, 0xFF), sh), 0xFFFF), lshift(band(lshift(extract(a0, 8, 8), sh), 0xFFFF), 16))
	local r1 = bor(band(lshift(extract(a0, 16, 8), sh), 0xFFFF), lshift(band(lshift(rshift(a0, 24), sh), 0xFFFF), 16))
	local r2 = bor(band(lshift(band(a1, 0xFF), sh), 0xFFFF), lshift(band(lshift(extract(a1, 8, 8), sh), 0xFFFF), 16))
	local r3 = bor(band(lshift(extract(a1, 16, 8), sh), 0xFFFF), lshift(band(lshift(rshift(a1, 24), sh), 0xFFFF), 16))
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.ushll2dFrom2sZero(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = q0[n]; local r2 = q1[n]
	q0[d] = r0; q1[d] = 0; q2[d] = r2; q3[d] = 0
end

function NeonFast.cnt8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = cntWordBytes(q0[n]); local r1 = cntWordBytes(q1[n])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.cnt16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = cntWordBytes(q0[n]); local r1 = cntWordBytes(q1[n])
	local r2 = cntWordBytes(q2[n]); local r3 = cntWordBytes(q3[n])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.uaddlv8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local total = band(sumWordBytes(q0[n]) + sumWordBytes(q1[n]), 0xFFFF)
	q0[d] = total; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.uaddlv16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local total = band(sumWordBytes(q0[n]) + sumWordBytes(q1[n]) + sumWordBytes(q2[n]) + sumWordBytes(q3[n]), 0xFFFF)
	q0[d] = total; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.uminv4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, n: number): number
	local m = q0[n]
	local v1 = q1[n]; if v1 < m then m = v1 end
	local v2 = q2[n]; if v2 < m then m = v2 end
	local v3 = q3[n]; if v3 < m then m = v3 end
	return m
end

function NeonFast.cmeq4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if q0[n] == q0[m] then 0xFFFFFFFF else 0
	local r1 = if q1[n] == q1[m] then 0xFFFFFFFF else 0
	local r2 = if q2[n] == q2[m] then 0xFFFFFFFF else 0
	local r3 = if q3[n] == q3[m] then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.cmeqZero4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = if q0[n] == 0 then 0xFFFFFFFF else 0
	local r1 = if q1[n] == 0 then 0xFFFFFFFF else 0
	local r2 = if q2[n] == 0 then 0xFFFFFFFF else 0
	local r3 = if q3[n] == 0 then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.cmgt2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if sext32(q0[n]) > sext32(q0[m]) then 0xFFFFFFFF else 0
	local r1 = if sext32(q1[n]) > sext32(q1[m]) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.cmgt4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = if sext32(q0[n]) > sext32(q0[m]) then 0xFFFFFFFF else 0
	local r1 = if sext32(q1[n]) > sext32(q1[m]) then 0xFFFFFFFF else 0
	local r2 = if sext32(q2[n]) > sext32(q2[m]) then 0xFFFFFFFF else 0
	local r3 = if sext32(q3[n]) > sext32(q3[m]) then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.cmltZero4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local r0 = if q0[n] >= 0x80000000 then 0xFFFFFFFF else 0
	local r1 = if q1[n] >= 0x80000000 then 0xFFFFFFFF else 0
	local r2 = if q2[n] >= 0x80000000 then 0xFFFFFFFF else 0
	local r3 = if q3[n] >= 0x80000000 then 0xFFFFFFFF else 0
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.cmpVec(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number, vas: string, kind: string)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
	if vas == "8b" then
		q0[d] = cmpByteWord(a0, b0, kind); q1[d] = cmpByteWord(a1, b1, kind); q2[d] = 0; q3[d] = 0
	elseif vas == "16b" then
		q0[d] = cmpByteWord(a0, b0, kind); q1[d] = cmpByteWord(a1, b1, kind)
		q2[d] = cmpByteWord(a2, b2, kind); q3[d] = cmpByteWord(a3, b3, kind)
	elseif vas == "4h" then
		q0[d] = cmpHalfWord(a0, b0, kind); q1[d] = cmpHalfWord(a1, b1, kind); q2[d] = 0; q3[d] = 0
	elseif vas == "8h" then
		q0[d] = cmpHalfWord(a0, b0, kind); q1[d] = cmpHalfWord(a1, b1, kind)
		q2[d] = cmpHalfWord(a2, b2, kind); q3[d] = cmpHalfWord(a3, b3, kind)
	elseif vas == "2s" then
		q0[d] = cmpWord(a0, b0, kind); q1[d] = cmpWord(a1, b1, kind); q2[d] = 0; q3[d] = 0
	elseif vas == "4s" then
		q0[d] = cmpWord(a0, b0, kind); q1[d] = cmpWord(a1, b1, kind)
		q2[d] = cmpWord(a2, b2, kind); q3[d] = cmpWord(a3, b3, kind)
	elseif vas == "2d" then
		local l0, h0 = cmpDword(a0, a1, b0, b1, kind)
		local l1, h1 = cmpDword(a2, a3, b2, b3, kind)
		q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
	elseif vas == "d" then
		local l0, h0 = cmpDword(a0, a1, b0, b1, kind)
		q0[d] = l0; q1[d] = h0; q2[d] = 0; q3[d] = 0
	else
		error("Unsupported NeonFast.cmpVec vas=" .. vas)
	end
end

local function umaxBytesWord(a: number, b: number): number
	local a0, b0 = band(a, 0xFF), band(b, 0xFF)
	local a1, b1 = band(rshift(a, 8), 0xFF), band(rshift(b, 8), 0xFF)
	local a2, b2 = band(rshift(a, 16), 0xFF), band(rshift(b, 16), 0xFF)
	local a3, b3 = rshift(a, 24), rshift(b, 24)
	return bor(
		if a0 >= b0 then a0 else b0,
		lshift(if a1 >= b1 then a1 else b1, 8),
		lshift(if a2 >= b2 then a2 else b2, 16),
		lshift(if a3 >= b3 then a3 else b3, 24)
	)
end

local function uminBytesWord(a: number, b: number): number
	local a0, b0 = band(a, 0xFF), band(b, 0xFF)
	local a1, b1 = band(rshift(a, 8), 0xFF), band(rshift(b, 8), 0xFF)
	local a2, b2 = band(rshift(a, 16), 0xFF), band(rshift(b, 16), 0xFF)
	local a3, b3 = rshift(a, 24), rshift(b, 24)
	return bor(
		if a0 <= b0 then a0 else b0,
		lshift(if a1 <= b1 then a1 else b1, 8),
		lshift(if a2 <= b2 then a2 else b2, 16),
		lshift(if a3 <= b3 then a3 else b3, 24)
	)
end

local function smaxBytesWord(a: number, b: number): number
	local a0, b0 = band(a, 0xFF), band(b, 0xFF)
	local a1, b1 = band(rshift(a, 8), 0xFF), band(rshift(b, 8), 0xFF)
	local a2, b2 = band(rshift(a, 16), 0xFF), band(rshift(b, 16), 0xFF)
	local a3, b3 = rshift(a, 24), rshift(b, 24)
	return bor(
		if sext8(a0) >= sext8(b0) then a0 else b0,
		lshift(if sext8(a1) >= sext8(b1) then a1 else b1, 8),
		lshift(if sext8(a2) >= sext8(b2) then a2 else b2, 16),
		lshift(if sext8(a3) >= sext8(b3) then a3 else b3, 24)
	)
end

local function sminBytesWord(a: number, b: number): number
	local a0, b0 = band(a, 0xFF), band(b, 0xFF)
	local a1, b1 = band(rshift(a, 8), 0xFF), band(rshift(b, 8), 0xFF)
	local a2, b2 = band(rshift(a, 16), 0xFF), band(rshift(b, 16), 0xFF)
	local a3, b3 = rshift(a, 24), rshift(b, 24)
	return bor(
		if sext8(a0) <= sext8(b0) then a0 else b0,
		lshift(if sext8(a1) <= sext8(b1) then a1 else b1, 8),
		lshift(if sext8(a2) <= sext8(b2) then a2 else b2, 16),
		lshift(if sext8(a3) <= sext8(b3) then a3 else b3, 24)
	)
end

local function umaxHalvesWord(a: number, b: number): number
	local a0, b0 = band(a, 0xFFFF), band(b, 0xFFFF)
	local a1, b1 = rshift(a, 16), rshift(b, 16)
	return bor(if a0 >= b0 then a0 else b0, lshift(if a1 >= b1 then a1 else b1, 16))
end

local function uminHalvesWord(a: number, b: number): number
	local a0, b0 = band(a, 0xFFFF), band(b, 0xFFFF)
	local a1, b1 = rshift(a, 16), rshift(b, 16)
	return bor(if a0 <= b0 then a0 else b0, lshift(if a1 <= b1 then a1 else b1, 16))
end

local function smaxHalvesWord(a: number, b: number): number
	local a0, b0 = band(a, 0xFFFF), band(b, 0xFFFF)
	local a1, b1 = rshift(a, 16), rshift(b, 16)
	return bor(if sext16(a0) >= sext16(b0) then a0 else b0, lshift(if sext16(a1) >= sext16(b1) then a1 else b1, 16))
end

local function sminHalvesWord(a: number, b: number): number
	local a0, b0 = band(a, 0xFFFF), band(b, 0xFFFF)
	local a1, b1 = rshift(a, 16), rshift(b, 16)
	return bor(if sext16(a0) <= sext16(b0) then a0 else b0, lshift(if sext16(a1) <= sext16(b1) then a1 else b1, 16))
end

function NeonFast.fminnm2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local l0, h0 = fminnm64(q0[n], q1[n], q0[m], q1[m])
	local l1, h1 = fminnm64(q2[n], q3[n], q2[m], q3[m])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.fmaxnm2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local l0, h0 = fmaxnm64(q0[n], q1[n], q0[m], q1[m])
	local l1, h1 = fmaxnm64(q2[n], q3[n], q2[m], q3[m])
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.umax8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = umaxBytesWord(q0[n], q0[m]); local r1 = umaxBytesWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.umax16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = umaxBytesWord(q0[n], q0[m]); local r1 = umaxBytesWord(q1[n], q1[m])
	local r2 = umaxBytesWord(q2[n], q2[m]); local r3 = umaxBytesWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.umin8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = uminBytesWord(q0[n], q0[m]); local r1 = uminBytesWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.umin16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = uminBytesWord(q0[n], q0[m]); local r1 = uminBytesWord(q1[n], q1[m])
	local r2 = uminBytesWord(q2[n], q2[m]); local r3 = uminBytesWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.smax8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = smaxBytesWord(q0[n], q0[m]); local r1 = smaxBytesWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.smax16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = smaxBytesWord(q0[n], q0[m]); local r1 = smaxBytesWord(q1[n], q1[m])
	local r2 = smaxBytesWord(q2[n], q2[m]); local r3 = smaxBytesWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.smin8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = sminBytesWord(q0[n], q0[m]); local r1 = sminBytesWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.smin16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = sminBytesWord(q0[n], q0[m]); local r1 = sminBytesWord(q1[n], q1[m])
	local r2 = sminBytesWord(q2[n], q2[m]); local r3 = sminBytesWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.umax4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = umaxHalvesWord(q0[n], q0[m]); local r1 = umaxHalvesWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.umax8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = umaxHalvesWord(q0[n], q0[m]); local r1 = umaxHalvesWord(q1[n], q1[m])
	local r2 = umaxHalvesWord(q2[n], q2[m]); local r3 = umaxHalvesWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.umin4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = uminHalvesWord(q0[n], q0[m]); local r1 = uminHalvesWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.umin8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = uminHalvesWord(q0[n], q0[m]); local r1 = uminHalvesWord(q1[n], q1[m])
	local r2 = uminHalvesWord(q2[n], q2[m]); local r3 = uminHalvesWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.smax4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = smaxHalvesWord(q0[n], q0[m]); local r1 = smaxHalvesWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.smax8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = smaxHalvesWord(q0[n], q0[m]); local r1 = smaxHalvesWord(q1[n], q1[m])
	local r2 = smaxHalvesWord(q2[n], q2[m]); local r3 = smaxHalvesWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.smin4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = sminHalvesWord(q0[n], q0[m]); local r1 = sminHalvesWord(q1[n], q1[m])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.smin8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local r0 = sminHalvesWord(q0[n], q0[m]); local r1 = sminHalvesWord(q1[n], q1[m])
	local r2 = sminHalvesWord(q2[n], q2[m]); local r3 = sminHalvesWord(q3[n], q3[m])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

-- =========================================================================
-- Auto-Lifter v14 Zero-Alloc In-Place NEON Closure (+97 Ops -> 326 Total)
-- =========================================================================

-- ---- TBL (1..4 consecutive table registers, `.8b` & `.16b`, 0 allocations, 100% aliasing-safe) ----

local function tbl1Byte(a0: number, a1: number, a2: number, a3: number, b: number): number
	if b >= 16 then
		return 0
	end
	local w: number = if b < 4 then a0 elseif b < 8 then a1 elseif b < 12 then a2 else a3
	return extract(w, band(b, 3) * 8, 8)
end

local function tbl1Word(a0: number, a1: number, a2: number, a3: number, iw: number): number
	local r0: number = tbl1Byte(a0, a1, a2, a3, band(iw, 0xFF))
	local r1: number = tbl1Byte(a0, a1, a2, a3, extract(iw, 8, 8))
	local r2: number = tbl1Byte(a0, a1, a2, a3, extract(iw, 16, 8))
	local r3: number = tbl1Byte(a0, a1, a2, a3, rshift(iw, 24))
	return bor(r0, lshift(r1, 8), lshift(r2, 16), lshift(r3, 24))
end

local function tblRegByte(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, reg: number, lane: number): number
	local w: number = if lane < 4 then q0[reg] elseif lane < 8 then q1[reg] elseif lane < 12 then q2[reg] else q3[reg]
	return extract(w, band(lane, 3) * 8, 8)
end

local function tbl2Word(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, t0: number, t1: number, iw: number): number
	local b0: number = band(iw, 0xFF)
	local r0: number = if b0 < 16 then tblRegByte(q0, q1, q2, q3, t0, b0) elseif b0 < 32 then tblRegByte(q0, q1, q2, q3, t1, b0 - 16) else 0
	local b1: number = extract(iw, 8, 8)
	local r1: number = if b1 < 16 then tblRegByte(q0, q1, q2, q3, t0, b1) elseif b1 < 32 then tblRegByte(q0, q1, q2, q3, t1, b1 - 16) else 0
	local b2: number = extract(iw, 16, 8)
	local r2: number = if b2 < 16 then tblRegByte(q0, q1, q2, q3, t0, b2) elseif b2 < 32 then tblRegByte(q0, q1, q2, q3, t1, b2 - 16) else 0
	local b3: number = rshift(iw, 24)
	local r3: number = if b3 < 16 then tblRegByte(q0, q1, q2, q3, t0, b3) elseif b3 < 32 then tblRegByte(q0, q1, q2, q3, t1, b3 - 16) else 0
	return bor(r0, lshift(r1, 8), lshift(r2, 16), lshift(r3, 24))
end

local function tbl3Byte(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, t0: number, t1: number, t2: number, b: number): number
	if b < 16 then
		return tblRegByte(q0, q1, q2, q3, t0, b)
	elseif b < 32 then
		return tblRegByte(q0, q1, q2, q3, t1, b - 16)
	elseif b < 48 then
		return tblRegByte(q0, q1, q2, q3, t2, b - 32)
	end
	return 0
end

local function tbl3Word(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, t0: number, t1: number, t2: number, iw: number): number
	local r0: number = tbl3Byte(q0, q1, q2, q3, t0, t1, t2, band(iw, 0xFF))
	local r1: number = tbl3Byte(q0, q1, q2, q3, t0, t1, t2, extract(iw, 8, 8))
	local r2: number = tbl3Byte(q0, q1, q2, q3, t0, t1, t2, extract(iw, 16, 8))
	local r3: number = tbl3Byte(q0, q1, q2, q3, t0, t1, t2, rshift(iw, 24))
	return bor(r0, lshift(r1, 8), lshift(r2, 16), lshift(r3, 24))
end

local function tbl4Byte(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, t0: number, t1: number, t2: number, t3: number, b: number): number
	if b < 16 then
		return tblRegByte(q0, q1, q2, q3, t0, b)
	elseif b < 32 then
		return tblRegByte(q0, q1, q2, q3, t1, b - 16)
	elseif b < 48 then
		return tblRegByte(q0, q1, q2, q3, t2, b - 32)
	elseif b < 64 then
		return tblRegByte(q0, q1, q2, q3, t3, b - 48)
	end
	return 0
end

local function tbl4Word(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, t0: number, t1: number, t2: number, t3: number, iw: number): number
	local r0: number = tbl4Byte(q0, q1, q2, q3, t0, t1, t2, t3, band(iw, 0xFF))
	local r1: number = tbl4Byte(q0, q1, q2, q3, t0, t1, t2, t3, extract(iw, 8, 8))
	local r2: number = tbl4Byte(q0, q1, q2, q3, t0, t1, t2, t3, extract(iw, 16, 8))
	local r3: number = tbl4Byte(q0, q1, q2, q3, t0, t1, t2, t3, rshift(iw, 24))
	return bor(r0, lshift(r1, 8), lshift(r2, 16), lshift(r3, 24))
end

function NeonFast.tbl1_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, t0: number, idx: number)
	local a0, a1, a2, a3 = q0[t0], q1[t0], q2[t0], q3[t0]
	local i0, i1 = q0[idx], q1[idx]
	q0[d] = tbl1Word(a0, a1, a2, a3, i0)
	q1[d] = tbl1Word(a0, a1, a2, a3, i1)
	q2[d] = 0
	q3[d] = 0
end

function NeonFast.tbl1_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, t0: number, idx: number)
	local a0, a1, a2, a3 = q0[t0], q1[t0], q2[t0], q3[t0]
	local i0, i1, i2, i3 = q0[idx], q1[idx], q2[idx], q3[idx]
	q0[d] = tbl1Word(a0, a1, a2, a3, i0)
	q1[d] = tbl1Word(a0, a1, a2, a3, i1)
	q2[d] = tbl1Word(a0, a1, a2, a3, i2)
	q3[d] = tbl1Word(a0, a1, a2, a3, i3)
end

function NeonFast.tbl2_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, t0: number, t1: number, idx: number)
	local r0 = tbl2Word(q0, q1, q2, q3, t0, t1, q0[idx])
	local r1 = tbl2Word(q0, q1, q2, q3, t0, t1, q1[idx])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.tbl2_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, t0: number, t1: number, idx: number)
	local r0 = tbl2Word(q0, q1, q2, q3, t0, t1, q0[idx])
	local r1 = tbl2Word(q0, q1, q2, q3, t0, t1, q1[idx])
	local r2 = tbl2Word(q0, q1, q2, q3, t0, t1, q2[idx])
	local r3 = tbl2Word(q0, q1, q2, q3, t0, t1, q3[idx])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.tbl3_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, t0: number, t1: number, t2: number, idx: number)
	local r0 = tbl3Word(q0, q1, q2, q3, t0, t1, t2, q0[idx])
	local r1 = tbl3Word(q0, q1, q2, q3, t0, t1, t2, q1[idx])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.tbl3_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, t0: number, t1: number, t2: number, idx: number)
	local r0 = tbl3Word(q0, q1, q2, q3, t0, t1, t2, q0[idx])
	local r1 = tbl3Word(q0, q1, q2, q3, t0, t1, t2, q1[idx])
	local r2 = tbl3Word(q0, q1, q2, q3, t0, t1, t2, q2[idx])
	local r3 = tbl3Word(q0, q1, q2, q3, t0, t1, t2, q3[idx])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

function NeonFast.tbl4_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, t0: number, t1: number, t2: number, t3: number, idx: number)
	local r0 = tbl4Word(q0, q1, q2, q3, t0, t1, t2, t3, q0[idx])
	local r1 = tbl4Word(q0, q1, q2, q3, t0, t1, t2, t3, q1[idx])
	q0[d] = r0; q1[d] = r1; q2[d] = 0; q3[d] = 0
end

function NeonFast.tbl4_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, t0: number, t1: number, t2: number, t3: number, idx: number)
	local r0 = tbl4Word(q0, q1, q2, q3, t0, t1, t2, t3, q0[idx])
	local r1 = tbl4Word(q0, q1, q2, q3, t0, t1, t2, t3, q1[idx])
	local r2 = tbl4Word(q0, q1, q2, q3, t0, t1, t2, t3, q2[idx])
	local r3 = tbl4Word(q0, q1, q2, q3, t0, t1, t2, t3, q3[idx])
	q0[d] = r0; q1[d] = r1; q2[d] = r2; q3[d] = r3
end

-- ---- Across-vector reductions (`ADDV`, `UMAXV`, `UMINV`) ----

local function sumBytesW(w: number): number
	return band(w, 0xFF) + extract(w, 8, 8) + extract(w, 16, 8) + rshift(w, 24)
end

local function umaxBytesW(w: number): number
	local m: number = band(w, 0xFF)
	local b1: number = extract(w, 8, 8); if b1 > m then m = b1 end
	local b2: number = extract(w, 16, 8); if b2 > m then m = b2 end
	local b3: number = rshift(w, 24); if b3 > m then m = b3 end
	return m
end

local function uminBytesW(w: number): number
	local m: number = band(w, 0xFF)
	local b1: number = extract(w, 8, 8); if b1 < m then m = b1 end
	local b2: number = extract(w, 16, 8); if b2 < m then m = b2 end
	local b3: number = rshift(w, 24); if b3 < m then m = b3 end
	return m
end

function NeonFast.addv8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local acc: number = band(sumBytesW(q0[n]) + sumBytesW(q1[n]), 0xFF)
	q0[d] = acc; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.addv16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local acc: number = band(sumBytesW(q0[n]) + sumBytesW(q1[n]) + sumBytesW(q2[n]) + sumBytesW(q3[n]), 0xFF)
	q0[d] = acc; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.addv4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1 = q0[n], q1[n]
	local acc: number = band(band(a0, 0xFFFF) + rshift(a0, 16) + band(a1, 0xFFFF) + rshift(a1, 16), 0xFFFF)
	q0[d] = acc; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.addv8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local acc: number = band(
		band(a0, 0xFFFF) + rshift(a0, 16) + band(a1, 0xFFFF) + rshift(a1, 16)
			+ band(a2, 0xFFFF) + rshift(a2, 16) + band(a3, 0xFFFF) + rshift(a3, 16),
		0xFFFF
	)
	q0[d] = acc; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.addv4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local acc: number = (q0[n] + q1[n] + q2[n] + q3[n]) % 4294967296
	q0[d] = acc; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.umaxv8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local m0: number = umaxBytesW(q0[n])
	local m1: number = umaxBytesW(q1[n])
	q0[d] = if m1 > m0 then m1 else m0; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.umaxv16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local m: number = umaxBytesW(q0[n])
	local m1: number = umaxBytesW(q1[n]); if m1 > m then m = m1 end
	local m2: number = umaxBytesW(q2[n]); if m2 > m then m = m2 end
	local m3: number = umaxBytesW(q3[n]); if m3 > m then m = m3 end
	q0[d] = m; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.umaxv4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1 = q0[n], q1[n]
	local m: number = band(a0, 0xFFFF)
	local h1: number = rshift(a0, 16); if h1 > m then m = h1 end
	local h2: number = band(a1, 0xFFFF); if h2 > m then m = h2 end
	local h3: number = rshift(a1, 16); if h3 > m then m = h3 end
	q0[d] = m; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.umaxv8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local m: number = band(a0, 0xFFFF)
	local h: number = rshift(a0, 16); if h > m then m = h end
	h = band(a1, 0xFFFF); if h > m then m = h end
	h = rshift(a1, 16); if h > m then m = h end
	h = band(a2, 0xFFFF); if h > m then m = h end
	h = rshift(a2, 16); if h > m then m = h end
	h = band(a3, 0xFFFF); if h > m then m = h end
	h = rshift(a3, 16); if h > m then m = h end
	q0[d] = m; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.umaxv4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local m: number = q0[n]
	local s1: number = q1[n]; if s1 > m then m = s1 end
	local s2: number = q2[n]; if s2 > m then m = s2 end
	local s3: number = q3[n]; if s3 > m then m = s3 end
	q0[d] = m; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.uminv8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local m0: number = uminBytesW(q0[n])
	local m1: number = uminBytesW(q1[n])
	q0[d] = if m1 < m0 then m1 else m0; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.uminv16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local m: number = uminBytesW(q0[n])
	local m1: number = uminBytesW(q1[n]); if m1 < m then m = m1 end
	local m2: number = uminBytesW(q2[n]); if m2 < m then m = m2 end
	local m3: number = uminBytesW(q3[n]); if m3 < m then m = m3 end
	q0[d] = m; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.uminv4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1 = q0[n], q1[n]
	local m: number = band(a0, 0xFFFF)
	local h1: number = rshift(a0, 16); if h1 < m then m = h1 end
	local h2: number = band(a1, 0xFFFF); if h2 < m then m = h2 end
	local h3: number = rshift(a1, 16); if h3 < m then m = h3 end
	q0[d] = m; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.uminv8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local m: number = band(a0, 0xFFFF)
	local h: number = rshift(a0, 16); if h < m then m = h end
	h = band(a1, 0xFFFF); if h < m then m = h end
	h = rshift(a1, 16); if h < m then m = h end
	h = band(a2, 0xFFFF); if h < m then m = h end
	h = rshift(a2, 16); if h < m then m = h end
	h = band(a3, 0xFFFF); if h < m then m = h end
	h = rshift(a3, 16); if h < m then m = h end
	q0[d] = m; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

function NeonFast.uminv4sQ(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local m: number = q0[n]
	local s1: number = q1[n]; if s1 < m then m = s1 end
	local s2: number = q2[n]; if s2 < m then m = s2 end
	local s3: number = q3[n]; if s3 < m then m = s3 end
	q0[d] = m; q1[d] = 0; q2[d] = 0; q3[d] = 0
end

-- ---- Byte & Halfword Permutes (`ZIP1/2`, `UZP1/2`, `TRN1/2`) ----

local function zipLoB(wa: number, wb: number): number
	return bor(band(wa, 0xFF), lshift(band(wb, 0xFF), 8), lshift(band(wa, 0xFF00), 8), lshift(band(wb, 0xFF00), 16))
end

local function zipHiB(wa: number, wb: number): number
	return bor(extract(wa, 16, 8), lshift(extract(wb, 16, 8), 8), lshift(rshift(wa, 24), 16), lshift(rshift(wb, 24), 24))
end

local function uzpEvenB(w0: number, w1: number): number
	return bor(band(w0, 0xFF), lshift(extract(w0, 16, 8), 8), lshift(band(w1, 0xFF), 16), lshift(extract(w1, 16, 8), 24))
end

local function uzpOddB(w0: number, w1: number): number
	return bor(extract(w0, 8, 8), lshift(rshift(w0, 24), 8), lshift(extract(w1, 8, 8), 16), lshift(rshift(w1, 24), 24))
end

local function trnEvenB(wa: number, wb: number): number
	return bor(band(wa, 0xFF), lshift(band(wb, 0xFF), 8), band(wa, 0xFF0000), lshift(extract(wb, 16, 8), 24))
end

local function trnOddB(wa: number, wb: number): number
	return bor(extract(wa, 8, 8), band(wb, 0xFF00), lshift(rshift(wa, 24), 16), band(wb, 0xFF000000))
end

local function zipLoH(wa: number, wb: number): number
	return bor(band(wa, 0xFFFF), lshift(band(wb, 0xFFFF), 16))
end

local function zipHiH(wa: number, wb: number): number
	return bor(rshift(wa, 16), band(wb, 0xFFFF0000))
end

function NeonFast.zip1_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, b0 = q0[n], q0[m]
	q0[d] = zipLoB(a0, b0); q1[d] = zipHiB(a0, b0); q2[d] = 0; q3[d] = 0
end

function NeonFast.zip2_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a1, b1 = q1[n], q1[m]
	q0[d] = zipLoB(a1, b1); q1[d] = zipHiB(a1, b1); q2[d] = 0; q3[d] = 0
end

function NeonFast.zip1_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, b0, b1 = q0[n], q1[n], q0[m], q1[m]
	q0[d] = zipLoB(a0, b0); q1[d] = zipHiB(a0, b0); q2[d] = zipLoB(a1, b1); q3[d] = zipHiB(a1, b1)
end

function NeonFast.zip2_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a2, a3, b2, b3 = q2[n], q3[n], q2[m], q3[m]
	q0[d] = zipLoB(a2, b2); q1[d] = zipHiB(a2, b2); q2[d] = zipLoB(a3, b3); q3[d] = zipHiB(a3, b3)
end

function NeonFast.zip1_4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, b0 = q0[n], q0[m]
	q0[d] = zipLoH(a0, b0); q1[d] = zipHiH(a0, b0); q2[d] = 0; q3[d] = 0
end

function NeonFast.zip2_4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a1, b1 = q1[n], q1[m]
	q0[d] = zipLoH(a1, b1); q1[d] = zipHiH(a1, b1); q2[d] = 0; q3[d] = 0
end

function NeonFast.zip1_8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, b0, b1 = q0[n], q1[n], q0[m], q1[m]
	q0[d] = zipLoH(a0, b0); q1[d] = zipHiH(a0, b0); q2[d] = zipLoH(a1, b1); q3[d] = zipHiH(a1, b1)
end

function NeonFast.zip2_8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a2, a3, b2, b3 = q2[n], q3[n], q2[m], q3[m]
	q0[d] = zipLoH(a2, b2); q1[d] = zipHiH(a2, b2); q2[d] = zipLoH(a3, b3); q3[d] = zipHiH(a3, b3)
end

function NeonFast.uzp1_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, b0, b1 = q0[n], q1[n], q0[m], q1[m]
	q0[d] = uzpEvenB(a0, a1); q1[d] = uzpEvenB(b0, b1); q2[d] = 0; q3[d] = 0
end

function NeonFast.uzp2_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, b0, b1 = q0[n], q1[n], q0[m], q1[m]
	q0[d] = uzpOddB(a0, a1); q1[d] = uzpOddB(b0, b1); q2[d] = 0; q3[d] = 0
end

function NeonFast.uzp1_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
	q0[d] = uzpEvenB(a0, a1); q1[d] = uzpEvenB(a2, a3); q2[d] = uzpEvenB(b0, b1); q3[d] = uzpEvenB(b2, b3)
end

function NeonFast.uzp2_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
	q0[d] = uzpOddB(a0, a1); q1[d] = uzpOddB(a2, a3); q2[d] = uzpOddB(b0, b1); q3[d] = uzpOddB(b2, b3)
end

function NeonFast.uzp1_4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, b0, b1 = q0[n], q1[n], q0[m], q1[m]
	q0[d] = zipLoH(a0, a1); q1[d] = zipLoH(b0, b1); q2[d] = 0; q3[d] = 0
end

function NeonFast.uzp2_4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, b0, b1 = q0[n], q1[n], q0[m], q1[m]
	q0[d] = zipHiH(a0, a1); q1[d] = zipHiH(b0, b1); q2[d] = 0; q3[d] = 0
end

function NeonFast.uzp1_8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
	q0[d] = zipLoH(a0, a1); q1[d] = zipLoH(a2, a3); q2[d] = zipLoH(b0, b1); q3[d] = zipLoH(b2, b3)
end

function NeonFast.uzp2_8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
	q0[d] = zipHiH(a0, a1); q1[d] = zipHiH(a2, a3); q2[d] = zipHiH(b0, b1); q3[d] = zipHiH(b2, b3)
end

function NeonFast.trn1_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, b0, b1 = q0[n], q1[n], q0[m], q1[m]
	q0[d] = trnEvenB(a0, b0); q1[d] = trnEvenB(a1, b1); q2[d] = 0; q3[d] = 0
end

function NeonFast.trn2_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, b0, b1 = q0[n], q1[n], q0[m], q1[m]
	q0[d] = trnOddB(a0, b0); q1[d] = trnOddB(a1, b1); q2[d] = 0; q3[d] = 0
end

function NeonFast.trn1_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
	q0[d] = trnEvenB(a0, b0); q1[d] = trnEvenB(a1, b1); q2[d] = trnEvenB(a2, b2); q3[d] = trnEvenB(a3, b3)
end

function NeonFast.trn2_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
	q0[d] = trnOddB(a0, b0); q1[d] = trnOddB(a1, b1); q2[d] = trnOddB(a2, b2); q3[d] = trnOddB(a3, b3)
end

function NeonFast.trn1_4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, b0, b1 = q0[n], q1[n], q0[m], q1[m]
	q0[d] = zipLoH(a0, b0); q1[d] = zipLoH(a1, b1); q2[d] = 0; q3[d] = 0
end

function NeonFast.trn2_4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, b0, b1 = q0[n], q1[n], q0[m], q1[m]
	q0[d] = zipHiH(a0, b0); q1[d] = zipHiH(a1, b1); q2[d] = 0; q3[d] = 0
end

function NeonFast.trn1_8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
	q0[d] = zipLoH(a0, b0); q1[d] = zipLoH(a1, b1); q2[d] = zipLoH(a2, b2); q3[d] = zipLoH(a3, b3)
end

function NeonFast.trn2_8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
	q0[d] = zipHiH(a0, b0); q1[d] = zipHiH(a1, b1); q2[d] = zipHiH(a2, b2); q3[d] = zipHiH(a3, b3)
end

-- ---- Immediate Integer Shifts (`USHR`, `SSHR`, `SHL` all widths) ----

local function sshrByteW(w: number, sh: number): number
	if sh >= 8 then
		local b0: number = if btest(w, 0x80) then 0xFF else 0
		local b1: number = if btest(w, 0x8000) then 0xFF else 0
		local b2: number = if btest(w, 0x800000) then 0xFF else 0
		local b3: number = if w >= 0x80000000 then 0xFF else 0
		return bor(b0, lshift(b1, 8), lshift(b2, 16), lshift(b3, 24))
	end
	local s: number = 24 + sh
	local b0: number = band(arshift(lshift(band(w, 0xFF), 24), s), 0xFF)
	local b1: number = band(arshift(lshift(extract(w, 8, 8), 24), s), 0xFF)
	local b2: number = band(arshift(lshift(extract(w, 16, 8), 24), s), 0xFF)
	local b3: number = band(arshift(band(w, 0xFF000000), s), 0xFF)
	return bor(b0, lshift(b1, 8), lshift(b2, 16), lshift(b3, 24))
end

local function sshrHalfW(w: number, sh: number): number
	if sh >= 16 then
		local h0: number = if btest(w, 0x8000) then 0xFFFF else 0
		local h1: number = if w >= 0x80000000 then 0xFFFF else 0
		return bor(h0, lshift(h1, 16))
	end
	local s: number = 16 + sh
	local h0: number = band(arshift(lshift(band(w, 0xFFFF), 16), s), 0xFFFF)
	local h1: number = band(arshift(band(w, 0xFFFF0000), s), 0xFFFF)
	return bor(h0, lshift(h1, 16))
end

function NeonFast.ushr8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	if sh >= 8 then
		q0[d] = 0; q1[d] = 0; q2[d] = 0; q3[d] = 0
		return
	end
	local m8: number = rshift(0xFF, sh) * 0x01010101
	local a0, a1 = q0[n], q1[n]
	q0[d] = band(rshift(a0, sh), m8); q1[d] = band(rshift(a1, sh), m8); q2[d] = 0; q3[d] = 0
end

function NeonFast.ushr16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	if sh >= 8 then
		q0[d] = 0; q1[d] = 0; q2[d] = 0; q3[d] = 0
		return
	end
	local m8: number = rshift(0xFF, sh) * 0x01010101
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = band(rshift(a0, sh), m8); q1[d] = band(rshift(a1, sh), m8)
	q2[d] = band(rshift(a2, sh), m8); q3[d] = band(rshift(a3, sh), m8)
end

function NeonFast.ushr4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	if sh >= 16 then
		q0[d] = 0; q1[d] = 0; q2[d] = 0; q3[d] = 0
		return
	end
	local mh: number = rshift(0xFFFF, sh)
	local m16: number = bor(mh, lshift(mh, 16))
	local a0, a1 = q0[n], q1[n]
	q0[d] = band(rshift(a0, sh), m16); q1[d] = band(rshift(a1, sh), m16); q2[d] = 0; q3[d] = 0
end

function NeonFast.ushr8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	if sh >= 16 then
		q0[d] = 0; q1[d] = 0; q2[d] = 0; q3[d] = 0
		return
	end
	local mh: number = rshift(0xFFFF, sh)
	local m16: number = bor(mh, lshift(mh, 16))
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = band(rshift(a0, sh), m16); q1[d] = band(rshift(a1, sh), m16)
	q2[d] = band(rshift(a2, sh), m16); q3[d] = band(rshift(a3, sh), m16)
end

function NeonFast.ushr2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	if sh >= 32 then
		q0[d] = 0; q1[d] = 0; q2[d] = 0; q3[d] = 0
		return
	end
	local a0, a1 = q0[n], q1[n]
	q0[d] = rshift(a0, sh); q1[d] = rshift(a1, sh); q2[d] = 0; q3[d] = 0
end

function NeonFast.ushr4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	if sh >= 32 then
		q0[d] = 0; q1[d] = 0; q2[d] = 0; q3[d] = 0
		return
	end
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = rshift(a0, sh); q1[d] = rshift(a1, sh); q2[d] = rshift(a2, sh); q3[d] = rshift(a3, sh)
end

function NeonFast.ushr2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	if sh >= 64 then
		q0[d] = 0; q1[d] = 0; q2[d] = 0; q3[d] = 0
		return
	end
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local lo0, hi0 = shr64(a0, a1, sh)
	local lo1, hi1 = shr64(a2, a3, sh)
	q0[d] = lo0; q1[d] = hi0; q2[d] = lo1; q3[d] = hi1
end

function NeonFast.sshr8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1 = q0[n], q1[n]
	q0[d] = sshrByteW(a0, sh); q1[d] = sshrByteW(a1, sh); q2[d] = 0; q3[d] = 0
end

function NeonFast.sshr16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = sshrByteW(a0, sh); q1[d] = sshrByteW(a1, sh); q2[d] = sshrByteW(a2, sh); q3[d] = sshrByteW(a3, sh)
end

function NeonFast.sshr4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1 = q0[n], q1[n]
	q0[d] = sshrHalfW(a0, sh); q1[d] = sshrHalfW(a1, sh); q2[d] = 0; q3[d] = 0
end

function NeonFast.sshr8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = sshrHalfW(a0, sh); q1[d] = sshrHalfW(a1, sh); q2[d] = sshrHalfW(a2, sh); q3[d] = sshrHalfW(a3, sh)
end

function NeonFast.sshr2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1 = q0[n], q1[n]
	if sh >= 32 then
		q0[d] = if a0 >= 0x80000000 then 0xFFFFFFFF else 0
		q1[d] = if a1 >= 0x80000000 then 0xFFFFFFFF else 0
		q2[d] = 0; q3[d] = 0
		return
	end
	q0[d] = arshift(a0, sh); q1[d] = arshift(a1, sh); q2[d] = 0; q3[d] = 0
end

function NeonFast.sshr4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	if sh >= 32 then
		q0[d] = if a0 >= 0x80000000 then 0xFFFFFFFF else 0
		q1[d] = if a1 >= 0x80000000 then 0xFFFFFFFF else 0
		q2[d] = if a2 >= 0x80000000 then 0xFFFFFFFF else 0
		q3[d] = if a3 >= 0x80000000 then 0xFFFFFFFF else 0
		return
	end
	q0[d] = arshift(a0, sh); q1[d] = arshift(a1, sh); q2[d] = arshift(a2, sh); q3[d] = arshift(a3, sh)
end

function NeonFast.sshr2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	if sh >= 64 then
		local f0: number = if a1 >= 0x80000000 then 0xFFFFFFFF else 0
		local f1: number = if a3 >= 0x80000000 then 0xFFFFFFFF else 0
		q0[d] = f0; q1[d] = f0; q2[d] = f1; q3[d] = f1
		return
	end
	local lo0, hi0 = sar64(a0, a1, sh)
	local lo1, hi1 = sar64(a2, a3, sh)
	q0[d] = lo0; q1[d] = hi0; q2[d] = lo1; q3[d] = hi1
end

function NeonFast.shl8bImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	if sh >= 8 then
		q0[d] = 0; q1[d] = 0; q2[d] = 0; q3[d] = 0
		return
	end
	local m8: number = band(lshift(0xFF, sh), 0xFF) * 0x01010101
	local a0, a1 = q0[n], q1[n]
	q0[d] = band(lshift(a0, sh), m8); q1[d] = band(lshift(a1, sh), m8); q2[d] = 0; q3[d] = 0
end

function NeonFast.shl16bImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	if sh >= 8 then
		q0[d] = 0; q1[d] = 0; q2[d] = 0; q3[d] = 0
		return
	end
	local m8: number = band(lshift(0xFF, sh), 0xFF) * 0x01010101
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = band(lshift(a0, sh), m8); q1[d] = band(lshift(a1, sh), m8)
	q2[d] = band(lshift(a2, sh), m8); q3[d] = band(lshift(a3, sh), m8)
end

function NeonFast.shl4hImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	if sh >= 16 then
		q0[d] = 0; q1[d] = 0; q2[d] = 0; q3[d] = 0
		return
	end
	local mh: number = band(lshift(0xFFFF, sh), 0xFFFF)
	local m16: number = bor(mh, lshift(mh, 16))
	local a0, a1 = q0[n], q1[n]
	q0[d] = band(lshift(a0, sh), m16); q1[d] = band(lshift(a1, sh), m16); q2[d] = 0; q3[d] = 0
end

function NeonFast.shl8hImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	if sh >= 16 then
		q0[d] = 0; q1[d] = 0; q2[d] = 0; q3[d] = 0
		return
	end
	local mh: number = band(lshift(0xFFFF, sh), 0xFFFF)
	local m16: number = bor(mh, lshift(mh, 16))
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = band(lshift(a0, sh), m16); q1[d] = band(lshift(a1, sh), m16)
	q2[d] = band(lshift(a2, sh), m16); q3[d] = band(lshift(a3, sh), m16)
end

function NeonFast.shl2dImm(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local lo0, hi0 = shl64(a0, a1, sh)
	local lo1, hi1 = shl64(a2, a3, sh)
	q0[d] = lo0; q1[d] = hi0; q2[d] = lo1; q3[d] = hi1
end

-- ---- Widening & Narrowing Integer Shifts / Truncations (`SSHLL*`, `USHLL*`, `XTN`, `XTN2`) ----

local function sshllBytesPair(b0: number, b1: number, sh: number): number
	local h0: number = band(lshift(sext8(b0) % 65536, sh), 0xFFFF)
	local h1: number = band(lshift(sext8(b1) % 65536, sh), 0xFFFF)
	return bor(h0, lshift(h1, 16))
end

local function ushllBytesPair(b0: number, b1: number, sh: number): number
	local h0: number = band(lshift(b0, sh), 0xFFFF)
	local h1: number = band(lshift(b1, sh), 0xFFFF)
	return bor(h0, lshift(h1, 16))
end

function NeonFast.sshll8h_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1 = q0[n], q1[n]
	q0[d] = sshllBytesPair(band(a0, 0xFF), extract(a0, 8, 8), sh)
	q1[d] = sshllBytesPair(extract(a0, 16, 8), rshift(a0, 24), sh)
	q2[d] = sshllBytesPair(band(a1, 0xFF), extract(a1, 8, 8), sh)
	q3[d] = sshllBytesPair(extract(a1, 16, 8), rshift(a1, 24), sh)
end

function NeonFast.sshll2_8h_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a2, a3 = q2[n], q3[n]
	q0[d] = sshllBytesPair(band(a2, 0xFF), extract(a2, 8, 8), sh)
	q1[d] = sshllBytesPair(extract(a2, 16, 8), rshift(a2, 24), sh)
	q2[d] = sshllBytesPair(band(a3, 0xFF), extract(a3, 8, 8), sh)
	q3[d] = sshllBytesPair(extract(a3, 16, 8), rshift(a3, 24), sh)
end

function NeonFast.sshll2_4s_8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a2, a3 = q2[n], q3[n]
	q0[d] = lshift(sext16(band(a2, 0xFFFF)) % 4294967296, sh)
	q1[d] = lshift(sext16(rshift(a2, 16)) % 4294967296, sh)
	q2[d] = lshift(sext16(band(a3, 0xFFFF)) % 4294967296, sh)
	q3[d] = lshift(sext16(rshift(a3, 16)) % 4294967296, sh)
end

function NeonFast.sshll2d_2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1 = q0[n], q1[n]
	local l0, h0 = shl64(a0, if a0 >= 0x80000000 then 0xFFFFFFFF else 0, sh)
	local l1, h1 = shl64(a1, if a1 >= 0x80000000 then 0xFFFFFFFF else 0, sh)
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.sshll2_2d_4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a2, a3 = q2[n], q3[n]
	local l0, h0 = shl64(a2, if a2 >= 0x80000000 then 0xFFFFFFFF else 0, sh)
	local l1, h1 = shl64(a3, if a3 >= 0x80000000 then 0xFFFFFFFF else 0, sh)
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.ushll2_8h_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a2, a3 = q2[n], q3[n]
	q0[d] = ushllBytesPair(band(a2, 0xFF), extract(a2, 8, 8), sh)
	q1[d] = ushllBytesPair(extract(a2, 16, 8), rshift(a2, 24), sh)
	q2[d] = ushllBytesPair(band(a3, 0xFF), extract(a3, 8, 8), sh)
	q3[d] = ushllBytesPair(extract(a3, 16, 8), rshift(a3, 24), sh)
end

function NeonFast.ushll2_4s_8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a2, a3 = q2[n], q3[n]
	q0[d] = lshift(band(a2, 0xFFFF), sh)
	q1[d] = lshift(rshift(a2, 16), sh)
	q2[d] = lshift(band(a3, 0xFFFF), sh)
	q3[d] = lshift(rshift(a3, 16), sh)
end

function NeonFast.ushll2d_2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a0, a1 = q0[n], q1[n]
	local l0, h0 = shl64(a0, 0, sh)
	local l1, h1 = shl64(a1, 0, sh)
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.ushll2_2d_4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, sh: number)
	local a2, a3 = q2[n], q3[n]
	local l0, h0 = shl64(a2, 0, sh)
	local l1, h1 = shl64(a3, 0, sh)
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.xtn8b_8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = uzpEvenB(a0, a1); q1[d] = uzpEvenB(a2, a3); q2[d] = 0; q3[d] = 0
end

function NeonFast.xtn2_16b_8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q2[d] = uzpEvenB(a0, a1); q3[d] = uzpEvenB(a2, a3)
end

function NeonFast.xtn4h_4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = zipLoH(a0, a1); q1[d] = zipLoH(a2, a3); q2[d] = 0; q3[d] = 0
end

function NeonFast.xtn2_8h_4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q2[d] = zipLoH(a0, a1); q3[d] = zipLoH(a2, a3)
end

function NeonFast.xtn2s_2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a2 = q0[n], q2[n]
	q0[d] = a0; q1[d] = a2; q2[d] = 0; q3[d] = 0
end

function NeonFast.xtn2_4s_2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a2 = q0[n], q2[n]
	q2[d] = a0; q3[d] = a2
end

-- ---- Unary Integer Ops (`NEG`, `ABS`, `REV32`) ----

local function negBytesW(w: number): number
	local b0: number = band(256 - band(w, 0xFF), 0xFF)
	local b1: number = band(256 - extract(w, 8, 8), 0xFF)
	local b2: number = band(256 - extract(w, 16, 8), 0xFF)
	local b3: number = band(256 - rshift(w, 24), 0xFF)
	return bor(b0, lshift(b1, 8), lshift(b2, 16), lshift(b3, 24))
end

local function negHalvesW(w: number): number
	local h0: number = band(65536 - band(w, 0xFFFF), 0xFFFF)
	local h1: number = band(65536 - rshift(w, 16), 0xFFFF)
	return bor(h0, lshift(h1, 16))
end

local function absBytesW(w: number): number
	local b0: number = band(w, 0xFF); if b0 >= 0x80 then b0 = band(256 - b0, 0xFF) end
	local b1: number = extract(w, 8, 8); if b1 >= 0x80 then b1 = band(256 - b1, 0xFF) end
	local b2: number = extract(w, 16, 8); if b2 >= 0x80 then b2 = band(256 - b2, 0xFF) end
	local b3: number = rshift(w, 24); if b3 >= 0x80 then b3 = band(256 - b3, 0xFF) end
	return bor(b0, lshift(b1, 8), lshift(b2, 16), lshift(b3, 24))
end

local function absHalvesW(w: number): number
	local h0: number = band(w, 0xFFFF); if h0 >= 0x8000 then h0 = band(65536 - h0, 0xFFFF) end
	local h1: number = rshift(w, 16); if h1 >= 0x8000 then h1 = band(65536 - h1, 0xFFFF) end
	return bor(h0, lshift(h1, 16))
end

function NeonFast.neg8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1 = q0[n], q1[n]
	q0[d] = negBytesW(a0); q1[d] = negBytesW(a1); q2[d] = 0; q3[d] = 0
end

function NeonFast.neg16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = negBytesW(a0); q1[d] = negBytesW(a1); q2[d] = negBytesW(a2); q3[d] = negBytesW(a3)
end

function NeonFast.neg4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1 = q0[n], q1[n]
	q0[d] = negHalvesW(a0); q1[d] = negHalvesW(a1); q2[d] = 0; q3[d] = 0
end

function NeonFast.neg8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = negHalvesW(a0); q1[d] = negHalvesW(a1); q2[d] = negHalvesW(a2); q3[d] = negHalvesW(a3)
end

function NeonFast.neg2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local l0, h0 = neg64(a0, a1)
	local l1, h1 = neg64(a2, a3)
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.abs8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1 = q0[n], q1[n]
	q0[d] = absBytesW(a0); q1[d] = absBytesW(a1); q2[d] = 0; q3[d] = 0
end

function NeonFast.abs16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = absBytesW(a0); q1[d] = absBytesW(a1); q2[d] = absBytesW(a2); q3[d] = absBytesW(a3)
end

function NeonFast.abs4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1 = q0[n], q1[n]
	q0[d] = absHalvesW(a0); q1[d] = absHalvesW(a1); q2[d] = 0; q3[d] = 0
end

function NeonFast.abs8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = absHalvesW(a0); q1[d] = absHalvesW(a1); q2[d] = absHalvesW(a2); q3[d] = absHalvesW(a3)
end

function NeonFast.abs2s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1 = q0[n], q1[n]
	q0[d] = if a0 >= 0x80000000 then band(0x100000000 - a0, 0xFFFFFFFF) else a0
	q1[d] = if a1 >= 0x80000000 then band(0x100000000 - a1, 0xFFFFFFFF) else a1
	q2[d] = 0; q3[d] = 0
end

function NeonFast.abs4s(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = if a0 >= 0x80000000 then band(0x100000000 - a0, 0xFFFFFFFF) else a0
	q1[d] = if a1 >= 0x80000000 then band(0x100000000 - a1, 0xFFFFFFFF) else a1
	q2[d] = if a2 >= 0x80000000 then band(0x100000000 - a2, 0xFFFFFFFF) else a2
	q3[d] = if a3 >= 0x80000000 then band(0x100000000 - a3, 0xFFFFFFFF) else a3
end

function NeonFast.abs2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local l0, h0, l1, h1 = q0[n], q1[n], q2[n], q3[n]
	if h0 >= 0x80000000 then l0, h0 = neg64(l0, h0) end
	if h1 >= 0x80000000 then l1, h1 = neg64(l1, h1) end
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

function NeonFast.rev32_8b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1 = q0[n], q1[n]
	q0[d] = bswap32(a0); q1[d] = bswap32(a1); q2[d] = 0; q3[d] = 0
end

function NeonFast.rev32_16b(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = bswap32(a0); q1[d] = bswap32(a1); q2[d] = bswap32(a2); q3[d] = bswap32(a3)
end

function NeonFast.rev32_4h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1 = q0[n], q1[n]
	q0[d] = lrotate(a0, 16); q1[d] = lrotate(a1, 16); q2[d] = 0; q3[d] = 0
end

function NeonFast.rev32_8h(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	q0[d] = lrotate(a0, 16); q1[d] = lrotate(a1, 16); q2[d] = lrotate(a2, 16); q3[d] = lrotate(a3, 16)
end

local function ushl64Fast(lo: number, hi: number, shiftWord: number): (number, number)
	local s: number = Int64.sext8(band(shiftWord, 0xFF))
	if s >= 0 then
		if s >= 64 then
			return 0, 0
		end
		return Int64.shl64(lo, hi, s)
	else
		local r: number = -s
		if r >= 64 then
			return 0, 0
		end
		return Int64.shr64(lo, hi, r)
	end
end

function NeonFast.ushl2d(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, d: number, n: number, m: number)
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b2 = q0[m], q2[m]
	local l0, h0 = ushl64Fast(a0, a1, b0)
	local l1, h1 = ushl64Fast(a2, a3, b2)
	q0[d] = l0; q1[d] = h0; q2[d] = l1; q3[d] = h1
end

return NeonFast
