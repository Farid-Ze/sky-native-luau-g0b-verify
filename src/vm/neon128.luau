--!strict
--!native
--!optimize 2

--[[
	src/vm/neon128.luau
	Deterministic, value-semantic 128-bit AArch64 NEON / ASIMD (`V0..V31` / `Q0..Q31`)
	`4x f32` vector primitives.
	Stores all 4 lanes strictly as exact IEEE-754 `u32` bit patterns (`s0..s3`) rather than
	Luau `vector` (3-wide) or host FPU registers, guaranteeing 0-ULP and NaN-payload parity
	across Lune Bytecode Interpreter, Lune x64 `--!native` JIT, and ARM64 silicon.
]]

local Memory = require("./memory")
local Int64 = require("./int64")
local Float754 = require("./float754")

type LinearMemory = Memory.LinearMemory

export type Q128 = {
	s0: number,
	s1: number,
	s2: number,
	s3: number,
}

local Neon128 = {}

function Neon128.zero(): Q128
	return {
		s0 = 0,
		s1 = 0,
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fromU32Lanes(s0: number, s1: number, s2: number, s3: number): Q128
	return {
		s0 = bit32.band(s0, 0xFFFFFFFF),
		s1 = bit32.band(s1, 0xFFFFFFFF),
		s2 = bit32.band(s2, 0xFFFFFFFF),
		s3 = bit32.band(s3, 0xFFFFFFFF),
	}
end

function Neon128.loadQ128(mem: LinearMemory, addr: number): Q128
	local buf: buffer = mem.buf
	return {
		s0 = buffer.readu32(buf, addr),
		s1 = buffer.readu32(buf, addr + 4),
		s2 = buffer.readu32(buf, addr + 8),
		s3 = buffer.readu32(buf, addr + 12),
	}
end

function Neon128.storeQ128(mem: LinearMemory, addr: number, q: Q128)
	local buf: buffer = mem.buf
	buffer.writeu32(buf, addr, q.s0)
	buffer.writeu32(buf, addr + 4, q.s1)
	buffer.writeu32(buf, addr + 8, q.s2)
	buffer.writeu32(buf, addr + 12, q.s3)
end

function Neon128.getLaneS(q: Q128, laneIdx: number): number
	if laneIdx == 0 then
		return q.s0
	elseif laneIdx == 1 then
		return q.s1
	elseif laneIdx == 2 then
		return q.s2
	elseif laneIdx == 3 then
		return q.s3
	end
	error("Invalid NEON .4S lane index (expected 0..3)")
end

function Neon128.setLaneS(q: Q128, laneIdx: number, u32Bits: number): Q128
	local w: number = bit32.band(u32Bits, 0xFFFFFFFF)
	if laneIdx == 0 then
		return { s0 = w, s1 = q.s1, s2 = q.s2, s3 = q.s3 }
	elseif laneIdx == 1 then
		return { s0 = q.s0, s1 = w, s2 = q.s2, s3 = q.s3 }
	elseif laneIdx == 2 then
		return { s0 = q.s0, s1 = q.s1, s2 = w, s3 = q.s3 }
	elseif laneIdx == 3 then
		return { s0 = q.s0, s1 = q.s1, s2 = q.s2, s3 = w }
	end
	error("Invalid NEON .4S lane index (expected 0..3)")
end

-- AArch64 `FMUL Vd.4S, Vn.4S, Vm.4S`
function Neon128.fmul4s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.mulF32Bits(a.s0, b.s0),
		s1 = Float754.mulF32Bits(a.s1, b.s1),
		s2 = Float754.mulF32Bits(a.s2, b.s2),
		s3 = Float754.mulF32Bits(a.s3, b.s3),
	}
end

-- AArch64 `FMUL Vd.4S, Vn.4S, Vm.S[laneIdx]`
function Neon128.fmul4sLane(a: Q128, b: Q128, laneIdx: number): Q128
	local scalar: number = Neon128.getLaneS(b, laneIdx)
	return {
		s0 = Float754.mulF32Bits(a.s0, scalar),
		s1 = Float754.mulF32Bits(a.s1, scalar),
		s2 = Float754.mulF32Bits(a.s2, scalar),
		s3 = Float754.mulF32Bits(a.s3, scalar),
	}
end

-- AArch64 `FADD Vd.4S, Vn.4S, Vm.4S`
function Neon128.fadd4s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.addF32Bits(a.s0, b.s0),
		s1 = Float754.addF32Bits(a.s1, b.s1),
		s2 = Float754.addF32Bits(a.s2, b.s2),
		s3 = Float754.addF32Bits(a.s3, b.s3),
	}
end

-- AArch64 `FSUB Vd.4S, Vn.4S, Vm.4S`
function Neon128.fsub4s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.subF32Bits(a.s0, b.s0),
		s1 = Float754.subF32Bits(a.s1, b.s1),
		s2 = Float754.subF32Bits(a.s2, b.s2),
		s3 = Float754.subF32Bits(a.s3, b.s3),
	}
end

-- AArch64 `FMLA Vd.4S, Vn.4S, Vm.S[laneIdx]` (`Vd = Vd + Vn * Vm.S[laneIdx]` single-rounded!)
function Neon128.fmla4sLane(acc: Q128, a: Q128, b: Q128, laneIdx: number): Q128
	local scalar: number = Neon128.getLaneS(b, laneIdx)
	return {
		s0 = Float754.fmaF32Bits(a.s0, scalar, acc.s0),
		s1 = Float754.fmaF32Bits(a.s1, scalar, acc.s1),
		s2 = Float754.fmaF32Bits(a.s2, scalar, acc.s2),
		s3 = Float754.fmaF32Bits(a.s3, scalar, acc.s3),
	}
end

-- AArch64 `FDIV Vd.4S, Vn.4S, Vm.4S`
function Neon128.fdiv4s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.divF32Bits(a.s0, b.s0),
		s1 = Float754.divF32Bits(a.s1, b.s1),
		s2 = Float754.divF32Bits(a.s2, b.s2),
		s3 = Float754.divF32Bits(a.s3, b.s3),
	}
end

-- AArch64 `FMLA Vd.4S, Vn.4S, Vm.4S` (`Vd = Vd + Vn * Vm` single-rounded!)
function Neon128.fmla4s(acc: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = Float754.fmaF32Bits(a.s0, b.s0, acc.s0),
		s1 = Float754.fmaF32Bits(a.s1, b.s1, acc.s1),
		s2 = Float754.fmaF32Bits(a.s2, b.s2, acc.s2),
		s3 = Float754.fmaF32Bits(a.s3, b.s3, acc.s3),
	}
end

-- AArch64 `FMLS Vd.4S, Vn.4S, Vm.4S` (`Vd = Vd + (-Vn) * Vm` single-rounded!)
function Neon128.fmls4s(acc: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FmlsF32(acc.s0, a.s0, b.s0),
		s1 = Float754.aarch64FmlsF32(acc.s1, a.s1, b.s1),
		s2 = Float754.aarch64FmlsF32(acc.s2, a.s2, b.s2),
		s3 = Float754.aarch64FmlsF32(acc.s3, a.s3, b.s3),
	}
end

-- AArch64 `FNEG Vd.4S, Vn.4S` (pure sign-bit flip per lane; preserves sNaN/qNaN payloads)
function Neon128.fneg4s(a: Q128): Q128
	return {
		s0 = Float754.negF32Bits(a.s0),
		s1 = Float754.negF32Bits(a.s1),
		s2 = Float754.negF32Bits(a.s2),
		s3 = Float754.negF32Bits(a.s3),
	}
end

-- AArch64 `FCMGT Vd.4S, Vn.4S, Vm.4S`: `0xFFFFFFFF` if `a > b` else `0x00000000` (strictly `0x00000000` on NaN)
function Neon128.fcmgt4s(a: Q128, b: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpGtF32(a.s0, b.s0) then 0xFFFFFFFF else 0x00000000,
		s1 = if Float754.aarch64FcmpGtF32(a.s1, b.s1) then 0xFFFFFFFF else 0x00000000,
		s2 = if Float754.aarch64FcmpGtF32(a.s2, b.s2) then 0xFFFFFFFF else 0x00000000,
		s3 = if Float754.aarch64FcmpGtF32(a.s3, b.s3) then 0xFFFFFFFF else 0x00000000,
	}
end

-- AArch64 `BIT Vd.16B, Vn.16B, Vm.16B`: bitwise insert if true `(dest & ~mask) | (src & mask)`
function Neon128.bit16b(dest: Q128, src: Q128, mask: Q128): Q128
	return {
		s0 = bit32.bor(bit32.band(dest.s0, bit32.bnot(mask.s0)), bit32.band(src.s0, mask.s0)),
		s1 = bit32.bor(bit32.band(dest.s1, bit32.bnot(mask.s1)), bit32.band(src.s1, mask.s1)),
		s2 = bit32.bor(bit32.band(dest.s2, bit32.bnot(mask.s2)), bit32.band(src.s2, mask.s2)),
		s3 = bit32.bor(bit32.band(dest.s3, bit32.bnot(mask.s3)), bit32.band(src.s3, mask.s3)),
	}
end

-- AArch64 `DUP Vd.4S, Vn.S[laneIdx]`
function Neon128.dup4sLane(q: Q128, laneIdx: number): Q128
	local scalar: number = Neon128.getLaneS(q, laneIdx)
	return {
		s0 = scalar,
		s1 = scalar,
		s2 = scalar,
		s3 = scalar,
	}
end

-- AArch64 `UZP1 Vd.4S, Vn.4S, Vm.4S` -> `{ a.s0, a.s2, b.s0, b.s2 }`
function Neon128.uzp1_4s(a: Q128, b: Q128): Q128
	return {
		s0 = a.s0,
		s1 = a.s2,
		s2 = b.s0,
		s3 = b.s2,
	}
end

-- AArch64 `EXT Vd.16B, Vn.16B, Vm.16B, #byteShift` (4-byte lane-aligned shifts: 0, 4, 8, 12)
function Neon128.ext16b(a: Q128, b: Q128, byteShift: number): Q128
	if byteShift == 0 then
		return { s0 = a.s0, s1 = a.s1, s2 = a.s2, s3 = a.s3 }
	elseif byteShift == 4 then
		return { s0 = a.s1, s1 = a.s2, s2 = a.s3, s3 = b.s0 }
	elseif byteShift == 8 then
		return { s0 = a.s2, s1 = a.s3, s2 = b.s0, s3 = b.s1 }
	elseif byteShift == 12 then
		return { s0 = a.s3, s1 = b.s0, s2 = b.s1, s3 = b.s2 }
	end
	error("Unsupported EXT.16B byteShift (expected 0, 4, 8, or 12)")
end

-- ============================================================================
-- 64-Bit ASIMD `V.2S` & `D` Operations (ARMv8 Architectural Upper-64-Bit Zeroing)
-- Every write to `Vd.2S` or `Dd` clears lanes `s2 = 0` and `s3 = 0` of `Qd`.
-- ============================================================================

-- AArch64 `FMOV Dd, Dn`: copies lower 64 bits and clears upper 64 bits (`s2 = 0, s3 = 0`)
function Neon128.fmovD(q: Q128): Q128
	return { s0 = q.s0, s1 = q.s1, s2 = 0, s3 = 0 }
end

-- AArch64 `FMUL Vd.2S, Vn.2S, Vm.2S`
function Neon128.fmul2s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.mulF32Bits(a.s0, b.s0),
		s1 = Float754.mulF32Bits(a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `FMUL Vd.2S, Vn.2S, Vm.S[laneIdx]`
function Neon128.fmul2sLane(a: Q128, b: Q128, laneIdx: number): Q128
	local scalar: number = Neon128.getLaneS(b, laneIdx)
	return {
		s0 = Float754.mulF32Bits(a.s0, scalar),
		s1 = Float754.mulF32Bits(a.s1, scalar),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `FADD Vd.2S, Vn.2S, Vm.2S`
function Neon128.fadd2s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.addF32Bits(a.s0, b.s0),
		s1 = Float754.addF32Bits(a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `FSUB Vd.2S, Vn.2S, Vm.2S`
function Neon128.fsub2s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.subF32Bits(a.s0, b.s0),
		s1 = Float754.subF32Bits(a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `FDIV Vd.2S, Vn.2S, Vm.2S`
function Neon128.fdiv2s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.divF32Bits(a.s0, b.s0),
		s1 = Float754.divF32Bits(a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `FMLA Vd.2S, Vn.2S, Vm.S[laneIdx]` (clears upper 64 bits `s2, s3`)
function Neon128.fmla2sLane(acc: Q128, a: Q128, b: Q128, laneIdx: number): Q128
	local scalar: number = Neon128.getLaneS(b, laneIdx)
	return {
		s0 = Float754.fmaF32Bits(a.s0, scalar, acc.s0),
		s1 = Float754.fmaF32Bits(a.s1, scalar, acc.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `FMLS Vd.2S, Vn.2S, Vm.S[laneIdx]` (`acc + (-a) * scalar`, clears upper 64 bits `s2, s3`)
function Neon128.fmls2sLane(acc: Q128, a: Q128, b: Q128, laneIdx: number): Q128
	local scalar: number = Neon128.getLaneS(b, laneIdx)
	return {
		s0 = Float754.aarch64FmlsF32(acc.s0, a.s0, scalar),
		s1 = Float754.aarch64FmlsF32(acc.s1, a.s1, scalar),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `DUP Vd.2S, Vn.S[laneIdx]` (clears upper 64 bits `s2, s3`)
function Neon128.dup2sLane(q: Q128, laneIdx: number): Q128
	local scalar: number = Neon128.getLaneS(q, laneIdx)
	return {
		s0 = scalar,
		s1 = scalar,
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `FADDP Sd, Vn.2S`: scalar pairwise sum `s0 + s1`
function Neon128.faddpS_2s(q: Q128): number
	return Float754.addF32Bits(q.s0, q.s1)
end

-- ============================================================================
-- ARMv8 Newton-Raphson Vector Ops (`V.2S` clearing upper 64 bits & `V.4S`) + Lane Shuffles
-- ============================================================================

function Neon128.frecpe2s(a: Q128): Q128
	return {
		s0 = Float754.aarch64FrecpeF32Bits(a.s0),
		s1 = Float754.aarch64FrecpeF32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.frecpe4s(a: Q128): Q128
	return {
		s0 = Float754.aarch64FrecpeF32Bits(a.s0),
		s1 = Float754.aarch64FrecpeF32Bits(a.s1),
		s2 = Float754.aarch64FrecpeF32Bits(a.s2),
		s3 = Float754.aarch64FrecpeF32Bits(a.s3),
	}
end

function Neon128.frecps2s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FrecpsF32Bits(a.s0, b.s0),
		s1 = Float754.aarch64FrecpsF32Bits(a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.frecps4s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FrecpsF32Bits(a.s0, b.s0),
		s1 = Float754.aarch64FrecpsF32Bits(a.s1, b.s1),
		s2 = Float754.aarch64FrecpsF32Bits(a.s2, b.s2),
		s3 = Float754.aarch64FrecpsF32Bits(a.s3, b.s3),
	}
end

function Neon128.frsqrte2s(a: Q128): Q128
	return {
		s0 = Float754.aarch64FrsqrteF32Bits(a.s0),
		s1 = Float754.aarch64FrsqrteF32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.frsqrte4s(a: Q128): Q128
	return {
		s0 = Float754.aarch64FrsqrteF32Bits(a.s0),
		s1 = Float754.aarch64FrsqrteF32Bits(a.s1),
		s2 = Float754.aarch64FrsqrteF32Bits(a.s2),
		s3 = Float754.aarch64FrsqrteF32Bits(a.s3),
	}
end

function Neon128.frsqrts2s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FrsqrtsF32Bits(a.s0, b.s0),
		s1 = Float754.aarch64FrsqrtsF32Bits(a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.frsqrts4s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FrsqrtsF32Bits(a.s0, b.s0),
		s1 = Float754.aarch64FrsqrtsF32Bits(a.s1, b.s1),
		s2 = Float754.aarch64FrsqrtsF32Bits(a.s2, b.s2),
		s3 = Float754.aarch64FrsqrtsF32Bits(a.s3, b.s3),
	}
end

-- AArch64 `ZIP1 Vd.2S, Vn.2S, Vm.2S`: `{ a.s0, b.s0, 0, 0 }` (clears upper 64 bits)
function Neon128.zip1_2s(a: Q128, b: Q128): Q128
	return { s0 = a.s0, s1 = b.s0, s2 = 0, s3 = 0 }
end

-- AArch64 `EXT Vd.8B, Vn.8B, Vm.8B, #4`: `{ a.s1, b.s0, 0, 0 }` (clears upper 64 bits)
function Neon128.ext8b(a: Q128, b: Q128, byteShift: number): Q128
	if byteShift == 0 then
		return { s0 = a.s0, s1 = a.s1, s2 = 0, s3 = 0 }
	elseif byteShift == 4 then
		return { s0 = a.s1, s1 = b.s0, s2 = 0, s3 = 0 }
	end
	error("Unsupported EXT.8B byteShift (expected 0 or 4)")
end

-- AArch64 `MOV Vd.D[1], Vn.D[0]`: copies lower 64 bits of `src` into upper 64 bits of `dst`
function Neon128.movD1FromD0(dst: Q128, src: Q128): Q128
	return { s0 = dst.s0, s1 = dst.s1, s2 = src.s0, s3 = src.s1 }
end

-- ============================================================================
-- Session-10 Extended ASIMD FP, Bitwise Masking, Horizontal Reduction & Permute Ops
-- Verified live on Unicorn 2.1.4 ARM64 against hardware semantics.
-- ============================================================================

-- AArch64 `FABS Vd.4S, Vn.4S` (pure sign-bit clear per lane; preserves sNaN payloads)
function Neon128.fabs4s(a: Q128): Q128
	return {
		s0 = Float754.absF32Bits(a.s0),
		s1 = Float754.absF32Bits(a.s1),
		s2 = Float754.absF32Bits(a.s2),
		s3 = Float754.absF32Bits(a.s3),
	}
end

-- AArch64 `FABS Vd.2S, Vn.2S` (clears upper 64 bits `s2, s3`)
function Neon128.fabs2s(a: Q128): Q128
	return {
		s0 = Float754.absF32Bits(a.s0),
		s1 = Float754.absF32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `FABD Vd.4S, Vn.4S, Vm.4S` (`|a - b|` per lane with ARMv8 NaN sign-bit clear)
function Neon128.fabd4s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.abdF32Bits(a.s0, b.s0),
		s1 = Float754.abdF32Bits(a.s1, b.s1),
		s2 = Float754.abdF32Bits(a.s2, b.s2),
		s3 = Float754.abdF32Bits(a.s3, b.s3),
	}
end

-- AArch64 `FSQRT Vd.4S, Vn.4S`
function Neon128.fsqrt4s(a: Q128): Q128
	return {
		s0 = Float754.sqrtF32Bits(a.s0),
		s1 = Float754.sqrtF32Bits(a.s1),
		s2 = Float754.sqrtF32Bits(a.s2),
		s3 = Float754.sqrtF32Bits(a.s3),
	}
end

-- AArch64 `FMLS Vd.4S, Vn.4S, Vm.S[laneIdx]` (`Vd = Vd + (-Vn) * Vm.S[laneIdx]` single-rounded!)
function Neon128.fmls4sLane(acc: Q128, a: Q128, b: Q128, laneIdx: number): Q128
	local scalar: number = Neon128.getLaneS(b, laneIdx)
	return {
		s0 = Float754.aarch64FmlsF32(acc.s0, a.s0, scalar),
		s1 = Float754.aarch64FmlsF32(acc.s1, a.s1, scalar),
		s2 = Float754.aarch64FmlsF32(acc.s2, a.s2, scalar),
		s3 = Float754.aarch64FmlsF32(acc.s3, a.s3, scalar),
	}
end

-- AArch64 `FCMGT Vd.2S, Vn.2S, Vm.2S` (clears upper 64 bits `s2, s3`)
function Neon128.fcmgt2s(a: Q128, b: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpGtF32(a.s0, b.s0) then 0xFFFFFFFF else 0x00000000,
		s1 = if Float754.aarch64FcmpGtF32(a.s1, b.s1) then 0xFFFFFFFF else 0x00000000,
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `FCMGT Vd.4S, Vn.4S, #0.0`: `0xFFFFFFFF` if `a > 0.0`, strictly `0` on `+-0.0` & NaN
function Neon128.fcmgtZero4s(a: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpGtF32(a.s0, 0) then 0xFFFFFFFF else 0x00000000,
		s1 = if Float754.aarch64FcmpGtF32(a.s1, 0) then 0xFFFFFFFF else 0x00000000,
		s2 = if Float754.aarch64FcmpGtF32(a.s2, 0) then 0xFFFFFFFF else 0x00000000,
		s3 = if Float754.aarch64FcmpGtF32(a.s3, 0) then 0xFFFFFFFF else 0x00000000,
	}
end

-- AArch64 `FCMLT Vd.4S, Vn.4S, #0.0`: `0xFFFFFFFF` if `a < 0.0`, strictly `0` on `-0.0` & NaN!
function Neon128.fcmltZero4s(a: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpMiF32(a.s0, 0) then 0xFFFFFFFF else 0x00000000,
		s1 = if Float754.aarch64FcmpMiF32(a.s1, 0) then 0xFFFFFFFF else 0x00000000,
		s2 = if Float754.aarch64FcmpMiF32(a.s2, 0) then 0xFFFFFFFF else 0x00000000,
		s3 = if Float754.aarch64FcmpMiF32(a.s3, 0) then 0xFFFFFFFF else 0x00000000,
	}
end

-- AArch64 `CMLT Vd.4S, Vn.4S, #0`: signed 32-bit integer `< 0` (bit 31 set -> `0xFFFFFFFF`, incl. `-0.0` & `-NaN`!)
function Neon128.cmltZero4s(a: Q128): Q128
	return {
		s0 = if bit32.btest(a.s0, 0x80000000) then 0xFFFFFFFF else 0x00000000,
		s1 = if bit32.btest(a.s1, 0x80000000) then 0xFFFFFFFF else 0x00000000,
		s2 = if bit32.btest(a.s2, 0x80000000) then 0xFFFFFFFF else 0x00000000,
		s3 = if bit32.btest(a.s3, 0x80000000) then 0xFFFFFFFF else 0x00000000,
	}
end

-- AArch64 `AND Vd.16B, Vn.16B, Vm.16B`
function Neon128.and16b(a: Q128, b: Q128): Q128
	return {
		s0 = bit32.band(a.s0, b.s0),
		s1 = bit32.band(a.s1, b.s1),
		s2 = bit32.band(a.s2, b.s2),
		s3 = bit32.band(a.s3, b.s3),
	}
end

-- AArch64 `ORR Vd.16B, Vn.16B, Vm.16B`
function Neon128.orr16b(a: Q128, b: Q128): Q128
	return {
		s0 = bit32.bor(a.s0, b.s0),
		s1 = bit32.bor(a.s1, b.s1),
		s2 = bit32.bor(a.s2, b.s2),
		s3 = bit32.bor(a.s3, b.s3),
	}
end

-- AArch64 `BIF Vd.16B, Vn.16B, Vm.16B`: bitwise insert if false `(dest & mask) | (src & ~mask)`
function Neon128.bif16b(dest: Q128, src: Q128, mask: Q128): Q128
	return {
		s0 = bit32.bor(bit32.band(dest.s0, mask.s0), bit32.band(src.s0, bit32.bnot(mask.s0))),
		s1 = bit32.bor(bit32.band(dest.s1, mask.s1), bit32.band(src.s1, bit32.bnot(mask.s1))),
		s2 = bit32.bor(bit32.band(dest.s2, mask.s2), bit32.band(src.s2, bit32.bnot(mask.s2))),
		s3 = bit32.bor(bit32.band(dest.s3, mask.s3), bit32.band(src.s3, bit32.bnot(mask.s3))),
	}
end

-- AArch64 `UMINV Sd, Vn.4S`: unsigned 32-bit horizontal minimum across lanes `s0..s3`
function Neon128.uminv4s(a: Q128): number
	local m: number = a.s0
	if a.s1 < m then
		m = a.s1
	end
	if a.s2 < m then
		m = a.s2
	end
	if a.s3 < m then
		m = a.s3
	end
	return m
end

-- AArch64 `REV64 Vd.4S, Vn.4S`: `{ a.s1, a.s0, a.s3, a.s2 }`
function Neon128.rev64_4s(a: Q128): Q128
	return { s0 = a.s1, s1 = a.s0, s2 = a.s3, s3 = a.s2 }
end

-- AArch64 `TRN1 Vd.4S, Vn.4S, Vm.4S`: `{ a.s0, b.s0, a.s2, b.s2 }`
function Neon128.trn1_4s(a: Q128, b: Q128): Q128
	return { s0 = a.s0, s1 = b.s0, s2 = a.s2, s3 = b.s2 }
end

-- AArch64 `TRN2 Vd.4S, Vn.4S, Vm.4S`: `{ a.s1, b.s1, a.s3, b.s3 }`
function Neon128.trn2_4s(a: Q128, b: Q128): Q128
	return { s0 = a.s1, s1 = b.s1, s2 = a.s3, s3 = b.s3 }
end

-- AArch64 `ZIP1 Vd.4S, Vn.4S, Vm.4S`: `{ a.s0, b.s0, a.s1, b.s1 }`
function Neon128.zip1_4s(a: Q128, b: Q128): Q128
	return { s0 = a.s0, s1 = b.s0, s2 = a.s1, s3 = b.s1 }
end

-- AArch64 `ZIP2 Vd.4S, Vn.4S, Vm.4S`: `{ a.s2, b.s2, a.s3, b.s3 }`
function Neon128.zip2_4s(a: Q128, b: Q128): Q128
	return { s0 = a.s2, s1 = b.s2, s2 = a.s3, s3 = b.s3 }
end

-- AArch64 `ZIP2 Vd.2S, Vn.2S, Vm.2S`: `{ a.s1, b.s1, 0, 0 }` (clears upper 64 bits)
function Neon128.zip2_2s(a: Q128, b: Q128): Q128
	return { s0 = a.s1, s1 = b.s1, s2 = 0, s3 = 0 }
end

-- ============================================================================
-- Session-11 ASIMD Rounding (`FRINT* V.2S`), `FCVTZS V.2S`, & NEON Integer Ops
-- All `V.2S` ops strictly clear upper 64 bits (`s2 = 0, s3 = 0`).
-- ============================================================================

function Neon128.frintm2s(a: Q128): Q128
	return {
		s0 = Float754.frintmF32Bits(a.s0),
		s1 = Float754.frintmF32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.frintp2s(a: Q128): Q128
	return {
		s0 = Float754.frintpF32Bits(a.s0),
		s1 = Float754.frintpF32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.frintz2s(a: Q128): Q128
	return {
		s0 = Float754.frintzF32Bits(a.s0),
		s1 = Float754.frintzF32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.frinta2s(a: Q128): Q128
	return {
		s0 = Float754.frintaF32Bits(a.s0),
		s1 = Float754.frintaF32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `FCVTZS Vd.2S, Vn.2S` (per-lane saturating signed i32 toward zero; clears `s2, s3`)
function Neon128.fcvtzs2s(a: Q128): Q128
	return {
		s0 = Float754.fcvtzsI32FromF32Bits(a.s0),
		s1 = Float754.fcvtzsI32FromF32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `SUB Vd.2S, Vn.2S, Vm.2S` (32-bit wrapping lane subtract; clears `s2, s3`)
function Neon128.sub2s(a: Q128, b: Q128): Q128
	return {
		s0 = (bit32.band(a.s0, 0xFFFFFFFF) - bit32.band(b.s0, 0xFFFFFFFF)) % Int64.TWO32,
		s1 = (bit32.band(a.s1, 0xFFFFFFFF) - bit32.band(b.s1, 0xFFFFFFFF)) % Int64.TWO32,
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `SMAX Vd.2S, Vn.2S, Vm.2S` (signed 32-bit lane max; clears `s2, s3`)
function Neon128.smax2s(a: Q128, b: Q128): Q128
	local a0: number = bit32.band(a.s0, 0xFFFFFFFF)
	local b0: number = bit32.band(b.s0, 0xFFFFFFFF)
	local a1: number = bit32.band(a.s1, 0xFFFFFFFF)
	local b1: number = bit32.band(b.s1, 0xFFFFFFFF)
	return {
		s0 = if Int64.sext32(a0) >= Int64.sext32(b0) then a0 else b0,
		s1 = if Int64.sext32(a1) >= Int64.sext32(b1) then a1 else b1,
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `MUL Vd.2S, Vn.2S, Vm.2S` (exact 32-bit wrapping lane multiply; clears `s2, s3`)
function Neon128.mul2s(a: Q128, b: Q128): Q128
	return {
		s0 = Int64.mul32(a.s0, b.s0),
		s1 = Int64.mul32(a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `USHLL Vd.2D, Vn.2S, #0`: zero-extends lanes `(s0, s1)` to 64-bit `{(s0, 0), (s1, 0)}`
function Neon128.ushll2dFrom2sZero(a: Q128): Q128
	return {
		s0 = bit32.band(a.s0, 0xFFFFFFFF),
		s1 = 0,
		s2 = bit32.band(a.s1, 0xFFFFFFFF),
		s3 = 0,
	}
end

-- AArch64 `MOVI Vd.2S, #imm8, LSL #24` (clears upper 64 bits `s2, s3`)
function Neon128.movi2sLsl24(imm8: number): Q128
	local v: number = bit32.lshift(bit32.band(imm8, 0xFF), 24)
	return { s0 = v, s1 = v, s2 = 0, s3 = 0 }
end

-- AArch64 `DUP Vd.2S, Wn` (broadcasts 32-bit word into `s0, s1`; clears `s2, s3`)
function Neon128.dup2sU32(wBits: number): Q128
	local w: number = bit32.band(wBits, 0xFFFFFFFF)
	return { s0 = w, s1 = w, s2 = 0, s3 = 0 }
end

-- ============================================================================
-- Session-14 ASIMD `V.2S`/`V.8B` Integer Hash & Fused Multiply-Subtract Ops
-- Every 64-bit `V.2S`/`V.8B` write strictly clears upper 64 bits (`s2 = 0, s3 = 0`).
-- ============================================================================

-- AArch64 `MLA Vd.2S, Vn.2S, Vm.2S`: exact 32-bit wrapping `acc + a * b` per lane (clears `s2, s3`)
function Neon128.mla2s(acc: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = Int64.madd32(a.s0, b.s0, acc.s0),
		s1 = Int64.madd32(a.s1, b.s1, acc.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `SHL Vd.2S, Vn.2S, #shift`: logical left shift per 32-bit lane (clears `s2, s3`)
function Neon128.shl2sImm(a: Q128, shift: number): Q128
	return {
		s0 = bit32.lshift(a.s0, shift),
		s1 = bit32.lshift(a.s1, shift),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `EOR Vd.8B, Vn.8B, Vm.8B`: bitwise XOR of lower 64 bits (clears `s2, s3`)
function Neon128.eor8b(a: Q128, b: Q128): Q128
	return {
		s0 = bit32.bxor(a.s0, b.s0),
		s1 = bit32.bxor(a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `BIC Vd.2S, #imm8, LSL #shift`: clears bits set in `mask32` in lanes `s0, s1` (clears `s2, s3`)
function Neon128.bic2sImm(a: Q128, mask32: number): Q128
	local keepMask: number = bit32.bnot(bit32.band(mask32, 0xFFFFFFFF))
	return {
		s0 = bit32.band(a.s0, keepMask),
		s1 = bit32.band(a.s1, keepMask),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `UCVTF Vd.2S, Vn.2S`: unsigned 32-bit integer -> IEEE-754 binary32 per lane (clears `s2, s3`)
function Neon128.ucvtf2s(a: Q128): Q128
	return {
		s0 = Float754.ucvtfF32FromU32Bits(a.s0),
		s1 = Float754.ucvtfF32FromU32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `FMLS Vd.2S, Vn.2S, Vm.2S`: single-rounded `acc + (-a) * b` per lane (clears `s2, s3`)
function Neon128.fmls2s(acc: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FmlsF32(acc.s0, a.s0, b.s0),
		s1 = Float754.aarch64FmlsF32(acc.s1, a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- ============================================================================
-- Session-15 ASIMD Popcount (`CNT`, `UADDLV`) & General Auto-Lifter SIMD Ops
-- ============================================================================

local function popcntByte(b: number): number
	local x: number = bit32.band(b, 0xFF)
	x = x - bit32.band(bit32.rshift(x, 1), 0x55)
	x = bit32.band(x, 0x33) + bit32.band(bit32.rshift(x, 2), 0x33)
	return bit32.band(x + bit32.rshift(x, 4), 0x0F)
end

local function cntWordBytes(w: number): number
	local b0: number = popcntByte(w)
	local b1: number = popcntByte(bit32.rshift(w, 8))
	local b2: number = popcntByte(bit32.rshift(w, 16))
	local b3: number = popcntByte(bit32.rshift(w, 24))
	return bit32.bor(b0, bit32.lshift(b1, 8), bit32.lshift(b2, 16), bit32.lshift(b3, 24))
end

local function sumWordBytes(w: number): number
	return bit32.band(w, 0xFF)
		+ bit32.band(bit32.rshift(w, 8), 0xFF)
		+ bit32.band(bit32.rshift(w, 16), 0xFF)
		+ bit32.band(bit32.rshift(w, 24), 0xFF)
end

-- AArch64 `CNT Vd.8B, Vn.8B`: per-byte bit population count across lower 8 bytes (clears `s2, s3`)
function Neon128.cnt8b(a: Q128): Q128
	return {
		s0 = cntWordBytes(a.s0),
		s1 = cntWordBytes(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `CNT Vd.16B, Vn.16B`: per-byte bit population count across all 16 bytes
function Neon128.cnt16b(a: Q128): Q128
	return {
		s0 = cntWordBytes(a.s0),
		s1 = cntWordBytes(a.s1),
		s2 = cntWordBytes(a.s2),
		s3 = cntWordBytes(a.s3),
	}
end

-- AArch64 `UADDLV Hd, Vn.8B`: unsigned sum of lower 8 bytes into 16-bit lane `s0[15:0]` (clears upper 112 bits)
function Neon128.uaddlv8b(a: Q128): Q128
	local total: number = bit32.band(sumWordBytes(a.s0) + sumWordBytes(a.s1), 0xFFFF)
	return { s0 = total, s1 = 0, s2 = 0, s3 = 0 }
end

-- AArch64 `UADDLV Hd, Vn.16B`: unsigned sum of all 16 bytes into 16-bit lane `s0[15:0]` (clears upper 112 bits)
function Neon128.uaddlv16b(a: Q128): Q128
	local total: number =
		bit32.band(sumWordBytes(a.s0) + sumWordBytes(a.s1) + sumWordBytes(a.s2) + sumWordBytes(a.s3), 0xFFFF)
	return { s0 = total, s1 = 0, s2 = 0, s3 = 0 }
end

-- AArch64 `EOR Vd.16B, Vn.16B, Vm.16B`
function Neon128.eor16b(a: Q128, b: Q128): Q128
	return {
		s0 = bit32.bxor(a.s0, b.s0),
		s1 = bit32.bxor(a.s1, b.s1),
		s2 = bit32.bxor(a.s2, b.s2),
		s3 = bit32.bxor(a.s3, b.s3),
	}
end

-- AArch64 `BIC Vd.16B, Vn.16B, Vm.16B` (`a & ~b`)
function Neon128.bic16b(a: Q128, b: Q128): Q128
	return {
		s0 = bit32.band(a.s0, bit32.bnot(b.s0)),
		s1 = bit32.band(a.s1, bit32.bnot(b.s1)),
		s2 = bit32.band(a.s2, bit32.bnot(b.s2)),
		s3 = bit32.band(a.s3, bit32.bnot(b.s3)),
	}
end

-- AArch64 `BSL Vd.16B, Vn.16B, Vm.16B`: `(vn & vd) | (vm & ~vd)` where `mask = vd`
function Neon128.bsl16b(mask: Q128, ifTrue: Q128, ifFalse: Q128): Q128
	return {
		s0 = bit32.bor(bit32.band(ifTrue.s0, mask.s0), bit32.band(ifFalse.s0, bit32.bnot(mask.s0))),
		s1 = bit32.bor(bit32.band(ifTrue.s1, mask.s1), bit32.band(ifFalse.s1, bit32.bnot(mask.s1))),
		s2 = bit32.bor(bit32.band(ifTrue.s2, mask.s2), bit32.band(ifFalse.s2, bit32.bnot(mask.s2))),
		s3 = bit32.bor(bit32.band(ifTrue.s3, mask.s3), bit32.band(ifFalse.s3, bit32.bnot(mask.s3))),
	}
end

-- AArch64 `CMEQ Vd.4S, Vn.4S, Vm.4S`
function Neon128.cmeq4s(a: Q128, b: Q128): Q128
	return {
		s0 = if a.s0 == b.s0 then 0xFFFFFFFF else 0,
		s1 = if a.s1 == b.s1 then 0xFFFFFFFF else 0,
		s2 = if a.s2 == b.s2 then 0xFFFFFFFF else 0,
		s3 = if a.s3 == b.s3 then 0xFFFFFFFF else 0,
	}
end

-- AArch64 `CMEQ Vd.4S, Vn.4S, #0`
function Neon128.cmeqZero4s(a: Q128): Q128
	return {
		s0 = if a.s0 == 0 then 0xFFFFFFFF else 0,
		s1 = if a.s1 == 0 then 0xFFFFFFFF else 0,
		s2 = if a.s2 == 0 then 0xFFFFFFFF else 0,
		s3 = if a.s3 == 0 then 0xFFFFFFFF else 0,
	}
end

-- AArch64 `ADD Vd.2S, Vn.2S, Vm.2S` (clears `s2, s3`)
function Neon128.add2s(a: Q128, b: Q128): Q128
	return {
		s0 = (a.s0 + b.s0) % Int64.TWO32,
		s1 = (a.s1 + b.s1) % Int64.TWO32,
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `ADD Vd.4S, Vn.4S, Vm.4S`
function Neon128.add4s(a: Q128, b: Q128): Q128
	return {
		s0 = (a.s0 + b.s0) % Int64.TWO32,
		s1 = (a.s1 + b.s1) % Int64.TWO32,
		s2 = (a.s2 + b.s2) % Int64.TWO32,
		s3 = (a.s3 + b.s3) % Int64.TWO32,
	}
end

-- AArch64 `SUB Vd.4S, Vn.4S, Vm.4S`
function Neon128.sub4s(a: Q128, b: Q128): Q128
	return {
		s0 = (a.s0 - b.s0) % Int64.TWO32,
		s1 = (a.s1 - b.s1) % Int64.TWO32,
		s2 = (a.s2 - b.s2) % Int64.TWO32,
		s3 = (a.s3 - b.s3) % Int64.TWO32,
	}
end

-- AArch64 `MUL Vd.4S, Vn.4S, Vm.4S`
function Neon128.mul4s(a: Q128, b: Q128): Q128
	return {
		s0 = Int64.mul32(a.s0, b.s0),
		s1 = Int64.mul32(a.s1, b.s1),
		s2 = Int64.mul32(a.s2, b.s2),
		s3 = Int64.mul32(a.s3, b.s3),
	}
end

-- AArch64 `DUP Vd.4S, Wn`
function Neon128.dup4sU32(wBits: number): Q128
	local w: number = bit32.band(wBits, 0xFFFFFFFF)
	return { s0 = w, s1 = w, s2 = w, s3 = w }
end

-- AArch64 `FMAXNM Vd.4S, Vn.4S, Vm.4S` & `FMINNM Vd.4S, Vn.4S, Vm.4S`
function Neon128.fmaxnm4s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FmaxnmF32Bits(a.s0, b.s0),
		s1 = Float754.aarch64FmaxnmF32Bits(a.s1, b.s1),
		s2 = Float754.aarch64FmaxnmF32Bits(a.s2, b.s2),
		s3 = Float754.aarch64FmaxnmF32Bits(a.s3, b.s3),
	}
end

function Neon128.fminnm4s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FminnmF32Bits(a.s0, b.s0),
		s1 = Float754.aarch64FminnmF32Bits(a.s1, b.s1),
		s2 = Float754.aarch64FminnmF32Bits(a.s2, b.s2),
		s3 = Float754.aarch64FminnmF32Bits(a.s3, b.s3),
	}
end

function Neon128.fneg2s(a: Q128): Q128
	return {
		s0 = Float754.negF32Bits(a.s0),
		s1 = Float754.negF32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- ============================================================================
-- Session-16 Auto-Lifter v2 Blocker-Closing NEON Primitives
-- ============================================================================

function Neon128.fcvtzs4s(a: Q128): Q128
	return {
		s0 = Float754.fcvtzsI32FromF32Bits(a.s0),
		s1 = Float754.fcvtzsI32FromF32Bits(a.s1),
		s2 = Float754.fcvtzsI32FromF32Bits(a.s2),
		s3 = Float754.fcvtzsI32FromF32Bits(a.s3),
	}
end

function Neon128.fcvtzu2s(a: Q128): Q128
	return {
		s0 = Float754.fcvtzuU32FromF32Bits(a.s0),
		s1 = Float754.fcvtzuU32FromF32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fcvtzu4s(a: Q128): Q128
	return {
		s0 = Float754.fcvtzuU32FromF32Bits(a.s0),
		s1 = Float754.fcvtzuU32FromF32Bits(a.s1),
		s2 = Float754.fcvtzuU32FromF32Bits(a.s2),
		s3 = Float754.fcvtzuU32FromF32Bits(a.s3),
	}
end

function Neon128.scvtf2s(a: Q128): Q128
	return {
		s0 = Float754.scvtfF32FromI32Bits(a.s0),
		s1 = Float754.scvtfF32FromI32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.scvtf4s(a: Q128): Q128
	return {
		s0 = Float754.scvtfF32FromI32Bits(a.s0),
		s1 = Float754.scvtfF32FromI32Bits(a.s1),
		s2 = Float754.scvtfF32FromI32Bits(a.s2),
		s3 = Float754.scvtfF32FromI32Bits(a.s3),
	}
end

function Neon128.ucvtf4s(a: Q128): Q128
	return {
		s0 = Float754.ucvtfF32FromU32Bits(a.s0),
		s1 = Float754.ucvtfF32FromU32Bits(a.s1),
		s2 = Float754.ucvtfF32FromU32Bits(a.s2),
		s3 = Float754.ucvtfF32FromU32Bits(a.s3),
	}
end

function Neon128.fsqrt2s(a: Q128): Q128
	return {
		s0 = Float754.sqrtF32Bits(a.s0),
		s1 = Float754.sqrtF32Bits(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fmla2s(acc: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = Float754.fmaF32Bits(a.s0, b.s0, acc.s0),
		s1 = Float754.fmaF32Bits(a.s1, b.s1, acc.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.frintm4s(a: Q128): Q128
	return {
		s0 = Float754.frintmF32Bits(a.s0),
		s1 = Float754.frintmF32Bits(a.s1),
		s2 = Float754.frintmF32Bits(a.s2),
		s3 = Float754.frintmF32Bits(a.s3),
	}
end

function Neon128.fmaxnm2s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FmaxnmF32Bits(a.s0, b.s0),
		s1 = Float754.aarch64FmaxnmF32Bits(a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fminnm2s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FminnmF32Bits(a.s0, b.s0),
		s1 = Float754.aarch64FminnmF32Bits(a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fmin4s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FminF32Bits(a.s0, b.s0),
		s1 = Float754.aarch64FminF32Bits(a.s1, b.s1),
		s2 = Float754.aarch64FminF32Bits(a.s2, b.s2),
		s3 = Float754.aarch64FminF32Bits(a.s3, b.s3),
	}
end

function Neon128.fmax4s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FmaxF32Bits(a.s0, b.s0),
		s1 = Float754.aarch64FmaxF32Bits(a.s1, b.s1),
		s2 = Float754.aarch64FmaxF32Bits(a.s2, b.s2),
		s3 = Float754.aarch64FmaxF32Bits(a.s3, b.s3),
	}
end

function Neon128.fmin2s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FminF32Bits(a.s0, b.s0),
		s1 = Float754.aarch64FminF32Bits(a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fmax2s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.aarch64FmaxF32Bits(a.s0, b.s0),
		s1 = Float754.aarch64FmaxF32Bits(a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.faddp4s(a: Q128, b: Q128): Q128
	return {
		s0 = Float754.addF32Bits(a.s0, a.s1),
		s1 = Float754.addF32Bits(a.s2, a.s3),
		s2 = Float754.addF32Bits(b.s0, b.s1),
		s3 = Float754.addF32Bits(b.s2, b.s3),
	}
end

function Neon128.rev64_2s(a: Q128): Q128
	return { s0 = a.s1, s1 = a.s0, s2 = 0, s3 = 0 }
end

function Neon128.zip2_2d(a: Q128, b: Q128): Q128
	return { s0 = a.s2, s1 = a.s3, s2 = b.s2, s3 = b.s3 }
end

function Neon128.uzp1_4h(a: Q128, b: Q128): Q128
	local h0: number = bit32.band(a.s0, 0xFFFF)
	local h1: number = bit32.band(a.s1, 0xFFFF)
	local h2: number = bit32.band(b.s0, 0xFFFF)
	local h3: number = bit32.band(b.s1, 0xFFFF)
	return {
		s0 = bit32.bor(h0, bit32.lshift(h1, 16)),
		s1 = bit32.bor(h2, bit32.lshift(h3, 16)),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.cmeqZero2d(a: Q128): Q128
	local m0: number = if (a.s0 == 0 and a.s1 == 0) then 0xFFFFFFFF else 0
	local m1: number = if (a.s2 == 0 and a.s3 == 0) then 0xFFFFFFFF else 0
	return { s0 = m0, s1 = m0, s2 = m1, s3 = m1 }
end

function Neon128.fcmgtZero2s(a: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpGtF32(a.s0, 0) then 0xFFFFFFFF else 0,
		s1 = if Float754.aarch64FcmpGtF32(a.s1, 0) then 0xFFFFFFFF else 0,
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fcmgeZero4s(a: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpGeF32(a.s0, 0) then 0xFFFFFFFF else 0,
		s1 = if Float754.aarch64FcmpGeF32(a.s1, 0) then 0xFFFFFFFF else 0,
		s2 = if Float754.aarch64FcmpGeF32(a.s2, 0) then 0xFFFFFFFF else 0,
		s3 = if Float754.aarch64FcmpGeF32(a.s3, 0) then 0xFFFFFFFF else 0,
	}
end

function Neon128.fcmgeZero2s(a: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpGeF32(a.s0, 0) then 0xFFFFFFFF else 0,
		s1 = if Float754.aarch64FcmpGeF32(a.s1, 0) then 0xFFFFFFFF else 0,
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fcmge4s(a: Q128, b: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpGeF32(a.s0, b.s0) then 0xFFFFFFFF else 0,
		s1 = if Float754.aarch64FcmpGeF32(a.s1, b.s1) then 0xFFFFFFFF else 0,
		s2 = if Float754.aarch64FcmpGeF32(a.s2, b.s2) then 0xFFFFFFFF else 0,
		s3 = if Float754.aarch64FcmpGeF32(a.s3, b.s3) then 0xFFFFFFFF else 0,
	}
end

function Neon128.fcmge2s(a: Q128, b: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpGeF32(a.s0, b.s0) then 0xFFFFFFFF else 0,
		s1 = if Float754.aarch64FcmpGeF32(a.s1, b.s1) then 0xFFFFFFFF else 0,
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fcmeq4s(a: Q128, b: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpEqF32(a.s0, b.s0) then 0xFFFFFFFF else 0,
		s1 = if Float754.aarch64FcmpEqF32(a.s1, b.s1) then 0xFFFFFFFF else 0,
		s2 = if Float754.aarch64FcmpEqF32(a.s2, b.s2) then 0xFFFFFFFF else 0,
		s3 = if Float754.aarch64FcmpEqF32(a.s3, b.s3) then 0xFFFFFFFF else 0,
	}
end

function Neon128.fcmeq2s(a: Q128, b: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpEqF32(a.s0, b.s0) then 0xFFFFFFFF else 0,
		s1 = if Float754.aarch64FcmpEqF32(a.s1, b.s1) then 0xFFFFFFFF else 0,
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fcmeqZero4s(a: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpEqF32(a.s0, 0) then 0xFFFFFFFF else 0,
		s1 = if Float754.aarch64FcmpEqF32(a.s1, 0) then 0xFFFFFFFF else 0,
		s2 = if Float754.aarch64FcmpEqF32(a.s2, 0) then 0xFFFFFFFF else 0,
		s3 = if Float754.aarch64FcmpEqF32(a.s3, 0) then 0xFFFFFFFF else 0,
	}
end

function Neon128.fcmeqZero2s(a: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpEqF32(a.s0, 0) then 0xFFFFFFFF else 0,
		s1 = if Float754.aarch64FcmpEqF32(a.s1, 0) then 0xFFFFFFFF else 0,
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fcmltZero2s(a: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpMiF32(a.s0, 0) then 0xFFFFFFFF else 0,
		s1 = if Float754.aarch64FcmpMiF32(a.s1, 0) then 0xFFFFFFFF else 0,
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.cmgt4s(a: Q128, b: Q128): Q128
	return {
		s0 = if Int64.sext32(a.s0) > Int64.sext32(b.s0) then 0xFFFFFFFF else 0,
		s1 = if Int64.sext32(a.s1) > Int64.sext32(b.s1) then 0xFFFFFFFF else 0,
		s2 = if Int64.sext32(a.s2) > Int64.sext32(b.s2) then 0xFFFFFFFF else 0,
		s3 = if Int64.sext32(a.s3) > Int64.sext32(b.s3) then 0xFFFFFFFF else 0,
	}
end

function Neon128.cmgt2s(a: Q128, b: Q128): Q128
	return {
		s0 = if Int64.sext32(a.s0) > Int64.sext32(b.s0) then 0xFFFFFFFF else 0,
		s1 = if Int64.sext32(a.s1) > Int64.sext32(b.s1) then 0xFFFFFFFF else 0,
		s2 = 0,
		s3 = 0,
	}
end

-- AArch64 `USHLL Vd.8H, Vn.8B, #sh` (unsigned zero-extend 8 bytes -> 8 u16s shifted left by `sh` in `0..7`)
function Neon128.ushll8h_8b(a: Q128, sh: number): Q128
	local b0: number = bit32.band(bit32.lshift(bit32.extract(a.s0, 0, 8), sh), 0xFFFF)
	local b1: number = bit32.band(bit32.lshift(bit32.extract(a.s0, 8, 8), sh), 0xFFFF)
	local b2: number = bit32.band(bit32.lshift(bit32.extract(a.s0, 16, 8), sh), 0xFFFF)
	local b3: number = bit32.band(bit32.lshift(bit32.extract(a.s0, 24, 8), sh), 0xFFFF)
	local b4: number = bit32.band(bit32.lshift(bit32.extract(a.s1, 0, 8), sh), 0xFFFF)
	local b5: number = bit32.band(bit32.lshift(bit32.extract(a.s1, 8, 8), sh), 0xFFFF)
	local b6: number = bit32.band(bit32.lshift(bit32.extract(a.s1, 16, 8), sh), 0xFFFF)
	local b7: number = bit32.band(bit32.lshift(bit32.extract(a.s1, 24, 8), sh), 0xFFFF)
	return {
		s0 = bit32.bor(b0, bit32.lshift(b1, 16)),
		s1 = bit32.bor(b2, bit32.lshift(b3, 16)),
		s2 = bit32.bor(b4, bit32.lshift(b5, 16)),
		s3 = bit32.bor(b6, bit32.lshift(b7, 16)),
	}
end

-- AArch64 `USHLL Vd.4S, Vn.4H, #sh` (unsigned zero-extend 4 u16s -> 4 u32s shifted left by `sh` in `0..15`)
function Neon128.ushll4s_4h(a: Q128, sh: number): Q128
	return {
		s0 = bit32.lshift(bit32.extract(a.s0, 0, 16), sh),
		s1 = bit32.lshift(bit32.extract(a.s0, 16, 16), sh),
		s2 = bit32.lshift(bit32.extract(a.s1, 0, 16), sh),
		s3 = bit32.lshift(bit32.extract(a.s1, 16, 16), sh),
	}
end

-- AArch64 `SHLL Vd.2D, Vn.2S, #32` (sign/zero irrelevant for << 32: low 32 bits become high 32 bits)
function Neon128.shll2d_2s(a: Q128): Q128
	return { s0 = 0, s1 = a.s0, s2 = 0, s3 = a.s1 }
end

-- ============================================================================
-- Session-20 Pure `[EKSAK 1:1]` NEON/ASIMD ISA & Operand Completion
-- (Live-probed on Unicorn 2.1.4 ARM64: TBL, UMAXV, ADDV, XTN/XTN2, USHLL2/SSHLL/SSHLL2,
--  USRA, USHL/SSHL, BIT/BIF/BSL.8B, CMEQ/CMHI/CMHS/CMGT/CMGE/CMLT, UZP1/UZP2/ZIP/TRN,
--  FCVTL/FCVTL2/FCVTN/FCVTN2 FP16<->FP32 & FP32<->FP64, Vector FCVT{P,M,A,Z}{S,U}, F64x2)
-- ============================================================================

local function getByte(q: Q128, idx: number): number
	local w: number = if idx < 4 then q.s0 elseif idx < 8 then q.s1 elseif idx < 12 then q.s2 else q.s3
	return bit32.extract(w, bit32.band(idx, 3) * 8, 8)
end

local function packBytes16(b: { number }): Q128
	return {
		s0 = bit32.bor(b[1], bit32.lshift(b[2], 8), bit32.lshift(b[3], 16), bit32.lshift(b[4], 24)),
		s1 = bit32.bor(b[5], bit32.lshift(b[6], 8), bit32.lshift(b[7], 16), bit32.lshift(b[8], 24)),
		s2 = bit32.bor(b[9], bit32.lshift(b[10], 8), bit32.lshift(b[11], 16), bit32.lshift(b[12], 24)),
		s3 = bit32.bor(b[13], bit32.lshift(b[14], 8), bit32.lshift(b[15], 16), bit32.lshift(b[16], 24)),
	}
end

local function packBytes8(b: { number }): Q128
	return {
		s0 = bit32.bor(b[1], bit32.lshift(b[2], 8), bit32.lshift(b[3], 16), bit32.lshift(b[4], 24)),
		s1 = bit32.bor(b[5], bit32.lshift(b[6], 8), bit32.lshift(b[7], 16), bit32.lshift(b[8], 24)),
		s2 = 0,
		s3 = 0,
	}
end

local function getH(q: Q128, idx: number): number
	local w: number = if idx < 2 then q.s0 elseif idx < 4 then q.s1 elseif idx < 6 then q.s2 else q.s3
	return bit32.extract(w, bit32.band(idx, 1) * 16, 16)
end

local function packH8(h: { number }): Q128
	return {
		s0 = bit32.bor(bit32.band(h[1], 0xFFFF), bit32.lshift(bit32.band(h[2], 0xFFFF), 16)),
		s1 = bit32.bor(bit32.band(h[3], 0xFFFF), bit32.lshift(bit32.band(h[4], 0xFFFF), 16)),
		s2 = bit32.bor(bit32.band(h[5], 0xFFFF), bit32.lshift(bit32.band(h[6], 0xFFFF), 16)),
		s3 = bit32.bor(bit32.band(h[7], 0xFFFF), bit32.lshift(bit32.band(h[8], 0xFFFF), 16)),
	}
end

local function packH4(h: { number }): Q128
	return {
		s0 = bit32.bor(bit32.band(h[1], 0xFFFF), bit32.lshift(bit32.band(h[2], 0xFFFF), 16)),
		s1 = bit32.bor(bit32.band(h[3], 0xFFFF), bit32.lshift(bit32.band(h[4], 0xFFFF), 16)),
		s2 = 0,
		s3 = 0,
	}
end

local function u64Cmp(aLo: number, aHi: number, bLo: number, bHi: number): number
	if aHi ~= bHi then
		return if aHi > bHi then 1 else -1
	end
	if aLo ~= bLo then
		return if aLo > bLo then 1 else -1
	end
	return 0
end

local function s64Cmp(aLo: number, aHi: number, bLo: number, bHi: number): number
	local as: number = Int64.sext32(aHi)
	local bs: number = Int64.sext32(bHi)
	if as ~= bs then
		return if as > bs then 1 else -1
	end
	if aLo ~= bLo then
		return if aLo > bLo then 1 else -1
	end
	return 0
end

-- `TBL` (1/2/3/4-register table lookup, `.8b` zeroes upper 64 bits; out-of-range idx -> 0)
local function tblLookupByte(tables: { Q128 }, idxByte: number): number
	local tIdx: number = bit32.rshift(idxByte, 4) + 1
	if tIdx > #tables then
		return 0
	end
	return getByte(tables[tIdx], bit32.band(idxByte, 15))
end

function Neon128.tbl1_8b(t0: Q128, idx: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do
		local b: number = getByte(idx, i)
		out[i + 1] = if b < 16 then getByte(t0, b) else 0
	end
	return packBytes8(out)
end

function Neon128.tbl1_16b(t0: Q128, idx: Q128): Q128
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do
		local b: number = getByte(idx, i)
		out[i + 1] = if b < 16 then getByte(t0, b) else 0
	end
	return packBytes16(out)
end

function Neon128.tbl2_8b(t0: Q128, t1: Q128, idx: Q128): Q128
	local tabs: { Q128 } = { t0, t1 }
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do
		out[i + 1] = tblLookupByte(tabs, getByte(idx, i))
	end
	return packBytes8(out)
end

function Neon128.tbl2_16b(t0: Q128, t1: Q128, idx: Q128): Q128
	local tabs: { Q128 } = { t0, t1 }
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do
		out[i + 1] = tblLookupByte(tabs, getByte(idx, i))
	end
	return packBytes16(out)
end

function Neon128.tbl3_8b(t0: Q128, t1: Q128, t2: Q128, idx: Q128): Q128
	local tabs: { Q128 } = { t0, t1, t2 }
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do
		out[i + 1] = tblLookupByte(tabs, getByte(idx, i))
	end
	return packBytes8(out)
end

function Neon128.tbl3_16b(t0: Q128, t1: Q128, t2: Q128, idx: Q128): Q128
	local tabs: { Q128 } = { t0, t1, t2 }
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do
		out[i + 1] = tblLookupByte(tabs, getByte(idx, i))
	end
	return packBytes16(out)
end

function Neon128.tbl4_8b(t0: Q128, t1: Q128, t2: Q128, t3: Q128, idx: Q128): Q128
	local tabs: { Q128 } = { t0, t1, t2, t3 }
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do
		out[i + 1] = tblLookupByte(tabs, getByte(idx, i))
	end
	return packBytes8(out)
end

function Neon128.tbl4_16b(t0: Q128, t1: Q128, t2: Q128, t3: Q128, idx: Q128): Q128
	local tabs: { Q128 } = { t0, t1, t2, t3 }
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do
		out[i + 1] = tblLookupByte(tabs, getByte(idx, i))
	end
	return packBytes16(out)
end

-- `UMAXV` & `ADDV` across-vector reductions (zero-extending upper bits to 128b!)
function Neon128.umaxv8b(a: Q128): Q128
	local m: number = 0
	for i = 0, 7 do
		local v: number = getByte(a, i)
		if v > m then m = v end
	end
	return { s0 = m, s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.umaxv16b(a: Q128): Q128
	local m: number = 0
	for i = 0, 15 do
		local v: number = getByte(a, i)
		if v > m then m = v end
	end
	return { s0 = m, s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.umaxv4h(a: Q128): Q128
	local m: number = 0
	for i = 0, 3 do
		local v: number = getH(a, i)
		if v > m then m = v end
	end
	return { s0 = m, s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.umaxv8h(a: Q128): Q128
	local m: number = 0
	for i = 0, 7 do
		local v: number = getH(a, i)
		if v > m then m = v end
	end
	return { s0 = m, s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.umaxv4s(a: Q128): Q128
	local m: number = a.s0
	if a.s1 > m then m = a.s1 end
	if a.s2 > m then m = a.s2 end
	if a.s3 > m then m = a.s3 end
	return { s0 = m, s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.addv8b(a: Q128): Q128
	local acc: number = 0
	for i = 0, 7 do acc += getByte(a, i) end
	return { s0 = bit32.band(acc, 0xFF), s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.addv16b(a: Q128): Q128
	local acc: number = 0
	for i = 0, 15 do acc += getByte(a, i) end
	return { s0 = bit32.band(acc, 0xFF), s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.addv4h(a: Q128): Q128
	local acc: number = 0
	for i = 0, 3 do acc += getH(a, i) end
	return { s0 = bit32.band(acc, 0xFFFF), s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.addv8h(a: Q128): Q128
	local acc: number = 0
	for i = 0, 7 do acc += getH(a, i) end
	return { s0 = bit32.band(acc, 0xFFFF), s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.addv4s(a: Q128): Q128
	local acc: number = (a.s0 + a.s1 + a.s2 + a.s3) % 4294967296
	return { s0 = acc, s1 = 0, s2 = 0, s3 = 0 }
end

-- `XTN` & `XTN2` (extract narrow low/high half)
function Neon128.xtn8b_8h(a: Q128): Q128
	local b: { number } = table.create(8, 0)
	for i = 0, 7 do b[i + 1] = bit32.band(getH(a, i), 0xFF) end
	return packBytes8(b)
end

function Neon128.xtn2_16b_8h(dst: Q128, a: Q128): Q128
	local lo: Q128 = Neon128.xtn8b_8h(a)
	return { s0 = dst.s0, s1 = dst.s1, s2 = lo.s0, s3 = lo.s1 }
end

function Neon128.xtn4h_4s(a: Q128): Q128
	return {
		s0 = bit32.bor(bit32.band(a.s0, 0xFFFF), bit32.lshift(bit32.band(a.s1, 0xFFFF), 16)),
		s1 = bit32.bor(bit32.band(a.s2, 0xFFFF), bit32.lshift(bit32.band(a.s3, 0xFFFF), 16)),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.xtn2_8h_4s(dst: Q128, a: Q128): Q128
	local lo: Q128 = Neon128.xtn4h_4s(a)
	return { s0 = dst.s0, s1 = dst.s1, s2 = lo.s0, s3 = lo.s1 }
end

function Neon128.xtn2s_2d(a: Q128): Q128
	return { s0 = a.s0, s1 = a.s2, s2 = 0, s3 = 0 }
end

function Neon128.xtn2_4s_2d(dst: Q128, a: Q128): Q128
	return { s0 = dst.s0, s1 = dst.s1, s2 = a.s0, s3 = a.s2 }
end

-- `USHLL`/`USHLL2`/`SSHLL`/`SSHLL2`
function Neon128.ushll2d_2s(a: Q128, sh: number): Q128
	local l0: number, h0: number = Int64.shl64(a.s0, 0, sh)
	local l1: number, h1: number = Int64.shl64(a.s1, 0, sh)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.ushll2_8h_16b(a: Q128, sh: number): Q128
	return Neon128.ushll8h_8b({ s0 = a.s2, s1 = a.s3, s2 = 0, s3 = 0 }, sh)
end

function Neon128.ushll2_4s_8h(a: Q128, sh: number): Q128
	return Neon128.ushll4s_4h({ s0 = a.s2, s1 = a.s3, s2 = 0, s3 = 0 }, sh)
end

function Neon128.ushll2_2d_4s(a: Q128, sh: number): Q128
	return Neon128.ushll2d_2s({ s0 = a.s2, s1 = a.s3, s2 = 0, s3 = 0 }, sh)
end

function Neon128.sshll8h_8b(a: Q128, sh: number): Q128
	local h: { number } = table.create(8, 0)
	for i = 0, 7 do
		local sx: number = Int64.sext8(getByte(a, i))
		h[i + 1] = bit32.band(bit32.lshift(sx % 65536, sh), 0xFFFF)
	end
	return packH8(h)
end

function Neon128.sshll2_8h_16b(a: Q128, sh: number): Q128
	return Neon128.sshll8h_8b({ s0 = a.s2, s1 = a.s3, s2 = 0, s3 = 0 }, sh)
end

function Neon128.sshll4s_4h(a: Q128, sh: number): Q128
	return {
		s0 = bit32.lshift(Int64.sext16(getH(a, 0)) % 4294967296, sh),
		s1 = bit32.lshift(Int64.sext16(getH(a, 1)) % 4294967296, sh),
		s2 = bit32.lshift(Int64.sext16(getH(a, 2)) % 4294967296, sh),
		s3 = bit32.lshift(Int64.sext16(getH(a, 3)) % 4294967296, sh),
	}
end

function Neon128.sshll2_4s_8h(a: Q128, sh: number): Q128
	return Neon128.sshll4s_4h({ s0 = a.s2, s1 = a.s3, s2 = 0, s3 = 0 }, sh)
end

function Neon128.sshll2d_2s(a: Q128, sh: number): Q128
	local h0: number = if a.s0 >= 0x80000000 then 0xFFFFFFFF else 0
	local h1: number = if a.s1 >= 0x80000000 then 0xFFFFFFFF else 0
	local l0: number, r0: number = Int64.shl64(a.s0, h0, sh)
	local l1: number, r1: number = Int64.shl64(a.s1, h1, sh)
	return { s0 = l0, s1 = r0, s2 = l1, s3 = r1 }
end

function Neon128.sshll2_2d_4s(a: Q128, sh: number): Q128
	return Neon128.sshll2d_2s({ s0 = a.s2, s1 = a.s3, s2 = 0, s3 = 0 }, sh)
end

-- `USRA` (unsigned shift right by `1..lane_bits` and accumulate into dst)
function Neon128.usra8b(d: Q128, a: Q128, sh: number): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do
		local r: number = if sh >= 8 then 0 else bit32.rshift(getByte(a, i), sh)
		out[i + 1] = bit32.band(getByte(d, i) + r, 0xFF)
	end
	return packBytes8(out)
end

function Neon128.usra16b(d: Q128, a: Q128, sh: number): Q128
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do
		local r: number = if sh >= 8 then 0 else bit32.rshift(getByte(a, i), sh)
		out[i + 1] = bit32.band(getByte(d, i) + r, 0xFF)
	end
	return packBytes16(out)
end

function Neon128.usra4h(d: Q128, a: Q128, sh: number): Q128
	local out: { number } = table.create(4, 0)
	for i = 0, 3 do
		local r: number = if sh >= 16 then 0 else bit32.rshift(getH(a, i), sh)
		out[i + 1] = bit32.band(getH(d, i) + r, 0xFFFF)
	end
	return packH4(out)
end

function Neon128.usra8h(d: Q128, a: Q128, sh: number): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do
		local r: number = if sh >= 16 then 0 else bit32.rshift(getH(a, i), sh)
		out[i + 1] = bit32.band(getH(d, i) + r, 0xFFFF)
	end
	return packH8(out)
end

function Neon128.usra2s(d: Q128, a: Q128, sh: number): Q128
	local r0: number = if sh >= 32 then 0 else bit32.rshift(a.s0, sh)
	local r1: number = if sh >= 32 then 0 else bit32.rshift(a.s1, sh)
	return { s0 = (d.s0 + r0) % 4294967296, s1 = (d.s1 + r1) % 4294967296, s2 = 0, s3 = 0 }
end

function Neon128.usra4s(d: Q128, a: Q128, sh: number): Q128
	local r0: number = if sh >= 32 then 0 else bit32.rshift(a.s0, sh)
	local r1: number = if sh >= 32 then 0 else bit32.rshift(a.s1, sh)
	local r2: number = if sh >= 32 then 0 else bit32.rshift(a.s2, sh)
	local r3: number = if sh >= 32 then 0 else bit32.rshift(a.s3, sh)
	return {
		s0 = (d.s0 + r0) % 4294967296,
		s1 = (d.s1 + r1) % 4294967296,
		s2 = (d.s2 + r2) % 4294967296,
		s3 = (d.s3 + r3) % 4294967296,
	}
end

function Neon128.usra2d(d: Q128, a: Q128, sh: number): Q128
	local r0L: number, r0H: number = 0, 0
	local r1L: number, r1H: number = 0, 0
	if sh < 64 then
		r0L, r0H = Int64.shr64(a.s0, a.s1, sh)
		r1L, r1H = Int64.shr64(a.s2, a.s3, sh)
	end
	local s0: number, s1: number = Int64.add64(d.s0, d.s1, r0L, r0H)
	local s2: number, s3: number = Int64.add64(d.s2, d.s3, r1L, r1H)
	return { s0 = s0, s1 = s1, s2 = s2, s3 = s3 }
end

function Neon128.usraScalarD(d: Q128, a: Q128, sh: number): Q128
	local r0L: number, r0H: number = 0, 0
	if sh < 64 then
		r0L, r0H = Int64.shr64(a.s0, a.s1, sh)
	end
	local s0: number, s1: number = Int64.add64(d.s0, d.s1, r0L, r0H)
	return { s0 = s0, s1 = s1, s2 = 0, s3 = 0 }
end

-- `USHL` / `SSHL` (variable per-lane signed 8-bit shift count: positive=left, negative=right)
local function ushlLane(val: number, shiftByte: number, bits: number, mask: number): number
	local s: number = Int64.sext8(bit32.band(shiftByte, 0xFF))
	if s >= 0 then
		if s >= bits then return 0 end
		return bit32.band(bit32.lshift(val, s), mask)
	else
		local r: number = -s
		if r >= bits then return 0 end
		return bit32.rshift(bit32.band(val, mask), r)
	end
end

local function sshlLane(val: number, shiftByte: number, bits: number, mask: number): number
	local s: number = Int64.sext8(bit32.band(shiftByte, 0xFF))
	if s >= 0 then
		if s >= bits then return 0 end
		return bit32.band(bit32.lshift(val, s), mask)
	else
		local r: number = -s
		local signBit: number = bit32.lshift(1, bits - 1)
		local isNeg: boolean = bit32.btest(val, signBit)
		if r >= bits then
			return if isNeg then mask else 0
		end
		local shifted: number = bit32.rshift(bit32.band(val, mask), r)
		if isNeg then
			local fill: number = bit32.band(bit32.bnot(bit32.rshift(mask, r)), mask)
			return bit32.bor(shifted, fill)
		end
		return shifted
	end
end

local function ushl64Lane(lo: number, hi: number, shiftByte: number): (number, number)
	local s: number = Int64.sext8(bit32.band(shiftByte, 0xFF))
	if s >= 0 then
		if s >= 64 then return 0, 0 end
		return Int64.shl64(lo, hi, s)
	else
		local r: number = -s
		if r >= 64 then return 0, 0 end
		return Int64.shr64(lo, hi, r)
	end
end

local function sshl64Lane(lo: number, hi: number, shiftByte: number): (number, number)
	local s: number = Int64.sext8(bit32.band(shiftByte, 0xFF))
	if s >= 0 then
		if s >= 64 then return 0, 0 end
		return Int64.shl64(lo, hi, s)
	else
		local r: number = -s
		if r >= 64 then
			if bit32.btest(hi, 0x80000000) then
				return 0xFFFFFFFF, 0xFFFFFFFF
			end
			return 0, 0
		end
		return Int64.sar64(lo, hi, r)
	end
end

function Neon128.ushl8b(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = ushlLane(getByte(a, i), getByte(b, i), 8, 0xFF) end
	return packBytes8(out)
end

function Neon128.ushl16b(a: Q128, b: Q128): Q128
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do out[i + 1] = ushlLane(getByte(a, i), getByte(b, i), 8, 0xFF) end
	return packBytes16(out)
end

function Neon128.ushl4h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(4, 0)
	for i = 0, 3 do out[i + 1] = ushlLane(getH(a, i), getH(b, i), 16, 0xFFFF) end
	return packH4(out)
end

function Neon128.ushl8h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = ushlLane(getH(a, i), getH(b, i), 16, 0xFFFF) end
	return packH8(out)
end

function Neon128.ushl2s(a: Q128, b: Q128): Q128
	return {
		s0 = ushlLane(a.s0, b.s0, 32, 0xFFFFFFFF),
		s1 = ushlLane(a.s1, b.s1, 32, 0xFFFFFFFF),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.ushl4s(a: Q128, b: Q128): Q128
	return {
		s0 = ushlLane(a.s0, b.s0, 32, 0xFFFFFFFF),
		s1 = ushlLane(a.s1, b.s1, 32, 0xFFFFFFFF),
		s2 = ushlLane(a.s2, b.s2, 32, 0xFFFFFFFF),
		s3 = ushlLane(a.s3, b.s3, 32, 0xFFFFFFFF),
	}
end

function Neon128.ushl2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = ushl64Lane(a.s0, a.s1, b.s0)
	local l1: number, h1: number = ushl64Lane(a.s2, a.s3, b.s2)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.ushlScalarD(a: Q128, b: Q128): Q128
	local l0: number, h0: number = ushl64Lane(a.s0, a.s1, b.s0)
	return { s0 = l0, s1 = h0, s2 = 0, s3 = 0 }
end

function Neon128.sshl8b(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = sshlLane(getByte(a, i), getByte(b, i), 8, 0xFF) end
	return packBytes8(out)
end

function Neon128.sshl16b(a: Q128, b: Q128): Q128
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do out[i + 1] = sshlLane(getByte(a, i), getByte(b, i), 8, 0xFF) end
	return packBytes16(out)
end

function Neon128.sshl4h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(4, 0)
	for i = 0, 3 do out[i + 1] = sshlLane(getH(a, i), getH(b, i), 16, 0xFFFF) end
	return packH4(out)
end

function Neon128.sshl8h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = sshlLane(getH(a, i), getH(b, i), 16, 0xFFFF) end
	return packH8(out)
end

function Neon128.sshl2s(a: Q128, b: Q128): Q128
	return {
		s0 = sshlLane(a.s0, b.s0, 32, 0xFFFFFFFF),
		s1 = sshlLane(a.s1, b.s1, 32, 0xFFFFFFFF),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.sshl4s(a: Q128, b: Q128): Q128
	return {
		s0 = sshlLane(a.s0, b.s0, 32, 0xFFFFFFFF),
		s1 = sshlLane(a.s1, b.s1, 32, 0xFFFFFFFF),
		s2 = sshlLane(a.s2, b.s2, 32, 0xFFFFFFFF),
		s3 = sshlLane(a.s3, b.s3, 32, 0xFFFFFFFF),
	}
end

function Neon128.sshl2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = sshl64Lane(a.s0, a.s1, b.s0)
	local l1: number, h1: number = sshl64Lane(a.s2, a.s3, b.s2)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.sshlScalarD(a: Q128, b: Q128): Q128
	local l0: number, h0: number = sshl64Lane(a.s0, a.s1, b.s0)
	return { s0 = l0, s1 = h0, s2 = 0, s3 = 0 }
end

-- Immediate `SHL` across all remaining widths
function Neon128.shl8bImm(a: Q128, sh: number): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.band(bit32.lshift(getByte(a, i), sh), 0xFF) end
	return packBytes8(out)
end

function Neon128.shl16bImm(a: Q128, sh: number): Q128
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do out[i + 1] = bit32.band(bit32.lshift(getByte(a, i), sh), 0xFF) end
	return packBytes16(out)
end

function Neon128.shl4hImm(a: Q128, sh: number): Q128
	local out: { number } = table.create(4, 0)
	for i = 0, 3 do out[i + 1] = bit32.band(bit32.lshift(getH(a, i), sh), 0xFFFF) end
	return packH4(out)
end

function Neon128.shl8hImm(a: Q128, sh: number): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.band(bit32.lshift(getH(a, i), sh), 0xFFFF) end
	return packH8(out)
end

function Neon128.shl4sImm(a: Q128, sh: number): Q128
	return {
		s0 = bit32.lshift(a.s0, sh),
		s1 = bit32.lshift(a.s1, sh),
		s2 = bit32.lshift(a.s2, sh),
		s3 = bit32.lshift(a.s3, sh),
	}
end

function Neon128.shl2dImm(a: Q128, sh: number): Q128
	local l0: number, h0: number = Int64.shl64(a.s0, a.s1, sh)
	local l1: number, h1: number = Int64.shl64(a.s2, a.s3, sh)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.shlScalarDImm(a: Q128, sh: number): Q128
	local l0: number, h0: number = Int64.shl64(a.s0, a.s1, sh)
	return { s0 = l0, s1 = h0, s2 = 0, s3 = 0 }
end

-- `BIT.8B`, `BIF.8B`, `BSL.8B` (64-bit select, zeroing upper 64 bits!)
function Neon128.bit8b(d: Q128, src: Q128, mask: Q128): Q128
	return {
		s0 = bit32.bor(bit32.band(src.s0, mask.s0), bit32.band(d.s0, bit32.bnot(mask.s0))),
		s1 = bit32.bor(bit32.band(src.s1, mask.s1), bit32.band(d.s1, bit32.bnot(mask.s1))),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.bif8b(d: Q128, src: Q128, mask: Q128): Q128
	return {
		s0 = bit32.bor(bit32.band(d.s0, mask.s0), bit32.band(src.s0, bit32.bnot(mask.s0))),
		s1 = bit32.bor(bit32.band(d.s1, mask.s1), bit32.band(src.s1, bit32.bnot(mask.s1))),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.bsl8b(mask: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = bit32.bor(bit32.band(a.s0, mask.s0), bit32.band(b.s0, bit32.bnot(mask.s0))),
		s1 = bit32.bor(bit32.band(a.s1, mask.s1), bit32.band(b.s1, bit32.bnot(mask.s1))),
		s2 = 0,
		s3 = 0,
	}
end

-- Integer vector comparisons across ALL lane widths (`cmeq`, `cmlt`, `cmhi`, `cmhs`, `cmgt`, `cmge`)
local function cmpBytes(a: Q128, b: Q128, n: number, kind: string): Q128
	local out: { number } = table.create(n, 0)
	for i = 0, n - 1 do
		local x: number = getByte(a, i)
		local y: number = getByte(b, i)
		local ok: boolean
		if kind == "eq" then ok = (x == y)
		elseif kind == "eq0" then ok = (x == 0)
		elseif kind == "lt0" then ok = (Int64.sext8(x) < 0)
		elseif kind == "hi" then ok = (x > y)
		elseif kind == "hs" then ok = (x >= y)
		elseif kind == "gt" then ok = (Int64.sext8(x) > Int64.sext8(y))
		elseif kind == "gt0" then ok = (Int64.sext8(x) > 0)
		elseif kind == "ge" then ok = (Int64.sext8(x) >= Int64.sext8(y))
		elseif kind == "ge0" then ok = (Int64.sext8(x) >= 0)
		else ok = false
		end
		out[i + 1] = if ok then 0xFF else 0
	end
	return if n == 8 then packBytes8(out) else packBytes16(out)
end

local function cmpHalfs(a: Q128, b: Q128, n: number, kind: string): Q128
	local out: { number } = table.create(n, 0)
	for i = 0, n - 1 do
		local x: number = getH(a, i)
		local y: number = getH(b, i)
		local ok: boolean
		if kind == "eq" then ok = (x == y)
		elseif kind == "eq0" then ok = (x == 0)
		elseif kind == "lt0" then ok = (Int64.sext16(x) < 0)
		elseif kind == "hi" then ok = (x > y)
		elseif kind == "hs" then ok = (x >= y)
		elseif kind == "gt" then ok = (Int64.sext16(x) > Int64.sext16(y))
		elseif kind == "gt0" then ok = (Int64.sext16(x) > 0)
		elseif kind == "ge" then ok = (Int64.sext16(x) >= Int64.sext16(y))
		elseif kind == "ge0" then ok = (Int64.sext16(x) >= 0)
		else ok = false
		end
		out[i + 1] = if ok then 0xFFFF else 0
	end
	return if n == 4 then packH4(out) else packH8(out)
end

local function cmpWord(x: number, y: number, kind: string): number
	local ok: boolean
	if kind == "eq" then ok = (x == y)
	elseif kind == "eq0" then ok = (x == 0)
	elseif kind == "lt0" then ok = (Int64.sext32(x) < 0)
	elseif kind == "hi" then ok = (x > y)
	elseif kind == "hs" then ok = (x >= y)
	elseif kind == "gt" then ok = (Int64.sext32(x) > Int64.sext32(y))
	elseif kind == "gt0" then ok = (Int64.sext32(x) > 0)
	elseif kind == "ge" then ok = (Int64.sext32(x) >= Int64.sext32(y))
	elseif kind == "ge0" then ok = (Int64.sext32(x) >= 0)
	else ok = false
	end
	return if ok then 0xFFFFFFFF else 0
end

local function cmpDword(xL: number, xH: number, yL: number, yH: number, kind: string): (number, number)
	local ok: boolean
	if kind == "eq" then ok = (xL == yL and xH == yH)
	elseif kind == "eq0" then ok = (xL == 0 and xH == 0)
	elseif kind == "lt0" then ok = bit32.btest(xH, 0x80000000)
	elseif kind == "hi" then ok = (u64Cmp(xL, xH, yL, yH) > 0)
	elseif kind == "hs" then ok = (u64Cmp(xL, xH, yL, yH) >= 0)
	elseif kind == "gt" then ok = (s64Cmp(xL, xH, yL, yH) > 0)
	elseif kind == "gt0" then ok = (s64Cmp(xL, xH, 0, 0) > 0)
	elseif kind == "ge" then ok = (s64Cmp(xL, xH, yL, yH) >= 0)
	elseif kind == "ge0" then ok = (not bit32.btest(xH, 0x80000000))
	else ok = false
	end
	if ok then return 0xFFFFFFFF, 0xFFFFFFFF end
	return 0, 0
end

function Neon128.cmpVec(a: Q128, b: Q128, vas: string, kind: string): Q128
	if vas == "8b" then return cmpBytes(a, b, 8, kind)
	elseif vas == "16b" then return cmpBytes(a, b, 16, kind)
	elseif vas == "4h" then return cmpHalfs(a, b, 4, kind)
	elseif vas == "8h" then return cmpHalfs(a, b, 8, kind)
	elseif vas == "2s" then
		return { s0 = cmpWord(a.s0, b.s0, kind), s1 = cmpWord(a.s1, b.s1, kind), s2 = 0, s3 = 0 }
	elseif vas == "4s" then
		return {
			s0 = cmpWord(a.s0, b.s0, kind),
			s1 = cmpWord(a.s1, b.s1, kind),
			s2 = cmpWord(a.s2, b.s2, kind),
			s3 = cmpWord(a.s3, b.s3, kind),
		}
	elseif vas == "2d" then
		local l0: number, h0: number = cmpDword(a.s0, a.s1, b.s0, b.s1, kind)
		local l1: number, h1: number = cmpDword(a.s2, a.s3, b.s2, b.s3, kind)
		return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
	elseif vas == "d" then
		local l0: number, h0: number = cmpDword(a.s0, a.s1, b.s0, b.s1, kind)
		return { s0 = l0, s1 = h0, s2 = 0, s3 = 0 }
	end
	error("Unsupported Neon128.cmpVec vas=" .. vas)
end

-- General permutes (`uzp1`, `uzp2`, `zip1`, `zip2`, `trn1`, `trn2`, arbitrary `ext`, `dup`, `rev32`)
function Neon128.uzp1_8b(a: Q128, b: Q128): Q128
	return packBytes8({ getByte(a, 0), getByte(a, 2), getByte(a, 4), getByte(a, 6), getByte(b, 0), getByte(b, 2), getByte(b, 4), getByte(b, 6) })
end

function Neon128.uzp1_16b(a: Q128, b: Q128): Q128
	return packBytes16({
		getByte(a, 0), getByte(a, 2), getByte(a, 4), getByte(a, 6), getByte(a, 8), getByte(a, 10), getByte(a, 12), getByte(a, 14),
		getByte(b, 0), getByte(b, 2), getByte(b, 4), getByte(b, 6), getByte(b, 8), getByte(b, 10), getByte(b, 12), getByte(b, 14),
	})
end

function Neon128.uzp1_8h(a: Q128, b: Q128): Q128
	return packH8({ getH(a, 0), getH(a, 2), getH(a, 4), getH(a, 6), getH(b, 0), getH(b, 2), getH(b, 4), getH(b, 6) })
end

function Neon128.uzp1_2s(a: Q128, b: Q128): Q128
	return { s0 = a.s0, s1 = b.s0, s2 = 0, s3 = 0 }
end

function Neon128.uzp1_2d(a: Q128, b: Q128): Q128
	return { s0 = a.s0, s1 = a.s1, s2 = b.s0, s3 = b.s1 }
end

function Neon128.uzp2_8b(a: Q128, b: Q128): Q128
	return packBytes8({ getByte(a, 1), getByte(a, 3), getByte(a, 5), getByte(a, 7), getByte(b, 1), getByte(b, 3), getByte(b, 5), getByte(b, 7) })
end

function Neon128.uzp2_16b(a: Q128, b: Q128): Q128
	return packBytes16({
		getByte(a, 1), getByte(a, 3), getByte(a, 5), getByte(a, 7), getByte(a, 9), getByte(a, 11), getByte(a, 13), getByte(a, 15),
		getByte(b, 1), getByte(b, 3), getByte(b, 5), getByte(b, 7), getByte(b, 9), getByte(b, 11), getByte(b, 13), getByte(b, 15),
	})
end

function Neon128.uzp2_4h(a: Q128, b: Q128): Q128
	return packH4({ getH(a, 1), getH(a, 3), getH(b, 1), getH(b, 3) })
end

function Neon128.uzp2_8h(a: Q128, b: Q128): Q128
	return packH8({ getH(a, 1), getH(a, 3), getH(a, 5), getH(a, 7), getH(b, 1), getH(b, 3), getH(b, 5), getH(b, 7) })
end

function Neon128.uzp2_2s(a: Q128, b: Q128): Q128
	return { s0 = a.s1, s1 = b.s1, s2 = 0, s3 = 0 }
end

function Neon128.uzp2_4s(a: Q128, b: Q128): Q128
	return { s0 = a.s1, s1 = a.s3, s2 = b.s1, s3 = b.s3 }
end

function Neon128.uzp2_2d(a: Q128, b: Q128): Q128
	return { s0 = a.s2, s1 = a.s3, s2 = b.s2, s3 = b.s3 }
end

function Neon128.zip1_8b(a: Q128, b: Q128): Q128
	return packBytes8({ getByte(a, 0), getByte(b, 0), getByte(a, 1), getByte(b, 1), getByte(a, 2), getByte(b, 2), getByte(a, 3), getByte(b, 3) })
end

function Neon128.zip1_16b(a: Q128, b: Q128): Q128
	return packBytes16({
		getByte(a, 0), getByte(b, 0), getByte(a, 1), getByte(b, 1), getByte(a, 2), getByte(b, 2), getByte(a, 3), getByte(b, 3),
		getByte(a, 4), getByte(b, 4), getByte(a, 5), getByte(b, 5), getByte(a, 6), getByte(b, 6), getByte(a, 7), getByte(b, 7),
	})
end

function Neon128.zip1_4h(a: Q128, b: Q128): Q128
	return packH4({ getH(a, 0), getH(b, 0), getH(a, 1), getH(b, 1) })
end

function Neon128.zip1_8h(a: Q128, b: Q128): Q128
	return packH8({ getH(a, 0), getH(b, 0), getH(a, 1), getH(b, 1), getH(a, 2), getH(b, 2), getH(a, 3), getH(b, 3) })
end

function Neon128.zip1_2d(a: Q128, b: Q128): Q128
	return { s0 = a.s0, s1 = a.s1, s2 = b.s0, s3 = b.s1 }
end

function Neon128.zip2_8b(a: Q128, b: Q128): Q128
	return packBytes8({ getByte(a, 4), getByte(b, 4), getByte(a, 5), getByte(b, 5), getByte(a, 6), getByte(b, 6), getByte(a, 7), getByte(b, 7) })
end

function Neon128.zip2_16b(a: Q128, b: Q128): Q128
	return packBytes16({
		getByte(a, 8), getByte(b, 8), getByte(a, 9), getByte(b, 9), getByte(a, 10), getByte(b, 10), getByte(a, 11), getByte(b, 11),
		getByte(a, 12), getByte(b, 12), getByte(a, 13), getByte(b, 13), getByte(a, 14), getByte(b, 14), getByte(a, 15), getByte(b, 15),
	})
end

function Neon128.zip2_4h(a: Q128, b: Q128): Q128
	return packH4({ getH(a, 2), getH(b, 2), getH(a, 3), getH(b, 3) })
end

function Neon128.zip2_8h(a: Q128, b: Q128): Q128
	return packH8({ getH(a, 4), getH(b, 4), getH(a, 5), getH(b, 5), getH(a, 6), getH(b, 6), getH(a, 7), getH(b, 7) })
end

function Neon128.trn1_8b(a: Q128, b: Q128): Q128
	return packBytes8({ getByte(a, 0), getByte(b, 0), getByte(a, 2), getByte(b, 2), getByte(a, 4), getByte(b, 4), getByte(a, 6), getByte(b, 6) })
end

function Neon128.trn1_16b(a: Q128, b: Q128): Q128
	return packBytes16({
		getByte(a, 0), getByte(b, 0), getByte(a, 2), getByte(b, 2), getByte(a, 4), getByte(b, 4), getByte(a, 6), getByte(b, 6),
		getByte(a, 8), getByte(b, 8), getByte(a, 10), getByte(b, 10), getByte(a, 12), getByte(b, 12), getByte(a, 14), getByte(b, 14),
	})
end

function Neon128.trn1_4h(a: Q128, b: Q128): Q128
	return packH4({ getH(a, 0), getH(b, 0), getH(a, 2), getH(b, 2) })
end

function Neon128.trn1_8h(a: Q128, b: Q128): Q128
	return packH8({ getH(a, 0), getH(b, 0), getH(a, 2), getH(b, 2), getH(a, 4), getH(b, 4), getH(a, 6), getH(b, 6) })
end

function Neon128.trn1_2s(a: Q128, b: Q128): Q128
	return { s0 = a.s0, s1 = b.s0, s2 = 0, s3 = 0 }
end

function Neon128.trn1_2d(a: Q128, b: Q128): Q128
	return { s0 = a.s0, s1 = a.s1, s2 = b.s0, s3 = b.s1 }
end

function Neon128.trn2_8b(a: Q128, b: Q128): Q128
	return packBytes8({ getByte(a, 1), getByte(b, 1), getByte(a, 3), getByte(b, 3), getByte(a, 5), getByte(b, 5), getByte(a, 7), getByte(b, 7) })
end

function Neon128.trn2_16b(a: Q128, b: Q128): Q128
	return packBytes16({
		getByte(a, 1), getByte(b, 1), getByte(a, 3), getByte(b, 3), getByte(a, 5), getByte(b, 5), getByte(a, 7), getByte(b, 7),
		getByte(a, 9), getByte(b, 9), getByte(a, 11), getByte(b, 11), getByte(a, 13), getByte(b, 13), getByte(a, 15), getByte(b, 15),
	})
end

function Neon128.trn2_4h(a: Q128, b: Q128): Q128
	return packH4({ getH(a, 1), getH(b, 1), getH(a, 3), getH(b, 3) })
end

function Neon128.trn2_8h(a: Q128, b: Q128): Q128
	return packH8({ getH(a, 1), getH(b, 1), getH(a, 3), getH(b, 3), getH(a, 5), getH(b, 5), getH(a, 7), getH(b, 7) })
end

function Neon128.trn2_2s(a: Q128, b: Q128): Q128
	return { s0 = a.s1, s1 = b.s1, s2 = 0, s3 = 0 }
end

function Neon128.trn2_2d(a: Q128, b: Q128): Q128
	return { s0 = a.s2, s1 = a.s3, s2 = b.s2, s3 = b.s3 }
end

-- Arbitrary byte-shift `EXT` (`0..7` for `.8b`, `0..15` for `.16b`)
function Neon128.ext8bAny(a: Q128, b: Q128, idx: number): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do
		local pos: number = idx + i
		out[i + 1] = if pos < 8 then getByte(a, pos) else getByte(b, pos - 8)
	end
	return packBytes8(out)
end

function Neon128.ext16bAny(a: Q128, b: Q128, idx: number): Q128
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do
		local pos: number = idx + i
		out[i + 1] = if pos < 16 then getByte(a, pos) else getByte(b, pos - 16)
	end
	return packBytes16(out)
end

-- `DUP` missing GP & lane forms
function Neon128.dup8bU8(v: number): Q128
	local b: number = bit32.band(v, 0xFF)
	local w: number = bit32.bor(b, bit32.lshift(b, 8), bit32.lshift(b, 16), bit32.lshift(b, 24))
	return { s0 = w, s1 = w, s2 = 0, s3 = 0 }
end

function Neon128.dup16bU8(v: number): Q128
	local b: number = bit32.band(v, 0xFF)
	local w: number = bit32.bor(b, bit32.lshift(b, 8), bit32.lshift(b, 16), bit32.lshift(b, 24))
	return { s0 = w, s1 = w, s2 = w, s3 = w }
end

function Neon128.dup4hU16(v: number): Q128
	local h: number = bit32.band(v, 0xFFFF)
	local w: number = bit32.bor(h, bit32.lshift(h, 16))
	return { s0 = w, s1 = w, s2 = 0, s3 = 0 }
end

function Neon128.dup8hU16(v: number): Q128
	local h: number = bit32.band(v, 0xFFFF)
	local w: number = bit32.bor(h, bit32.lshift(h, 16))
	return { s0 = w, s1 = w, s2 = w, s3 = w }
end

function Neon128.dup8bLane(a: Q128, lane: number): Q128
	return Neon128.dup8bU8(getByte(a, lane))
end

function Neon128.dup16bLane(a: Q128, lane: number): Q128
	return Neon128.dup16bU8(getByte(a, lane))
end

function Neon128.dup4hLane(a: Q128, lane: number): Q128
	return Neon128.dup4hU16(getH(a, lane))
end

function Neon128.dup8hLane(a: Q128, lane: number): Q128
	return Neon128.dup8hU16(getH(a, lane))
end

-- `REV32` vector byte/halfword reversals inside 32-bit containers
function Neon128.rev32_8b(a: Q128): Q128
	return { s0 = bit32.byteswap(a.s0), s1 = bit32.byteswap(a.s1), s2 = 0, s3 = 0 }
end

function Neon128.rev32_16b(a: Q128): Q128
	return { s0 = bit32.byteswap(a.s0), s1 = bit32.byteswap(a.s1), s2 = bit32.byteswap(a.s2), s3 = bit32.byteswap(a.s3) }
end

function Neon128.rev32_4h(a: Q128): Q128
	return { s0 = bit32.rrotate(a.s0, 16), s1 = bit32.rrotate(a.s1, 16), s2 = 0, s3 = 0 }
end

function Neon128.rev32_8h(a: Q128): Q128
	return {
		s0 = bit32.rrotate(a.s0, 16),
		s1 = bit32.rrotate(a.s1, 16),
		s2 = bit32.rrotate(a.s2, 16),
		s3 = bit32.rrotate(a.s3, 16),
	}
end

-- SIMD integer `ADD`/`SUB` missing widths & `MLA.4S`
function Neon128.add8b(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.band(getByte(a, i) + getByte(b, i), 0xFF) end
	return packBytes8(out)
end

function Neon128.add16b(a: Q128, b: Q128): Q128
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do out[i + 1] = bit32.band(getByte(a, i) + getByte(b, i), 0xFF) end
	return packBytes16(out)
end

function Neon128.add4h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(4, 0)
	for i = 0, 3 do out[i + 1] = bit32.band(getH(a, i) + getH(b, i), 0xFFFF) end
	return packH4(out)
end

function Neon128.add8h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.band(getH(a, i) + getH(b, i), 0xFFFF) end
	return packH8(out)
end

function Neon128.add2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = Int64.add64(a.s0, a.s1, b.s0, b.s1)
	local l1: number, h1: number = Int64.add64(a.s2, a.s3, b.s2, b.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.sub8b(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.band(getByte(a, i) - getByte(b, i), 0xFF) end
	return packBytes8(out)
end

function Neon128.sub16b(a: Q128, b: Q128): Q128
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do out[i + 1] = bit32.band(getByte(a, i) - getByte(b, i), 0xFF) end
	return packBytes16(out)
end

function Neon128.sub4h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(4, 0)
	for i = 0, 3 do out[i + 1] = bit32.band(getH(a, i) - getH(b, i), 0xFFFF) end
	return packH4(out)
end

function Neon128.sub8h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.band(getH(a, i) - getH(b, i), 0xFFFF) end
	return packH8(out)
end

function Neon128.sub2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = Int64.sub64(a.s0, a.s1, b.s0, b.s1)
	local l1: number, h1: number = Int64.sub64(a.s2, a.s3, b.s2, b.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.mla4s(acc: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = (acc.s0 + Int64.mul32(a.s0, b.s0)) % 4294967296,
		s1 = (acc.s1 + Int64.mul32(a.s1, b.s1)) % 4294967296,
		s2 = (acc.s2 + Int64.mul32(a.s2, b.s2)) % 4294967296,
		s3 = (acc.s3 + Int64.mul32(a.s3, b.s3)) % 4294967296,
	}
end

-- `FCVTL`/`FCVTL2` & `FCVTN`/`FCVTN2` (FP16 <-> FP32 & FP32 <-> FP64)
function Neon128.fcvtl4s_4h(a: Q128): Q128
	return {
		s0 = Float754.f16ToF32Bits(getH(a, 0)),
		s1 = Float754.f16ToF32Bits(getH(a, 1)),
		s2 = Float754.f16ToF32Bits(getH(a, 2)),
		s3 = Float754.f16ToF32Bits(getH(a, 3)),
	}
end

function Neon128.fcvtl2_4s_8h(a: Q128): Q128
	return {
		s0 = Float754.f16ToF32Bits(getH(a, 4)),
		s1 = Float754.f16ToF32Bits(getH(a, 5)),
		s2 = Float754.f16ToF32Bits(getH(a, 6)),
		s3 = Float754.f16ToF32Bits(getH(a, 7)),
	}
end

function Neon128.fcvtn4h_4s(a: Q128): Q128
	return packH4({
		Float754.f32ToF16Bits(a.s0),
		Float754.f32ToF16Bits(a.s1),
		Float754.f32ToF16Bits(a.s2),
		Float754.f32ToF16Bits(a.s3),
	})
end

function Neon128.fcvtn2_8h_4s(dst: Q128, a: Q128): Q128
	local lo: Q128 = Neon128.fcvtn4h_4s(a)
	return { s0 = dst.s0, s1 = dst.s1, s2 = lo.s0, s3 = lo.s1 }
end

function Neon128.fcvtl2d_2s(a: Q128): Q128
	local l0: number, h0: number = Float754.fcvtF32ToF64Bits(a.s0)
	local l1: number, h1: number = Float754.fcvtF32ToF64Bits(a.s1)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fcvtl2_2d_4s(a: Q128): Q128
	local l0: number, h0: number = Float754.fcvtF32ToF64Bits(a.s2)
	local l1: number, h1: number = Float754.fcvtF32ToF64Bits(a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fcvtn2s_2d(a: Q128): Q128
	return {
		s0 = Float754.fcvtF64ToF32Bits(a.s0, a.s1),
		s1 = Float754.fcvtF64ToF32Bits(a.s2, a.s3),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fcvtn2_4s_2d(dst: Q128, a: Q128): Q128
	return {
		s0 = dst.s0,
		s1 = dst.s1,
		s2 = Float754.fcvtF64ToF32Bits(a.s0, a.s1),
		s3 = Float754.fcvtF64ToF32Bits(a.s2, a.s3),
	}
end

-- Vector FP missing `.2s`/`.4s`/`.2d` unary, binary, compare & directional int-conversion ops
function Neon128.fabd2s(a: Q128, b: Q128): Q128
	return { s0 = Float754.abdF32Bits(a.s0, b.s0), s1 = Float754.abdF32Bits(a.s1, b.s1), s2 = 0, s3 = 0 }
end

function Neon128.fabd2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = Float754.abdF64Bits(a.s0, a.s1, b.s0, b.s1)
	local l1: number, h1: number = Float754.abdF64Bits(a.s2, a.s3, b.s2, b.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fadd2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = Float754.addF64Bits(a.s0, a.s1, b.s0, b.s1)
	local l1: number, h1: number = Float754.addF64Bits(a.s2, a.s3, b.s2, b.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fsub2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = Float754.subF64Bits(a.s0, a.s1, b.s0, b.s1)
	local l1: number, h1: number = Float754.subF64Bits(a.s2, a.s3, b.s2, b.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fmul2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = Float754.mulF64Bits(a.s0, a.s1, b.s0, b.s1)
	local l1: number, h1: number = Float754.mulF64Bits(a.s2, a.s3, b.s2, b.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fdiv2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = Float754.divF64Bits(a.s0, a.s1, b.s0, b.s1)
	local l1: number, h1: number = Float754.divF64Bits(a.s2, a.s3, b.s2, b.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fmaxnm2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = Float754.aarch64FmaxnmF64Bits(a.s0, a.s1, b.s0, b.s1)
	local l1: number, h1: number = Float754.aarch64FmaxnmF64Bits(a.s2, a.s3, b.s2, b.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fminnm2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = Float754.aarch64FminnmF64Bits(a.s0, a.s1, b.s0, b.s1)
	local l1: number, h1: number = Float754.aarch64FminnmF64Bits(a.s2, a.s3, b.s2, b.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fneg2d(a: Q128): Q128
	return { s0 = a.s0, s1 = bit32.bxor(a.s1, 0x80000000), s2 = a.s2, s3 = bit32.bxor(a.s3, 0x80000000) }
end

function Neon128.fabs2d(a: Q128): Q128
	return { s0 = a.s0, s1 = bit32.band(a.s1, 0x7FFFFFFF), s2 = a.s2, s3 = bit32.band(a.s3, 0x7FFFFFFF) }
end

function Neon128.fsqrt2d(a: Q128): Q128
	local l0: number, h0: number = Float754.sqrtF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.sqrtF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.frinta4s(a: Q128): Q128
	return { s0 = Float754.frintaF32Bits(a.s0), s1 = Float754.frintaF32Bits(a.s1), s2 = Float754.frintaF32Bits(a.s2), s3 = Float754.frintaF32Bits(a.s3) }
end

function Neon128.frintn2s(a: Q128): Q128
	return { s0 = Float754.frintnF32Bits(a.s0), s1 = Float754.frintnF32Bits(a.s1), s2 = 0, s3 = 0 }
end

function Neon128.frintn4s(a: Q128): Q128
	return { s0 = Float754.frintnF32Bits(a.s0), s1 = Float754.frintnF32Bits(a.s1), s2 = Float754.frintnF32Bits(a.s2), s3 = Float754.frintnF32Bits(a.s3) }
end

function Neon128.frintp4s(a: Q128): Q128
	return { s0 = Float754.frintpF32Bits(a.s0), s1 = Float754.frintpF32Bits(a.s1), s2 = Float754.frintpF32Bits(a.s2), s3 = Float754.frintpF32Bits(a.s3) }
end

function Neon128.frintz4s(a: Q128): Q128
	return { s0 = Float754.frintzF32Bits(a.s0), s1 = Float754.frintzF32Bits(a.s1), s2 = Float754.frintzF32Bits(a.s2), s3 = Float754.frintzF32Bits(a.s3) }
end

function Neon128.frinta2d(a: Q128): Q128
	local l0: number, h0: number = Float754.frintaF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.frintaF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.frintm2d(a: Q128): Q128
	local l0: number, h0: number = Float754.frintmF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.frintmF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.frintn2d(a: Q128): Q128
	local l0: number, h0: number = Float754.frintnF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.frintnF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.frintp2d(a: Q128): Q128
	local l0: number, h0: number = Float754.frintpF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.frintpF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.frintz2d(a: Q128): Q128
	local l0: number, h0: number = Float754.frintzF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.frintzF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fcmgt2d(a: Q128, b: Q128): Q128
	local m0: number = if Float754.aarch64FcmpGtF64(a.s0, a.s1, b.s0, b.s1) then 0xFFFFFFFF else 0
	local m1: number = if Float754.aarch64FcmpGtF64(a.s2, a.s3, b.s2, b.s3) then 0xFFFFFFFF else 0
	return { s0 = m0, s1 = m0, s2 = m1, s3 = m1 }
end

function Neon128.fcmgtZero2d(a: Q128): Q128
	local m0: number = if Float754.aarch64FcmpGtF64(a.s0, a.s1, 0, 0) then 0xFFFFFFFF else 0
	local m1: number = if Float754.aarch64FcmpGtF64(a.s2, a.s3, 0, 0) then 0xFFFFFFFF else 0
	return { s0 = m0, s1 = m0, s2 = m1, s3 = m1 }
end

function Neon128.fcmge2d(a: Q128, b: Q128): Q128
	local m0: number = if Float754.aarch64FcmpGeF64(a.s0, a.s1, b.s0, b.s1) then 0xFFFFFFFF else 0
	local m1: number = if Float754.aarch64FcmpGeF64(a.s2, a.s3, b.s2, b.s3) then 0xFFFFFFFF else 0
	return { s0 = m0, s1 = m0, s2 = m1, s3 = m1 }
end

function Neon128.fcmgeZero2d(a: Q128): Q128
	local m0: number = if Float754.aarch64FcmpGeF64(a.s0, a.s1, 0, 0) then 0xFFFFFFFF else 0
	local m1: number = if Float754.aarch64FcmpGeF64(a.s2, a.s3, 0, 0) then 0xFFFFFFFF else 0
	return { s0 = m0, s1 = m0, s2 = m1, s3 = m1 }
end

function Neon128.fcmeq2d(a: Q128, b: Q128): Q128
	local m0: number = if Float754.aarch64FcmpEqF64(a.s0, a.s1, b.s0, b.s1) then 0xFFFFFFFF else 0
	local m1: number = if Float754.aarch64FcmpEqF64(a.s2, a.s3, b.s2, b.s3) then 0xFFFFFFFF else 0
	return { s0 = m0, s1 = m0, s2 = m1, s3 = m1 }
end

function Neon128.fcmeqZero2d(a: Q128): Q128
	local m0: number = if Float754.aarch64FcmpEqF64(a.s0, a.s1, 0, 0) then 0xFFFFFFFF else 0
	local m1: number = if Float754.aarch64FcmpEqF64(a.s2, a.s3, 0, 0) then 0xFFFFFFFF else 0
	return { s0 = m0, s1 = m0, s2 = m1, s3 = m1 }
end

function Neon128.fcmltZero2d(a: Q128): Q128
	local m0: number = if Float754.aarch64FcmpMiF64(a.s0, a.s1, 0, 0) then 0xFFFFFFFF else 0
	local m1: number = if Float754.aarch64FcmpMiF64(a.s2, a.s3, 0, 0) then 0xFFFFFFFF else 0
	return { s0 = m0, s1 = m0, s2 = m1, s3 = m1 }
end

function Neon128.scvtf2d(a: Q128): Q128
	local l0: number, h0: number = Float754.scvtfF64FromI64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.scvtfF64FromI64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.ucvtf2d(a: Q128): Q128
	local l0: number, h0: number = Float754.ucvtfF64FromU64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.ucvtfF64FromU64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fcvtzs2d(a: Q128): Q128
	local l0: number, h0: number = Float754.fcvtzsI64FromF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.fcvtzsI64FromF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fcvtzu2d(a: Q128): Q128
	local l0: number, h0: number = Float754.fcvtzuU64FromF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.fcvtzuU64FromF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fcvtpu2s(a: Q128): Q128
	return { s0 = Float754.fcvtpuU32FromF32Bits(a.s0), s1 = Float754.fcvtpuU32FromF32Bits(a.s1), s2 = 0, s3 = 0 }
end

function Neon128.fcvtpu4s(a: Q128): Q128
	return {
		s0 = Float754.fcvtpuU32FromF32Bits(a.s0),
		s1 = Float754.fcvtpuU32FromF32Bits(a.s1),
		s2 = Float754.fcvtpuU32FromF32Bits(a.s2),
		s3 = Float754.fcvtpuU32FromF32Bits(a.s3),
	}
end

function Neon128.fcvtpu2d(a: Q128): Q128
	local l0: number, h0: number = Float754.fcvtpuU64FromF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.fcvtpuU64FromF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fcvtps2s(a: Q128): Q128
	return { s0 = Float754.fcvtpsI32FromF32Bits(a.s0), s1 = Float754.fcvtpsI32FromF32Bits(a.s1), s2 = 0, s3 = 0 }
end

function Neon128.fcvtps4s(a: Q128): Q128
	return {
		s0 = Float754.fcvtpsI32FromF32Bits(a.s0),
		s1 = Float754.fcvtpsI32FromF32Bits(a.s1),
		s2 = Float754.fcvtpsI32FromF32Bits(a.s2),
		s3 = Float754.fcvtpsI32FromF32Bits(a.s3),
	}
end

function Neon128.fcvtps2d(a: Q128): Q128
	local l0: number, h0: number = Float754.fcvtpsI64FromF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.fcvtpsI64FromF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fcvtas2s(a: Q128): Q128
	return { s0 = Float754.fcvtasI32FromF32Bits(a.s0), s1 = Float754.fcvtasI32FromF32Bits(a.s1), s2 = 0, s3 = 0 }
end

function Neon128.fcvtas4s(a: Q128): Q128
	return {
		s0 = Float754.fcvtasI32FromF32Bits(a.s0),
		s1 = Float754.fcvtasI32FromF32Bits(a.s1),
		s2 = Float754.fcvtasI32FromF32Bits(a.s2),
		s3 = Float754.fcvtasI32FromF32Bits(a.s3),
	}
end

function Neon128.fcvtas2d(a: Q128): Q128
	local l0: number, h0: number = Float754.fcvtasI64FromF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.fcvtasI64FromF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fcvtau2s(a: Q128): Q128
	return { s0 = Float754.fcvtauU32FromF32Bits(a.s0), s1 = Float754.fcvtauU32FromF32Bits(a.s1), s2 = 0, s3 = 0 }
end

function Neon128.fcvtau4s(a: Q128): Q128
	return {
		s0 = Float754.fcvtauU32FromF32Bits(a.s0),
		s1 = Float754.fcvtauU32FromF32Bits(a.s1),
		s2 = Float754.fcvtauU32FromF32Bits(a.s2),
		s3 = Float754.fcvtauU32FromF32Bits(a.s3),
	}
end

function Neon128.fcvtau2d(a: Q128): Q128
	local l0: number, h0: number = Float754.fcvtauU64FromF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.fcvtauU64FromF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fcvtms2s(a: Q128): Q128
	return { s0 = Float754.fcvtmsI32FromF32Bits(a.s0), s1 = Float754.fcvtmsI32FromF32Bits(a.s1), s2 = 0, s3 = 0 }
end

function Neon128.fcvtms4s(a: Q128): Q128
	return {
		s0 = Float754.fcvtmsI32FromF32Bits(a.s0),
		s1 = Float754.fcvtmsI32FromF32Bits(a.s1),
		s2 = Float754.fcvtmsI32FromF32Bits(a.s2),
		s3 = Float754.fcvtmsI32FromF32Bits(a.s3),
	}
end

function Neon128.fcvtms2d(a: Q128): Q128
	local l0: number, h0: number = Float754.fcvtmsI64FromF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.fcvtmsI64FromF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fcvtmu2s(a: Q128): Q128
	return { s0 = Float754.fcvtmuU32FromF32Bits(a.s0), s1 = Float754.fcvtmuU32FromF32Bits(a.s1), s2 = 0, s3 = 0 }
end

function Neon128.fcvtmu4s(a: Q128): Q128
	return {
		s0 = Float754.fcvtmuU32FromF32Bits(a.s0),
		s1 = Float754.fcvtmuU32FromF32Bits(a.s1),
		s2 = Float754.fcvtmuU32FromF32Bits(a.s2),
		s3 = Float754.fcvtmuU32FromF32Bits(a.s3),
	}
end

function Neon128.fcvtmu2d(a: Q128): Q128
	local l0: number, h0: number = Float754.fcvtmuU64FromF64Bits(a.s0, a.s1)
	local l1: number, h1: number = Float754.fcvtmuU64FromF64Bits(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

-- Helper to set byte or halfword lane inside Q128 (preserving all other bits, for `LD1/LD2/LD3/LD4 {v.b/h/s/d}[i]`)
function Neon128.setLaneB(q: Q128, lane: number, val: number): Q128
	local b: number = bit32.band(val, 0xFF)
	local s0: number, s1: number, s2: number, s3: number = q.s0, q.s1, q.s2, q.s3
	local bitPos: number = bit32.band(lane, 3) * 8
	if lane < 4 then s0 = bit32.replace(s0, b, bitPos, 8)
	elseif lane < 8 then s1 = bit32.replace(s1, b, bitPos, 8)
	elseif lane < 12 then s2 = bit32.replace(s2, b, bitPos, 8)
	else s3 = bit32.replace(s3, b, bitPos, 8)
	end
	return { s0 = s0, s1 = s1, s2 = s2, s3 = s3 }
end

function Neon128.setLaneH(q: Q128, lane: number, val: number): Q128
	local h: number = bit32.band(val, 0xFFFF)
	local s0: number, s1: number, s2: number, s3: number = q.s0, q.s1, q.s2, q.s3
	local bitPos: number = bit32.band(lane, 1) * 16
	if lane < 2 then s0 = bit32.replace(s0, h, bitPos, 16)
	elseif lane < 4 then s1 = bit32.replace(s1, h, bitPos, 16)
	elseif lane < 6 then s2 = bit32.replace(s2, h, bitPos, 16)
	else s3 = bit32.replace(s3, h, bitPos, 16)
	end
	return { s0 = s0, s1 = s1, s2 = s2, s3 = s3 }
end

function Neon128.setLaneD(q: Q128, lane: number, lo: number, hi: number): Q128
	if lane == 0 then
		return { s0 = bit32.band(lo, 0xFFFFFFFF), s1 = bit32.band(hi, 0xFFFFFFFF), s2 = q.s2, s3 = q.s3 }
	end
	return { s0 = q.s0, s1 = q.s1, s2 = bit32.band(lo, 0xFFFFFFFF), s3 = bit32.band(hi, 0xFFFFFFFF) }
end

function Neon128.not16b(a: Q128): Q128
	return {
		s0 = bit32.bnot(a.s0),
		s1 = bit32.bnot(a.s1),
		s2 = bit32.bnot(a.s2),
		s3 = bit32.bnot(a.s3),
	}
end

function Neon128.not8b(a: Q128): Q128
	return {
		s0 = bit32.bnot(a.s0),
		s1 = bit32.bnot(a.s1),
		s2 = 0,
		s3 = 0,
	}
end

-- ============================================================================
-- Session 21: Auto-Lifter v7 Pure ARM64/NEON ISA Tail Completion
-- (`ushr`, `sshr`, `ssra`, `saddw`/`saddw2`, `uaddw`/`uaddw2`, `umlal`/`umlal2`,
--  `sqxtn`/`sqxtn2`, `sqxtun`/`sqxtun2`, `uqsub`, `smax`/`smin`/`umax`/`umin`,
--  `umaxp`/`uminp`, `uminv`, `addp`, `abs`, `sabd`, `cmtst`, `cmle #0`, `facgt`,
--  `dup2dLane`, `fcvtzs`/`fcvtzu` fixed-point vector, `frintx`)
-- ============================================================================

local function getByteAt(a: Q128, idx: number): number
	local w: number = if idx < 4 then a.s0 elseif idx < 8 then a.s1 elseif idx < 12 then a.s2 else a.s3
	return bit32.extract(w, (idx % 4) * 8, 8)
end

local function getHalfAt(a: Q128, idx: number): number
	local w: number = if idx < 2 then a.s0 elseif idx < 4 then a.s1 elseif idx < 6 then a.s2 else a.s3
	return bit32.extract(w, (idx % 2) * 16, 16)
end

local function getWordAt(a: Q128, idx: number): number
	if idx == 0 then
		return a.s0
	elseif idx == 1 then
		return a.s1
	elseif idx == 2 then
		return a.s2
	end
	return a.s3
end

local function s8FromU8(b: number): number
	return if b >= 128 then b - 256 else b
end

local function s16FromU16(h: number): number
	return if h >= 32768 then h - 65536 else h
end

local function s32FromU32(w: number): number
	return if w >= 0x80000000 then w - 4294967296 else w
end

local function packBytes(b0: number, b1: number, b2: number, b3: number): number
	return bit32.bor(
		bit32.band(b0, 0xFF),
		bit32.lshift(bit32.band(b1, 0xFF), 8),
		bit32.lshift(bit32.band(b2, 0xFF), 16),
		bit32.lshift(bit32.band(b3, 0xFF), 24)
	)
end

local function packHalves(h0: number, h1: number): number
	return bit32.bor(bit32.band(h0, 0xFFFF), bit32.lshift(bit32.band(h1, 0xFFFF), 16))
end

-- ---- USHR / SSHR / SSRA (supports full ARMv8 shift range 1..lane_bits) ----

local function ushrWord8(w: number, sh: number): number
	if sh >= 8 then
		return 0
	end
	return packBytes(
		bit32.rshift(bit32.extract(w, 0, 8), sh),
		bit32.rshift(bit32.extract(w, 8, 8), sh),
		bit32.rshift(bit32.extract(w, 16, 8), sh),
		bit32.rshift(bit32.extract(w, 24, 8), sh)
	)
end

local function ushrWord16(w: number, sh: number): number
	if sh >= 16 then
		return 0
	end
	return packHalves(bit32.rshift(bit32.extract(w, 0, 16), sh), bit32.rshift(bit32.extract(w, 16, 16), sh))
end

local function ushrU32(w: number, sh: number): number
	if sh >= 32 then
		return 0
	end
	return bit32.rshift(w, sh)
end

local function sshrByte(b: number, sh: number): number
	local s: number = s8FromU8(b)
	if sh >= 8 then
		return if s < 0 then 0xFF else 0
	end
	return bit32.band(math.floor(s / (2 ^ sh)), 0xFF)
end

local function sshrHalf(h: number, sh: number): number
	local s: number = s16FromU16(h)
	if sh >= 16 then
		return if s < 0 then 0xFFFF else 0
	end
	return bit32.band(math.floor(s / (2 ^ sh)), 0xFFFF)
end

local function sshrU32(w: number, sh: number): number
	if sh >= 32 then
		return if w >= 0x80000000 then 0xFFFFFFFF else 0
	end
	return bit32.arshift(w, sh)
end

local function sshrWord8(w: number, sh: number): number
	return packBytes(
		sshrByte(bit32.extract(w, 0, 8), sh),
		sshrByte(bit32.extract(w, 8, 8), sh),
		sshrByte(bit32.extract(w, 16, 8), sh),
		sshrByte(bit32.extract(w, 24, 8), sh)
	)
end

local function sshrWord16(w: number, sh: number): number
	return packHalves(sshrHalf(bit32.extract(w, 0, 16), sh), sshrHalf(bit32.extract(w, 16, 16), sh))
end

function Neon128.ushr8b(a: Q128, sh: number): Q128
	return { s0 = ushrWord8(a.s0, sh), s1 = ushrWord8(a.s1, sh), s2 = 0, s3 = 0 }
end

function Neon128.ushr16b(a: Q128, sh: number): Q128
	return {
		s0 = ushrWord8(a.s0, sh),
		s1 = ushrWord8(a.s1, sh),
		s2 = ushrWord8(a.s2, sh),
		s3 = ushrWord8(a.s3, sh),
	}
end

function Neon128.ushr4h(a: Q128, sh: number): Q128
	return { s0 = ushrWord16(a.s0, sh), s1 = ushrWord16(a.s1, sh), s2 = 0, s3 = 0 }
end

function Neon128.ushr8h(a: Q128, sh: number): Q128
	return {
		s0 = ushrWord16(a.s0, sh),
		s1 = ushrWord16(a.s1, sh),
		s2 = ushrWord16(a.s2, sh),
		s3 = ushrWord16(a.s3, sh),
	}
end

function Neon128.ushr2s(a: Q128, sh: number): Q128
	return { s0 = ushrU32(a.s0, sh), s1 = ushrU32(a.s1, sh), s2 = 0, s3 = 0 }
end

function Neon128.ushr4s(a: Q128, sh: number): Q128
	return { s0 = ushrU32(a.s0, sh), s1 = ushrU32(a.s1, sh), s2 = ushrU32(a.s2, sh), s3 = ushrU32(a.s3, sh) }
end

function Neon128.ushr2d(a: Q128, sh: number): Q128
	if sh >= 64 then
		return { s0 = 0, s1 = 0, s2 = 0, s3 = 0 }
	end
	local lo0, hi0 = Int64.shr64(a.s0, a.s1, sh)
	local lo1, hi1 = Int64.shr64(a.s2, a.s3, sh)
	return { s0 = lo0, s1 = hi0, s2 = lo1, s3 = hi1 }
end

function Neon128.sshr8b(a: Q128, sh: number): Q128
	return { s0 = sshrWord8(a.s0, sh), s1 = sshrWord8(a.s1, sh), s2 = 0, s3 = 0 }
end

function Neon128.sshr16b(a: Q128, sh: number): Q128
	return {
		s0 = sshrWord8(a.s0, sh),
		s1 = sshrWord8(a.s1, sh),
		s2 = sshrWord8(a.s2, sh),
		s3 = sshrWord8(a.s3, sh),
	}
end

function Neon128.sshr4h(a: Q128, sh: number): Q128
	return { s0 = sshrWord16(a.s0, sh), s1 = sshrWord16(a.s1, sh), s2 = 0, s3 = 0 }
end

function Neon128.sshr8h(a: Q128, sh: number): Q128
	return {
		s0 = sshrWord16(a.s0, sh),
		s1 = sshrWord16(a.s1, sh),
		s2 = sshrWord16(a.s2, sh),
		s3 = sshrWord16(a.s3, sh),
	}
end

function Neon128.sshr2s(a: Q128, sh: number): Q128
	return { s0 = sshrU32(a.s0, sh), s1 = sshrU32(a.s1, sh), s2 = 0, s3 = 0 }
end

function Neon128.sshr4s(a: Q128, sh: number): Q128
	return { s0 = sshrU32(a.s0, sh), s1 = sshrU32(a.s1, sh), s2 = sshrU32(a.s2, sh), s3 = sshrU32(a.s3, sh) }
end

function Neon128.sshr2d(a: Q128, sh: number): Q128
	local lo0: number, hi0: number
	local lo1: number, hi1: number
	if sh >= 64 then
		if a.s1 >= 0x80000000 then
			lo0, hi0 = 0xFFFFFFFF, 0xFFFFFFFF
		else
			lo0, hi0 = 0, 0
		end
		if a.s3 >= 0x80000000 then
			lo1, hi1 = 0xFFFFFFFF, 0xFFFFFFFF
		else
			lo1, hi1 = 0, 0
		end
	else
		lo0, hi0 = Int64.sar64(a.s0, a.s1, sh)
		lo1, hi1 = Int64.sar64(a.s2, a.s3, sh)
	end
	return { s0 = lo0, s1 = hi0, s2 = lo1, s3 = hi1 }
end

function Neon128.ssra8b(acc: Q128, src: Q128, sh: number): Q128
	return Neon128.add8b(acc, Neon128.sshr8b(src, sh))
end

function Neon128.ssra16b(acc: Q128, src: Q128, sh: number): Q128
	return Neon128.add16b(acc, Neon128.sshr16b(src, sh))
end

function Neon128.ssra4h(acc: Q128, src: Q128, sh: number): Q128
	return Neon128.add4h(acc, Neon128.sshr4h(src, sh))
end

function Neon128.ssra8h(acc: Q128, src: Q128, sh: number): Q128
	return Neon128.add8h(acc, Neon128.sshr8h(src, sh))
end

function Neon128.ssra2s(acc: Q128, src: Q128, sh: number): Q128
	return Neon128.add2s(acc, Neon128.sshr2s(src, sh))
end

function Neon128.ssra4s(acc: Q128, src: Q128, sh: number): Q128
	return Neon128.add4s(acc, Neon128.sshr4s(src, sh))
end

function Neon128.ssra2d(acc: Q128, src: Q128, sh: number): Q128
	return Neon128.add2d(acc, Neon128.sshr2d(src, sh))
end

-- ---- SADDW / SADDW2 / UADDW / UADDW2 ----

function Neon128.saddw8h(a: Q128, b: Q128): Q128
	return Neon128.add8h(a, Neon128.sshll8h_8b(b, 0))
end

function Neon128.saddw2_8h(a: Q128, b: Q128): Q128
	return Neon128.add8h(a, Neon128.sshll2_8h_16b(b, 0))
end

function Neon128.saddw4s(a: Q128, b: Q128): Q128
	return Neon128.add4s(a, Neon128.sshll4s_4h(b, 0))
end

function Neon128.saddw2_4s(a: Q128, b: Q128): Q128
	return Neon128.add4s(a, Neon128.sshll2_4s_8h(b, 0))
end

function Neon128.saddw2d(a: Q128, b: Q128): Q128
	return Neon128.add2d(a, Neon128.sshll2d_2s(b, 0))
end

function Neon128.saddw2_2d(a: Q128, b: Q128): Q128
	return Neon128.add2d(a, Neon128.sshll2_2d_4s(b, 0))
end

function Neon128.uaddw8h(a: Q128, b: Q128): Q128
	return Neon128.add8h(a, Neon128.ushll8h_8b(b, 0))
end

function Neon128.uaddw2_8h(a: Q128, b: Q128): Q128
	return Neon128.add8h(a, Neon128.ushll2_8h_16b(b, 0))
end

function Neon128.uaddw4s(a: Q128, b: Q128): Q128
	return Neon128.add4s(a, Neon128.ushll4s_4h(b, 0))
end

function Neon128.uaddw2_4s(a: Q128, b: Q128): Q128
	return Neon128.add4s(a, Neon128.ushll2_4s_8h(b, 0))
end

function Neon128.uaddw2d(a: Q128, b: Q128): Q128
	return Neon128.add2d(a, Neon128.ushll2d_2s(b, 0))
end

function Neon128.uaddw2_2d(a: Q128, b: Q128): Q128
	return Neon128.add2d(a, Neon128.ushll2_2d_4s(b, 0))
end

-- ---- UMLAL / UMLAL2 ----

function Neon128.umlal8h(acc: Q128, a: Q128, b: Q128): Q128
	local h0: number = bit32.band(getHalfAt(acc, 0) + getByteAt(a, 0) * getByteAt(b, 0), 0xFFFF)
	local h1: number = bit32.band(getHalfAt(acc, 1) + getByteAt(a, 1) * getByteAt(b, 1), 0xFFFF)
	local h2: number = bit32.band(getHalfAt(acc, 2) + getByteAt(a, 2) * getByteAt(b, 2), 0xFFFF)
	local h3: number = bit32.band(getHalfAt(acc, 3) + getByteAt(a, 3) * getByteAt(b, 3), 0xFFFF)
	local h4: number = bit32.band(getHalfAt(acc, 4) + getByteAt(a, 4) * getByteAt(b, 4), 0xFFFF)
	local h5: number = bit32.band(getHalfAt(acc, 5) + getByteAt(a, 5) * getByteAt(b, 5), 0xFFFF)
	local h6: number = bit32.band(getHalfAt(acc, 6) + getByteAt(a, 6) * getByteAt(b, 6), 0xFFFF)
	local h7: number = bit32.band(getHalfAt(acc, 7) + getByteAt(a, 7) * getByteAt(b, 7), 0xFFFF)
	return { s0 = packHalves(h0, h1), s1 = packHalves(h2, h3), s2 = packHalves(h4, h5), s3 = packHalves(h6, h7) }
end

function Neon128.umlal2_8h(acc: Q128, a: Q128, b: Q128): Q128
	local h0: number = bit32.band(getHalfAt(acc, 0) + getByteAt(a, 8) * getByteAt(b, 8), 0xFFFF)
	local h1: number = bit32.band(getHalfAt(acc, 1) + getByteAt(a, 9) * getByteAt(b, 9), 0xFFFF)
	local h2: number = bit32.band(getHalfAt(acc, 2) + getByteAt(a, 10) * getByteAt(b, 10), 0xFFFF)
	local h3: number = bit32.band(getHalfAt(acc, 3) + getByteAt(a, 11) * getByteAt(b, 11), 0xFFFF)
	local h4: number = bit32.band(getHalfAt(acc, 4) + getByteAt(a, 12) * getByteAt(b, 12), 0xFFFF)
	local h5: number = bit32.band(getHalfAt(acc, 5) + getByteAt(a, 13) * getByteAt(b, 13), 0xFFFF)
	local h6: number = bit32.band(getHalfAt(acc, 6) + getByteAt(a, 14) * getByteAt(b, 14), 0xFFFF)
	local h7: number = bit32.band(getHalfAt(acc, 7) + getByteAt(a, 15) * getByteAt(b, 15), 0xFFFF)
	return { s0 = packHalves(h0, h1), s1 = packHalves(h2, h3), s2 = packHalves(h4, h5), s3 = packHalves(h6, h7) }
end

function Neon128.umlal4s(acc: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = (acc.s0 + getHalfAt(a, 0) * getHalfAt(b, 0)) % Int64.TWO32,
		s1 = (acc.s1 + getHalfAt(a, 1) * getHalfAt(b, 1)) % Int64.TWO32,
		s2 = (acc.s2 + getHalfAt(a, 2) * getHalfAt(b, 2)) % Int64.TWO32,
		s3 = (acc.s3 + getHalfAt(a, 3) * getHalfAt(b, 3)) % Int64.TWO32,
	}
end

function Neon128.umlal2_4s(acc: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = (acc.s0 + getHalfAt(a, 4) * getHalfAt(b, 4)) % Int64.TWO32,
		s1 = (acc.s1 + getHalfAt(a, 5) * getHalfAt(b, 5)) % Int64.TWO32,
		s2 = (acc.s2 + getHalfAt(a, 6) * getHalfAt(b, 6)) % Int64.TWO32,
		s3 = (acc.s3 + getHalfAt(a, 7) * getHalfAt(b, 7)) % Int64.TWO32,
	}
end

function Neon128.umlal2d(acc: Q128, a: Q128, b: Q128): Q128
	local p0Lo, p0Hi = Int64.umull32(a.s0, b.s0)
	local p1Lo, p1Hi = Int64.umull32(a.s1, b.s1)
	local r0Lo, r0Hi = Int64.add64(acc.s0, acc.s1, p0Lo, p0Hi)
	local r1Lo, r1Hi = Int64.add64(acc.s2, acc.s3, p1Lo, p1Hi)
	return { s0 = r0Lo, s1 = r0Hi, s2 = r1Lo, s3 = r1Hi }
end

function Neon128.umlal2_2d(acc: Q128, a: Q128, b: Q128): Q128
	local p0Lo, p0Hi = Int64.umull32(a.s2, b.s2)
	local p1Lo, p1Hi = Int64.umull32(a.s3, b.s3)
	local r0Lo, r0Hi = Int64.add64(acc.s0, acc.s1, p0Lo, p0Hi)
	local r1Lo, r1Hi = Int64.add64(acc.s2, acc.s3, p1Lo, p1Hi)
	return { s0 = r0Lo, s1 = r0Hi, s2 = r1Lo, s3 = r1Hi }
end

-- ---- SQXTN / SQXTN2 / SQXTUN / SQXTUN2 ----

local function satS8FromS16(h: number): number
	local s: number = s16FromU16(h)
	if s > 127 then
		return 127
	elseif s < -128 then
		return 0x80
	end
	return bit32.band(s, 0xFF)
end

local function satU8FromS16(h: number): number
	local s: number = s16FromU16(h)
	if s < 0 then
		return 0
	elseif s > 255 then
		return 255
	end
	return s
end

local function satS16FromS32(w: number): number
	local s: number = s32FromU32(w)
	if s > 32767 then
		return 32767
	elseif s < -32768 then
		return 0x8000
	end
	return bit32.band(s, 0xFFFF)
end

local function satU16FromS32(w: number): number
	local s: number = s32FromU32(w)
	if s < 0 then
		return 0
	elseif s > 65535 then
		return 65535
	end
	return s
end

local function satS32FromS64(lo: number, hi: number): number
	if hi >= 0x80000000 then
		-- Negative i64: valid i32 iff hi == 0xFFFFFFFF and lo >= 0x80000000
		if hi == 0xFFFFFFFF and lo >= 0x80000000 then
			return lo
		end
		return 0x80000000
	end
	-- Non-negative i64: valid i32 iff hi == 0 and lo <= 0x7FFFFFFF
	if hi == 0 and lo <= 0x7FFFFFFF then
		return lo
	end
	return 0x7FFFFFFF
end

local function satU32FromS64(lo: number, hi: number): number
	if hi >= 0x80000000 then
		return 0
	end
	if hi > 0 then
		return 0xFFFFFFFF
	end
	return lo
end

function Neon128.sqxtn8b_8h(a: Q128): Q128
	return {
		s0 = packBytes(
			satS8FromS16(getHalfAt(a, 0)),
			satS8FromS16(getHalfAt(a, 1)),
			satS8FromS16(getHalfAt(a, 2)),
			satS8FromS16(getHalfAt(a, 3))
		),
		s1 = packBytes(
			satS8FromS16(getHalfAt(a, 4)),
			satS8FromS16(getHalfAt(a, 5)),
			satS8FromS16(getHalfAt(a, 6)),
			satS8FromS16(getHalfAt(a, 7))
		),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.sqxtn2_16b_8h(dst: Q128, a: Q128): Q128
	local n: Q128 = Neon128.sqxtn8b_8h(a)
	return { s0 = dst.s0, s1 = dst.s1, s2 = n.s0, s3 = n.s1 }
end

function Neon128.sqxtn4h_4s(a: Q128): Q128
	return {
		s0 = packHalves(satS16FromS32(a.s0), satS16FromS32(a.s1)),
		s1 = packHalves(satS16FromS32(a.s2), satS16FromS32(a.s3)),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.sqxtn2_8h_4s(dst: Q128, a: Q128): Q128
	local n: Q128 = Neon128.sqxtn4h_4s(a)
	return { s0 = dst.s0, s1 = dst.s1, s2 = n.s0, s3 = n.s1 }
end

function Neon128.sqxtn2s_2d(a: Q128): Q128
	return { s0 = satS32FromS64(a.s0, a.s1), s1 = satS32FromS64(a.s2, a.s3), s2 = 0, s3 = 0 }
end

function Neon128.sqxtn2_4s_2d(dst: Q128, a: Q128): Q128
	return { s0 = dst.s0, s1 = dst.s1, s2 = satS32FromS64(a.s0, a.s1), s3 = satS32FromS64(a.s2, a.s3) }
end

function Neon128.sqxtun8b_8h(a: Q128): Q128
	return {
		s0 = packBytes(
			satU8FromS16(getHalfAt(a, 0)),
			satU8FromS16(getHalfAt(a, 1)),
			satU8FromS16(getHalfAt(a, 2)),
			satU8FromS16(getHalfAt(a, 3))
		),
		s1 = packBytes(
			satU8FromS16(getHalfAt(a, 4)),
			satU8FromS16(getHalfAt(a, 5)),
			satU8FromS16(getHalfAt(a, 6)),
			satU8FromS16(getHalfAt(a, 7))
		),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.sqxtun2_16b_8h(dst: Q128, a: Q128): Q128
	local n: Q128 = Neon128.sqxtun8b_8h(a)
	return { s0 = dst.s0, s1 = dst.s1, s2 = n.s0, s3 = n.s1 }
end

function Neon128.sqxtun4h_4s(a: Q128): Q128
	return {
		s0 = packHalves(satU16FromS32(a.s0), satU16FromS32(a.s1)),
		s1 = packHalves(satU16FromS32(a.s2), satU16FromS32(a.s3)),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.sqxtun2_8h_4s(dst: Q128, a: Q128): Q128
	local n: Q128 = Neon128.sqxtun4h_4s(a)
	return { s0 = dst.s0, s1 = dst.s1, s2 = n.s0, s3 = n.s1 }
end

function Neon128.sqxtun2s_2d(a: Q128): Q128
	return { s0 = satU32FromS64(a.s0, a.s1), s1 = satU32FromS64(a.s2, a.s3), s2 = 0, s3 = 0 }
end

function Neon128.sqxtun2_4s_2d(dst: Q128, a: Q128): Q128
	return { s0 = dst.s0, s1 = dst.s1, s2 = satU32FromS64(a.s0, a.s1), s3 = satU32FromS64(a.s2, a.s3) }
end

-- ---- UQSUB ----

local function uqsubWord8(wa: number, wb: number): number
	local b0: number = bit32.extract(wa, 0, 8) - bit32.extract(wb, 0, 8)
	local b1: number = bit32.extract(wa, 8, 8) - bit32.extract(wb, 8, 8)
	local b2: number = bit32.extract(wa, 16, 8) - bit32.extract(wb, 16, 8)
	local b3: number = bit32.extract(wa, 24, 8) - bit32.extract(wb, 24, 8)
	return packBytes(if b0 > 0 then b0 else 0, if b1 > 0 then b1 else 0, if b2 > 0 then b2 else 0, if b3 > 0 then b3 else 0)
end

local function uqsubWord16(wa: number, wb: number): number
	local h0: number = bit32.extract(wa, 0, 16) - bit32.extract(wb, 0, 16)
	local h1: number = bit32.extract(wa, 16, 16) - bit32.extract(wb, 16, 16)
	return packHalves(if h0 > 0 then h0 else 0, if h1 > 0 then h1 else 0)
end

local function uqsubU32(a: number, b: number): number
	return if a > b then (a - b) else 0
end

function Neon128.uqsub8b(a: Q128, b: Q128): Q128
	return { s0 = uqsubWord8(a.s0, b.s0), s1 = uqsubWord8(a.s1, b.s1), s2 = 0, s3 = 0 }
end

function Neon128.uqsub16b(a: Q128, b: Q128): Q128
	return {
		s0 = uqsubWord8(a.s0, b.s0),
		s1 = uqsubWord8(a.s1, b.s1),
		s2 = uqsubWord8(a.s2, b.s2),
		s3 = uqsubWord8(a.s3, b.s3),
	}
end

function Neon128.uqsub4h(a: Q128, b: Q128): Q128
	return { s0 = uqsubWord16(a.s0, b.s0), s1 = uqsubWord16(a.s1, b.s1), s2 = 0, s3 = 0 }
end

function Neon128.uqsub8h(a: Q128, b: Q128): Q128
	return {
		s0 = uqsubWord16(a.s0, b.s0),
		s1 = uqsubWord16(a.s1, b.s1),
		s2 = uqsubWord16(a.s2, b.s2),
		s3 = uqsubWord16(a.s3, b.s3),
	}
end

function Neon128.uqsub2s(a: Q128, b: Q128): Q128
	return { s0 = uqsubU32(a.s0, b.s0), s1 = uqsubU32(a.s1, b.s1), s2 = 0, s3 = 0 }
end

function Neon128.uqsub4s(a: Q128, b: Q128): Q128
	return {
		s0 = uqsubU32(a.s0, b.s0),
		s1 = uqsubU32(a.s1, b.s1),
		s2 = uqsubU32(a.s2, b.s2),
		s3 = uqsubU32(a.s3, b.s3),
	}
end

function Neon128.uqsub2d(a: Q128, b: Q128): Q128
	local lo0, hi0 = 0, 0
	if Int64.cmpu64(a.s0, a.s1, b.s0, b.s1) > 0 then
		lo0, hi0 = Int64.sub64(a.s0, a.s1, b.s0, b.s1)
	end
	local lo1, hi1 = 0, 0
	if Int64.cmpu64(a.s2, a.s3, b.s2, b.s3) > 0 then
		lo1, hi1 = Int64.sub64(a.s2, a.s3, b.s2, b.s3)
	end
	return { s0 = lo0, s1 = hi0, s2 = lo1, s3 = hi1 }
end

-- ---- SMAX / SMIN / UMAX / UMIN ----

local function cmpMM8(wa: number, wb: number, signed: boolean, isMax: boolean): number
	local out: { number } = { 0, 0, 0, 0 }
	for k = 0, 3 do
		local a: number = bit32.extract(wa, k * 8, 8)
		local b: number = bit32.extract(wb, k * 8, 8)
		local ka: number = if signed then s8FromU8(a) else a
		local kb: number = if signed then s8FromU8(b) else b
		local pickA: boolean = if isMax then (ka >= kb) else (ka <= kb)
		out[k + 1] = if pickA then a else b
	end
	return packBytes(out[1], out[2], out[3], out[4])
end

local function cmpMM16(wa: number, wb: number, signed: boolean, isMax: boolean): number
	local a0: number = bit32.extract(wa, 0, 16)
	local b0: number = bit32.extract(wb, 0, 16)
	local ka0: number = if signed then s16FromU16(a0) else a0
	local kb0: number = if signed then s16FromU16(b0) else b0
	local r0: number = if (if isMax then ka0 >= kb0 else ka0 <= kb0) then a0 else b0
	local a1: number = bit32.extract(wa, 16, 16)
	local b1: number = bit32.extract(wb, 16, 16)
	local ka1: number = if signed then s16FromU16(a1) else a1
	local kb1: number = if signed then s16FromU16(b1) else b1
	local r1: number = if (if isMax then ka1 >= kb1 else ka1 <= kb1) then a1 else b1
	return packHalves(r0, r1)
end

local function cmpMM32(a: number, b: number, signed: boolean, isMax: boolean): number
	local ka: number = if signed then s32FromU32(a) else a
	local kb: number = if signed then s32FromU32(b) else b
	if isMax then
		return if ka >= kb then a else b
	end
	return if ka <= kb then a else b
end

function Neon128.smax8b(a: Q128, b: Q128): Q128
	return { s0 = cmpMM8(a.s0, b.s0, true, true), s1 = cmpMM8(a.s1, b.s1, true, true), s2 = 0, s3 = 0 }
end

function Neon128.smax16b(a: Q128, b: Q128): Q128
	return {
		s0 = cmpMM8(a.s0, b.s0, true, true),
		s1 = cmpMM8(a.s1, b.s1, true, true),
		s2 = cmpMM8(a.s2, b.s2, true, true),
		s3 = cmpMM8(a.s3, b.s3, true, true),
	}
end

function Neon128.smax4h(a: Q128, b: Q128): Q128
	return { s0 = cmpMM16(a.s0, b.s0, true, true), s1 = cmpMM16(a.s1, b.s1, true, true), s2 = 0, s3 = 0 }
end

function Neon128.smax8h(a: Q128, b: Q128): Q128
	return {
		s0 = cmpMM16(a.s0, b.s0, true, true),
		s1 = cmpMM16(a.s1, b.s1, true, true),
		s2 = cmpMM16(a.s2, b.s2, true, true),
		s3 = cmpMM16(a.s3, b.s3, true, true),
	}
end

-- (Neon128.smax2s already defined above)
function Neon128.smax4s(a: Q128, b: Q128): Q128
	return {
		s0 = cmpMM32(a.s0, b.s0, true, true),
		s1 = cmpMM32(a.s1, b.s1, true, true),
		s2 = cmpMM32(a.s2, b.s2, true, true),
		s3 = cmpMM32(a.s3, b.s3, true, true),
	}
end

function Neon128.smin8b(a: Q128, b: Q128): Q128
	return { s0 = cmpMM8(a.s0, b.s0, true, false), s1 = cmpMM8(a.s1, b.s1, true, false), s2 = 0, s3 = 0 }
end

function Neon128.smin16b(a: Q128, b: Q128): Q128
	return {
		s0 = cmpMM8(a.s0, b.s0, true, false),
		s1 = cmpMM8(a.s1, b.s1, true, false),
		s2 = cmpMM8(a.s2, b.s2, true, false),
		s3 = cmpMM8(a.s3, b.s3, true, false),
	}
end

function Neon128.smin4h(a: Q128, b: Q128): Q128
	return { s0 = cmpMM16(a.s0, b.s0, true, false), s1 = cmpMM16(a.s1, b.s1, true, false), s2 = 0, s3 = 0 }
end

function Neon128.smin8h(a: Q128, b: Q128): Q128
	return {
		s0 = cmpMM16(a.s0, b.s0, true, false),
		s1 = cmpMM16(a.s1, b.s1, true, false),
		s2 = cmpMM16(a.s2, b.s2, true, false),
		s3 = cmpMM16(a.s3, b.s3, true, false),
	}
end

function Neon128.smin2s(a: Q128, b: Q128): Q128
	return { s0 = cmpMM32(a.s0, b.s0, true, false), s1 = cmpMM32(a.s1, b.s1, true, false), s2 = 0, s3 = 0 }
end

function Neon128.smin4s(a: Q128, b: Q128): Q128
	return {
		s0 = cmpMM32(a.s0, b.s0, true, false),
		s1 = cmpMM32(a.s1, b.s1, true, false),
		s2 = cmpMM32(a.s2, b.s2, true, false),
		s3 = cmpMM32(a.s3, b.s3, true, false),
	}
end

function Neon128.umax8b(a: Q128, b: Q128): Q128
	return { s0 = cmpMM8(a.s0, b.s0, false, true), s1 = cmpMM8(a.s1, b.s1, false, true), s2 = 0, s3 = 0 }
end

function Neon128.umax16b(a: Q128, b: Q128): Q128
	return {
		s0 = cmpMM8(a.s0, b.s0, false, true),
		s1 = cmpMM8(a.s1, b.s1, false, true),
		s2 = cmpMM8(a.s2, b.s2, false, true),
		s3 = cmpMM8(a.s3, b.s3, false, true),
	}
end

function Neon128.umax4h(a: Q128, b: Q128): Q128
	return { s0 = cmpMM16(a.s0, b.s0, false, true), s1 = cmpMM16(a.s1, b.s1, false, true), s2 = 0, s3 = 0 }
end

function Neon128.umax8h(a: Q128, b: Q128): Q128
	return {
		s0 = cmpMM16(a.s0, b.s0, false, true),
		s1 = cmpMM16(a.s1, b.s1, false, true),
		s2 = cmpMM16(a.s2, b.s2, false, true),
		s3 = cmpMM16(a.s3, b.s3, false, true),
	}
end

function Neon128.umax2s(a: Q128, b: Q128): Q128
	return { s0 = cmpMM32(a.s0, b.s0, false, true), s1 = cmpMM32(a.s1, b.s1, false, true), s2 = 0, s3 = 0 }
end

function Neon128.umax4s(a: Q128, b: Q128): Q128
	return {
		s0 = cmpMM32(a.s0, b.s0, false, true),
		s1 = cmpMM32(a.s1, b.s1, false, true),
		s2 = cmpMM32(a.s2, b.s2, false, true),
		s3 = cmpMM32(a.s3, b.s3, false, true),
	}
end

function Neon128.umin8b(a: Q128, b: Q128): Q128
	return { s0 = cmpMM8(a.s0, b.s0, false, false), s1 = cmpMM8(a.s1, b.s1, false, false), s2 = 0, s3 = 0 }
end

function Neon128.umin16b(a: Q128, b: Q128): Q128
	return {
		s0 = cmpMM8(a.s0, b.s0, false, false),
		s1 = cmpMM8(a.s1, b.s1, false, false),
		s2 = cmpMM8(a.s2, b.s2, false, false),
		s3 = cmpMM8(a.s3, b.s3, false, false),
	}
end

function Neon128.umin4h(a: Q128, b: Q128): Q128
	return { s0 = cmpMM16(a.s0, b.s0, false, false), s1 = cmpMM16(a.s1, b.s1, false, false), s2 = 0, s3 = 0 }
end

function Neon128.umin8h(a: Q128, b: Q128): Q128
	return {
		s0 = cmpMM16(a.s0, b.s0, false, false),
		s1 = cmpMM16(a.s1, b.s1, false, false),
		s2 = cmpMM16(a.s2, b.s2, false, false),
		s3 = cmpMM16(a.s3, b.s3, false, false),
	}
end

function Neon128.umin2s(a: Q128, b: Q128): Q128
	return { s0 = cmpMM32(a.s0, b.s0, false, false), s1 = cmpMM32(a.s1, b.s1, false, false), s2 = 0, s3 = 0 }
end

function Neon128.umin4s(a: Q128, b: Q128): Q128
	return {
		s0 = cmpMM32(a.s0, b.s0, false, false),
		s1 = cmpMM32(a.s1, b.s1, false, false),
		s2 = cmpMM32(a.s2, b.s2, false, false),
		s3 = cmpMM32(a.s3, b.s3, false, false),
	}
end

-- ---- UMAXP / UMINP / UMINV ----

local function pairU8(a: Q128, b: Q128, nBytes: number, isMax: boolean): Q128
	local half: number = nBytes // 2
	local out: { number } = table.create(16, 0)
	for i = 0, half - 1 do
		local x: number = getByteAt(a, 2 * i)
		local y: number = getByteAt(a, 2 * i + 1)
		out[i + 1] = if (if isMax then x >= y else x <= y) then x else y
		local u: number = getByteAt(b, 2 * i)
		local v: number = getByteAt(b, 2 * i + 1)
		out[half + i + 1] = if (if isMax then u >= v else u <= v) then u else v
	end
	return {
		s0 = packBytes(out[1], out[2], out[3], out[4]),
		s1 = packBytes(out[5], out[6], out[7], out[8]),
		s2 = if nBytes == 16 then packBytes(out[9], out[10], out[11], out[12]) else 0,
		s3 = if nBytes == 16 then packBytes(out[13], out[14], out[15], out[16]) else 0,
	}
end

local function pairU16(a: Q128, b: Q128, nHalves: number, isMax: boolean): Q128
	local half: number = nHalves // 2
	local out: { number } = table.create(8, 0)
	for i = 0, half - 1 do
		local x: number = getHalfAt(a, 2 * i)
		local y: number = getHalfAt(a, 2 * i + 1)
		out[i + 1] = if (if isMax then x >= y else x <= y) then x else y
		local u: number = getHalfAt(b, 2 * i)
		local v: number = getHalfAt(b, 2 * i + 1)
		out[half + i + 1] = if (if isMax then u >= v else u <= v) then u else v
	end
	return {
		s0 = packHalves(out[1], out[2]),
		s1 = packHalves(out[3], out[4]),
		s2 = if nHalves == 8 then packHalves(out[5], out[6]) else 0,
		s3 = if nHalves == 8 then packHalves(out[7], out[8]) else 0,
	}
end

function Neon128.umaxp8b(a: Q128, b: Q128): Q128 return pairU8(a, b, 8, true) end
function Neon128.umaxp16b(a: Q128, b: Q128): Q128 return pairU8(a, b, 16, true) end
function Neon128.umaxp4h(a: Q128, b: Q128): Q128 return pairU16(a, b, 4, true) end
function Neon128.umaxp8h(a: Q128, b: Q128): Q128 return pairU16(a, b, 8, true) end
function Neon128.umaxp2s(a: Q128, b: Q128): Q128
	return { s0 = if a.s0 >= a.s1 then a.s0 else a.s1, s1 = if b.s0 >= b.s1 then b.s0 else b.s1, s2 = 0, s3 = 0 }
end
function Neon128.umaxp4s(a: Q128, b: Q128): Q128
	return {
		s0 = if a.s0 >= a.s1 then a.s0 else a.s1,
		s1 = if a.s2 >= a.s3 then a.s2 else a.s3,
		s2 = if b.s0 >= b.s1 then b.s0 else b.s1,
		s3 = if b.s2 >= b.s3 then b.s2 else b.s3,
	}
end

function Neon128.uminp8b(a: Q128, b: Q128): Q128 return pairU8(a, b, 8, false) end
function Neon128.uminp16b(a: Q128, b: Q128): Q128 return pairU8(a, b, 16, false) end
function Neon128.uminp4h(a: Q128, b: Q128): Q128 return pairU16(a, b, 4, false) end
function Neon128.uminp8h(a: Q128, b: Q128): Q128 return pairU16(a, b, 8, false) end
function Neon128.uminp2s(a: Q128, b: Q128): Q128
	return { s0 = if a.s0 <= a.s1 then a.s0 else a.s1, s1 = if b.s0 <= b.s1 then b.s0 else b.s1, s2 = 0, s3 = 0 }
end
function Neon128.uminp4s(a: Q128, b: Q128): Q128
	return {
		s0 = if a.s0 <= a.s1 then a.s0 else a.s1,
		s1 = if a.s2 <= a.s3 then a.s2 else a.s3,
		s2 = if b.s0 <= b.s1 then b.s0 else b.s1,
		s3 = if b.s2 <= b.s3 then b.s2 else b.s3,
	}
end

function Neon128.uminv8b(a: Q128): Q128
	local m: number = 0xFF
	for i = 0, 7 do
		local v: number = getByteAt(a, i)
		if v < m then m = v end
	end
	return { s0 = m, s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.uminv16b(a: Q128): Q128
	local m: number = 0xFF
	for i = 0, 15 do
		local v: number = getByteAt(a, i)
		if v < m then m = v end
	end
	return { s0 = m, s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.uminv4h(a: Q128): Q128
	local m: number = 0xFFFF
	for i = 0, 3 do
		local v: number = getHalfAt(a, i)
		if v < m then m = v end
	end
	return { s0 = m, s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.uminv8h(a: Q128): Q128
	local m: number = 0xFFFF
	for i = 0, 7 do
		local v: number = getHalfAt(a, i)
		if v < m then m = v end
	end
	return { s0 = m, s1 = 0, s2 = 0, s3 = 0 }
end

function Neon128.uminv4sQ(a: Q128): Q128
	local m: number = a.s0
	if a.s1 < m then m = a.s1 end
	if a.s2 < m then m = a.s2 end
	if a.s3 < m then m = a.s3 end
	return { s0 = m, s1 = 0, s2 = 0, s3 = 0 }
end

-- ---- ADDP (vector + scalar d, v.2d) ----

local function addpBytes(a: Q128, b: Q128, nBytes: number): Q128
	local half: number = nBytes // 2
	local out: { number } = table.create(16, 0)
	for i = 0, half - 1 do
		out[i + 1] = bit32.band(getByteAt(a, 2 * i) + getByteAt(a, 2 * i + 1), 0xFF)
		out[half + i + 1] = bit32.band(getByteAt(b, 2 * i) + getByteAt(b, 2 * i + 1), 0xFF)
	end
	return {
		s0 = packBytes(out[1], out[2], out[3], out[4]),
		s1 = packBytes(out[5], out[6], out[7], out[8]),
		s2 = if nBytes == 16 then packBytes(out[9], out[10], out[11], out[12]) else 0,
		s3 = if nBytes == 16 then packBytes(out[13], out[14], out[15], out[16]) else 0,
	}
end

local function addpHalves(a: Q128, b: Q128, nHalves: number): Q128
	local half: number = nHalves // 2
	local out: { number } = table.create(8, 0)
	for i = 0, half - 1 do
		out[i + 1] = bit32.band(getHalfAt(a, 2 * i) + getHalfAt(a, 2 * i + 1), 0xFFFF)
		out[half + i + 1] = bit32.band(getHalfAt(b, 2 * i) + getHalfAt(b, 2 * i + 1), 0xFFFF)
	end
	return {
		s0 = packHalves(out[1], out[2]),
		s1 = packHalves(out[3], out[4]),
		s2 = if nHalves == 8 then packHalves(out[5], out[6]) else 0,
		s3 = if nHalves == 8 then packHalves(out[7], out[8]) else 0,
	}
end

function Neon128.addp8b(a: Q128, b: Q128): Q128 return addpBytes(a, b, 8) end
function Neon128.addp16b(a: Q128, b: Q128): Q128 return addpBytes(a, b, 16) end
function Neon128.addp4h(a: Q128, b: Q128): Q128 return addpHalves(a, b, 4) end
function Neon128.addp8h(a: Q128, b: Q128): Q128 return addpHalves(a, b, 8) end
function Neon128.addp2s(a: Q128, b: Q128): Q128
	return { s0 = (a.s0 + a.s1) % Int64.TWO32, s1 = (b.s0 + b.s1) % Int64.TWO32, s2 = 0, s3 = 0 }
end
function Neon128.addp4s(a: Q128, b: Q128): Q128
	return {
		s0 = (a.s0 + a.s1) % Int64.TWO32,
		s1 = (a.s2 + a.s3) % Int64.TWO32,
		s2 = (b.s0 + b.s1) % Int64.TWO32,
		s3 = (b.s2 + b.s3) % Int64.TWO32,
	}
end
function Neon128.addp2d(a: Q128, b: Q128): Q128
	local lo0, hi0 = Int64.add64(a.s0, a.s1, a.s2, a.s3)
	local lo1, hi1 = Int64.add64(b.s0, b.s1, b.s2, b.s3)
	return { s0 = lo0, s1 = hi0, s2 = lo1, s3 = hi1 }
end
function Neon128.addpScalar2d(a: Q128): (number, number)
	return Int64.add64(a.s0, a.s1, a.s2, a.s3)
end

-- ---- ABS (two's-complement modular abs: abs(INT_MIN) == INT_MIN) ----

local function absWord8(w: number): number
	local b0: number = s8FromU8(bit32.extract(w, 0, 8))
	local b1: number = s8FromU8(bit32.extract(w, 8, 8))
	local b2: number = s8FromU8(bit32.extract(w, 16, 8))
	local b3: number = s8FromU8(bit32.extract(w, 24, 8))
	return packBytes(
		bit32.band(if b0 < 0 then -b0 else b0, 0xFF),
		bit32.band(if b1 < 0 then -b1 else b1, 0xFF),
		bit32.band(if b2 < 0 then -b2 else b2, 0xFF),
		bit32.band(if b3 < 0 then -b3 else b3, 0xFF)
	)
end

local function absWord16(w: number): number
	local h0: number = s16FromU16(bit32.extract(w, 0, 16))
	local h1: number = s16FromU16(bit32.extract(w, 16, 16))
	return packHalves(bit32.band(if h0 < 0 then -h0 else h0, 0xFFFF), bit32.band(if h1 < 0 then -h1 else h1, 0xFFFF))
end

local function absU32(w: number): number
	if w >= 0x80000000 then
		return bit32.band(0x100000000 - w, 0xFFFFFFFF)
	end
	return w
end

function Neon128.abs8b(a: Q128): Q128 return { s0 = absWord8(a.s0), s1 = absWord8(a.s1), s2 = 0, s3 = 0 } end
function Neon128.abs16b(a: Q128): Q128
	return { s0 = absWord8(a.s0), s1 = absWord8(a.s1), s2 = absWord8(a.s2), s3 = absWord8(a.s3) }
end
function Neon128.abs4h(a: Q128): Q128 return { s0 = absWord16(a.s0), s1 = absWord16(a.s1), s2 = 0, s3 = 0 } end
function Neon128.abs8h(a: Q128): Q128
	return { s0 = absWord16(a.s0), s1 = absWord16(a.s1), s2 = absWord16(a.s2), s3 = absWord16(a.s3) }
end
function Neon128.abs2s(a: Q128): Q128 return { s0 = absU32(a.s0), s1 = absU32(a.s1), s2 = 0, s3 = 0 } end
function Neon128.abs4s(a: Q128): Q128
	return { s0 = absU32(a.s0), s1 = absU32(a.s1), s2 = absU32(a.s2), s3 = absU32(a.s3) }
end
function Neon128.abs2d(a: Q128): Q128
	local lo0, hi0 = a.s0, a.s1
	if hi0 >= 0x80000000 then lo0, hi0 = Int64.neg64(lo0, hi0) end
	local lo1, hi1 = a.s2, a.s3
	if hi1 >= 0x80000000 then lo1, hi1 = Int64.neg64(lo1, hi1) end
	return { s0 = lo0, s1 = hi0, s2 = lo1, s3 = hi1 }
end

-- ---- SABD (Signed Absolute Difference |signed(a) - signed(b)|) ----

local function sabdWord8(wa: number, wb: number): number
	local d0: number = math.abs(s8FromU8(bit32.extract(wa, 0, 8)) - s8FromU8(bit32.extract(wb, 0, 8)))
	local d1: number = math.abs(s8FromU8(bit32.extract(wa, 8, 8)) - s8FromU8(bit32.extract(wb, 8, 8)))
	local d2: number = math.abs(s8FromU8(bit32.extract(wa, 16, 8)) - s8FromU8(bit32.extract(wb, 16, 8)))
	local d3: number = math.abs(s8FromU8(bit32.extract(wa, 24, 8)) - s8FromU8(bit32.extract(wb, 24, 8)))
	return packBytes(d0, d1, d2, d3)
end

local function sabdWord16(wa: number, wb: number): number
	local d0: number = math.abs(s16FromU16(bit32.extract(wa, 0, 16)) - s16FromU16(bit32.extract(wb, 0, 16)))
	local d1: number = math.abs(s16FromU16(bit32.extract(wa, 16, 16)) - s16FromU16(bit32.extract(wb, 16, 16)))
	return packHalves(d0, d1)
end

local function sabdU32(a: number, b: number): number
	return math.abs(s32FromU32(a) - s32FromU32(b))
end

function Neon128.sabd8b(a: Q128, b: Q128): Q128 return { s0 = sabdWord8(a.s0, b.s0), s1 = sabdWord8(a.s1, b.s1), s2 = 0, s3 = 0 } end
function Neon128.sabd16b(a: Q128, b: Q128): Q128
	return { s0 = sabdWord8(a.s0, b.s0), s1 = sabdWord8(a.s1, b.s1), s2 = sabdWord8(a.s2, b.s2), s3 = sabdWord8(a.s3, b.s3) }
end
function Neon128.sabd4h(a: Q128, b: Q128): Q128 return { s0 = sabdWord16(a.s0, b.s0), s1 = sabdWord16(a.s1, b.s1), s2 = 0, s3 = 0 } end
function Neon128.sabd8h(a: Q128, b: Q128): Q128
	return { s0 = sabdWord16(a.s0, b.s0), s1 = sabdWord16(a.s1, b.s1), s2 = sabdWord16(a.s2, b.s2), s3 = sabdWord16(a.s3, b.s3) }
end
function Neon128.sabd2s(a: Q128, b: Q128): Q128 return { s0 = sabdU32(a.s0, b.s0), s1 = sabdU32(a.s1, b.s1), s2 = 0, s3 = 0 } end
function Neon128.sabd4s(a: Q128, b: Q128): Q128
	return { s0 = sabdU32(a.s0, b.s0), s1 = sabdU32(a.s1, b.s1), s2 = sabdU32(a.s2, b.s2), s3 = sabdU32(a.s3, b.s3) }
end

-- ---- CMTST / CMLE #0 / FACGT ----

local function cmtstWord8(wa: number, wb: number): number
	local m: number = bit32.band(wa, wb)
	return packBytes(
		if bit32.extract(m, 0, 8) ~= 0 then 0xFF else 0,
		if bit32.extract(m, 8, 8) ~= 0 then 0xFF else 0,
		if bit32.extract(m, 16, 8) ~= 0 then 0xFF else 0,
		if bit32.extract(m, 24, 8) ~= 0 then 0xFF else 0
	)
end

local function cmtstWord16(wa: number, wb: number): number
	local m: number = bit32.band(wa, wb)
	return packHalves(if bit32.extract(m, 0, 16) ~= 0 then 0xFFFF else 0, if bit32.extract(m, 16, 16) ~= 0 then 0xFFFF else 0)
end

function Neon128.cmtst8b(a: Q128, b: Q128): Q128 return { s0 = cmtstWord8(a.s0, b.s0), s1 = cmtstWord8(a.s1, b.s1), s2 = 0, s3 = 0 } end
function Neon128.cmtst16b(a: Q128, b: Q128): Q128
	return { s0 = cmtstWord8(a.s0, b.s0), s1 = cmtstWord8(a.s1, b.s1), s2 = cmtstWord8(a.s2, b.s2), s3 = cmtstWord8(a.s3, b.s3) }
end
function Neon128.cmtst4h(a: Q128, b: Q128): Q128 return { s0 = cmtstWord16(a.s0, b.s0), s1 = cmtstWord16(a.s1, b.s1), s2 = 0, s3 = 0 } end
function Neon128.cmtst8h(a: Q128, b: Q128): Q128
	return { s0 = cmtstWord16(a.s0, b.s0), s1 = cmtstWord16(a.s1, b.s1), s2 = cmtstWord16(a.s2, b.s2), s3 = cmtstWord16(a.s3, b.s3) }
end
function Neon128.cmtst2s(a: Q128, b: Q128): Q128
	return { s0 = if bit32.band(a.s0, b.s0) ~= 0 then 0xFFFFFFFF else 0, s1 = if bit32.band(a.s1, b.s1) ~= 0 then 0xFFFFFFFF else 0, s2 = 0, s3 = 0 }
end
function Neon128.cmtst4s(a: Q128, b: Q128): Q128
	return {
		s0 = if bit32.band(a.s0, b.s0) ~= 0 then 0xFFFFFFFF else 0,
		s1 = if bit32.band(a.s1, b.s1) ~= 0 then 0xFFFFFFFF else 0,
		s2 = if bit32.band(a.s2, b.s2) ~= 0 then 0xFFFFFFFF else 0,
		s3 = if bit32.band(a.s3, b.s3) ~= 0 then 0xFFFFFFFF else 0,
	}
end
function Neon128.cmtst2d(a: Q128, b: Q128): Q128
	local m0: number = if (bit32.band(a.s0, b.s0) ~= 0 or bit32.band(a.s1, b.s1) ~= 0) then 0xFFFFFFFF else 0
	local m1: number = if (bit32.band(a.s2, b.s2) ~= 0 or bit32.band(a.s3, b.s3) ~= 0) then 0xFFFFFFFF else 0
	return { s0 = m0, s1 = m0, s2 = m1, s3 = m1 }
end

local function cmleZeroWord8(w: number): number
	return packBytes(
		if s8FromU8(bit32.extract(w, 0, 8)) <= 0 then 0xFF else 0,
		if s8FromU8(bit32.extract(w, 8, 8)) <= 0 then 0xFF else 0,
		if s8FromU8(bit32.extract(w, 16, 8)) <= 0 then 0xFF else 0,
		if s8FromU8(bit32.extract(w, 24, 8)) <= 0 then 0xFF else 0
	)
end

local function cmleZeroWord16(w: number): number
	return packHalves(
		if s16FromU16(bit32.extract(w, 0, 16)) <= 0 then 0xFFFF else 0,
		if s16FromU16(bit32.extract(w, 16, 16)) <= 0 then 0xFFFF else 0
	)
end

function Neon128.cmleZero8b(a: Q128): Q128 return { s0 = cmleZeroWord8(a.s0), s1 = cmleZeroWord8(a.s1), s2 = 0, s3 = 0 } end
function Neon128.cmleZero16b(a: Q128): Q128
	return { s0 = cmleZeroWord8(a.s0), s1 = cmleZeroWord8(a.s1), s2 = cmleZeroWord8(a.s2), s3 = cmleZeroWord8(a.s3) }
end
function Neon128.cmleZero4h(a: Q128): Q128 return { s0 = cmleZeroWord16(a.s0), s1 = cmleZeroWord16(a.s1), s2 = 0, s3 = 0 } end
function Neon128.cmleZero8h(a: Q128): Q128
	return { s0 = cmleZeroWord16(a.s0), s1 = cmleZeroWord16(a.s1), s2 = cmleZeroWord16(a.s2), s3 = cmleZeroWord16(a.s3) }
end
function Neon128.cmleZero2s(a: Q128): Q128
	return { s0 = if s32FromU32(a.s0) <= 0 then 0xFFFFFFFF else 0, s1 = if s32FromU32(a.s1) <= 0 then 0xFFFFFFFF else 0, s2 = 0, s3 = 0 }
end
function Neon128.cmleZero4s(a: Q128): Q128
	return {
		s0 = if s32FromU32(a.s0) <= 0 then 0xFFFFFFFF else 0,
		s1 = if s32FromU32(a.s1) <= 0 then 0xFFFFFFFF else 0,
		s2 = if s32FromU32(a.s2) <= 0 then 0xFFFFFFFF else 0,
		s3 = if s32FromU32(a.s3) <= 0 then 0xFFFFFFFF else 0,
	}
end
function Neon128.cmleZero2d(a: Q128): Q128
	local m0: number = if (a.s1 >= 0x80000000 or (a.s0 == 0 and a.s1 == 0)) then 0xFFFFFFFF else 0
	local m1: number = if (a.s3 >= 0x80000000 or (a.s2 == 0 and a.s3 == 0)) then 0xFFFFFFFF else 0
	return { s0 = m0, s1 = m0, s2 = m1, s3 = m1 }
end

function Neon128.facgt2s(a: Q128, b: Q128): Q128
	return {
		s0 = if Float754.facgtF32Bits(a.s0, b.s0) then 0xFFFFFFFF else 0,
		s1 = if Float754.facgtF32Bits(a.s1, b.s1) then 0xFFFFFFFF else 0,
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.facgt4s(a: Q128, b: Q128): Q128
	return {
		s0 = if Float754.facgtF32Bits(a.s0, b.s0) then 0xFFFFFFFF else 0,
		s1 = if Float754.facgtF32Bits(a.s1, b.s1) then 0xFFFFFFFF else 0,
		s2 = if Float754.facgtF32Bits(a.s2, b.s2) then 0xFFFFFFFF else 0,
		s3 = if Float754.facgtF32Bits(a.s3, b.s3) then 0xFFFFFFFF else 0,
	}
end

function Neon128.facgt2d(a: Q128, b: Q128): Q128
	local m0: number = if Float754.facgtF64Bits(a.s0, a.s1, b.s0, b.s1) then 0xFFFFFFFF else 0
	local m1: number = if Float754.facgtF64Bits(a.s2, a.s3, b.s2, b.s3) then 0xFFFFFFFF else 0
	return { s0 = m0, s1 = m0, s2 = m1, s3 = m1 }
end

-- ---- DUP v.2d, v.d[lane] / Fixed-point vector FCVTZS/FCVTZU / FRINTX / FADDP d,v.2d ----

function Neon128.dup2dLane(a: Q128, lane: number): Q128
	if lane == 0 then
		return { s0 = a.s0, s1 = a.s1, s2 = a.s0, s3 = a.s1 }
	end
	return { s0 = a.s2, s1 = a.s3, s2 = a.s2, s3 = a.s3 }
end

function Neon128.fcvtzsFixed2s(a: Q128, fbits: number): Q128
	return {
		s0 = Float754.fcvtzsI32FromF32FixedBits(a.s0, fbits),
		s1 = Float754.fcvtzsI32FromF32FixedBits(a.s1, fbits),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fcvtzsFixed4s(a: Q128, fbits: number): Q128
	return {
		s0 = Float754.fcvtzsI32FromF32FixedBits(a.s0, fbits),
		s1 = Float754.fcvtzsI32FromF32FixedBits(a.s1, fbits),
		s2 = Float754.fcvtzsI32FromF32FixedBits(a.s2, fbits),
		s3 = Float754.fcvtzsI32FromF32FixedBits(a.s3, fbits),
	}
end

function Neon128.fcvtzsFixed2d(a: Q128, fbits: number): Q128
	local lo0, hi0 = Float754.fcvtzsI64FromF64FixedBits(a.s0, a.s1, fbits)
	local lo1, hi1 = Float754.fcvtzsI64FromF64FixedBits(a.s2, a.s3, fbits)
	return { s0 = lo0, s1 = hi0, s2 = lo1, s3 = hi1 }
end

function Neon128.fcvtzuFixed2s(a: Q128, fbits: number): Q128
	return {
		s0 = Float754.fcvtzuU32FromF32FixedBits(a.s0, fbits),
		s1 = Float754.fcvtzuU32FromF32FixedBits(a.s1, fbits),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fcvtzuFixed4s(a: Q128, fbits: number): Q128
	return {
		s0 = Float754.fcvtzuU32FromF32FixedBits(a.s0, fbits),
		s1 = Float754.fcvtzuU32FromF32FixedBits(a.s1, fbits),
		s2 = Float754.fcvtzuU32FromF32FixedBits(a.s2, fbits),
		s3 = Float754.fcvtzuU32FromF32FixedBits(a.s3, fbits),
	}
end

function Neon128.fcvtzuFixed2d(a: Q128, fbits: number): Q128
	local lo0, hi0 = Float754.fcvtzuU64FromF64FixedBits(a.s0, a.s1, fbits)
	local lo1, hi1 = Float754.fcvtzuU64FromF64FixedBits(a.s2, a.s3, fbits)
	return { s0 = lo0, s1 = hi0, s2 = lo1, s3 = hi1 }
end

function Neon128.frintx2s(a: Q128): Q128
	return { s0 = Float754.frintxF32Bits(a.s0), s1 = Float754.frintxF32Bits(a.s1), s2 = 0, s3 = 0 }
end

function Neon128.frintx4s(a: Q128): Q128
	return {
		s0 = Float754.frintxF32Bits(a.s0),
		s1 = Float754.frintxF32Bits(a.s1),
		s2 = Float754.frintxF32Bits(a.s2),
		s3 = Float754.frintxF32Bits(a.s3),
	}
end

function Neon128.frintx2d(a: Q128): Q128
	local lo0, hi0 = Float754.frintxF64Bits(a.s0, a.s1)
	local lo1, hi1 = Float754.frintxF64Bits(a.s2, a.s3)
	return { s0 = lo0, s1 = hi0, s2 = lo1, s3 = hi1 }
end

function Neon128.faddpScalar2d(a: Q128): (number, number)
	return Float754.addF64Bits(a.s0, a.s1, a.s2, a.s3)
end

-- ---- Session 21 Secondary Pure ISA Tail (`FCMLE #0.0`, `SHLL`/`SHLL2`, `UHADD`, `SMULL`/`SMULL2`/`UMULL`/`UMULL2`, `FMLA`/`FMLS 2D`, `NEG` vec/scalar, `ORN` vec) ----

function Neon128.fcmleZero2s(a: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpGeF32(0, a.s0) then 0xFFFFFFFF else 0,
		s1 = if Float754.aarch64FcmpGeF32(0, a.s1) then 0xFFFFFFFF else 0,
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.fcmleZero4s(a: Q128): Q128
	return {
		s0 = if Float754.aarch64FcmpGeF32(0, a.s0) then 0xFFFFFFFF else 0,
		s1 = if Float754.aarch64FcmpGeF32(0, a.s1) then 0xFFFFFFFF else 0,
		s2 = if Float754.aarch64FcmpGeF32(0, a.s2) then 0xFFFFFFFF else 0,
		s3 = if Float754.aarch64FcmpGeF32(0, a.s3) then 0xFFFFFFFF else 0,
	}
end

function Neon128.fcmleZero2d(a: Q128): Q128
	local m0: number = if Float754.aarch64FcmpGeF64(0, 0, a.s0, a.s1) then 0xFFFFFFFF else 0
	local m1: number = if Float754.aarch64FcmpGeF64(0, 0, a.s2, a.s3) then 0xFFFFFFFF else 0
	return { s0 = m0, s1 = m0, s2 = m1, s3 = m1 }
end

function Neon128.shll8h(a: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.lshift(getByte(a, i), 8) end
	return packH8(out)
end

function Neon128.shll2_8h(a: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.lshift(getByte(a, i + 8), 8) end
	return packH8(out)
end

function Neon128.shll4s(a: Q128): Q128
	return {
		s0 = bit32.lshift(getH(a, 0), 16),
		s1 = bit32.lshift(getH(a, 1), 16),
		s2 = bit32.lshift(getH(a, 2), 16),
		s3 = bit32.lshift(getH(a, 3), 16),
	}
end

function Neon128.shll2_4s(a: Q128): Q128
	return {
		s0 = bit32.lshift(getH(a, 4), 16),
		s1 = bit32.lshift(getH(a, 5), 16),
		s2 = bit32.lshift(getH(a, 6), 16),
		s3 = bit32.lshift(getH(a, 7), 16),
	}
end

function Neon128.shll2d(a: Q128): Q128
	return { s0 = 0, s1 = a.s0, s2 = 0, s3 = a.s1 }
end

function Neon128.shll2_2d(a: Q128): Q128
	return { s0 = 0, s1 = a.s2, s2 = 0, s3 = a.s3 }
end

function Neon128.uhadd8b(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.rshift(getByte(a, i) + getByte(b, i), 1) end
	return packBytes8(out)
end

function Neon128.uhadd16b(a: Q128, b: Q128): Q128
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do out[i + 1] = bit32.rshift(getByte(a, i) + getByte(b, i), 1) end
	return packBytes16(out)
end

function Neon128.uhadd4h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(4, 0)
	for i = 0, 3 do out[i + 1] = bit32.rshift(getH(a, i) + getH(b, i), 1) end
	return packH4(out)
end

function Neon128.uhadd8h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.rshift(getH(a, i) + getH(b, i), 1) end
	return packH8(out)
end

local function uhaddU32(x: number, y: number): number
	return bit32.band(x, y) + bit32.rshift(bit32.bxor(x, y), 1)
end

function Neon128.uhadd2s(a: Q128, b: Q128): Q128
	return { s0 = uhaddU32(a.s0, b.s0), s1 = uhaddU32(a.s1, b.s1), s2 = 0, s3 = 0 }
end

function Neon128.uhadd4s(a: Q128, b: Q128): Q128
	return {
		s0 = uhaddU32(a.s0, b.s0),
		s1 = uhaddU32(a.s1, b.s1),
		s2 = uhaddU32(a.s2, b.s2),
		s3 = uhaddU32(a.s3, b.s3),
	}
end

local function signExt8(x: number): number
	return if x >= 128 then x - 256 else x
end

local function signExt16(x: number): number
	return if x >= 32768 then x - 65536 else x
end

local function smull32Local(a: number, b: number): (number, number)
	local lo: number, hi: number = Int64.umull32(a, b)
	if a >= 0x80000000 then
		hi = (hi - b) % 4294967296
	end
	if b >= 0x80000000 then
		hi = (hi - a) % 4294967296
	end
	return lo, hi
end

function Neon128.smull8h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.band(signExt8(getByte(a, i)) * signExt8(getByte(b, i)), 0xFFFF) end
	return packH8(out)
end

function Neon128.smull2_8h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.band(signExt8(getByte(a, i + 8)) * signExt8(getByte(b, i + 8)), 0xFFFF) end
	return packH8(out)
end

function Neon128.smull4s(a: Q128, b: Q128): Q128
	return {
		s0 = (signExt16(getH(a, 0)) * signExt16(getH(b, 0))) % 4294967296,
		s1 = (signExt16(getH(a, 1)) * signExt16(getH(b, 1))) % 4294967296,
		s2 = (signExt16(getH(a, 2)) * signExt16(getH(b, 2))) % 4294967296,
		s3 = (signExt16(getH(a, 3)) * signExt16(getH(b, 3))) % 4294967296,
	}
end

function Neon128.smull2_4s(a: Q128, b: Q128): Q128
	return {
		s0 = (signExt16(getH(a, 4)) * signExt16(getH(b, 4))) % 4294967296,
		s1 = (signExt16(getH(a, 5)) * signExt16(getH(b, 5))) % 4294967296,
		s2 = (signExt16(getH(a, 6)) * signExt16(getH(b, 6))) % 4294967296,
		s3 = (signExt16(getH(a, 7)) * signExt16(getH(b, 7))) % 4294967296,
	}
end

function Neon128.smull2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = smull32Local(a.s0, b.s0)
	local l1: number, h1: number = smull32Local(a.s1, b.s1)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.smull2_2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = smull32Local(a.s2, b.s2)
	local l1: number, h1: number = smull32Local(a.s3, b.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.smull4sLane(a: Q128, b: Q128, laneIdx: number): Q128
	local sb: number = signExt16(getH(b, laneIdx))
	return {
		s0 = (signExt16(getH(a, 0)) * sb) % 4294967296,
		s1 = (signExt16(getH(a, 1)) * sb) % 4294967296,
		s2 = (signExt16(getH(a, 2)) * sb) % 4294967296,
		s3 = (signExt16(getH(a, 3)) * sb) % 4294967296,
	}
end

function Neon128.smull2_4sLane(a: Q128, b: Q128, laneIdx: number): Q128
	local sb: number = signExt16(getH(b, laneIdx))
	return {
		s0 = (signExt16(getH(a, 4)) * sb) % 4294967296,
		s1 = (signExt16(getH(a, 5)) * sb) % 4294967296,
		s2 = (signExt16(getH(a, 6)) * sb) % 4294967296,
		s3 = (signExt16(getH(a, 7)) * sb) % 4294967296,
	}
end

function Neon128.smull2dLane(a: Q128, b: Q128, laneIdx: number): Q128
	local sb: number = Neon128.getLaneS(b, laneIdx)
	local l0: number, h0: number = smull32Local(a.s0, sb)
	local l1: number, h1: number = smull32Local(a.s1, sb)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.smull2_2dLane(a: Q128, b: Q128, laneIdx: number): Q128
	local sb: number = Neon128.getLaneS(b, laneIdx)
	local l0: number, h0: number = smull32Local(a.s2, sb)
	local l1: number, h1: number = smull32Local(a.s3, sb)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.umull8h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.band(getByte(a, i) * getByte(b, i), 0xFFFF) end
	return packH8(out)
end

function Neon128.umull2_8h(a: Q128, b: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.band(getByte(a, i + 8) * getByte(b, i + 8), 0xFFFF) end
	return packH8(out)
end

function Neon128.umull4s(a: Q128, b: Q128): Q128
	return {
		s0 = (getH(a, 0) * getH(b, 0)) % 4294967296,
		s1 = (getH(a, 1) * getH(b, 1)) % 4294967296,
		s2 = (getH(a, 2) * getH(b, 2)) % 4294967296,
		s3 = (getH(a, 3) * getH(b, 3)) % 4294967296,
	}
end

function Neon128.umull2_4s(a: Q128, b: Q128): Q128
	return {
		s0 = (getH(a, 4) * getH(b, 4)) % 4294967296,
		s1 = (getH(a, 5) * getH(b, 5)) % 4294967296,
		s2 = (getH(a, 6) * getH(b, 6)) % 4294967296,
		s3 = (getH(a, 7) * getH(b, 7)) % 4294967296,
	}
end

function Neon128.umull2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = Int64.umull32(a.s0, b.s0)
	local l1: number, h1: number = Int64.umull32(a.s1, b.s1)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.umull2_2d(a: Q128, b: Q128): Q128
	local l0: number, h0: number = Int64.umull32(a.s2, b.s2)
	local l1: number, h1: number = Int64.umull32(a.s3, b.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.umull4sLane(a: Q128, b: Q128, laneIdx: number): Q128
	local ub: number = getH(b, laneIdx)
	return {
		s0 = (getH(a, 0) * ub) % 4294967296,
		s1 = (getH(a, 1) * ub) % 4294967296,
		s2 = (getH(a, 2) * ub) % 4294967296,
		s3 = (getH(a, 3) * ub) % 4294967296,
	}
end

function Neon128.umull2_4sLane(a: Q128, b: Q128, laneIdx: number): Q128
	local ub: number = getH(b, laneIdx)
	return {
		s0 = (getH(a, 4) * ub) % 4294967296,
		s1 = (getH(a, 5) * ub) % 4294967296,
		s2 = (getH(a, 6) * ub) % 4294967296,
		s3 = (getH(a, 7) * ub) % 4294967296,
	}
end

function Neon128.umull2dLane(a: Q128, b: Q128, laneIdx: number): Q128
	local ub: number = Neon128.getLaneS(b, laneIdx)
	local l0: number, h0: number = Int64.umull32(a.s0, ub)
	local l1: number, h1: number = Int64.umull32(a.s1, ub)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.umull2_2dLane(a: Q128, b: Q128, laneIdx: number): Q128
	local ub: number = Neon128.getLaneS(b, laneIdx)
	local l0: number, h0: number = Int64.umull32(a.s2, ub)
	local l1: number, h1: number = Int64.umull32(a.s3, ub)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fmla2d(acc: Q128, a: Q128, b: Q128): Q128
	local l0: number, h0: number = Float754.fmaF64Bits(a.s0, a.s1, b.s0, b.s1, acc.s0, acc.s1)
	local l1: number, h1: number = Float754.fmaF64Bits(a.s2, a.s3, b.s2, b.s3, acc.s2, acc.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fmls2d(acc: Q128, a: Q128, b: Q128): Q128
	local l0: number, h0: number = Float754.aarch64FmsubF64(a.s0, a.s1, b.s0, b.s1, acc.s0, acc.s1)
	local l1: number, h1: number = Float754.aarch64FmsubF64(a.s2, a.s3, b.s2, b.s3, acc.s2, acc.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fmla2dLane(acc: Q128, a: Q128, b: Q128, laneIdx: number): Q128
	local blo: number, bhi: number = if laneIdx == 0 then b.s0 else b.s2, if laneIdx == 0 then b.s1 else b.s3
	local l0: number, h0: number = Float754.fmaF64Bits(a.s0, a.s1, blo, bhi, acc.s0, acc.s1)
	local l1: number, h1: number = Float754.fmaF64Bits(a.s2, a.s3, blo, bhi, acc.s2, acc.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fmls2dLane(acc: Q128, a: Q128, b: Q128, laneIdx: number): Q128
	local blo: number, bhi: number = if laneIdx == 0 then b.s0 else b.s2, if laneIdx == 0 then b.s1 else b.s3
	local l0: number, h0: number = Float754.aarch64FmsubF64(a.s0, a.s1, blo, bhi, acc.s0, acc.s1)
	local l1: number, h1: number = Float754.aarch64FmsubF64(a.s2, a.s3, blo, bhi, acc.s2, acc.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.fmul2dLane(a: Q128, b: Q128, laneIdx: number): Q128
	local blo: number, bhi: number = if laneIdx == 0 then b.s0 else b.s2, if laneIdx == 0 then b.s1 else b.s3
	local l0: number, h0: number = Float754.mulF64Bits(a.s0, a.s1, blo, bhi)
	local l1: number, h1: number = Float754.mulF64Bits(a.s2, a.s3, blo, bhi)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.neg8b(a: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.band(256 - getByte(a, i), 0xFF) end
	return packBytes8(out)
end

function Neon128.neg16b(a: Q128): Q128
	local out: { number } = table.create(16, 0)
	for i = 0, 15 do out[i + 1] = bit32.band(256 - getByte(a, i), 0xFF) end
	return packBytes16(out)
end

function Neon128.neg4h(a: Q128): Q128
	local out: { number } = table.create(4, 0)
	for i = 0, 3 do out[i + 1] = bit32.band(65536 - getH(a, i), 0xFFFF) end
	return packH4(out)
end

function Neon128.neg8h(a: Q128): Q128
	local out: { number } = table.create(8, 0)
	for i = 0, 7 do out[i + 1] = bit32.band(65536 - getH(a, i), 0xFFFF) end
	return packH8(out)
end

function Neon128.neg2s(a: Q128): Q128
	return { s0 = (0 - a.s0) % 4294967296, s1 = (0 - a.s1) % 4294967296, s2 = 0, s3 = 0 }
end

function Neon128.neg4s(a: Q128): Q128
	return {
		s0 = (0 - a.s0) % 4294967296,
		s1 = (0 - a.s1) % 4294967296,
		s2 = (0 - a.s2) % 4294967296,
		s3 = (0 - a.s3) % 4294967296,
	}
end

function Neon128.neg2d(a: Q128): Q128
	local l0: number, h0: number = Int64.neg64(a.s0, a.s1)
	local l1: number, h1: number = Int64.neg64(a.s2, a.s3)
	return { s0 = l0, s1 = h0, s2 = l1, s3 = h1 }
end

function Neon128.orn8b(a: Q128, b: Q128): Q128
	return {
		s0 = bit32.bor(a.s0, bit32.bnot(b.s0)),
		s1 = bit32.bor(a.s1, bit32.bnot(b.s1)),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.orn16b(a: Q128, b: Q128): Q128
	return {
		s0 = bit32.bor(a.s0, bit32.bnot(b.s0)),
		s1 = bit32.bor(a.s1, bit32.bnot(b.s1)),
		s2 = bit32.bor(a.s2, bit32.bnot(b.s2)),
		s3 = bit32.bor(a.s3, bit32.bnot(b.s3)),
	}
end

-- Session 26 (Auto-Lifter v12): Pure deterministic NEON `mla` (.8b/.16b/.4h/.8h) and `rev64` (.8b/.16b/.4h/.8h)
local function mla8bWord(d: number, a: number, b: number): number
	local b0: number = bit32.band(bit32.band(d, 0xFF) + bit32.band(a, 0xFF) * bit32.band(b, 0xFF), 0xFF)
	local b1: number = bit32.band(bit32.extract(d, 8, 8) + bit32.extract(a, 8, 8) * bit32.extract(b, 8, 8), 0xFF)
	local b2: number = bit32.band(bit32.extract(d, 16, 8) + bit32.extract(a, 16, 8) * bit32.extract(b, 16, 8), 0xFF)
	local b3: number = bit32.band(bit32.rshift(d, 24) + bit32.rshift(a, 24) * bit32.rshift(b, 24), 0xFF)
	return bit32.bor(b0, bit32.lshift(b1, 8), bit32.lshift(b2, 16), bit32.lshift(b3, 24))
end

local function mla4hWord(d: number, a: number, b: number): number
	local h0: number = bit32.band(bit32.band(d, 0xFFFF) + bit32.band(a, 0xFFFF) * bit32.band(b, 0xFFFF), 0xFFFF)
	local h1: number = bit32.band(bit32.rshift(d, 16) + bit32.rshift(a, 16) * bit32.rshift(b, 16), 0xFFFF)
	return bit32.bor(h0, bit32.lshift(h1, 16))
end

local function bswap32(w: number): number
	return bit32.bor(
		bit32.lshift(bit32.band(w, 0xFF), 24),
		bit32.lshift(bit32.band(w, 0xFF00), 8),
		bit32.rshift(bit32.band(w, 0xFF0000), 8),
		bit32.rshift(w, 24)
	)
end

function Neon128.mla8b(acc: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = mla8bWord(acc.s0, a.s0, b.s0),
		s1 = mla8bWord(acc.s1, a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.mla16b(acc: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = mla8bWord(acc.s0, a.s0, b.s0),
		s1 = mla8bWord(acc.s1, a.s1, b.s1),
		s2 = mla8bWord(acc.s2, a.s2, b.s2),
		s3 = mla8bWord(acc.s3, a.s3, b.s3),
	}
end

function Neon128.mla4h(acc: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = mla4hWord(acc.s0, a.s0, b.s0),
		s1 = mla4hWord(acc.s1, a.s1, b.s1),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.mla8h(acc: Q128, a: Q128, b: Q128): Q128
	return {
		s0 = mla4hWord(acc.s0, a.s0, b.s0),
		s1 = mla4hWord(acc.s1, a.s1, b.s1),
		s2 = mla4hWord(acc.s2, a.s2, b.s2),
		s3 = mla4hWord(acc.s3, a.s3, b.s3),
	}
end

function Neon128.rev64_8b(a: Q128): Q128
	return {
		s0 = bswap32(a.s1),
		s1 = bswap32(a.s0),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.rev64_16b(a: Q128): Q128
	return {
		s0 = bswap32(a.s1),
		s1 = bswap32(a.s0),
		s2 = bswap32(a.s3),
		s3 = bswap32(a.s2),
	}
end

function Neon128.rev64_4h(a: Q128): Q128
	return {
		s0 = bit32.lrotate(a.s1, 16),
		s1 = bit32.lrotate(a.s0, 16),
		s2 = 0,
		s3 = 0,
	}
end

function Neon128.rev64_8h(a: Q128): Q128
	return {
		s0 = bit32.lrotate(a.s1, 16),
		s1 = bit32.lrotate(a.s0, 16),
		s2 = bit32.lrotate(a.s3, 16),
		s3 = bit32.lrotate(a.s2, 16),
	}
end

-- Silence unused helper lint if needed
local _unusedWordHelper = getWordAt

return Neon128
