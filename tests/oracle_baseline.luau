--!strict
--!native
--!optimize 2

--[[
	tests/oracle_baseline.luau
	Session-2 Modularized Primitive & Software-FMA Raw Byte-Digest Differential Oracle Suite.
	Consumes `src/vm/{memory,int64,float754,dispatch}` directly and serializes 33 adversarial
	numerical, memory, dispatch/unwind, and single-rounding FMA test groups into raw bytes.
]]

local Memory = require("../src/vm/memory")
local Int64 = require("../src/vm/int64")
local Float754 = require("../src/vm/float754")
local Dispatch = require("../src/vm/dispatch")
local ElfImage = require("../src/vm/elf_image")
local Neon128 = require("../src/vm/neon128")
local LibcPure = require("../src/vm/libc_pure")
local AArch64Cpu = require("../src/vm/aarch64_cpu")
local LibmBionic = require("../src/vm/libm_bionic")
local LibcxxPure = require("../src/vm/libcxx_pure")

local PAGE_SIZE: number = 4096

type Cursor = {
	buf: buffer,
	off: number,
}

local function emitU8(c: Cursor, v: number)
	buffer.writeu8(c.buf, c.off, v)
	c.off += 1
end

local function emitU32(c: Cursor, v: number)
	buffer.writeu32(c.buf, c.off, v)
	c.off += 4
end

local function emitI32(c: Cursor, v: number)
	buffer.writei32(c.buf, c.off, v)
	c.off += 4
end

local function emitU64(c: Cursor, lo: number, hi: number)
	buffer.writeu32(c.buf, c.off, lo)
	buffer.writeu32(c.buf, c.off + 4, hi)
	c.off += 8
end

local function emitF32(c: Cursor, v: number)
	buffer.writef32(c.buf, c.off, v)
	c.off += 4
end

local function emitF64(c: Cursor, v: number)
	buffer.writef64(c.buf, c.off, v)
	c.off += 8
end

local function emitSectionA(c: Cursor)
	local posZero64: number = Float754.f64FromBits(0x00000000, 0x00000000)
	local negZero64: number = Float754.f64FromBits(0x00000000, 0x80000000)
	local negOne: number = Float754.f64FromBits(0x00000000, 0xBFF00000)
	local mulNegZero: number = negOne * posZero64

	-- Case 01: f64 +0.0, -0.0, (-1.0)*0.0
	emitF64(c, posZero64)
	emitF64(c, negZero64)
	emitF64(c, mulNegZero)

	-- Case 02: f32 +0.0, -0.0
	emitF32(c, posZero64)
	emitF32(c, negZero64)

	-- Case 03: Reciprocal 1.0 / +0.0 and 1.0 / -0.0
	local posInf: number = 1.0 / posZero64
	local negInf: number = 1.0 / negZero64
	emitF64(c, posInf)
	emitF64(c, negInf)

	-- Case 04: signbitF64 + reciprocal check
	emitU8(c, Float754.signbitF64(posZero64))
	emitU8(c, Float754.signbitF64(negZero64))
	emitU8(c, Float754.signbitF64(1.0))
	emitU8(c, Float754.signbitF64(negOne))
	emitU8(c, Float754.signbitF64(posInf))
	emitU8(c, Float754.signbitF64(negInf))
	emitU8(c, if (1.0 / posZero64) == math.huge then 1 else 0)
	emitU8(c, if (1.0 / negZero64) == -math.huge then 1 else 0)

	-- Case 05: IEEE-754 signed-zero addition and multiplication rules
	emitF64(c, posZero64 + negZero64)
	emitF64(c, negZero64 + negZero64)
	emitF64(c, negZero64 * 5.0)
	emitF64(c, negZero64 * (-5.0))
end

local function emitSectionB(c: Cursor)
	local posInf64: number = Float754.f64FromBits(0x00000000, 0x7FF00000)
	local negInf64: number = Float754.f64FromBits(0x00000000, 0xFFF00000)
	local posInf32: number = Float754.f32FromBits(0x7F800000)
	local negInf32: number = Float754.f32FromBits(0xFF800000)

	-- Case 06
	emitF64(c, posInf64)
	emitF32(c, posInf32)
	emitF64(c, negInf64)
	emitF32(c, negInf32)
	local sumInf: number = posInf64 + negInf64
	local sumIsNaN: number = if sumInf ~= sumInf then 1 else 0
	emitU32(c, sumIsNaN)
	emitU32(c, if sumIsNaN == 1 then 0x7FC00000 else 0)

	-- Case 07
	local stage = buffer.create(32)
	buffer.writeu32(stage, 0, 0x7FC00000)
	Memory.memcpy(stage, 16, stage, 0, 4)
	emitU32(c, buffer.readu32(stage, 16))
	local qnanVal: number = buffer.readf32(stage, 16)
	emitU32(c, if qnanVal ~= qnanVal then 1 else 0)

	-- Case 08
	buffer.writeu32(stage, 4, 0x7F812345)
	Memory.memcpy(stage, 20, stage, 4, 4)
	emitU32(c, buffer.readu32(stage, 20))
	local snanVal: number = buffer.readf32(stage, 20)
	local snanIsNaN: number = if snanVal ~= snanVal then 1 else 0
	emitU32(c, snanIsNaN)
	emitU32(c, if snanIsNaN == 1 then 0x7FC00000 else 0)
	emitU64(c, 0x00000000, if snanIsNaN == 1 then 0x7FF80000 else 0)

	-- Case 09
	Memory.writeu64(stage, 3, 0xDEADBEEF, 0x7FF80000)
	Memory.memcpy(stage, 21, stage, 3, 8)
	local rlo: number, rhi: number = Memory.readu64(stage, 21)
	emitU64(c, rlo, rhi)
end

local function emitSectionC(c: Cursor)
	-- Case 10: f32 smallest normal 2^-126 & * 0.5 -> subnormal 2^-127
	local minNorm32: number = Float754.f32FromBits(0x00800000)
	emitU32(c, Float754.f32ToBits(minNorm32))
	emitU32(c, Float754.f32ToBits(Float754.f32Round(minNorm32 * 0.5)))

	-- Case 11: f64 smallest normal 2^-1022 & * 0.5 -> subnormal 2^-1023
	local minNorm64: number = Float754.f64FromBits(0x00000000, 0x00100000)
	emitF64(c, minNorm64)
	emitF64(c, minNorm64 * 0.5)

	-- Case 12: f32 smallest subnormal 2^-149
	local minSub32: number = Float754.f32FromBits(0x00000001)
	emitU32(c, Float754.f32ToBits(minSub32))
	emitU32(c, if minSub32 > 0.0 then 1 else 0)
	emitU32(c, Float754.f32ToBits(Float754.f32Round(minSub32 * 2.0)))

	-- Case 13: f64 smallest subnormal 2^-1074
	local minSub64: number = Float754.f64FromBits(0x00000001, 0x00000000)
	emitF64(c, minSub64)
	emitU32(c, if minSub64 > 0.0 then 1 else 0)
	emitF64(c, minSub64 * 2.0)

	-- Case 14: 2^24 +- 1 in f32 vs f64
	local p24_m1: number = Float754.f64FromBits(0xE0000000, 0x416FFFFF) -- 16777215.0
	local p24_0: number = Float754.f64FromBits(0x00000000, 0x41700000) -- 16777216.0
	local p24_p1: number = Float754.f64FromBits(0x10000000, 0x41700000) -- 16777217.0
	local v24: vector = vector.create(p24_m1, p24_0, p24_p1)
	emitF32(c, v24.x)
	emitF32(c, v24.y)
	emitF32(c, v24.z)
	emitF64(c, p24_p1)

	-- Case 15: 2^53 +- 1 in f64 vs exact 64-bit limb addition
	local p53_m1: number = Float754.f64FromBits(0xFFFFFFFF, 0x433FFFFF)
	local p53_0: number = Float754.f64FromBits(0x00000000, 0x43400000)
	local one64: number = Float754.f64FromBits(0x00000000, 0x3FF00000)
	emitF64(c, p53_m1)
	emitF64(c, p53_0)
	emitF64(c, p53_0 + one64)
	local exact53p1_lo: number, exact53p1_hi: number = Int64.add64(0x00000000, 0x00200000, 1, 0)
	emitU64(c, exact53p1_lo, exact53p1_hi)
end

local function emitSectionD(c: Cursor)
	-- Case 16: INT32_MIN / -1 guard & C99 truncating sdivmod32
	local q1: number, r1: number, ov1: number = Int64.sdivmod32(-2147483648, -1)
	emitI32(c, q1)
	emitI32(c, r1)
	emitU32(c, ov1)

	local q2: number, r2: number, ov2: number = Int64.sdivmod32(-7, 2)
	emitI32(c, q2)
	emitI32(c, r2)
	emitU32(c, ov2)

	local q3: number, r3: number, ov3: number = Int64.sdivmod32(7, -2)
	emitI32(c, q3)
	emitI32(c, r3)
	emitU32(c, ov3)

	-- Case 17: Branchless sign extension (i8, i16, i32)
	emitI32(c, Int64.sext8(0x00))
	emitI32(c, Int64.sext8(0x7F))
	emitI32(c, Int64.sext8(0x80))
	emitI32(c, Int64.sext8(0xFF))
	emitI32(c, Int64.sext16(0x7FFF))
	emitI32(c, Int64.sext16(0x8000))
	emitI32(c, Int64.sext16(0xFFFF))
	emitI32(c, Int64.sext32(0x7FFFFFFF))
	emitI32(c, Int64.sext32(0x80000000))
	emitI32(c, Int64.sext32(0xFFFFFFFF))

	-- Case 18: INT64_MIN / -1 guard
	local q64lo: number, q64hi: number, r64lo: number, r64hi: number, ov64: number =
		Int64.sdivmod64(0x00000000, 0x80000000, 0xFFFFFFFF, 0xFFFFFFFF)
	emitU64(c, q64lo, q64hi)
	emitU64(c, r64lo, r64hi)
	emitU32(c, ov64)

	-- Case 19: add64 & sub64 carry/borrow wrapping
	local alo: number, ahi: number = Int64.add64(0xFFFFFFFF, 0xFFFFFFFF, 1, 0)
	emitU64(c, alo, ahi)
	alo, ahi = Int64.sub64(0, 0, 1, 0)
	emitU64(c, alo, ahi)
	alo, ahi = Int64.add64(0xFFFFFFFF, 0x00000000, 1, 0)
	emitU64(c, alo, ahi)
	alo, ahi = Int64.sub64(0x00000000, 0x00000001, 1, 0)
	emitU64(c, alo, ahi)

	-- Case 20: mul64 exact 64-bit limb products
	local mlo: number, mhi: number = Int64.mul64(0xFFFFFFFF, 0x00000000, 0xFFFFFFFF, 0x00000000)
	emitU64(c, mlo, mhi)
	mlo, mhi = Int64.mul64(0x9ABCDEF1, 0x12345678, 0x76543213, 0xFEDCBA98)
	emitU64(c, mlo, mhi)
	mlo, mhi = Int64.mul64(0x00000000, 0x80000000, 0xFFFFFFFF, 0xFFFFFFFF)
	emitU64(c, mlo, mhi)

	-- Case 21: shl64, shr64, sar64 across shift widths {0, 1, 17, 31, 32, 33, 63}
	local shifts: { number } = { 0, 1, 17, 31, 32, 33, 63 }
	for idx = 1, #shifts do
		local s: number = shifts[idx]
		local l0: number, h0: number = Int64.shl64(0x00000001, 0x80000000, s)
		emitU64(c, l0, h0)
		local l1: number, h1: number = Int64.shr64(0x00000001, 0x80000000, s)
		emitU64(c, l1, h1)
		local l2: number, h2: number = Int64.sar64(0x00000001, 0x80000000, s)
		emitU64(c, l2, h2)
	end

	-- Case 22: udivmod64 & sdivmod64 full 64-bit division/remainder
	local uqlo: number, uqhi: number, urlo: number, urhi: number =
		Int64.udivmod64(0xFFFFFFFF, 0xFFFFFFFF, 0x00000001, 0x00000001)
	emitU64(c, uqlo, uqhi)
	emitU64(c, urlo, urhi)

	uqlo, uqhi, urlo, urhi = Int64.udivmod64(0x76543210, 0xFEDCBA98, 0x12345678, 0x00000000)
	emitU64(c, uqlo, uqhi)
	emitU64(c, urlo, urhi)

	local sqlo: number, sqhi: number, srlo: number, srhi: number, sov: number =
		Int64.sdivmod64(0x589BFFF9, 0xF21F494C, 37, 0)
	emitU64(c, sqlo, sqhi)
	emitU64(c, srlo, srhi)
	emitU32(c, sov)

	sqlo, sqhi, srlo, srhi, sov = Int64.sdivmod64(0xA7640007, 0x0DE0B6B3, 0xFFFFFFDB, 0xFFFFFFFF)
	emitU64(c, sqlo, sqhi)
	emitU64(c, srlo, srhi)
	emitU32(c, sov)

	sqlo, sqhi, srlo, srhi, sov = Int64.sdivmod64(0x589BFFF9, 0xF21F494C, 0xFFFFFFDB, 0xFFFFFFFF)
	emitU64(c, sqlo, sqhi)
	emitU64(c, srlo, srhi)
	emitU32(c, sov)
end

local function emitSectionE(c: Cursor)
	-- Case 23: Flat LinearMemory unaligned reads/writes across PAGE_SIZE - 1 (4095)
	local lmem = Memory.createLinear(PAGE_SIZE * 2, 0, PAGE_SIZE * 2)
	local lin: buffer = lmem.buf
	local edge: number = PAGE_SIZE - 1

	buffer.writeu16(lin, edge, 0xBEEF)
	emitU8(c, buffer.readu8(lin, edge))
	emitU8(c, buffer.readu8(lin, edge + 1))
	emitU8(c, 0)
	emitU8(c, 0)
	emitI32(c, buffer.readi16(lin, edge))

	buffer.writeu32(lin, edge, 0xCAFEBABE)
	emitU32(c, buffer.readu32(lin, edge))
	emitI32(c, buffer.readi32(lin, edge))

	local negFloat: number = Float754.f32FromBits(0xC2F74000)
	buffer.writef32(lin, edge, negFloat)
	emitU32(c, buffer.readu32(lin, edge))

	local pi64: number = Float754.f64FromBits(0x54442D18, 0x400921FB)
	buffer.writef64(lin, edge, pi64)
	local r64lo: number, r64hi: number = Memory.readu64(lin, edge)
	emitU64(c, r64lo, r64hi)

	-- Case 24: Overlapping Memory.memmove + cross-page bitfield
	for i = 0, 15 do
		buffer.writeu8(lin, 4088 + i, 0x10 + i)
	end
	Memory.memmove(lin, 4092, 4088, 12)
	for i = 0, 15 do
		emitU8(c, buffer.readu8(lin, 4088 + i))
	end

	for i = 0, 15 do
		buffer.writeu8(lin, 4088 + i, 0x20 + i)
	end
	Memory.memmove(lin, 4088, 4092, 12)
	for i = 0, 15 do
		emitU8(c, buffer.readu8(lin, 4088 + i))
	end

	Memory.memset(lin, 4094, 0, 8)
	buffer.writebits(lin, edge * 8 + 5, 19, 0x5A3C9)
	emitU32(c, buffer.readbits(lin, edge * 8 + 5, 19))
	emitU32(c, buffer.readu32(lin, edge))

	-- Case 25: Software MMU PagedMemory cross-page stitching
	local pmem = Memory.createPaged(PAGE_SIZE)
	Memory.pagedWriteU32(pmem, edge, 0xDEADC0DE)
	emitU32(c, Memory.pagedReadU32(pmem, edge))
	local p0 = Memory.getOrAllocPage(pmem, 0)
	local p1 = Memory.getOrAllocPage(pmem, 1)
	emitU8(c, buffer.readu8(p0, 4095))
	emitU8(c, buffer.readu8(p1, 0))
	emitU8(c, buffer.readu8(p1, 1))
	emitU8(c, buffer.readu8(p1, 2))

	Memory.pagedWriteU64(pmem, 4093, 0x0B0F27BC, 0x4016A6B5)
	local rlo: number, rhi: number = Memory.pagedReadU64(pmem, 4093)
	emitU64(c, rlo, rhi)
end

local function emitSectionF(c: Cursor)
	-- Case 26: Negative-control f64 unfused lerp(2.31, 7.39, 0.66) vs FMA 1-ULP drift
	local a64: number = Float754.f64FromBits(0x47AE147B, 0x40027AE1)
	local b64: number = Float754.f64FromBits(0x28F5C28F, 0x401D8F5C)
	local t64: number = Float754.f64FromBits(0x51EB851F, 0x3FE51EB8)
	local unfused64: number = Float754.lerpUnfusedF64(a64, b64, t64)
	local u64_lo: number, u64_hi: number = Float754.f64ToBits(unfused64)
	emitU64(c, u64_lo, u64_hi)
	emitU32(c, if u64_lo == 0x0B0F27BC and u64_hi == 0x4016A6B5 then 1 else 0)
	emitU32(c, if not (u64_lo == 0x0B0F27BB and u64_hi == 0x4016A6B5) then 1 else 0)

	-- Case 27: Negative-control f32 unfused lerp(8.11, 0.16, 0.78) (scalar & vector) vs FMA 1-ULP drift
	local u32_s: number = Float754.lerpUnfusedF32Bits(0x4101C28F, 0x3E23D70A, 0x3F47AE14)
	local a32: number = Float754.f32FromBits(0x4101C28F)
	local b32: number = Float754.f32FromBits(0x3E23D70A)
	local t32: number = Float754.f32FromBits(0x3F47AE14)
	local vres: vector = Float754.lerpUnfusedVec3(
		vector.create(a32, 0, 0),
		vector.create(b32, 0, 0),
		vector.create(t32, 0, 0)
	)
	local u32_v: number = Float754.f32ToBits(vres.x)
	emitU32(c, u32_s)
	emitU32(c, u32_v)
	emitU32(c, if u32_s == 0x3FF45A1C and u32_v == 0x3FF45A1C then 1 else 0)
	emitU32(c, if u32_s ~= 0x3FF45A1D and u32_v ~= 0x3FF45A1D then 1 else 0)

	-- Case 28: Catastrophic cancellation (1 + 2^-27) * (1 - 2^-27) - 1 -> +0.0 unfused (vs -2^-54 = 0xBC90000000000000 FMA)
	local onePlus: number = Float754.f64FromBits(0x02000000, 0x3FF00000)
	local oneMinus: number = Float754.f64FromBits(0xFC000000, 0x3FEFFFFF)
	local cancelUnfused: number = (onePlus * oneMinus) - 1.0
	local c_lo: number, c_hi: number = Float754.f64ToBits(cancelUnfused)
	emitU64(c, c_lo, c_hi)
	emitU32(c, if c_lo == 0x00000000 and c_hi == 0x00000000 then 1 else 0)
	emitU32(c, if not (c_lo == 0x00000000 and c_hi == 0xBC900000) then 1 else 0)

	-- Case 29: Explicit IEEE-754 comparison-branch min/max/clamp & C99 fmin
	local pairsA: { number } = {
		0x7FC00000,
		0x40A00000,
		0x7F812345,
		0xC0400000,
		0x80000000,
		0x00000000,
	}
	local pairsB: { number } = {
		0x40A00000,
		0x7FC01234,
		0xC0400000,
		0x7F812345,
		0x00000000,
		0x80000000,
	}
	for i = 1, #pairsA do
		local pa: number = pairsA[i]
		local pb: number = pairsB[i]
		emitU32(c, Float754.branchMinF32Bits(pa, pb))
		emitU32(c, Float754.branchMaxF32Bits(pa, pb))
		emitU32(c, Float754.c99FminF32Bits(pa, pb))
	end

	local clampInputs: { number } = {
		0xC1200000,
		0x3FC00000,
		0x41200000,
		0x7FC00000,
		0x7F812345,
	}
	for i = 1, #clampInputs do
		emitU32(c, Float754.branchClampF32Bits(clampInputs[i], 0xC0000000, 0x40800000))
	end
end

local function emitSectionG(c: Cursor)
	-- Case 30: Extended VM Primitives (memcmp unsigned byte order, rol64/ror64/clz64/ctz64/mul64To128, vtable + LIFO RAII unwind)
	local mbuf = buffer.create(64)
	buffer.writeu32(mbuf, 0, 0x80554433)
	buffer.writeu32(mbuf, 8, 0x7F554433)
	emitI32(c, if Memory.memcmp(mbuf, 0, mbuf, 8, 4) > 0 then 1 else -1)
	emitI32(c, Memory.memcmp(mbuf, 0, mbuf, 0, 4))

	local rlLo: number, rlHi: number = Int64.rol64(0x89ABCDEF, 0x01234567, 13)
	emitU64(c, rlLo, rlHi)
	local rrLo: number, rrHi: number = Int64.ror64(rlLo, rlHi, 13)
	emitU64(c, rrLo, rrHi)
	emitU32(c, Int64.clz64(0x00100000, 0x00000000))
	emitU32(c, Int64.ctz64(0x00000000, 0x00080000))
	emitI32(c, Int64.cmpu64(0, 0x80000000, 0, 0x7FFFFFFF))
	emitI32(c, Int64.cmps64(0, 0x80000000, 0, 0x7FFFFFFF))

	local p0: number, p1: number, p2: number, p3: number =
		Int64.mul64To128(0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
	emitU64(c, p0, p1)
	emitU64(c, p2, p3)

	-- Vtable + LIFO unwind test
	local vmem = Memory.createLinear(1024, 256, 1024)
	local dtbl = Dispatch.createTable(4)
	local fnId: number = Dispatch.register(dtbl, function(m: Memory.LinearMemory, ptr: number): number
		return buffer.readu32(m.buf, ptr + 4) + 7
	end, 101)
	-- vtable at 64: slot 0 holds fnId; object at 128: vptr=64, field=35
	buffer.writeu32(vmem.buf, 64, fnId)
	buffer.writeu32(vmem.buf, 128, 64)
	buffer.writeu32(vmem.buf, 132, 35)
	local resolvedFn = Dispatch.resolveVtableSlot(vmem, dtbl, 128, 0, 101)
	emitU32(c, resolvedFn(vmem, 128)) -- 42

	local ustate = Dispatch.createUnwindState(vmem, 8)
	local logOff: number = 0
	local dtorId: number = Dispatch.registerDestructor(ustate, function(m: Memory.LinearMemory, objPtr: number)
		buffer.writeu8(m.buf, 200 + logOff, buffer.readu8(m.buf, objPtr))
		logOff += 1
	end)
	local tryRes: number = Dispatch.tryScope(ustate, function(): number
		local frame: number = Memory.spAlloc(vmem, 24) -- aligns 24 -> 32; sp becomes 992
		buffer.writeu8(vmem.buf, frame, 0xAA)
		buffer.writeu8(vmem.buf, frame + 1, 0xBB)
		Dispatch.pushCleanup(ustate, dtorId, frame)
		Dispatch.pushCleanup(ustate, dtorId, frame + 1)
		error("unwind_signal")
		return 0
	end, function(_err: any): number
		return 99
	end)
	emitU32(c, tryRes)
	emitU32(c, vmem.sp) -- restored to 1024
	emitU8(c, buffer.readu8(vmem.buf, 200)) -- LIFO first popped: 0xBB
	emitU8(c, buffer.readu8(vmem.buf, 201)) -- LIFO second popped: 0xAA
	emitU8(c, 0)
	emitU8(c, 0)

	-- Case 31: Software Exact FMA f64 (`Float754.fmaF64Bits`) adversarial suite
	-- (1) (7.39 - 2.31) * 0.66 + 2.31 -> 0x4016A6B50B0F27BB
	local d64_lo: number, d64_hi: number = Float754.f64ToBits(
		Float754.f64FromBits(0x28F5C28F, 0x401D8F5C) - Float754.f64FromBits(0x47AE147B, 0x40027AE1)
	)
	local fma1_lo: number, fma1_hi: number =
		Float754.fmaF64Bits(d64_lo, d64_hi, 0x51EB851F, 0x3FE51EB8, 0x47AE147B, 0x40027AE1)
	emitU64(c, fma1_lo, fma1_hi)

	-- (2) (1 + 2^-27) * (1 - 2^-27) + (-1.0) -> 0xBC90000000000000 (-2^-54)
	local fma2_lo: number, fma2_hi: number =
		Float754.fmaF64Bits(0x02000000, 0x3FF00000, 0xFC000000, 0x3FEFFFFF, 0x00000000, 0xBFF00000)
	emitU64(c, fma2_lo, fma2_hi)

	-- (3) f64 103-bit sticky tie-breaker: (1 + 2^-51) * (1 + 2^-52) + (-2^-53) -> 0x3FF0000000000003
	local fma3_lo: number, fma3_hi: number =
		Float754.fmaF64Bits(0x00000002, 0x3FF00000, 0x00000001, 0x3FF00000, 0x00000000, 0xBCA00000)
	emitU64(c, fma3_lo, fma3_hi)

	-- (4) Subnormal-to-normal boundary carry: max_subnormal * 1.0 + 2^-1074 -> 0x0010000000000000 (2^-1022)
	local fma4_lo: number, fma4_hi: number =
		Float754.fmaF64Bits(0xFFFFFFFF, 0x000FFFFF, 0x00000000, 0x3FF00000, 0x00000001, 0x00000000)
	emitU64(c, fma4_lo, fma4_hi)

	-- (5) Subnormal underflow sticky tie: 2^-540 * (2^-535 * (1 + 2^-52)) + 0.0 -> 0x0000000000000001
	local fma5_lo: number, fma5_hi: number =
		Float754.fmaF64Bits(0x00000000, 0x1E300000, 0x00000001, 0x1E800000, 0x00000000, 0x00000000)
	emitU64(c, fma5_lo, fma5_hi)

	-- (6) Signed zeros: (-0.0) * 1.0 + (-0.0) -> -0.0; (-0.0) * 1.0 + (+0.0) -> +0.0
	local fma6_lo: number, fma6_hi: number =
		Float754.fmaF64Bits(0x00000000, 0x80000000, 0x00000000, 0x3FF00000, 0x00000000, 0x80000000)
	emitU64(c, fma6_lo, fma6_hi)
	local fma7_lo: number, fma7_hi: number =
		Float754.fmaF64Bits(0x00000000, 0x80000000, 0x00000000, 0x3FF00000, 0x00000000, 0x00000000)
	emitU64(c, fma7_lo, fma7_hi)

	-- (7) Overflow to +Inf and 0 * Inf invalid -> isNaN == 1
	local fma8_lo: number, fma8_hi: number =
		Float754.fmaF64Bits(0xFFFFFFFF, 0x7FEFFFFF, 0x00000000, 0x40000000, 0xFFFFFFFF, 0xFFEFFFFF)
	emitU64(c, fma8_lo, fma8_hi)
	local inv_lo: number, inv_hi: number =
		Float754.fmaF64Bits(0x00000000, 0x00000000, 0x00000000, 0x7FF00000, 0x00000000, 0x3FF00000)
	emitU32(c, if Float754.isNaNF64Bits(inv_lo, inv_hi) then 1 else 0)

	-- Case 32: Software Exact FMA f32 (`Float754.fmaF32Bits` Boldo-Melquiond Round-to-Odd)
	-- (1) (0.16f - 8.11f) * 0.78f + 8.11f -> 0x3FF45A1D
	local diff32Bits: number = Float754.f32ToBits(Float754.f32FromBits(0x3E23D70A) - Float754.f32FromBits(0x4101C28F))
	emitU32(c, Float754.fmaF32Bits(diff32Bits, 0x3F47AE14, 0x4101C28F))

	-- (2) Double-rounding trap: 64*(1-2^-15) * (1+2^-15) + (2^30 + 128) = (2^30 + 192) - 2^-24 -> 0x4E800001
	--     (Naive f64->f32 double-rounds to 0x4E800002; Boldo-Melquiond rounds to exact 0x4E800001)
	emitU32(c, Float754.fmaF32Bits(0x427FFE00, 0x3F800100, 0x4E800001))

	-- (3) Opposite-direction double-rounding trap: 64*(1-2^-15) * (1+2^-15) negated + (2^30 + 256)
	--     (2^30 + 256) - (64 - 2^-24) = (2^30 + 192) + 2^-24 -> rounds UP to 0x4E800002
	emitU32(c, Float754.fmaF32Bits(0xC27FFE00, 0x3F800100, 0x4E800002))

	-- (4) f32 subnormal product + subnormal addend: 2^-126 * 0.5 + 2^-149 -> 0x00400001
	emitU32(c, Float754.fmaF32Bits(0x00800000, 0x3F000000, 0x00000001))

	-- (5) f32 signed zero: (-0.0f) * 1.0f + (-0.0f) -> 0x80000000
	emitU32(c, Float754.fmaF32Bits(0x80000000, 0x3F800000, 0x80000000))

	-- Case 33: AArch64 3-source FP opcodes (FMADD/FMSUB/FNMADD/FNMSUB) & FMINNM/FMAXNM
	local rnLo: number, rnHi: number = Float754.f64ToBits(2.0)
	local rmLo: number, rmHi: number = Float754.f64ToBits(3.0)
	local raLo: number, raHi: number = Float754.f64ToBits(10.0)
	local oLo: number, oHi: number = Float754.aarch64FmaddF64(rnLo, rnHi, rmLo, rmHi, raLo, raHi)
	emitU64(c, oLo, oHi) -- +16.0
	oLo, oHi = Float754.aarch64FmsubF64(rnLo, rnHi, rmLo, rmHi, raLo, raHi)
	emitU64(c, oLo, oHi) -- +4.0
	oLo, oHi = Float754.aarch64FnmaddF64(rnLo, rnHi, rmLo, rmHi, raLo, raHi)
	emitU64(c, oLo, oHi) -- -16.0
	oLo, oHi = Float754.aarch64FnmsubF64(rnLo, rnHi, rmLo, rmHi, raLo, raHi)
	emitU64(c, oLo, oHi) -- -4.0

	emitU32(c, Float754.aarch64FminnmF32Bits(0x7FC01234, 0x40A00000)) -- qNaN vs 5.0 -> 0x40A00000
	emitU32(c, Float754.aarch64FminnmF32Bits(0x7F812345, 0x40A00000)) -- sNaN vs 5.0 -> 0x7FC12345
	emitU32(c, Float754.aarch64FmaxnmF32Bits(0x80000000, 0x00000000)) -- -0.0 vs +0.0 -> 0x00000000

	-- Case 34: Session-3 VM Hardening (memcmpExactByteDiff, ElfImage static mount, resolveVtableSlot64 + hi-word traps)
	local mb2 = buffer.create(32)
	local seqA: { number } = { 0x11, 0x22, 0x33, 0x44, 0xFE, 0x66, 0x77, 0x88 }
	local seqB: { number } = { 0x11, 0x22, 0x33, 0x44, 0x05, 0x99, 0xAA, 0xBB }
	for k = 1, 8 do
		buffer.writeu8(mb2, k - 1, seqA[k])
		buffer.writeu8(mb2, 8 + k - 1, seqB[k])
	end
	emitI32(c, Memory.memcmpExactByteDiff(mb2, 0, mb2, 8, 8)) -- 0xFE - 0x05 = +249
	emitI32(c, Memory.memcmpExactByteDiff(mb2, 8, mb2, 0, 8)) -- 0x05 - 0xFE = -249
	emitI32(c, Memory.memcmpExactByteDiff(mb2, 0, mb2, 0, 8)) -- 0
	emitI32(c, Memory.memcmpExactByteDiff(mb2, 3, mb2, 11, 3)) -- tail byte diff: +249

	local imem = ElfImage.createModuleMemory(4096, 1024)
	ElfImage.mountU32Words(imem, 0x100, { 0x77073096, 0xEE0E612C })
	ElfImage.mountU64Pairs(imem, 0x200, {
		0x00000001, 0x00000000,
		0x00008082, 0x00000000,
		0x0000808A, 0x80000000,
	})
	emitU32(c, buffer.readu32(imem.buf, 0x104)) -- 0xEE0E612C
	local kLo: number, kHi: number = Memory.readu64(imem.buf, 0x210)
	emitU64(c, kLo, kHi) -- 0x800000000000808A
	local okStackOverlap: boolean = pcall(function()
		ElfImage.mountU32Words(imem, 4096, { 1 })
	end)
	emitU32(c, if not okStackOverlap then 1 else 0)

	local dtbl64 = Dispatch.createTable(4)
	local fn64Id: number = Dispatch.register(dtbl64, function(m: Memory.LinearMemory, ptr: number): number
		return buffer.readu32(m.buf, ptr + 8) + 7
	end, 202)
	Memory.writeu64(imem.buf, 0x300 + 8, fn64Id, 0)
	Memory.writeu64(imem.buf, 0x380, 0x300, 0)
	buffer.writeu32(imem.buf, 0x388, 123)
	local fn64 = Dispatch.resolveVtableSlot64(imem, dtbl64, 0x380, 0, 8, 202)
	emitU32(c, fn64(imem, 0x380)) -- 130
	Memory.writeu64(imem.buf, 0x390, 0x300, 0xDEAD0000)
	local okHiPtr: boolean = pcall(function()
		Dispatch.resolveVtableSlot64(imem, dtbl64, 0x380, 1, 8, 202)
	end)
	local okHiVptr: boolean = pcall(function()
		Dispatch.resolveVtableSlot64(imem, dtbl64, 0x390, 0, 8, 202)
	end)
	emitU32(c, if (not okHiPtr) and (not okHiVptr) then 1 else 0)

	-- Case 35: Neon128.fmla4sLane 4-lane simultaneous FMA vs unfused divergence witness
	local qAcc = Neon128.fromU32Lanes(0xBF800000, 0x4E800001, 0x4E800003, 0xC0800000)
	local qA = Neon128.fromU32Lanes(0x3F7FFE00, 0x427FFE00, 0xC27FFE00, 0x407FFE00)
	local qB = Neon128.fromU32Lanes(0x3F800100, 0x00000000, 0x00000000, 0x00000000)
	local qFused = Neon128.fmla4sLane(qAcc, qA, qB, 0)
	local qUnfused = Neon128.fadd4s(qAcc, Neon128.fmul4sLane(qA, qB, 0))
	emitU32(c, qFused.s0) -- 0xB0800000 (-2^-30)
	emitU32(c, qFused.s1) -- 0x4E800001
	emitU32(c, qFused.s2) -- 0x4E800003
	emitU32(c, qFused.s3) -- 0xB1800000 (-2^-28)
	emitU32(c, qUnfused.s0) -- 0x00000000 (+0.0)
	emitU32(c, qUnfused.s1) -- 0x4E800002
	emitU32(c, qUnfused.s2) -- 0x4E800002
	emitU32(c, qUnfused.s3) -- 0x00000000 (+0.0)
	local all4Diverge: boolean = (qFused.s0 ~= qUnfused.s0)
		and (qFused.s1 ~= qUnfused.s1)
		and (qFused.s2 ~= qUnfused.s2)
		and (qFused.s3 ~= qUnfused.s3)
	emitU32(c, if all4Diverge then 1 else 0)

	-- Case 36: Neon128 IEEE-754 AArch64 NaN propagation, FSUB NaN sign preservation, -0.0, & subnormals
	local qNa1 = Neon128.fromU32Lanes(0x3F800000, 0x7FC00011, 0x7F800000, 0x80000000)
	local qNa2 = Neon128.fromU32Lanes(0x7FC00022, 0x7F800022, 0x7F800000, 0x00000000)
	local qSub = Neon128.fsub4s(qNa1, qNa2)
	emitU32(c, qSub.s0) -- 0x7FC00022 (+qNaN2 sign preserved in FSUB!)
	emitU32(c, qSub.s1) -- 0x7FC00022 (sNaN2 quietized wins over qNaN1!)
	emitU32(c, qSub.s2) -- 0x7FC00000 (+Inf - +Inf = ARMv8 Default NaN)
	emitU32(c, qSub.s3) -- 0x80000000 (-0.0 - +0.0 = -0.0)

	local qMul = Neon128.fmul4s(
		Neon128.fromU32Lanes(0x00000000, 0x00800000, 0x00000001, 0x80000000),
		Neon128.fromU32Lanes(0x7F800000, 0x3F000000, 0x40000000, 0x3F800000)
	)
	emitU32(c, qMul.s0) -- 0x7FC00000 (0 * Inf = ARMv8 Default NaN)
	emitU32(c, qMul.s1) -- 0x00400000 (2^-127 subnormal)
	emitU32(c, qMul.s2) -- 0x00000002 (2^-148 subnormal)
	emitU32(c, qMul.s3) -- 0x80000000 (-0.0)

	-- Case 37: ElfImage.applyRelativeRelocations + Dispatch.resolveVtableSlot64 (.data.rel.ro vtable patching)
	local rmem = ElfImage.createModuleMemory(4096, 1024)
	ElfImage.zeroRegion(rmem, 0x400, 32)
	local rtbl = Dispatch.createTable(4)
	local m0Id: number = Dispatch.register(rtbl, function(m: Memory.LinearMemory, ptr: number): number
		return buffer.readu32(m.buf, ptr + 8) * 3 + 1
	end, 303)
	local m1Id: number = Dispatch.register(rtbl, function(m: Memory.LinearMemory, ptr: number): number
		return buffer.readu32(m.buf, ptr + 8) + 500
	end, 303)
	ElfImage.applyRelativeRelocations(rmem, {
		{ rOffset = 0x400, addendLo = m0Id, addendHi = 0 },
		{ rOffset = 0x408, addendLo = m1Id, addendHi = 0 },
		{ rOffset = 0x500, addendLo = 0x400, addendHi = 0 },
	}, 0, 0)
	buffer.writeu32(rmem.buf, 0x508, 20)
	local m0Fn = Dispatch.resolveVtableSlot64(rmem, rtbl, 0x500, 0, 0, 303)
	local m1Fn = Dispatch.resolveVtableSlot64(rmem, rtbl, 0x500, 0, 8, 303)
	emitU32(c, m0Fn(rmem, 0x500)) -- 61
	emitU32(c, m1Fn(rmem, 0x500)) -- 520
	ElfImage.applyRelocationTable(rmem, { 0x410, 0x00000234, 0 }, 0x00001000, 0)
	local relLo: number, relHi: number = Memory.readu64(rmem.buf, 0x410)
	emitU64(c, relLo, relHi) -- 0x0000000000001234
	local okUnalignedReloc: boolean = pcall(function()
		ElfImage.applyRelocationTable(rmem, { 0x414, 1, 0 }, 0, 0)
	end)
	emitU32(c, if not okUnalignedReloc then 1 else 0)
end

local function emitSectionH(c: Cursor)
	-- Case 38: LibcPure memory & C-string suite (overlap-safe memmove, unsigned-char memcmp/strcmp, strncmp n=0)
	local lmem = Memory.createLinear(1024, 512, 1024)
	buffer.writestring(lmem.buf, 0x00, "ABCDEFGHIJ")
	local rFwd: number = LibcPure.memmove(lmem, 0x02, 0x00, 6) -- "ABABCDEFGJ"
	emitU32(c, rFwd)
	for i = 0, 9 do
		emitU8(c, buffer.readu8(lmem.buf, i))
	end
	local rBwd: number = LibcPure.memmove(lmem, 0x00, 0x02, 6) -- "ABCDEFGFGJ"
	emitU32(c, rBwd)
	for i = 0, 9 do
		emitU8(c, buffer.readu8(lmem.buf, i))
	end
	local rCpy: number = LibcPure.memcpy(lmem, 0x40, 0x00, 6)
	local rSet: number = LibcPure.memset(lmem, 0x46, 0x1AB, 4) -- masked to 0xAB
	emitU32(c, rCpy)
	emitU32(c, rSet)
	for i = 0, 9 do
		emitU8(c, buffer.readu8(lmem.buf, 0x40 + i))
	end
	buffer.writeu8(lmem.buf, 0x80, 0xFF)
	buffer.writeu8(lmem.buf, 0x81, 0x01)
	buffer.writeu8(lmem.buf, 0x88, 0x7F)
	buffer.writeu8(lmem.buf, 0x89, 0xFE)
	emitI32(c, LibcPure.memcmp(lmem, 0x80, 0x88, 2)) -- 0xFF - 0x7F = +128 (unsigned char!)
	emitI32(c, LibcPure.memcmp(lmem, 0x81, 0x89, 1)) -- 0x01 - 0xFE = -253
	emitI32(c, LibcPure.memcmp(lmem, 0x80, 0x88, 0)) -- 0
	emitU32(c, LibcPure.memchr(lmem, 0x40, 0xAB, 10)) -- 0x46
	emitU32(c, LibcPure.memchr(lmem, 0x40, 0xCC, 10)) -- 0 (NULL)

	buffer.writestring(lmem.buf, 0x100, "sky_core\0")
	buffer.writestring(lmem.buf, 0x120, "sky_cord\0")
	buffer.writeu8(lmem.buf, 0x140, 0xFF)
	buffer.writeu8(lmem.buf, 0x141, 0x00)
	buffer.writeu8(lmem.buf, 0x148, 0x01)
	buffer.writeu8(lmem.buf, 0x149, 0x00)
	emitU32(c, LibcPure.strlen(lmem, 0x100)) -- 8
	emitI32(c, LibcPure.strcmp(lmem, 0x100, 0x120)) -- 'e' - 'd' = +1
	emitI32(c, LibcPure.strcmp(lmem, 0x140, 0x148)) -- 0xFF - 0x01 = +254 (unsigned char!)
	emitI32(c, LibcPure.strncmp(lmem, 0x100, 0x120, 7)) -- 0
	emitI32(c, LibcPure.strncmp(lmem, 0x100, 0x120, 8)) -- +1
	emitI32(c, LibcPure.strncmp(lmem, 0x0DEAD000, 0x0DEAD000, 0)) -- 0 without dereferencing!
	local rScpy: number = LibcPure.strcpy(lmem, 0x180, 0x100)
	emitU32(c, rScpy)
	emitU32(c, LibcPure.strlen(lmem, 0x180)) -- 8
	emitI32(c, LibcPure.strcmp(lmem, 0x180, 0x100)) -- 0

	-- Case 39: ARMv8 FCMP f32 NZCV flags & branch truth tables (`B.LE`, `B.GT`, `B.GE`, `B.LT`, `B.EQ`)
	local fcmpPairs: { { number } } = {
		{ 0x00000000, 0x80000000 }, -- +0.0 vs -0.0
		{ 0x80000000, 0x00000000 }, -- -0.0 vs +0.0
		{ 0x00000001, 0x00000000 }, -- +min_subnormal vs 0
		{ 0x80000001, 0x00000000 }, -- -min_subnormal vs 0
		{ 0x7F800000, 0x00000000 }, -- +Inf vs 0
		{ 0xFF800000, 0x00000000 }, -- -Inf vs 0
		{ 0x7FC01234, 0x00000000 }, -- +qNaN vs 0 (B.LE=1, B.GT=0)
		{ 0xFFC05678, 0x00000000 }, -- -qNaN vs 0 (B.LE=1, B.GT=0)
		{ 0x7F800001, 0x00000000 }, -- +sNaN vs 0 (B.LE=1, B.GT=0)
		{ 0x3F800000, 0x7FC01234 }, -- 1.0 vs +qNaN
	}
	for i = 1, #fcmpPairs do
		local pa: number = fcmpPairs[i][1]
		local pb: number = fcmpPairs[i][2]
		local nF, zF, cF, vF = Float754.aarch64FcmpF32NZCV(pa, pb)
		local mask: number = (if nF then 256 else 0)
			+ (if zF then 128 else 0)
			+ (if cF then 64 else 0)
			+ (if vF then 32 else 0)
			+ (if Float754.aarch64FcmpLeF32(pa, pb) then 16 else 0)
			+ (if Float754.aarch64FcmpGtF32(pa, pb) then 8 else 0)
			+ (if Float754.aarch64FcmpGeF32(pa, pb) then 4 else 0)
			+ (if Float754.aarch64FcmpLtF32(pa, pb) then 2 else 0)
			+ (if Float754.aarch64FcmpEqF32(pa, pb) then 1 else 0)
		emitU32(c, mask)
	end

	-- Case 40: Float754.sqrtF32Bits (`FSQRT S0, S0`) edge matrix
	local sqrtInputs: { number } = {
		0x00000000, -- +0.0 -> +0.0
		0x80000000, -- -0.0 -> -0.0
		0x3F800000, -- +1.0 -> +1.0
		0xBF800000, -- -1.0 -> 0x7FC00000 (ARMv8 Default NaN)
		0x00000001, -- +min_subnormal -> 0x1A3504F3
		0x007FFFFF, -- +max_subnormal -> 0x1FFFFFFF
		0x00800000, -- +min_normal -> 0x20000000
		0x3F800001, -- 1 + 2^-23 -> 0x3F800000
		0x7F7FFFFF, -- FLT_MAX -> 0x5F7FFFFF
		0x7F800000, -- +Inf -> +Inf
		0xFF800000, -- -Inf -> 0x7FC00000
		0x7FC01234, -- +qNaN payload preserved
		0xFF800002, -- -sNaN quietized to 0xFFC00002
		0x40490FDB, -- pi_f32 -> 0x3FE2DFC5
	}
	for i = 1, #sqrtInputs do
		emitU32(c, LibcPure.sqrtfBits(sqrtInputs[i]))
	end

	-- Case 41: Float754.fmodF32Bits exact binary long-division remainder matrix
	local fmodPairs: { { number } } = {
		{ 0x40A00000, 0x40000000 }, -- 5.0 % 2.0 = 1.0
		{ 0xC0A00000, 0x40000000 }, -- -5.0 % 2.0 = -1.0
		{ 0xC0800000, 0x40000000 }, -- -4.0 % 2.0 = -0.0
		{ 0x80000000, 0x3F800000 }, -- -0.0 % 1.0 = -0.0
		{ 0x7F000000, 0x00800001 }, -- huge exponent gap 2^127 % (2^-126 * (1 + 2^-23)) = 0x00000001
		{ 0x00800000, 0x007FFFFF }, -- min_normal % max_subnormal = 0x00000001
		{ 0x00800001, 0x00800000 }, -- subnormal remainder from normal y = 0x00000001
		{ 0x3F800000, 0x7F800000 }, -- 1.0 % +Inf = 1.0
		{ 0xBF800000, 0xFF800000 }, -- -1.0 % -Inf = -1.0
		{ 0x7F800000, 0x3F800000 }, -- +Inf % 1.0 = 0x7FC00000
		{ 0x3F800000, 0x00000000 }, -- 1.0 % 0.0 = 0x7FC00000
		{ 0x7FC00011, 0x7F800022 }, -- qNaN vs sNaN -> 0x7FC00022 (ARMv8 sNaN priority)
	}
	for i = 1, #fmodPairs do
		emitU32(c, LibcPure.fmodfBits(fmodPairs[i][1], fmodPairs[i][2]))
	end

	-- Case 42: Float754.divF32Bits (`FDIV Sd, Sn, Sm`) ARMv8 edge/NaN/subnormal/overflow matrix
	local divPairs: { { number } } = {
		{ 0x00000000, 0x00000000 }, -- 0 / 0 -> 0x7FC00000 (ARMv8 Default NaN)
		{ 0x80000000, 0x00000000 }, -- -0 / 0 -> 0x7FC00000
		{ 0x7F800000, 0x7F800000 }, -- Inf / Inf -> 0x7FC00000
		{ 0xFF800000, 0x7F800000 }, -- -Inf / Inf -> 0x7FC00000
		{ 0x3F800000, 0x00000000 }, -- 1 / +0 -> +Inf
		{ 0x3F800000, 0x80000000 }, -- 1 / -0 -> -Inf
		{ 0xBF800000, 0x80000000 }, -- -1 / -0 -> +Inf
		{ 0x00000000, 0xBF800000 }, -- +0 / -1 -> -0.0
		{ 0x7FC00001, 0x7F800002 }, -- +qNaN1 / +sNaN2 -> 0x7FC00002 (ARMv8 sNaN priority)
		{ 0xFFC00001, 0x7FC00002 }, -- -qNaN1 / +qNaN2 -> 0xFFC00001
		{ 0x3F800000, 0xFF800002 }, -- 1 / -sNaN2 -> 0xFFC00002
		{ 0x00000001, 0x40000000 }, -- minSub / 2 -> +0.0 (round-to-even)
		{ 0x00000003, 0x40000000 }, -- 3*minSub / 2 -> 2*minSub (round-to-even)
		{ 0x7F7FFFFF, 0x3F000000 }, -- FLT_MAX / 0.5 -> +Inf
		{ 0x3F800000, 0x3FE66666 }, -- 1.0f / 1.8f (CapeIntegrity divisor) -> 0x3F0E38E4
	}
	for i = 1, #divPairs do
		emitU32(c, Float754.divF32Bits(divPairs[i][1], divPairs[i][2]))
	end

	-- Case 43: Neon128.fmls4s / fdiv4s / uzp1_4s / ext16b / dup4sLane (FMA divergence + ARMv8 NaN sign flip)
	local fmlsAcc = Neon128.fromU32Lanes(0x3F800000, 0x3F800000, 0x7FC00001, 0x7F800001)
	local fmlsA = Neon128.fromU32Lanes(0x3F800400, 0x7FC00002, 0x00000000, 0x00000000)
	local fmlsB = Neon128.fromU32Lanes(0x3F7FF800, 0x3F800000, 0x7F800000, 0x7F800000)
	local fmlsRes = Neon128.fmls4s(fmlsAcc, fmlsA, fmlsB)
	-- Lane 0: 1.0 - (1 + 2^-13)*(1 - 2^-13) = +2^-26 (0x32800000); unfused yields +0.0 (0x00000000)
	local unfusedLane0: number = Float754.subF32Bits(fmlsAcc.s0, Float754.mulF32Bits(fmlsA.s0, fmlsB.s0))
	emitU32(c, fmlsRes.s0) -- 0x32800000
	emitU32(c, fmlsRes.s1) -- 0xFFC00002 (ARMv8 FMLS negates `a` sign before FPMulAdd!)
	emitU32(c, fmlsRes.s2) -- 0x7FC00000 (0*Inf overrides qNaN acc!)
	emitU32(c, fmlsRes.s3) -- 0x7FC00001 (sNaN acc wins over 0*Inf!)
	emitU32(c, unfusedLane0) -- 0x00000000
	emitU32(c, if fmlsRes.s0 ~= unfusedLane0 then 1 else 0)

	local qU = Neon128.fromU32Lanes(0x3F800000, 0x40000000, 0x40400000, 0x40800000) -- [1, 2, 3, 4]
	local qV = Neon128.fromU32Lanes(0x40A00000, 0x40C00000, 0x40E00000, 0x41000000) -- [5, 6, 7, 8]
	local qUzp = Neon128.uzp1_4s(qU, qV) -- [1, 3, 5, 7]
	local qExt = Neon128.ext16b(qU, qV, 12) -- [4, 5, 6, 7]
	local qDup = Neon128.dup4sLane(qV, 2) -- [7, 7, 7, 7]
	local qDiv = Neon128.fdiv4s(qV, qU) -- [5/1, 6/2, 7/3, 8/4]
	emitU32(c, qUzp.s0); emitU32(c, qUzp.s1); emitU32(c, qUzp.s2); emitU32(c, qUzp.s3)
	emitU32(c, qExt.s0); emitU32(c, qExt.s1); emitU32(c, qExt.s2); emitU32(c, qExt.s3)
	emitU32(c, qDup.s0); emitU32(c, qDup.s1); emitU32(c, qDup.s2); emitU32(c, qDup.s3)
	emitU32(c, qDiv.s0); emitU32(c, qDiv.s1); emitU32(c, qDiv.s2); emitU32(c, qDiv.s3)

	-- Case 44: Neon128 64-bit `V.2S` upper-64-bit zeroing + `FADDP`, `FMLA2S`, `FMLS2S`, `FDIV2S`, `DUP2S`, `FMOVD`
	local qAcc2 = Neon128.fromU32Lanes(0x3F800000, 0x3F800000, 0xDEADBEEF, 0xCAFEBABE)
	local qA2 = Neon128.fromU32Lanes(0x3F800400, 0x7FC00002, 0x11111111, 0x22222222)
	local qB2 = Neon128.fromU32Lanes(0x3F7FF800, 0x40000000, 0x33333333, 0x44444444)
	local qFmovD = Neon128.fmovD(qAcc2)
	local qFmls2 = Neon128.fmls2sLane(qAcc2, qA2, qB2, 0) -- { 0x32800000, 0xFFC00002, 0, 0 }
	local qFmla2 = Neon128.fmla2sLane(qAcc2, qA2, qB2, 0) -- { 2 - 2^-26 -> 0x40000000, 0x7FC00002, 0, 0 }
	local qDup2 = Neon128.dup2sLane(qB2, 1) -- { 2.0, 2.0, 0, 0 }
	local qDiv2 = Neon128.fdiv2s(Neon128.fromU32Lanes(0x40A00000, 0x00000003, 0xFFFFFFFF, 0xFFFFFFFF), qDup2)
	local faddp1: number = Neon128.faddpS_2s(Neon128.fromU32Lanes(0x3FC00000, 0x40200000, 0xDEADBEEF, 0xCAFEBABE)) -- 4.0
	local faddp2: number = Neon128.faddpS_2s(Neon128.fromU32Lanes(0x80000000, 0x00000000, 0, 0)) -- +0.0
	local faddp3: number = Neon128.faddpS_2s(Neon128.fromU32Lanes(0x7FC00001, 0x7F800002, 0, 0)) -- 0x7FC00002
	emitU32(c, qFmovD.s0); emitU32(c, qFmovD.s1); emitU32(c, qFmovD.s2); emitU32(c, qFmovD.s3)
	emitU32(c, qFmls2.s0); emitU32(c, qFmls2.s1); emitU32(c, qFmls2.s2); emitU32(c, qFmls2.s3)
	emitU32(c, qFmla2.s0); emitU32(c, qFmla2.s1); emitU32(c, qFmla2.s2); emitU32(c, qFmla2.s3)
	emitU32(c, qDup2.s0); emitU32(c, qDup2.s1); emitU32(c, qDup2.s2); emitU32(c, qDup2.s3)
	emitU32(c, qDiv2.s0); emitU32(c, qDiv2.s1); emitU32(c, qDiv2.s2); emitU32(c, qDiv2.s3)
	emitU32(c, faddp1); emitU32(c, faddp2); emitU32(c, faddp3)

	-- Case 45: ARMv8 `FCMP` + `FCSEL ..., mi` (`N == 1`, strictly FALSE on NaN!)
	local miPairs: { { number } } = {
		{ 0x00000000, 0x38D1B717 }, -- 0.0 < 1e-4 -> select 1e-4
		{ 0x38D1B717, 0x38D1B717 }, -- equal -> keep s0
		{ 0x3F800000, 0x38D1B717 }, -- greater -> keep s0
		{ 0x80000000, 0x00000000 }, -- -0.0 vs +0.0 -> equal -> keep -0.0
		{ 0x7FC01234, 0x38D1B717 }, -- +qNaN -> MI is FALSE -> keep +qNaN!
		{ 0xFF800002, 0x38D1B717 }, -- -sNaN -> MI is FALSE -> keep -sNaN!
		{ 0xFF800000, 0x38D1B717 }, -- -Inf < 1e-4 -> select 1e-4
		{ 0x7F800000, 0x38D1B717 }, -- +Inf > 1e-4 -> keep +Inf
	}
	for i = 1, #miPairs do
		local pa: number = miPairs[i][1]
		local pb: number = miPairs[i][2]
		emitU32(c, Float754.aarch64FcselF32(Float754.aarch64FcmpMiF32(pa, pb), pb, pa))
	end

	-- Case 46: ARMv8 `FABD`, `FNEG`, `FCVT S, D` (`f64 -> f32`), and `FCMP + PL` (`not N`)
	local fabdPairs: { { number } } = {
		{ 0x3F800000, 0x40400000 }, -- |1 - 3| = 2.0
		{ 0x80000000, 0x00000000 }, -- |-0 - +0| = +0.0
		{ 0x7F800000, 0x7F800000 }, -- |+Inf - +Inf| = 0x7FC00000
		{ 0xFFC00011, 0x3F800000 }, -- |-qNaN - 1| -> 0x7FC00011 (sign bit cleared)
		{ 0x3F800000, 0xFFC00022 }, -- |1 - -qNaN| -> 0x7FC00022
		{ 0x7FC00011, 0xFF800002 }, -- sNaN priority + sign bit cleared -> 0x7FC00002
	}
	for i = 1, #fabdPairs do
		local fa: number = fabdPairs[i][1]
		local fb: number = fabdPairs[i][2]
		emitU32(c, Float754.abdF32Bits(fa, fb))
		emitU32(c, if Float754.aarch64FcmpPlF32(fa, fb) then 1 else 0)
	end
	emitU32(c, Float754.negF32Bits(0x00000000)) -- -0.0
	emitU32(c, Float754.negF32Bits(0x7F800001)) -- -sNaN (unquieted)
	local fcvtPairs: { { number } } = {
		{ 0x00000000, 0x80000000 }, -- -0.0 -> 0x80000000
		{ 0x10000000, 0x3FF00000 }, -- tie-to-even -> 0x3F800000
		{ 0x10000001, 0x3FF00000 }, -- above tie -> 0x3F800001
		{ 0x00000000, 0x36900000 }, -- 0.5*min_sub -> +0.0
		{ 0x00000001, 0xB6900000 }, -- -(0.5*min_sub + eps) -> 0x80000001
		{ 0xF0000000, 0x47EFFFFF }, -- overflow -> +Inf
		{ 0x56789ABC, 0x7FF81234 }, -- +qNaN -> 0x7FC091A2
		{ 0x56789ABC, 0xFFF81234 }, -- -qNaN -> 0xFFC091A2
		{ 0x56789ABC, 0x7FF01234 }, -- +sNaN -> 0x7FC091A2
		{ 0x00000001, 0xFFF00000 }, -- -sNaN low-bit-only -> 0xFFC00000
	}
	for i = 1, #fcvtPairs do
		emitU32(c, Float754.fcvtF64ToF32Bits(fcvtPairs[i][1], fcvtPairs[i][2]))
	end

	-- Case 47: Neon128 `FNEG V.4S`, `FCMGT V.4S`, `BIT V.16B`, and 3-same `FMLA V.4S`
	local q47a = Neon128.fromU32Lanes(0x3F800400, 0x3F7FBE77, 0x7FC00011, 0x7F800001)
	local q47b = Neon128.fromU32Lanes(0x3F800000, 0x3F7FBE77, 0x3F7FBE77, 0x3F800000)
	local q47c = Neon128.fromU32Lanes(0x3F7FF800, 0xBF800000, 0x40000000, 0x3F800000)
	local q47Mask = Neon128.fcmgt4s(q47a, q47b)
	local q47Neg = Neon128.fneg4s(q47a)
	local q47Bit = Neon128.bit16b(q47a, q47c, q47Mask)
	local q47Fmla = Neon128.fmla4s(q47b, q47Neg, q47c) -- lane 0: 1 + (-(1+2^-13))*(1-2^-13) = +2^-26 (0x32800000)
	emitU32(c, q47Mask.s0); emitU32(c, q47Mask.s1); emitU32(c, q47Mask.s2); emitU32(c, q47Mask.s3)
	emitU32(c, q47Neg.s0); emitU32(c, q47Neg.s1); emitU32(c, q47Neg.s2); emitU32(c, q47Neg.s3)
	emitU32(c, q47Bit.s0); emitU32(c, q47Bit.s1); emitU32(c, q47Bit.s2); emitU32(c, q47Bit.s3)
	emitU32(c, q47Fmla.s0); emitU32(c, q47Fmla.s1); emitU32(c, q47Fmla.s2); emitU32(c, q47Fmla.s3)

	-- Case 48: ARMv8 `FRECPE`, `FRECPS`, `FRSQRTE`, `FRSQRTS` corners + NR vs exact FDIV / 1/sqrt divergence
	local frecpeSamples: { number } = {
		0x3F800000, -- 1.0
		0x40400000, -- 3.0
		0x001FFFFF, -- subnormal overflow -> +Inf
		0x00200000, -- subnormal finite boundary (exp=254)
		0x00400000, -- subnormal finite boundary (exp=253)
		0x7E800000, -- exp=253 -> subnormal output
		0x7F000000, -- exp=254 -> subnormal output
		0x80000000, -- -0.0 -> -Inf
		0x7F800000, -- +Inf -> +0.0
		0xFF800002, -- -sNaN -> quietized
	}
	for i = 1, #frecpeSamples do
		emitU32(c, Float754.aarch64FrecpeF32Bits(frecpeSamples[i]))
	end
	local frsqrteSamples: { number } = {
		0x3F800000, -- 1.0 (odd biased exp=127)
		0x40000000, -- 2.0 (even biased exp=128)
		0x40400000, -- 3.0 (even biased exp=128)
		0x00000001, -- +min_sub (normalized)
		0x00000002, -- 2*min_sub (opposite parity)
		0x007FFFFF, -- max_subnormal
		0x80000000, -- -0.0 -> -Inf
		0x80000001, -- -min_sub -> 0x7FC00000
		0x7F800000, -- +Inf -> +0.0
		0xFF800002, -- -sNaN -> quietized
	}
	for i = 1, #frsqrteSamples do
		emitU32(c, Float754.aarch64FrsqrteF32Bits(frsqrteSamples[i]))
	end
	local nrStepPairs: { { number } } = {
		{ 0x00000000, 0x7F800000 }, -- 0 * Inf -> +2.0 / +1.5
		{ 0x7F7FFFFF, 0xC0000000 }, -- FLT_MAX * -2.0 -> +Inf / +FLT_MAX (non-overflow in FRSQRTS)
		{ 0x7FC00011, 0x3F800000 }, -- +qNaN op1 -> negated to 0xFFC00011
		{ 0x3F800000, 0x7F800022 }, -- +sNaN op2 -> 0x7FC00022
		{ 0x40400000, 0x3EAA8000 }, -- 3.0 * frecpe(3.0)
	}
	for i = 1, #nrStepPairs do
		emitU32(c, Float754.aarch64FrecpsF32Bits(nrStepPairs[i][1], nrStepPairs[i][2]))
		emitU32(c, Float754.aarch64FrsqrtsF32Bits(nrStepPairs[i][1], nrStepPairs[i][2]))
	end
	-- 2-step FRECPE/FRECPS vs exact FDIV(1.0, x) and 2-step FRSQRTE/FRSQRTS vs 1.0/sqrt(x)
	local nrX: number = 0x40490FDB -- pi_f32
	local r0: number = Float754.aarch64FrecpeF32Bits(nrX)
	local r1: number = Float754.mulF32Bits(Float754.aarch64FrecpsF32Bits(nrX, r0), r0)
	local r2: number = Float754.mulF32Bits(r1, Float754.aarch64FrecpsF32Bits(nrX, r1))
	local exactRecip: number = Float754.divF32Bits(0x3F800000, nrX)
	emitU32(c, r2)
	emitU32(c, exactRecip)

	local rs0: number = Float754.aarch64FrsqrteF32Bits(nrX)
	local rs1: number = Float754.mulF32Bits(Float754.aarch64FrsqrtsF32Bits(nrX, Float754.mulF32Bits(rs0, rs0)), rs0)
	local rs2: number = Float754.mulF32Bits(rs1, Float754.aarch64FrsqrtsF32Bits(nrX, Float754.mulF32Bits(rs1, rs1)))
	local exactRsqrt: number = Float754.divF32Bits(0x3F800000, Float754.sqrtF32Bits(nrX))
	emitU32(c, rs2)
	emitU32(c, exactRsqrt)

	-- Case 49: ARMv8 `FCCMP #8, ge` + Neon128 `V.2S` NR ops, `ZIP1.2S`, `EXT.8B #4`, `MOV Vd.D[1], Vn.D[0]`
	local fccmpTriples: { { number } } = {
		{ 0x40400000, 0x40000000, 0x3F800000 }, -- 3 >= 2 && 3 >= 1 -> GE=1
		{ 0x40000000, 0x3F800000, 0x40400000 }, -- 2 >= 1 && 2 < 3 -> GE=0
		{ 0x3F800000, 0x40000000, 0x00000000 }, -- 1 < 2 -> NZCV=#8, GE=0
		{ 0x7FC01234, 0x3F800000, 0x00000000 }, -- NaN in s0 -> NZCV=#8, GE=0
		{ 0x40400000, 0x3F800000, 0x7FC01234 }, -- 3 >= 1 then 3 vs NaN -> NZCV=0011, GE=0
	}
	for i = 1, #fccmpTriples do
		local sa: number, sb: number, sc: number = fccmpTriples[i][1], fccmpTriples[i][2], fccmpTriples[i][3]
		local n0, z0, c0, v0 = Float754.aarch64FcmpF32NZCV(sa, sb)
		local n1, z1, c1, v1 = Float754.aarch64FccmpF32NZCV(n0, z0, c0, v0, "ge", sa, sc, 8)
		local nzcv: number = (if n1 then 8 else 0) + (if z1 then 4 else 0) + (if c1 then 2 else 0) + (if v1 then 1 else 0)
		emitU32(c, nzcv)
		emitU32(c, if Float754.aarch64CondHolds(n1, z1, c1, v1, "ge") then 1 else 0)
	end
	local q49a = Neon128.fromU32Lanes(0x40400000, 0x00200000, 0xDEADBEEF, 0xCAFEBABE)
	local q49b = Neon128.fromU32Lanes(0x3EAA8000, 0x7F800000, 0x11223344, 0x55667788)
	local q49Recpe = Neon128.frecpe2s(q49a)
	local q49Recps = Neon128.frecps2s(q49a, q49b)
	local q49Rsqe = Neon128.frsqrte2s(q49a)
	local q49Rsqs = Neon128.frsqrts2s(q49a, q49b)
	local q49Zip1 = Neon128.zip1_2s(q49a, q49b)
	local q49Ext8 = Neon128.ext8b(q49a, q49b, 4)
	local q49MovD = Neon128.movD1FromD0(q49a, q49b)
	emitU32(c, q49Recpe.s0); emitU32(c, q49Recpe.s1); emitU32(c, q49Recpe.s2); emitU32(c, q49Recpe.s3)
	emitU32(c, q49Recps.s0); emitU32(c, q49Recps.s1); emitU32(c, q49Recps.s2); emitU32(c, q49Recps.s3)
	emitU32(c, q49Rsqe.s0); emitU32(c, q49Rsqe.s1); emitU32(c, q49Rsqe.s2); emitU32(c, q49Rsqe.s3)
	emitU32(c, q49Rsqs.s0); emitU32(c, q49Rsqs.s1); emitU32(c, q49Rsqs.s2); emitU32(c, q49Rsqs.s3)
	emitU32(c, q49Zip1.s0); emitU32(c, q49Zip1.s1); emitU32(c, q49Zip1.s2); emitU32(c, q49Zip1.s3)
	emitU32(c, q49Ext8.s0); emitU32(c, q49Ext8.s1); emitU32(c, q49Ext8.s2); emitU32(c, q49Ext8.s3)
	emitU32(c, q49MovD.s0); emitU32(c, q49MovD.s1); emitU32(c, q49MovD.s2); emitU32(c, q49MovD.s3)

	-- Case 50: ARMv8 `FABS`, `B.VS`, `FCMGT #0.0`, `FCMLT #0.0` vs `CMLT #0` (-0.0 & -NaN divergence), `FABD.4S`, `FSQRT.4S`, `FMLS.4S[lane]`
	local q50a = Neon128.fromU32Lanes(0x00000000, 0x80000000, 0xFFC00022, 0xFF800002)
	local q50Fabs4 = Neon128.fabs4s(q50a)
	local q50Fabs2 = Neon128.fabs2s(q50a)
	local q50Fgt0 = Neon128.fcmgtZero4s(Neon128.fromU32Lanes(0x00000000, 0x80000000, 0x3F800000, 0xBF800000))
	local q50Flt0 = Neon128.fcmltZero4s(q50a)
	local q50Clt0 = Neon128.cmltZero4s(q50a)
	emitU32(c, q50Fabs4.s0); emitU32(c, q50Fabs4.s1); emitU32(c, q50Fabs4.s2); emitU32(c, q50Fabs4.s3)
	emitU32(c, q50Fabs2.s0); emitU32(c, q50Fabs2.s1); emitU32(c, q50Fabs2.s2); emitU32(c, q50Fabs2.s3)
	emitU32(c, q50Fgt0.s0); emitU32(c, q50Fgt0.s1); emitU32(c, q50Fgt0.s2); emitU32(c, q50Fgt0.s3)
	emitU32(c, q50Flt0.s0); emitU32(c, q50Flt0.s1); emitU32(c, q50Flt0.s2); emitU32(c, q50Flt0.s3)
	emitU32(c, q50Clt0.s0); emitU32(c, q50Clt0.s1); emitU32(c, q50Clt0.s2); emitU32(c, q50Clt0.s3)
	-- Explicit divergence check: `CMLT #0` != `FCMLT #0.0` on -0.0 (s1), -qNaN (s2), -sNaN (s3)
	emitU32(c, if (q50Clt0.s1 ~= q50Flt0.s1) and (q50Clt0.s2 ~= q50Flt0.s2) and (q50Clt0.s3 ~= q50Flt0.s3) then 1 else 0)
	emitU32(c, if Float754.aarch64FcmpVsF32(0x7F800000, 0x7F800000) then 1 else 0) -- +Inf -> 0
	emitU32(c, if Float754.aarch64FcmpVsF32(0xFF800002, 0xFF800002) then 1 else 0) -- -sNaN -> 1
	local q50b = Neon128.fromU32Lanes(0x3F800000, 0x3F800000, 0xFFC00011, 0x80000000)
	local q50c = Neon128.fromU32Lanes(0x3F800400, 0x7FC00022, 0x3F800000, 0xBF800000)
	local q50d = Neon128.fromU32Lanes(0x00000000, 0x3F7FF800, 0x00000000, 0x00000000)
	local q50Fabd = Neon128.fabd4s(q50b, q50c)
	local q50Sqrt = Neon128.fsqrt4s(q50b)
	local q50Fmls = Neon128.fmls4sLane(q50b, q50c, q50d, 1)
	emitU32(c, q50Fabd.s0); emitU32(c, q50Fabd.s1); emitU32(c, q50Fabd.s2); emitU32(c, q50Fabd.s3)
	emitU32(c, q50Sqrt.s0); emitU32(c, q50Sqrt.s1); emitU32(c, q50Sqrt.s2); emitU32(c, q50Sqrt.s3)
	emitU32(c, q50Fmls.s0); emitU32(c, q50Fmls.s1); emitU32(c, q50Fmls.s2); emitU32(c, q50Fmls.s3)

	-- Case 51: Neon128 `BIF.16B`, `AND`/`ORR`, `UMINV.4S`, `REV64.4S`, `TRN1`/`TRN2`, `ZIP1`/`ZIP2`/`ZIP2.2S`, `FCMGT.2S`
	local q51d = Neon128.fromU32Lanes(0xAAAAAAAA, 0xBBBBBBBB, 0xCCCCCCCC, 0xDDDDDDDD)
	local q51a = Neon128.fromU32Lanes(0x3F800000, 0x40000000, 0x40400000, 0x40800000)
	local q51b = Neon128.fromU32Lanes(0xFFFF0000, 0x3F800000, 0xFFFFFFFF, 0x00000000)
	local q51Bif = Neon128.bif16b(q51d, q51a, q51b)
	local q51AndOrr = Neon128.orr16b(Neon128.and16b(q51d, q51a), q51b)
	local q51Rev = Neon128.rev64_4s(q51a)
	local q51Trn1 = Neon128.trn1_4s(q51a, q51b)
	local q51Trn2 = Neon128.trn2_4s(q51a, q51b)
	local q51Zip1 = Neon128.zip1_4s(q51a, q51b)
	local q51Zip2 = Neon128.zip2_4s(q51a, q51b)
	local q51Zip2_2s = Neon128.zip2_2s(q51a, q51b)
	local q51Gt2s = Neon128.fcmgt2s(q51a, q51b)
	emitU32(c, q51Bif.s0); emitU32(c, q51Bif.s1); emitU32(c, q51Bif.s2); emitU32(c, q51Bif.s3)
	emitU32(c, q51AndOrr.s0); emitU32(c, q51AndOrr.s1); emitU32(c, q51AndOrr.s2); emitU32(c, q51AndOrr.s3)
	emitU32(c, q51Rev.s0); emitU32(c, q51Rev.s1); emitU32(c, q51Rev.s2); emitU32(c, q51Rev.s3)
	emitU32(c, q51Trn1.s0); emitU32(c, q51Trn1.s1); emitU32(c, q51Trn1.s2); emitU32(c, q51Trn1.s3)
	emitU32(c, q51Trn2.s0); emitU32(c, q51Trn2.s1); emitU32(c, q51Trn2.s2); emitU32(c, q51Trn2.s3)
	emitU32(c, q51Zip1.s0); emitU32(c, q51Zip1.s1); emitU32(c, q51Zip1.s2); emitU32(c, q51Zip1.s3)
	emitU32(c, q51Zip2.s0); emitU32(c, q51Zip2.s1); emitU32(c, q51Zip2.s2); emitU32(c, q51Zip2.s3)
	emitU32(c, q51Zip2_2s.s0); emitU32(c, q51Zip2_2s.s1); emitU32(c, q51Zip2_2s.s2); emitU32(c, q51Zip2_2s.s3)
	emitU32(c, q51Gt2s.s0); emitU32(c, q51Gt2s.s1); emitU32(c, q51Gt2s.s2); emitU32(c, q51Gt2s.s3)
	emitU32(c, Neon128.uminv4s(q51a))
	emitU32(c, Neon128.uminv4s(Neon128.fromU32Lanes(0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)))

	-- Case 52: ARMv8 `SCVTF`/`UCVTF`, saturating `FCVTZS W/X`, and `FRINTA`/`FRINTM`/`FRINTP`/`FRINTZ`
	local cvtW: { number } = { 0x00000000, 0x7FFFFFFF, 0x80000000, 0xFFFFFF7F, 0xFFFFFF80, 0xFFFFFFFF }
	for i = 1, #cvtW do
		emitU32(c, Float754.scvtfF32FromI32Bits(cvtW[i]))
		emitU32(c, Float754.ucvtfF32FromU32Bits(cvtW[i]))
	end
	local fcvtzsInputs: { number } = {
		0x80000000, -- -0.0
		0xBE800000, -- -0.25
		0xBF000000, -- -0.5
		0x3F000000, -- +0.5
		0x3FC00000, -- +1.5
		0xC0200000, -- -2.5
		0x4F000000, -- +2^31 (W saturates 0x7FFFFFFF, X exact 0x80000000)
		0xCF000001, -- -2^31 - 256 (W saturates 0x80000000, X exact 0xFFFFFFFF7FFFFF00)
		0x5F000000, -- +2^63 (X saturates 0x7FFFFFFFFFFFFFFF)
		0xFF812345, -- -sNaN (FCVTZS -> 0, FRINT* -> 0xFFC12345)
	}
	for i = 1, #fcvtzsInputs do
		local sv: number = fcvtzsInputs[i]
		local xlo: number, xhi: number = Float754.fcvtzsI64FromF32Bits(sv)
		emitU32(c, Float754.fcvtzsI32FromF32Bits(sv))
		emitU32(c, xlo)
		emitU32(c, xhi)
		emitU32(c, Float754.frintaF32Bits(sv))
		emitU32(c, Float754.frintmF32Bits(sv))
		emitU32(c, Float754.frintpF32Bits(sv))
		emitU32(c, Float754.frintzF32Bits(sv))
	end

	-- Case 53: ARMv8 `FCVT D, S`, `FMUL D`, `UDIV`/`SDIV`/`MUL32`/`MADD32`/`MSUB32`, & NEON int + `FRINT*.2S`
	local fcvtS: { number } = { 0x80000000, 0x00000001, 0x007FFFFF, 0x7F812345, 0xFFC12345 }
	for i = 1, #fcvtS do
		local dlo: number, dhi: number = Float754.fcvtF32ToF64Bits(fcvtS[i])
		emitU32(c, dlo)
		emitU32(c, dhi)
	end
	local m64Pairs: { { number } } = {
		{ 0x00000000, 0x80000000, 0x00000000, 0x7FF00000 }, -- -0 * +Inf -> ARM64 0x7FF80000_00000000
		{ 0x00001111, 0x7FF80000, 0x00002222, 0x7FF00000 }, -- qNaN * sNaN -> sNaN wins
		{ 0x54442D18, 0x400921FB, 0x8B145769, 0x4005BF0A }, -- pi * e
	}
	for i = 1, #m64Pairs do
		local p = m64Pairs[i]
		local rlo: number, rhi: number = Float754.mulF64Bits(p[1], p[2], p[3], p[4])
		emitU32(c, rlo)
		emitU32(c, rhi)
	end
	emitU32(c, Int64.aarch64Udiv32(123, 0))
	emitU32(c, Int64.aarch64Sdiv32(0x80000000, 0xFFFFFFFF))
	emitU32(c, Int64.mul32(0xFFFFFFFF, 0xFFFFFFFF))
	emitU32(c, Int64.madd32(0xDEADBEEF, 0xCAFEBABE, 0x11223344))
	emitU32(c, Int64.msub32(0xDEADBEEF, 0xCAFEBABE, 0x11223344))
	local q53a = Neon128.fromU32Lanes(0xBF000000, 0x3FC00000, 0xDEADBEEF, 0xCAFEBABE)
	local q53b = Neon128.fromU32Lanes(0x00000001, 0xFFFFFFFF, 0x11223344, 0x55667788)
	local q53Fa = Neon128.frinta2s(q53a)
	local q53Fm = Neon128.frintm2s(q53a)
	local q53Fp = Neon128.frintp2s(q53a)
	local q53Fz = Neon128.frintz2s(q53a)
	local q53Cv = Neon128.fcvtzs2s(q53a)
	local q53Sub = Neon128.sub2s(q53a, q53b)
	local q53Max = Neon128.smax2s(q53a, q53b)
	local q53Mul = Neon128.mul2s(q53a, q53b)
	local q53Ush = Neon128.ushll2dFrom2sZero(q53a)
	local q53Mov = Neon128.movi2sLsl24(0xC0)
	local q53Dup = Neon128.dup2sU32(0x12345678)
	emitU32(c, q53Fa.s0); emitU32(c, q53Fa.s1); emitU32(c, q53Fa.s2); emitU32(c, q53Fa.s3)
	emitU32(c, q53Fm.s0); emitU32(c, q53Fm.s1); emitU32(c, q53Fm.s2); emitU32(c, q53Fm.s3)
	emitU32(c, q53Fp.s0); emitU32(c, q53Fp.s1); emitU32(c, q53Fp.s2); emitU32(c, q53Fp.s3)
	emitU32(c, q53Fz.s0); emitU32(c, q53Fz.s1); emitU32(c, q53Fz.s2); emitU32(c, q53Fz.s3)
	emitU32(c, q53Cv.s0); emitU32(c, q53Cv.s1); emitU32(c, q53Cv.s2); emitU32(c, q53Cv.s3)
	emitU32(c, q53Sub.s0); emitU32(c, q53Sub.s1); emitU32(c, q53Sub.s2); emitU32(c, q53Sub.s3)
	emitU32(c, q53Max.s0); emitU32(c, q53Max.s1); emitU32(c, q53Max.s2); emitU32(c, q53Max.s3)
	emitU32(c, q53Mul.s0); emitU32(c, q53Mul.s1); emitU32(c, q53Mul.s2); emitU32(c, q53Mul.s3)
	emitU32(c, q53Ush.s0); emitU32(c, q53Ush.s1); emitU32(c, q53Ush.s2); emitU32(c, q53Ush.s3)
	emitU32(c, q53Mov.s0); emitU32(c, q53Mov.s1); emitU32(c, q53Mov.s2); emitU32(c, q53Mov.s3)
	emitU32(c, q53Dup.s0); emitU32(c, q53Dup.s1); emitU32(c, q53Dup.s2); emitU32(c, q53Dup.s3)

	-- Case 54: ARMv8 64/128-bit `UMULH`, `SMULH`, `BFI X`, `UDIV X`, `SDIV X`
	local i64Pairs: { { number } } = {
		{ 0x00000000, 0x80000000, 0xFFFFFFFF, 0xFFFFFFFF }, -- INT64_MIN & -1
		{ 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF }, -- UINT64_MAX & UINT64_MAX
		{ 0x7FFE86E2, 0x00005E47, 0x00000005, 0x00000002 }, -- minstd_rand Barrett UMULH
		{ 0x76543211, 0xFEDCBA98, 0x00000001, 0x80000001 }, -- full 64-bit BFI + SMULH/UMULH
		{ 0x0000007B, 0x00000000, 0x00000000, 0x00000000 }, -- non-trapping div-by-0
	}
	for i = 1, #i64Pairs do
		local p = i64Pairs[i]
		local alo, ahi, blo, bhi = p[1], p[2], p[3], p[4]
		local uLo, uHi = Int64.umulh64(alo, ahi, blo, bhi)
		local sLo, sHi = Int64.smulh64(alo, ahi, blo, bhi)
		local udLo, udHi = Int64.aarch64Udiv64(alo, ahi, blo, bhi)
		local sdLo, sdHi = Int64.aarch64Sdiv64(alo, ahi, blo, bhi)
		local b1Lo, b1Hi = Int64.bfi64(alo, ahi, blo, bhi, 0x15, 0x15)
		local b2Lo, b2Hi = Int64.bfi64(alo, ahi, blo, bhi, 0x16, 0x2A)
		emitU32(c, uLo); emitU32(c, uHi)
		emitU32(c, sLo); emitU32(c, sHi)
		emitU32(c, udLo); emitU32(c, udHi)
		emitU32(c, sdLo); emitU32(c, sdHi)
		emitU32(c, b1Lo); emitU32(c, b1Hi)
		emitU32(c, b2Lo); emitU32(c, b2Hi)
	end

	-- Case 55: `LibcPure` `memcmp`/`strncmp`/`strlen` unsigned-char (0x80..0xFF), embedded NUL, n=0, & 32B boundary
	local c55Mem = Memory.createLinear(256, 0, 256)
	local c55Buf: buffer = c55Mem.buf
	-- Write "No\0e\xFF" @ 0 and "No\0X\x7F" @ 16
	buffer.writeu8(c55Buf, 0, 78); buffer.writeu8(c55Buf, 1, 111); buffer.writeu8(c55Buf, 2, 0); buffer.writeu8(c55Buf, 3, 101); buffer.writeu8(c55Buf, 4, 0xFF)
	buffer.writeu8(c55Buf, 16, 78); buffer.writeu8(c55Buf, 17, 111); buffer.writeu8(c55Buf, 18, 0); buffer.writeu8(c55Buf, 19, 88); buffer.writeu8(c55Buf, 20, 0x7F)
	emitU32(c, bit32.band(LibcPure.memcmp(c55Mem, 0, 16, 4), 0xFFFFFFFF)) -- embedded NUL: 'e'(101) - 'X'(88) = 13
	emitU32(c, bit32.band(LibcPure.memcmp(c55Mem, 4, 20, 1), 0xFFFFFFFF)) -- unsigned 0xFF - 0x7F = 128
	emitU32(c, bit32.band(LibcPure.memcmp(c55Mem, 0, 16, 0), 0xFFFFFFFF)) -- n=0 -> 0
	-- Write 33-byte strings matching 0..31, differing at byte 32 ('X' vs 'Y')
	for k = 0, 31 do
		buffer.writeu8(c55Buf, 64 + k, 65)
		buffer.writeu8(c55Buf, 128 + k, 65)
	end
	buffer.writeu8(c55Buf, 96, 88); buffer.writeu8(c55Buf, 97, 0)
	buffer.writeu8(c55Buf, 160, 89); buffer.writeu8(c55Buf, 161, 0)
	emitU32(c, LibcPure.strlen(c55Mem, 64)) -- 33
	emitU32(c, bit32.band(LibcPure.strncmp(c55Mem, 64, 128, 32), 0xFFFFFFFF)) -- 0 (32-byte cutoff!)
	emitU32(c, bit32.band(LibcPure.strncmp(c55Mem, 64, 128, 33), 0xFFFFFFFF)) -- -1 (0xFFFFFFFF)
	emitU32(c, bit32.band(LibcPure.strncmp(c55Mem, 64, 128, 0), 0xFFFFFFFF)) -- 0
	emitU32(c, bit32.band(LibcPure.strcmp(c55Mem, 64, 128), 0xFFFFFFFF)) -- -1 (0xFFFFFFFF)

	-- Case 56: ARMv8 `Float64` ALU (`FADD`/`FSUB`/`FDIV`/`FMAXNM`/`FMINNM`/`FCMP`+8preds/`FCSEL`/`SCVTF`/`UCVTF`) & `UMULL`
	local f64Pairs: { { number } } = {
		{ 0x00000000, 0x7FF00000, 0x00000000, 0xFFF00000 }, -- +Inf, -Inf
		{ 0x00000000, 0x7FF00000, 0x00000000, 0x7FF00000 }, -- +Inf, +Inf
		{ 0x00000000, 0x00000000, 0x00000000, 0x00000000 }, -- +0.0, +0.0
		{ 0x00000000, 0x80000000, 0x00000000, 0x00000000 }, -- -0.0, +0.0
		{ 0x00000123, 0x7FF00000, 0x00000ABC, 0xFFF80000 }, -- sNaN_A, -qNaN_B
		{ 0x00000789, 0x7FF80000, 0x00000456, 0xFFF00000 }, -- qNaN_A, -sNaN_B
		{ 0x00000000, 0x3FF80000, 0x00000000, 0xC0020000 }, -- +1.5, -2.25
		{ 0x00000000, 0x3FF00000, 0x00000ABC, 0xFFF80000 }, -- +1.0, -qNaN_B
	}
	for i = 1, #f64Pairs do
		local p = f64Pairs[i]
		local alo, ahi, blo, bhi = p[1], p[2], p[3], p[4]
		local aLo, aHi = Float754.addF64Bits(alo, ahi, blo, bhi)
		local sLo, sHi = Float754.subF64Bits(alo, ahi, blo, bhi)
		local dLo, dHi = Float754.divF64Bits(alo, ahi, blo, bhi)
		local mxLo, mxHi = Float754.aarch64FmaxnmF64Bits(alo, ahi, blo, bhi)
		local mnLo, mnHi = Float754.aarch64FminnmF64Bits(alo, ahi, blo, bhi)
		local gtC = Float754.aarch64FcmpGtF64(alo, ahi, blo, bhi)
		local geC = Float754.aarch64FcmpGeF64(alo, ahi, blo, bhi)
		local ltC = Float754.aarch64FcmpLtF64(alo, ahi, blo, bhi)
		local leC = Float754.aarch64FcmpLeF64(alo, ahi, blo, bhi)
		local eqC = Float754.aarch64FcmpEqF64(alo, ahi, blo, bhi)
		local miC = Float754.aarch64FcmpMiF64(alo, ahi, blo, bhi)
		local plC = Float754.aarch64FcmpPlF64(alo, ahi, blo, bhi)
		local lsC = Float754.aarch64FcmpLsF64(alo, ahi, blo, bhi)
		local pmask: number = (if gtC then 1 else 0)
			+ (if geC then 2 else 0)
			+ (if ltC then 4 else 0)
			+ (if leC then 8 else 0)
			+ (if eqC then 16 else 0)
			+ (if miC then 32 else 0)
			+ (if plC then 64 else 0)
			+ (if lsC then 128 else 0)
		local cgLo, cgHi = Float754.aarch64FcselF64(gtC, alo, ahi, blo, bhi)
		local cmLo, cmHi = Float754.aarch64FcselF64(miC, alo, ahi, blo, bhi)
		emitU32(c, aLo); emitU32(c, aHi)
		emitU32(c, sLo); emitU32(c, sHi)
		emitU32(c, dLo); emitU32(c, dHi)
		emitU32(c, mxLo); emitU32(c, mxHi)
		emitU32(c, mnLo); emitU32(c, mnHi)
		emitU32(c, cgLo); emitU32(c, cgHi)
		emitU32(c, cmLo); emitU32(c, cmHi)
		emitU32(c, pmask)
	end
	local c56CvtW: { number } = { 0, 1, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF }
	for i = 1, #c56CvtW do
		local scLo, scHi = Float754.scvtfF64FromI32Bits(c56CvtW[i])
		local ucLo, ucHi = Float754.ucvtfF64FromU32Bits(c56CvtW[i])
		emitU32(c, scLo); emitU32(c, scHi)
		emitU32(c, ucLo); emitU32(c, ucHi)
	end
	local umPairs: { { number } } = {
		{ 0xFFFFFFFF, 0xFFFFFFFF },
		{ 0xFFFFFFFF, 0x10624DD3 },
		{ 1999, 0x10624DD3 },
		{ 2000, 0x10624DD3 },
	}
	for i = 1, #umPairs do
		local uLo, uHi = Int64.umull32(umPairs[i][1], umPairs[i][2])
		emitU32(c, uLo); emitU32(c, uHi)
	end

	-- Case 57: `LibcPure.memmove` overlapping forward (`dst > src`), backward (`dst < src`), `dst == src`, & `n == 0`
	local c57Mem = Memory.createLinear(256, 0, 256)
	local c57Buf: buffer = c57Mem.buf
	for k = 0, 63 do
		buffer.writeu8(c57Buf, k, bit32.band(k * 7 + 3, 0xFF))
	end
	local c57Fwd: number = LibcPure.memmove(c57Mem, 16, 0, 48)
	emitU32(c, c57Fwd)
	for k = 0, 63 do
		emitU8(c, buffer.readu8(c57Buf, k))
	end
	for k = 0, 63 do
		buffer.writeu8(c57Buf, 128 + k, bit32.band(k * 11 + 5, 0xFF))
	end
	local c57Bwd: number = LibcPure.memmove(c57Mem, 128, 144, 48)
	local c57Same: number = LibcPure.memmove(c57Mem, 128, 128, 48)
	local c57Zero: number = LibcPure.memmove(c57Mem, 132, 128, 0)
	emitU32(c, c57Bwd); emitU32(c, c57Same); emitU32(c, c57Zero)
	for k = 0, 63 do
		emitU8(c, buffer.readu8(c57Buf, 128 + k))
	end

	-- Case 58: ARMv8 `FCVTZU`/`FCVTMU W,S`, Fixed-Point `UCVTF S,W,#fbits`, & NEON `V.2S`/`V.8B` Hash + `FMLS`
	local c58Fcvt: { number } = {
		0x00000000, 0x80000000, 0xBF800000, 0x80000001,
		0x3F7FFFFF, 0x3F800000, 0x4B000001, 0x4F7FFFFF,
		0x4F800000, 0x7F800000, 0xFF800000, 0x7FC01234,
	}
	for i = 1, #c58Fcvt do
		emitU32(c, Float754.fcvtzuU32FromF32Bits(c58Fcvt[i]))
		emitU32(c, Float754.fcvtmuU32FromF32Bits(c58Fcvt[i]))
	end
	local c58Fix: { number } = {
		0x00000000, 0x00000001, 0x3FFFFFFF, 0x40000000,
		0x7FFFFFC0, 0x7FFFFFFF, 0xFFFFFE80, 0xFFFFFFFF,
	}
	for i = 1, #c58Fix do
		emitU32(c, Float754.ucvtfF32FromU32FixedBits(c58Fix[i], 30))
		emitU32(c, Float754.ucvtfF32FromU32FixedBits(c58Fix[i], 1))
		emitU32(c, Float754.ucvtfF32FromU32FixedBits(c58Fix[i], 32))
	end
	local c58Neon: { { number } } = {
		{
			0x4E000000, 0x4EFFFFFF, 0x11223344, 0x55667788,
			0x30800000, 0x30800000, 0x99AABBCC, 0xDDEEFF00,
			0x3F800000, 0x3F800000, 0xCAFEBABE, 0xDEADC0DE,
		},
		{
			0x427FFE00, 0xC27FFE00, 0xDEADBEEF, 0xFEEDFACE,
			0x3F800100, 0x3F800100, 0x12345678, 0x9ABCDEF0,
			0x4E800001, 0x4E800002, 0xAAAA5555, 0xBBBB6666,
		},
	}
	local function emitQ128(q: Neon128.Q128)
		emitU32(c, q.s0); emitU32(c, q.s1); emitU32(c, q.s2); emitU32(c, q.s3)
	end
	for i = 1, #c58Neon do
		local v = c58Neon[i]
		local qa = Neon128.fromU32Lanes(v[1], v[2], v[3], v[4])
		local qb = Neon128.fromU32Lanes(v[5], v[6], v[7], v[8])
		local qacc = Neon128.fromU32Lanes(v[9], v[10], v[11], v[12])
		emitQ128(Neon128.shl2sImm(qa, 13))
		emitQ128(Neon128.eor8b(qa, qb))
		emitQ128(Neon128.mla2s(qacc, qa, qb))
		emitQ128(Neon128.bic2sImm(qa, 0x80000000))
		emitQ128(Neon128.ucvtf2s(qa))
		emitQ128(Neon128.fmls2s(qacc, qa, qb))
	end

	-- Case 59: `LibcPure.{memcpy,memset,memchr}` with embedded NUL, `c > 255` masking, `n == 0`, & guard sentinels
	local c59Mem = Memory.createLinear(256, 0, 256)
	local c59Buf: buffer = c59Mem.buf
	local c59Src: { number } = {
		0x68, 0x74, 0x00, 0x2F, 0x75, 0x67, 0x63, 0x2F, 0xFF, 0x80,
		0x00, 0x7F, 0x2F, 0x00, 0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02,
	}
	for k = 1, #c59Src do
		buffer.writeu8(c59Buf, k - 1, c59Src[k])
	end
	buffer.fill(c59Buf, 64, 0xCC, 24)
	local c59Cpy1: number = LibcPure.memcpy(c59Mem, 66, 0, 20)
	local c59Cpy0: number = LibcPure.memcpy(c59Mem, 70, 0, 0)
	emitU32(c, c59Cpy1); emitU32(c, c59Cpy0)
	for k = 0, 23 do
		emitU8(c, buffer.readu8(c59Buf, 64 + k))
	end
	buffer.fill(c59Buf, 128, 0x33, 24)
	local c59Set1: number = LibcPure.memset(c59Mem, 130, 0x2AB, 16)
	local c59Set0: number = LibcPure.memset(c59Mem, 135, 0x99, 0)
	emitU32(c, c59Set1); emitU32(c, c59Set0)
	for k = 0, 23 do
		emitU8(c, buffer.readu8(c59Buf, 128 + k))
	end
	local c59M1: number = LibcPure.memchr(c59Mem, 0, 0x2F, 20)
	local c59M2: number = LibcPure.memchr(c59Mem, 0, 0x1FF, 20)
	local c59M3: number = LibcPure.memchr(c59Mem, 0, 0x00, 20)
	local c59M4: number = LibcPure.memchr(c59Mem, 4, 0x2F, 16)
	local c59M5: number = LibcPure.memchr(c59Mem, 0, 0x77, 20)
	local c59M6: number = LibcPure.memchr(c59Mem, 0, 0x68, 0)
	emitU32(c, if c59M1 ~= 0 then c59M1 else 0xFFFFFFFF)
	emitU32(c, if c59M2 ~= 0 then c59M2 else 0xFFFFFFFF)
	emitU32(c, if c59M3 ~= 0 then c59M3 else 0xFFFFFFFF)
	emitU32(c, if c59M4 ~= 0 then c59M4 else 0xFFFFFFFF)
	emitU32(c, if c59M5 ~= 0 then c59M5 else 0xFFFFFFFF)
	emitU32(c, if c59M6 ~= 0 then c59M6 else 0xFFFFFFFF)

	-- Case 60: `AArch64Cpu` `ADDS`/`SUBS`/`ANDS` 32/64 NZCV, all 16 `evalCond`, bitfields, `RBIT`/`REV16`/`REV32`/`SMULL`
	local c60Mem = Memory.createLinear(256, 128, 256)
	local c60Cpu = AArch64Cpu.create(c60Mem)
	local c60Conds: { string } = {
		"eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc",
		"hi", "ls", "ge", "lt", "gt", "le", "al", "nv",
	}
	local function evalAll16(cpu: AArch64Cpu.CpuState): number
		local mask: number = 0
		for ci = 1, 16 do
			if AArch64Cpu.evalCond(cpu, c60Conds[ci]) then
				mask = bit32.bor(mask, bit32.lshift(1, ci - 1))
			end
		end
		return mask
	end
	local c60P32: { { number } } = {
		{ 0, 0 }, { 0, 1 }, { 0x7FFFFFFF, 1 }, { 0x80000000, 1 },
		{ 0xFFFFFFFF, 1 }, { 0x80000000, 0x80000000 },
	}
	for i = 1, #c60P32 do
		local pa: number, pb: number = c60P32[i][1], c60P32[i][2]
		emitU32(c, AArch64Cpu.adds32(c60Cpu, pa, pb))
		emitU32(c, AArch64Cpu.getNzcvMask(c60Cpu) + evalAll16(c60Cpu) * 16)
		emitU32(c, AArch64Cpu.subs32(c60Cpu, pa, pb))
		emitU32(c, AArch64Cpu.getNzcvMask(c60Cpu) + evalAll16(c60Cpu) * 16)
		emitU32(c, AArch64Cpu.ands32(c60Cpu, pa, pb))
		emitU32(c, AArch64Cpu.getNzcvMask(c60Cpu))
	end
	local c60P64: { { number } } = {
		{ 0, 0, 0, 0 },
		{ 0, 0, 1, 0 },
		{ 0xFFFFFFFF, 0x7FFFFFFF, 1, 0 },
		{ 0, 0x80000000, 1, 0 },
		{ 0xFFFFFFFF, 0xFFFFFFFF, 1, 0 },
	}
	for i = 1, #c60P64 do
		local p = c60P64[i]
		local al, ah = AArch64Cpu.adds64(c60Cpu, p[1], p[2], p[3], p[4])
		emitU64(c, al, ah); emitU32(c, AArch64Cpu.getNzcvMask(c60Cpu))
		local sl, sh = AArch64Cpu.subs64(c60Cpu, p[1], p[2], p[3], p[4])
		emitU64(c, sl, sh); emitU32(c, AArch64Cpu.getNzcvMask(c60Cpu))
		local nl, nh = AArch64Cpu.ands64(c60Cpu, p[1], p[2], p[3], p[4])
		emitU64(c, nl, nh); emitU32(c, AArch64Cpu.getNzcvMask(c60Cpu))
	end
	local c60ALo: number, c60AHi: number = 0x89ABCDEF, 0xF1234567
	local c60BLo: number, c60BHi: number = 0xFEDCB987, 0x80000001
	emitU32(c, AArch64Cpu.ubfx32(c60ALo, 5, 11))
	emitU32(c, AArch64Cpu.sbfx32(c60ALo, 5, 11))
	emitU32(c, AArch64Cpu.ubfiz32(c60ALo, 7, 9))
	emitU32(c, AArch64Cpu.sbfiz32(c60ALo, 7, 9))
	emitU32(c, AArch64Cpu.bfi32(c60BLo, c60ALo, 4, 12))
	emitU32(c, AArch64Cpu.bfxil32(c60BLo, c60ALo, 4, 12))
	emitU32(c, AArch64Cpu.extr32(c60ALo, c60BLo, 13))
	emitU32(c, AArch64Cpu.rbit32(c60ALo))
	emitU32(c, AArch64Cpu.rev16_32(c60ALo))
	local c60SmLo, c60SmHi = AArch64Cpu.smull32(c60ALo, c60BLo)
	local c60UxLo, c60UxHi = AArch64Cpu.ubfx64(c60ALo, c60AHi, 25, 19)
	local c60SxLo, c60SxHi = AArch64Cpu.sbfx64(c60ALo, c60AHi, 25, 19)
	local c60ExLo, c60ExHi = AArch64Cpu.extr64(c60ALo, c60AHi, c60BLo, c60BHi, 29)
	local c60RbLo, c60RbHi = AArch64Cpu.rbit64(c60ALo, c60AHi)
	local c60RvLo, c60RvHi = AArch64Cpu.rev32_64(c60ALo, c60AHi)
	emitU64(c, c60SmLo, c60SmHi)
	emitU64(c, c60UxLo, c60UxHi)
	emitU64(c, c60SxLo, c60SxHi)
	emitU64(c, c60ExLo, c60ExHi)
	emitU64(c, c60RbLo, c60RbHi)
	emitU64(c, c60RvLo, c60RvHi)

	-- Case 61: `Neon128.cnt8b` + `uaddlv8b` + `cnt16b` + `uaddlv16b` + `bsl16b`/`bic16b`/`cmeq4s`/`add4s`
	local c61A = Neon128.fromU32Lanes(0x89ABCDEF, 0x01234567, 0xFFFFFFFF, 0x80402010)
	local c61B = Neon128.fromU32Lanes(0xFFFFFFFF, 0x01234567, 0x00000001, 0x80402010)
	local c61M = Neon128.fromU32Lanes(0xF0F0F0F0, 0x0F0F0F0F, 0xFFFF0000, 0x0000FFFF)
	local c61Cnt8 = Neon128.cnt8b(c61A)
	local c61Cnt16 = Neon128.cnt16b(c61A)
	emitQ128(c61Cnt8)
	emitQ128(Neon128.uaddlv8b(c61Cnt8))
	emitQ128(c61Cnt16)
	emitQ128(Neon128.uaddlv16b(c61Cnt16))
	emitQ128(Neon128.bsl16b(c61M, c61A, c61B))
	emitQ128(Neon128.bic16b(c61A, c61B))
	emitQ128(Neon128.cmeq4s(c61A, c61B))
	emitQ128(Neon128.add4s(c61A, c61B))

	-- Case 62: `AArch64Cpu` sparse real-RVA ELF page mounting, `.rodata` write-protect trap, & `callLibcPure` 8/8 HLE
	local c62Mem = Memory.createLinear(1024, 512, 1024)
	local c62Cpu = AArch64Cpu.create(c62Mem, nil, nil, 0x60000000)
	AArch64Cpu.mountElfString(c62Cpu, 0x005ADFFC, "AviaryVillage\0", true)
	AArch64Cpu.mountElfU32Words(c62Cpu, 0x005AE010, { 0xDEADBEEF }, true)
	AArch64Cpu.mountElfZeroSpan(c62Cpu, 0x03500000, 32, false)
	emitU32(c, AArch64Cpu.loadU32(c62Cpu, 0x005ADFFE)) -- cross-4K page read: "iary" = 0x79726169
	emitU32(c, AArch64Cpu.loadU32(c62Cpu, 0x005AE010)) -- 0xDEADBEEF
	local roOk, roErr = pcall(function()
		AArch64Cpu.storeU8(c62Cpu, 0x005ADFFC, 0x58)
	end)
	local roTrapped: boolean = (not roOk) and (string.find(tostring(roErr), "FAIL_CLOSED_RODATA_WRITE_PROTECT", 1, true) ~= nil)
	emitU32(c, if roTrapped then 1 else 0)
	emitU32(c, AArch64Cpu.loadU8(c62Cpu, 0x005ADFFC)) -- still 'A' (0x41)
	local umOk, umErr = pcall(function()
		return AArch64Cpu.loadU32(c62Cpu, 0x00123000)
	end)
	local umTrapped: boolean = (not umOk) and (string.find(tostring(umErr), "FAIL_CLOSED_UNMAPPED_ELF_RVA", 1, true) ~= nil)
	emitU32(c, if umTrapped then 1 else 0)
	AArch64Cpu.storeU32(c62Cpu, 0x03500004, 0xCAFEBABE)
	emitU32(c, AArch64Cpu.loadU32(c62Cpu, 0x03500004))
	local sAv: string = "AviaryVillage\0"
	local sCa: string = "Aviary_Carnival\0"
	for k = 1, #sAv do
		buffer.writeu8(c62Mem.buf, k - 1, string.byte(sAv, k))
	end
	for k = 1, #sCa do
		buffer.writeu8(c62Mem.buf, 0x40 + k - 1, string.byte(sCa, k))
	end
	AArch64Cpu.setX(c62Cpu, 0, 0x005ADFFC, 0)
	AArch64Cpu.callLibcPure(c62Cpu, "strlen")
	emitU32(c, AArch64Cpu.getW(c62Cpu, 0)) -- 13
	AArch64Cpu.setX(c62Cpu, 0, 0x60000000, 0)
	AArch64Cpu.setX(c62Cpu, 1, 0x005ADFFC, 0)
	AArch64Cpu.callLibcPure(c62Cpu, "strcmp")
	emitU32(c, AArch64Cpu.getW(c62Cpu, 0)) -- 0
	AArch64Cpu.setX(c62Cpu, 0, 0x60000040, 0)
	AArch64Cpu.setX(c62Cpu, 1, 0x005ADFFC, 0)
	AArch64Cpu.callLibcPure(c62Cpu, "strcmp")
	emitU32(c, AArch64Cpu.getW(c62Cpu, 0)) -- '_' - 'V' = 9
	AArch64Cpu.setX(c62Cpu, 0, 0x60000040, 0)
	AArch64Cpu.setX(c62Cpu, 1, 0x005ADFFC, 0)
	AArch64Cpu.setX(c62Cpu, 2, 6, 0)
	AArch64Cpu.callLibcPure(c62Cpu, "strncmp")
	emitU32(c, AArch64Cpu.getW(c62Cpu, 0)) -- 0
	AArch64Cpu.setX(c62Cpu, 0, 0x60000040, 0)
	AArch64Cpu.setX(c62Cpu, 1, 0x005ADFFC, 0)
	AArch64Cpu.setX(c62Cpu, 2, 7, 0)
	AArch64Cpu.callLibcPure(c62Cpu, "memcmp")
	emitU32(c, AArch64Cpu.getW(c62Cpu, 0)) -- 9
	AArch64Cpu.setX(c62Cpu, 0, 0x005ADFFC, 0)
	AArch64Cpu.setX(c62Cpu, 1, 0x56, 0)
	AArch64Cpu.setX(c62Cpu, 2, 13, 0)
	AArch64Cpu.callLibcPure(c62Cpu, "memchr")
	emitU32(c, AArch64Cpu.getW(c62Cpu, 0)) -- 0x005AE002
	AArch64Cpu.setX(c62Cpu, 0, 0x60000080, 0)
	AArch64Cpu.setX(c62Cpu, 1, 0x005ADFFC, 0)
	AArch64Cpu.setX(c62Cpu, 2, 14, 0)
	AArch64Cpu.callLibcPure(c62Cpu, "memcpy")
	emitU32(c, AArch64Cpu.getW(c62Cpu, 0)) -- 0x60000080
	AArch64Cpu.setX(c62Cpu, 0, 0x60000080, 0)
	AArch64Cpu.setX(c62Cpu, 1, 0x005ADFFC, 0)
	AArch64Cpu.callLibcPure(c62Cpu, "strcmp")
	emitU32(c, AArch64Cpu.getW(c62Cpu, 0)) -- 0
	AArch64Cpu.setX(c62Cpu, 0, 0x03500008, 0)
	AArch64Cpu.setX(c62Cpu, 1, 0x15A, 0)
	AArch64Cpu.setX(c62Cpu, 2, 4, 0)
	AArch64Cpu.callLibcPure(c62Cpu, "memset")
	emitU32(c, AArch64Cpu.getW(c62Cpu, 0)) -- 0x03500008
	emitU32(c, AArch64Cpu.loadU32(c62Cpu, 0x03500008)) -- 0x5A5A5A5A
	AArch64Cpu.setX(c62Cpu, 0, 0x60000082, 0)
	AArch64Cpu.setX(c62Cpu, 1, 0x60000080, 0)
	AArch64Cpu.setX(c62Cpu, 2, 6, 0)
	AArch64Cpu.callLibcPure(c62Cpu, "memmove")
	emitU32(c, AArch64Cpu.loadU32(c62Cpu, 0x60000080)) -- "AvAv" = 0x76417641
	emitU32(c, AArch64Cpu.getHleCount(c62Cpu, "strcmp"))
	emitU32(c, AArch64Cpu.getHleCount(c62Cpu, "strncmp"))
	emitU32(c, AArch64Cpu.getHleCount(c62Cpu, "memcmp"))
	emitU32(c, AArch64Cpu.getHleCount(c62Cpu, "strlen"))
	emitU32(c, AArch64Cpu.getHleCount(c62Cpu, "memchr"))
	emitU32(c, AArch64Cpu.getHleCount(c62Cpu, "memcpy"))
	emitU32(c, AArch64Cpu.getHleCount(c62Cpu, "memset"))
	emitU32(c, AArch64Cpu.getHleCount(c62Cpu, "memmove"))

	-- Case 63: Session-16 64-bit `UCVTF`/`SCVTF` (zero double-rounding), `FCVTZS`/`FCVTZU` f64, `FNMUL`/`FMIN`/`FCVTMS`, & NEON blockers
	local c63U64: { { number } } = {
		{ 0x00000400, 0x80000000 }, -- tie-to-even f64
		{ 0x00000001, 0x80000080 }, -- double-rounding trap for ucvtf s, x -> 0x5F000001
		{ 0x00000001, 0x7FFFFF80 }, -- signed double-rounding trap for scvtf s, x -> 0x5F000000
		{ 0xFFFFFC00, 0xFFFFFFFF }, -- carry into exponent
	}
	for i = 1, #c63U64 do
		local p = c63U64[i]
		local dLo, dHi = Float754.ucvtfF64FromU64Bits(p[1], p[2])
		local sLo, sHi = Float754.scvtfF64FromI64Bits(p[1], p[2])
		emitU64(c, dLo, dHi)
		emitU64(c, sLo, sHi)
		emitU32(c, Float754.ucvtfF32FromU64Bits(p[1], p[2]))
		emitU32(c, Float754.scvtfF32FromI64Bits(p[1], p[2]))
	end
	local c63XLo, c63XHi = Float754.fcvtzsI64FromF64Bits(0x00000000, 0xC3E00000) -- -2^63
	local c63ULo, c63UHi = Float754.fcvtzuU64FromF64Bits(0xFFFFFFFF, 0x43EFFFFF) -- 2^64 - 2048
	emitU64(c, c63XLo, c63XHi)
	emitU64(c, c63ULo, c63UHi)
	emitU32(c, Float754.aarch64FnmulF32Bits(0x7FC00001, 0x3F800000)) -- NaN sign flip -> 0xFFC00001
	emitU32(c, Float754.aarch64FnmulF32Bits(0x00000000, 0x7F800000)) -- 0 * +Inf -> 0xFFC00000
	emitU32(c, Float754.aarch64FminF32Bits(0x80000000, 0x00000000)) -- -0.0
	emitU32(c, Float754.aarch64FmaxF32Bits(0x80000000, 0x00000000)) -- +0.0
	emitU32(c, Float754.fcvtmsI32FromF32Bits(0x80000001)) -- -min_subnormal -> -1 (0xFFFFFFFF)
	emitU32(c, Float754.fcvtauU32FromF32Bits(0x3F000000)) -- +0.5 -> 1
	local c63Qa = Neon128.fromU32Lanes(0xBF800000, 0x80000000, 0x3FC00000, 0x7FC00001)
	local c63Qb = Neon128.fromU32Lanes(0x00000000, 0x00000000, 0x01020304, 0x7FFFFFFF)
	emitQ128(Neon128.cmeqZero2d(c63Qb))
	emitQ128(Neon128.fcmgeZero4s(c63Qa))
	emitQ128(Neon128.rev64_2s(c63Qa))
	emitQ128(Neon128.zip2_2d(c63Qa, c63Qb))
	emitQ128(Neon128.uzp1_4h(c63Qa, c63Qb))
	emitQ128(Neon128.ushll8h_8b(c63Qb, 0))
	emitQ128(Neon128.shll2d_2s(c63Qa))
end

local function emitSectionI(c: Cursor)
	-- Case 64: `AArch64Cpu` indirect `BLR` (`callIndirect`) & external tail-`BR` (`tailCallIndirect`) + fail-closed traps
	local c64Mem = Memory.createLinear(256, 128, 256)
	local c64Cpu = AArch64Cpu.create(c64Mem, nil, nil, 0x60000000)
	local c64SeenBlrLrLo: number = 0
	local c64SeenBlrLrHi: number = 0
	local c64SeenTailLrLo: number = 0
	local c64SeenTailLrHi: number = 0
	AArch64Cpu.registerFunction(c64Cpu, 0x019AA38C, function(st)
		c64SeenBlrLrLo, c64SeenBlrLrHi = AArch64Cpu.getX(st, 30)
		AArch64Cpu.setW(st, 0, (AArch64Cpu.getW(st, 0) + 0x100) % 0x100000000)
	end)
	AArch64Cpu.registerFunctions(c64Cpu, {
		[0x02801E04] = function(st)
			c64SeenTailLrLo, c64SeenTailLrHi = AArch64Cpu.getX(st, 30)
			AArch64Cpu.setW(st, 0, bit32.bxor(AArch64Cpu.getW(st, 0), 0x5A5A))
		end,
	})
	AArch64Cpu.resetIndirectCounters(c64Cpu)
	AArch64Cpu.setX(c64Cpu, 30, 0x7FFF0000, 0)
	AArch64Cpu.setW(c64Cpu, 0, 0x42)
	AArch64Cpu.callIndirect(c64Cpu, 0x019AA38C, 0, 0x016724C0, 0)
	local c64AfterBlrW0: number = AArch64Cpu.getW(c64Cpu, 0)
	AArch64Cpu.setX(c64Cpu, 30, 0x7FFF0000, 0)
	AArch64Cpu.tailCallIndirect(c64Cpu, 0x02801E04, 0)
	local c64AfterTailW0: number = AArch64Cpu.getW(c64Cpu, 0)
	local c64BlrCnt, c64TailCnt, c64JtCnt0 = AArch64Cpu.getIndirectCounts(c64Cpu)
	local blrTrap1Ok, blrTrap1Err = pcall(function()
		AArch64Cpu.callIndirect(c64Cpu, 0x015FEC28, 0, 0x015F9358, 0)
	end)
	local blrTrap2Ok, blrTrap2Err = pcall(function()
		AArch64Cpu.callIndirect(c64Cpu, 0x019AA38C, 1, 0x016724C0, 0)
	end)
	local tailTrap1Ok, tailTrap1Err = pcall(function()
		AArch64Cpu.tailCallIndirect(c64Cpu, 0x00DEAD00, 0)
	end)
	local tailTrap2Ok, tailTrap2Err = pcall(function()
		AArch64Cpu.tailCallIndirect(c64Cpu, 0x02801E04, 2)
	end)
	emitU32(c, c64AfterBlrW0)
	emitU32(c, c64SeenBlrLrLo)
	emitU32(c, c64SeenBlrLrHi)
	emitU32(c, c64AfterTailW0)
	emitU32(c, c64SeenTailLrLo)
	emitU32(c, c64SeenTailLrHi)
	emitU32(c, c64BlrCnt)
	emitU32(c, c64TailCnt)
	emitU32(c, c64JtCnt0)
	emitU32(c, if (not blrTrap1Ok) and string.find(tostring(blrTrap1Err), "FAIL_CLOSED_UNREGISTERED_INDIRECT_TARGET", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not blrTrap2Ok) and string.find(tostring(blrTrap2Err), "FAIL_CLOSED_UNREGISTERED_INDIRECT_TARGET", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not tailTrap1Ok) and string.find(tostring(tailTrap1Err), "FAIL_CLOSED_UNREGISTERED_INDIRECT_TAIL_TARGET", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not tailTrap2Ok) and string.find(tostring(tailTrap2Err), "FAIL_CLOSED_UNREGISTERED_INDIRECT_TAIL_TARGET", 1, true) ~= nil then 1 else 0)

	-- Case 65: `AArch64Cpu.resolveJumpTableTarget` exact BB lookup & fail-closed invalid PC/upper32 traps
	local jtMap: { [number]: number } = table.freeze({
		[0x011855F8] = 2,
		[0x01185608] = 3,
		[0x011856F4] = 18,
	})
	local bb0: number = AArch64Cpu.resolveJumpTableTarget(c64Cpu, 0x011855F8, 0, jtMap)
	local bb1: number = AArch64Cpu.resolveJumpTableTarget(c64Cpu, 0x011856F4, 0, jtMap)
	local jtTrap1Ok, jtTrap1Err = pcall(function()
		return AArch64Cpu.resolveJumpTableTarget(c64Cpu, 0x011855FC, 0, jtMap)
	end)
	local jtTrap2Ok, jtTrap2Err = pcall(function()
		return AArch64Cpu.resolveJumpTableTarget(c64Cpu, 0x011855F8, 1, jtMap)
	end)
	local _, _, c65JtCnt = AArch64Cpu.getIndirectCounts(c64Cpu)
	emitU32(c, bb0)
	emitU32(c, bb1)
	emitU32(c, c65JtCnt)
	emitU32(c, if (not jtTrap1Ok) and string.find(tostring(jtTrap1Err), "FAIL_CLOSED_INVALID_JUMP_TABLE_TARGET", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not jtTrap2Ok) and string.find(tostring(jtTrap2Err), "FAIL_CLOSED_INVALID_JUMP_TABLE_TARGET", 1, true) ~= nil then 1 else 0)
end

local function emitSectionJ(c: Cursor)
	-- Case 66: Deterministic Heap Allocator alloc/free/coalesce/poison/calloc/realloc/aligned/posix_memalign
	local c66Mem = Memory.createLinear(256, 128, 256)
	local c66Cpu = AArch64Cpu.create(c66Mem, nil, nil, 0x60000000)
	AArch64Cpu.enableHeap(c66Cpu, 0x1000)

	AArch64Cpu.setX(c66Cpu, 0, 24, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "malloc")
	local p1: number = AArch64Cpu.getW(c66Cpu, 0) -- 0x68000000
	local p1Poison: number = AArch64Cpu.loadU32(c66Cpu, p1) -- 0xCDCDCDCD

	AArch64Cpu.setX(c66Cpu, 0, 40, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "_Znwm")
	local p2: number = AArch64Cpu.getW(c66Cpu, 0) -- 0x68000020

	AArch64Cpu.setX(c66Cpu, 0, 32, 0)
	AArch64Cpu.setX(c66Cpu, 1, 64, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "_ZnwmSt11align_val_t")
	local p3: number = AArch64Cpu.getW(c66Cpu, 0) -- 0x68000080

	AArch64Cpu.setX(c66Cpu, 0, p2, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "_ZdlPv")
	local p2Freed: number = AArch64Cpu.loadU32(c66Cpu, p2) -- 0xDDDDDDDD

	AArch64Cpu.setX(c66Cpu, 0, p3, 0)
	AArch64Cpu.setX(c66Cpu, 1, 64, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "_ZdlPvSt11align_val_t")

	AArch64Cpu.setX(c66Cpu, 0, 4, 0)
	AArch64Cpu.setX(c66Cpu, 1, 16, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "calloc")
	local c1: number = AArch64Cpu.getW(c66Cpu, 0) -- 0x68000020
	local c1Zero: number = AArch64Cpu.loadU32(c66Cpu, c1) -- 0x00000000

	AArch64Cpu.setX(c66Cpu, 0, 0x80000000, 0)
	AArch64Cpu.setX(c66Cpu, 1, 2, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "calloc")
	local cOv1: number = AArch64Cpu.getW(c66Cpu, 0) -- 0

	AArch64Cpu.setX(c66Cpu, 0, 1, 1)
	AArch64Cpu.setX(c66Cpu, 1, 2, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "calloc")
	local cOv2: number = AArch64Cpu.getW(c66Cpu, 0) -- 0

	AArch64Cpu.storeU32(c66Cpu, p1, 0x11223344)
	AArch64Cpu.storeU32(c66Cpu, p1 + 4, 0x55667788)
	AArch64Cpu.setX(c66Cpu, 0, p1, 0)
	AArch64Cpu.setX(c66Cpu, 1, 80, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "realloc")
	local r1: number = AArch64Cpu.getW(c66Cpu, 0) -- 0x68000060
	local r1W0: number = AArch64Cpu.loadU32(c66Cpu, r1) -- 0x11223344
	local r1W1: number = AArch64Cpu.loadU32(c66Cpu, r1 + 4) -- 0x55667788
	local r1Tail: number = AArch64Cpu.loadU32(c66Cpu, r1 + 24) -- 0xCDCDCDCD
	local p1Freed: number = AArch64Cpu.loadU32(c66Cpu, p1) -- 0xDDDDDDDD

	local slotVa: number = 0x60000020
	AArch64Cpu.storeU64(c66Cpu, slotVa, 0xDEADBEEF, 0)
	AArch64Cpu.setX(c66Cpu, 0, slotVa, 0)
	AArch64Cpu.setX(c66Cpu, 1, 64, 0)
	AArch64Cpu.setX(c66Cpu, 2, 16, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "posix_memalign")
	local pmRcOk: number = AArch64Cpu.getW(c66Cpu, 0) -- 0
	local pmPtr: number = AArch64Cpu.loadU32(c66Cpu, slotVa) -- 0x68000000

	AArch64Cpu.setX(c66Cpu, 0, slotVa, 0)
	AArch64Cpu.setX(c66Cpu, 1, 24, 0)
	AArch64Cpu.setX(c66Cpu, 2, 16, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "posix_memalign")
	local pmRcBad: number = AArch64Cpu.getW(c66Cpu, 0) -- 22 (EINVAL)
	local pmPtrKept: number = AArch64Cpu.loadU32(c66Cpu, slotVa) -- 0x68000000

	AArch64Cpu.setX(c66Cpu, 0, c1, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "free")
	AArch64Cpu.setX(c66Cpu, 0, r1, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "free")
	AArch64Cpu.setX(c66Cpu, 0, pmPtr, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "free")
	local st = AArch64Cpu.getHeapStats(c66Cpu)

	emitU32(c, p1); emitU32(c, p1Poison); emitU32(c, p2); emitU32(c, p3); emitU32(c, p2Freed)
	emitU32(c, c1); emitU32(c, c1Zero); emitU32(c, cOv1); emitU32(c, cOv2)
	emitU32(c, r1); emitU32(c, r1W0); emitU32(c, r1W1); emitU32(c, r1Tail); emitU32(c, p1Freed)
	emitU32(c, pmRcOk); emitU32(c, pmPtr); emitU32(c, pmRcBad); emitU32(c, pmPtrKept)
	emitU32(c, st.allocCount); emitU32(c, st.freeCount); emitU32(c, st.liveBlockCount)
	emitU32(c, st.liveBytes); emitU32(c, st.peakLiveBytes); emitU32(c, st.coalesceCount)
	emitU32(c, st.freeChunkCount); emitU32(c, st.largestFreeChunk)

	-- Case 67: Fail-closed double-free, wild-free, interior-free, arena-free, bad-align, & throwing-new OOM traps
	AArch64Cpu.setX(c66Cpu, 0, 64, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "_Znwm")
	local b1: number = AArch64Cpu.getW(c66Cpu, 0)

	local tIntOk, tIntErr = pcall(function()
		AArch64Cpu.setX(c66Cpu, 0, b1 + 8, 0)
		AArch64Cpu.callHeapHle(c66Cpu, "_ZdlPv")
	end)
	local tWildOk, tWildErr = pcall(function()
		AArch64Cpu.setX(c66Cpu, 0, 0x68000200, 0)
		AArch64Cpu.callHeapHle(c66Cpu, "free")
	end)
	local tArenaOk, tArenaErr = pcall(function()
		AArch64Cpu.setX(c66Cpu, 0, 0x60000000, 0)
		AArch64Cpu.callHeapHle(c66Cpu, "free")
	end)
	AArch64Cpu.setX(c66Cpu, 0, b1, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "free")
	local tDblOk, tDblErr = pcall(function()
		AArch64Cpu.setX(c66Cpu, 0, b1, 0)
		AArch64Cpu.callHeapHle(c66Cpu, "free")
	end)
	local tOomOk, tOomErr = pcall(function()
		AArch64Cpu.setX(c66Cpu, 0, 0x2000, 0)
		AArch64Cpu.callHeapHle(c66Cpu, "_Znwm")
	end)
	local tAlignOk, tAlignErr = pcall(function()
		AArch64Cpu.setX(c66Cpu, 0, 32, 0)
		AArch64Cpu.setX(c66Cpu, 1, 24, 0)
		AArch64Cpu.callHeapHle(c66Cpu, "_ZnwmSt11align_val_t")
	end)
	AArch64Cpu.setX(c66Cpu, 0, 0x2000, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "malloc")
	local mOom: number = AArch64Cpu.getW(c66Cpu, 0) -- 0
	AArch64Cpu.setX(c66Cpu, 0, 0x2000, 0)
	AArch64Cpu.callHeapHle(c66Cpu, "_ZnwmRKSt9nothrow_t")
	local ntOom: number = AArch64Cpu.getW(c66Cpu, 0) -- 0

	emitU32(c, if (not tIntOk) and string.find(tostring(tIntErr), "FAIL_CLOSED_HEAP_INVALID_OR_DOUBLE_FREE", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not tWildOk) and string.find(tostring(tWildErr), "FAIL_CLOSED_HEAP_INVALID_OR_DOUBLE_FREE", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not tArenaOk) and string.find(tostring(tArenaErr), "FAIL_CLOSED_HEAP_INVALID_OR_DOUBLE_FREE", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not tDblOk) and string.find(tostring(tDblErr), "FAIL_CLOSED_HEAP_INVALID_OR_DOUBLE_FREE", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not tOomOk) and string.find(tostring(tOomErr), "FAIL_CLOSED_HEAP_OOM", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not tAlignOk) and string.find(tostring(tAlignErr), "FAIL_CLOSED_HEAP_BAD_ALIGN", 1, true) ~= nil then 1 else 0)
	emitU32(c, mOom)
	emitU32(c, ntOom)
end

local function emitSectionK(c: Cursor)
	-- Case 68: `AArch64Cpu` forbiddenElfSpan external `.got`/`.got.plt` traps, safe `.got` reads, & `.got` write-protect
	local c68Mem = Memory.createLinear(256, 128, 256)
	local c68Cpu = AArch64Cpu.create(c68Mem, nil, nil, 0x60000000)
	AArch64Cpu.mountElfZeroSpan(c68Cpu, 0x02DEF000, 4096, false)
	AArch64Cpu.storeU64(c68Cpu, 0x02DEFB08, 0x03169CE8, 0) -- safe R_AARCH64_RELATIVE slot
	AArch64Cpu.storeU64(c68Cpu, 0x02DEF430, 0x02C60A10, 0) -- safe defined internal GLOB_DAT slot
	AArch64Cpu.storeU64(c68Cpu, 0x02DEF450, 0xBAD0BEEF, 0) -- SHN_UNDEF external GOT slot sentinel
	c68Cpu.elfReadOnlyPages[0x02DEF000] = true
	AArch64Cpu.mountElfZeroSpan(c68Cpu, 0x02DF4000, 4096, true)
	AArch64Cpu.registerForbiddenElfSpan(c68Cpu, 0x02DEF450, 0x02DEF458, "_ZSt7nothrow")
	AArch64Cpu.registerForbiddenElfSpan(c68Cpu, 0x02DF48C0, 0x02DF6530, ".got.plt")

	local safeRelLo, safeRelHi = AArch64Cpu.loadU64(c68Cpu, 0x02DEFB08)
	local safeGlobLo, safeGlobHi = AArch64Cpu.loadU64(c68Cpu, 0x02DEF430)

	local f1Ok, f1Err = pcall(function()
		return AArch64Cpu.loadU64(c68Cpu, 0x02DEF450)
	end)
	local f2Ok, f2Err = pcall(function()
		return AArch64Cpu.loadU8(c68Cpu, 0x02DEF457)
	end)
	local f3Ok, f3Err = pcall(function()
		return AArch64Cpu.loadU32(c68Cpu, 0x02DEF44E)
	end)
	local f4Ok, f4Err = pcall(function()
		return AArch64Cpu.loadU64(c68Cpu, 0x02DF48C0)
	end)
	local ro1Ok, ro1Err = pcall(function()
		AArch64Cpu.storeU64(c68Cpu, 0x02DEFB08, 0, 0)
	end)
	local ro2Ok, ro2Err = pcall(function()
		AArch64Cpu.storeU8(c68Cpu, 0x02DEF000, 1)
	end)

	AArch64Cpu.clearForbiddenElfSpans(c68Cpu)
	local afterClrLo, afterClrHi = AArch64Cpu.loadU64(c68Cpu, 0x02DEF450)

	emitU64(c, safeRelLo, safeRelHi)
	emitU64(c, safeGlobLo, safeGlobHi)
	emitU32(c, if (not f1Ok) and string.find(tostring(f1Err), "FAIL_CLOSED_EXTERNAL_GOT_LOAD", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not f2Ok) and string.find(tostring(f2Err), "FAIL_CLOSED_EXTERNAL_GOT_LOAD", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not f3Ok) and string.find(tostring(f3Err), "FAIL_CLOSED_EXTERNAL_GOT_LOAD", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not f4Ok) and string.find(tostring(f4Err), "FAIL_CLOSED_EXTERNAL_GOT_LOAD", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not ro1Ok) and string.find(tostring(ro1Err), "FAIL_CLOSED_RODATA_WRITE_PROTECT", 1, true) ~= nil then 1 else 0)
	emitU32(c, if (not ro2Ok) and string.find(tostring(ro2Err), "FAIL_CLOSED_RODATA_WRITE_PROTECT", 1, true) ~= nil then 1 else 0)
	emitU64(c, afterClrLo, afterClrHi)

	-- Case 69: `AArch64Cpu.nativeAssertTrap` fail-closed crash trap & `assertTrapCount` telemetry
	local cnt0: number = AArch64Cpu.getAssertTrapCount(c68Cpu)
	local a1Ok, a1Err = pcall(function()
		AArch64Cpu.nativeAssertTrap(c68Cpu, 0x00F9B840, "TGC_ASSERT_PTHREAD_KILL_ABORT")
	end)
	local cnt1: number = AArch64Cpu.getAssertTrapCount(c68Cpu)
	local a2Ok, a2Err = pcall(function()
		AArch64Cpu.nativeAssertTrap(c68Cpu, 0x00CE56E4, "_ZNSt6__ndk122__libcpp_verbose_abortEPKcz")
	end)
	local cnt2: number = AArch64Cpu.getAssertTrapCount(c68Cpu)
	AArch64Cpu.resetAssertTrapCount(c68Cpu)
	local cnt3: number = AArch64Cpu.getAssertTrapCount(c68Cpu)

	local a1S: string = tostring(a1Err)
	local a2S: string = tostring(a2Err)
	local a1Match: boolean = (not a1Ok)
		and string.find(a1S, "FAIL_CLOSED_NATIVE_ASSERT_TRAP", 1, true) ~= nil
		and string.find(a1S, "TGC_ASSERT_PTHREAD_KILL_ABORT", 1, true) ~= nil
		and string.find(a1S, "0x00F9B840", 1, true) ~= nil
	local a2Match: boolean = (not a2Ok)
		and string.find(a2S, "FAIL_CLOSED_NATIVE_ASSERT_TRAP", 1, true) ~= nil
		and string.find(a2S, "_ZNSt6__ndk122__libcpp_verbose_abortEPKcz", 1, true) ~= nil
		and string.find(a2S, "0x00CE56E4", 1, true) ~= nil

	emitU32(c, cnt0)
	emitU32(c, if a1Match then 1 else 0)
	emitU32(c, cnt1)
	emitU32(c, if a2Match then 1 else 0)
	emitU32(c, cnt2)
	emitU32(c, cnt3)
end

local function emitSectionL(c: Cursor)
	local function emitQ128(q: Neon128.Q128)
		emitU32(c, q.s0)
		emitU32(c, q.s1)
		emitU32(c, q.s2)
		emitU32(c, q.s3)
	end

	-- Case 70: Session-20 NEON FP16<->FP32 (FCVTN/FCVTL), TBL, LD1R, LD2, UMAXV, ADDV, XTN, USRA, USHL/SSHL, BIT/BIF.8B, UZP2, FCVT{P,A}
	local q0 = Neon128.fromU32Lanes(0x3F800000, 0x477FEFFF, 0x477FF000, 0x33000001)
	local q1 = Neon128.fromU32Lanes(0x3F000000, 0xFFC05678, 0x7F802000, 0x80000000)
	local q2 = Neon128.fromU32Lanes(0x00010203, 0x1E1F20FF, 0xFE04FC08, 0x807F0020)
	local q3 = Neon128.fromU32Lanes(0x80000001, 0x7FFFFFFF, 0x00000003, 0xFEDCBA98)
	local qHalf = Neon128.fcvtn2_8h_4s(Neon128.fcvtn4h_4s(q0), q1)
	emitQ128(qHalf)
	emitQ128(Neon128.fcvtl4s_4h(qHalf))
	emitQ128(Neon128.fcvtl2_4s_8h(qHalf))
	emitQ128(Neon128.tbl2_8b(q0, q1, q2))
	emitQ128(Neon128.tbl2_16b(q0, q1, q2))
	emitQ128(Neon128.umaxv8b(q2))
	emitQ128(Neon128.addv4s(q3))
	emitQ128(Neon128.xtn2_16b_8h(Neon128.xtn8b_8h(q2), q3))
	emitQ128(Neon128.usra2s(q0, q3, 16))
	emitQ128(Neon128.ushl4s(q3, q2))
	emitQ128(Neon128.sshl4s(q3, q2))
	emitQ128(Neon128.bit8b(q0, q1, q2))
	emitQ128(Neon128.bif8b(q0, q1, q2))
	emitQ128(Neon128.uzp2_4s(q0, q1))
	emitQ128(Neon128.uzp1_8h(q2, q3))
	emitQ128(Neon128.sshll2_4s_8h(q3, 3))
	local c70Mem = Memory.createLinear(512, 256, 512)
	local c70Cpu = AArch64Cpu.create(c70Mem, nil, nil, 0x60000000)
	AArch64Cpu.storeQ128(c70Cpu, 0x60000000, q0)
	AArch64Cpu.storeQ128(c70Cpu, 0x60000010, q1)
	AArch64Cpu.storeU32(c70Cpu, 0x60000020, 0x3C003800)
	AArch64Cpu.ld1r(c70Cpu, 0, 0x60000020, "4s")
	AArch64Cpu.ldStruct(c70Cpu, 1, 2, 0, 0, 2, 0x60000000, "4s")
	AArch64Cpu.setH(c70Cpu, 3, AArch64Cpu.loadU16(c70Cpu, 0x60000022))
	emitQ128(AArch64Cpu.getQ(c70Cpu, 0))
	emitQ128(AArch64Cpu.getQ(c70Cpu, 1))
	emitQ128(AArch64Cpu.getQ(c70Cpu, 2))
	emitU32(c, AArch64Cpu.getH(c70Cpu, 3))
	local puLo, puHi = Float754.fcvtpuU64FromF32Bits(0x3F400000) -- ceil(0.75) = 1
	local auLo, auHi = Float754.fcvtauU64FromF64Bits(0x00000000, 0x40040000) -- round_away(2.5) = 3
	emitU64(c, puLo, puHi)
	emitU64(c, auLo, auHi)
	emitU32(c, Float754.fcvtpsI32FromF32Bits(0xBF000000)) -- ceil(-0.5) = 0
	emitU32(c, Float754.fcvtasI32FromF64Bits(0x00000000, 0xBFF80000)) -- round_away(-1.5) = -2
	emitU32(c, Float754.ucvtfF32FromU32FixedBits(0x00018000, 16)) -- 1.5f
	local sfLo, sfHi = Float754.scvtfF64FromI32FixedBits(0xFFFFFF00, 8) -- -1.0
	emitU64(c, sfLo, sfHi)

	-- Case 71: Session-20 Exact fmodf/fmod, libc++ __next_prime, std::align, & 11 Pure C-String HLEs + 7 Forbidden Traps
	emitU32(c, LibcPure.fmodfBits(0xC0A00000, 0x40000000)) -- -5 % 2 = -1
	emitU32(c, LibcPure.fmodfBits(0x7F000000, 0x00800001)) -- huge gap = 0x00000001
	local fm1L, fm1H = LibcPure.fmodBits(0x00000000, 0xC0140000, 0x00000000, 0x40000000) -- -5.0 % 2.0 = -1.0
	local fm2L, fm2H = LibcPure.fmodBits(0x00000000, 0x7FE00000, 0x00000003, 0x00000000) -- 2^1023 % (3*min_sub)
	local fm3L, fm3H = LibcPure.fmodBits(0x00000000, 0x00100000, 0xFFFFFFFF, 0x000FFFFF) -- min_norm % max_sub = min_sub
	local fm4L, fm4H = LibcPure.fmodBits(0x00000011, 0x7FF80000, 0x00000022, 0x7FF00000) -- qNaN vs sNaN -> sNaN quietized
	emitU64(c, fm1L, fm1H); emitU64(c, fm2L, fm2H); emitU64(c, fm3L, fm3H); emitU64(c, fm4L, fm4H)

	local primeIn: { { number } } = {
		{ 0, 0 }, { 1, 0 }, { 2, 0 }, { 17, 0 }, { 211, 0 }, { 212, 0 }, { 1000, 0 }, { 0, 1 },
	}
	for i = 1, #primeIn do
		local pL, pH = AArch64Cpu.libcxxNextPrime64(primeIn[i][1], primeIn[i][2])
		emitU64(c, pL, pH)
	end
	local ovOk, ovErr = pcall(function()
		return AArch64Cpu.libcxxNextPrime64(0xFFFFFFC6, 0xFFFFFFFF)
	end)
	emitU32(c, if (not ovOk) and string.find(tostring(ovErr), "FAIL_CLOSED_NEXT_PRIME_OVERFLOW", 1, true) ~= nil then 1 else 0)

	AArch64Cpu.storeU64(c70Cpu, 0x60000040, 0x60000003, 0)
	AArch64Cpu.storeU64(c70Cpu, 0x60000048, 64, 0)
	AArch64Cpu.setX(c70Cpu, 0, 16, 0); AArch64Cpu.setX(c70Cpu, 1, 32, 0)
	AArch64Cpu.setX(c70Cpu, 2, 0x60000040, 0); AArch64Cpu.setX(c70Cpu, 3, 0x60000048, 0)
	AArch64Cpu.callAlgoHle(c70Cpu, "_ZNSt6__ndk15alignEmmRPvRm")
	local alRetL, alRetH = AArch64Cpu.getX(c70Cpu, 0)
	local alSpL, alSpH = AArch64Cpu.loadU64(c70Cpu, 0x60000048)
	emitU64(c, alRetL, alRetH)
	emitU64(c, alSpL, alSpH)
	-- Align failure (needs 64B alignment from +1 -> +63 + 32 > 64)
	AArch64Cpu.storeU64(c70Cpu, 0x60000040, 0x60000001, 0)
	AArch64Cpu.storeU64(c70Cpu, 0x60000048, 64, 0)
	AArch64Cpu.setX(c70Cpu, 0, 64, 0); AArch64Cpu.setX(c70Cpu, 1, 32, 0)
	AArch64Cpu.setX(c70Cpu, 2, 0x60000040, 0); AArch64Cpu.setX(c70Cpu, 3, 0x60000048, 0)
	AArch64Cpu.callAlgoHle(c70Cpu, "_ZNSt6__ndk15alignEmmRPvRm")
	local alFailL, alFailH = AArch64Cpu.getX(c70Cpu, 0)
	emitU64(c, alFailL, alFailH)

	-- 11 pure C-string HLEs
	local function wCstr(va: number, s: string)
		for k = 1, #s do AArch64Cpu.storeU8(c70Cpu, va + k - 1, string.byte(s, k)) end
		AArch64Cpu.storeU8(c70Cpu, va + #s, 0)
	end
	wCstr(0x60000080, "alpha=beta=gamma")
	wCstr(0x600000A0, "beta=")
	wCstr(0x600000B0, "ahpl")
	wCstr(0x600000C0, "=")
	wCstr(0x600000D0, "b=")
	wCstr(0x600000E0, "sky")
	wCstr(0x600000F0, "_v6!")
	AArch64Cpu.setX(c70Cpu, 0, 0x60000100, 0); AArch64Cpu.setX(c70Cpu, 1, 0x600000E0, 0); AArch64Cpu.callAlgoHle(c70Cpu, "strcpy")
	AArch64Cpu.setX(c70Cpu, 0, 0x60000100, 0); AArch64Cpu.setX(c70Cpu, 1, 0x600000F0, 0); AArch64Cpu.callAlgoHle(c70Cpu, "strcat")
	AArch64Cpu.setX(c70Cpu, 0, 0x60000100, 0); AArch64Cpu.setX(c70Cpu, 1, 0x600000F0, 0); AArch64Cpu.setX(c70Cpu, 2, 2, 0); AArch64Cpu.callAlgoHle(c70Cpu, "strncat")
	AArch64Cpu.setX(c70Cpu, 0, 0x60000120, 0); AArch64Cpu.setX(c70Cpu, 1, 0x60000100, 0); AArch64Cpu.setX(c70Cpu, 2, 12, 0); AArch64Cpu.callAlgoHle(c70Cpu, "strncpy")
	for k = 0, 11 do emitU8(c, AArch64Cpu.loadU8(c70Cpu, 0x60000120 + k)) end -- "sky_v6!_v\0\0\0"
	AArch64Cpu.setX(c70Cpu, 0, 0x60000080, 0); AArch64Cpu.setX(c70Cpu, 1, 61, 0); AArch64Cpu.callAlgoHle(c70Cpu, "strchr")
	emitU32(c, AArch64Cpu.getW(c70Cpu, 0) - 0x60000080) -- 5
	AArch64Cpu.setX(c70Cpu, 0, 0x60000080, 0); AArch64Cpu.setX(c70Cpu, 1, 61, 0); AArch64Cpu.callAlgoHle(c70Cpu, "strrchr")
	emitU32(c, AArch64Cpu.getW(c70Cpu, 0) - 0x60000080) -- 10
	AArch64Cpu.setX(c70Cpu, 0, 0x60000080, 0); AArch64Cpu.setX(c70Cpu, 1, 0x600000A0, 0); AArch64Cpu.callAlgoHle(c70Cpu, "strstr")
	emitU32(c, AArch64Cpu.getW(c70Cpu, 0) - 0x60000080) -- 6
	AArch64Cpu.setX(c70Cpu, 0, 0x60000080, 0); AArch64Cpu.setX(c70Cpu, 1, 8, 0); AArch64Cpu.callAlgoHle(c70Cpu, "strnlen")
	emitU32(c, AArch64Cpu.getW(c70Cpu, 0)) -- 8
	AArch64Cpu.setX(c70Cpu, 0, 0x60000080, 0); AArch64Cpu.setX(c70Cpu, 1, 0x600000B0, 0); AArch64Cpu.callAlgoHle(c70Cpu, "strspn")
	emitU32(c, AArch64Cpu.getW(c70Cpu, 0)) -- 5
	AArch64Cpu.setX(c70Cpu, 0, 0x60000080, 0); AArch64Cpu.setX(c70Cpu, 1, 0x600000C0, 0); AArch64Cpu.callAlgoHle(c70Cpu, "strcspn")
	emitU32(c, AArch64Cpu.getW(c70Cpu, 0)) -- 5
	AArch64Cpu.setX(c70Cpu, 0, 0x60000080, 0); AArch64Cpu.setX(c70Cpu, 1, 0x600000D0, 0); AArch64Cpu.callAlgoHle(c70Cpu, "strpbrk")
	emitU32(c, AArch64Cpu.getW(c70Cpu, 0) - 0x60000080) -- 5
	local fbAll = 1
	for _, fSym in { "__cxa_guard_acquire", "__cxa_atexit", "snprintf", "sincosf", "sinf", "expf", "powf" } do
		local ok, err = pcall(function()
			AArch64Cpu.callAlgoHle(c70Cpu, fSym)
		end)
		if ok or string.find(tostring(err), "FAIL_CLOSED_UNSUPPORTED_ALGO_HLE", 1, true) == nil then
			fbAll = 0
		end
	end
	emitU32(c, fbAll)
end

local function emitSectionM(c: Cursor)
	local function emitQ128(q: Neon128.Q128)
		emitU32(c, q.s0)
		emitU32(c, q.s1)
		emitU32(c, q.s2)
		emitU32(c, q.s3)
	end

	-- Case 72: Session-21 Complete Pure ARM64/NEON ISA Tail (29 mnemonics + 5 operand patterns)
	local q0 = Neon128.fromU32Lanes(0x3FC00000, 0xC0200000, 0x80000000, 0x7FFFFFFF)
	local q1 = Neon128.fromU32Lanes(0x00000000, 0x40040000, 0x00000000, 0xBFF80000)
	local q2 = Neon128.fromU32Lanes(0x807F01FE, 0xFF008001, 0x80007FFF, 0x0001FFFF)
	local q3 = Neon128.fromU32Lanes(0x01020304, 0xFEFDFCFB, 0x7FFF8000, 0xFFFF0001)

	emitQ128(Neon128.ssra4s(Neon128.ushr4s(q0, 5), q1, 4))
	emitQ128(Neon128.sshr4s(q0, 3))
	emitQ128(Neon128.umlal4s(Neon128.saddw4s(q0, q2), q2, q3))
	emitQ128(Neon128.umlal2_4s(Neon128.uaddw4s(q0, q2), q2, q3))
	emitQ128(Neon128.uaddw2_4s(q0, q2))
	emitQ128(Neon128.sqxtn2_8h_4s(Neon128.sqxtn4h_4s(q0), q1))
	emitQ128(Neon128.sqxtun2_8h_4s(Neon128.sqxtun4h_4s(q0), q1))
	emitQ128(Neon128.uqsub16b(q2, q3))
	emitQ128(Neon128.smax4s(q0, q1))
	emitQ128(Neon128.smin4s(q0, q1))
	emitQ128(Neon128.umax4s(q0, q1))
	emitQ128(Neon128.umin4s(q0, q1))
	emitQ128(Neon128.umaxp16b(q2, q3))
	emitQ128(Neon128.uminp4s(q0, q1))
	emitQ128(Neon128.uminv16b(q2))
	emitQ128(Neon128.uminv4sQ(q0))
	local apLo, apHi = Neon128.addpScalar2d(q0)
	emitU64(c, apLo, apHi)
	emitQ128(Neon128.addp4s(q0, q1))
	emitQ128(Neon128.abs4s(q0))
	emitQ128(Neon128.sabd8h(q2, q3))
	emitQ128(Neon128.cmtst4s(q0, q1))
	emitQ128(Neon128.cmleZero2d(q1))
	emitQ128(Neon128.facgt4s(q0, q1))
	emitQ128(Neon128.dup2dLane(q1, 1))
	local faLo, faHi = Neon128.faddpScalar2d(q1)
	emitU64(c, faLo, faHi)
	emitQ128(Neon128.frintx4s(q0))
	emitQ128(Neon128.fcvtzsFixed2s(q0, 4))
	emitQ128(Neon128.fcvtzuFixed4s(q0, 4))
	emitU32(c, Float754.fcvtzsI32FromF32FixedBits(0x3FC00000, 8)) -- 384
	emitU32(c, Float754.fcvtzuU32FromF32FixedBits(0xC0200000, 8)) -- 0
	local fsLo, fsHi = Float754.fcvtzsI64FromF64FixedBits(0x00000000, 0xBFF80000, 12) -- -6144
	local fuLo, fuHi = Float754.fcvtzuU64FromF64FixedBits(0x00000000, 0x40040000, 12) -- 10240
	emitU64(c, fsLo, fsHi)
	emitU64(c, fuLo, fuHi)

	local c72Mem = Memory.createLinear(1024, 256, 1024)
	local c72Cpu = AArch64Cpu.create(c72Mem, nil, nil, 0x60000000)
	AArch64Cpu.setQ(c72Cpu, 0, q0)
	AArch64Cpu.setQ(c72Cpu, 1, q1)
	AArch64Cpu.setQ(c72Cpu, 2, q2)
	AArch64Cpu.stStruct(c72Cpu, 0, 1, 0, 0, 2, 0x60000000, "4s")
	AArch64Cpu.stStructLane(c72Cpu, 0, 1, 2, 0, 3, 0x60000020, 4, 1)
	for k = 0, 43 do
		emitU8(c, AArch64Cpu.loadU8(c72Cpu, 0x60000000 + k))
	end

	-- Case 73: Session-21 Single-Threaded Itanium Guard, LIFO __cxa_atexit, wmemchr, atoi/atol/atoll, & BRK #1 Trap
	local gVa: number = 0x60000100
	for k = 0, 7 do AArch64Cpu.storeU8(c72Cpu, gVa + k, 0) end
	AArch64Cpu.setX(c72Cpu, 0, gVa, 0); AArch64Cpu.callV7AbiHle(c72Cpu, "__cxa_guard_acquire")
	emitU32(c, AArch64Cpu.getW(c72Cpu, 0)) -- 1 (cold)
	emitU8(c, AArch64Cpu.loadU8(c72Cpu, gVa)); emitU8(c, AArch64Cpu.loadU8(c72Cpu, gVa + 1)) -- 0, 1
	local gRecOk, gRecErr = pcall(function()
		AArch64Cpu.setX(c72Cpu, 0, gVa, 0); AArch64Cpu.callV7AbiHle(c72Cpu, "__cxa_guard_acquire")
	end)
	emitU32(c, if (not gRecOk) and string.find(tostring(gRecErr), "FAIL_CLOSED_CXA_GUARD_RECURSIVE_INIT", 1, true) ~= nil then 1 else 0)
	AArch64Cpu.setX(c72Cpu, 0, gVa, 0); AArch64Cpu.callV7AbiHle(c72Cpu, "__cxa_guard_release")
	emitU8(c, AArch64Cpu.loadU8(c72Cpu, gVa)); emitU8(c, AArch64Cpu.loadU8(c72Cpu, gVa + 1)) -- 1, 0
	AArch64Cpu.setX(c72Cpu, 0, gVa, 0); AArch64Cpu.callV7AbiHle(c72Cpu, "__cxa_guard_acquire")
	emitU32(c, AArch64Cpu.getW(c72Cpu, 0)) -- 0 (warm)

	local lifoOrder: { number } = {}
	AArch64Cpu.registerFunction(c72Cpu, 0x00DD8958, function(st)
		local objLo, _ = AArch64Cpu.getX(st, 0)
		table.insert(lifoOrder, AArch64Cpu.loadU32(st, objLo))
	end)
	local tags: { number } = { 0x11110001, 0x22220002, 0x33330003 }
	for idx = 1, 3 do
		local ova: number = 0x60000120 + (idx - 1) * 4
		AArch64Cpu.storeU32(c72Cpu, ova, tags[idx])
		AArch64Cpu.setX(c72Cpu, 0, 0x00DD8958, 0); AArch64Cpu.setX(c72Cpu, 1, ova, 0); AArch64Cpu.setX(c72Cpu, 2, 0x02C51B80, 0)
		AArch64Cpu.callV7AbiHle(c72Cpu, "__cxa_atexit")
	end
	local cBefore: number = AArch64Cpu.getAtExitCount(c72Cpu)
	local cRan: number = AArch64Cpu.runAtExit(c72Cpu)
	local cAfter: number = AArch64Cpu.getAtExitCount(c72Cpu)
	emitU32(c, cBefore); emitU32(c, cRan); emitU32(c, cAfter)
	emitU32(c, lifoOrder[1]); emitU32(c, lifoOrder[2]); emitU32(c, lifoOrder[3])
	-- Unregistered dtor MUST trap fail-closed
	AArch64Cpu.setX(c72Cpu, 0, 0x00DEAD00, 0); AArch64Cpu.setX(c72Cpu, 1, 0x60000120, 0); AArch64Cpu.setX(c72Cpu, 2, 0, 0)
	AArch64Cpu.callV7AbiHle(c72Cpu, "__cxa_atexit")
	local uOk, uErr = pcall(function() return AArch64Cpu.runAtExit(c72Cpu) end)
	emitU32(c, if (not uOk) and string.find(tostring(uErr), "FAIL_CLOSED_UNREGISTERED_ATEXIT_DTOR", 1, true) ~= nil then 1 else 0)

	-- wmemchr (sizeof(wchar_t) == 4)
	local wVa: number = 0x60000140
	AArch64Cpu.storeU32(c72Cpu, wVa + 0, 0x00000041)
	AArch64Cpu.storeU32(c72Cpu, wVa + 4, 0x000003B1)
	AArch64Cpu.storeU32(c72Cpu, wVa + 8, 0x0001F600)
	AArch64Cpu.storeU32(c72Cpu, wVa + 12, 0xDEADBEEF)
	AArch64Cpu.setX(c72Cpu, 0, wVa, 0); AArch64Cpu.setX(c72Cpu, 1, 0x0001F600, 0); AArch64Cpu.setX(c72Cpu, 2, 4, 0)
	AArch64Cpu.callV7AbiHle(c72Cpu, "wmemchr")
	emitU32(c, AArch64Cpu.getW(c72Cpu, 0) - wVa) -- 8
	AArch64Cpu.setX(c72Cpu, 0, wVa, 0); AArch64Cpu.setX(c72Cpu, 1, 0x12345678, 0); AArch64Cpu.setX(c72Cpu, 2, 4, 0)
	AArch64Cpu.callV7AbiHle(c72Cpu, "wmemchr")
	emitU32(c, AArch64Cpu.getW(c72Cpu, 0)) -- 0
	AArch64Cpu.setX(c72Cpu, 0, wVa, 0); AArch64Cpu.setX(c72Cpu, 1, 0x00000041, 0); AArch64Cpu.setX(c72Cpu, 2, 0, 0)
	AArch64Cpu.callV7AbiHle(c72Cpu, "wmemchr")
	emitU32(c, AArch64Cpu.getW(c72Cpu, 0)) -- 0

	-- atoi / atol / atoll
	local function wCstr(va: number, s: string)
		for k = 1, #s do AArch64Cpu.storeU8(c72Cpu, va + k - 1, string.byte(s, k)) end
		AArch64Cpu.storeU8(c72Cpu, va + #s, 0)
	end
	for _, s in { "  \t-123abc", "-2147483648", "2147483648", "99999999999999999999999" } do
		wCstr(0x60000180, s)
		AArch64Cpu.setX(c72Cpu, 0, 0x60000180, 0); AArch64Cpu.callV7AbiHle(c72Cpu, "atoi")
		emitU32(c, AArch64Cpu.getW(c72Cpu, 0))
	end
	for _, s in { "9223372036854775807", "-9223372036854775808", "9223372036854775808", "-9223372036854775809" } do
		wCstr(0x600001C0, s)
		AArch64Cpu.setX(c72Cpu, 0, 0x600001C0, 0); AArch64Cpu.callV7AbiHle(c72Cpu, "atol")
		local rL, rH = AArch64Cpu.getX(c72Cpu, 0)
		emitU64(c, rL, rH)
	end
	wCstr(0x60000200, "123456789012345")
	AArch64Cpu.setX(c72Cpu, 0, 0x60000200, 0); AArch64Cpu.callV7AbiHle(c72Cpu, "atoll")
	local llL, llH = AArch64Cpu.getX(c72Cpu, 0)
	emitU64(c, llL, llH)

	-- BRK #1 trap + forbidden PLT trap
	local brkOk, brkErr = pcall(function() AArch64Cpu.trapBrk(c72Cpu, 1, 0x00DEAAE8) end)
	emitU32(c, if (not brkOk) and string.find(tostring(brkErr), "FAIL_CLOSED_BRK_TRAP: brk #1 @ 0x00DEAAE8", 1, true) ~= nil then 1 else 0)
	emitU32(c, AArch64Cpu.getBrkTrapCount(c72Cpu))
	local fbOk, fbErr = pcall(function() AArch64Cpu.callV7AbiHle(c72Cpu, "sincosf") end)
	emitU32(c, if (not fbOk) and string.find(tostring(fbErr), "FAIL_CLOSED_UNSUPPORTED_V7_ABI_HLE", 1, true) ~= nil then 1 else 0)
end

-- Section N: Session-22 Auto-Lifter v8 Exact Big-Int Formatting, Single-Rounded Parsing, sscanf, strtok, & Fail-Closed %n/terminate
local function emitSectionN(c: Cursor)
	local mem = Memory.createLinear(16384, 0, 8192)
	local cpu = AArch64Cpu.create(mem, 0x60003800, 0, 0x60000000)
	AArch64Cpu.enableHeap(cpu)
	local function wStr(va: number, s: string): number
		for k = 1, #s do AArch64Cpu.storeU8(cpu, va + k - 1, string.byte(s, k)) end
		AArch64Cpu.storeU8(cpu, va + #s, 0)
		return va
	end
	local function zeroMem(va: number, n: number): number
		for k = 0, n - 1 do AArch64Cpu.storeU8(cpu, va + k, 0) end
		return va
	end
	local function emitCStrField(va: number, maxLen: number)
		for k = 0, maxLen - 1 do emitU8(c, AArch64Cpu.loadU8(cpu, va + k)) end
	end

	-- Case 74: Exact Big-Int snprintf/sprintf/vsnprintf Float Formatting, 32B va_list, Truncation, & %n Trap
	local fmtCases: { { any } } = {
		{ "%g", 0x00000000, 0x80000000 }, -- "-0"
		{ "%.0f", 0x00000000, 0x40040000 }, -- "2" (2.5 ties-to-even)
		{ "%.0f", 0x00000000, 0x400C0000 }, -- "4" (3.5 ties-to-even)
		{ "%g", 0xBF21436A, 0x3F1A36E2 }, -- 0.00009999999 -> "0.0001" (exact rounded-exp switch!)
		{ "%#g", 0xBF21436A, 0x3F1A36E2 }, -- "0.000100000"
		{ "%g", 0xCCCCCCCD, 0x412E847F }, -- 999999.9 -> "1e+06"
		{ "%g", 0x88E368F1, 0x3EE4F8B5 }, -- 1e-5 -> "1e-05"
		{ "%.17g", 0x00000001, 0x00000000 }, -- "4.9406564584124654e-324"
		{ "%G", 0x00000000, 0xFFF80000 }, -- "-NAN"
	}
	for i = 1, #fmtCases do
		local fc = fmtCases[i]
		AArch64Cpu.resetRegisters(cpu, 0x60003800, 0)
		local dst = zeroMem(0x60000100, 28)
		local fmtP = wStr(0x60000200, fc[1] :: string)
		AArch64Cpu.setX(cpu, 0, dst, 0); AArch64Cpu.setX(cpu, 1, 28, 0); AArch64Cpu.setX(cpu, 2, fmtP, 0)
		AArch64Cpu.setD(cpu, 0, fc[2] :: number, fc[3] :: number)
		AArch64Cpu.callV8FmtHle(cpu, "snprintf")
		emitU32(c, AArch64Cpu.getW(cpu, 0))
		emitCStrField(dst, 24)
	end
	-- vsnprintf 32B struct __va_list + sprintf + truncation + %n trap
	local sTag = wStr(0x60000300, "sky")
	AArch64Cpu.storeU64(cpu, 0x60000400, (-7) % 4294967296, 0xFFFFFFFF)
	AArch64Cpu.storeU64(cpu, 0x60000408, sTag, 0)
	AArch64Cpu.storeU64(cpu, 0x60000420, 0x00000000, 0x3FF40000) -- 1.25
	AArch64Cpu.storeU64(cpu, 0x60000428, 0, 0)
	AArch64Cpu.storeU64(cpu, 0x60000440, 42, 0)
	AArch64Cpu.storeU64(cpu, 0x60000480, 0x60000440, 0)
	AArch64Cpu.storeU64(cpu, 0x60000488, 0x60000410, 0)
	AArch64Cpu.storeU64(cpu, 0x60000490, 0x60000430, 0)
	AArch64Cpu.storeU32(cpu, 0x60000498, (-16) % 4294967296)
	AArch64Cpu.storeU32(cpu, 0x6000049C, (-16) % 4294967296)
	AArch64Cpu.resetRegisters(cpu, 0x60003800, 0)
	local vDst = zeroMem(0x60000100, 32)
	local vFmt = wStr(0x60000200, "%d:%s:%u:%.2f")
	AArch64Cpu.setX(cpu, 0, vDst, 0); AArch64Cpu.setX(cpu, 1, 32, 0); AArch64Cpu.setX(cpu, 2, vFmt, 0); AArch64Cpu.setX(cpu, 3, 0x60000480, 0)
	AArch64Cpu.callV8FmtHle(cpu, "vsnprintf")
	emitU32(c, AArch64Cpu.getW(cpu, 0))
	emitCStrField(vDst, 20)

	AArch64Cpu.resetRegisters(cpu, 0x60003800, 0)
	local tDst = zeroMem(0x60000100, 12)
	local tFmt = wStr(0x60000200, "abcdefghij")
	AArch64Cpu.setX(cpu, 0, tDst, 0); AArch64Cpu.setX(cpu, 1, 5, 0); AArch64Cpu.setX(cpu, 2, tFmt, 0)
	AArch64Cpu.callV8FmtHle(cpu, "snprintf")
	emitU32(c, AArch64Cpu.getW(cpu, 0)) -- 10
	emitCStrField(tDst, 8) -- "abcd\0\0\0\0"

	local pnFmt = wStr(0x60000200, "x%n")
	AArch64Cpu.resetRegisters(cpu, 0x60003800, 0)
	AArch64Cpu.setX(cpu, 0, tDst, 0); AArch64Cpu.setX(cpu, 1, 12, 0); AArch64Cpu.setX(cpu, 2, pnFmt, 0); AArch64Cpu.setX(cpu, 3, 0x60000280, 0)
	local pnOk, pnErr = pcall(function() AArch64Cpu.callV8FmtHle(cpu, "snprintf") end)
	emitU32(c, if (not pnOk) and string.find(tostring(pnErr), "FAIL_CLOSED_PRINTF_PERCENT_N", 1, true) ~= nil then 1 else 0)

	-- Case 75: Single-Rounded strtof, strtod/atof, strtol/strtoul/strtoll, sscanf, strcasecmp, strdup, strtok/strtok_r, & terminate Trap
	local f32Strs: { string } = { "1.000000059604644775390625", "1.0000000596046447753906250000001", "7.038531e-26", "0x1.8p+1" }
	for _, s in f32Strs do
		local sp = wStr(0x60000500, s); local ep = zeroMem(0x60000580, 8)
		AArch64Cpu.resetRegisters(cpu, 0x60003800, 0)
		AArch64Cpu.setX(cpu, 0, sp, 0); AArch64Cpu.setX(cpu, 1, ep, 0)
		AArch64Cpu.callV8FmtHle(cpu, "strtof")
		emitU32(c, AArch64Cpu.getS(cpu, 0))
	end
	for _, s in { "4.9406564584124654e-324", "2.4703282292062328e-324", "-0x1.fp+3" } do
		local sp = wStr(0x60000500, s)
		AArch64Cpu.resetRegisters(cpu, 0x60003800, 0)
		AArch64Cpu.setX(cpu, 0, sp, 0)
		AArch64Cpu.callV8FmtHle(cpu, "atof")
		local dL, dH = AArch64Cpu.getD(cpu, 0)
		emitU64(c, dL, dH)
	end
	-- strtol/strtoul/strtoll
	local iCases: { { any } } = {
		{ "strtol", "  0xZZ", 0 },
		{ "strtol", "9223372036854775808", 10 },
		{ "strtol", "-9223372036854775809", 10 },
		{ "strtoul", "-1", 10 },
		{ "strtoul", "zz", 36 },
		{ "strtoll", "0x123456789ABCDEF0", 16 },
	}
	for _, ic in iCases do
		local sp = wStr(0x60000500, ic[2] :: string); local ep = zeroMem(0x60000580, 8)
		AArch64Cpu.resetRegisters(cpu, 0x60003800, 0)
		AArch64Cpu.setX(cpu, 0, sp, 0); AArch64Cpu.setX(cpu, 1, ep, 0); AArch64Cpu.setX(cpu, 2, ic[3] :: number, 0)
		AArch64Cpu.callV8FmtHle(cpu, ic[1] :: string)
		local rL, rH = AArch64Cpu.getX(cpu, 0)
		local endL, _ = AArch64Cpu.loadU64(cpu, ep)
		emitU64(c, rL, rH); emitU32(c, (endL - sp) % 4294967296)
	end
	-- sscanf (%2hhx + %n + EOF)
	local sIn = wStr(0x60000600, "de-ad-be-ef")
	local sFmt = wStr(0x60000640, "%2hhx-%2hhx-%2hhx-%2hhx%n")
	local sOut = zeroMem(0x60000680, 12)
	AArch64Cpu.resetRegisters(cpu, 0x60003800, 0)
	AArch64Cpu.setX(cpu, 0, sIn, 0); AArch64Cpu.setX(cpu, 1, sFmt, 0)
	AArch64Cpu.setX(cpu, 2, sOut + 0, 0); AArch64Cpu.setX(cpu, 3, sOut + 1, 0)
	AArch64Cpu.setX(cpu, 4, sOut + 2, 0); AArch64Cpu.setX(cpu, 5, sOut + 3, 0)
	AArch64Cpu.setX(cpu, 6, sOut + 4, 0)
	AArch64Cpu.callV8FmtHle(cpu, "sscanf")
	emitU32(c, AArch64Cpu.getW(cpu, 0)) -- 4
	emitU32(c, AArch64Cpu.loadU32(cpu, sOut)) -- 0xEFBEADDE
	emitU32(c, AArch64Cpu.loadU32(cpu, sOut + 4)) -- 11
	local eIn = wStr(0x60000600, ""); local eFmt = wStr(0x60000640, "%d")
	AArch64Cpu.resetRegisters(cpu, 0x60003800, 0)
	AArch64Cpu.setX(cpu, 0, eIn, 0); AArch64Cpu.setX(cpu, 1, eFmt, 0); AArch64Cpu.setX(cpu, 2, sOut, 0)
	AArch64Cpu.callV8FmtHle(cpu, "sscanf")
	emitU32(c, AArch64Cpu.getW(cpu, 0)) -- 0xFFFFFFFF (EOF)

	-- strcasecmp, strncasecmp, strdup, strtok, strtok_r, _ZSt9terminatev trap, forbidden v8 HLE trap
	local pa = wStr(0x60000700, "SkyLIVE"); local pb = wStr(0x60000720, "skylive")
	AArch64Cpu.resetRegisters(cpu, 0x60003800, 0); AArch64Cpu.setX(cpu, 0, pa, 0); AArch64Cpu.setX(cpu, 1, pb, 0)
	AArch64Cpu.callV8FmtHle(cpu, "strcasecmp"); emitU32(c, AArch64Cpu.getW(cpu, 0))
	local pc = wStr(0x60000720, "sky_x")
	AArch64Cpu.resetRegisters(cpu, 0x60003800, 0); AArch64Cpu.setX(cpu, 0, pa, 0); AArch64Cpu.setX(cpu, 1, pc, 0); AArch64Cpu.setX(cpu, 2, 3, 0)
	AArch64Cpu.callV8FmtHle(cpu, "strncasecmp"); emitU32(c, AArch64Cpu.getW(cpu, 0))
	AArch64Cpu.resetRegisters(cpu, 0x60003800, 0); AArch64Cpu.setX(cpu, 0, pa, 0)
	AArch64Cpu.callV8FmtHle(cpu, "strdup")
	local dupP, _ = AArch64Cpu.getX(cpu, 0)
	emitU32(c, dupP); emitCStrField(dupP, 8) -- "SkyLIVE\0"

	AArch64Cpu.resetStrtokState(cpu)
	local tb = wStr(0x60000800, "a,,bc"); local td = wStr(0x60000820, ",")
	AArch64Cpu.resetRegisters(cpu, 0x60003800, 0); AArch64Cpu.setX(cpu, 0, tb, 0); AArch64Cpu.setX(cpu, 1, td, 0); AArch64Cpu.callV8FmtHle(cpu, "strtok")
	local tk1, _ = AArch64Cpu.getX(cpu, 0)
	AArch64Cpu.resetRegisters(cpu, 0x60003800, 0); AArch64Cpu.setX(cpu, 0, 0, 0); AArch64Cpu.setX(cpu, 1, td, 0); AArch64Cpu.callV8FmtHle(cpu, "strtok")
	local tk2, _ = AArch64Cpu.getX(cpu, 0)
	AArch64Cpu.resetRegisters(cpu, 0x60003800, 0); AArch64Cpu.setX(cpu, 0, 0, 0); AArch64Cpu.setX(cpu, 1, td, 0); AArch64Cpu.callV8FmtHle(cpu, "strtok")
	local tk3, _ = AArch64Cpu.getX(cpu, 0)
	emitU32(c, tk1 - tb); emitU32(c, tk2 - tb); emitU32(c, tk3) -- 0, 3, 0

	local tmOk, tmErr = pcall(function() AArch64Cpu.nativeAssertTrap(cpu, 0x02C4A690, "_ZSt9terminatev") end)
	emitU32(c, if (not tmOk) and string.find(tostring(tmErr), "FAIL_CLOSED_NATIVE_ASSERT_TRAP: _ZSt9terminatev", 1, true) ~= nil then 1 else 0)
	local f8Ok, f8Err = pcall(function() AArch64Cpu.callV8FmtHle(cpu, "fprintf") end)
	emitU32(c, if (not f8Ok) and string.find(tostring(f8Err), "FAIL_CLOSED_UNSUPPORTED_V8_FMT_HLE", 1, true) ~= nil then 1 else 0)
end

local function emitSectionO(c: Cursor)
	-- Case 76: Auto-Lifter v9 0-ULP AOSP Android ARM64 Bionic `libm.so` (76 FDEs / 39 symbols),
	-- scalar-SIMD `fcvtzs` (`Sd,Sn` & `Dd,Dn`), & live stack-canary tamper trap parity
	local mem = Memory.createLinear(0x20000, 0x10000, 0x1F000)
	local cpu = AArch64Cpu.create(mem, 0x6001F000, 0, 0x60000000)
	local function resetSp()
		AArch64Cpu.resetRegisters(cpu, 0x6001F000, 0)
	end

	-- f32 unary (7 symbols including sinhf -> expm1f fcvtzs s1,s3)
	local f32U1: { { any } } = {
		{ "sinf", 0x3F800000 },
		{ "cosf", 0x3F800000 },
		{ "tanf", 0x3F000000 },
		{ "expf", 0x3F800000 },
		{ "logf", 0x40000000 },
		{ "sinhf", 0x3F000000 },
		{ "cbrtf", 0x41D80000 },
	}
	for i = 1, #f32U1 do
		resetSp()
		AArch64Cpu.setS(cpu, 0, f32U1[i][2] :: number)
		LibmBionic.call(cpu, f32U1[i][1] :: string)
		emitU32(c, AArch64Cpu.getS(cpu, 0))
	end

	-- f32 binary (atan2f 4-quadrant JTs + powf) & ldexpf
	local f32U2: { { any } } = {
		{ "atan2f", 0xFF800000, 0xFF800000 },
		{ "atan2f", 0x80000000, 0x80000000 },
		{ "powf", 0x40200000, 0x40600000 },
	}
	for i = 1, #f32U2 do
		resetSp()
		AArch64Cpu.setS(cpu, 0, f32U2[i][2] :: number)
		AArch64Cpu.setS(cpu, 1, f32U2[i][3] :: number)
		LibmBionic.call(cpu, f32U2[i][1] :: string)
		emitU32(c, AArch64Cpu.getS(cpu, 0))
	end
	resetSp()
	AArch64Cpu.setS(cpu, 0, 0x3FC00000)
	AArch64Cpu.setW(cpu, 0, 5)
	LibmBionic.call(cpu, "ldexpf")
	emitU32(c, AArch64Cpu.getS(cpu, 0))

	-- f32 pointer-out (sincosf(1e20f), frexpf(3.0f), modff(-3.75f))
	local ptrA: number = 0x60005000
	local ptrB: number = 0x60005010
	resetSp()
	AArch64Cpu.setS(cpu, 0, 0x60AD78EC); AArch64Cpu.setX(cpu, 0, ptrA, 0); AArch64Cpu.setX(cpu, 1, ptrB, 0)
	LibmBionic.call(cpu, "sincosf")
	emitU32(c, AArch64Cpu.loadU32(cpu, ptrA)); emitU32(c, AArch64Cpu.loadU32(cpu, ptrB))

	resetSp()
	AArch64Cpu.setS(cpu, 0, 0x40400000); AArch64Cpu.setX(cpu, 0, ptrA, 0)
	LibmBionic.call(cpu, "frexpf")
	emitU32(c, AArch64Cpu.getS(cpu, 0)); emitU32(c, AArch64Cpu.loadU32(cpu, ptrA))

	resetSp()
	AArch64Cpu.setS(cpu, 0, 0xC0700000); AArch64Cpu.setX(cpu, 0, ptrA, 0)
	LibmBionic.call(cpu, "modff")
	emitU32(c, AArch64Cpu.getS(cpu, 0)); emitU32(c, AArch64Cpu.loadU32(cpu, ptrA))

	-- f64 unary (Payne-Hanek sin(1e20) w/ stack canary, cos, exp, log, tanh)
	local f64U1: { { any } } = {
		{ "sin", 0x45058380, 0x4415AF1D },
		{ "cos", 0x00000000, 0x3FF00000 },
		{ "exp", 0x00000000, 0x3FF00000 },
		{ "log", 0x00000000, 0x40000000 },
		{ "tanh", 0x00000000, 0x3FE00000 },
	}
	for i = 1, #f64U1 do
		resetSp()
		AArch64Cpu.setD(cpu, 0, f64U1[i][2] :: number, f64U1[i][3] :: number)
		LibmBionic.call(cpu, f64U1[i][1] :: string)
		local rlo, rhi = AArch64Cpu.getD(cpu, 0)
		emitU64(c, rlo, rhi)
	end

	-- f64 binary (atan2 JT 0x66F4, atan2 __addtf3 qNaN, pow)
	local f64U2: { { any } } = {
		{ "atan2", 0x00000000, 0xFFF00000, 0x00000000, 0xFFF00000 },
		{ "atan2", 0x00000000, 0x7FF80000, 0x00000000, 0x3FF00000 },
		{ "pow", 0x00000000, 0x40040000, 0x00000000, 0x400C0000 },
	}
	for i = 1, #f64U2 do
		resetSp()
		AArch64Cpu.setD(cpu, 0, f64U2[i][2] :: number, f64U2[i][3] :: number)
		AArch64Cpu.setD(cpu, 1, f64U2[i][4] :: number, f64U2[i][5] :: number)
		LibmBionic.call(cpu, f64U2[i][1] :: string)
		local rlo, rhi = AArch64Cpu.getD(cpu, 0)
		emitU64(c, rlo, rhi)
	end

	-- f64 pointer-out (sincos(1e20), frexp(3.0), modf(-3.75))
	resetSp()
	AArch64Cpu.setD(cpu, 0, 0x45058380, 0x4415AF1D); AArch64Cpu.setX(cpu, 0, ptrA, 0); AArch64Cpu.setX(cpu, 1, ptrB, 0)
	LibmBionic.call(cpu, "sincos")
	local slo, shi = AArch64Cpu.loadU64(cpu, ptrA)
	local clo, chi = AArch64Cpu.loadU64(cpu, ptrB)
	emitU64(c, slo, shi); emitU64(c, clo, chi)

	resetSp()
	AArch64Cpu.setD(cpu, 0, 0x00000000, 0x40080000); AArch64Cpu.setX(cpu, 0, ptrA, 0)
	LibmBionic.call(cpu, "frexp")
	local flo, fhi = AArch64Cpu.getD(cpu, 0)
	emitU64(c, flo, fhi); emitU32(c, AArch64Cpu.loadU32(cpu, ptrA))

	resetSp()
	AArch64Cpu.setD(cpu, 0, 0x00000000, 0xC00E0000); AArch64Cpu.setX(cpu, 0, ptrA, 0)
	LibmBionic.call(cpu, "modf")
	local mlo, mhi = AArch64Cpu.getD(cpu, 0)
	local ilo, ihi = AArch64Cpu.loadU64(cpu, ptrA)
	emitU64(c, mlo, mhi); emitU64(c, ilo, ihi)

	-- Scalar-SIMD fcvtzs Sd,Sn & Dd,Dn (with upper-lane zeroing)
	for _, sb in { 0xBFF33333, 0x7F800000, 0x7FC00001 } do
		AArch64Cpu.setS(cpu, 1, Float754.fcvtzsI32FromF32Bits(sb))
		local q1 = AArch64Cpu.getQ(cpu, 1)
		emitU32(c, q1.s0); emitU32(c, q1.s1)
	end
	for _, dp in { { 0x66666666, 0xBFFE6666 }, { 0x00000000, 0x7FF00000 }, { 0x00000001, 0x7FF80000 } } do
		local t0, t1 = Float754.fcvtzsI64FromF64Bits(dp[1], dp[2])
		AArch64Cpu.setD(cpu, 2, t0, t1)
		local q2 = AArch64Cpu.getQ(cpu, 2)
		emitU64(c, q2.s0, q2.s1); emitU32(c, q2.s2)
	end

	-- Live sincos stack-canary tamper trap + unsupported libm symbol trap
	resetSp()
	AArch64Cpu.setD(cpu, 0, 0, 0); AArch64Cpu.setX(cpu, 0, 0x6001F000 - 0x38, 0); AArch64Cpu.setX(cpu, 1, ptrB, 0)
	local scOk, scErr = pcall(function() LibmBionic.call(cpu, "sincos") end)
	emitU32(c, if (not scOk) and string.find(tostring(scErr), "FAIL_CLOSED_NATIVE_STACK_CHK_FAIL", 1, true) ~= nil then 1 else 0)
	local badOk, badErr = pcall(function() LibmBionic.call(cpu, "tgamma") end)
	emitU32(c, if (not badOk) and string.find(tostring(badErr), "FAIL_CLOSED_UNSUPPORTED_V9_LIBM_SYMBOL", 1, true) ~= nil then 1 else 0)
end

local function emitSectionP(c: Cursor)
	-- Case 77: Session-24 Auto-Lifter v10 pure `libc++` (`basic_string`, `to_string`, `sto*`, `__sort`, `__throw_length_error`),
	-- `lldiv`, `strcoll`, 40/40 Bionic `libm` (`ldexp` -> `scalbn`), & `_ZSt7nothrow` zero tag page (`0x400F1000`).
	local mem = Memory.createLinear(0x20000, 0x10000, 0x1F000)
	local cpu = AArch64Cpu.create(mem, 0x6001F000, 0, 0x60000000)
	AArch64Cpu.enableHeap(cpu, 0x00400000, 0x68000000)
	AArch64Cpu.ensureNothrowMounted(cpu)

	local function resetSp()
		AArch64Cpu.resetRegisters(cpu, 0x6001F000, 0)
	end
	local function writeCStr(addr: number, s: string)
		for i = 1, #s do
			AArch64Cpu.storeU8(cpu, addr + i - 1, string.byte(s, i))
		end
		AArch64Cpu.storeU8(cpu, addr + #s, 0)
	end

	-- 1. _ZSt7nothrow tag page
	emitU32(c, AArch64Cpu.NOTHROW_TAG_VA)
	emitU32(c, AArch64Cpu.loadU8(cpu, AArch64Cpu.NOTHROW_TAG_VA))

	-- 2. 40th/final Bionic libm symbol: ldexp -> scalbn
	local ldexpCases: { { number } } = {
		{ 0x00000000, 0x3FF80000, 3 },          -- ldexp(1.5, 3) = 12.0 (0x4028000000000000)
		{ 0x00000000, 0xC00A0000, 0xFFFFFFFE }, -- ldexp(-3.25, -2) = -0.8125 (0xBFEA000000000000)
		{ 0x00000000, 0x00100000, 0xFFFFFFF6 }, -- ldexp(2^-1022, -10) = 2^-1032 (0x0000040000000000)
		{ 0x00000000, 0x3FF00000, 1024 },       -- ldexp(1.0, 1024) = +Inf (0x7FF0000000000000)
	}
	for i = 1, #ldexpCases do
		resetSp()
		AArch64Cpu.setD(cpu, 0, ldexpCases[i][1], ldexpCases[i][2])
		AArch64Cpu.setW(cpu, 0, ldexpCases[i][3])
		LibmBionic.call(cpu, "ldexp")
		local rlo, rhi = AArch64Cpu.getD(cpu, 0)
		emitU64(c, rlo, rhi)
	end

	-- 3. lldiv + domain trap
	AArch64Cpu.setX(cpu, 0, 0xFFFFFF9C, 0xFFFFFFFF); AArch64Cpu.setX(cpu, 1, 7, 0)
	LibcxxPure.call(cpu, "lldiv")
	local q1l, q1h = AArch64Cpu.getX(cpu, 0); local r1l, r1h = AArch64Cpu.getX(cpu, 1)
	emitU64(c, q1l, q1h); emitU64(c, r1l, r1h)

	AArch64Cpu.setX(cpu, 0, 0x00000000, 0x80000000); AArch64Cpu.setX(cpu, 1, 2, 0)
	LibcxxPure.call(cpu, "lldiv")
	local q2l, q2h = AArch64Cpu.getX(cpu, 0); local r2l, r2h = AArch64Cpu.getX(cpu, 1)
	emitU64(c, q2l, q2h); emitU64(c, r2l, r2h)

	AArch64Cpu.setX(cpu, 0, 1, 0); AArch64Cpu.setX(cpu, 1, 0, 0)
	local div0Ok, div0Err = pcall(function() LibcxxPure.call(cpu, "lldiv") end)
	emitU32(c, if (not div0Ok) and string.find(tostring(div0Err), "FAIL_CLOSED_LLDIV_DOMAIN", 1, true) ~= nil then 1 else 0)

	-- 4. strcoll
	local sA = 0x60001000
	local sB = 0x60001100
	writeCStr(sA, "sky"); writeCStr(sB, "ski")
	AArch64Cpu.setX(cpu, 0, sA, 0); AArch64Cpu.setX(cpu, 1, sB, 0)
	LibcxxPure.call(cpu, "strcoll")
	emitU32(c, AArch64Cpu.getW(cpu, 0))
	writeCStr(sA, "abc"); writeCStr(sB, "abd")
	AArch64Cpu.setX(cpu, 0, sA, 0); AArch64Cpu.setX(cpu, 1, sB, 0)
	LibcxxPure.call(cpu, "strcoll")
	emitU32(c, AArch64Cpu.getW(cpu, 0))

	-- 5. basic_string SSO -> long + replace + find/rfind/compare
	local bs = 0x60002000
	AArch64Cpu.storeU64(cpu, bs, 0, 0); AArch64Cpu.storeU64(cpu, bs + 8, 0, 0); AArch64Cpu.storeU64(cpu, bs + 16, 0, 0)
	writeCStr(sA, "Sky")
	AArch64Cpu.setX(cpu, 0, bs, 0); AArch64Cpu.setX(cpu, 1, sA, 0)
	LibcxxPure.call(cpu, "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKc")
	writeCStr(sA, "_0.35.2_ARM64_RECONSTRUCT")
	AArch64Cpu.setX(cpu, 0, bs, 0); AArch64Cpu.setX(cpu, 1, sA, 0)
	LibcxxPure.call(cpu, "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKc")
	writeCStr(sA, "SKY")
	AArch64Cpu.setX(cpu, 0, bs, 0); AArch64Cpu.setX(cpu, 1, 0, 0); AArch64Cpu.setX(cpu, 2, 3, 0); AArch64Cpu.setX(cpu, 3, sA, 0)
	LibcxxPure.call(cpu, "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7replaceEmmPKc")
	local capLo, capHi = AArch64Cpu.loadU64(cpu, bs)
	local szLo, szHi = AArch64Cpu.loadU64(cpu, bs + 8)
	local dpLo, dpHi = AArch64Cpu.loadU64(cpu, bs + 16)
	emitU64(c, capLo, capHi); emitU64(c, szLo, szHi); emitU64(c, dpLo, dpHi)
	for i = 0, 7 do emitU8(c, AArch64Cpu.loadU8(cpu, dpLo + i)) end
	AArch64Cpu.setX(cpu, 0, bs, 0); AArch64Cpu.setW(cpu, 1, string.byte("R")); AArch64Cpu.setX(cpu, 2, 0, 0)
	LibcxxPure.call(cpu, "_ZNKSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE4findEcm")
	local fLo, fHi = AArch64Cpu.getX(cpu, 0); emitU64(c, fLo, fHi)
	AArch64Cpu.setX(cpu, 0, bs, 0); AArch64Cpu.setW(cpu, 1, string.byte("_")); AArch64Cpu.setX(cpu, 2, 0xFFFFFFFF, 0xFFFFFFFF)
	LibcxxPure.call(cpu, "_ZNKSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE5rfindEcm")
	local rfLo, rfHi = AArch64Cpu.getX(cpu, 0); emitU64(c, rfLo, rfHi)
	AArch64Cpu.setX(cpu, 0, bs, 0); AArch64Cpu.setX(cpu, 1, 0, 0); AArch64Cpu.setX(cpu, 2, 3, 0); AArch64Cpu.setX(cpu, 3, sA, 0); AArch64Cpu.setX(cpu, 4, 3, 0)
	LibcxxPure.call(cpu, "_ZNKSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7compareEmmPKcm")
	emitU32(c, AArch64Cpu.getW(cpu, 0))

	-- 6. to_string(i) & to_string(d) via X8 sret
	local ts1 = 0x60002100
	local ts2 = 0x60002140
	AArch64Cpu.setW(cpu, 0, 0xFFF97DFD); AArch64Cpu.setX(cpu, 8, ts1, 0) -- -426499
	LibcxxPure.call(cpu, "_ZNSt6__ndk19to_stringEi")
	for i = 0, 7 do emitU8(c, AArch64Cpu.loadU8(cpu, ts1 + i)) end
	AArch64Cpu.setD(cpu, 0, 0x00000000, 0x400A0000); AArch64Cpu.setX(cpu, 8, ts2, 0) -- 3.25
	LibcxxPure.call(cpu, "_ZNSt6__ndk19to_stringEd")
	for i = 0, 8 do emitU8(c, AArch64Cpu.loadU8(cpu, ts2 + i)) end

	-- 7. stoi, stoull, stof
	local posPtr = 0x60002200
	local stoS = 0x60002240
	local function setSto(txt: string)
		AArch64Cpu.storeU64(cpu, stoS, 0, 0); AArch64Cpu.storeU64(cpu, stoS + 8, 0, 0); AArch64Cpu.storeU64(cpu, stoS + 16, 0, 0)
		writeCStr(sA, txt)
		AArch64Cpu.setX(cpu, 0, stoS, 0); AArch64Cpu.setX(cpu, 1, sA, 0)
		LibcxxPure.call(cpu, "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKc")
	end
	setSto("  -426499x")
	AArch64Cpu.setX(cpu, 0, stoS, 0); AArch64Cpu.setX(cpu, 1, posPtr, 0); AArch64Cpu.setW(cpu, 2, 10)
	LibcxxPure.call(cpu, "_ZNSt6__ndk14stoiERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEEPmi")
	emitU32(c, AArch64Cpu.getW(cpu, 0)); emitU32(c, AArch64Cpu.loadU32(cpu, posPtr))

	setSto("0xCAFEBABE12345678")
	AArch64Cpu.setX(cpu, 0, stoS, 0); AArch64Cpu.setX(cpu, 1, posPtr, 0); AArch64Cpu.setW(cpu, 2, 16)
	LibcxxPure.call(cpu, "_ZNSt6__ndk16stoullERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEEPmi")
	local uLo, uHi = AArch64Cpu.getX(cpu, 0)
	emitU64(c, uLo, uHi); emitU32(c, AArch64Cpu.loadU32(cpu, posPtr))

	setSto("-3.25")
	AArch64Cpu.setX(cpu, 0, stoS, 0); AArch64Cpu.setX(cpu, 1, posPtr, 0)
	LibcxxPure.call(cpu, "_ZNSt6__ndk14stofERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEEPm")
	emitU32(c, AArch64Cpu.getS(cpu, 0)); emitU32(c, AArch64Cpu.loadU32(cpu, posPtr))

	-- 8. __sort<u32, i32, f32, f64> + NaN trap + __throw_length_error trap
	local sb = 0x60003000
	local u32V: { number } = { 0xFFFFFFFF, 0x80000000, 0, 7 }
	for i = 1, 4 do AArch64Cpu.storeU32(cpu, sb + (i - 1) * 4, u32V[i]) end
	AArch64Cpu.setX(cpu, 0, sb, 0); AArch64Cpu.setX(cpu, 1, sb + 16, 0); AArch64Cpu.setX(cpu, 2, 0, 0)
	LibcxxPure.call(cpu, "_ZNSt6__ndk16__sortIRNS_6__lessIjjEEPjEEvT0_S5_T_")
	for i = 1, 4 do emitU32(c, AArch64Cpu.loadU32(cpu, sb + (i - 1) * 4)) end

	local i32V: { number } = { 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0 }
	for i = 1, 4 do AArch64Cpu.storeU32(cpu, sb + (i - 1) * 4, i32V[i]) end
	AArch64Cpu.setX(cpu, 0, sb, 0); AArch64Cpu.setX(cpu, 1, sb + 16, 0); AArch64Cpu.setX(cpu, 2, 0, 0)
	LibcxxPure.call(cpu, "_ZNSt6__ndk16__sortIRNS_6__lessIiiEEPiEEvT0_S5_T_")
	for i = 1, 4 do emitU32(c, AArch64Cpu.loadU32(cpu, sb + (i - 1) * 4)) end

	local f32V: { number } = { 0x7F800000, 0x00000000, 0xBFC00000, 0x80000000 }
	for i = 1, 4 do AArch64Cpu.storeU32(cpu, sb + (i - 1) * 4, f32V[i]) end
	AArch64Cpu.setX(cpu, 0, sb, 0); AArch64Cpu.setX(cpu, 1, sb + 16, 0); AArch64Cpu.setX(cpu, 2, 0, 0)
	LibcxxPure.call(cpu, "_ZNSt6__ndk16__sortIRNS_6__lessIffEEPfEEvT0_S5_T_")
	for i = 1, 4 do emitU32(c, AArch64Cpu.loadU32(cpu, sb + (i - 1) * 4)) end

	local f64V: { { number } } = { { 0, 0x7FF00000 }, { 0, 0x80000000 }, { 0, 0xC0040000 }, { 0, 0x00000000 } }
	for i = 1, 4 do AArch64Cpu.storeU64(cpu, sb + (i - 1) * 8, f64V[i][1], f64V[i][2]) end
	AArch64Cpu.setX(cpu, 0, sb, 0); AArch64Cpu.setX(cpu, 1, sb + 32, 0); AArch64Cpu.setX(cpu, 2, 0, 0)
	LibcxxPure.call(cpu, "_ZNSt6__ndk16__sortIRNS_6__lessIddEEPdEEvT0_S5_T_")
	for i = 1, 4 do
		local dlo, dhi = AArch64Cpu.loadU64(cpu, sb + (i - 1) * 8)
		emitU64(c, dlo, dhi)
	end

	AArch64Cpu.storeU32(cpu, sb, 0x3F800000); AArch64Cpu.storeU32(cpu, sb + 4, 0x7FC00001)
	AArch64Cpu.setX(cpu, 0, sb, 0); AArch64Cpu.setX(cpu, 1, sb + 8, 0); AArch64Cpu.setX(cpu, 2, 0, 0)
	local nOk, nErr = pcall(function() LibcxxPure.call(cpu, "_ZNSt6__ndk16__sortIRNS_6__lessIffEEPfEEvT0_S5_T_") end)
	emitU32(c, if (not nOk) and string.find(tostring(nErr), "FAIL_CLOSED_LIBCXX_SORT_NAN", 1, true) ~= nil then 1 else 0)

	local lOk, lErr = pcall(function() LibcxxPure.call(cpu, "_ZNKSt6__ndk121__basic_string_commonILb1EE20__throw_length_errorEv") end)
	emitU32(c, if (not lOk) and string.find(tostring(lErr), "FAIL_CLOSED_LIBCXX_LENGTH_ERROR", 1, true) ~= nil then 1 else 0)
end

local function runOracleSuite(): (buffer, number)
	local cursor: Cursor = {
		buf = buffer.create(16384),
		off = 0,
	}
	emitSectionA(cursor)
	emitSectionB(cursor)
	emitSectionC(cursor)
	emitSectionD(cursor)
	emitSectionE(cursor)
	emitSectionF(cursor)
	emitSectionG(cursor)
	emitSectionH(cursor)
	emitSectionI(cursor)
	emitSectionJ(cursor)
	emitSectionK(cursor)
	emitSectionL(cursor)
	emitSectionM(cursor)
	emitSectionN(cursor)
	emitSectionO(cursor)
	emitSectionP(cursor)

	local exact = buffer.create(cursor.off)
	buffer.copy(exact, 0, cursor.buf, 0, cursor.off)
	return exact, 77
end

return runOracleSuite()
