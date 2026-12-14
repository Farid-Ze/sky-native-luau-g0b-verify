--!strict
--!native
--!optimize 2

--[[
	src/vm/int64.luau
	Exact 8/16/32-bit wrapping, branchless two's-complement sign-extension,
	C99 truncating sdivmod32, 64-bit (lo, hi) limb-pair arithmetic, bitwise/rotates,
	leading/trailing zero counts, unsigned/signed comparisons, and 64x64 -> 128-bit product.
]]

local TWO32: number = 4294967296

local Int64 = {}
Int64.TWO32 = TWO32

function Int64.u8(x: number): number
	return bit32.band(x % TWO32, 0xFF)
end

function Int64.u16(x: number): number
	return bit32.band(x % TWO32, 0xFFFF)
end

function Int64.u32(x: number): number
	return x % TWO32
end

function Int64.sext8(u: number): number
	return bit32.bxor(bit32.band(u, 0xFF), 0x80) - 0x80
end

function Int64.sext16(u: number): number
	return bit32.bxor(bit32.band(u, 0xFFFF), 0x8000) - 0x8000
end

function Int64.sext32(u: number): number
	return bit32.bxor(u, 0x80000000) - 0x80000000
end

function Int64.sdivmod32(n: number, d: number): (number, number, number)
	if d == 0 then
		error("int32 division by zero")
	end
	if n == -2147483648 and d == -1 then
		return -2147483648, 0, 1
	end
	local q: number = math.modf(n / d)
	local r: number = n - q * d
	if q == 0 then
		q = 0
	end
	if r == 0 then
		r = 0
	end
	return q, r, 0
end

-- Exact 32-bit wrapping multiply via 16-bit limb splitting (zero 53-bit f64 precision loss)
function Int64.mul32(a: number, b: number): number
	local ua: number = bit32.band(a, 0xFFFFFFFF)
	local ub: number = bit32.band(b, 0xFFFFFFFF)
	local a0: number = bit32.band(ua, 0xFFFF)
	local a1: number = bit32.rshift(ua, 16)
	local b0: number = bit32.band(ub, 0xFFFF)
	local b1: number = bit32.rshift(ub, 16)
	local lo: number = a0 * b0
	local mid: number = (a0 * b1 + a1 * b0) % 65536
	return (lo + mid * 65536) % TWO32
end

-- AArch64 `MADD Wd, Wn, Wm, Wa`: `(acc + a * b) mod 2^32`
function Int64.madd32(a: number, b: number, acc: number): number
	return (bit32.band(acc, 0xFFFFFFFF) + Int64.mul32(a, b)) % TWO32
end

-- AArch64 `MSUB Wd, Wn, Wm, Wa`: `(acc - a * b) mod 2^32`
function Int64.msub32(a: number, b: number, acc: number): number
	return (bit32.band(acc, 0xFFFFFFFF) - Int64.mul32(a, b)) % TWO32
end

-- AArch64 non-trapping `UDIV Wd, Wn, Wm`: returns `0` when `d == 0`
function Int64.aarch64Udiv32(n: number, d: number): number
	local ud: number = bit32.band(d, 0xFFFFFFFF)
	if ud == 0 then
		return 0
	end
	return bit32.band(n, 0xFFFFFFFF) // ud
end

-- AArch64 non-trapping `SDIV Wd, Wn, Wm`: returns `0` when `d == 0`, `0x80000000` on `INT32_MIN / -1`
function Int64.aarch64Sdiv32(n: number, d: number): number
	local ud: number = bit32.band(d, 0xFFFFFFFF)
	if ud == 0 then
		return 0
	end
	local un: number = bit32.band(n, 0xFFFFFFFF)
	if un == 0x80000000 and ud == 0xFFFFFFFF then
		return 0x80000000
	end
	local q: number = math.modf(Int64.sext32(un) / Int64.sext32(ud))
	if q == 0 then
		return 0
	end
	return q % TWO32
end

function Int64.add64(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	local slo: number = alo + blo
	local carry: number = if slo >= TWO32 then 1 else 0
	local rlo: number = if carry == 1 then slo - TWO32 else slo
	local shi: number = ahi + bhi + carry
	local rhi: number = if shi >= TWO32 then shi - TWO32 else shi
	return rlo, rhi
end

function Int64.sub64(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	local dlo: number = alo - blo
	local borrow: number = if dlo < 0 then 1 else 0
	local rlo: number = if borrow == 1 then dlo + TWO32 else dlo
	local dhi: number = ahi - bhi - borrow
	local rhi: number = if dhi < 0 then dhi + TWO32 else dhi
	return rlo, rhi
end

function Int64.neg64(lo: number, hi: number): (number, number)
	return Int64.sub64(0, 0, lo, hi)
end

function Int64.mul64(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	local a0: number = bit32.band(alo, 0xFFFF)
	local a1: number = bit32.rshift(alo, 16)
	local a2: number = bit32.band(ahi, 0xFFFF)
	local a3: number = bit32.rshift(ahi, 16)
	local b0: number = bit32.band(blo, 0xFFFF)
	local b1: number = bit32.rshift(blo, 16)
	local b2: number = bit32.band(bhi, 0xFFFF)
	local b3: number = bit32.rshift(bhi, 16)

	local p00: number = a0 * b0
	local c0: number = p00 % 65536
	local t1: number = (p00 // 65536) + a0 * b1 + a1 * b0
	local c1: number = t1 % 65536
	local t2: number = (t1 // 65536) + a0 * b2 + a1 * b1 + a2 * b0
	local c2: number = t2 % 65536
	local t3: number = (t2 // 65536) + a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0
	local c3: number = t3 % 65536

	return c0 + c1 * 65536, c2 + c3 * 65536
end

function Int64.mul64To128(alo: number, ahi: number, blo: number, bhi: number): (number, number, number, number)
	-- Exact unsigned 64x64 -> 128-bit product (r0, r1, r2, r3) in 32-bit little-endian limbs (AArch64 UMULH + MUL)
	local a0: number = bit32.band(alo, 0xFFFF)
	local a1: number = bit32.rshift(alo, 16)
	local a2: number = bit32.band(ahi, 0xFFFF)
	local a3: number = bit32.rshift(ahi, 16)
	local b0: number = bit32.band(blo, 0xFFFF)
	local b1: number = bit32.rshift(blo, 16)
	local b2: number = bit32.band(bhi, 0xFFFF)
	local b3: number = bit32.rshift(bhi, 16)

	local t0: number = a0 * b0
	local c0: number = t0 % 65536
	local t1: number = (t0 // 65536) + a0 * b1 + a1 * b0
	local c1: number = t1 % 65536
	local t2: number = (t1 // 65536) + a0 * b2 + a1 * b1 + a2 * b0
	local c2: number = t2 % 65536
	local t3: number = (t2 // 65536) + a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0
	local c3: number = t3 % 65536
	local t4: number = (t3 // 65536) + a1 * b3 + a2 * b2 + a3 * b1
	local c4: number = t4 % 65536
	local t5: number = (t4 // 65536) + a2 * b3 + a3 * b2
	local c5: number = t5 % 65536
	local t6: number = (t5 // 65536) + a3 * b3
	local c6: number = t6 % 65536
	local c7: number = t6 // 65536

	return c0 + c1 * 65536, c2 + c3 * 65536, c4 + c5 * 65536, c6 + c7 * 65536
end

-- AArch64 `UMULH Xd, Xn, Xm`: upper 64 bits of unsigned 64x64 -> 128-bit product
function Int64.umulh64(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	local _r0: number, _r1: number, r2: number, r3: number = Int64.mul64To128(alo, ahi, blo, bhi)
	return r2, r3
end

-- AArch64 `SMULH Xd, Xn, Xm`: upper 64 bits of signed 64x64 -> 128-bit product
function Int64.smulh64(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	local _r0: number, _r1: number, r2: number, r3: number = Int64.mul64To128(alo, ahi, blo, bhi)
	if ahi >= 0x80000000 then
		r2, r3 = Int64.sub64(r2, r3, blo, bhi)
	end
	if bhi >= 0x80000000 then
		r2, r3 = Int64.sub64(r2, r3, alo, ahi)
	end
	return r2, r3
end

-- Exact 32x32 -> 64-bit unsigned widening multiply (`UMULL Xd, Wn, Wm`) via 16-bit split (zero float64 rounding)
function Int64.umull32(a: number, b: number): (number, number)
	a = bit32.band(a, 0xFFFFFFFF)
	b = bit32.band(b, 0xFFFFFFFF)
	local a0: number = bit32.band(a, 0xFFFF)
	local a1: number = bit32.rshift(a, 16)
	local b0: number = bit32.band(b, 0xFFFF)
	local b1: number = bit32.rshift(b, 16)
	local p00: number = a0 * b0
	local p01: number = a0 * b1
	local p10: number = a1 * b0
	local p11: number = a1 * b1
	local mid: number = bit32.rshift(p00, 16) + bit32.band(p01, 0xFFFF) + bit32.band(p10, 0xFFFF)
	local lo: number = bit32.bor(bit32.band(p00, 0xFFFF), bit32.lshift(bit32.band(mid, 0xFFFF), 16))
	local hi: number = (p11 + bit32.rshift(p01, 16) + bit32.rshift(p10, 16) + bit32.rshift(mid, 16)) % TWO32
	return lo, hi
end

-- AArch64 `BFI Xd, Xn, #lsb, #width`: exact 64-bit bitfield insert across 32-bit limb boundaries
function Int64.bfi64(
	dstLo: number,
	dstHi: number,
	srcLo: number,
	srcHi: number,
	lsb: number,
	width: number
): (number, number)
	if width <= 0 then
		return dstLo, dstHi
	end
	if lsb == 0 and width >= 64 then
		return srcLo, srcHi
	end
	local mLo: number, mHi: number
	if width >= 64 then
		mLo, mHi = 0xFFFFFFFF, 0xFFFFFFFF
	elseif width == 32 then
		mLo, mHi = 0xFFFFFFFF, 0
	elseif width < 32 then
		mLo, mHi = bit32.lshift(1, width) - 1, 0
	else
		mLo, mHi = 0xFFFFFFFF, bit32.lshift(1, width - 32) - 1
	end
	local fLo: number = bit32.band(srcLo, mLo)
	local fHi: number = bit32.band(srcHi, mHi)
	local smLo: number, smHi: number = Int64.shl64(mLo, mHi, lsb)
	local sfLo: number, sfHi: number = Int64.shl64(fLo, fHi, lsb)
	return bit32.bor(bit32.band(dstLo, bit32.bnot(smLo)), sfLo),
		bit32.bor(bit32.band(dstHi, bit32.bnot(smHi)), sfHi)
end

-- AArch64 non-trapping `UDIV Xd, Xn, Xm`: returns `(0, 0)` when divisor is zero
function Int64.aarch64Udiv64(nlo: number, nhi: number, dlo: number, dhi: number): (number, number)
	if dlo == 0 and dhi == 0 then
		return 0, 0
	end
	local qlo: number, qhi: number = Int64.udivmod64(nlo, nhi, dlo, dhi)
	return qlo, qhi
end

-- AArch64 non-trapping `SDIV Xd, Xn, Xm`: returns `(0, 0)` on div-by-0, `(0, 0x80000000)` on `INT64_MIN / -1`
function Int64.aarch64Sdiv64(nlo: number, nhi: number, dlo: number, dhi: number): (number, number)
	if dlo == 0 and dhi == 0 then
		return 0, 0
	end
	local qlo: number, qhi: number = Int64.sdivmod64(nlo, nhi, dlo, dhi)
	return qlo, qhi
end

function Int64.band64(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	return bit32.band(alo, blo), bit32.band(ahi, bhi)
end

function Int64.bor64(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	return bit32.bor(alo, blo), bit32.bor(ahi, bhi)
end

function Int64.bxor64(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	return bit32.bxor(alo, blo), bit32.bxor(ahi, bhi)
end

function Int64.bnot64(lo: number, hi: number): (number, number)
	return bit32.bnot(lo), bit32.bnot(hi)
end

function Int64.byteswap64(lo: number, hi: number): (number, number)
	return bit32.byteswap(hi), bit32.byteswap(lo)
end

function Int64.shl64(lo: number, hi: number, s: number): (number, number)
	s = bit32.band(s % 64, 63)
	if s == 0 then
		return lo, hi
	elseif s < 32 then
		return bit32.lshift(lo, s), bit32.bor(bit32.lshift(hi, s), bit32.rshift(lo, 32 - s))
	else
		return 0, bit32.lshift(lo, s - 32)
	end
end

function Int64.shr64(lo: number, hi: number, s: number): (number, number)
	s = bit32.band(s % 64, 63)
	if s == 0 then
		return lo, hi
	elseif s < 32 then
		return bit32.bor(bit32.rshift(lo, s), bit32.lshift(hi, 32 - s)), bit32.rshift(hi, s)
	else
		return bit32.rshift(hi, s - 32), 0
	end
end

function Int64.sar64(lo: number, hi: number, s: number): (number, number)
	s = bit32.band(s % 64, 63)
	local signExt: number = if hi >= 0x80000000 then 0xFFFFFFFF else 0
	if s == 0 then
		return lo, hi
	elseif s < 32 then
		return bit32.bor(bit32.rshift(lo, s), bit32.lshift(hi, 32 - s)), bit32.arshift(hi, s)
	else
		return bit32.arshift(hi, s - 32), signExt
	end
end

function Int64.rol64(lo: number, hi: number, s: number): (number, number)
	s = bit32.band(s % 64, 63)
	if s == 0 then
		return lo, hi
	elseif s == 32 then
		return hi, lo
	elseif s < 32 then
		local inv: number = 32 - s
		return bit32.bor(bit32.lshift(lo, s), bit32.rshift(hi, inv)),
			bit32.bor(bit32.lshift(hi, s), bit32.rshift(lo, inv))
	else
		local k: number = s - 32
		local inv: number = 32 - k
		return bit32.bor(bit32.lshift(hi, k), bit32.rshift(lo, inv)),
			bit32.bor(bit32.lshift(lo, k), bit32.rshift(hi, inv))
	end
end

function Int64.ror64(lo: number, hi: number, s: number): (number, number)
	s = bit32.band(s % 64, 63)
	if s == 0 then
		return lo, hi
	end
	return Int64.rol64(lo, hi, 64 - s)
end

function Int64.clz64(lo: number, hi: number): number
	if hi ~= 0 then
		return bit32.countlz(hi)
	end
	return 32 + bit32.countlz(lo)
end

function Int64.ctz64(lo: number, hi: number): number
	if lo ~= 0 then
		return bit32.countrz(lo)
	end
	return 32 + bit32.countrz(hi)
end

function Int64.eq64(alo: number, ahi: number, blo: number, bhi: number): boolean
	return alo == blo and ahi == bhi
end

function Int64.cmpu64(alo: number, ahi: number, blo: number, bhi: number): number
	if ahi ~= bhi then
		return if ahi < bhi then -1 else 1
	end
	if alo ~= blo then
		return if alo < blo then -1 else 1
	end
	return 0
end

function Int64.cmps64(alo: number, ahi: number, blo: number, bhi: number): number
	local sa: number = Int64.sext32(ahi)
	local sb: number = Int64.sext32(bhi)
	if sa ~= sb then
		return if sa < sb then -1 else 1
	end
	if alo ~= blo then
		return if alo < blo then -1 else 1
	end
	return 0
end

function Int64.udivmod64(nlo: number, nhi: number, dlo: number, dhi: number): (number, number, number, number)
	if dlo == 0 and dhi == 0 then
		error("uint64 division by zero")
	end
	if nhi == 0 and dhi == 0 then
		return nlo // dlo, 0, nlo % dlo, 0
	end
	if nhi < dhi or (nhi == dhi and nlo < dlo) then
		return 0, 0, nlo, nhi
	end
	local clzD: number = Int64.clz64(dlo, dhi)
	local clzN: number = Int64.clz64(nlo, nhi)
	local shift: number = clzD - clzN
	local sdlo: number, sdhi: number = Int64.shl64(dlo, dhi, shift)
	local qlo: number, qhi: number, rlo: number, rhi: number = 0, 0, nlo, nhi
	for i = shift, 0, -1 do
		if rhi > sdhi or (rhi == sdhi and rlo >= sdlo) then
			rlo, rhi = Int64.sub64(rlo, rhi, sdlo, sdhi)
			if i < 32 then
				qlo = bit32.bor(qlo, bit32.lshift(1, i))
			else
				qhi = bit32.bor(qhi, bit32.lshift(1, i - 32))
			end
		end
		sdlo, sdhi = Int64.shr64(sdlo, sdhi, 1)
	end
	return qlo, qhi, rlo, rhi
end

function Int64.sdivmod64(nlo: number, nhi: number, dlo: number, dhi: number): (number, number, number, number, number)
	if dlo == 0 and dhi == 0 then
		error("int64 division by zero")
	end
	if nlo == 0x00000000 and nhi == 0x80000000 and dlo == 0xFFFFFFFF and dhi == 0xFFFFFFFF then
		return 0x00000000, 0x80000000, 0, 0, 1
	end
	local nNeg: boolean = nhi >= 0x80000000
	local dNeg: boolean = dhi >= 0x80000000
	local unlo: number, unhi: number = nlo, nhi
	if nNeg then
		unlo, unhi = Int64.sub64(0, 0, nlo, nhi)
	end
	local udlo: number, udhi: number = dlo, dhi
	if dNeg then
		udlo, udhi = Int64.sub64(0, 0, dlo, dhi)
	end
	local qlo: number, qhi: number, rlo: number, rhi: number = Int64.udivmod64(unlo, unhi, udlo, udhi)
	if nNeg ~= dNeg then
		qlo, qhi = Int64.sub64(0, 0, qlo, qhi)
	end
	if nNeg then
		rlo, rhi = Int64.sub64(0, 0, rlo, rhi)
	end
	return qlo, qhi, rlo, rhi, 0
end

return Int64
