--!strict
--!native
--!optimize 2

--[[
	src/vm/fmt_parse.luau
	Deterministic, bit-exact C99/POSIX/Android-Bionic AAPCS64 Formatting, Parsing,
	and C-String Token HLE Engine for Auto-Lifter v8 (`--v8`).

	ZERO reliance on host `string.format` for floating-point conversions (`%f`/`%e`/`%g`)
	and ZERO reliance on host `tonumber` for `strtof`/`strtod`/`atof`:
	  - Exact base-10^4 big-integer IEEE-754 binary64 -> decimal formatter with
	    round-to-nearest-ties-to-even, `-0.0` preservation, POSIX 2-digit minimum
	    exponent (`e+05`, `e-05`), and C99 `%g`/`%G` / `#` rules.
	  - Exact big-integer decimal & C99 hex-float -> IEEE-754 binary32 (`strtof`,
	    single-rounded — ZERO double-rounding through f64!) & binary64 (`strtod`/`atof`)
	    parser with round-to-nearest-ties-to-even and exact subnormal/overflow/underflow.
	  - Exact AAPCS64 variadic argument cursor (`X3..X7`/`X2..X7` + `D0..D7` + `[SP+off]`)
	    AND exact 32-byte AAPCS64 `struct __va_list` reader for `vsnprintf`.
	  - Fail-closed `%n` trap in `snprintf`/`vsnprintf`/`sprintf` (`FAIL_CLOSED_PRINTF_PERCENT_N`)
	    while supporting `%n` in `sscanf` (required by Sky UUID parsers `0x02A4ED3C`/`0x02A4F420`).
]]

local Int64 = require("./int64")

local TWO32: number = Int64.TWO32
local BIG_BASE: number = 10000 -- 10^4 per limb (max limb*limb = 10^8 << 2^53)

export type FmtHost = {
	loadU8: (number) -> number,
	storeU8: (number, number) -> (),
	loadU16: (number) -> number,
	storeU16: (number, number) -> (),
	loadU32: (number) -> number,
	storeU32: (number, number) -> (),
	loadU64: (number) -> (number, number),
	storeU64: (number, number, number) -> (),
	getX: (number) -> (number, number),
	setX: (number, number, number) -> (),
	getD: (number) -> (number, number),
	setD: (number, number, number) -> (),
	setS: (number, number) -> (),
	getSpLo: () -> number,
	allocHeap: (number) -> (number, number),
	getStrtokSave: () -> (number, number),
	setStrtokSave: (number, number) -> (),
}

local FmtParse = {}

-- ============================================================================
-- Exact Unsigned Big-Integer Arithmetic (Base 10^4 Little-Endian Limbs)
-- ============================================================================

type BigInt = { number }

local function bigTrim(a: BigInt): BigInt
	local n: number = #a
	while n > 0 and a[n] == 0 do
		a[n] = nil
		n -= 1
	end
	return a
end

local function bigZero(): BigInt
	return {}
end

local function bigIsZero(a: BigInt): boolean
	return #a == 0
end

local function bigIsOdd(a: BigInt): boolean
	return #a > 0 and (a[1] % 2) == 1
end

local function bigClone(a: BigInt): BigInt
	local n: number = #a
	local out: BigInt = table.create(n)
	for i = 1, n do
		out[i] = a[i]
	end
	return out
end

local function bigFromU64(lo: number, hi: number): BigInt
	-- Exact: lo, hi in [0, 2^32 - 1]
	local out: BigInt = {}
	local function addMul(v: number)
		local carry: number = v
		local idx: number = 1
		while carry > 0 do
			local cur: number = (out[idx] or 0) + carry
			out[idx] = cur % BIG_BASE
			carry = math.floor(cur / BIG_BASE)
			idx += 1
		end
	end
	if hi > 0 then
		-- hi * 2^32 = hi * 4294967296
		addMul(hi)
		-- multiply by 65536 twice (exact: 10^4 * 65536 = 6.55e8 << 2^53)
		for _ = 1, 2 do
			local carry: number = 0
			for i = 1, #out do
				local v: number = out[i] * 65536 + carry
				out[i] = v % BIG_BASE
				carry = math.floor(v / BIG_BASE)
			end
			while carry > 0 do
				table.insert(out, carry % BIG_BASE)
				carry = math.floor(carry / BIG_BASE)
			end
		end
	end
	if lo > 0 then
		addMul(lo)
	end
	return bigTrim(out)
end

local function bigFromDecString(digits: string): BigInt
	local len: number = #digits
	local out: BigInt = {}
	local i: number = len
	while i > 0 do
		local s: number = if i >= 4 then i - 3 else 1
		local chunk: number = tonumber(string.sub(digits, s, i)) or 0
		table.insert(out, chunk)
		i = s - 1
	end
	return bigTrim(out)
end

local function bigToDecString(a: BigInt): string
	local n: number = #a
	if n == 0 then
		return "0"
	end
	local parts: { string } = table.create(n)
	parts[1] = tostring(a[n])
	for i = n - 1, 1, -1 do
		local v: number = a[i]
		if v < 10 then
			parts[n - i + 1] = "000" .. tostring(v)
		elseif v < 100 then
			parts[n - i + 1] = "00" .. tostring(v)
		elseif v < 1000 then
			parts[n - i + 1] = "0" .. tostring(v)
		else
			parts[n - i + 1] = tostring(v)
		end
	end
	return table.concat(parts)
end

local function bigCmp(a: BigInt, b: BigInt): number
	local na: number = #a
	local nb: number = #b
	if na ~= nb then
		return if na > nb then 1 else -1
	end
	for i = na, 1, -1 do
		if a[i] ~= b[i] then
			return if a[i] > b[i] then 1 else -1
		end
	end
	return 0
end

local function bigAddSmallInPlace(a: BigInt, v: number)
	local carry: number = v
	local i: number = 1
	while carry > 0 do
		local cur: number = (a[i] or 0) + carry
		a[i] = cur % BIG_BASE
		carry = math.floor(cur / BIG_BASE)
		i += 1
	end
end

local function bigMulSmallInPlace(a: BigInt, m: number)
	if #a == 0 or m == 1 then
		return
	end
	if m == 0 then
		table.clear(a)
		return
	end
	local carry: number = 0
	for i = 1, #a do
		local v: number = a[i] * m + carry
		a[i] = v % BIG_BASE
		carry = math.floor(v / BIG_BASE)
	end
	while carry > 0 do
		table.insert(a, carry % BIG_BASE)
		carry = math.floor(carry / BIG_BASE)
	end
end

local function bigSubInPlace(a: BigInt, b: BigInt)
	-- Assumes a >= b
	local borrow: number = 0
	local na: number = #a
	local nb: number = #b
	for i = 1, na do
		local bv: number = if i <= nb then b[i] else 0
		local diff: number = a[i] - bv - borrow
		if diff < 0 then
			diff += BIG_BASE
			borrow = 1
		else
			borrow = 0
		end
		a[i] = diff
	end
	bigTrim(a)
end

local function bigMulPow2InPlace(a: BigInt, k: number)
	if #a == 0 or k <= 0 then
		return
	end
	local rem: number = k
	while rem >= 20 do
		bigMulSmallInPlace(a, 1048576) -- 2^20
		rem -= 20
	end
	if rem > 0 then
		bigMulSmallInPlace(a, bit32.lshift(1, rem))
	end
end

local function bigMulPow10InPlace(a: BigInt, k: number)
	if #a == 0 or k <= 0 then
		return
	end
	local fullLimbs: number = math.floor(k / 4)
	local remDigits: number = k % 4
	if remDigits > 0 then
		local mult: number = 1
		for _ = 1, remDigits do
			mult *= 10
		end
		bigMulSmallInPlace(a, mult)
	end
	if fullLimbs > 0 then
		local oldN: number = #a
		for i = oldN, 1, -1 do
			a[i + fullLimbs] = a[i]
		end
		for i = 1, fullLimbs do
			a[i] = 0
		end
	end
end

local function bigPow2(k: number): BigInt
	local r: BigInt = { 1 }
	bigMulPow2InPlace(r, k)
	return r
end

local function bigPow10(k: number): BigInt
	local r: BigInt = { 1 }
	bigMulPow10InPlace(r, k)
	return r
end

local function bigDivSmallInPlace(a: BigInt, d: number): number
	-- Divides a by small positive integer d (d <= 2^20), returns remainder
	local rem: number = 0
	for i = #a, 1, -1 do
		local cur: number = rem * BIG_BASE + a[i]
		a[i] = math.floor(cur / d)
		rem = cur % d
	end
	bigTrim(a)
	return rem
end

local function bigBitLen(a: BigInt): number
	if #a == 0 then
		return 0
	end
	local t: BigInt = bigClone(a)
	local bits: number = 0
	while #t > 1 or (#t == 1 and t[1] >= 1048576) do
		bigDivSmallInPlace(t, 1048576)
		bits += 20
	end
	if #t == 1 then
		local v: number = t[1]
		while v > 0 do
			v = math.floor(v / 2)
			bits += 1
		end
	end
	return bits
end

-- Exact BigInt divmod: returns (Q, R) with A = Q * B + R, 0 <= R < B
local function bigDivMod(a: BigInt, b: BigInt): (BigInt, BigInt)
	if bigIsZero(b) then
		error("FAIL_CLOSED_BIGINT_DIV_ZERO")
	end
	local c0: number = bigCmp(a, b)
	if c0 < 0 then
		return bigZero(), bigClone(a)
	end
	if c0 == 0 then
		return { 1 }, bigZero()
	end
	if #b == 1 then
		local q: BigInt = bigClone(a)
		local rem: number = bigDivSmallInPlace(q, b[1])
		return q, if rem > 0 then { rem } else bigZero()
	end

	local na: number = #a
	local q: BigInt = table.create(na, 0)
	local r: BigInt = bigZero()
	for i = na, 1, -1 do
		-- Shift r left by 1 base-10^4 limb and add a[i]
		if #r > 0 then
			for j = #r, 1, -1 do
				r[j + 1] = r[j]
			end
			r[1] = a[i]
		elseif a[i] > 0 then
			r[1] = a[i]
		end
		if bigCmp(r, b) >= 0 then
			-- Binary search exact quotient digit in [1, BIG_BASE - 1]
			local lo: number = 1
			local hi: number = BIG_BASE - 1
			local best: number = 1
			while lo <= hi do
				local mid: number = math.floor((lo + hi) * 0.5)
				local prod: BigInt = bigClone(b)
				bigMulSmallInPlace(prod, mid)
				local cmpRes: number = bigCmp(prod, r)
				if cmpRes <= 0 then
					best = mid
					lo = mid + 1
				else
					hi = mid - 1
				end
			end
			q[i] = best
			local prodBest: BigInt = bigClone(b)
			bigMulSmallInPlace(prodBest, best)
			bigSubInPlace(r, prodBest)
		end
	end
	return bigTrim(q), bigTrim(r)
end

-- Exact division of A by B with round-to-nearest-ties-to-even!
local function bigDivRoundEven(a: BigInt, b: BigInt): BigInt
	local q: BigInt, r: BigInt = bigDivMod(a, b)
	if not bigIsZero(r) then
		local twoR: BigInt = bigClone(r)
		bigMulSmallInPlace(twoR, 2)
		local cmp: number = bigCmp(twoR, b)
		if cmp > 0 or (cmp == 0 and bigIsOdd(q)) then
			bigAddSmallInPlace(q, 1)
		end
	end
	return q
end

-- Exact division of A by 2^k with round-to-nearest-ties-to-even (O(L) fast path for %f!)
local function bigDivPow2RoundEven(a: BigInt, k: number): BigInt
	if k <= 0 or bigIsZero(a) then
		return bigClone(a)
	end
	local q: BigInt = bigClone(a)
	local sticky: boolean = false
	local remK: number = k
	while remK > 20 do
		if bigIsZero(q) then
			return bigZero()
		end
		local r: number = bigDivSmallInPlace(q, 1048576)
		if r ~= 0 then
			sticky = true
		end
		remK -= 20
	end
	local d: number = bit32.lshift(1, remK)
	local half: number = bit32.lshift(1, remK - 1)
	local rem: number = bigDivSmallInPlace(q, d)
	if rem > half or (rem == half and (sticky or bigIsOdd(q))) then
		bigAddSmallInPlace(q, 1)
	end
	return q
end

-- ============================================================================
-- Exact IEEE-754 binary64 -> Decimal Formatting (%f, %F, %e, %E, %g, %G)
-- ============================================================================

local function formatExpSuffix(expChar: string, e10: number): string
	local signCh: string = if e10 < 0 then "-" else "+"
	local ae: number = if e10 < 0 then -e10 else e10
	if ae < 10 then
		return expChar .. signCh .. "0" .. tostring(ae)
	end
	return expChar .. signCh .. tostring(ae)
end

-- Returns (signPrefix, bodyStr, isSpecialInfOrNan)
function FmtParse.formatF64Bits(
	lo: number,
	hi: number,
	conv: string,
	prec: number,
	flagAlt: boolean,
	flagPlus: boolean,
	flagSpace: boolean
): (string, string, boolean)
	local sign: number = bit32.extract(hi, 31, 1)
	local expBits: number = bit32.extract(hi, 20, 11)
	local fracHi: number = bit32.band(hi, 0xFFFFF)
	local fracLo: number = bit32.band(lo, 0xFFFFFFFF)

	local isUpper: boolean = (conv == "F" or conv == "E" or conv == "G")
	local baseConv: string = string.lower(conv)
	local expChar: string = if isUpper then "E" else "e"

	local signPrefix: string = ""
	if sign == 1 then
		signPrefix = "-"
	elseif flagPlus then
		signPrefix = "+"
	elseif flagSpace then
		signPrefix = " "
	end

	-- Special values: Infinity and NaN
	if expBits == 0x7FF then
		if fracHi == 0 and fracLo == 0 then
			return signPrefix, if isUpper then "INF" else "inf", true
		else
			return signPrefix, if isUpper then "NAN" else "nan", true
		end
	end

	-- Exact zero (preserves -0.0!)
	if expBits == 0 and fracHi == 0 and fracLo == 0 then
		if baseConv == "f" then
			if prec > 0 then
				return signPrefix, "0." .. string.rep("0", prec), false
			elseif flagAlt then
				return signPrefix, "0.", false
			else
				return signPrefix, "0", false
			end
		elseif baseConv == "e" then
			local mant: string = if prec > 0
				then "0." .. string.rep("0", prec)
				elseif flagAlt then "0."
				else "0"
			return signPrefix, mant .. expChar .. "+00", false
		else -- "g"
			local p: number = if prec == 0 then 1 else prec
			if flagAlt then
				if p > 1 then
					return signPrefix, "0." .. string.rep("0", p - 1), false
				else
					return signPrefix, "0.", false
				end
			else
				return signPrefix, "0", false
			end
		end
	end

	-- Finite non-zero value: V = m * 2^e2
	local mHi: number
	local e2: number
	if expBits > 0 then
		mHi = bit32.bor(fracHi, 0x100000)
		e2 = expBits - 1075
	else
		mHi = fracHi
		e2 = -1074
	end
	local mBig: BigInt = bigFromU64(fracLo, mHi)

	-- Case 1: Fixed-point %f / %F
	if baseConv == "f" then
		local qBig: BigInt
		if e2 >= 0 then
			qBig = bigClone(mBig)
			bigMulPow2InPlace(qBig, e2)
			if prec > 0 then
				bigMulPow10InPlace(qBig, prec)
			end
		else
			local num: BigInt = bigClone(mBig)
			if prec > 0 then
				bigMulPow10InPlace(num, prec)
			end
			qBig = bigDivPow2RoundEven(num, -e2)
		end
		local dStr: string = bigToDecString(qBig)
		if prec == 0 then
			return signPrefix, if flagAlt then dStr .. "." else dStr, false
		end
		if #dStr <= prec then
			dStr = string.rep("0", prec + 1 - #dStr) .. dStr
		end
		local split: number = #dStr - prec
		return signPrefix, string.sub(dStr, 1, split) .. "." .. string.sub(dStr, split + 1), false
	end

	-- Case 2: %e / %E and %g / %G (exact rounding to P significant digits)
	local pSig: number
	if baseConv == "e" then
		pSig = prec + 1
	else
		pSig = if prec == 0 then 1 else prec
	end

	-- Exact rational V = num / den
	local num: BigInt
	local den: BigInt
	if e2 >= 0 then
		num = bigClone(mBig)
		bigMulPow2InPlace(num, e2)
		den = { 1 }
	else
		num = bigClone(mBig)
		den = bigPow2(-e2)
	end

	-- Find exact floor(log10(V)) using exact rational comparisons
	local mBitLen: number = bigBitLen(mBig)
	local e10: number = math.floor((e2 + mBitLen - 1) * 0.3010299956639812)

	-- Helper: compare V (= num/den) with 10^k
	local function cmpVWithPow10(k: number): number
		if k >= 0 then
			local rhs: BigInt = bigClone(den)
			bigMulPow10InPlace(rhs, k)
			return bigCmp(num, rhs)
		else
			local lhs: BigInt = bigClone(num)
			bigMulPow10InPlace(lhs, -k)
			return bigCmp(lhs, den)
		end
	end

	while cmpVWithPow10(e10) < 0 do
		e10 -= 1
	end
	while cmpVWithPow10(e10 + 1) >= 0 do
		e10 += 1
	end

	-- Scale V by 10^(pSig - 1 - e10) and round-to-nearest-ties-to-even
	local scale10: number = pSig - 1 - e10
	local qBig: BigInt
	if scale10 >= 0 then
		local nScaled: BigInt = bigClone(num)
		bigMulPow10InPlace(nScaled, scale10)
		if e2 >= 0 then
			qBig = nScaled
		else
			qBig = bigDivPow2RoundEven(nScaled, -e2)
		end
	else
		local dScaled: BigInt = bigClone(den)
		bigMulPow10InPlace(dScaled, -scale10)
		qBig = bigDivRoundEven(num, dScaled)
	end

	-- Check decimal rounding carry (Q == 10^pSig)
	local digits: string = bigToDecString(qBig)
	if #digits > pSig then
		e10 += 1
		digits = string.sub(digits, 1, pSig)
	elseif #digits < pSig then
		digits = string.rep("0", pSig - #digits) .. digits
	end

	if baseConv == "e" then
		local mant: string
		if prec > 0 then
			mant = string.sub(digits, 1, 1) .. "." .. string.sub(digits, 2)
		elseif flagAlt then
			mant = string.sub(digits, 1, 1) .. "."
		else
			mant = string.sub(digits, 1, 1)
		end
		return signPrefix, mant .. formatExpSuffix(expChar, e10), false
	end

	-- %g / %G exact C99 selection
	if e10 < -4 or e10 >= pSig then
		-- Scientific style
		local lead: string = string.sub(digits, 1, 1)
		local frac: string = string.sub(digits, 2)
		if not flagAlt then
			frac = string.gsub(frac, "0+$", "")
		end
		local mant: string
		if #frac > 0 then
			mant = lead .. "." .. frac
		elseif flagAlt then
			mant = lead .. "."
		else
			mant = lead
		end
		return signPrefix, mant .. formatExpSuffix(expChar, e10), false
	else
		-- Fixed style
		local intPart: string
		local fracPart: string
		if e10 >= 0 then
			intPart = string.sub(digits, 1, e10 + 1)
			fracPart = string.sub(digits, e10 + 2)
		else
			intPart = "0"
			fracPart = string.rep("0", -e10 - 1) .. digits
		end
		if not flagAlt then
			fracPart = string.gsub(fracPart, "0+$", "")
		end
		if #fracPart > 0 then
			return signPrefix, intPart .. "." .. fracPart, false
		elseif flagAlt then
			return signPrefix, intPart .. ".", false
		else
			return signPrefix, intPart, false
		end
	end
end

-- ============================================================================
-- Exact Decimal & Hex Float -> IEEE-754 binary32 (`strtof`) / binary64 (`strtod`/`atof`)
-- ============================================================================

local function isCSpaceByte(b: number): boolean
	return b == 32 or (b >= 9 and b <= 13)
end

local function isDigitByte(b: number): boolean
	return b >= 48 and b <= 57
end

local function hexValByte(b: number): number
	if b >= 48 and b <= 57 then
		return b - 48
	elseif b >= 65 and b <= 70 then
		return b - 55
	elseif b >= 97 and b <= 102 then
		return b - 87
	end
	return -1
end

local function parseFloatTokens(s: string): (boolean, number, string, string, number, number)
	-- Returns: (ok, signBit, kind["zero"|"inf"|"nan"|"dec"|"hex"], digits, expVal, consumedLen)
	local n: number = #s
	local i: number = 1
	while i <= n and isCSpaceByte(string.byte(s, i)) do
		i += 1
	end
	if i > n then
		return false, 0, "zero", "", 0, 0
	end

	local signBit: number = 0
	local c: number = string.byte(s, i)
	if c == 45 then -- '-'
		signBit = 1
		i += 1
	elseif c == 43 then -- '+'
		i += 1
	end
	if i > n then
		return false, 0, "zero", "", 0, 0
	end

	local restLower: string = string.lower(string.sub(s, i))
	if string.sub(restLower, 1, 8) == "infinity" then
		return true, signBit, "inf", "", 0, i + 7
	elseif string.sub(restLower, 1, 3) == "inf" then
		return true, signBit, "inf", "", 0, i + 2
	elseif string.sub(restLower, 1, 3) == "nan" then
		local endIdx: number = i + 2
		-- Optional C99 nan(n-char-sequence)
		if endIdx + 1 <= n and string.byte(s, endIdx + 1) == 40 then -- '('
			local j: number = endIdx + 2
			local validNanSeq: boolean = true
			while j <= n and string.byte(s, j) ~= 41 do
				local b: number = string.byte(s, j)
				local isAlnumUnder: boolean = (b >= 48 and b <= 57)
					or (b >= 65 and b <= 90)
					or (b >= 97 and b <= 122)
					or b == 95
				if not isAlnumUnder then
					validNanSeq = false
					break
				end
				j += 1
			end
			if validNanSeq and j <= n and string.byte(s, j) == 41 then
				endIdx = j
			end
		end
		return true, signBit, "nan", "", 0, endIdx
	end

	-- Check C99 hexadecimal float: 0x / 0X
	if i + 1 <= n and string.byte(s, i) == 48 and (string.byte(s, i + 1) == 120 or string.byte(s, i + 1) == 88) then
		local hStart: number = i + 2
		local j: number = hStart
		local hexDigits: { string } = {}
		local fracHexDigits: number = 0
		local seenDot: boolean = false
		local anyDigit: boolean = false
		while j <= n do
			local b: number = string.byte(s, j)
			if hexValByte(b) >= 0 then
				anyDigit = true
				table.insert(hexDigits, string.char(b))
				if seenDot then
					fracHexDigits += 1
				end
				j += 1
			elseif b == 46 and not seenDot then
				seenDot = true
				j += 1
			else
				break
			end
		end
		if anyDigit then
			local exp2: number = -fracHexDigits * 4
			-- Optional binary exponent p/P[+-]digits
			if j <= n and (string.byte(s, j) == 112 or string.byte(s, j) == 80) then
				local ej: number = j + 1
				local eSign: number = 1
				if ej <= n then
					local eb: number = string.byte(s, ej)
					if eb == 45 then
						eSign = -1
						ej += 1
					elseif eb == 43 then
						ej += 1
					end
				end
				local eVal: number = 0
				local anyExp: boolean = false
				while ej <= n and isDigitByte(string.byte(s, ej)) do
					anyExp = true
					if eVal < 10000000 then
						eVal = eVal * 10 + (string.byte(s, ej) - 48)
					end
					ej += 1
				end
				if anyExp then
					exp2 += eSign * eVal
					j = ej
				end
			end
			local hStr: string = string.gsub(table.concat(hexDigits), "^0+", "")
			if #hStr == 0 then
				return true, signBit, "zero", "", 0, j - 1
			end
			return true, signBit, "hex", hStr, exp2, j - 1
		end
		-- Fall through: `0` before `x` with no hex digits parses as decimal `0`!
	end

	-- Decimal float: [digits][.digits][e/E[+-]digits]
	local j: number = i
	local digitsBuf: { string } = {}
	local fracDigits: number = 0
	local seenDot: boolean = false
	local anyDigit: boolean = false
	while j <= n do
		local b: number = string.byte(s, j)
		if isDigitByte(b) then
			anyDigit = true
			table.insert(digitsBuf, string.char(b))
			if seenDot then
				fracDigits += 1
			end
			j += 1
		elseif b == 46 and not seenDot then
			seenDot = true
			j += 1
		else
			break
		end
	end
	if not anyDigit then
		return false, 0, "zero", "", 0, 0
	end

	local exp10: number = -fracDigits
	if j <= n and (string.byte(s, j) == 101 or string.byte(s, j) == 69) then
		local ej: number = j + 1
		local eSign: number = 1
		if ej <= n then
			local eb: number = string.byte(s, ej)
			if eb == 45 then
				eSign = -1
				ej += 1
			elseif eb == 43 then
				ej += 1
			end
		end
		local eVal: number = 0
		local anyExp: boolean = false
		while ej <= n and isDigitByte(string.byte(s, ej)) do
			anyExp = true
			if eVal < 10000000 then
				eVal = eVal * 10 + (string.byte(s, ej) - 48)
			end
			ej += 1
		end
		if anyExp then
			exp10 += eSign * eVal
			j = ej
		end
	end

	local dStr: string = string.gsub(table.concat(digitsBuf), "^0+", "")
	if #dStr == 0 then
		return true, signBit, "zero", "", 0, j - 1
	end
	-- Trim trailing zeros to keep BigInt minimal
	local tzMatch: string? = string.match(dStr, "0+$")
	if tzMatch ~= nil and #tzMatch > 0 then
		exp10 += #tzMatch
		dStr = string.sub(dStr, 1, #dStr - #tzMatch)
	end
	-- Cap significand at 780 digits with exact sticky trailing '1' (max binary64 exact decimal length is 767!)
	if #dStr > 780 then
		local tailNonZero: boolean = string.find(string.sub(dStr, 781), "[1-9]") ~= nil
		exp10 += (#dStr - 780)
		dStr = string.sub(dStr, 1, 780)
		if tailNonZero then
			dStr = dStr .. "1"
			exp10 -= 1
		end
	end
	return true, signBit, "dec", dStr, exp10, j - 1
end

-- Exact conversion of rational (num / den) to IEEE-754 (signBit, expField, fracHi, fracLo)
-- Works identically for binary32 (p=24, emin=-126, emax=127, bias=127)
-- and binary64 (p=53, emin=-1022, emax=1023, bias=1023) — ZERO double-rounding!
local function packRationalToIEEE(
	num: BigInt,
	den: BigInt,
	p: number,
	emin: number,
	emax: number
): (number, number) -- returns (expField, mantInt <= 2^53)
	-- Find exact e2 such that 2^e2 <= num/den < 2^(e2+1)
	local e2: number = bigBitLen(num) - bigBitLen(den)
	local function cmpWithPow2(k: number): number
		if k >= 0 then
			local rhs: BigInt = bigClone(den)
			bigMulPow2InPlace(rhs, k)
			return bigCmp(num, rhs)
		else
			local lhs: BigInt = bigClone(num)
			bigMulPow2InPlace(lhs, -k)
			return bigCmp(lhs, den)
		end
	end
	while cmpWithPow2(e2) < 0 do
		e2 -= 1
	end
	while cmpWithPow2(e2 + 1) >= 0 do
		e2 += 1
	end

	local subMinE2: number = emin - p
	if e2 < subMinE2 then
		return 0, 0 -- strictly below half of smallest subnormal
	end
	if e2 > emax then
		return emax - emin + 2, 0 -- Infinity
	end

	local isSubnormal: boolean = e2 < emin
	local shift: number = (if isSubnormal then emin else e2) - (p - 1)
	local scaledNum: BigInt = bigClone(num)
	local scaledDen: BigInt = bigClone(den)
	if shift >= 0 then
		bigMulPow2InPlace(scaledDen, shift)
	else
		bigMulPow2InPlace(scaledNum, -shift)
	end

	-- Compute exact Q (0 <= Q <= 2^p <= 2^53) and remainder R without any host tonumber!
	local qBig: BigInt, rBig: BigInt = bigDivMod(scaledNum, scaledDen)
	local qVal: number = 0
	for idx = #qBig, 1, -1 do
		qVal = qVal * BIG_BASE + qBig[idx]
	end
	if not bigIsZero(rBig) then
		local twoR: BigInt = bigClone(rBig)
		bigMulSmallInPlace(twoR, 2)
		local cmp: number = bigCmp(twoR, scaledDen)
		if cmp > 0 or (cmp == 0 and (qVal % 2) == 1) then
			qVal += 1
		end
	end

	local powPMinus1: number = 2 ^ (p - 1)
	local powP: number = powPMinus1 * 2
	local bias: number = emax
	if isSubnormal then
		if qVal >= powPMinus1 then
			return 1, 0 -- rounded up to smallest normal
		end
		return 0, qVal
	else
		if qVal >= powP then
			qVal = powPMinus1
			e2 += 1
		end
		if e2 > emax then
			return emax - emin + 2, 0 -- overflow to Infinity
		end
		return e2 + bias, qVal - powPMinus1
	end
end

local function hexDigitsToRational(hStr: string, exp2: number): (BigInt, BigInt)
	-- Exact BigInt from hex digits * 2^exp2
	-- Cap hex significand at 32 hex digits (128 bits >> 53 bits!) with sticky LSB
	local s: string = hStr
	local e2: number = exp2
	if #s > 32 then
		local tailNonZero: boolean = string.find(string.sub(s, 33), "[1-9a-fA-F]") ~= nil
		e2 += (#s - 32) * 4
		s = string.sub(s, 1, 32)
		if tailNonZero then
			s = s .. "1"
			e2 -= 4
		end
	end
	local num: BigInt = bigZero()
	for i = 1, #s do
		bigMulSmallInPlace(num, 16)
		bigAddSmallInPlace(num, hexValByte(string.byte(s, i)))
	end
	if e2 >= 0 then
		bigMulPow2InPlace(num, e2)
		return num, { 1 }
	else
		return num, bigPow2(-e2)
	end
end

-- Exact single-rounded binary64 parser (`strtod`/`atof`): returns (lo, hi, consumedLen)
function FmtParse.parseDecimalOrHexF64(s: string): (number, number, number)
	local ok, signBit, kind, digits, expVal, consumed = parseFloatTokens(s)
	if not ok then
		return 0, 0, 0
	end
	local signHi: number = bit32.lshift(signBit, 31)
	if kind == "zero" then
		return 0, signHi, consumed
	elseif kind == "inf" then
		return 0, bit32.bor(signHi, 0x7FF00000), consumed
	elseif kind == "nan" then
		-- Canonical ARM64 quiet NaN (preserving sign bit if `-nan`)
		return 0, bit32.bor(signHi, 0x7FF80000), consumed
	end

	local num: BigInt
	local den: BigInt
	if kind == "dec" then
		local mag10: number = expVal + #digits - 1
		if mag10 > 310 then
			return 0, bit32.bor(signHi, 0x7FF00000), consumed
		elseif mag10 < -326 then
			return 0, signHi, consumed
		end
		num = bigFromDecString(digits)
		if expVal >= 0 then
			bigMulPow10InPlace(num, expVal)
			den = { 1 }
		else
			den = bigPow10(-expVal)
		end
	else -- "hex"
		local mag2: number = expVal + #digits * 4
		if mag2 > 1100 then
			return 0, bit32.bor(signHi, 0x7FF00000), consumed
		elseif mag2 < -1150 then
			return 0, signHi, consumed
		end
		num, den = hexDigitsToRational(digits, expVal)
	end

	local expField: number, frac52: number = packRationalToIEEE(num, den, 53, -1022, 1023)
	if expField >= 0x7FF then
		return 0, bit32.bor(signHi, 0x7FF00000), consumed
	end
	local fracHi: number = math.floor(frac52 / TWO32)
	local fracLo: number = frac52 - fracHi * TWO32
	local hi: number = bit32.bor(signHi, bit32.lshift(expField, 20), fracHi)
	return fracLo, hi, consumed
end

-- Exact SINGLE-ROUNDED binary32 parser (`strtof`): ZERO double-rounding through f64!
function FmtParse.parseDecimalOrHexF32(s: string): (number, number)
	local ok, signBit, kind, digits, expVal, consumed = parseFloatTokens(s)
	if not ok then
		return 0, 0
	end
	local signMask: number = bit32.lshift(signBit, 31)
	if kind == "zero" then
		return signMask, consumed
	elseif kind == "inf" then
		return bit32.bor(signMask, 0x7F800000), consumed
	elseif kind == "nan" then
		return bit32.bor(signMask, 0x7FC00000), consumed
	end

	local num: BigInt
	local den: BigInt
	if kind == "dec" then
		local mag10: number = expVal + #digits - 1
		if mag10 > 40 then
			return bit32.bor(signMask, 0x7F800000), consumed
		elseif mag10 < -47 then
			return signMask, consumed
		end
		num = bigFromDecString(digits)
		if expVal >= 0 then
			bigMulPow10InPlace(num, expVal)
			den = { 1 }
		else
			den = bigPow10(-expVal)
		end
	else -- "hex"
		local mag2: number = expVal + #digits * 4
		if mag2 > 200 then
			return bit32.bor(signMask, 0x7F800000), consumed
		elseif mag2 < -220 then
			return signMask, consumed
		end
		num, den = hexDigitsToRational(digits, expVal)
	end

	local expField: number, frac23: number = packRationalToIEEE(num, den, 24, -126, 127)
	if expField >= 0xFF then
		return bit32.bor(signMask, 0x7F800000), consumed
	end
	return bit32.bor(signMask, bit32.lshift(expField, 23), frac23), consumed
end

-- ============================================================================
-- Exact C99 `strtol` / `strtoul` / `strtoll` Integer Parser (base 0 or 2..36)
-- ============================================================================

local function charToDigit(b: number): number
	if b >= 48 and b <= 57 then
		return b - 48
	elseif b >= 65 and b <= 90 then
		return b - 55
	elseif b >= 97 and b <= 122 then
		return b - 87
	end
	return 99
end

-- Returns (lo, hi, consumedBytes) — consumedBytes == 0 if no digits parsed!
function FmtParse.parseStrInt64(s: string, baseArg: number, isUnsigned: boolean): (number, number, number)
	if baseArg ~= 0 and (baseArg < 2 or baseArg > 36) then
		return 0, 0, 0
	end
	local n: number = #s
	local i: number = 1
	while i <= n and isCSpaceByte(string.byte(s, i)) do
		i += 1
	end
	if i > n then
		return 0, 0, 0
	end

	local neg: boolean = false
	local c: number = string.byte(s, i)
	if c == 45 then
		neg = true
		i += 1
	elseif c == 43 then
		i += 1
	end
	if i > n then
		return 0, 0, 0
	end

	local base: number = baseArg
	if base == 0 then
		if string.byte(s, i) == 48 then
			if i + 2 <= n and (string.byte(s, i + 1) == 120 or string.byte(s, i + 1) == 88) and charToDigit(string.byte(s, i + 2)) < 16 then
				base = 16
				i += 2
			else
				base = 8
			end
		else
			base = 10
		end
	elseif base == 16 then
		if i + 2 <= n and string.byte(s, i) == 48 and (string.byte(s, i + 1) == 120 or string.byte(s, i + 1) == 88) and charToDigit(string.byte(s, i + 2)) < 16 then
			i += 2
		end
	end

	-- Exact 64-bit accumulation with overflow detection
	-- Limit: UINT64_MAX = 0xFFFFFFFF_FFFFFFFF; signed: INT64_MAX = 0x7FFFFFFF_FFFFFFFF, INT64_MIN mag = 0x80000000_00000000
	local accLo: number = 0
	local accHi: number = 0
	local anyDigit: boolean = false
	local overflow: boolean = false

	while i <= n do
		local d: number = charToDigit(string.byte(s, i))
		if d >= base then
			break
		end
		anyDigit = true
		if not overflow then
			-- Multiply (accLo, accHi) by base + d in exact 64-bit unsigned arithmetic
			local loProd: number = accLo * base + d
			local carry: number = math.floor(loProd / TWO32)
			local newLo: number = loProd - carry * TWO32
			local hiProd: number = accHi * base + carry
			if hiProd >= TWO32 then
				overflow = true
			else
				accLo = newLo
				accHi = hiProd
			end
		end
		i += 1
	end

	if not anyDigit then
		return 0, 0, 0
	end

	local consumed: number = i - 1
	if isUnsigned then
		if overflow then
			return 0xFFFFFFFF, 0xFFFFFFFF, consumed
		end
		if neg then
			local nLo: number, nHi: number = Int64.neg64(accLo, accHi)
			return nLo, nHi, consumed
		end
		return accLo, accHi, consumed
	else
		if neg then
			if overflow or accHi > 0x80000000 or (accHi == 0x80000000 and accLo > 0) then
				return 0x00000000, 0x80000000, consumed -- INT64_MIN
			end
			if accHi == 0x80000000 and accLo == 0 then
				return 0x00000000, 0x80000000, consumed
			end
			local nLo: number, nHi: number = Int64.neg64(accLo, accHi)
			return nLo, nHi, consumed
		else
			if overflow or accHi >= 0x80000000 then
				return 0xFFFFFFFF, 0x7FFFFFFF, consumed -- INT64_MAX
			end
			return accLo, accHi, consumed
		end
	end
end

-- ============================================================================
-- Exact C99/POSIX Formatting Engine (`snprintf` / `vsnprintf` / `sprintf`)
-- ============================================================================

local function readCStrHost(host: FmtHost, ptrLo: number, maxLen: number?): string
	local bytes: { number } = {}
	local cur: number = bit32.band(ptrLo, 0xFFFFFFFF)
	local limit: number = if maxLen ~= nil then maxLen else 65536
	local k: number = 0
	while k < limit do
		local b: number = host.loadU8(cur)
		if b == 0 then
			break
		end
		k += 1
		bytes[k] = b
		cur = (cur + 1) % TWO32
	end
	if k == 0 then
		return ""
	end
	local chunks: { string } = {}
	local pos: number = 1
	while pos <= k do
		local stop: number = if pos + 1023 <= k then pos + 1023 else k
		table.insert(chunks, string.char(table.unpack(bytes, pos, stop)))
		pos = stop + 1
	end
	return table.concat(chunks)
end

local function u64ToBaseString(lo: number, hi: number, base: number, upper: boolean): string
	if lo == 0 and hi == 0 then
		return "0"
	end
	local alphabet: string = if upper then "0123456789ABCDEF" else "0123456789abcdef"
	local qLo: number = lo
	local qHi: number = hi
	local digits: { string } = {}
	while qHi > 0 or qLo > 0 do
		-- Exact 64-bit / small base
		local hiRem: number = qHi % base
		local newHi: number = math.floor(qHi / base)
		local combined: number = hiRem * TWO32 + qLo
		local rem: number = combined % base
		local newLo: number = math.floor(combined / base)
		table.insert(digits, string.sub(alphabet, rem + 1, rem + 1))
		qLo = newLo
		qHi = newHi
	end
	local n: number = #digits
	local rev: { string } = table.create(n)
	for i = 1, n do
		rev[i] = digits[n - i + 1]
	end
	return table.concat(rev)
end

type VaCursor = {
	nextGp: () -> (number, number),
	nextFp: () -> (number, number),
}

local function makeDirectVaCursor(host: FmtHost, firstGpReg: number): VaCursor
	local gpIdx: number = firstGpReg
	local fpIdx: number = 0
	local stackPtr: number = bit32.band(host.getSpLo(), 0xFFFFFFFF)
	return {
		nextGp = function(): (number, number)
			if gpIdx <= 7 then
				local r: number = gpIdx
				gpIdx += 1
				return host.getX(r)
			end
			local lo: number, hi: number = host.loadU64(stackPtr)
			stackPtr = (stackPtr + 8) % TWO32
			return lo, hi
		end,
		nextFp = function(): (number, number)
			if fpIdx <= 7 then
				local r: number = fpIdx
				fpIdx += 1
				return host.getD(r)
			end
			local lo: number, hi: number = host.loadU64(stackPtr)
			stackPtr = (stackPtr + 8) % TWO32
			return lo, hi
		end,
	}
end

local function makeVaListCursor(host: FmtHost, vaListPtrLo: number): VaCursor
	-- Exact 32-byte AAPCS64 `struct __va_list` (verified on 0x02A4E2BC!):
	--   +0x00: __stack (u64)
	--   +0x08: __gr_top (u64)
	--   +0x10: __vr_top (u64)
	--   +0x18: __gr_offs (i32)
	--   +0x1C: __vr_offs (i32)
	local base: number = bit32.band(vaListPtrLo, 0xFFFFFFFF)
	local stackPtr: number, _ = host.loadU64(base)
	local grTop: number, _ = host.loadU64((base + 8) % TWO32)
	local vrTop: number, _ = host.loadU64((base + 16) % TWO32)
	local grOffsU: number = host.loadU32((base + 24) % TWO32)
	local vrOffsU: number = host.loadU32((base + 28) % TWO32)
	local grOffs: number = if grOffsU >= 0x80000000 then grOffsU - TWO32 else grOffsU
	local vrOffs: number = if vrOffsU >= 0x80000000 then vrOffsU - TWO32 else vrOffsU

	return {
		nextGp = function(): (number, number)
			if grOffs < 0 and grOffs + 8 <= 0 then
				local addr: number = (grTop + grOffs) % TWO32
				grOffs += 8
				return host.loadU64(addr)
			end
			local lo: number, hi: number = host.loadU64(stackPtr)
			stackPtr = (stackPtr + 8) % TWO32
			return lo, hi
		end,
		nextFp = function(): (number, number)
			if vrOffs < 0 and vrOffs + 16 <= 0 then
				local addr: number = (vrTop + vrOffs) % TWO32
				vrOffs += 16
				return host.loadU64(addr)
			end
			local lo: number, hi: number = host.loadU64(stackPtr)
			stackPtr = (stackPtr + 8) % TWO32
			return lo, hi
		end,
	}
end

local function formatCore(host: FmtHost, fmt: string, va: VaCursor): string
	local out: { string } = {}
	local n: number = #fmt
	local i: number = 1
	while i <= n do
		local pct: number? = string.find(fmt, "%", i, true)
		if pct == nil then
			table.insert(out, string.sub(fmt, i))
			break
		end
		if pct > i then
			table.insert(out, string.sub(fmt, i, pct - 1))
		end
		i = pct + 1
		if i > n then
			error("FAIL_CLOSED_UNSUPPORTED_PRINTF_SPEC: trailing %")
		end
		if string.byte(fmt, i) == 37 then -- "%%"
			table.insert(out, "%")
			i += 1
			continue
		end

		-- 1. Flags: '-', '+', ' ', '#', '0'
		local flagLeft: boolean = false
		local flagPlus: boolean = false
		local flagSpace: boolean = false
		local flagAlt: boolean = false
		local flagZero: boolean = false
		while i <= n do
			local b: number = string.byte(fmt, i)
			if b == 45 then
				flagLeft = true
			elseif b == 43 then
				flagPlus = true
			elseif b == 32 then
				flagSpace = true
			elseif b == 35 then
				flagAlt = true
			elseif b == 48 then
				flagZero = true
			else
				break
			end
			i += 1
		end

		-- 2. Width (literal or '*')
		local width: number = 0
		if i <= n and string.byte(fmt, i) == 42 then -- '*'
			local wLo: number, _ = va.nextGp()
			local wSigned: number = if wLo >= 0x80000000 then wLo - TWO32 else wLo
			if wSigned < 0 then
				flagLeft = true
				width = -wSigned
			else
				width = wSigned
			end
			i += 1
		else
			while i <= n and isDigitByte(string.byte(fmt, i)) do
				width = width * 10 + (string.byte(fmt, i) - 48)
				i += 1
			end
		end

		-- 3. Precision (optional '.' + literal or '*')
		local hasPrec: boolean = false
		local prec: number = 0
		if i <= n and string.byte(fmt, i) == 46 then -- '.'
			hasPrec = true
			i += 1
			if i <= n and string.byte(fmt, i) == 42 then -- '*'
				local pLo: number, _ = va.nextGp()
				local pSigned: number = if pLo >= 0x80000000 then pLo - TWO32 else pLo
				if pSigned < 0 then
					hasPrec = false
					prec = 0
				else
					prec = pSigned
				end
				i += 1
			else
				while i <= n and isDigitByte(string.byte(fmt, i)) do
					prec = prec * 10 + (string.byte(fmt, i) - 48)
					i += 1
				end
			end
		end

		-- 4. Length modifier: hh, h, ll, l, z, t, j
		local lenMod: string = ""
		if i <= n then
			local ch: string = string.sub(fmt, i, i)
			if ch == "h" then
				if i + 1 <= n and string.sub(fmt, i + 1, i + 1) == "h" then
					lenMod = "hh"
					i += 2
				else
					lenMod = "h"
					i += 1
				end
			elseif ch == "l" then
				if i + 1 <= n and string.sub(fmt, i + 1, i + 1) == "l" then
					lenMod = "ll"
					i += 2
				else
					lenMod = "l"
					i += 1
				end
			elseif ch == "z" or ch == "t" or ch == "j" then
				lenMod = ch
				i += 1
			end
		end

		if i > n then
			error("FAIL_CLOSED_UNSUPPORTED_PRINTF_SPEC: truncated specifier")
		end
		local spec: string = string.sub(fmt, i, i)
		i += 1

		-- Fail-closed security guard on `%n`!
		if spec == "n" then
			error("FAIL_CLOSED_PRINTF_PERCENT_N: %n write forbidden in deterministic printf HLE")
		end

		local isLong64: boolean = (lenMod == "l" or lenMod == "ll" or lenMod == "z" or lenMod == "t" or lenMod == "j")

		local prefix: string = ""
		local body: string = ""
		local allowZeroPad: boolean = flagZero and not flagLeft

		if spec == "d" or spec == "i" then
			local aLo: number, aHi: number = va.nextGp()
			local neg: boolean = false
			local magLo: number
			local magHi: number
			if lenMod == "hh" then
				local v: number = bit32.band(aLo, 0xFF)
				if v >= 128 then
					neg = true
					magLo = 256 - v
				else
					magLo = v
				end
				magHi = 0
			elseif lenMod == "h" then
				local v: number = bit32.band(aLo, 0xFFFF)
				if v >= 32768 then
					neg = true
					magLo = 65536 - v
				else
					magLo = v
				end
				magHi = 0
			elseif isLong64 then
				if aHi >= 0x80000000 then
					neg = true
					magLo, magHi = Int64.neg64(aLo, aHi)
				else
					magLo, magHi = aLo, aHi
				end
			else
				local v: number = bit32.band(aLo, 0xFFFFFFFF)
				if v >= 0x80000000 then
					neg = true
					magLo = TWO32 - v
				else
					magLo = v
				end
				magHi = 0
			end
			if neg then
				prefix = "-"
			elseif flagPlus then
				prefix = "+"
			elseif flagSpace then
				prefix = " "
			end
			if hasPrec then
				allowZeroPad = false
			end
			if hasPrec and prec == 0 and magLo == 0 and magHi == 0 then
				body = ""
			else
				body = u64ToBaseString(magLo, magHi, 10, false)
				if hasPrec and #body < prec then
					body = string.rep("0", prec - #body) .. body
				end
			end
		elseif spec == "u" or spec == "o" or spec == "x" or spec == "X" then
			local aLo: number, aHi: number = va.nextGp()
			local vLo: number
			local vHi: number
			if lenMod == "hh" then
				vLo, vHi = bit32.band(aLo, 0xFF), 0
			elseif lenMod == "h" then
				vLo, vHi = bit32.band(aLo, 0xFFFF), 0
			elseif isLong64 then
				vLo, vHi = aLo, aHi
			else
				vLo, vHi = bit32.band(aLo, 0xFFFFFFFF), 0
			end
			local base: number = if spec == "u" then 10 elseif spec == "o" then 8 else 16
			if hasPrec then
				allowZeroPad = false
			end
			local isZero: boolean = (vLo == 0 and vHi == 0)
			if hasPrec and prec == 0 and isZero then
				body = if (spec == "o" and flagAlt) then "0" else ""
			else
				body = u64ToBaseString(vLo, vHi, base, spec == "X")
				if hasPrec and #body < prec then
					body = string.rep("0", prec - #body) .. body
				end
				if flagAlt then
					if spec == "o" and string.sub(body, 1, 1) ~= "0" then
						body = "0" .. body
					elseif (spec == "x" or spec == "X") and not isZero then
						prefix = if spec == "X" then "0X" else "0x"
					end
				end
			end
		elseif spec == "c" then
			if lenMod == "l" then
				error("FAIL_CLOSED_UNSUPPORTED_PRINTF_SPEC: %lc unsupported")
			end
			local aLo: number, _ = va.nextGp()
			body = string.char(bit32.band(aLo, 0xFF))
			allowZeroPad = false
		elseif spec == "s" then
			if lenMod == "l" then
				error("FAIL_CLOSED_UNSUPPORTED_PRINTF_SPEC: %ls unsupported")
			end
			local pLo: number, pHi: number = va.nextGp()
			if pLo == 0 and pHi == 0 then
				body = "(null)"
				if hasPrec and #body > prec then
					body = string.sub(body, 1, prec)
				end
			else
				body = readCStrHost(host, pLo, if hasPrec then prec else nil)
			end
			allowZeroPad = false
		elseif spec == "p" then
			local pLo: number, pHi: number = va.nextGp()
			if pLo == 0 and pHi == 0 then
				prefix = "0x"
				body = "0"
			else
				prefix = "0x"
				body = u64ToBaseString(pLo, pHi, 16, false)
			end
			allowZeroPad = false
		elseif spec == "f" or spec == "F" or spec == "e" or spec == "E" or spec == "g" or spec == "G" then
			local dLo: number, dHi: number = va.nextFp()
			local effPrec: number = if hasPrec then prec else 6
			local sp, bd, isSpec = FmtParse.formatF64Bits(dLo, dHi, spec, effPrec, flagAlt, flagPlus, flagSpace)
			prefix = sp
			body = bd
			if isSpec then
				allowZeroPad = false
			end
		else
			error(string.format("FAIL_CLOSED_UNSUPPORTED_PRINTF_SPEC: %%%s%s", lenMod, spec))
		end

		local totalLen: number = #prefix + #body
		if width > totalLen then
			local padN: number = width - totalLen
			if flagLeft then
				table.insert(out, prefix .. body .. string.rep(" ", padN))
			elseif allowZeroPad then
				table.insert(out, prefix .. string.rep("0", padN) .. body)
			else
				table.insert(out, string.rep(" ", padN) .. prefix .. body)
			end
		else
			table.insert(out, prefix .. body)
		end
	end
	return table.concat(out)
end

-- ============================================================================
-- Exact C99 `sscanf` Engine (with `%2hhx`, `%n`, scansets, stack spillover)
-- ============================================================================

local function storeScanInt(host: FmtHost, ptrLo: number, lo: number, hi: number, lenMod: string)
	local p: number = bit32.band(ptrLo, 0xFFFFFFFF)
	if lenMod == "hh" then
		host.storeU8(p, bit32.band(lo, 0xFF))
	elseif lenMod == "h" then
		host.storeU16(p, bit32.band(lo, 0xFFFF))
	elseif lenMod == "l" or lenMod == "ll" or lenMod == "z" or lenMod == "t" or lenMod == "j" then
		host.storeU64(p, lo, hi)
	else
		host.storeU32(p, bit32.band(lo, 0xFFFFFFFF))
	end
end

local function runSscanf(host: FmtHost, input: string, fmt: string): number
	local va: VaCursor = makeDirectVaCursor(host, 2) -- X2..X7, then [SP+0], [SP+8], ...
	local inLen: number = #input
	local pos: number = 1 -- 1-based cursor into `input`
	local fmtLen: number = #fmt
	local fi: number = 1
	local assigned: number = 0

	while fi <= fmtLen do
		local fb: number = string.byte(fmt, fi)
		if isCSpaceByte(fb) then
			while fi <= fmtLen and isCSpaceByte(string.byte(fmt, fi)) do
				fi += 1
			end
			while pos <= inLen and isCSpaceByte(string.byte(input, pos)) do
				pos += 1
			end
		elseif fb ~= 37 then -- literal char
			if pos > inLen then
				return if assigned == 0 then 0xFFFFFFFF else assigned
			end
			if string.byte(input, pos) ~= fb then
				return assigned
			end
			pos += 1
			fi += 1
		else
			fi += 1
			if fi > fmtLen then
				break
			end
			if string.byte(fmt, fi) == 37 then -- "%%"
				while pos <= inLen and isCSpaceByte(string.byte(input, pos)) do
					pos += 1
				end
				if pos > inLen then
					return if assigned == 0 then 0xFFFFFFFF else assigned
				end
				if string.byte(input, pos) ~= 37 then
					return assigned
				end
				pos += 1
				fi += 1
				continue
			end

			local suppress: boolean = false
			if fi <= fmtLen and string.byte(fmt, fi) == 42 then -- '*'
				suppress = true
				fi += 1
			end

			local width: number = 0
			local hasWidth: boolean = false
			while fi <= fmtLen and isDigitByte(string.byte(fmt, fi)) do
				hasWidth = true
				width = width * 10 + (string.byte(fmt, fi) - 48)
				fi += 1
			end

			local lenMod: string = ""
			if fi <= fmtLen then
				local ch: string = string.sub(fmt, fi, fi)
				if ch == "h" then
					if fi + 1 <= fmtLen and string.sub(fmt, fi + 1, fi + 1) == "h" then
						lenMod = "hh"
						fi += 2
					else
						lenMod = "h"
						fi += 1
					end
				elseif ch == "l" then
					if fi + 1 <= fmtLen and string.sub(fmt, fi + 1, fi + 1) == "l" then
						lenMod = "ll"
						fi += 2
					else
						lenMod = "l"
						fi += 1
					end
				elseif ch == "z" or ch == "t" or ch == "j" then
					lenMod = ch
					fi += 1
				end
			end

			if fi > fmtLen then
				break
			end
			local spec: string = string.sub(fmt, fi, fi)
			fi += 1

			if spec == "n" then
				if not suppress then
					local outPtrLo: number, _ = va.nextGp()
					storeScanInt(host, outPtrLo, pos - 1, 0, lenMod)
				end
				continue
			elseif spec == "c" then
				local want: number = if hasWidth and width > 0 then width else 1
				if pos + want - 1 > inLen then
					return if assigned == 0 then 0xFFFFFFFF else assigned
				end
				if not suppress then
					local outPtrLo: number, _ = va.nextGp()
					local dst: number = bit32.band(outPtrLo, 0xFFFFFFFF)
					for k = 0, want - 1 do
						host.storeU8((dst + k) % TWO32, string.byte(input, pos + k))
					end
					assigned += 1
				end
				pos += want
			elseif spec == "[" then
				local negate: boolean = false
				if fi <= fmtLen and string.byte(fmt, fi) == 94 then -- '^'
					negate = true
					fi += 1
				end
				local inSet: { [number]: boolean } = {}
				local firstInSet: boolean = true
				while fi <= fmtLen do
					local sb: number = string.byte(fmt, fi)
					if sb == 93 and not firstInSet then -- ']'
						fi += 1
						break
					end
					firstInSet = false
					if fi + 2 <= fmtLen and string.byte(fmt, fi + 1) == 45 and string.byte(fmt, fi + 2) ~= 93 then
						local endB: number = string.byte(fmt, fi + 2)
						local loB: number = if sb < endB then sb else endB
						local hiB: number = if sb < endB then endB else sb
						for cb = loB, hiB do
							inSet[cb] = true
						end
						fi += 3
					else
						inSet[sb] = true
						fi += 1
					end
				end
				if pos > inLen then
					return if assigned == 0 then 0xFFFFFFFF else assigned
				end
				local maxC: number = if hasWidth and width > 0 then width else (inLen - pos + 1)
				local startPos: number = pos
				local matched: number = 0
				while pos <= inLen and matched < maxC do
					local b: number = string.byte(input, pos)
					local okMatch: boolean = if negate then not inSet[b] else (inSet[b] == true)
					if not okMatch then
						break
					end
					pos += 1
					matched += 1
				end
				if matched == 0 then
					return assigned
				end
				if not suppress then
					local outPtrLo: number, _ = va.nextGp()
					local dst: number = bit32.band(outPtrLo, 0xFFFFFFFF)
					for k = 0, matched - 1 do
						host.storeU8((dst + k) % TWO32, string.byte(input, startPos + k))
					end
					host.storeU8((dst + matched) % TWO32, 0)
					assigned += 1
				end
			elseif spec == "s" then
				while pos <= inLen and isCSpaceByte(string.byte(input, pos)) do
					pos += 1
				end
				if pos > inLen then
					return if assigned == 0 then 0xFFFFFFFF else assigned
				end
				local maxC: number = if hasWidth and width > 0 then width else (inLen - pos + 1)
				local startPos: number = pos
				local matched: number = 0
				while pos <= inLen and matched < maxC and not isCSpaceByte(string.byte(input, pos)) do
					pos += 1
					matched += 1
				end
				if matched == 0 then
					return assigned
				end
				if not suppress then
					local outPtrLo: number, _ = va.nextGp()
					local dst: number = bit32.band(outPtrLo, 0xFFFFFFFF)
					for k = 0, matched - 1 do
						host.storeU8((dst + k) % TWO32, string.byte(input, startPos + k))
					end
					host.storeU8((dst + matched) % TWO32, 0)
					assigned += 1
				end
			elseif spec == "d" or spec == "i" or spec == "u" or spec == "o" or spec == "x" or spec == "X" then
				while pos <= inLen and isCSpaceByte(string.byte(input, pos)) do
					pos += 1
				end
				if pos > inLen then
					return if assigned == 0 then 0xFFFFFFFF else assigned
				end
				local maxC: number = if hasWidth and width > 0 then width else (inLen - pos + 1)
				local slice: string = string.sub(input, pos, pos + maxC - 1)
				local base: number = if spec == "i"
					then 0
					elseif spec == "o" then 8
					elseif spec == "x" or spec == "X" then 16
					else 10
				local isUns: boolean = (spec == "u" or spec == "o" or spec == "x" or spec == "X")
				local vLo: number, vHi: number, used: number = FmtParse.parseStrInt64(slice, base, isUns)
				if used == 0 then
					return assigned
				end
				pos += used
				if not suppress then
					local outPtrLo: number, _ = va.nextGp()
					storeScanInt(host, outPtrLo, vLo, vHi, lenMod)
					assigned += 1
				end
			elseif spec == "f" or spec == "F" or spec == "e" or spec == "E" or spec == "g" or spec == "G" or spec == "a" or spec == "A" then
				while pos <= inLen and isCSpaceByte(string.byte(input, pos)) do
					pos += 1
				end
				if pos > inLen then
					return if assigned == 0 then 0xFFFFFFFF else assigned
				end
				local maxC: number = if hasWidth and width > 0 then width else (inLen - pos + 1)
				local slice: string = string.sub(input, pos, pos + maxC - 1)
				if lenMod == "l" or lenMod == "ll" then
					local dLo: number, dHi: number, used: number = FmtParse.parseDecimalOrHexF64(slice)
					if used == 0 then
						return assigned
					end
					pos += used
					if not suppress then
						local outPtrLo: number, _ = va.nextGp()
						host.storeU64(bit32.band(outPtrLo, 0xFFFFFFFF), dLo, dHi)
						assigned += 1
					end
				else
					local fBits: number, used: number = FmtParse.parseDecimalOrHexF32(slice)
					if used == 0 then
						return assigned
					end
					pos += used
					if not suppress then
						local outPtrLo: number, _ = va.nextGp()
						host.storeU32(bit32.band(outPtrLo, 0xFFFFFFFF), fBits)
						assigned += 1
					end
				end
			else
				error(string.format("FAIL_CLOSED_UNSUPPORTED_SCANF_SPEC: %%%s%s", lenMod, spec))
			end
		end
	end

	return assigned
end

-- ============================================================================
-- Unified Auto-Lifter v8 Pure C-ABI HLE Dispatcher (15 Symbols)
-- ============================================================================

local function asciiLower(b: number): number
	if b >= 65 and b <= 90 then
		return b + 32
	end
	return b
end

local function runStrtokCore(host: FmtHost, strLo: number, strHi: number, delimLo: number, saveLo: number, saveHi: number): (number, number, number, number)
	local pLo: number = strLo
	local pHi: number = strHi
	if pLo == 0 and pHi == 0 then
		pLo = saveLo
		pHi = saveHi
	end
	if pLo == 0 and pHi == 0 then
		return 0, 0, 0, 0
	end
	local delimSet: { [number]: boolean } = {}
	local dp: number = bit32.band(delimLo, 0xFFFFFFFF)
	while true do
		local db: number = host.loadU8(dp)
		if db == 0 then
			break
		end
		delimSet[db] = true
		dp = (dp + 1) % TWO32
	end
	local cur: number = bit32.band(pLo, 0xFFFFFFFF)
	while true do
		local b: number = host.loadU8(cur)
		if b == 0 then
			return 0, 0, 0, 0
		end
		if not delimSet[b] then
			break
		end
		cur = (cur + 1) % TWO32
	end
	local tokStart: number = cur
	while true do
		local b: number = host.loadU8(cur)
		if b == 0 then
			return tokStart, pHi, 0, 0
		end
		if delimSet[b] then
			host.storeU8(cur, 0)
			return tokStart, pHi, (cur + 1) % TWO32, pHi
		end
		cur = (cur + 1) % TWO32
	end
end

function FmtParse.callHle(host: FmtHost, sym: string)
	local x0Lo: number, x0Hi: number = host.getX(0)
	local x1Lo: number, x1Hi: number = host.getX(1)
	local x2Lo: number, x2Hi: number = host.getX(2)
	local x3Lo: number, _ = host.getX(3)

	if sym == "snprintf" or sym == "vsnprintf" then
		local fmtStr: string = readCStrHost(host, x2Lo)
		local va: VaCursor = if sym == "snprintf" then makeDirectVaCursor(host, 3) else makeVaListCursor(host, x3Lo)
		local formatted: string = formatCore(host, fmtStr, va)
		local totalLen: number = #formatted
		local nLimit: number = if x1Hi > 0 then TWO32 else x1Lo
		if nLimit > 0 then
			local dst: number = bit32.band(x0Lo, 0xFFFFFFFF)
			local copyN: number = if totalLen < nLimit - 1 then totalLen else (nLimit - 1)
			for k = 1, copyN do
				host.storeU8((dst + k - 1) % TWO32, string.byte(formatted, k))
			end
			host.storeU8((dst + copyN) % TWO32, 0)
		end
		host.setX(0, bit32.band(totalLen, 0xFFFFFFFF), 0)
	elseif sym == "sprintf" then
		local fmtStr: string = readCStrHost(host, x1Lo)
		local va: VaCursor = makeDirectVaCursor(host, 2)
		local formatted: string = formatCore(host, fmtStr, va)
		local totalLen: number = #formatted
		local dst: number = bit32.band(x0Lo, 0xFFFFFFFF)
		for k = 1, totalLen do
			host.storeU8((dst + k - 1) % TWO32, string.byte(formatted, k))
		end
		host.storeU8((dst + totalLen) % TWO32, 0)
		host.setX(0, bit32.band(totalLen, 0xFFFFFFFF), 0)
	elseif sym == "sscanf" then
		local inStr: string = readCStrHost(host, x0Lo)
		local fmtStr: string = readCStrHost(host, x1Lo)
		local rc: number = runSscanf(host, inStr, fmtStr)
		host.setX(0, bit32.band(rc, 0xFFFFFFFF), 0)
	elseif sym == "strtol" or sym == "strtoul" or sym == "strtoll" then
		local s: string = readCStrHost(host, x0Lo)
		local base: number = if x2Lo >= 0x80000000 then x2Lo - TWO32 else x2Lo
		local vLo: number, vHi: number, used: number = FmtParse.parseStrInt64(s, base, sym == "strtoul")
		if x1Lo ~= 0 or x1Hi ~= 0 then
			local endLo: number, endHi: number = Int64.add64(x0Lo, x0Hi, used, 0)
			host.storeU64(bit32.band(x1Lo, 0xFFFFFFFF), endLo, endHi)
		end
		host.setX(0, vLo, vHi)
	elseif sym == "strtod" then
		local s: string = readCStrHost(host, x0Lo)
		local dLo: number, dHi: number, used: number = FmtParse.parseDecimalOrHexF64(s)
		if x1Lo ~= 0 or x1Hi ~= 0 then
			local endLo: number, endHi: number = Int64.add64(x0Lo, x0Hi, used, 0)
			host.storeU64(bit32.band(x1Lo, 0xFFFFFFFF), endLo, endHi)
		end
		host.setD(0, dLo, dHi)
	elseif sym == "atof" then
		local s: string = readCStrHost(host, x0Lo)
		local dLo: number, dHi: number, _ = FmtParse.parseDecimalOrHexF64(s)
		host.setD(0, dLo, dHi)
	elseif sym == "strtof" then
		local s: string = readCStrHost(host, x0Lo)
		local fBits: number, used: number = FmtParse.parseDecimalOrHexF32(s)
		if x1Lo ~= 0 or x1Hi ~= 0 then
			local endLo: number, endHi: number = Int64.add64(x0Lo, x0Hi, used, 0)
			host.storeU64(bit32.band(x1Lo, 0xFFFFFFFF), endLo, endHi)
		end
		host.setS(0, fBits)
	elseif sym == "strcasecmp" then
		local p1: number = bit32.band(x0Lo, 0xFFFFFFFF)
		local p2: number = bit32.band(x1Lo, 0xFFFFFFFF)
		local diff: number = 0
		while true do
			local b1: number = asciiLower(host.loadU8(p1))
			local b2: number = asciiLower(host.loadU8(p2))
			if b1 ~= b2 or b1 == 0 then
				diff = (b1 - b2) % TWO32
				break
			end
			p1 = (p1 + 1) % TWO32
			p2 = (p2 + 1) % TWO32
		end
		host.setX(0, diff, 0)
	elseif sym == "strncasecmp" then
		local p1: number = bit32.band(x0Lo, 0xFFFFFFFF)
		local p2: number = bit32.band(x1Lo, 0xFFFFFFFF)
		local lim: number = if x2Hi > 0 then TWO32 else x2Lo
		local diff: number = 0
		local k: number = 0
		while k < lim do
			local b1: number = asciiLower(host.loadU8(p1))
			local b2: number = asciiLower(host.loadU8(p2))
			if b1 ~= b2 or b1 == 0 then
				diff = (b1 - b2) % TWO32
				break
			end
			p1 = (p1 + 1) % TWO32
			p2 = (p2 + 1) % TWO32
			k += 1
		end
		host.setX(0, diff, 0)
	elseif sym == "strdup" then
		local s: string = readCStrHost(host, x0Lo)
		local slen: number = #s
		local ptrLo: number, ptrHi: number = host.allocHeap(slen + 1)
		if ptrLo ~= 0 or ptrHi ~= 0 then
			local dst: number = bit32.band(ptrLo, 0xFFFFFFFF)
			for k = 1, slen do
				host.storeU8((dst + k - 1) % TWO32, string.byte(s, k))
			end
			host.storeU8((dst + slen) % TWO32, 0)
		end
		host.setX(0, ptrLo, ptrHi)
	elseif sym == "strtok_r" then
		local spAddr: number = bit32.band(x2Lo, 0xFFFFFFFF)
		local svLo: number, svHi: number = host.loadU64(spAddr)
		local tokLo: number, tokHi: number, nSvLo: number, nSvHi: number = runStrtokCore(host, x0Lo, x0Hi, x1Lo, svLo, svHi)
		host.storeU64(spAddr, nSvLo, nSvHi)
		host.setX(0, tokLo, tokHi)
	elseif sym == "strtok" then
		local svLo: number, svHi: number = host.getStrtokSave()
		local tokLo: number, tokHi: number, nSvLo: number, nSvHi: number = runStrtokCore(host, x0Lo, x0Hi, x1Lo, svLo, svHi)
		host.setStrtokSave(nSvLo, nSvHi)
		host.setX(0, tokLo, tokHi)
	else
		error("FAIL_CLOSED_UNSUPPORTED_V8_FMT_HLE: " .. sym)
	end
end

return FmtParse
