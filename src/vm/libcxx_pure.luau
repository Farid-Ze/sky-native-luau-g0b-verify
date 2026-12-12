--!strict
--!native
--!optimize 2

--[[
	src/vm/libcxx_pure.luau
	Deterministic, bit-exact [EKSAK 1:1] Android NDK ARM64 `libc++` (`std::__ndk1`)
	& Pure C (`lldiv`, `strcoll`) HLE Engine for Auto-Lifter v10 (`--v10`).

	Exact 24-byte Android NDK ARM64 little-endian `std::__ndk1::basic_string<char>` ABI:
	  - Short mode (`(b0 & 1) == 0`): len = b0 >> 1 (0..22), bytes at `this + 1 .. this + len`, NUL at `this + 1 + len`.
	  - Long mode  (`(b0 & 1) == 1`): cap_word = u64[this + 0] (alloc_bytes = cap_word & ~1, usable cap = alloc_bytes - 1),
	    size = u64[this + 8], data_ptr = u64[this + 16]; long buffers allocated/freed on `DeterministicHeap`
	    with 16-byte-aligned growth (`alloc_bytes = align16(max(32, 2*old_alloc, new_size + 1))`).
	  - AAPCS64 SRET rule: `to_string(i/u/f/d)` constructs its 24-byte returned `basic_string` at hidden pointer `X8`.
	  - ZERO host `math.*` transcendentals; float formatting & parsing delegate to `src/vm/fmt_parse.luau`.
]]

local C = require("./aarch64_cpu")
local I = require("./int64")
local F = require("./float754")
local FmtParse = require("./fmt_parse")

type CpuState = C.CpuState

local TWO32: number = I.TWO32
local MAX_SHORT_LEN: number = 22
local MAX_STRING_SIZE: number = 0x04000000
local MAX_SORT_ELEMS: number = 0x00400000

local M = {}

M.SYMBOLS = table.freeze({
	"lldiv",
	"strcoll",
	"_ZNSt6__ndk19to_stringEi",
	"_ZNSt6__ndk19to_stringEj",
	"_ZNSt6__ndk19to_stringEf",
	"_ZNSt6__ndk19to_stringEd",
	"_ZNSt6__ndk14stoiERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEEPmi",
	"_ZNSt6__ndk16stoullERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEEPmi",
	"_ZNSt6__ndk14stofERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEEPm",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEC1ERKS5_",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEC1ERKS5_mmRKS4_",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEaSERKS5_",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKc",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKcm",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKc",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKcm",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE9push_backEc",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6insertEmPKc",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7replaceEmmPKc",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7replaceEmmPKcm",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6resizeEmc",
	"_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7reserveEm",
	"_ZNKSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE4findEcm",
	"_ZNKSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE5rfindEcm",
	"_ZNKSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7compareEmmPKcm",
	"_ZNSt6__ndk16__sortIRNS_6__lessIjjEEPjEEvT0_S5_T_",
	"_ZNSt6__ndk16__sortIRNS_6__lessIiiEEPiEEvT0_S5_T_",
	"_ZNSt6__ndk16__sortIRNS_6__lessIffEEPfEEvT0_S5_T_",
	"_ZNSt6__ndk16__sortIRNS_6__lessIddEEPdEEvT0_S5_T_",
	"_ZNKSt6__ndk121__basic_string_commonILb1EE20__throw_length_errorEv",
	"_ZNKSt6__ndk120__vector_base_commonILb1EE20__throw_length_errorEv",
})

-- ============================================================================
-- Low-Level Memory & Android NDK ARM64 `basic_string<char>` (24B) Helpers
-- ============================================================================

local function alignUp16(n: number): number
	return bit32.band(n + 15, 0xFFFFFFF0)
end

local function checkLenBound(lo: number, hi: number): number
	if hi ~= 0 or lo > MAX_STRING_SIZE then
		error("FAIL_CLOSED_LIBCXX_LENGTH_ERROR: string size exceeds limit")
	end
	return lo
end

local function clampCount(nLo: number, nHi: number, maxAvail: number): number
	if nHi ~= 0 or nLo > maxAvail then
		return maxAvail
	end
	return nLo
end

local function readBytes(cpu: CpuState, addrLo: number, count: number): { number }
	local out: { number } = table.create(count)
	local base: number = bit32.band(addrLo, 0xFFFFFFFF)
	for i = 0, count - 1 do
		out[i + 1] = C.loadU8(cpu, (base + i) % TWO32)
	end
	return out
end

local function readCStrBytes(cpu: CpuState, addrLo: number): { number }
	local out: { number } = {}
	local base: number = bit32.band(addrLo, 0xFFFFFFFF)
	local i: number = 0
	while true do
		if i > MAX_STRING_SIZE then
			error("FAIL_CLOSED_LIBCXX_LENGTH_ERROR: unterminated C string")
		end
		local b: number = C.loadU8(cpu, (base + i) % TWO32)
		if b == 0 then
			break
		end
		out[i + 1] = b
		i += 1
	end
	return out
end

local function bytesToLuauStr(bytes: { number }): string
	local n: number = #bytes
	if n == 0 then
		return ""
	end
	local chars: { string } = table.create(n)
	for i = 1, n do
		chars[i] = string.char(bytes[i])
	end
	return table.concat(chars)
end

local function luauStrToBytes(s: string): { number }
	local n: number = #s
	local out: { number } = table.create(n)
	for i = 1, n do
		out[i] = string.byte(s, i)
	end
	return out
end

local function writeBytesWithNul(cpu: CpuState, dstLo: number, bytes: { number })
	local n: number = #bytes
	local base: number = bit32.band(dstLo, 0xFFFFFFFF)
	for i = 1, n do
		C.storeU8(cpu, (base + i - 1) % TWO32, bytes[i])
	end
	C.storeU8(cpu, (base + n) % TWO32, 0)
end

-- Returns (isLong, allocBytes, size, dataPtrLo, dataPtrHi)
local function inspectBasicString(cpu: CpuState, thisLo: number): (boolean, number, number, number, number)
	local base: number = bit32.band(thisLo, 0xFFFFFFFF)
	local b0: number = C.loadU8(cpu, base)
	if bit32.btest(b0, 1) then
		local capLo: number, capHi: number = C.loadU64(cpu, base)
		local szLo: number, szHi: number = C.loadU64(cpu, (base + 8) % TWO32)
		local dpLo: number, dpHi: number = C.loadU64(cpu, (base + 16) % TWO32)
		if capHi ~= 0 or szHi ~= 0 then
			error("FAIL_CLOSED_LIBCXX_LENGTH_ERROR: 64-bit basic_string cap/size exceeds 32-bit VM")
		end
		local allocBytes: number = bit32.band(capLo, 0xFFFFFFFE)
		return true, allocBytes, szLo, dpLo, dpHi
	else
		local sz: number = bit32.rshift(b0, 1)
		return false, 23, sz, (base + 1) % TWO32, 0
	end
end

local function readBasicStringBytes(cpu: CpuState, thisLo: number): { number }
	local _isLong: boolean, _alloc: number, sz: number, dpLo: number, _dpHi: number = inspectBasicString(cpu, thisLo)
	return readBytes(cpu, dpLo, sz)
end

-- Constructs a brand-new 24-byte `basic_string<char>` at uninitialized memory `thisLo`
local function constructFreshBasicString(cpu: CpuState, thisLo: number, bytes: { number })
	local base: number = bit32.band(thisLo, 0xFFFFFFFF)
	-- Deterministically zero all 24 bytes of the struct first
	C.storeU64(cpu, base, 0, 0)
	C.storeU64(cpu, (base + 8) % TWO32, 0, 0)
	C.storeU64(cpu, (base + 16) % TWO32, 0, 0)
	local n: number = #bytes
	if n > MAX_STRING_SIZE then
		error("FAIL_CLOSED_LIBCXX_LENGTH_ERROR: construct size exceeds limit")
	end
	if n <= MAX_SHORT_LEN then
		C.storeU8(cpu, base, bit32.lshift(n, 1))
		writeBytesWithNul(cpu, (base + 1) % TWO32, bytes)
	else
		local target: number = if n + 1 < 32 then 32 else n + 1
		local allocBytes: number = alignUp16(target)
		local ptr: number = C.allocHeapBytes(cpu, allocBytes)
		writeBytesWithNul(cpu, ptr, bytes)
		C.storeU64(cpu, base, bit32.bor(allocBytes, 1), 0)
		C.storeU64(cpu, (base + 8) % TWO32, n, 0)
		C.storeU64(cpu, (base + 16) % TWO32, ptr, 0)
	end
end

-- Mutates an existing valid `basic_string<char>` at `thisLo` to contain `newBytes`
-- Preserves long buffer if existing capacity suffices; grows 16B-aligned on `DeterministicHeap` otherwise.
local function setBasicStringBytes(cpu: CpuState, thisLo: number, newBytes: { number })
	local base: number = bit32.band(thisLo, 0xFFFFFFFF)
	local newLen: number = #newBytes
	if newLen > MAX_STRING_SIZE then
		error("FAIL_CLOSED_LIBCXX_LENGTH_ERROR: mutated string size exceeds limit")
	end
	local isLong: boolean, oldAlloc: number, _oldSz: number, oldDpLo: number, oldDpHi: number = inspectBasicString(cpu, base)
	local needed: number = newLen + 1
	if isLong then
		if oldAlloc >= needed then
			writeBytesWithNul(cpu, oldDpLo, newBytes)
			C.storeU64(cpu, (base + 8) % TWO32, newLen, 0)
		else
			local doubled: number = oldAlloc * 2
			local target: number = if needed > doubled then needed else doubled
			if target < 32 then
				target = 32
			end
			local newAlloc: number = alignUp16(target)
			local newPtr: number = C.allocHeapBytes(cpu, newAlloc)
			writeBytesWithNul(cpu, newPtr, newBytes)
			if oldDpLo ~= 0 or oldDpHi ~= 0 then
				C.freeHeapPtr(cpu, oldDpLo, oldDpHi)
			end
			C.storeU64(cpu, base, bit32.bor(newAlloc, 1), 0)
			C.storeU64(cpu, (base + 8) % TWO32, newLen, 0)
			C.storeU64(cpu, (base + 16) % TWO32, newPtr, 0)
		end
	else
		if newLen <= MAX_SHORT_LEN then
			C.storeU8(cpu, base, bit32.lshift(newLen, 1))
			writeBytesWithNul(cpu, (base + 1) % TWO32, newBytes)
		else
			local target: number = if needed < 32 then 32 else needed
			local newAlloc: number = alignUp16(target)
			local newPtr: number = C.allocHeapBytes(cpu, newAlloc)
			writeBytesWithNul(cpu, newPtr, newBytes)
			C.storeU64(cpu, base, bit32.bor(newAlloc, 1), 0)
			C.storeU64(cpu, (base + 8) % TWO32, newLen, 0)
			C.storeU64(cpu, (base + 16) % TWO32, newPtr, 0)
		end
	end
end

local function reserveBasicString(cpu: CpuState, thisLo: number, reqCap: number)
	local base: number = bit32.band(thisLo, 0xFFFFFFFF)
	if reqCap > MAX_STRING_SIZE then
		error("FAIL_CLOSED_LIBCXX_LENGTH_ERROR: reserve size exceeds limit")
	end
	local isLong: boolean, oldAlloc: number, oldSz: number, oldDpLo: number, oldDpHi: number = inspectBasicString(cpu, base)
	local curCap: number = if isLong then oldAlloc - 1 else MAX_SHORT_LEN
	if reqCap <= curCap then
		return
	end
	local curBytes: { number } = readBytes(cpu, oldDpLo, oldSz)
	local needed: number = reqCap + 1
	local target: number = needed
	if isLong then
		local doubled: number = oldAlloc * 2
		if doubled > target then
			target = doubled
		end
	end
	if target < 32 then
		target = 32
	end
	local newAlloc: number = alignUp16(target)
	local newPtr: number = C.allocHeapBytes(cpu, newAlloc)
	writeBytesWithNul(cpu, newPtr, curBytes)
	if isLong and (oldDpLo ~= 0 or oldDpHi ~= 0) then
		C.freeHeapPtr(cpu, oldDpLo, oldDpHi)
	end
	C.storeU64(cpu, base, bit32.bor(newAlloc, 1), 0)
	C.storeU64(cpu, (base + 8) % TWO32, oldSz, 0)
	C.storeU64(cpu, (base + 16) % TWO32, newPtr, 0)
end

-- ============================================================================
-- Exact Checked Integer Parsing (`stoi` / `stoull`) & Float Parsing (`stof`)
-- ============================================================================

local function isCSpaceByte(b: number): boolean
	return b == 32 or (b >= 9 and b <= 13)
end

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

-- Exact 64-bit integer parser with explicit overflow boolean (for C++ `stoi`/`stoull` exceptions)
local function parseInt64Checked(s: string, baseArg: number, isUnsigned: boolean): (number, number, number, boolean)
	if baseArg ~= 0 and (baseArg < 2 or baseArg > 36) then
		return 0, 0, 0, false
	end
	local n: number = #s
	local i: number = 1
	while i <= n and isCSpaceByte(string.byte(s, i)) do
		i += 1
	end
	if i > n then
		return 0, 0, 0, false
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
		return 0, 0, 0, false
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
		return 0, 0, 0, false
	end
	local consumed: number = i - 1
	if isUnsigned then
		if overflow then
			return 0xFFFFFFFF, 0xFFFFFFFF, consumed, true
		end
		if neg then
			local nLo: number, nHi: number = I.neg64(accLo, accHi)
			return nLo, nHi, consumed, false
		end
		return accLo, accHi, consumed, false
	else
		if neg then
			if overflow or accHi > 0x80000000 or (accHi == 0x80000000 and accLo > 0) then
				return 0x00000000, 0x80000000, consumed, true
			end
			if accHi == 0x80000000 and accLo == 0 then
				return 0x00000000, 0x80000000, consumed, false
			end
			local nLo: number, nHi: number = I.neg64(accLo, accHi)
			return nLo, nHi, consumed, false
		else
			if overflow or accHi >= 0x80000000 then
				return 0xFFFFFFFF, 0x7FFFFFFF, consumed, true
			end
			return accLo, accHi, consumed, false
		end
	end
end

local function isExplicitInfPrefix(s: string): boolean
	local stripped: string = string.gsub(s, "^%s+", "")
	local trimmed: string = string.lower(stripped)
	if string.sub(trimmed, 1, 1) == "+" or string.sub(trimmed, 1, 1) == "-" then
		trimmed = string.sub(trimmed, 2)
	end
	return string.sub(trimmed, 1, 3) == "inf"
end

-- ============================================================================
-- Deterministic Stable Bottom-Up Mergesort (`__sort<uint32/int32/float/double>`)
-- ============================================================================

local function sortU32InPlace(cpu: CpuState, firstLo: number, lastLo: number, isSigned: boolean)
	local fAddr: number = bit32.band(firstLo, 0xFFFFFFFF)
	local lAddr: number = bit32.band(lastLo, 0xFFFFFFFF)
	if lAddr <= fAddr then
		return
	end
	local span: number = lAddr - fAddr
	if (span % 4) ~= 0 then
		error("FAIL_CLOSED_LIBCXX_SORT_MISALIGNED: u32/i32 span not multiple of 4")
	end
	local n: number = span // 4
	if n > MAX_SORT_ELEMS then
		error("FAIL_CLOSED_LIBCXX_SORT_TOO_LARGE")
	end
	if n <= 1 then
		return
	end
	local arr: { number } = table.create(n)
	for i = 0, n - 1 do
		arr[i + 1] = C.loadU32(cpu, (fAddr + i * 4) % TWO32)
	end
	local tmp: { number } = table.create(n)
	local width: number = 1
	while width < n do
		local left: number = 1
		while left <= n do
			local mid: number = left + width - 1
			if mid > n then
				mid = n
			end
			local right: number = left + width * 2 - 1
			if right > n then
				right = n
			end
			local i: number = left
			local j: number = mid + 1
			local k: number = left
			while i <= mid and j <= right do
				local a: number = arr[i]
				local b: number = arr[j]
				local bLess: boolean
				if isSigned then
					bLess = I.sext32(b) < I.sext32(a)
				else
					bLess = b < a
				end
				if bLess then
					tmp[k] = b
					j += 1
				else
					tmp[k] = a
					i += 1
				end
				k += 1
			end
			while i <= mid do
				tmp[k] = arr[i]
				i += 1
				k += 1
			end
			while j <= right do
				tmp[k] = arr[j]
				j += 1
				k += 1
			end
			for p = left, right do
				arr[p] = tmp[p]
			end
			left += width * 2
		end
		width *= 2
	end
	for i = 0, n - 1 do
		C.storeU32(cpu, (fAddr + i * 4) % TWO32, arr[i + 1])
	end
end

local function sortF32InPlace(cpu: CpuState, firstLo: number, lastLo: number)
	local fAddr: number = bit32.band(firstLo, 0xFFFFFFFF)
	local lAddr: number = bit32.band(lastLo, 0xFFFFFFFF)
	if lAddr <= fAddr then
		return
	end
	local span: number = lAddr - fAddr
	if (span % 4) ~= 0 then
		error("FAIL_CLOSED_LIBCXX_SORT_MISALIGNED: float span not multiple of 4")
	end
	local n: number = span // 4
	if n > MAX_SORT_ELEMS then
		error("FAIL_CLOSED_LIBCXX_SORT_TOO_LARGE")
	end
	local arr: { number } = table.create(n)
	for i = 0, n - 1 do
		local bits: number = C.loadU32(cpu, (fAddr + i * 4) % TWO32)
		if F.isNaNF32Bits(bits) then
			error("FAIL_CLOSED_LIBCXX_SORT_NAN: NaN encountered in __sort<float>")
		end
		arr[i + 1] = bits
	end
	if n <= 1 then
		return
	end
	local tmp: { number } = table.create(n)
	local width: number = 1
	while width < n do
		local left: number = 1
		while left <= n do
			local mid: number = left + width - 1
			if mid > n then
				mid = n
			end
			local right: number = left + width * 2 - 1
			if right > n then
				right = n
			end
			local i: number = left
			local j: number = mid + 1
			local k: number = left
			while i <= mid and j <= right do
				local aBits: number = arr[i]
				local bBits: number = arr[j]
				if F.f32FromBits(bBits) < F.f32FromBits(aBits) then
					tmp[k] = bBits
					j += 1
				else
					tmp[k] = aBits
					i += 1
				end
				k += 1
			end
			while i <= mid do
				tmp[k] = arr[i]
				i += 1
				k += 1
			end
			while j <= right do
				tmp[k] = arr[j]
				j += 1
				k += 1
			end
			for p = left, right do
				arr[p] = tmp[p]
			end
			left += width * 2
		end
		width *= 2
	end
	for i = 0, n - 1 do
		C.storeU32(cpu, (fAddr + i * 4) % TWO32, arr[i + 1])
	end
end

local function sortF64InPlace(cpu: CpuState, firstLo: number, lastLo: number)
	local fAddr: number = bit32.band(firstLo, 0xFFFFFFFF)
	local lAddr: number = bit32.band(lastLo, 0xFFFFFFFF)
	if lAddr <= fAddr then
		return
	end
	local span: number = lAddr - fAddr
	if (span % 8) ~= 0 then
		error("FAIL_CLOSED_LIBCXX_SORT_MISALIGNED: double span not multiple of 8")
	end
	local n: number = span // 8
	if n > MAX_SORT_ELEMS then
		error("FAIL_CLOSED_LIBCXX_SORT_TOO_LARGE")
	end
	local arrLo: { number } = table.create(n)
	local arrHi: { number } = table.create(n)
	for i = 0, n - 1 do
		local lo: number, hi: number = C.loadU64(cpu, (fAddr + i * 8) % TWO32)
		if F.isNaNF64Bits(lo, hi) then
			error("FAIL_CLOSED_LIBCXX_SORT_NAN: NaN encountered in __sort<double>")
		end
		arrLo[i + 1] = lo
		arrHi[i + 1] = hi
	end
	if n <= 1 then
		return
	end
	local tmpLo: { number } = table.create(n)
	local tmpHi: { number } = table.create(n)
	local width: number = 1
	while width < n do
		local left: number = 1
		while left <= n do
			local mid: number = left + width - 1
			if mid > n then
				mid = n
			end
			local right: number = left + width * 2 - 1
			if right > n then
				right = n
			end
			local i: number = left
			local j: number = mid + 1
			local k: number = left
			while i <= mid and j <= right do
				local aLo: number, aHi: number = arrLo[i], arrHi[i]
				local bLo: number, bHi: number = arrLo[j], arrHi[j]
				if F.f64FromBits(bLo, bHi) < F.f64FromBits(aLo, aHi) then
					tmpLo[k] = bLo
					tmpHi[k] = bHi
					j += 1
				else
					tmpLo[k] = aLo
					tmpHi[k] = aHi
					i += 1
				end
				k += 1
			end
			while i <= mid do
				tmpLo[k] = arrLo[i]
				tmpHi[k] = arrHi[i]
				i += 1
				k += 1
			end
			while j <= right do
				tmpLo[k] = arrLo[j]
				tmpHi[k] = arrHi[j]
				j += 1
				k += 1
			end
			for p = left, right do
				arrLo[p] = tmpLo[p]
				arrHi[p] = tmpHi[p]
			end
			left += width * 2
		end
		width *= 2
	end
	for i = 0, n - 1 do
		C.storeU64(cpu, (fAddr + i * 8) % TWO32, arrLo[i + 1], arrHi[i + 1])
	end
end

-- ============================================================================
-- Main V10 Pure `libc++` / C Dispatcher
-- ============================================================================

function M.call(cpu: CpuState, sym: string)
	local x0Lo: number, x0Hi: number = C.getX(cpu, 0)
	local x1Lo: number, x1Hi: number = C.getX(cpu, 1)
	local x2Lo: number, x2Hi: number = C.getX(cpu, 2)
	local x3Lo: number, x3Hi: number = C.getX(cpu, 3)
	local x4Lo: number, x4Hi: number = C.getX(cpu, 4)

	if sym == "lldiv" then
		if x1Lo == 0 and x1Hi == 0 then
			error("FAIL_CLOSED_LLDIV_DOMAIN: division by zero")
		end
		if x0Lo == 0 and x0Hi == 0x80000000 and x1Lo == 0xFFFFFFFF and x1Hi == 0xFFFFFFFF then
			error("FAIL_CLOSED_LLDIV_DOMAIN: INT64_MIN / -1 overflow")
		end
		local qLo: number, qHi: number, rLo: number, rHi: number, _ov: number = I.sdivmod64(x0Lo, x0Hi, x1Lo, x1Hi)
		C.setX(cpu, 0, qLo, qHi)
		C.setX(cpu, 1, rLo, rHi)
	elseif sym == "strcoll" then
		local diff: number = 0
		local i: number = 0
		while true do
			local c0: number = C.loadU8(cpu, (x0Lo + i) % TWO32)
			local c1: number = C.loadU8(cpu, (x1Lo + i) % TWO32)
			if c0 ~= c1 or c0 == 0 then
				diff = c0 - c1
				break
			end
			i += 1
		end
		C.setW(cpu, 0, diff % TWO32)
	elseif sym == "_ZNSt6__ndk19to_stringEi" then
		local x8Lo: number, _x8Hi: number = C.getX(cpu, 8)
		local sVal: number = I.sext32(x0Lo)
		local txt: string = string.format("%d", sVal)
		constructFreshBasicString(cpu, x8Lo, luauStrToBytes(txt))
	elseif sym == "_ZNSt6__ndk19to_stringEj" then
		local x8Lo: number, _x8Hi: number = C.getX(cpu, 8)
		local txt: string = string.format("%u", bit32.band(x0Lo, 0xFFFFFFFF))
		constructFreshBasicString(cpu, x8Lo, luauStrToBytes(txt))
	elseif sym == "_ZNSt6__ndk19to_stringEf" then
		local x8Lo: number, _x8Hi: number = C.getX(cpu, 8)
		local s0Bits: number = C.getS(cpu, 0)
		local dLo: number, dHi: number = F.f64ToBits(F.f32FromBits(s0Bits))
		local signPfx: string, body: string, _sp: boolean = FmtParse.formatF64Bits(dLo, dHi, "f", 6, false, false, false)
		constructFreshBasicString(cpu, x8Lo, luauStrToBytes(signPfx .. body))
	elseif sym == "_ZNSt6__ndk19to_stringEd" then
		local x8Lo: number, _x8Hi: number = C.getX(cpu, 8)
		local dLo: number, dHi: number = C.getD(cpu, 0)
		local signPfx: string, body: string, _sp: boolean = FmtParse.formatF64Bits(dLo, dHi, "f", 6, false, false, false)
		constructFreshBasicString(cpu, x8Lo, luauStrToBytes(signPfx .. body))
	elseif sym == "_ZNSt6__ndk14stoiERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEEPmi" then
		local s: string = bytesToLuauStr(readBasicStringBytes(cpu, x0Lo))
		local base: number = I.sext32(x2Lo)
		local vLo: number, vHi: number, used: number, ov: boolean = parseInt64Checked(s, base, false)
		if used == 0 or ov then
			error("FAIL_CLOSED_LIBCXX_STO_ERROR: stoi invalid_argument or out_of_range")
		end
		local inI32: boolean = (vHi == 0 and vLo <= 0x7FFFFFFF) or (vHi == 0xFFFFFFFF and vLo >= 0x80000000)
		if not inI32 then
			error("FAIL_CLOSED_LIBCXX_STO_ERROR: stoi out_of_range for int32")
		end
		if x1Lo ~= 0 or x1Hi ~= 0 then
			C.storeU64(cpu, x1Lo, used, 0)
		end
		C.setW(cpu, 0, vLo)
	elseif sym == "_ZNSt6__ndk16stoullERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEEPmi" then
		local s: string = bytesToLuauStr(readBasicStringBytes(cpu, x0Lo))
		local base: number = I.sext32(x2Lo)
		local vLo: number, vHi: number, used: number, ov: boolean = parseInt64Checked(s, base, true)
		if used == 0 or ov then
			error("FAIL_CLOSED_LIBCXX_STO_ERROR: stoull invalid_argument or out_of_range")
		end
		if x1Lo ~= 0 or x1Hi ~= 0 then
			C.storeU64(cpu, x1Lo, used, 0)
		end
		C.setX(cpu, 0, vLo, vHi)
	elseif sym == "_ZNSt6__ndk14stofERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEEPm" then
		local s: string = bytesToLuauStr(readBasicStringBytes(cpu, x0Lo))
		local fBits: number, used: number = FmtParse.parseDecimalOrHexF32(s)
		if used == 0 then
			error("FAIL_CLOSED_LIBCXX_STO_ERROR: stof invalid_argument")
		end
		if (fBits == 0x7F800000 or fBits == 0xFF800000) and not isExplicitInfPrefix(s) then
			error("FAIL_CLOSED_LIBCXX_STO_ERROR: stof out_of_range overflow")
		end
		if x1Lo ~= 0 or x1Hi ~= 0 then
			C.storeU64(cpu, x1Lo, used, 0)
		end
		C.setS(cpu, 0, fBits)
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEC1ERKS5_" then
		local srcBytes: { number } = readBasicStringBytes(cpu, x1Lo)
		constructFreshBasicString(cpu, x0Lo, srcBytes)
		C.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEC1ERKS5_mmRKS4_" then
		local srcBytes: { number } = readBasicStringBytes(cpu, x1Lo)
		local srcLen: number = #srcBytes
		if x2Hi ~= 0 or x2Lo > srcLen then
			error("FAIL_CLOSED_LIBCXX_OUT_OF_RANGE: substring constructor pos > size")
		end
		local pos: number = x2Lo
		local rlen: number = clampCount(x3Lo, x3Hi, srcLen - pos)
		local sub: { number } = table.create(rlen)
		for i = 1, rlen do
			sub[i] = srcBytes[pos + i]
		end
		constructFreshBasicString(cpu, x0Lo, sub)
		C.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEaSERKS5_" then
		if x0Lo ~= x1Lo or x0Hi ~= x1Hi then
			local srcBytes: { number } = readBasicStringBytes(cpu, x1Lo)
			setBasicStringBytes(cpu, x0Lo, srcBytes)
		end
		C.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKc" then
		local addBytes: { number } = readCStrBytes(cpu, x1Lo)
		setBasicStringBytes(cpu, x0Lo, addBytes)
		C.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKcm" then
		local n: number = checkLenBound(x2Lo, x2Hi)
		local addBytes: { number } = readBytes(cpu, x1Lo, n)
		setBasicStringBytes(cpu, x0Lo, addBytes)
		C.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKc" then
		local oldBytes: { number } = readBasicStringBytes(cpu, x0Lo)
		local addBytes: { number } = readCStrBytes(cpu, x1Lo)
		local total: number = #oldBytes + #addBytes
		local merged: { number } = table.create(total)
		for i = 1, #oldBytes do
			merged[i] = oldBytes[i]
		end
		for i = 1, #addBytes do
			merged[#oldBytes + i] = addBytes[i]
		end
		setBasicStringBytes(cpu, x0Lo, merged)
		C.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKcm" then
		local n: number = checkLenBound(x2Lo, x2Hi)
		local oldBytes: { number } = readBasicStringBytes(cpu, x0Lo)
		local addBytes: { number } = readBytes(cpu, x1Lo, n)
		local total: number = #oldBytes + n
		local merged: { number } = table.create(total)
		for i = 1, #oldBytes do
			merged[i] = oldBytes[i]
		end
		for i = 1, n do
			merged[#oldBytes + i] = addBytes[i]
		end
		setBasicStringBytes(cpu, x0Lo, merged)
		C.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE9push_backEc" then
		local oldBytes: { number } = readBasicStringBytes(cpu, x0Lo)
		oldBytes[#oldBytes + 1] = bit32.band(x1Lo, 0xFF)
		setBasicStringBytes(cpu, x0Lo, oldBytes)
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6insertEmPKc" then
		local oldBytes: { number } = readBasicStringBytes(cpu, x0Lo)
		local oldLen: number = #oldBytes
		if x1Hi ~= 0 or x1Lo > oldLen then
			error("FAIL_CLOSED_LIBCXX_OUT_OF_RANGE: insert pos > size")
		end
		local pos: number = x1Lo
		local addBytes: { number } = readCStrBytes(cpu, x2Lo)
		local addLen: number = #addBytes
		local merged: { number } = table.create(oldLen + addLen)
		for i = 1, pos do
			merged[i] = oldBytes[i]
		end
		for i = 1, addLen do
			merged[pos + i] = addBytes[i]
		end
		for i = pos + 1, oldLen do
			merged[addLen + i] = oldBytes[i]
		end
		setBasicStringBytes(cpu, x0Lo, merged)
		C.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7replaceEmmPKc" then
		local oldBytes: { number } = readBasicStringBytes(cpu, x0Lo)
		local oldLen: number = #oldBytes
		if x1Hi ~= 0 or x1Lo > oldLen then
			error("FAIL_CLOSED_LIBCXX_OUT_OF_RANGE: replace pos > size")
		end
		local pos: number = x1Lo
		local delLen: number = clampCount(x2Lo, x2Hi, oldLen - pos)
		local addBytes: { number } = readCStrBytes(cpu, x3Lo)
		local addLen: number = #addBytes
		local tailStart: number = pos + delLen
		local tailLen: number = oldLen - tailStart
		local merged: { number } = table.create(pos + addLen + tailLen)
		for i = 1, pos do
			merged[i] = oldBytes[i]
		end
		for i = 1, addLen do
			merged[pos + i] = addBytes[i]
		end
		for i = 1, tailLen do
			merged[pos + addLen + i] = oldBytes[tailStart + i]
		end
		setBasicStringBytes(cpu, x0Lo, merged)
		C.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7replaceEmmPKcm" then
		local oldBytes: { number } = readBasicStringBytes(cpu, x0Lo)
		local oldLen: number = #oldBytes
		if x1Hi ~= 0 or x1Lo > oldLen then
			error("FAIL_CLOSED_LIBCXX_OUT_OF_RANGE: replace pos > size")
		end
		local pos: number = x1Lo
		local delLen: number = clampCount(x2Lo, x2Hi, oldLen - pos)
		local addLen: number = checkLenBound(x4Lo, x4Hi)
		local addBytes: { number } = readBytes(cpu, x3Lo, addLen)
		local tailStart: number = pos + delLen
		local tailLen: number = oldLen - tailStart
		local merged: { number } = table.create(pos + addLen + tailLen)
		for i = 1, pos do
			merged[i] = oldBytes[i]
		end
		for i = 1, addLen do
			merged[pos + i] = addBytes[i]
		end
		for i = 1, tailLen do
			merged[pos + addLen + i] = oldBytes[tailStart + i]
		end
		setBasicStringBytes(cpu, x0Lo, merged)
		C.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6resizeEmc" then
		local newLen: number = checkLenBound(x1Lo, x1Hi)
		local fillByte: number = bit32.band(x2Lo, 0xFF)
		local oldBytes: { number } = readBasicStringBytes(cpu, x0Lo)
		local oldLen: number = #oldBytes
		if newLen <= oldLen then
			local trimmed: { number } = table.create(newLen)
			for i = 1, newLen do
				trimmed[i] = oldBytes[i]
			end
			setBasicStringBytes(cpu, x0Lo, trimmed)
		else
			local grown: { number } = table.create(newLen)
			for i = 1, oldLen do
				grown[i] = oldBytes[i]
			end
			for i = oldLen + 1, newLen do
				grown[i] = fillByte
			end
			setBasicStringBytes(cpu, x0Lo, grown)
		end
	elseif sym == "_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7reserveEm" then
		local reqCap: number = checkLenBound(x1Lo, x1Hi)
		reserveBasicString(cpu, x0Lo, reqCap)
	elseif sym == "_ZNKSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE4findEcm" then
		local oldBytes: { number } = readBasicStringBytes(cpu, x0Lo)
		local oldLen: number = #oldBytes
		local needle: number = bit32.band(x1Lo, 0xFF)
		local foundIdx: number = -1
		if x2Hi == 0 and x2Lo < oldLen then
			for i = x2Lo + 1, oldLen do
				if oldBytes[i] == needle then
					foundIdx = i - 1
					break
				end
			end
		end
		if foundIdx >= 0 then
			C.setX(cpu, 0, foundIdx, 0)
		else
			C.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
		end
	elseif sym == "_ZNKSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE5rfindEcm" then
		local oldBytes: { number } = readBasicStringBytes(cpu, x0Lo)
		local oldLen: number = #oldBytes
		local needle: number = bit32.band(x1Lo, 0xFF)
		local foundIdx: number = -1
		if oldLen > 0 then
			local startIdx: number = if x2Hi ~= 0 or x2Lo >= oldLen then oldLen - 1 else x2Lo
			for i = startIdx + 1, 1, -1 do
				if oldBytes[i] == needle then
					foundIdx = i - 1
					break
				end
			end
		end
		if foundIdx >= 0 then
			C.setX(cpu, 0, foundIdx, 0)
		else
			C.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
		end
	elseif sym == "_ZNKSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7compareEmmPKcm" then
		local oldBytes: { number } = readBasicStringBytes(cpu, x0Lo)
		local oldLen: number = #oldBytes
		if x1Hi ~= 0 or x1Lo > oldLen then
			error("FAIL_CLOSED_LIBCXX_OUT_OF_RANGE: compare pos > size")
		end
		local pos: number = x1Lo
		local rlen: number = clampCount(x2Lo, x2Hi, oldLen - pos)
		local n2: number = checkLenBound(x4Lo, x4Hi)
		local rhsBytes: { number } = readBytes(cpu, x3Lo, n2)
		local minLen: number = if rlen < n2 then rlen else n2
		local cmpRes: number = 0
		for i = 1, minLen do
			local a: number = oldBytes[pos + i]
			local b: number = rhsBytes[i]
			if a ~= b then
				cmpRes = if a < b then -1 else 1
				break
			end
		end
		if cmpRes == 0 then
			if rlen < n2 then
				cmpRes = -1
			elseif rlen > n2 then
				cmpRes = 1
			end
		end
		C.setW(cpu, 0, cmpRes % TWO32)
	elseif sym == "_ZNSt6__ndk16__sortIRNS_6__lessIjjEEPjEEvT0_S5_T_" then
		sortU32InPlace(cpu, x0Lo, x1Lo, false)
	elseif sym == "_ZNSt6__ndk16__sortIRNS_6__lessIiiEEPiEEvT0_S5_T_" then
		sortU32InPlace(cpu, x0Lo, x1Lo, true)
	elseif sym == "_ZNSt6__ndk16__sortIRNS_6__lessIffEEPfEEvT0_S5_T_" then
		sortF32InPlace(cpu, x0Lo, x1Lo)
	elseif sym == "_ZNSt6__ndk16__sortIRNS_6__lessIddEEPdEEvT0_S5_T_" then
		sortF64InPlace(cpu, x0Lo, x1Lo)
	elseif sym == "_ZNKSt6__ndk121__basic_string_commonILb1EE20__throw_length_errorEv" then
		cpu.assertTrapCount += 1
		error("FAIL_CLOSED_LIBCXX_LENGTH_ERROR: basic_string::__throw_length_error")
	elseif sym == "_ZNKSt6__ndk120__vector_base_commonILb1EE20__throw_length_errorEv" then
		cpu.assertTrapCount += 1
		error("FAIL_CLOSED_LIBCXX_LENGTH_ERROR: vector::__throw_length_error")
	else
		error("FAIL_CLOSED_UNSUPPORTED_V10_LIBCXX_SYMBOL: " .. sym)
	end

	cpu.hleCounts[sym] = (cpu.hleCounts[sym] or 0) + 1
end

C.setV10LibcxxHandler(M.call)

return M
