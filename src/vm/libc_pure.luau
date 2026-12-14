--!strict
--!native
--!optimize 2

--[[
	src/vm/libc_pure.luau
	Deterministic [EKSAK 1:1] Pure-Computational C Standard Library Bridge operating
	strictly on `Memory.LinearMemory` (`mem.buf`), covering the 16,783+ pure `.plt`
	memory/string/exact-IEEE-754 call sites in `bin/libBootloader.so`:
	  - Memory primitives : `memcpy`, `memmove`, `memset`, `memcmp`, `memchr`
	  - C-string routines : `strlen`, `strcmp`, `strncmp`, `strcpy`
	  - Exact IEEE-754    : `sqrtfBits` (`FSQRT`), `fmodfBits` (exact binary long-division)

	IMPORTANT ARCHITECTURAL EXCLUSION (Honesty Mandate):
	  Android Bionic `libm.so` transcendental functions (`sincosf`, `sinf`, `cosf`, `tanf`,
	  `expf`, `logf`, `powf`, `atan2f`, `acosf`, `asinf`) use `arm-optimized-routines`
	  (`-DWANT_ERRNO=0 -DHAVE_FAST_FMA=1`, <= 0.5-1.0 ULP) and are NOT guaranteed bit-identical
	  to host Luau `math.sin`/`math.cos`/`math.exp`/`math.log`/`math.pow`/`math.atan2`
	  (MSVC/glibc `libm`). Therefore, host Luau transcendentals are INTENTIONALLY EXCLUDED
	  from `libc_pure.luau` until lifted with exact Bionic `arm-optimized-routines` / FDLIBM
	  polynomial implementations so zero unverified host-`libm` ULP drift enters `[EKSAK 1:1]` code.
]]

local Memory = require("./memory")
local Float754 = require("./float754")

type LinearMemory = Memory.LinearMemory

local LibcPure = {}

-- Exact IEEE-754 binary32/binary64 math bridges (mathematically unique specification)
LibcPure.sqrtfBits = Float754.sqrtF32Bits
LibcPure.fmodfBits = Float754.fmodF32Bits
LibcPure.fmodBits = Float754.fmodF64Bits

-- C99 `void *memcpy(void *dst, const void *src, size_t n)` -> returns `dst`
function LibcPure.memcpy(mem: LinearMemory, dst: number, src: number, n: number): number
	if n > 0 then
		buffer.copy(mem.buf, dst, mem.buf, src, n)
	end
	return dst
end

-- C99 `void *memmove(void *dst, const void *src, size_t n)` -> overlap-safe both forward & backward, returns `dst`
function LibcPure.memmove(mem: LinearMemory, dst: number, src: number, n: number): number
	if n > 0 and dst ~= src then
		-- Luau `buffer.copy` guarantees exact overlap-safe C `memmove` semantics on same-buffer copies
		buffer.copy(mem.buf, dst, mem.buf, src, n)
	end
	return dst
end

-- C99 `void *memset(void *dst, int c, size_t n)` -> masks `c` to `uint8_t`, returns `dst`
function LibcPure.memset(mem: LinearMemory, dst: number, byteVal: number, n: number): number
	if n > 0 then
		buffer.fill(mem.buf, dst, bit32.band(byteVal, 0xFF), n)
	end
	return dst
end

-- OpenSSL `void OPENSSL_cleanse(void *ptr, size_t len)` -> exact deterministic zero-fill matching `0x02B159E0`
function LibcPure.OPENSSL_cleanse(mem: LinearMemory, ptr: number, n: number)
	if n > 0 then
		buffer.fill(mem.buf, ptr, 0, n)
	end
end

-- C99 `int memcmp(const void *a, const void *b, size_t n)` -> exact unsigned-char `(uint8_t)a[i] - (uint8_t)b[i]`
function LibcPure.memcmp(mem: LinearMemory, a: number, b: number, n: number): number
	if n <= 0 then
		return 0
	end
	return Memory.memcmpExactByteDiff(mem.buf, a, mem.buf, b, n)
end

-- C99 `void *memchr(const void *ptr, int value, size_t n)` -> returns matching address or `0` (NULL)
function LibcPure.memchr(mem: LinearMemory, ptr: number, byteVal: number, n: number): number
	if n <= 0 then
		return 0
	end
	local target: number = bit32.band(byteVal, 0xFF)
	local buf: buffer = mem.buf
	for i = 0, n - 1 do
		if buffer.readu8(buf, ptr + i) == target then
			return ptr + i
		end
	end
	return 0
end

-- C99 `size_t strlen(const char *s)`
function LibcPure.strlen(mem: LinearMemory, s: number): number
	local buf: buffer = mem.buf
	local len: number = 0
	while buffer.readu8(buf, s + len) ~= 0 do
		len += 1
	end
	return len
end

-- C99 `int strcmp(const char *a, const char *b)` -> strict unsigned char (`0..255`) comparison
function LibcPure.strcmp(mem: LinearMemory, a: number, b: number): number
	local buf: buffer = mem.buf
	local i: number = 0
	while true do
		local ca: number = buffer.readu8(buf, a + i)
		local cb: number = buffer.readu8(buf, b + i)
		if ca ~= cb or ca == 0 then
			return ca - cb
		end
		i += 1
	end
end

-- C99 `int strncmp(const char *a, const char *b, size_t n)` -> `n == 0` returns `0` without dereferencing!
function LibcPure.strncmp(mem: LinearMemory, a: number, b: number, n: number): number
	if n <= 0 then
		return 0
	end
	local buf: buffer = mem.buf
	for i = 0, n - 1 do
		local ca: number = buffer.readu8(buf, a + i)
		local cb: number = buffer.readu8(buf, b + i)
		if ca ~= cb or ca == 0 then
			return ca - cb
		end
	end
	return 0
end

-- C99 `char *strcpy(char *dst, const char *src)` -> copies including trailing NUL byte, returns `dst`
function LibcPure.strcpy(mem: LinearMemory, dst: number, src: number): number
	local buf: buffer = mem.buf
	local i: number = 0
	while true do
		local ch: number = buffer.readu8(buf, src + i)
		buffer.writeu8(buf, dst + i, ch)
		if ch == 0 then
			return dst
		end
		i += 1
	end
end

return LibcPure
