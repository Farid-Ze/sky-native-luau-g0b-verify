--!strict
--!native
--!optimize 2

--[[
	src/core/sky_complete_libc_pure_memcpy_memset_memchr.luau
	[EKSAK 1:1] Clean-Room Deterministic Reconstruction of Sky: Children of the Light 0.35.2 (426499)
	Closing the final 3/8 active Pure-`libc` Byte/String HLE Boundaries (`memcpy`, `memset`, `memchr`)
	for 100% (`8/8`) completion across `libBootloader.so` (Slice #21, 736 B, 184 insns, 2 FDEs):
	  1. `initDefaultDeviceInfo_017CA148` (`0x017CA148..0x017CA340`, 504 B, 126 insns, FDE `0x0094C26C`)
	     - Calls `memcpy@plt` (`0x02C4AC00`) and `memset@plt` (`0x02C4AEA0`), reads `.rodata` `0x005BDE0C..0x005BE30C`
	       (1,280 B), and preserves EXACT unwritten struct padding holes at `0x107`, `0x10A..0x10B`, and `0xB5A..0xB5B`.
	  2. `findUrlUgcPathSegment_00ED7518` (`0x00ED7518..0x00ED7600`, 232 B, 58 insns, FDE `0x0079673C`)
	     - Decodes Android `libc++` 24-byte `std::string` (SSO vs heap long-mode) at `[x0 + 0x78]` and loops on
	       `memchr@plt` (`0x02C4AE00`) scanning for `"/ugc/"` past embedded `\0` bytes.
]]

local Memory = require("../vm/memory")
local ElfImage = require("../vm/elf_image")
local LibcPure = require("../vm/libc_pure")

type LinearMemory = Memory.LinearMemory

local SkyCompleteLibcPure = {}

SkyCompleteLibcPure.DEVICE_INFO_SIZE = 0xB68 -- 2,920 bytes
SkyCompleteLibcPure.RODATA_RVA = 0x005BDE0C
SkyCompleteLibcPure.RODATA_SIZE = 1280
SkyCompleteLibcPure.RODATA_UNKNOWN_OFF = 0x000
SkyCompleteLibcPure.RODATA_JSON_OFF = 0x100

local UNKNOWN_ASCII: string = "Unknown"
local JSON_ASCII: string = "{\"brand\":\"Unknown\",\"model\":\"Unknown\"}"
local F32_ONE_BITS: number = 0x3F800000
local SLASH_BYTE: number = 0x2F
local MAGIC_SLASH_UGC: number = 0x6367752F -- little-endian "/ugc"

local function buildRodataBuffer(): buffer
	local b: buffer = buffer.create(1280)
	buffer.writestring(b, 0, UNKNOWN_ASCII)
	buffer.writestring(b, 256, JSON_ASCII)
	return b
end

local RODATA_TEMPLATE: buffer = buildRodataBuffer()

-- Mounts exact `.rodata` `0x005BDE0C..0x005BE30C` (1,280 B) into `mem` at `roBaseAddr`.
function SkyCompleteLibcPure.mountRodata(mem: LinearMemory, roBaseAddr: number): number
	return ElfImage.mountBuffer(mem, roBaseAddr, RODATA_TEMPLATE, 0, 1280)
end

-- Exact 1:1 reconstruction of `initDefaultDeviceInfo_017CA148` (`0x017CA148..0x017CA340`).
-- Returns `(retPtr == dstPtr, memcpyCalls, memsetCalls)`.
-- Strictly preserves unwritten padding holes at offsets `0x107`, `0x10A..0x10B`, and `0xB5A..0xB5B`.
function SkyCompleteLibcPure.initDefaultDeviceInfo_017CA148(
	mem: LinearMemory,
	_thisPtr: number,
	dstPtr: number,
	roBaseAddr: number
): (number, number, number)
	local buf: buffer = mem.buf
	local unknownSrc: number = roBaseAddr + SkyCompleteLibcPure.RODATA_UNKNOWN_OFF
	local jsonSrc: number = roBaseAddr + SkyCompleteLibcPure.RODATA_JSON_OFF

	-- 0x000..0x0FF: inline 16x Q-register copy of 256-byte "Unknown\0..." block (NOT memcpy@plt)
	buffer.copy(buf, dstPtr + 0x000, buf, unknownSrc, 256)

	-- 0x100..0x106: `str wzr, [x1, #0x100]` + `stur wzr, [x1 + 0x103]` (byte 0x107 UNWRITTEN!)
	buffer.writeu32(buf, dstPtr + 0x100, 0)
	buffer.writeu32(buf, dstPtr + 0x103, 0)

	-- 0x108..0x109: `strh wzr, [x1, #0x108]` (bytes 0x10A..0x10B UNWRITTEN!)
	buffer.writeu16(buf, dstPtr + 0x108, 0)

	-- 0x10C..0x127: `str xzr @ 0x10C`, `stur q20(0) @ 0x114`, `str wzr @ 0x124` (28 zero bytes)
	buffer.fill(buf, dstPtr + 0x10C, 0, 28)

	-- 0x128..0x137: `fmov v0.4s, #1.0; str q0, [x1 + 0x128]`
	buffer.writeu32(buf, dstPtr + 0x128, F32_ONE_BITS)
	buffer.writeu32(buf, dstPtr + 0x12C, F32_ONE_BITS)
	buffer.writeu32(buf, dstPtr + 0x130, F32_ONE_BITS)
	buffer.writeu32(buf, dstPtr + 0x134, F32_ONE_BITS)

	-- 0x138..0x437: 3x inline 256-byte copies of "Unknown\0..." block
	buffer.copy(buf, dstPtr + 0x138, buf, unknownSrc, 256)
	buffer.copy(buf, dstPtr + 0x238, buf, unknownSrc, 256)
	buffer.copy(buf, dstPtr + 0x338, buf, unknownSrc, 256)

	-- 0x438..0x837: `bl memcpy@plt` (`0x02C4AC00`, 1,024 bytes from 0x005BDF0C)
	LibcPure.memcpy(mem, dstPtr + 0x438, jsonSrc, 0x400)

	-- 0x838..0x937: 5th inline 256-byte copy of "Unknown\0..." (reloaded from stack spill across memcpy)
	buffer.copy(buf, dstPtr + 0x838, buf, unknownSrc, 256)

	-- 0x938..0xB43: `bl memset@plt` (`0x02C4AEA0`, 0x20C = 524 zero bytes)
	LibcPure.memset(mem, dstPtr + 0x938, 0, 0x20C)

	-- 0xB44..0xB47: `mov w8, #4; str w8, [x19, #0xB44]`
	buffer.writeu32(buf, dstPtr + 0xB44, 4)

	-- 0xB48..0xB57: `str q0(0), [x19 + 0xB48]` (16 zero bytes)
	buffer.fill(buf, dstPtr + 0xB48, 0, 16)

	-- 0xB58..0xB59: `strh wzr, [x19, #0xB58]` (bytes 0xB5A..0xB5B UNWRITTEN!)
	buffer.writeu16(buf, dstPtr + 0xB58, 0)

	-- 0xB5C..0xB67: `str xzr @ 0xB5C` + `str wzr @ 0xB64` (12 zero bytes)
	buffer.fill(buf, dstPtr + 0xB5C, 0, 12)

	return dstPtr, 1, 1
end

-- Exact 1:1 reconstruction of `findUrlUgcPathSegment_00ED7518` (`0x00ED7518..0x00ED7600`).
-- Returns `(resultPtr, memchrCalls)`.
function SkyCompleteLibcPure.findUrlUgcPathSegment_00ED7518(
	mem: LinearMemory,
	objPtr: number
): (number, number)
	local buf: buffer = mem.buf
	local b0: number = buffer.readu8(buf, objPtr + 0x78)
	local basePtr: number
	local lenLo: number
	local lenHi: number

	if bit32.band(b0, 1) == 0 then
		basePtr = objPtr + 0x79
		lenLo = bit32.rshift(b0, 1)
		lenHi = 0
	else
		lenLo = buffer.readu32(buf, objPtr + 0x80)
		lenHi = buffer.readu32(buf, objPtr + 0x84)
		basePtr = buffer.readu32(buf, objPtr + 0x88)
	end

	-- `cmp x8, #5; b.lt 0xed75b8` (signed 64-bit comparison)
	if lenHi >= 0x80000000 or (lenHi == 0 and lenLo < 5) then
		return basePtr, 0
	end

	local endPtr: number = basePtr + lenLo
	local curPtr: number = basePtr
	local rem: number = lenLo
	local memchrCalls: number = 0

	while true do
		local foundPtr: number = LibcPure.memchr(mem, curPtr, SLASH_BYTE, rem - 4)
		memchrCalls += 1
		if foundPtr == 0 then
			return basePtr, memchrCalls
		end

		local head4: number = buffer.readu32(buf, foundPtr)
		local fifthByte: number = buffer.readu8(buf, foundPtr + 4)
		if head4 == MAGIC_SLASH_UGC and fifthByte == SLASH_BYTE then
			if foundPtr == endPtr then
				return basePtr, memchrCalls
			end
			local delta: number = foundPtr - basePtr
			if delta == -1 then
				delta = 0
			end
			return basePtr + delta, memchrCalls
		end

		curPtr = foundPtr + 1
		rem = endPtr - curPtr
		if rem <= 4 then
			break
		end
	end

	return basePtr, memchrCalls
end

-- ============================================================================
-- Negative Controls (Proving unwritten padding preservation, embedded-NUL memchr, & long-string decoding)
-- ============================================================================

-- Naive control for FDE #1: zeroes the entire 0xB68 struct before filling, clobbering padding holes 0x107, 0x10A..0x10B, 0xB5A..0xB5B!
function SkyCompleteLibcPure.initDefaultDeviceInfo_zeroWholeStructControl(
	mem: LinearMemory,
	thisPtr: number,
	dstPtr: number,
	roBaseAddr: number
): number
	buffer.fill(mem.buf, dstPtr, 0, SkyCompleteLibcPure.DEVICE_INFO_SIZE)
	local retPtr: number = SkyCompleteLibcPure.initDefaultDeviceInfo_017CA148(mem, thisPtr, dstPtr, roBaseAddr)
	return retPtr
end

-- Naive control for FDE #2: stops at embedded `\0` (`strchr`-like) AND ignores libc++ long-mode (`b0 & 1 == 1`)!
function SkyCompleteLibcPure.findUrlUgcPathSegment_strchrAndSsoOnlyControl(
	mem: LinearMemory,
	objPtr: number
): number
	local buf: buffer = mem.buf
	local b0: number = buffer.readu8(buf, objPtr + 0x78)
	local basePtr: number = objPtr + 0x79
	local len: number = bit32.rshift(b0, 1)
	if len < 5 then
		return basePtr
	end
	for i = 0, len - 5 do
		local ch: number = buffer.readu8(buf, basePtr + i)
		if ch == 0 then
			return basePtr -- strchr bug: stops at embedded NUL!
		end
		if ch == SLASH_BYTE then
			if
				buffer.readu32(buf, basePtr + i) == MAGIC_SLASH_UGC
				and buffer.readu8(buf, basePtr + i + 4) == SLASH_BYTE
			then
				return basePtr + i
			end
		end
	end
	return basePtr
end

return SkyCompleteLibcPure
