--!strict
--!native
--!optimize 2

--[[
	src/core/sky_prng_uniform_u64_umulh.luau
	Session-12 Clean-Room Deterministic Reconstruction of Sky 0.35.2 First-Party
	64-bit Uniform Integer PRNG (`std::uniform_int_distribution<uint64_t>` over `std::minstd_rand`):
	  Slice #16 (`SLICE_16_SKY_PRNG_UNIFORM_U64_UMULH`, domain: `SOCIAL_EMOTE_PRNG_UNIFORM_U64`)

	Source Binary: `bin/libBootloader.so` (ELF64 AArch64, Android API 26 / NDK r28c, Clang 19.0.1)
	Target FDE   : `sampleUniformU64_01ACF4DC` (`0x01ACF4DC..0x01ACF8F0`, 1,044 B, 261 insns,
	               FDE `0x009D97D8`, CIE `0x0072E160`, 0 PLT, 0 BLR, 0 SVC)
	.text SHA-256: `8049A3BA62A6E79413D312423D0733A038CA26F100411EF8B25D5A753598D792`

	AAPCS64 Signature:
	  uint64_t sampleUniformU64_01ACF4DC(
	      void* unusedThis              /* x0 */,
	      uint64_t* rngState            /* x1 (in/out 64-bit minstd_rand state) */,
	      const SkyUniformU64Param* p   /* x2: { uint64_t a; uint64_t b; } */
	  );

	Exercises 9x `UMULH X`, 4x `UDIV W`, 1x `CLZ X`, 2x `BFI X` (`#0x15, #0x15` & `#0x16, #0x2a`),
	3x `MSUB W`, 10x `MUL`, 2x `CINC`, across all 3 paths:
	  1. `a == b`: early return `b` without mutating `*rngState`.
	  2. `b - a == 0xFFFFFFFFFFFFFFFF`: 3-draw `BFI X` full-64-bit fast path (no `+ a`).
	  3. General `(b - a + 1 != 0)`: multi-draw rejection-sampling loop returning `draw + a`.

	Classification: [EKSAK 1:1] (100% pure 64/128-bit integer arithmetic via `Int64`; zero floats).
]]

local Memory = require("../vm/memory")
local Int64 = require("../vm/int64")

export type LinearMemory = Memory.LinearMemory

local MINSTD_MUL_LO: number = 0x0000BC8F -- 48271
local BARRETT_MAGIC_LO: number = 0x00000005 -- 0x00000002_00000005
local BARRETT_MAGIC_HI: number = 0x00000002

local SkyPrngU64 = {}

-- Exact 7-instruction ARMv8 `minstd_rand` step (`mul`, `umulh`, `sub`, `add lsr #1`, `lsr #30`, `sub lsl #31`, `add`)
local function minstdRandStepExact(sLo: number, sHi: number): (number, number)
	local pLo: number, pHi: number = Int64.mul64(sLo, sHi, MINSTD_MUL_LO, 0)
	local uLo: number, uHi: number = Int64.umulh64(pLo, pHi, BARRETT_MAGIC_LO, BARRETT_MAGIC_HI)
	local dLo: number, dHi: number = Int64.sub64(pLo, pHi, uLo, uHi)
	local dhLo: number, dhHi: number = Int64.shr64(dLo, dHi, 1)
	local qLo: number, qHi: number = Int64.add64(uLo, uHi, dhLo, dhHi)
	qLo, qHi = Int64.shr64(qLo, qHi, 30)
	local qsLo: number, qsHi: number = Int64.shl64(qLo, qHi, 31)
	local adjLo: number, adjHi: number = Int64.sub64(qLo, qHi, qsLo, qsHi)
	return Int64.add64(pLo, pHi, adjLo, adjHi)
end

-- Deliberately broken negative-control step: naive Luau float64 product/modulo (loses precision > 53 bits!)
local function minstdRandStepF64Control(sLo: number, sHi: number): (number, number)
	local s64: number = sLo + sHi * Int64.TWO32
	local p64: number = s64 * 48271
	local q64: number = math.floor(p64 / 2147483647)
	-- Deliberately truncates high 64-bit arithmetic through 53-bit float64
	local r64: number = p64 - q64 * 2147483647
	if r64 <= 0 or r64 >= 2147483647 then
		r64 = (math.abs(math.floor(r64)) % 2147483646) + 1
	end
	local hi: number = math.floor(r64 / Int64.TWO32) % Int64.TWO32
	local lo: number = math.floor(r64) % Int64.TWO32
	return lo, hi
end

local function minstdRandStep(sLo: number, sHi: number, useF64Control: boolean): (number, number)
	if useF64Control then
		return minstdRandStepF64Control(sLo, sHi)
	end
	return minstdRandStepExact(sLo, sHi)
end

-- Full 64-bit 3-draw `BFI X` fast path (`0x01ACF64C..0x01ACF70C`) when `b - a == 0xFFFFFFFFFFFFFFFF`
local function sampleFullU64Path(
	buf: buffer,
	rngStatePtr: number,
	useF64Control: boolean
): (number, number)
	local sLo: number, sHi: number = Memory.readu64(buf, rngStatePtr)

	local v1Lo: number, v1Hi: number = 0, 0
	repeat
		sLo, sHi = minstdRandStep(sLo, sHi, useF64Control)
		v1Lo, v1Hi = Int64.sub64(sLo, sHi, 1, 0)
		local qLo: number, qHi: number = Int64.shr64(v1Lo, v1Hi, 21)
	until Int64.cmpu64(qLo, qHi, 0x3FE, 0) <= 0

	local v2Lo: number, v2Hi: number = 0, 0
	repeat
		sLo, sHi = minstdRandStep(sLo, sHi, useF64Control)
		v2Lo, v2Hi = Int64.sub64(sLo, sHi, 1, 0)
		local qLo: number, qHi: number = Int64.shr64(v2Lo, v2Hi, 21)
	until Int64.cmpu64(qLo, qHi, 0x3FE, 0) <= 0

	local x10Lo: number, x10Hi: number = bit32.band(v2Lo, 0x1FFFFF), 0
	x10Lo, x10Hi = Int64.bfi64(x10Lo, x10Hi, v1Lo, v1Hi, 0x15, 0x15)

	local v3Lo: number, v3Hi: number = 0, 0
	repeat
		sLo, sHi = minstdRandStep(sLo, sHi, useF64Control)
		v3Lo, v3Hi = Int64.sub64(sLo, sHi, 1, 0)
		local qLo: number, qHi: number = Int64.shr64(v3Lo, v3Hi, 22)
	until Int64.cmpu64(qLo, qHi, 0x1FE, 0) <= 0

	local outLo: number, outHi: number
	if useF64Control then
		-- Naive 53-bit float64 combination loses bottom/top bits on 64-bit assembly
		local approx: number = (v3Lo % 0x400000) + (x10Lo + x10Hi * Int64.TWO32) * 4194304
		outHi = math.floor(approx / Int64.TWO32) % Int64.TWO32
		outLo = math.floor(approx) % Int64.TWO32
	else
		outLo, outHi = Int64.bfi64(v3Lo, v3Hi, x10Lo, x10Hi, 0x16, 0x2A)
	end
	Memory.writeu64(buf, rngStatePtr, sLo, sHi)
	return outLo, outHi
end

-- Executes `count` rejected draws accumulating `acc = (acc << shiftBits) + (val & mask)` (or overwrite if `overwriteOnly`)
local function runDrawStage(
	sLo: number,
	sHi: number,
	accLo: number,
	accHi: number,
	count: number,
	shiftBits: number,
	thrLo: number,
	thrHi: number,
	maskLo: number,
	maskHi: number,
	overwriteOnly: boolean,
	useF64Control: boolean
): (number, number, number, number)
	local lastLo: number, lastHi: number = 0, 0
	for _ = 1, count do
		local vLo: number, vHi: number = 0, 0
		repeat
			sLo, sHi = minstdRandStep(sLo, sHi, useF64Control)
			vLo, vHi = Int64.sub64(sLo, sHi, 1, 0)
		until Int64.cmpu64(vLo, vHi, thrLo, thrHi) < 0
		if overwriteOnly then
			lastLo, lastHi = vLo, vHi
		else
			local shLo: number, shHi: number = Int64.shl64(accLo, accHi, shiftBits)
			local mLo: number, mHi: number = bit32.band(vLo, maskLo), bit32.band(vHi, maskHi)
			if useF64Control then
				-- Deliberately loses 53-bit double precision on wide 64-bit accumulation
				local approx: number = (shLo + shHi * Int64.TWO32) + (mLo + mHi * Int64.TWO32)
				accHi = math.floor(approx / Int64.TWO32) % Int64.TWO32
				accLo = math.floor(approx) % Int64.TWO32
			else
				accLo, accHi = Int64.add64(shLo, shHi, mLo, mHi)
			end
		end
	end
	if overwriteOnly then
		accLo, accHi = bit32.band(lastLo, maskLo), bit32.band(lastHi, maskHi)
	end
	return sLo, sHi, accLo, accHi
end

-- General multi-draw rejection-sampling path (`0x01ACF4F8..0x01ACF648`, `0x01ACF710..0x01ACF8EC`)
local function sampleGeneralPath(
	buf: buffer,
	rngStatePtr: number,
	aLo: number,
	aHi: number,
	rLo: number,
	rHi: number,
	useF64Control: boolean
): (number, number)
	local clzV: number = Int64.clz64(rLo, rHi)
	local shLo: number, shHi: number = Int64.shl64(rLo, rHi, clzV)
	local notPow2: boolean = shLo ~= 0 or bit32.band(shHi, 0x7FFFFFFF) ~= 0
	local w12: number = ((if notPow2 then 64 else 63) - clzV) % Int64.TWO32
	local w11Byte: number = bit32.band(w12, 0xFF)
	local w10: number = bit32.rshift(Int64.mul32(w11Byte, 0x89), 12)
	local w13Rem: number = Int64.msub32(w10, 0x1E, w12)
	local x10: number = w10 + (if bit32.band(w13Rem, 0xFF) ~= 0 then 1 else 0)

	local w13: number = Int64.aarch64Udiv32(w12, x10)
	local t14Lo: number, _t14Hi: number = Int64.shl64(0xFFFFFFFF, 0xFFFFFFFF, bit32.band(w13, 63))
	local x14Lo: number = if w13 < 0x40 then bit32.band(t14Lo, 0x7FFFFFFE) else 0
	local w15: number = Int64.aarch64Udiv32(x14Lo, x10)
	local x16Test: number = bit32.bxor(x14Lo, 0x7FFFFFFE)

	local x16: number
	if x16Test > w15 then
		x10 += 1
		w13 = Int64.aarch64Udiv32(w11Byte, bit32.band(x10, 0xFF))
		if w13 > 0x3F then
			local remByte: number = bit32.band(Int64.msub32(w13, x10, w12), 0xFF)
			x14Lo = 0
			w13 = 0x40
			x16 = x10 - remByte
		else
			local sLo2: number, _sHi2: number = Int64.shl64(0xFFFFFFFF, 0xFFFFFFFF, bit32.band(w13, 63))
			x14Lo = bit32.band(sLo2, 0x7FFFFFFE)
			local w12m: number = bit32.band(x10, 0xFF)
			local qm: number = Int64.aarch64Udiv32(w11Byte, w12m)
			x16 = x10 - Int64.msub32(qm, w12m, w11Byte)
		end
	else
		local w12m: number = bit32.band(x10, 0xFF)
		local qm: number = Int64.aarch64Udiv32(w11Byte, w12m)
		x16 = x10 - Int64.msub32(qm, w12m, w11Byte)
	end

	local mask0Lo: number, mask0Hi: number
	local mask1Lo: number, mask1Hi: number
	local thr1Lo: number, thr1Hi: number
	local x17: number = w13 + 1
	local neg13: number = bit32.band((Int64.TWO32 - w13) % Int64.TWO32, 63)

	if w13 >= 0x3F then
		mask1Lo, mask1Hi = 0xFFFFFFFF, 0xFFFFFFFF
		mask0Lo, mask0Hi = Int64.shr64(0xFFFFFFFF, 0xFFFFFFFF, neg13)
		thr1Lo, thr1Hi = 0, 0
	else
		local q11Lo: number, q11Hi: number = Int64.shr64(0x3FFFFFFF, 0, w13)
		mask0Lo, mask0Hi = Int64.shr64(0xFFFFFFFF, 0xFFFFFFFF, neg13)
		if w13 == 0 then
			mask0Lo, mask0Hi = 0, 0
		end
		thr1Lo, thr1Hi = Int64.shl64(q11Lo, q11Hi, x17)
		mask1Lo, mask1Hi = Int64.shr64(0xFFFFFFFF, 0xFFFFFFFF, bit32.bxor(w13, 0x3F))
	end

	local sLo: number, sHi: number = Memory.readu64(buf, rngStatePtr)
	local candLo: number, candHi: number = 0, 0

	if x16 == 0 then
		if x16 >= x10 then
			return aLo, aHi
		end
		local over1: boolean = w13 >= 0x3F
		repeat
			sLo, sHi, candLo, candHi = runDrawStage(
				sLo, sHi, 0, 0, x10, x17, thr1Lo, thr1Hi, mask1Lo, mask1Hi, over1, useF64Control
			)
		until Int64.cmpu64(candLo, candHi, rLo, rHi) < 0
	else
		local over0: boolean = w13 >= 0x40
		local over1: boolean = w13 >= 0x3F
		local remDraws: number = if x16 < x10 then (x10 - x16) else 0
		repeat
			sLo, sHi, candLo, candHi = runDrawStage(
				sLo, sHi, 0, 0, x16, w13, x14Lo, 0, mask0Lo, mask0Hi, over0, useF64Control
			)
			if remDraws > 0 then
				sLo, sHi, candLo, candHi = runDrawStage(
					sLo, sHi, candLo, candHi, remDraws, x17, thr1Lo, thr1Hi, mask1Lo, mask1Hi, over1, useF64Control
				)
			end
		until Int64.cmpu64(candLo, candHi, rLo, rHi) < 0
	end

	Memory.writeu64(buf, rngStatePtr, sLo, sHi)
	if useF64Control then
		local approx: number = (candLo + candHi * Int64.TWO32) + (aLo + aHi * Int64.TWO32)
		return math.floor(approx) % Int64.TWO32, math.floor(approx / Int64.TWO32) % Int64.TWO32
	end
	return Int64.add64(candLo, candHi, aLo, aHi)
end

local function sampleUniformU64Impl(
	mem: LinearMemory,
	_unusedThisPtr: number,
	rngStatePtr: number,
	paramPtr: number,
	useF64Control: boolean
): (number, number)
	local buf: buffer = mem.buf
	local aLo: number, aHi: number = Memory.readu64(buf, paramPtr)
	local bLo: number, bHi: number = Memory.readu64(buf, paramPtr + 8)
	local diffLo: number, diffHi: number = Int64.sub64(bLo, bHi, aLo, aHi)
	if diffLo == 0 and diffHi == 0 then
		return bLo, bHi
	end
	local rLo: number, rHi: number = Int64.add64(diffLo, diffHi, 1, 0)
	if rLo == 0 and rHi == 0 then
		return sampleFullU64Path(buf, rngStatePtr, useF64Control)
	end
	return sampleGeneralPath(buf, rngStatePtr, aLo, aHi, rLo, rHi, useF64Control)
end

-- Exact `[EKSAK 1:1]` reconstruction of `sampleUniformU64_01ACF4DC` (`0x01ACF4DC..0x01ACF8F0`)
function SkyPrngU64.sampleUniformU64_01ACF4DC(
	mem: LinearMemory,
	unusedThisPtr: number,
	rngStatePtr: number,
	paramPtr: number
): (number, number)
	return sampleUniformU64Impl(mem, unusedThisPtr, rngStatePtr, paramPtr, false)
end

-- Negative control: naive float64 approximation of 64-bit `UMULH` / `BFI` / accumulation
function SkyPrngU64.sampleUniformU64_f64ApproxControl(
	mem: LinearMemory,
	unusedThisPtr: number,
	rngStatePtr: number,
	paramPtr: number
): (number, number)
	return sampleUniformU64Impl(mem, unusedThisPtr, rngStatePtr, paramPtr, true)
end

return SkyPrngU64
