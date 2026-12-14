--!strict
--!native
--!optimize 2
--[[
	src/platform/openssl_bignum_bridge.luau | Classification: [TERBATAS_PLATFORM_BRIDGE]
	Opt-in (`enableS55Bignum = true`, default `false`) pure-Luau 16-bit-split carry-safe
	base-2^32 CIOS Montgomery multiplication bridge for OpenSSL `PLT<bn_mul_mont>`
	(`0x02C4DA20` -> `.dynsym` `0x02B28400`) matching `bin/libBootloader.so` byte-for-byte.

	Properties:
	  - ZERO float53 precision loss (all u32 products split into 16-bit halves; intermediates < 2^33).
	  - 100% aliasing-safe (`rp==ap`, `rp==bp`, `ap==bp` squaring, `rp==ap==bp`) via pre-allocated
	    module-level scratch buffers (`num <= 128` 64-bit limbs = up to RSA-8192).
	  - `X4` dereferenced as `const BN_ULONG *n0` (`n0_32 = loadU32(cpu, X4)`).
	  - `num < 2` (or negative `W5` or `num > 128`) returns `X0 = 0` leaving `rp` strictly untouched.
	  - All `13` unreached `ecp_nistz256_*` self-PLTs (`0x02C4DA40..0x02C4DB00`) remain fail-closed.
	  - ZERO Roblox globals, ZERO edits to frozen `src/vm/**` or `src/core/**`.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")

type CpuState = AArch64Cpu.CpuState

export type BignumState = {
	bnMulMontCalls: number,
	bnMulMontRejectedSmallCalls: number,
	bnMulMontLastNum: number,
	bnMulMontTotalLimbs: number,
}

local OpenSslBignumBridge = {}

local band = bit32.band
local bor = bit32.bor
local lshift = bit32.lshift
local rshift = bit32.rshift

local MAX_LIMBS_64 = 128
local MAX_WORDS_32 = MAX_LIMBS_64 * 2 -- 256 u32 words (8192 bits)
local TWO32 = 4294967296

-- Pre-allocated aliasing-safe scratch buffers (zero per-call heap churn)
local SCRATCH_A = buffer.create(MAX_WORDS_32 * 4)
local SCRATCH_B = buffer.create(MAX_WORDS_32 * 4)
local SCRATCH_N = buffer.create(MAX_WORDS_32 * 4)
local SCRATCH_T = buffer.create((MAX_WORDS_32 + 2) * 4)

-- Exact 64-bit `(a * b + c + d)` for unsigned 32-bit operands via 16-bit split (0 float53 loss)
local function mulAdd2U32(a: number, b: number, c: number, d: number): (number, number)
	local a0 = band(a, 0xFFFF)
	local a1 = rshift(a, 16)
	local b0 = band(b, 0xFFFF)
	local b1 = rshift(b, 16)

	local p00 = a0 * b0
	local p01 = a0 * b1
	local p10 = a1 * b0
	local p11 = a1 * b1

	local s0 = band(p00, 0xFFFF) + band(c, 0xFFFF) + band(d, 0xFFFF)
	local r0 = band(s0, 0xFFFF)
	local mid = rshift(p00, 16) + band(p01, 0xFFFF) + band(p10, 0xFFFF) + rshift(c, 16) + rshift(d, 16) + rshift(s0, 16)
	local r1 = band(mid, 0xFFFF)
	local lo32 = r0 + r1 * 65536
	local hi32 = p11 + rshift(p01, 16) + rshift(p10, 16) + rshift(mid, 16)
	return lo32, hi32
end

-- Exact low 32 bits of `(a * b) mod 2^32` via 16-bit split (0 float53 loss)
local function mul32Lo(a: number, b: number): number
	local a0 = band(a, 0xFFFF)
	local a1 = rshift(a, 16)
	local b0 = band(b, 0xFFFF)
	local b1 = rshift(b, 16)
	local p00 = a0 * b0
	local mid = band(a0 * b1 + a1 * b0, 0xFFFF)
	return bor(band(p00, 0xFFFF), lshift(band(rshift(p00, 16) + mid, 0xFFFF), 16))
end

function OpenSslBignumBridge.new(): BignumState
	return {
		bnMulMontCalls = 0,
		bnMulMontRejectedSmallCalls = 0,
		bnMulMontLastNum = 0,
		bnMulMontTotalLimbs = 0,
	}
end

function OpenSslBignumBridge.reset(st: BignumState)
	st.bnMulMontCalls = 0
	st.bnMulMontRejectedSmallCalls = 0
	st.bnMulMontLastNum = 0
	st.bnMulMontTotalLimbs = 0
end

function OpenSslBignumBridge.handleBnMulMont(st: BignumState, cpu: CpuState): boolean
	local rpVa, _ = AArch64Cpu.getX(cpu, 0)
	local apVa, _ = AArch64Cpu.getX(cpu, 1)
	local bpVa, _ = AArch64Cpu.getX(cpu, 2)
	local npVa, _ = AArch64Cpu.getX(cpu, 3)
	local n0pVa, _ = AArch64Cpu.getX(cpu, 4)
	local numU32, _ = AArch64Cpu.getX(cpu, 5)
	local numS32 = if numU32 >= 0x80000000 then numU32 - TWO32 else numU32

	if numS32 < 2 or numS32 > MAX_LIMBS_64 then
		st.bnMulMontRejectedSmallCalls += 1
		st.bnMulMontLastNum = numS32
		AArch64Cpu.setX(cpu, 0, 0, 0)
		return false
	end

	st.bnMulMontCalls += 1
	st.bnMulMontLastNum = numS32
	st.bnMulMontTotalLimbs += numS32

	local wLen = numS32 * 2
	local n0_32 = AArch64Cpu.loadU32(cpu, n0pVa)

	-- Snapshot all operands into scratch buffers before any write to `rp` (100% aliasing-safe)
	for j = 0, wLen - 1 do
		local off = j * 4
		buffer.writeu32(SCRATCH_A, off, AArch64Cpu.loadU32(cpu, apVa + off))
		buffer.writeu32(SCRATCH_B, off, AArch64Cpu.loadU32(cpu, bpVa + off))
		buffer.writeu32(SCRATCH_N, off, AArch64Cpu.loadU32(cpu, npVa + off))
	end
	buffer.fill(SCRATCH_T, 0, 0, (wLen + 2) * 4)

	local nWord0 = buffer.readu32(SCRATCH_N, 0)
	local wLenOff = wLen * 4
	local wLenP1Off = (wLen + 1) * 4

	-- Base-2^32 CIOS Montgomery multiplication: R = 2^(32 * 2 * num) = 2^(64 * num)
	for i = 0, wLen - 1 do
		local bi = buffer.readu32(SCRATCH_B, i * 4)
		local carry = 0
		for j = 0, wLen - 1 do
			local off = j * 4
			local lo, hi = mulAdd2U32(buffer.readu32(SCRATCH_A, off), bi, buffer.readu32(SCRATCH_T, off), carry)
			buffer.writeu32(SCRATCH_T, off, lo)
			carry = hi
		end
		local sTop = buffer.readu32(SCRATCH_T, wLenOff) + carry
		if sTop >= TWO32 then
			buffer.writeu32(SCRATCH_T, wLenOff, sTop - TWO32)
			buffer.writeu32(SCRATCH_T, wLenP1Off, 1)
		else
			buffer.writeu32(SCRATCH_T, wLenOff, sTop)
			buffer.writeu32(SCRATCH_T, wLenP1Off, 0)
		end

		local t0 = buffer.readu32(SCRATCH_T, 0)
		local m = mul32Lo(t0, n0_32)
		local _, redCarry = mulAdd2U32(nWord0, m, t0, 0)
		for j = 1, wLen - 1 do
			local off = j * 4
			local lo, hi = mulAdd2U32(buffer.readu32(SCRATCH_N, off), m, buffer.readu32(SCRATCH_T, off), redCarry)
			buffer.writeu32(SCRATCH_T, off - 4, lo)
			redCarry = hi
		end
		local sRed = buffer.readu32(SCRATCH_T, wLenOff) + redCarry
		local cRed = 0
		if sRed >= TWO32 then
			sRed -= TWO32
			cRed = 1
		end
		buffer.writeu32(SCRATCH_T, wLenOff - 4, sRed)
		buffer.writeu32(SCRATCH_T, wLenOff, buffer.readu32(SCRATCH_T, wLenP1Off) + cRed)
		buffer.writeu32(SCRATCH_T, wLenP1Off, 0)
	end

	-- Exact conditional subtraction: if T >= N then T -= N
	local needSub = buffer.readu32(SCRATCH_T, wLenOff) ~= 0
	if not needSub then
		local cmpGe = true
		for j = wLen - 1, 0, -1 do
			local off = j * 4
			local tj = buffer.readu32(SCRATCH_T, off)
			local nj = buffer.readu32(SCRATCH_N, off)
			if tj > nj then
				cmpGe = true
				break
			elseif tj < nj then
				cmpGe = false
				break
			end
		end
		needSub = cmpGe
	end

	if needSub then
		local borrow = 0
		for j = 0, wLen - 1 do
			local off = j * 4
			local diff = buffer.readu32(SCRATCH_T, off) - buffer.readu32(SCRATCH_N, off) - borrow
			if diff < 0 then
				diff += TWO32
				borrow = 1
			else
				borrow = 0
			end
			buffer.writeu32(SCRATCH_T, off, diff)
		end
	end

	for j = 0, wLen - 1 do
		local off = j * 4
		AArch64Cpu.storeU32(cpu, rpVa + off, buffer.readu32(SCRATCH_T, off))
	end

	AArch64Cpu.setX(cpu, 0, 1, 0)
	return false
end

function OpenSslBignumBridge.registerHandlers(
	st: BignumState,
	regSym: (sym: string, fn: (cpu: CpuState) -> boolean) -> ()
)
	regSym("bn_mul_mont", function(cpu: CpuState): boolean
		return OpenSslBignumBridge.handleBnMulMont(st, cpu)
	end)
end

return OpenSslBignumBridge
