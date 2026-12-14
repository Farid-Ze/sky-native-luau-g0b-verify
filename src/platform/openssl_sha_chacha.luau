--!strict
--!native
--!optimize 2
--[[
	src/platform/openssl_sha_chacha.luau | Classification: [TERBATAS_PLATFORM_BRIDGE]
	Companion pure-Luau bit32 + buffer OpenSSL ARMv8 ChaCha20, SHA-1, SHA-256, SHA-512, &
	GCM-v8 (`gcm_init_v8`/`gcm_gmult_v8`/`gcm_ghash_v8`) handlers for `openssl_crypto_bridge.luau`.
	`0` Roblox globals, `0` host math/trig, `0` edits to frozen `src/vm/**`.
]]
local AArch64Cpu = require("../vm/aarch64_cpu")

type CpuState = AArch64Cpu.CpuState
type CryptoCounters = {
	chachaCalls: number,
	sha1Blocks: number,
	sha256Blocks: number,
	sha512Blocks: number,
	gcmCalls: number,
}

local OpenSslShaChaCha = {}

local bxor = bit32.bxor
local band = bit32.band
local bor = bit32.bor
local bnot = bit32.bnot
local lshift = bit32.lshift
local rshift = bit32.rshift
local lrotate = bit32.lrotate
local rrotate = bit32.rrotate

local SHA256_K = {
	0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
	0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
	0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
	0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
	0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
	0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
	0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
	0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
}

local SHA512_KH = {
	0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
	0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
	0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
	0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
	0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
	0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
	0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
	0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
	0xca273ece,0xd186b8c7,0xeada7dd6,0xf57d4f7f,0x06f067aa,0x0a637dc5,0x113f9804,0x1b710b35,
	0x28db77f5,0x32caab7b,0x3c9ebe0a,0x431d67c4,0x4cc5d4be,0x597f299c,0x5fcb6fab,0x6c44198c,
}
local SHA512_KL = {
	0xd728ae22,0x23ef65cd,0xec4d3b2f,0x8189dbbc,0xf348b538,0xb605d019,0xaf194f9b,0xda6d8118,
	0xa3030242,0x45706fbe,0x4ee4b28c,0xd5ffb4e2,0xf27b896f,0x3b1696b1,0x25c71235,0xcf692694,
	0x9ef14ad2,0x384f25e3,0x8b8cd5b5,0x77ac9c65,0x592b0275,0x6ea6e483,0xbd41fbd4,0x831153b5,
	0xee66dfab,0x2db43210,0x98fb213f,0xbeef0ee4,0x3da88fc2,0x930aa725,0xe003826f,0x0a0e6e70,
	0x46d22ffc,0x5c26c926,0x5ac42aed,0x9d95b3df,0x8baf63de,0x3c77b2a8,0x47edaee6,0x1482353b,
	0x4cf10364,0xbc423001,0xd0f89791,0x0654be30,0xd6ef5218,0x5565a910,0x5771202a,0x32bbd1b8,
	0xb8d2d0c8,0x5141ab53,0xdf8eeb99,0xe19b48a8,0xc5c95a63,0xe3418acb,0x7763e373,0xd6b2b8a3,
	0x5defb2fc,0x43172f60,0xa1f0ab72,0x1a6439ec,0x23631e28,0xde82bde9,0xb2c67915,0xe372532b,
	0xea26619c,0x21c0c207,0xcde0eb1e,0xee6ed178,0x72176fba,0xa2c898a6,0xbef90dae,0x131c471b,
	0x23047d84,0x40c72493,0x15c9bebc,0x9c100d4c,0xcb3e42b6,0xfc657e2a,0x3ad6faec,0x4a475817,
}

local function loadBe32(cpu: CpuState, va: number): number
	return bor(
		lshift(AArch64Cpu.loadU8(cpu, va), 24),
		lshift(AArch64Cpu.loadU8(cpu, va + 1), 16),
		lshift(AArch64Cpu.loadU8(cpu, va + 2), 8),
		AArch64Cpu.loadU8(cpu, va + 3)
	)
end

local function add64(aL: number, aH: number, bL: number, bH: number): (number, number)
	local sL = aL + bL
	local carry = if sL >= 4294967296 then 1 else 0
	return band(sL, 0xFFFFFFFF), band(aH + bH + carry, 0xFFFFFFFF)
end

local function rotr64(lo: number, hi: number, n: number): (number, number)
	if n < 32 then
		return bor(rshift(lo, n), lshift(hi, 32 - n)), bor(rshift(hi, n), lshift(lo, 32 - n))
	end
	local k = n - 32
	return bor(rshift(hi, k), lshift(lo, 32 - k)), bor(rshift(lo, k), lshift(hi, 32 - k))
end

local function shr64(lo: number, hi: number, n: number): (number, number)
	if n < 32 then
		return bor(rshift(lo, n), lshift(hi, 32 - n)), rshift(hi, n)
	end
	return rshift(hi, n - 32), 0
end

local function chachaQuarter(s: { number }, a: number, b: number, c: number, d: number)
	local sa, sb, sc, sd = s[a], s[b], s[c], s[d]
	sa = band(sa + sb, 0xFFFFFFFF); sd = lrotate(bxor(sd, sa), 16)
	sc = band(sc + sd, 0xFFFFFFFF); sb = lrotate(bxor(sb, sc), 12)
	sa = band(sa + sb, 0xFFFFFFFF); sd = lrotate(bxor(sd, sa), 8)
	sc = band(sc + sd, 0xFFFFFFFF); sb = lrotate(bxor(sb, sc), 7)
	s[a], s[b], s[c], s[d] = sa, sb, sc, sd
end

-- GF(2^128) bit-reflected GHASH multiplication matching FIPS SP 800-38D & OpenSSL ghashv8-armx.pl
-- Represents 128-bit element as (w0, w1, w2, w3) big-endian u32s where bit 31 of w0 is x^0.
local function gf128Mul(x0: number, x1: number, x2: number, x3: number, y0: number, y1: number, y2: number, y3: number): (number, number, number, number)
	local z0, z1, z2, z3 = 0, 0, 0, 0
	local v0, v1, v2, v3 = y0, y1, y2, y3
	local xs = { x0, x1, x2, x3 }
	for wi = 1, 4 do
		local w = xs[wi]
		for bit = 31, 0, -1 do
			if band(rshift(w, bit), 1) ~= 0 then
				z0 = bxor(z0, v0); z1 = bxor(z1, v1); z2 = bxor(z2, v2); z3 = bxor(z3, v3)
			end
			local lsb = band(v3, 1)
			v3 = bor(rshift(v3, 1), lshift(band(v2, 1), 31))
			v2 = bor(rshift(v2, 1), lshift(band(v1, 1), 31))
			v1 = bor(rshift(v1, 1), lshift(band(v0, 1), 31))
			v0 = rshift(v0, 1)
			if lsb ~= 0 then v0 = bxor(v0, 0xE1000000) end
		end
	end
	return z0, z1, z2, z3
end

-- OpenSSL ghashv8-armx.pl encodes each power H^k as (H^k << 1 mod poly) stored as (lo64_LE, hi64_LE)
local function encodeArmv8H(w0: number, w1: number, w2: number, w3: number): (number, number, number, number)
	local msb = rshift(w0, 31)
	local h0 = bor(lshift(w0, 1), rshift(w1, 31))
	local h1 = bor(lshift(w1, 1), rshift(w2, 31))
	local h2 = bor(lshift(w2, 1), rshift(w3, 31))
	local h3 = bor(lshift(w3, 1), msb)
	if msb ~= 0 then h0 = bxor(h0, 0xC2000000) end
	-- Return LE u32 quad matching (lo64_LE = (h3, h2), hi64_LE = (h1, h0))
	return h3, h2, h1, h0
end

local function decodeArmv8H(l0: number, l1: number, h0: number, h1: number): (number, number, number, number)
	-- Inverse of encodeArmv8H: recover big-endian (w0, w1, w2, w3) from (h3, h2, h1, h0)
	local msb = band(l0, 1)
	local ah0 = if msb ~= 0 then bxor(h1, 0xC2000000) else h1
	local w0 = bor(lshift(msb, 31), rshift(ah0, 1))
	local w1 = bor(lshift(band(ah0, 1), 31), rshift(h0, 1))
	local w2 = bor(lshift(band(h0, 1), 31), rshift(l1, 1))
	local w3 = bor(lshift(band(l1, 1), 31), rshift(l0, 1))
	return w0, w1, w2, w3
end

function OpenSslShaChaCha.registerHandlers(
	st: CryptoCounters,
	regSym: (string, (CpuState) -> ()) -> (),
	regRva: (number, (CpuState) -> ()) -> ()
)
	local function hChaCha20(cpu: CpuState)
		st.chachaCalls += 1
		local outLo, _ = AArch64Cpu.getX(cpu, 0)
		local inLo, _ = AArch64Cpu.getX(cpu, 1)
		local lenLo, _ = AArch64Cpu.getX(cpu, 2)
		local keyLo, _ = AArch64Cpu.getX(cpu, 3)
		local ctrLo, _ = AArch64Cpu.getX(cpu, 4)
		if lenLo == 0 then return end
		local base = table.create(16, 0)
		base[1] = 0x61707865; base[2] = 0x3320646E; base[3] = 0x79622D32; base[4] = 0x6B206574
		for i = 0, 7 do base[5 + i] = AArch64Cpu.loadU32(cpu, keyLo + i * 4) end
		for i = 0, 3 do base[13 + i] = AArch64Cpu.loadU32(cpu, ctrLo + i * 4) end
		local work = table.create(16, 0)
		local off = 0
		while off < lenLo do
			for i = 1, 16 do work[i] = base[i] end
			for _ = 1, 10 do
				chachaQuarter(work, 1, 5, 9, 13); chachaQuarter(work, 2, 6, 10, 14)
				chachaQuarter(work, 3, 7, 11, 15); chachaQuarter(work, 4, 8, 12, 16)
				chachaQuarter(work, 1, 6, 11, 16); chachaQuarter(work, 2, 7, 12, 13)
				chachaQuarter(work, 3, 8, 9, 14); chachaQuarter(work, 4, 5, 10, 15)
			end
			local rem = lenLo - off
			local chunk = if rem < 64 then rem else 64
			for j = 0, chunk - 1 do
				local wi = (j // 4) + 1
				local wv = band(work[wi] + base[wi], 0xFFFFFFFF)
				local ks = band(rshift(wv, (j % 4) * 8), 0xFF)
				AArch64Cpu.storeU8(cpu, outLo + off + j, bxor(AArch64Cpu.loadU8(cpu, inLo + off + j), ks))
			end
			base[13] = band(base[13] + 1, 0xFFFFFFFF)
			off += 64
		end
	end

	local function hSha1(cpu: CpuState)
		local ctxLo, _ = AArch64Cpu.getX(cpu, 0)
		local inpLo, _ = AArch64Cpu.getX(cpu, 1)
		local num, _ = AArch64Cpu.getX(cpu, 2)
		st.sha1Blocks += num
		local h0 = AArch64Cpu.loadU32(cpu, ctxLo + 0)
		local h1 = AArch64Cpu.loadU32(cpu, ctxLo + 4)
		local h2 = AArch64Cpu.loadU32(cpu, ctxLo + 8)
		local h3 = AArch64Cpu.loadU32(cpu, ctxLo + 12)
		local h4 = AArch64Cpu.loadU32(cpu, ctxLo + 16)
		local w = table.create(80, 0)
		for b = 0, num - 1 do
			local base = inpLo + b * 64
			for i = 0, 15 do w[i + 1] = loadBe32(cpu, base + i * 4) end
			for i = 17, 80 do w[i] = lrotate(bxor(w[i - 3], w[i - 8], w[i - 14], w[i - 16]), 1) end
			local a, bv, c, d, e = h0, h1, h2, h3, h4
			for i = 1, 80 do
				local f, k
				if i <= 20 then
					f = bor(band(bv, c), band(bnot(bv), d)); k = 0x5A827999
				elseif i <= 40 then
					f = bxor(bv, c, d); k = 0x6ED9EBA1
				elseif i <= 60 then
					f = bor(band(bv, c), band(bv, d), band(c, d)); k = 0x8F1BBCDC
				else
					f = bxor(bv, c, d); k = 0xCA62C1D6
				end
				local temp = band(lrotate(a, 5) + f + e + k + w[i], 0xFFFFFFFF)
				e = d; d = c; c = lrotate(bv, 30); bv = a; a = temp
			end
			h0 = band(h0 + a, 0xFFFFFFFF); h1 = band(h1 + bv, 0xFFFFFFFF); h2 = band(h2 + c, 0xFFFFFFFF)
			h3 = band(h3 + d, 0xFFFFFFFF); h4 = band(h4 + e, 0xFFFFFFFF)
		end
		AArch64Cpu.storeU32(cpu, ctxLo + 0, h0); AArch64Cpu.storeU32(cpu, ctxLo + 4, h1)
		AArch64Cpu.storeU32(cpu, ctxLo + 8, h2); AArch64Cpu.storeU32(cpu, ctxLo + 12, h3)
		AArch64Cpu.storeU32(cpu, ctxLo + 16, h4)
	end

	local function hSha256(cpu: CpuState)
		local ctxLo, _ = AArch64Cpu.getX(cpu, 0)
		local inpLo, _ = AArch64Cpu.getX(cpu, 1)
		local num, _ = AArch64Cpu.getX(cpu, 2)
		st.sha256Blocks += num
		local h0 = AArch64Cpu.loadU32(cpu, ctxLo + 0); local h1 = AArch64Cpu.loadU32(cpu, ctxLo + 4)
		local h2 = AArch64Cpu.loadU32(cpu, ctxLo + 8); local h3 = AArch64Cpu.loadU32(cpu, ctxLo + 12)
		local h4 = AArch64Cpu.loadU32(cpu, ctxLo + 16); local h5 = AArch64Cpu.loadU32(cpu, ctxLo + 20)
		local h6 = AArch64Cpu.loadU32(cpu, ctxLo + 24); local h7 = AArch64Cpu.loadU32(cpu, ctxLo + 28)
		local w = table.create(64, 0)
		for b = 0, num - 1 do
			local base = inpLo + b * 64
			for i = 0, 15 do w[i + 1] = loadBe32(cpu, base + i * 4) end
			for i = 17, 64 do
				local wm15 = w[i - 15]
				local s0 = bxor(rrotate(wm15, 7), rrotate(wm15, 18), rshift(wm15, 3))
				local wm2 = w[i - 2]
				local s1 = bxor(rrotate(wm2, 17), rrotate(wm2, 19), rshift(wm2, 10))
				w[i] = band(w[i - 16] + s0 + w[i - 7] + s1, 0xFFFFFFFF)
			end
			local a, bv, c, d, e, f, g, h = h0, h1, h2, h3, h4, h5, h6, h7
			for i = 1, 64 do
				local S1 = bxor(rrotate(e, 6), rrotate(e, 11), rrotate(e, 25))
				local ch = bxor(band(e, f), band(bnot(e), g))
				local t1 = band(h + S1 + ch + SHA256_K[i] + w[i], 0xFFFFFFFF)
				local S0 = bxor(rrotate(a, 2), rrotate(a, 13), rrotate(a, 22))
				local maj = bxor(band(a, bv), band(a, c), band(bv, c))
				local t2 = band(S0 + maj, 0xFFFFFFFF)
				h = g; g = f; f = e; e = band(d + t1, 0xFFFFFFFF)
				d = c; c = bv; bv = a; a = band(t1 + t2, 0xFFFFFFFF)
			end
			h0 = band(h0 + a, 0xFFFFFFFF); h1 = band(h1 + bv, 0xFFFFFFFF)
			h2 = band(h2 + c, 0xFFFFFFFF); h3 = band(h3 + d, 0xFFFFFFFF)
			h4 = band(h4 + e, 0xFFFFFFFF); h5 = band(h5 + f, 0xFFFFFFFF)
			h6 = band(h6 + g, 0xFFFFFFFF); h7 = band(h7 + h, 0xFFFFFFFF)
		end
		AArch64Cpu.storeU32(cpu, ctxLo + 0, h0); AArch64Cpu.storeU32(cpu, ctxLo + 4, h1)
		AArch64Cpu.storeU32(cpu, ctxLo + 8, h2); AArch64Cpu.storeU32(cpu, ctxLo + 12, h3)
		AArch64Cpu.storeU32(cpu, ctxLo + 16, h4); AArch64Cpu.storeU32(cpu, ctxLo + 20, h5)
		AArch64Cpu.storeU32(cpu, ctxLo + 24, h6); AArch64Cpu.storeU32(cpu, ctxLo + 28, h7)
	end

	local function hSha512(cpu: CpuState)
		local ctxLo, _ = AArch64Cpu.getX(cpu, 0)
		local inpLo, _ = AArch64Cpu.getX(cpu, 1)
		local num, _ = AArch64Cpu.getX(cpu, 2)
		st.sha512Blocks += num
		local hl, hh = table.create(8, 0), table.create(8, 0)
		for i = 0, 7 do
			hl[i + 1] = AArch64Cpu.loadU32(cpu, ctxLo + i * 8)
			hh[i + 1] = AArch64Cpu.loadU32(cpu, ctxLo + i * 8 + 4)
		end
		local wl, wh = table.create(80, 0), table.create(80, 0)
		for b = 0, num - 1 do
			local base = inpLo + b * 128
			for i = 0, 15 do
				wh[i + 1] = loadBe32(cpu, base + i * 8)
				wl[i + 1] = loadBe32(cpu, base + i * 8 + 4)
			end
			for i = 17, 80 do
				local r1L, r1H = rotr64(wl[i - 15], wh[i - 15], 1)
				local r8L, r8H = rotr64(wl[i - 15], wh[i - 15], 8)
				local s7L, s7H = shr64(wl[i - 15], wh[i - 15], 7)
				local s0L, s0H = bxor(r1L, r8L, s7L), bxor(r1H, r8H, s7H)
				local r19L, r19H = rotr64(wl[i - 2], wh[i - 2], 19)
				local r61L, r61H = rotr64(wl[i - 2], wh[i - 2], 61)
				local s6L, s6H = shr64(wl[i - 2], wh[i - 2], 6)
				local s1L, s1H = bxor(r19L, r61L, s6L), bxor(r19H, r61H, s6H)
				local tL, tH = add64(wl[i - 16], wh[i - 16], s0L, s0H)
				tL, tH = add64(tL, tH, wl[i - 7], wh[i - 7])
				wl[i], wh[i] = add64(tL, tH, s1L, s1H)
			end
			local aL,aH, bL,bH, cL,cH, dL,dH, eL,eH, fL,fH, gL,gH, hL,hH =
				hl[1],hh[1], hl[2],hh[2], hl[3],hh[3], hl[4],hh[4], hl[5],hh[5], hl[6],hh[6], hl[7],hh[7], hl[8],hh[8]
			for i = 1, 80 do
				local e14L, e14H = rotr64(eL, eH, 14)
				local e18L, e18H = rotr64(eL, eH, 18)
				local e41L, e41H = rotr64(eL, eH, 41)
				local S1L, S1H = bxor(e14L, e18L, e41L), bxor(e14H, e18H, e41H)
				local chL, chH = bxor(band(eL, fL), band(bnot(eL), gL)), bxor(band(eH, fH), band(bnot(eH), gH))
				local t1L, t1H = add64(hL, hH, S1L, S1H)
				t1L, t1H = add64(t1L, t1H, chL, chH)
				t1L, t1H = add64(t1L, t1H, SHA512_KL[i], SHA512_KH[i])
				t1L, t1H = add64(t1L, t1H, wl[i], wh[i])
				local a28L, a28H = rotr64(aL, aH, 28)
				local a34L, a34H = rotr64(aL, aH, 34)
				local a39L, a39H = rotr64(aL, aH, 39)
				local S0L, S0H = bxor(a28L, a34L, a39L), bxor(a28H, a34H, a39H)
				local majL = bxor(band(aL, bL), band(aL, cL), band(bL, cL))
				local majH = bxor(band(aH, bH), band(aH, cH), band(bH, cH))
				local t2L, t2H = add64(S0L, S0H, majL, majH)
				hL,hH = gL,gH; gL,gH = fL,fH; fL,fH = eL,eH
				eL,eH = add64(dL, dH, t1L, t1H)
				dL,dH = cL,cH; cL,cH = bL,bH; bL,bH = aL,aH
				aL,aH = add64(t1L, t1H, t2L, t2H)
			end
			hl[1],hh[1] = add64(hl[1],hh[1], aL,aH); hl[2],hh[2] = add64(hl[2],hh[2], bL,bH)
			hl[3],hh[3] = add64(hl[3],hh[3], cL,cH); hl[4],hh[4] = add64(hl[4],hh[4], dL,dH)
			hl[5],hh[5] = add64(hl[5],hh[5], eL,eH); hl[6],hh[6] = add64(hl[6],hh[6], fL,fH)
			hl[7],hh[7] = add64(hl[7],hh[7], gL,gH); hl[8],hh[8] = add64(hl[8],hh[8], hL,hH)
		end
		for i = 0, 7 do
			AArch64Cpu.storeU32(cpu, ctxLo + i * 8, hl[i + 1])
			AArch64Cpu.storeU32(cpu, ctxLo + i * 8 + 4, hh[i + 1])
		end
	end

	local function storeU32x4(cpu: CpuState, va: number, u0: number, u1: number, u2: number, u3: number)
		AArch64Cpu.storeU32(cpu, va + 0, u0); AArch64Cpu.storeU32(cpu, va + 4, u1)
		AArch64Cpu.storeU32(cpu, va + 8, u2); AArch64Cpu.storeU32(cpu, va + 12, u3)
	end

	local function hGcmInit(cpu: CpuState)
		st.gcmCalls += 1
		local htLo, _ = AArch64Cpu.getX(cpu, 0)
		local hLo, _ = AArch64Cpu.getX(cpu, 1)
		-- OpenSSL H[2] = { be64(H[0..7]), be64(H[8..15]) } stored LE in host memory
		local w1 = AArch64Cpu.loadU32(cpu, hLo + 0); local w0 = AArch64Cpu.loadU32(cpu, hLo + 4)
		local w3 = AArch64Cpu.loadU32(cpu, hLo + 8); local w2 = AArch64Cpu.loadU32(cpu, hLo + 12)
		local e1_0, e1_1, e1_2, e1_3 = encodeArmv8H(w0, w1, w2, w3)
		local h2_0, h2_1, h2_2, h2_3 = gf128Mul(w0, w1, w2, w3, w0, w1, w2, w3)
		local e2_0, e2_1, e2_2, e2_3 = encodeArmv8H(h2_0, h2_1, h2_2, h2_3)
		local h3_0, h3_1, h3_2, h3_3 = gf128Mul(h2_0, h2_1, h2_2, h2_3, w0, w1, w2, w3)
		local e3_0, e3_1, e3_2, e3_3 = encodeArmv8H(h3_0, h3_1, h3_2, h3_3)
		local h4_0, h4_1, h4_2, h4_3 = gf128Mul(h2_0, h2_1, h2_2, h2_3, h2_0, h2_1, h2_2, h2_3)
		local e4_0, e4_1, e4_2, e4_3 = encodeArmv8H(h4_0, h4_1, h4_2, h4_3)
		storeU32x4(cpu, htLo + 0, e1_0, e1_1, e1_2, e1_3)
		storeU32x4(cpu, htLo + 16, bxor(e1_0, e1_2), bxor(e1_1, e1_3), bxor(e2_0, e2_2), bxor(e2_1, e2_3))
		storeU32x4(cpu, htLo + 32, e2_0, e2_1, e2_2, e2_3)
		storeU32x4(cpu, htLo + 48, e3_0, e3_1, e3_2, e3_3)
		storeU32x4(cpu, htLo + 64, bxor(e3_0, e3_2), bxor(e3_1, e3_3), bxor(e4_0, e4_2), bxor(e4_1, e4_3))
		storeU32x4(cpu, htLo + 80, e4_0, e4_1, e4_2, e4_3)
	end

	local function loadBeXi(cpu: CpuState, va: number): (number, number, number, number)
		return loadBe32(cpu, va + 0), loadBe32(cpu, va + 4), loadBe32(cpu, va + 8), loadBe32(cpu, va + 12)
	end

	local function storeBeXi(cpu: CpuState, va: number, w0: number, w1: number, w2: number, w3: number)
		local ws = { w0, w1, w2, w3 }
		for i = 0, 3 do
			local w = ws[i + 1]
			AArch64Cpu.storeU8(cpu, va + i * 4 + 0, band(rshift(w, 24), 0xFF))
			AArch64Cpu.storeU8(cpu, va + i * 4 + 1, band(rshift(w, 16), 0xFF))
			AArch64Cpu.storeU8(cpu, va + i * 4 + 2, band(rshift(w, 8), 0xFF))
			AArch64Cpu.storeU8(cpu, va + i * 4 + 3, band(w, 0xFF))
		end
	end

	local function hGcmGmult(cpu: CpuState)
		st.gcmCalls += 1
		local xiLo, _ = AArch64Cpu.getX(cpu, 0)
		local htLo, _ = AArch64Cpu.getX(cpu, 1)
		local x0, x1, x2, x3 = loadBeXi(cpu, xiLo)
		local h0, h1, h2, h3 = decodeArmv8H(
			AArch64Cpu.loadU32(cpu, htLo + 0), AArch64Cpu.loadU32(cpu, htLo + 4),
			AArch64Cpu.loadU32(cpu, htLo + 8), AArch64Cpu.loadU32(cpu, htLo + 12)
		)
		local r0, r1, r2, r3 = gf128Mul(x0, x1, x2, x3, h0, h1, h2, h3)
		storeBeXi(cpu, xiLo, r0, r1, r2, r3)
	end

	local function hGcmGhash(cpu: CpuState)
		st.gcmCalls += 1
		local xiLo, _ = AArch64Cpu.getX(cpu, 0)
		local htLo, _ = AArch64Cpu.getX(cpu, 1)
		local inpLo, _ = AArch64Cpu.getX(cpu, 2)
		local lenLo, _ = AArch64Cpu.getX(cpu, 3)
		local x0, x1, x2, x3 = loadBeXi(cpu, xiLo)
		local h0, h1, h2, h3 = decodeArmv8H(
			AArch64Cpu.loadU32(cpu, htLo + 0), AArch64Cpu.loadU32(cpu, htLo + 4),
			AArch64Cpu.loadU32(cpu, htLo + 8), AArch64Cpu.loadU32(cpu, htLo + 12)
		)
		local off = 0
		while off + 16 <= lenLo do
			local b0, b1, b2, b3 = loadBeXi(cpu, inpLo + off)
			x0, x1, x2, x3 = gf128Mul(bxor(x0, b0), bxor(x1, b1), bxor(x2, b2), bxor(x3, b3), h0, h1, h2, h3)
			off += 16
		end
		storeBeXi(cpu, xiLo, x0, x1, x2, x3)
	end

	regSym("ChaCha20_ctr32", hChaCha20); regRva(0x02BB30C0, hChaCha20)
	regSym("sha1_block_data_order", hSha1); regRva(0x02C09A80, hSha1)
	regSym("sha256_block_data_order", hSha256); regRva(0x02C0B500, hSha256)
	regSym("sha512_block_data_order", hSha512); regRva(0x02C0E180, hSha512)
	regSym("gcm_init_v8", hGcmInit); regRva(0x02BE17C0, hGcmInit)
	regRva(0x02BE18F0, hGcmGmult)
	regRva(0x02BE1960, hGcmGhash)
end

return OpenSslShaChaCha
