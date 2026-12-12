--!strict
--!native
--!optimize 2
--[[
	src/platform/openssl_crypto_bridge.luau | Classification: [TERBATAS_PLATFORM_BRIDGE]
	Opt-in (`enableS53Crypto = true`, default `false`) pure-Luau bit32 + buffer OpenSSL ARMv8
	AES & CRYPTO_memcmp bridge matching `bin/libBootloader.so` byte-for-byte:
	  - Self-PLTs: `CRYPTO_memcmp` (0x02C4D9B0->0x02B15A40), `aes_v8_set_encrypt_key` (0x02C4D9D0->0x02BABC20),
	    `aes_v8_set_decrypt_key` (0x02C4D9E0->0x02BABE40), plus fail-closed traps for unreached `vpaes_*`.
	  - Direct `.got` targets via `regRva`: `aes_v8_encrypt` (0x02BABEC0), `aes_v8_decrypt` (0x02BABF20),
	    `aes_v8_cbc_encrypt` (0x02BABF80), `aes_v8_ctr32_encrypt_blocks` (0x02BAC380).
	  - Exact 244-byte `AES_KEY` layout: raw FIPS-197 byte-stream round keys at +0..(rounds+1)*16-1
	    (tail untouched), LE i32 `rounds` at +240; `0` edits to frozen `src/vm/**`; `0` Roblox globals.
]]
local AArch64Cpu = require("../vm/aarch64_cpu")
local OpenSslShaChaCha = require("./openssl_sha_chacha")

type CpuState = AArch64Cpu.CpuState
export type CryptoState = {
	memcmpCalls: number,
	aesSetEncCalls: number,
	aesSetDecCalls: number,
	aesEncCalls: number,
	aesDecCalls: number,
	aesCbcCalls: number,
	aesCtr32Calls: number,
	chachaCalls: number,
	sha1Blocks: number,
	sha256Blocks: number,
	sha512Blocks: number,
	gcmCalls: number,
}

local OpenSslCryptoBridge = {}

local bxor = bit32.bxor
local band = bit32.band
local bor = bit32.bor
local lshift = bit32.lshift
local rshift = bit32.rshift

local SBOX = buffer.create(256)
local INV_SBOX = buffer.create(256)
local MUL2 = buffer.create(256)
local MUL3 = buffer.create(256)
local MUL9 = buffer.create(256)
local MUL11 = buffer.create(256)
local MUL13 = buffer.create(256)
local MUL14 = buffer.create(256)
local RCON = { 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36 }

do
	local sboxData = {
		0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
		0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
		0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
		0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
		0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
		0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
		0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
		0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
		0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
		0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
		0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
		0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
		0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
		0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
		0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
		0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
	}
	for i = 0, 255 do
		local sv = sboxData[i + 1]
		buffer.writeu8(SBOX, i, sv)
		buffer.writeu8(INV_SBOX, sv, i)
		local m2 = if band(i, 0x80) ~= 0 then bxor(band(lshift(i, 1), 0xFF), 0x1B) else lshift(i, 1)
		local m4 = if band(m2, 0x80) ~= 0 then bxor(band(lshift(m2, 1), 0xFF), 0x1B) else lshift(m2, 1)
		local m8 = if band(m4, 0x80) ~= 0 then bxor(band(lshift(m4, 1), 0xFF), 0x1B) else lshift(m4, 1)
		buffer.writeu8(MUL2, i, m2)
		buffer.writeu8(MUL3, i, bxor(m2, i))
		buffer.writeu8(MUL9, i, bxor(m8, i))
		buffer.writeu8(MUL11, i, bxor(m8, m2, i))
		buffer.writeu8(MUL13, i, bxor(m8, m4, i))
		buffer.writeu8(MUL14, i, bxor(m8, m4, m2))
	end
end

local function expandEncKeyBuf(cpu: CpuState, userKeyVa: number, bits: number): (buffer, number)
	local nk = if bits == 128 then 4 elseif bits == 192 then 6 else 8
	local nr = nk + 6
	local totalBytes = (nr + 1) * 16
	local rk = buffer.create(totalBytes)
	for i = 0, nk * 4 - 1 do
		buffer.writeu8(rk, i, AArch64Cpu.loadU8(cpu, userKeyVa + i))
	end
	local rconIdx = 1
	local off = nk * 4
	local wIdx = nk
	while off < totalBytes do
		local t0 = buffer.readu8(rk, off - 4)
		local t1 = buffer.readu8(rk, off - 3)
		local t2 = buffer.readu8(rk, off - 2)
		local t3 = buffer.readu8(rk, off - 1)
		if (wIdx % nk) == 0 then
			local n0 = bxor(buffer.readu8(SBOX, t1), RCON[rconIdx])
			local n1 = buffer.readu8(SBOX, t2)
			local n2 = buffer.readu8(SBOX, t3)
			local n3 = buffer.readu8(SBOX, t0)
			t0, t1, t2, t3 = n0, n1, n2, n3
			rconIdx += 1
		elseif nk == 8 and (wIdx % 8) == 4 then
			t0 = buffer.readu8(SBOX, t0)
			t1 = buffer.readu8(SBOX, t1)
			t2 = buffer.readu8(SBOX, t2)
			t3 = buffer.readu8(SBOX, t3)
		end
		local prev = off - nk * 4
		buffer.writeu8(rk, off, bxor(buffer.readu8(rk, prev), t0))
		buffer.writeu8(rk, off + 1, bxor(buffer.readu8(rk, prev + 1), t1))
		buffer.writeu8(rk, off + 2, bxor(buffer.readu8(rk, prev + 2), t2))
		buffer.writeu8(rk, off + 3, bxor(buffer.readu8(rk, prev + 3), t3))
		off += 4
		wIdx += 1
	end
	return rk, nr
end

local function aesEncBlock(cpu: CpuState, keyVa: number, s0: number, s1: number, s2: number, s3: number, s4: number, s5: number, s6: number, s7: number, s8: number, s9: number, s10: number, s11: number, s12: number, s13: number, s14: number, s15: number): (number, number, number, number, number, number, number, number, number, number, number, number, number, number, number, number)
	local rounds = AArch64Cpu.loadU32(cpu, keyVa + 240)
	s0 = bxor(s0, AArch64Cpu.loadU8(cpu, keyVa + 0)); s1 = bxor(s1, AArch64Cpu.loadU8(cpu, keyVa + 1))
	s2 = bxor(s2, AArch64Cpu.loadU8(cpu, keyVa + 2)); s3 = bxor(s3, AArch64Cpu.loadU8(cpu, keyVa + 3))
	s4 = bxor(s4, AArch64Cpu.loadU8(cpu, keyVa + 4)); s5 = bxor(s5, AArch64Cpu.loadU8(cpu, keyVa + 5))
	s6 = bxor(s6, AArch64Cpu.loadU8(cpu, keyVa + 6)); s7 = bxor(s7, AArch64Cpu.loadU8(cpu, keyVa + 7))
	s8 = bxor(s8, AArch64Cpu.loadU8(cpu, keyVa + 8)); s9 = bxor(s9, AArch64Cpu.loadU8(cpu, keyVa + 9))
	s10 = bxor(s10, AArch64Cpu.loadU8(cpu, keyVa + 10)); s11 = bxor(s11, AArch64Cpu.loadU8(cpu, keyVa + 11))
	s12 = bxor(s12, AArch64Cpu.loadU8(cpu, keyVa + 12)); s13 = bxor(s13, AArch64Cpu.loadU8(cpu, keyVa + 13))
	s14 = bxor(s14, AArch64Cpu.loadU8(cpu, keyVa + 14)); s15 = bxor(s15, AArch64Cpu.loadU8(cpu, keyVa + 15))
	for r = 1, rounds - 1 do
		local a0 = buffer.readu8(SBOX, s0); local a1 = buffer.readu8(SBOX, s5)
		local a2 = buffer.readu8(SBOX, s10); local a3 = buffer.readu8(SBOX, s15)
		local a4 = buffer.readu8(SBOX, s4); local a5 = buffer.readu8(SBOX, s9)
		local a6 = buffer.readu8(SBOX, s14); local a7 = buffer.readu8(SBOX, s3)
		local a8 = buffer.readu8(SBOX, s8); local a9 = buffer.readu8(SBOX, s13)
		local a10 = buffer.readu8(SBOX, s2); local a11 = buffer.readu8(SBOX, s7)
		local a12 = buffer.readu8(SBOX, s12); local a13 = buffer.readu8(SBOX, s1)
		local a14 = buffer.readu8(SBOX, s6); local a15 = buffer.readu8(SBOX, s11)
		local rk = keyVa + r * 16
		s0 = bxor(buffer.readu8(MUL2, a0), buffer.readu8(MUL3, a1), a2, a3, AArch64Cpu.loadU8(cpu, rk + 0))
		s1 = bxor(a0, buffer.readu8(MUL2, a1), buffer.readu8(MUL3, a2), a3, AArch64Cpu.loadU8(cpu, rk + 1))
		s2 = bxor(a0, a1, buffer.readu8(MUL2, a2), buffer.readu8(MUL3, a3), AArch64Cpu.loadU8(cpu, rk + 2))
		s3 = bxor(buffer.readu8(MUL3, a0), a1, a2, buffer.readu8(MUL2, a3), AArch64Cpu.loadU8(cpu, rk + 3))
		s4 = bxor(buffer.readu8(MUL2, a4), buffer.readu8(MUL3, a5), a6, a7, AArch64Cpu.loadU8(cpu, rk + 4))
		s5 = bxor(a4, buffer.readu8(MUL2, a5), buffer.readu8(MUL3, a6), a7, AArch64Cpu.loadU8(cpu, rk + 5))
		s6 = bxor(a4, a5, buffer.readu8(MUL2, a6), buffer.readu8(MUL3, a7), AArch64Cpu.loadU8(cpu, rk + 6))
		s7 = bxor(buffer.readu8(MUL3, a4), a5, a6, buffer.readu8(MUL2, a7), AArch64Cpu.loadU8(cpu, rk + 7))
		s8 = bxor(buffer.readu8(MUL2, a8), buffer.readu8(MUL3, a9), a10, a11, AArch64Cpu.loadU8(cpu, rk + 8))
		s9 = bxor(a8, buffer.readu8(MUL2, a9), buffer.readu8(MUL3, a10), a11, AArch64Cpu.loadU8(cpu, rk + 9))
		s10 = bxor(a8, a9, buffer.readu8(MUL2, a10), buffer.readu8(MUL3, a11), AArch64Cpu.loadU8(cpu, rk + 10))
		s11 = bxor(buffer.readu8(MUL3, a8), a9, a10, buffer.readu8(MUL2, a11), AArch64Cpu.loadU8(cpu, rk + 11))
		s12 = bxor(buffer.readu8(MUL2, a12), buffer.readu8(MUL3, a13), a14, a15, AArch64Cpu.loadU8(cpu, rk + 12))
		s13 = bxor(a12, buffer.readu8(MUL2, a13), buffer.readu8(MUL3, a14), a15, AArch64Cpu.loadU8(cpu, rk + 13))
		s14 = bxor(a12, a13, buffer.readu8(MUL2, a14), buffer.readu8(MUL3, a15), AArch64Cpu.loadU8(cpu, rk + 14))
		s15 = bxor(buffer.readu8(MUL3, a12), a13, a14, buffer.readu8(MUL2, a15), AArch64Cpu.loadU8(cpu, rk + 15))
	end
	local rkF = keyVa + rounds * 16
	return
		bxor(buffer.readu8(SBOX, s0), AArch64Cpu.loadU8(cpu, rkF + 0)),
		bxor(buffer.readu8(SBOX, s5), AArch64Cpu.loadU8(cpu, rkF + 1)),
		bxor(buffer.readu8(SBOX, s10), AArch64Cpu.loadU8(cpu, rkF + 2)),
		bxor(buffer.readu8(SBOX, s15), AArch64Cpu.loadU8(cpu, rkF + 3)),
		bxor(buffer.readu8(SBOX, s4), AArch64Cpu.loadU8(cpu, rkF + 4)),
		bxor(buffer.readu8(SBOX, s9), AArch64Cpu.loadU8(cpu, rkF + 5)),
		bxor(buffer.readu8(SBOX, s14), AArch64Cpu.loadU8(cpu, rkF + 6)),
		bxor(buffer.readu8(SBOX, s3), AArch64Cpu.loadU8(cpu, rkF + 7)),
		bxor(buffer.readu8(SBOX, s8), AArch64Cpu.loadU8(cpu, rkF + 8)),
		bxor(buffer.readu8(SBOX, s13), AArch64Cpu.loadU8(cpu, rkF + 9)),
		bxor(buffer.readu8(SBOX, s2), AArch64Cpu.loadU8(cpu, rkF + 10)),
		bxor(buffer.readu8(SBOX, s7), AArch64Cpu.loadU8(cpu, rkF + 11)),
		bxor(buffer.readu8(SBOX, s12), AArch64Cpu.loadU8(cpu, rkF + 12)),
		bxor(buffer.readu8(SBOX, s1), AArch64Cpu.loadU8(cpu, rkF + 13)),
		bxor(buffer.readu8(SBOX, s6), AArch64Cpu.loadU8(cpu, rkF + 14)),
		bxor(buffer.readu8(SBOX, s11), AArch64Cpu.loadU8(cpu, rkF + 15))
end

local function aesDecBlock(cpu: CpuState, keyVa: number, s0: number, s1: number, s2: number, s3: number, s4: number, s5: number, s6: number, s7: number, s8: number, s9: number, s10: number, s11: number, s12: number, s13: number, s14: number, s15: number): (number, number, number, number, number, number, number, number, number, number, number, number, number, number, number, number)
	local rounds = AArch64Cpu.loadU32(cpu, keyVa + 240)
	s0 = bxor(s0, AArch64Cpu.loadU8(cpu, keyVa + 0)); s1 = bxor(s1, AArch64Cpu.loadU8(cpu, keyVa + 1))
	s2 = bxor(s2, AArch64Cpu.loadU8(cpu, keyVa + 2)); s3 = bxor(s3, AArch64Cpu.loadU8(cpu, keyVa + 3))
	s4 = bxor(s4, AArch64Cpu.loadU8(cpu, keyVa + 4)); s5 = bxor(s5, AArch64Cpu.loadU8(cpu, keyVa + 5))
	s6 = bxor(s6, AArch64Cpu.loadU8(cpu, keyVa + 6)); s7 = bxor(s7, AArch64Cpu.loadU8(cpu, keyVa + 7))
	s8 = bxor(s8, AArch64Cpu.loadU8(cpu, keyVa + 8)); s9 = bxor(s9, AArch64Cpu.loadU8(cpu, keyVa + 9))
	s10 = bxor(s10, AArch64Cpu.loadU8(cpu, keyVa + 10)); s11 = bxor(s11, AArch64Cpu.loadU8(cpu, keyVa + 11))
	s12 = bxor(s12, AArch64Cpu.loadU8(cpu, keyVa + 12)); s13 = bxor(s13, AArch64Cpu.loadU8(cpu, keyVa + 13))
	s14 = bxor(s14, AArch64Cpu.loadU8(cpu, keyVa + 14)); s15 = bxor(s15, AArch64Cpu.loadU8(cpu, keyVa + 15))
	for r = 1, rounds - 1 do
		local a0 = buffer.readu8(INV_SBOX, s0); local a1 = buffer.readu8(INV_SBOX, s13)
		local a2 = buffer.readu8(INV_SBOX, s10); local a3 = buffer.readu8(INV_SBOX, s7)
		local a4 = buffer.readu8(INV_SBOX, s4); local a5 = buffer.readu8(INV_SBOX, s1)
		local a6 = buffer.readu8(INV_SBOX, s14); local a7 = buffer.readu8(INV_SBOX, s11)
		local a8 = buffer.readu8(INV_SBOX, s8); local a9 = buffer.readu8(INV_SBOX, s5)
		local a10 = buffer.readu8(INV_SBOX, s2); local a11 = buffer.readu8(INV_SBOX, s15)
		local a12 = buffer.readu8(INV_SBOX, s12); local a13 = buffer.readu8(INV_SBOX, s9)
		local a14 = buffer.readu8(INV_SBOX, s6); local a15 = buffer.readu8(INV_SBOX, s3)
		local rk = keyVa + r * 16
		s0 = bxor(buffer.readu8(MUL14, a0), buffer.readu8(MUL11, a1), buffer.readu8(MUL13, a2), buffer.readu8(MUL9, a3), AArch64Cpu.loadU8(cpu, rk + 0))
		s1 = bxor(buffer.readu8(MUL9, a0), buffer.readu8(MUL14, a1), buffer.readu8(MUL11, a2), buffer.readu8(MUL13, a3), AArch64Cpu.loadU8(cpu, rk + 1))
		s2 = bxor(buffer.readu8(MUL13, a0), buffer.readu8(MUL9, a1), buffer.readu8(MUL14, a2), buffer.readu8(MUL11, a3), AArch64Cpu.loadU8(cpu, rk + 2))
		s3 = bxor(buffer.readu8(MUL11, a0), buffer.readu8(MUL13, a1), buffer.readu8(MUL9, a2), buffer.readu8(MUL14, a3), AArch64Cpu.loadU8(cpu, rk + 3))
		s4 = bxor(buffer.readu8(MUL14, a4), buffer.readu8(MUL11, a5), buffer.readu8(MUL13, a6), buffer.readu8(MUL9, a7), AArch64Cpu.loadU8(cpu, rk + 4))
		s5 = bxor(buffer.readu8(MUL9, a4), buffer.readu8(MUL14, a5), buffer.readu8(MUL11, a6), buffer.readu8(MUL13, a7), AArch64Cpu.loadU8(cpu, rk + 5))
		s6 = bxor(buffer.readu8(MUL13, a4), buffer.readu8(MUL9, a5), buffer.readu8(MUL14, a6), buffer.readu8(MUL11, a7), AArch64Cpu.loadU8(cpu, rk + 6))
		s7 = bxor(buffer.readu8(MUL11, a4), buffer.readu8(MUL13, a5), buffer.readu8(MUL9, a6), buffer.readu8(MUL14, a7), AArch64Cpu.loadU8(cpu, rk + 7))
		s8 = bxor(buffer.readu8(MUL14, a8), buffer.readu8(MUL11, a9), buffer.readu8(MUL13, a10), buffer.readu8(MUL9, a11), AArch64Cpu.loadU8(cpu, rk + 8))
		s9 = bxor(buffer.readu8(MUL9, a8), buffer.readu8(MUL14, a9), buffer.readu8(MUL11, a10), buffer.readu8(MUL13, a11), AArch64Cpu.loadU8(cpu, rk + 9))
		s10 = bxor(buffer.readu8(MUL13, a8), buffer.readu8(MUL9, a9), buffer.readu8(MUL14, a10), buffer.readu8(MUL11, a11), AArch64Cpu.loadU8(cpu, rk + 10))
		s11 = bxor(buffer.readu8(MUL11, a8), buffer.readu8(MUL13, a9), buffer.readu8(MUL9, a10), buffer.readu8(MUL14, a11), AArch64Cpu.loadU8(cpu, rk + 11))
		s12 = bxor(buffer.readu8(MUL14, a12), buffer.readu8(MUL11, a13), buffer.readu8(MUL13, a14), buffer.readu8(MUL9, a15), AArch64Cpu.loadU8(cpu, rk + 12))
		s13 = bxor(buffer.readu8(MUL9, a12), buffer.readu8(MUL14, a13), buffer.readu8(MUL11, a14), buffer.readu8(MUL13, a15), AArch64Cpu.loadU8(cpu, rk + 13))
		s14 = bxor(buffer.readu8(MUL13, a12), buffer.readu8(MUL9, a13), buffer.readu8(MUL14, a14), buffer.readu8(MUL11, a15), AArch64Cpu.loadU8(cpu, rk + 14))
		s15 = bxor(buffer.readu8(MUL11, a12), buffer.readu8(MUL13, a13), buffer.readu8(MUL9, a14), buffer.readu8(MUL14, a15), AArch64Cpu.loadU8(cpu, rk + 15))
	end
	local rkF = keyVa + rounds * 16
	return
		bxor(buffer.readu8(INV_SBOX, s0), AArch64Cpu.loadU8(cpu, rkF + 0)),
		bxor(buffer.readu8(INV_SBOX, s13), AArch64Cpu.loadU8(cpu, rkF + 1)),
		bxor(buffer.readu8(INV_SBOX, s10), AArch64Cpu.loadU8(cpu, rkF + 2)),
		bxor(buffer.readu8(INV_SBOX, s7), AArch64Cpu.loadU8(cpu, rkF + 3)),
		bxor(buffer.readu8(INV_SBOX, s4), AArch64Cpu.loadU8(cpu, rkF + 4)),
		bxor(buffer.readu8(INV_SBOX, s1), AArch64Cpu.loadU8(cpu, rkF + 5)),
		bxor(buffer.readu8(INV_SBOX, s14), AArch64Cpu.loadU8(cpu, rkF + 6)),
		bxor(buffer.readu8(INV_SBOX, s11), AArch64Cpu.loadU8(cpu, rkF + 7)),
		bxor(buffer.readu8(INV_SBOX, s8), AArch64Cpu.loadU8(cpu, rkF + 8)),
		bxor(buffer.readu8(INV_SBOX, s5), AArch64Cpu.loadU8(cpu, rkF + 9)),
		bxor(buffer.readu8(INV_SBOX, s2), AArch64Cpu.loadU8(cpu, rkF + 10)),
		bxor(buffer.readu8(INV_SBOX, s15), AArch64Cpu.loadU8(cpu, rkF + 11)),
		bxor(buffer.readu8(INV_SBOX, s12), AArch64Cpu.loadU8(cpu, rkF + 12)),
		bxor(buffer.readu8(INV_SBOX, s9), AArch64Cpu.loadU8(cpu, rkF + 13)),
		bxor(buffer.readu8(INV_SBOX, s6), AArch64Cpu.loadU8(cpu, rkF + 14)),
		bxor(buffer.readu8(INV_SBOX, s3), AArch64Cpu.loadU8(cpu, rkF + 15))
end

local function loadBlock16(cpu: CpuState, va: number): (number, number, number, number, number, number, number, number, number, number, number, number, number, number, number, number)
	return
		AArch64Cpu.loadU8(cpu, va + 0), AArch64Cpu.loadU8(cpu, va + 1), AArch64Cpu.loadU8(cpu, va + 2), AArch64Cpu.loadU8(cpu, va + 3),
		AArch64Cpu.loadU8(cpu, va + 4), AArch64Cpu.loadU8(cpu, va + 5), AArch64Cpu.loadU8(cpu, va + 6), AArch64Cpu.loadU8(cpu, va + 7),
		AArch64Cpu.loadU8(cpu, va + 8), AArch64Cpu.loadU8(cpu, va + 9), AArch64Cpu.loadU8(cpu, va + 10), AArch64Cpu.loadU8(cpu, va + 11),
		AArch64Cpu.loadU8(cpu, va + 12), AArch64Cpu.loadU8(cpu, va + 13), AArch64Cpu.loadU8(cpu, va + 14), AArch64Cpu.loadU8(cpu, va + 15)
end

local function storeBlock16(cpu: CpuState, va: number, b0: number, b1: number, b2: number, b3: number, b4: number, b5: number, b6: number, b7: number, b8: number, b9: number, b10: number, b11: number, b12: number, b13: number, b14: number, b15: number)
	AArch64Cpu.storeU8(cpu, va + 0, b0); AArch64Cpu.storeU8(cpu, va + 1, b1); AArch64Cpu.storeU8(cpu, va + 2, b2); AArch64Cpu.storeU8(cpu, va + 3, b3)
	AArch64Cpu.storeU8(cpu, va + 4, b4); AArch64Cpu.storeU8(cpu, va + 5, b5); AArch64Cpu.storeU8(cpu, va + 6, b6); AArch64Cpu.storeU8(cpu, va + 7, b7)
	AArch64Cpu.storeU8(cpu, va + 8, b8); AArch64Cpu.storeU8(cpu, va + 9, b9); AArch64Cpu.storeU8(cpu, va + 10, b10); AArch64Cpu.storeU8(cpu, va + 11, b11)
	AArch64Cpu.storeU8(cpu, va + 12, b12); AArch64Cpu.storeU8(cpu, va + 13, b13); AArch64Cpu.storeU8(cpu, va + 14, b14); AArch64Cpu.storeU8(cpu, va + 15, b15)
end

function OpenSslCryptoBridge.new(): CryptoState
	return {
		memcmpCalls = 0, aesSetEncCalls = 0, aesSetDecCalls = 0, aesEncCalls = 0,
		aesDecCalls = 0, aesCbcCalls = 0, aesCtr32Calls = 0, chachaCalls = 0,
		sha1Blocks = 0, sha256Blocks = 0, sha512Blocks = 0, gcmCalls = 0,
	}
end

function OpenSslCryptoBridge.registerHandlers(
	st: CryptoState,
	regSym: (string, (CpuState) -> ()) -> (),
	regRva: (number, (CpuState) -> ()) -> ()
)
	local function hCryptoMemcmp(cpu: CpuState)
		st.memcmpCalls += 1
		local aLo, _ = AArch64Cpu.getX(cpu, 0)
		local bLo, _ = AArch64Cpu.getX(cpu, 1)
		local nLo, _ = AArch64Cpu.getX(cpu, 2)
		local acc = 0
		for i = 0, nLo - 1 do
			acc = bor(acc, bxor(AArch64Cpu.loadU8(cpu, aLo + i), AArch64Cpu.loadU8(cpu, bLo + i)))
		end
		AArch64Cpu.setW(cpu, 0, if acc == 0 then 0 else 1)
	end

	local function hSetEncKey(cpu: CpuState)
		st.aesSetEncCalls += 1
		local ukLo, ukHi = AArch64Cpu.getX(cpu, 0)
		local bits = AArch64Cpu.getW(cpu, 1)
		local kLo, kHi = AArch64Cpu.getX(cpu, 2)
		if (ukLo == 0 and ukHi == 0) or (kLo == 0 and kHi == 0) then
			AArch64Cpu.setW(cpu, 0, 0xFFFFFFFF)
			return
		end
		if bits ~= 128 and bits ~= 192 and bits ~= 256 then
			AArch64Cpu.setW(cpu, 0, 0xFFFFFFFE)
			return
		end
		local rk, nr = expandEncKeyBuf(cpu, ukLo, bits)
		local nBytes = (nr + 1) * 16
		for i = 0, nBytes - 1 do
			AArch64Cpu.storeU8(cpu, kLo + i, buffer.readu8(rk, i))
		end
		AArch64Cpu.storeU32(cpu, kLo + 240, nr)
		AArch64Cpu.setW(cpu, 0, 0)
	end

	local function hSetDecKey(cpu: CpuState)
		st.aesSetDecCalls += 1
		local ukLo, ukHi = AArch64Cpu.getX(cpu, 0)
		local bits = AArch64Cpu.getW(cpu, 1)
		local kLo, kHi = AArch64Cpu.getX(cpu, 2)
		if (ukLo == 0 and ukHi == 0) or (kLo == 0 and kHi == 0) then
			AArch64Cpu.setW(cpu, 0, 0xFFFFFFFF)
			return
		end
		if bits ~= 128 and bits ~= 192 and bits ~= 256 then
			AArch64Cpu.setW(cpu, 0, 0xFFFFFFFE)
			return
		end
		local ek, nr = expandEncKeyBuf(cpu, ukLo, bits)
		for r = 0, nr do
			local srcOff = (nr - r) * 16
			local dstVa = kLo + r * 16
			if r == 0 or r == nr then
				for j = 0, 15 do
					AArch64Cpu.storeU8(cpu, dstVa + j, buffer.readu8(ek, srcOff + j))
				end
			else
				for col = 0, 3 do
					local cOff = srcOff + col * 4
					local b0 = buffer.readu8(ek, cOff + 0)
					local b1 = buffer.readu8(ek, cOff + 1)
					local b2 = buffer.readu8(ek, cOff + 2)
					local b3 = buffer.readu8(ek, cOff + 3)
					local dVa = dstVa + col * 4
					AArch64Cpu.storeU8(cpu, dVa + 0, bxor(buffer.readu8(MUL14, b0), buffer.readu8(MUL11, b1), buffer.readu8(MUL13, b2), buffer.readu8(MUL9, b3)))
					AArch64Cpu.storeU8(cpu, dVa + 1, bxor(buffer.readu8(MUL9, b0), buffer.readu8(MUL14, b1), buffer.readu8(MUL11, b2), buffer.readu8(MUL13, b3)))
					AArch64Cpu.storeU8(cpu, dVa + 2, bxor(buffer.readu8(MUL13, b0), buffer.readu8(MUL9, b1), buffer.readu8(MUL14, b2), buffer.readu8(MUL11, b3)))
					AArch64Cpu.storeU8(cpu, dVa + 3, bxor(buffer.readu8(MUL11, b0), buffer.readu8(MUL13, b1), buffer.readu8(MUL9, b2), buffer.readu8(MUL14, b3)))
				end
			end
		end
		AArch64Cpu.storeU32(cpu, kLo + 240, nr)
		AArch64Cpu.setW(cpu, 0, 0)
	end

	local function hAesEnc(cpu: CpuState)
		st.aesEncCalls += 1
		local inLo, _ = AArch64Cpu.getX(cpu, 0)
		local outLo, _ = AArch64Cpu.getX(cpu, 1)
		local kLo, _ = AArch64Cpu.getX(cpu, 2)
		local b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15 = loadBlock16(cpu, inLo)
		local o0,o1,o2,o3,o4,o5,o6,o7,o8,o9,o10,o11,o12,o13,o14,o15 = aesEncBlock(cpu, kLo, b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15)
		storeBlock16(cpu, outLo, o0,o1,o2,o3,o4,o5,o6,o7,o8,o9,o10,o11,o12,o13,o14,o15)
	end

	local function hAesDec(cpu: CpuState)
		st.aesDecCalls += 1
		local inLo, _ = AArch64Cpu.getX(cpu, 0)
		local outLo, _ = AArch64Cpu.getX(cpu, 1)
		local kLo, _ = AArch64Cpu.getX(cpu, 2)
		local b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15 = loadBlock16(cpu, inLo)
		local o0,o1,o2,o3,o4,o5,o6,o7,o8,o9,o10,o11,o12,o13,o14,o15 = aesDecBlock(cpu, kLo, b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15)
		storeBlock16(cpu, outLo, o0,o1,o2,o3,o4,o5,o6,o7,o8,o9,o10,o11,o12,o13,o14,o15)
	end

	local function hAesCbc(cpu: CpuState)
		st.aesCbcCalls += 1
		local inLo, _ = AArch64Cpu.getX(cpu, 0)
		local outLo, _ = AArch64Cpu.getX(cpu, 1)
		local lenLo, _ = AArch64Cpu.getX(cpu, 2)
		local kLo, _ = AArch64Cpu.getX(cpu, 3)
		local ivLo, _ = AArch64Cpu.getX(cpu, 4)
		local enc = AArch64Cpu.getW(cpu, 5)
		if lenLo == 0 then return end
		local v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15 = loadBlock16(cpu, ivLo)
		local off = 0
		if enc ~= 0 then
			while off < lenLo do
				local rem = lenLo - off
				local function rb(j: number): number return if j < rem then AArch64Cpu.loadU8(cpu, inLo + off + j) else 0 end
				v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15 = aesEncBlock(cpu, kLo,
					bxor(rb(0),v0), bxor(rb(1),v1), bxor(rb(2),v2), bxor(rb(3),v3),
					bxor(rb(4),v4), bxor(rb(5),v5), bxor(rb(6),v6), bxor(rb(7),v7),
					bxor(rb(8),v8), bxor(rb(9),v9), bxor(rb(10),v10), bxor(rb(11),v11),
					bxor(rb(12),v12), bxor(rb(13),v13), bxor(rb(14),v14), bxor(rb(15),v15))
				storeBlock16(cpu, outLo + off, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
				off += 16
			end
		else
			while off + 16 <= lenLo do
				local c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11,c12,c13,c14,c15 = loadBlock16(cpu, inLo + off)
				local d0,d1,d2,d3,d4,d5,d6,d7,d8,d9,d10,d11,d12,d13,d14,d15 = aesDecBlock(cpu, kLo, c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11,c12,c13,c14,c15)
				storeBlock16(cpu, outLo + off,
					bxor(d0,v0), bxor(d1,v1), bxor(d2,v2), bxor(d3,v3),
					bxor(d4,v4), bxor(d5,v5), bxor(d6,v6), bxor(d7,v7),
					bxor(d8,v8), bxor(d9,v9), bxor(d10,v10), bxor(d11,v11),
					bxor(d12,v12), bxor(d13,v13), bxor(d14,v14), bxor(d15,v15))
				v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15 = c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11,c12,c13,c14,c15
				off += 16
			end
		end
		storeBlock16(cpu, ivLo, v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
	end

	local function hAesCtr32(cpu: CpuState)
		st.aesCtr32Calls += 1
		local inLo, _ = AArch64Cpu.getX(cpu, 0)
		local outLo, _ = AArch64Cpu.getX(cpu, 1)
		local blocks, _ = AArch64Cpu.getX(cpu, 2)
		local kLo, _ = AArch64Cpu.getX(cpu, 3)
		local ivLo, _ = AArch64Cpu.getX(cpu, 4)
		if blocks == 0 then return end
		local i0,i1,i2,i3,i4,i5,i6,i7,i8,i9,i10,i11,i12,i13,i14,i15 = loadBlock16(cpu, ivLo)
		local ctr = bor(lshift(i12, 24), lshift(i13, 16), lshift(i14, 8), i15)
		for blk = 0, blocks - 1 do
			local off = blk * 16
			local c12 = band(rshift(ctr, 24), 0xFF)
			local c13 = band(rshift(ctr, 16), 0xFF)
			local c14 = band(rshift(ctr, 8), 0xFF)
			local c15 = band(ctr, 0xFF)
			local k0,k1,k2,k3,k4,k5,k6,k7,k8,k9,k10,k11,k12,k13,k14,k15 = aesEncBlock(cpu, kLo, i0,i1,i2,i3,i4,i5,i6,i7,i8,i9,i10,i11,c12,c13,c14,c15)
			local p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,p10,p11,p12,p13,p14,p15 = loadBlock16(cpu, inLo + off)
			storeBlock16(cpu, outLo + off,
				bxor(p0,k0), bxor(p1,k1), bxor(p2,k2), bxor(p3,k3),
				bxor(p4,k4), bxor(p5,k5), bxor(p6,k6), bxor(p7,k7),
				bxor(p8,k8), bxor(p9,k9), bxor(p10,k10), bxor(p11,k11),
				bxor(p12,k12), bxor(p13,k13), bxor(p14,k14), bxor(p15,k15))
			ctr = band(ctr + 1, 0xFFFFFFFF)
		end
	end

	local function failVpaes(name: string, rva: number): (CpuState) -> ()
		return function(cpu: CpuState)
			local lrLo, _ = AArch64Cpu.getX(cpu, 30)
			error(string.format("FAIL_CLOSED_TERBATAS_CRYPTO_VPAES_UNIMPLEMENTED: sym=%s rva=0x%08X lr=0x%08X", name, rva, lrLo))
		end
	end

	-- Self-PLT symbol hooks & matching direct RVA hooks
	regSym("CRYPTO_memcmp", hCryptoMemcmp); regRva(0x02B15A40, hCryptoMemcmp)
	regSym("aes_v8_set_encrypt_key", hSetEncKey); regRva(0x02BABC20, hSetEncKey)
	regSym("aes_v8_set_decrypt_key", hSetDecKey); regRva(0x02BABE40, hSetDecKey)
	-- Direct .got function-pointer targets (intercepted cleanly via cpu.fnTable[rva])
	regRva(0x02BABEC0, hAesEnc)
	regRva(0x02BABF20, hAesDec)
	regRva(0x02BABF80, hAesCbc)
	regRva(0x02BAC380, hAesCtr32)
	-- Fail-closed guards on unreached vpaes_* direct .got targets (vpaes self-PLTs stay fail-closed in plt_manifest)
	regRva(0x02BAD250, failVpaes("vpaes_set_encrypt_key", 0x02BAD250))
	regRva(0x02BAD290, failVpaes("vpaes_set_decrypt_key", 0x02BAD290))
	regRva(0x02BACAB0, failVpaes("vpaes_encrypt", 0x02BACAB0))
	regRva(0x02BACD70, failVpaes("vpaes_decrypt", 0x02BACD70))
	regRva(0x02BAD2E0, failVpaes("vpaes_cbc_encrypt", 0x02BAD2E0))
	-- Companion ChaCha20, SHA-1/256/512, & GCM-v8 handlers
	OpenSslShaChaCha.registerHandlers(st, regSym, regRva)
end

return OpenSslCryptoBridge
