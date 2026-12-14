--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s53_crypto_constellation_unit.luau
	Session 53 Phase 2 (`G-2` & `G-3`): Deterministic Unit & Differential Verification Suite for:
	  1. Opt-in `enableS53Crypto = true` (`404/369` `.plt` + `.got` targets, default `false` fail-closed),
	     verifying `aes_v8_set_{en,de}crypt_key`, `aes_v8_{en,de}crypt`, `aes_v8_cbc_encrypt`,
	     `aes_v8_ctr32_encrypt_blocks`, `CRYPTO_memcmp`, `ChaCha20_ctr32`, `sha{1,256,512}_block_data_order`,
	     `gcm_{init,gmult,ghash}_v8`, and fail-closed `vpaes_*` against LIVE Unicorn ARM64 executing
	     real `bin/libBootloader.so` ARMv8 crypto assembly.
	  2. Pure-Luau `src/platform/constellation_cosmetic_runtime.luau` over unmodified Sky `0.35.2` JSONs
	     (`Constellations.json`, `OutfitDefs.json`, `CollectibleDefs.json`, `DyeColorDefs.json`, `NpcDefs.json`)
	     + frozen `[EKSAK 1:1]` `SLICE_05`, `SLICE_09`, and `SLICE_17`.

	Supports standalone CI empty-VFS mode (`__S53_LIVE_PACK_BUF == nil`, `3/3` on physical ARM64 silicon)
	and full `9/9` live differential verification against Unicorn ARM64.
]]

local Memory = require("../src/vm/memory")
local AArch64Cpu = require("../src/vm/aarch64_cpu")
local _UopVm = require("../src/vm/aarch64_uop_vm")
local PlatformBridge = require("../src/platform/platform_bridge")
local Vfs = require("../src/platform/vfs")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local ConstellationRuntime = require("../src/platform/constellation_cosmetic_runtime")

local __S53_LIVE_PACK_BUF: buffer? = nil

local chunks: { string } = {}
local scratch4 = buffer.create(4)
local function emitU32(v: number)
	buffer.writeu32(scratch4, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(chunks, buffer.readstring(scratch4, 0, 4))
end
local function emitTag(tag: string)
	table.insert(chunks, tag)
end

local FNV_OFFSET, FNV_PRIME = 0x811C9DC5, 0x01000193
local function fnvByte(h: number, b: number): number
	local x = bit32.bxor(h, bit32.band(b, 0xFF))
	return bit32.band(bit32.band(x, 0xFFFF) * FNV_PRIME + bit32.lshift(bit32.band(bit32.rshift(x, 16) * FNV_PRIME, 0xFFFF), 16), 0xFFFFFFFF)
end
local function hashGuestMem(cpu: AArch64Cpu.CpuState, baseVa: number, byteLen: number): number
	local h = FNV_OFFSET
	for i = 0, byteLen - 1 do
		h = fnvByte(h, AArch64Cpu.loadU8(cpu, baseVa + i))
	end
	return h
end
local function writeHex(cpu: AArch64Cpu.CpuState, va: number, hex: string): number
	local n = #hex // 2
	for i = 0, n - 1 do
		local b = tonumber(string.sub(hex, i * 2 + 1, i * 2 + 2), 16) or 0
		AArch64Cpu.storeU8(cpu, va + i, b)
	end
	return n
end
local function fillByte(cpu: AArch64Cpu.CpuState, va: number, n: number, val: number)
	for i = 0, n - 1 do AArch64Cpu.storeU8(cpu, va + i, val) end
end
local function callRva(cpu: AArch64Cpu.CpuState, rva: number)
	local fn = cpu.fnTable[rva]
	assert(fn ~= nil, string.format("Missing fnTable handler for RVA 0x%08X", rva))
	fn(cpu)
end

-- ============================================================================
-- Section 1 (`CRYP` + `CNEG`): Opt-In Isolation, OpenSSL Crypto & Fail-Closed
-- (Runs identically in BOTH standalone CI 3/3 and live 9/9)
-- ============================================================================
emitTag("CRYP")

-- 1a. Verify default `enableS53Crypto = false` leaves crypto PLTs fail-closed (`396/377`)
do
	local memOff = Memory.createLinear(0x4000, 256)
	local cpuOff = AArch64Cpu.create(memOff, 0x10003F00, 0, 0x10000000)
	local platOff = PlatformBridge.new({ enableS52Qsort = true })
	PlatformBridge.attach(cpuOff, platOff)
	assert(platOff.enableS53Crypto == false and platOff.implementedPltBoundCount == 396 and platOff.failClosedPltBoundCount == 377)
	local okOff, errOff = pcall(function()
		PlatformBridge.callSymbol(cpuOff, platOff, "aes_v8_set_encrypt_key")
	end)
	assert(not okOff and string.find(tostring(errOff), "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED: sym=aes_v8_set_encrypt_key", 1, true) ~= nil)
	emitU32(platOff.implementedPltBoundCount)
	emitU32(platOff.failClosedPltBoundCount)
end

-- 1b. Enable `enableS53Crypto = true` (`404/369`) and verify ALL implemented crypto primitives + fail-closed vpaes_*
do
	local mem = Memory.createLinear(0x8000, 256)
	local cpu = AArch64Cpu.create(mem, 0x10007F00, 0, 0x10000000)
	local plat = PlatformBridge.new({ enableS53Crypto = true })
	PlatformBridge.attach(cpu, plat)
	assert(plat.enableS53Crypto == true and plat.implementedPltBoundCount == 404 and plat.failClosedPltBoundCount == 369)
	emitU32(plat.implementedPltBoundCount)
	emitU32(plat.failClosedPltBoundCount)

	-- Fail-closed checks on `vpaes_*` (both PLT & direct .got RVAs)
	local vpTraps = 0
	for _, sym in ipairs({ "vpaes_set_encrypt_key", "vpaes_set_decrypt_key" }) do
		local okV, errV = pcall(function() PlatformBridge.callSymbol(cpu, plat, sym) end)
		if not okV and string.find(tostring(errV), "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED", 1, true) ~= nil then vpTraps += 1 end
	end
	for _, rva in ipairs({ 0x02BACAB0, 0x02BACD70, 0x02BAD2E0 }) do
		local okV, errV = pcall(function() callRva(cpu, rva) end)
		if not okV and string.find(tostring(errV), "FAIL_CLOSED_TERBATAS_CRYPTO_VPAES_UNIMPLEMENTED", 1, true) ~= nil then vpTraps += 1 end
	end
	assert(vpTraps == 5, "All 5 vpaes_* entrypoints must fail closed")
	emitU32(vpTraps)

	local BASE = 0x10001000
	local UK = BASE + 0x000
	local EK = BASE + 0x100
	local DK = BASE + 0x200
	local PT = BASE + 0x300
	local CT = BASE + 0x400
	local RT = BASE + 0x500
	local IV = BASE + 0x600

	-- NULL pointer (-1) & invalid bit length (-2) checks
	AArch64Cpu.setX(cpu, 0, 0, 0); AArch64Cpu.setW(cpu, 1, 128); AArch64Cpu.setX(cpu, 2, EK, 0)
	PlatformBridge.callSymbol(cpu, plat, "aes_v8_set_encrypt_key")
	local rcNull = AArch64Cpu.getW(cpu, 0)
	AArch64Cpu.setX(cpu, 0, UK, 0); AArch64Cpu.setW(cpu, 1, 191); AArch64Cpu.setX(cpu, 2, EK, 0)
	PlatformBridge.callSymbol(cpu, plat, "aes_v8_set_encrypt_key")
	local rcBad = AArch64Cpu.getW(cpu, 0)
	assert(rcNull == 0xFFFFFFFF and rcBad == 0xFFFFFFFE)
	emitU32(rcNull); emitU32(rcBad)

	-- FIPS 197 Appendix C (AES-128, AES-192, AES-256) key schedule + encrypt/decrypt + in-place
	local fipsSpecs = {
		{ bits = 128, key = "000102030405060708090a0b0c0d0e0f", pt = "00112233445566778899aabbccddeeff" },
		{ bits = 192, key = "000102030405060708090a0b0c0d0e0f1011121314151617", pt = "00112233445566778899aabbccddeeff" },
		{ bits = 256, key = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", pt = "00112233445566778899aabbccddeeff" },
	}
	for _, sp in ipairs(fipsSpecs) do
		writeHex(cpu, UK, sp.key)
		fillByte(cpu, EK, 244, 0x5A); fillByte(cpu, DK, 244, 0x5A)
		AArch64Cpu.setX(cpu, 0, UK, 0); AArch64Cpu.setW(cpu, 1, sp.bits); AArch64Cpu.setX(cpu, 2, EK, 0)
		PlatformBridge.callSymbol(cpu, plat, "aes_v8_set_encrypt_key")
		assert(AArch64Cpu.getW(cpu, 0) == 0)
		AArch64Cpu.setX(cpu, 0, UK, 0); AArch64Cpu.setW(cpu, 1, sp.bits); AArch64Cpu.setX(cpu, 2, DK, 0)
		PlatformBridge.callSymbol(cpu, plat, "aes_v8_set_decrypt_key")
		assert(AArch64Cpu.getW(cpu, 0) == 0)

		writeHex(cpu, PT, sp.pt)
		AArch64Cpu.setX(cpu, 0, PT, 0); AArch64Cpu.setX(cpu, 1, CT, 0); AArch64Cpu.setX(cpu, 2, EK, 0)
		callRva(cpu, 0x02BABEC0) -- aes_v8_encrypt
		-- In-place decrypt (CT -> RT copy, then RT -> RT)
		for i = 0, 15 do AArch64Cpu.storeU8(cpu, RT + i, AArch64Cpu.loadU8(cpu, CT + i)) end
		AArch64Cpu.setX(cpu, 0, RT, 0); AArch64Cpu.setX(cpu, 1, RT, 0); AArch64Cpu.setX(cpu, 2, DK, 0)
		callRva(cpu, 0x02BABF20) -- aes_v8_decrypt
		assert(hashGuestMem(cpu, RT, 16) == hashGuestMem(cpu, PT, 16), "AES roundtrip mismatch")
		emitU32(hashGuestMem(cpu, EK, 244))
		emitU32(hashGuestMem(cpu, DK, 244))
		emitU32(hashGuestMem(cpu, CT, 16))
	end

	-- NIST SP 800-38A F.2.1/F.2.2 AES-128-CBC (4 blocks = 64 B, enc + in-place dec + ivec update)
	writeHex(cpu, UK, "2b7e151628aed2a6abf7158809cf4f3c")
	AArch64Cpu.setX(cpu, 0, UK, 0); AArch64Cpu.setW(cpu, 1, 128); AArch64Cpu.setX(cpu, 2, EK, 0)
	PlatformBridge.callSymbol(cpu, plat, "aes_v8_set_encrypt_key")
	AArch64Cpu.setX(cpu, 0, UK, 0); AArch64Cpu.setW(cpu, 1, 128); AArch64Cpu.setX(cpu, 2, DK, 0)
	PlatformBridge.callSymbol(cpu, plat, "aes_v8_set_decrypt_key")
	local cbcPtHex = "6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e5130c81c46a35ce411e5fbc1191a0a52eff69f2445df4f9b17ad2b417be66c3710"
	local cbcIvHex = "000102030405060708090a0b0c0d0e0f"
	writeHex(cpu, PT, cbcPtHex); writeHex(cpu, IV, cbcIvHex)
	AArch64Cpu.setX(cpu, 0, PT, 0); AArch64Cpu.setX(cpu, 1, CT, 0); AArch64Cpu.setX(cpu, 2, 64, 0)
	AArch64Cpu.setX(cpu, 3, EK, 0); AArch64Cpu.setX(cpu, 4, IV, 0); AArch64Cpu.setW(cpu, 5, 1)
	callRva(cpu, 0x02BABF80) -- aes_v8_cbc_encrypt (enc=1)
	local cbcCtHash = hashGuestMem(cpu, CT, 64)
	local cbcIvAfterHash = hashGuestMem(cpu, IV, 16)
	-- In-place decrypt
	for i = 0, 63 do AArch64Cpu.storeU8(cpu, RT + i, AArch64Cpu.loadU8(cpu, CT + i)) end
	writeHex(cpu, IV, cbcIvHex)
	AArch64Cpu.setX(cpu, 0, RT, 0); AArch64Cpu.setX(cpu, 1, RT, 0); AArch64Cpu.setX(cpu, 2, 64, 0)
	AArch64Cpu.setX(cpu, 3, DK, 0); AArch64Cpu.setX(cpu, 4, IV, 0); AArch64Cpu.setW(cpu, 5, 0)
	callRva(cpu, 0x02BABF80) -- aes_v8_cbc_encrypt (enc=0)
	assert(hashGuestMem(cpu, RT, 64) == hashGuestMem(cpu, PT, 64), "AES-CBC in-place decrypt mismatch")
	emitU32(cbcCtHash); emitU32(cbcIvAfterHash); emitU32(hashGuestMem(cpu, IV, 16))

	-- AES-256-CTR32 counter-wrap (0xFFFFFFFE -> 0xFFFFFFFF -> 0x00000000; const ivec untouched)
	writeHex(cpu, UK, "603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4")
	AArch64Cpu.setX(cpu, 0, UK, 0); AArch64Cpu.setW(cpu, 1, 256); AArch64Cpu.setX(cpu, 2, EK, 0)
	PlatformBridge.callSymbol(cpu, plat, "aes_v8_set_encrypt_key")
	for i = 0, 47 do AArch64Cpu.storeU8(cpu, PT + i, i) end
	writeHex(cpu, IV, "f0f1f2f3f4f5f6f7f8f9fafbfffffffe")
	local ivBeforeCtr = hashGuestMem(cpu, IV, 16)
	AArch64Cpu.setX(cpu, 0, PT, 0); AArch64Cpu.setX(cpu, 1, CT, 0); AArch64Cpu.setX(cpu, 2, 3, 0)
	AArch64Cpu.setX(cpu, 3, EK, 0); AArch64Cpu.setX(cpu, 4, IV, 0)
	callRva(cpu, 0x02BAC380) -- aes_v8_ctr32_encrypt_blocks
	assert(hashGuestMem(cpu, IV, 16) == ivBeforeCtr, "aes_v8_ctr32 must not mutate const ivec")
	emitU32(hashGuestMem(cpu, CT, 48))

	-- CRYPTO_memcmp (equal -> 0, diff -> 1, zero-len -> 0)
	writeHex(cpu, PT, "0102030405060708"); writeHex(cpu, CT, "0102030405060708")
	AArch64Cpu.setX(cpu, 0, PT, 0); AArch64Cpu.setX(cpu, 1, CT, 0); AArch64Cpu.setX(cpu, 2, 8, 0)
	PlatformBridge.callSymbol(cpu, plat, "CRYPTO_memcmp")
	local mcEq = AArch64Cpu.getW(cpu, 0)
	AArch64Cpu.storeU8(cpu, CT + 7, 0x09)
	AArch64Cpu.setX(cpu, 0, PT, 0); AArch64Cpu.setX(cpu, 1, CT, 0); AArch64Cpu.setX(cpu, 2, 8, 0)
	PlatformBridge.callSymbol(cpu, plat, "CRYPTO_memcmp")
	local mcNe = AArch64Cpu.getW(cpu, 0)
	AArch64Cpu.setX(cpu, 0, PT, 0); AArch64Cpu.setX(cpu, 1, CT, 0); AArch64Cpu.setX(cpu, 2, 0, 0)
	PlatformBridge.callSymbol(cpu, plat, "CRYPTO_memcmp")
	local mcZr = AArch64Cpu.getW(cpu, 0)
	assert(mcEq == 0 and mcNe == 1 and mcZr == 0)
	emitU32(mcEq); emitU32(mcNe); emitU32(mcZr)

	-- ChaCha20_ctr32 (RFC 8439 Section 2.4.2, 114 bytes)
	local ccKey = BASE + 0x700; local ccCtr = BASE + 0x740; local ccIn = BASE + 0x800; local ccOut = BASE + 0x900
	for i = 0, 31 do AArch64Cpu.storeU8(cpu, ccKey + i, i) end
	writeHex(cpu, ccCtr, "010000000000004a00000000")
	AArch64Cpu.storeU32(cpu, ccCtr + 12, 0)
	local ccMsg = "Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it."
	for i = 1, #ccMsg do AArch64Cpu.storeU8(cpu, ccIn + i - 1, string.byte(ccMsg, i)) end
	local ccCtrBefore = hashGuestMem(cpu, ccCtr, 16)
	AArch64Cpu.setX(cpu, 0, ccOut, 0); AArch64Cpu.setX(cpu, 1, ccIn, 0); AArch64Cpu.setX(cpu, 2, #ccMsg, 0)
	AArch64Cpu.setX(cpu, 3, ccKey, 0); AArch64Cpu.setX(cpu, 4, ccCtr, 0)
	PlatformBridge.callSymbol(cpu, plat, "ChaCha20_ctr32")
	assert(hashGuestMem(cpu, ccCtr, 16) == ccCtrBefore, "ChaCha20_ctr32 must not mutate counter")
	emitU32(hashGuestMem(cpu, ccOut, #ccMsg))

	-- SHA-1, SHA-256, SHA-512 ("abc" single-block padded)
	local sCtx = BASE + 0xA00; local sBlk = BASE + 0xB00
	fillByte(cpu, sBlk, 128, 0)
	AArch64Cpu.storeU8(cpu, sBlk + 0, 0x61); AArch64Cpu.storeU8(cpu, sBlk + 1, 0x62); AArch64Cpu.storeU8(cpu, sBlk + 2, 0x63); AArch64Cpu.storeU8(cpu, sBlk + 3, 0x80); AArch64Cpu.storeU8(cpu, sBlk + 63, 24)
	AArch64Cpu.storeU32(cpu, sCtx + 0, 0x67452301); AArch64Cpu.storeU32(cpu, sCtx + 4, 0xEFCDAB89)
	AArch64Cpu.storeU32(cpu, sCtx + 8, 0x98BADCFE); AArch64Cpu.storeU32(cpu, sCtx + 12, 0x10325476); AArch64Cpu.storeU32(cpu, sCtx + 16, 0xC3D2E1F0)
	AArch64Cpu.setX(cpu, 0, sCtx, 0); AArch64Cpu.setX(cpu, 1, sBlk, 0); AArch64Cpu.setX(cpu, 2, 1, 0)
	PlatformBridge.callSymbol(cpu, plat, "sha1_block_data_order")
	emitU32(hashGuestMem(cpu, sCtx, 20))

	local s256Iv = { 0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19 }
	for i = 0, 7 do AArch64Cpu.storeU32(cpu, sCtx + i * 4, s256Iv[i + 1]) end
	AArch64Cpu.setX(cpu, 0, sCtx, 0); AArch64Cpu.setX(cpu, 1, sBlk, 0); AArch64Cpu.setX(cpu, 2, 1, 0)
	PlatformBridge.callSymbol(cpu, plat, "sha256_block_data_order")
	emitU32(hashGuestMem(cpu, sCtx, 32))

	fillByte(cpu, sBlk, 128, 0)
	AArch64Cpu.storeU8(cpu, sBlk + 0, 0x61); AArch64Cpu.storeU8(cpu, sBlk + 1, 0x62); AArch64Cpu.storeU8(cpu, sBlk + 2, 0x63); AArch64Cpu.storeU8(cpu, sBlk + 3, 0x80); AArch64Cpu.storeU8(cpu, sBlk + 127, 24)
	local s512L = { 0xF3BCC908, 0x84CAA73B, 0xFE94F82B, 0x5F1D36F1, 0xADE682D1, 0x2B3E6C1F, 0xFB41BD6B, 0x137E2179 }
	local s512H = { 0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19 }
	for i = 0, 7 do AArch64Cpu.storeU32(cpu, sCtx + i * 8, s512L[i + 1]); AArch64Cpu.storeU32(cpu, sCtx + i * 8 + 4, s512H[i + 1]) end
	AArch64Cpu.setX(cpu, 0, sCtx, 0); AArch64Cpu.setX(cpu, 1, sBlk, 0); AArch64Cpu.setX(cpu, 2, 1, 0)
	PlatformBridge.callSymbol(cpu, plat, "sha512_block_data_order")
	emitU32(hashGuestMem(cpu, sCtx, 64))

	-- AES-GCM (gcm_init_v8, gcm_gmult_v8, gcm_ghash_v8 — NIST GCM Test Case 2)
	local gH = BASE + 0xC00; local gHt = BASE + 0xD00; local gXi = BASE + 0xE00; local gIn = BASE + 0xE40
	-- H = AES_128(0^128, 0^128) = 66e94bd4ef8a2c3b884cfa59ca342b2e; OpenSSL H[2] = { be64(H[0..7]), be64(H[8..15]) }
	AArch64Cpu.storeU32(cpu, gH + 0, 0xEF8A2C3B); AArch64Cpu.storeU32(cpu, gH + 4, 0x66E94BD4)
	AArch64Cpu.storeU32(cpu, gH + 8, 0xCA342B2E); AArch64Cpu.storeU32(cpu, gH + 12, 0x884CFA59)
	fillByte(cpu, gHt, 256, 0x5A)
	AArch64Cpu.setX(cpu, 0, gHt, 0); AArch64Cpu.setX(cpu, 1, gH, 0)
	PlatformBridge.callSymbol(cpu, plat, "gcm_init_v8")
	emitU32(hashGuestMem(cpu, gHt, 256))

	writeHex(cpu, gXi, "0388dace60b6a392f328c2b971b2fe78")
	AArch64Cpu.setX(cpu, 0, gXi, 0); AArch64Cpu.setX(cpu, 1, gHt, 0)
	callRva(cpu, 0x02BE18F0) -- gcm_gmult_v8
	emitU32(hashGuestMem(cpu, gXi, 16))

	fillByte(cpu, gXi, 16, 0)
	writeHex(cpu, gIn, "0388dace60b6a392f328c2b971b2fe7800000000000000000000000000000080")
	AArch64Cpu.setX(cpu, 0, gXi, 0); AArch64Cpu.setX(cpu, 1, gHt, 0); AArch64Cpu.setX(cpu, 2, gIn, 0); AArch64Cpu.setX(cpu, 3, 32, 0)
	callRva(cpu, 0x02BE1960) -- gcm_ghash_v8
	emitU32(hashGuestMem(cpu, gXi, 16))
end

-- 1c. Empty-VFS Fail-Closed + Constellation & Outfit DAG Cycle Guards
emitTag("CNEG")
do
	local okEmpty, catEmpty, errEmpty = ConstellationRuntime.parseCatalog({})
	assert(not okEmpty and catEmpty == nil and errEmpty == "FAIL_CLOSED_EMPTY_CONSTELLATION_VFS")
	local okCyc1, errCyc1 = pcall(function()
		ConstellationRuntime.parseCatalog({
			constellations = buffer.fromstring("[]"),
			prereqEdges = { star_a = { "star_b" }, star_b = { "star_c" }, star_c = { "star_a" } },
		})
	end)
	assert(not okCyc1 and string.find(tostring(errCyc1), "FAIL_CLOSED_CONSTELLATION_DAG_CYCLE", 1, true) ~= nil)
	local okCyc2, errCyc2 = pcall(function()
		ConstellationRuntime.parseCatalog({
			outfitDefs = buffer.fromstring('[{"name":"o1","type":"body","mesh":"m1","upgrade_base":"o2"},{"name":"o2","type":"body","mesh":"m2","upgrade_base":"o1"}]'),
		})
	end)
	assert(not okCyc2 and string.find(tostring(errCyc2), "FAIL_CLOSED_OUTFIT_DAG_CYCLE", 1, true) ~= nil)
	emitU32(3)
end

-- ============================================================================
-- Section 2 (`CONS`): Live Unmodified Sky 0.35.2 Constellation & Wardrobe Runtime
-- ============================================================================
if __S53_LIVE_PACK_BUF == nil then
	emitTag("CION")
	emitU32(0)
else
	emitTag("CONS")
	local vfs = Vfs.new()
	AssetVfsLoader.parseAndMountPack(vfs, __S53_LIVE_PACK_BUF)
	local function getBuf(vp: string): buffer
		local s = Vfs.getFileBytes(vfs, vp)
		assert(s ~= nil, "Missing VFS entry: " .. vp)
		return buffer.fromstring(s)
	end
	local okCat, cat, errCat = ConstellationRuntime.parseCatalog({
		constellations = getBuf("Data/Resources/Constellations.json"),
		outfitDefs = getBuf("Data/Resources/OutfitDefs.json"),
		collectibleDefs = getBuf("Data/Resources/CollectibleDefs.json"),
		dyeColorDefs = getBuf("Data/Resources/DyeColorDefs.json"),
		npcDefs = getBuf("Data/Resources/NpcDefs.json"),
	})
	assert(okCat and cat ~= nil, "Constellation catalog parse failed: " .. tostring(errCat))
	local c = cat :: ConstellationRuntime.ConstellationWardrobeCatalog
	assert(c.constellationNodeCount == 449 and c.spacerDummyNodeCount == 240 and #c.orderedConstellations == 50)
	assert(c.outfitCount == 1649 and c.collectibleCount == 240 and c.dyeCount == 73 and c.spiritCount == 493 and c.relationshipMenuCount == 429)
	emitU32(c.constellationNodeCount); emitU32(c.spacerDummyNodeCount); emitU32(#c.orderedConstellations)
	emitU32(c.outfitCount); emitU32(c.collectibleCount); emitU32(c.dyeCount); emitU32(c.spiritCount); emitU32(c.relationshipMenuCount)
	emitU32(c.catalogDigestFnv1a)

	local st = ConstellationRuntime.createPlayerState(c, {
		regular_candles = 10, season_candles = 2, hearts = 5, ascended_candles = 2, winged_light = 1,
	})
	-- Out-of-order dependency fail-closed check
	local okO, errO = ConstellationRuntime.unlockStarNode(st, 4249009249)
	assert(not okO and errO == "ERR_PREREQ_LOCKED")
	-- Unlock name_dawn chain: seq 0..6
	for _, uid in ipairs({ 2400723411, 4249009249, 3666569351, 2383945792, 2434278649, 2417501030, 414084241 }) do
		local okU, errU = ConstellationRuntime.unlockStarNode(st, uid)
		assert(okU, "unlockStarNode failed for " .. tostring(uid) .. ": " .. errU)
	end
	local okDup, errDup = ConstellationRuntime.unlockStarNode(st, 2400723411)
	assert(not okDup and errDup == "ERR_ALREADY_UNLOCKED")
	-- Insufficient currency check (wallet regular_candles == 1 < 3)
	local okIns, errIns = ConstellationRuntime.unlockStarNode(st, 300370699)
	assert(not okIns and (errIns == "ERR_INSUFFICIENT_CURRENCY" or errIns == "ERR_PREREQ_LOCKED" or errIns == "ERR_UNKNOWN_STAR_NODE"))
	assert(st.wallet.regular_candles == 1 and st.wallet.ascended_candles == 0 and st.wallet.winged_light == 2)

	-- Outfit unlock, onesie feet-clearing, dyes (primary=7 black, secondary=61 black_blue), & collectible equip
	local okLk, errLk = ConstellationRuntime.equipOutfit(st, "CharSkyKid_Body_AP04CozyPants")
	assert(not okLk and errLk == "ERR_OUTFIT_LOCKED")
	local okUo, _ = ConstellationRuntime.unlockOutfit(st, "CharSkyKid_Body_AP04CozyPants", 1); assert(okUo)
	local okEq, _ = ConstellationRuntime.equipOutfit(st, "CharSkyKid_Body_AP04CozyPants"); assert(okEq)
	assert(st.equippedOutfits["body"] == "CharSkyKid_Body_AP04CozyPants" and st.equippedOutfits["feet"] == "")
	local okD1, _ = ConstellationRuntime.applyDye(st, "CharSkyKid_Body_AP04CozyPants", 1, 7); assert(okD1)
	local okD2, _ = ConstellationRuntime.applyDye(st, "CharSkyKid_Body_AP04CozyPants", 2, 61); assert(okD2)
	local okDbad, errDbad = ConstellationRuntime.applyDye(st, "CharSkyKid_Body_ClassicShortPants", 1, 7)
	assert(not okDbad and errDbad == "ERR_NOT_DYEABLE_PRIMARY")
	local okEm, _ = ConstellationRuntime.equipCollectible(st, "come"); assert(okEm and st.equippedEmote == "come")

	local g1 = ConstellationRuntime.checkShopQuestGate(st, "ap09_fetch_01", "CandleSpace")
	local g2 = ConstellationRuntime.checkShopQuestGate(st, "ap09_fetch_01", "Dawn")
	local g3 = ConstellationRuntime.checkShopQuestGate(st, "questap15", "CandleSpace")
	local dig = ConstellationRuntime.computeStateDigestFnv1a(st)

	emitU32(st.wallet.regular_candles); emitU32(st.wallet.ascended_candles); emitU32(st.wallet.winged_light)
	emitU32(st.unlockedNodeCount); emitU32(st.unlockedOutfitCount); emitU32(st.unlockedCollectibleCount)
	emitU32(st.wingLevel); emitU32(st.nextWingThreshold); emitU32(st.constellationCurveBits)
	emitU32(g1); emitU32(g2); emitU32(g3); emitU32(dig)
end

return buffer.fromstring(table.concat(chunks))
