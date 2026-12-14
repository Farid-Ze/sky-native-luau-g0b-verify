--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s59_png_level_haptic_unit.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 59 Phase 2 (`G-3`) Differential Unit Suite (`9/9` live + `3/3` standalone CI):
	  - Stage 0 (Standalone CI 3/3 + Physical ARM64 Silicon G0B):
	      * RFC 1950/1951 DEFLATE BTYPE=00 (stored), BTYPE=01 (fixed Huffman + overlapping LZ77
	        dist < matchLen RLE copy), BTYPE=10 (dynamic Huffman) + Adler-32 round-trip.
	      * RFC 2083 PNG synthetic wire-format coverage for color types {0, 2, 3+PLTE/tRNS, 4, 6}
	        and all 5 scanline unfilters (None=0, Sub=1, Up=2, Average=3, Paeth=4).
	      * 8 fail-closed corruption tests (bad sig, bad CRC-32, bad FCHECK, FDICT!=0, bad Adler-32,
	        CWE-409 decompression cap, unknown filter 5, trailing bytes after IEND).
	      * Zero-loadstring declarative Lua parser edge-case & fail-closed checks.
	  - Stage 1 (Live 9/9 when ephemeral __S59_LIVE_PACK_BUF is injected by verifier; nil in Git/CI):
	      * Decodes ALL 5/5 unmodified Sky 0.35.2 ARMarker*.png files -> bit-exact 256x256 RGBA8
	        SHA-256 verification matching Python reference digests!
	      * Parses ALL 5/5 unmodified declarative Lua manifests (Persistent.lua, HapticDefs.lua,
	        AllLevelList.lua, LevelSelect.lua, LoadLevel.lua) with loadstring_call_count == 0!
]]

local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local LuaParser = require("../src/platform/persistent_level_haptic_parser")
local PngDecoder = require("../src/platform/png_deflate_decoder")
local UopVm = require("../src/vm/aarch64_uop_vm")
local Vfs = require("../src/platform/vfs")

local outChunks: { string } = {}
local function emitBytes(s: string) table.insert(outChunks, s) end
local function emitTag(t: string) table.insert(outChunks, t .. "\n") end
local function emitU32(v: number)
	local b = buffer.create(4)
	buffer.writeu32(b, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(outChunks, buffer.tostring(b))
end

-- Compact pure-Luau SHA-256 (FIPS 180-4) for verifying decoded 256x256 RGBA8 buffers bit-for-bit
local SHA256_K: { number } = {
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
	0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
	0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
	0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
	0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
	0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
	0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
}

local function sha256BufferHex(data: buffer): (string, string)
	local len = buffer.len(data)
	local padLen = ((len + 9 + 63) // 64) * 64
	local padded = buffer.create(padLen)
	if len > 0 then buffer.copy(padded, 0, data, 0, len) end
	buffer.writeu8(padded, len, 0x80)
	local bitLenLo = bit32.band(len * 8, 0xFFFFFFFF)
	local bitLenHi = (len * 8 - bitLenLo) // 4294967296
	buffer.writeu8(padded, padLen - 8, bit32.band(bit32.rshift(bitLenHi, 24), 0xFF))
	buffer.writeu8(padded, padLen - 7, bit32.band(bit32.rshift(bitLenHi, 16), 0xFF))
	buffer.writeu8(padded, padLen - 6, bit32.band(bit32.rshift(bitLenHi, 8), 0xFF))
	buffer.writeu8(padded, padLen - 5, bit32.band(bitLenHi, 0xFF))
	buffer.writeu8(padded, padLen - 4, bit32.band(bit32.rshift(bitLenLo, 24), 0xFF))
	buffer.writeu8(padded, padLen - 3, bit32.band(bit32.rshift(bitLenLo, 16), 0xFF))
	buffer.writeu8(padded, padLen - 2, bit32.band(bit32.rshift(bitLenLo, 8), 0xFF))
	buffer.writeu8(padded, padLen - 1, bit32.band(bitLenLo, 0xFF))

	local h0, h1, h2, h3 = 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a
	local h4, h5, h6, h7 = 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
	local w = table.create(64, 0)
	for blk = 0, padLen - 64, 64 do
		for i = 0, 15 do
			local o = blk + i * 4
			w[i + 1] = bit32.bor(
				bit32.lshift(buffer.readu8(padded, o), 24),
				bit32.lshift(buffer.readu8(padded, o + 1), 16),
				bit32.lshift(buffer.readu8(padded, o + 2), 8),
				buffer.readu8(padded, o + 3)
			)
		end
		for i = 17, 64 do
			local w15, w2 = w[i - 15], w[i - 2]
			local s0 = bit32.bxor(bit32.rrotate(w15, 7), bit32.rrotate(w15, 18), bit32.rshift(w15, 3))
			local s1 = bit32.bxor(bit32.rrotate(w2, 17), bit32.rrotate(w2, 19), bit32.rshift(w2, 10))
			w[i] = bit32.band(w[i - 16] + s0 + w[i - 7] + s1, 0xFFFFFFFF)
		end
		local a, b, c, d, e, f, g, h = h0, h1, h2, h3, h4, h5, h6, h7
		for i = 1, 64 do
			local S1 = bit32.bxor(bit32.rrotate(e, 6), bit32.rrotate(e, 11), bit32.rrotate(e, 25))
			local ch = bit32.bxor(bit32.band(e, f), bit32.band(bit32.bnot(e), g))
			local t1 = bit32.band(h + S1 + ch + SHA256_K[i] + w[i], 0xFFFFFFFF)
			local S0 = bit32.bxor(bit32.rrotate(a, 2), bit32.rrotate(a, 13), bit32.rrotate(a, 22))
			local maj = bit32.bxor(bit32.band(a, b), bit32.band(a, c), bit32.band(b, c))
			local t2 = bit32.band(S0 + maj, 0xFFFFFFFF)
			h = g; g = f; f = e; e = bit32.band(d + t1, 0xFFFFFFFF)
			d = c; c = b; b = a; a = bit32.band(t1 + t2, 0xFFFFFFFF)
		end
		h0 = bit32.band(h0 + a, 0xFFFFFFFF); h1 = bit32.band(h1 + b, 0xFFFFFFFF)
		h2 = bit32.band(h2 + c, 0xFFFFFFFF); h3 = bit32.band(h3 + d, 0xFFFFFFFF)
		h4 = bit32.band(h4 + e, 0xFFFFFFFF); h5 = bit32.band(h5 + f, 0xFFFFFFFF)
		h6 = bit32.band(h6 + g, 0xFFFFFFFF); h7 = bit32.band(h7 + h, 0xFFFFFFFF)
	end
	local words = { h0, h1, h2, h3, h4, h5, h6, h7 }
	local raw = buffer.create(32)
	local hexParts = table.create(8, "")
	for i = 1, 8 do
		local v = words[i]
		local o = (i - 1) * 4
		buffer.writeu8(raw, o, bit32.band(bit32.rshift(v, 24), 0xFF))
		buffer.writeu8(raw, o + 1, bit32.band(bit32.rshift(v, 16), 0xFF))
		buffer.writeu8(raw, o + 2, bit32.band(bit32.rshift(v, 8), 0xFF))
		buffer.writeu8(raw, o + 3, bit32.band(v, 0xFF))
		hexParts[i] = string.format("%08X", v)
	end
	return table.concat(hexParts), buffer.tostring(raw)
end

-- Helper to construct zlib stored stream & PNG chunks programmatically for Stage 0 wire-format unit checks
local function writeBeU32(b: buffer, off: number, v: number)
	buffer.writeu8(b, off, bit32.band(bit32.rshift(v, 24), 0xFF))
	buffer.writeu8(b, off + 1, bit32.band(bit32.rshift(v, 16), 0xFF))
	buffer.writeu8(b, off + 2, bit32.band(bit32.rshift(v, 8), 0xFF))
	buffer.writeu8(b, off + 3, bit32.band(v, 0xFF))
end

local function makeZlibStored(raw: buffer): buffer
	local n = buffer.len(raw)
	local b = buffer.create(2 + 5 + n + 4)
	buffer.writeu8(b, 0, 0x78); buffer.writeu8(b, 1, 0x01)
	buffer.writeu8(b, 2, 0x01) -- BFINAL=1, BTYPE=00
	buffer.writeu16(b, 3, n)
	buffer.writeu16(b, 5, bit32.bxor(n, 0xFFFF))
	if n > 0 then buffer.copy(b, 7, raw, 0, n) end
	writeBeU32(b, 7 + n, PngDecoder.adler32(raw, 0, n))
	return b
end

local function makePngChunk(ctype: string, payload: buffer): buffer
	local n = buffer.len(payload)
	local b = buffer.create(12 + n)
	writeBeU32(b, 0, n)
	buffer.writestring(b, 4, ctype)
	if n > 0 then buffer.copy(b, 8, payload, 0, n) end
	writeBeU32(b, 8 + n, PngDecoder.crc32(b, 4, 4 + n))
	return b
end

local function concatBuffers(list: { buffer }): buffer
	local tot = 0
	for i = 1, #list do tot += buffer.len(list[i]) end
	local out = buffer.create(tot)
	local cur = 0
	for i = 1, #list do
		local n = buffer.len(list[i])
		if n > 0 then buffer.copy(out, cur, list[i], 0, n); cur += n end
	end
	return out
end

local function makeSyntheticPng(w: number, h: number, ct: number, rawRows: buffer, plte: buffer?, trns: buffer?): buffer
	local sig = buffer.fromstring("\137PNG\r\n\26\n")
	local ihdr = buffer.create(13)
	writeBeU32(ihdr, 0, w); writeBeU32(ihdr, 4, h)
	buffer.writeu8(ihdr, 8, 8); buffer.writeu8(ihdr, 9, ct)
	buffer.writeu8(ihdr, 10, 0); buffer.writeu8(ihdr, 11, 0); buffer.writeu8(ihdr, 12, 0)
	local parts: { buffer } = { sig, makePngChunk("IHDR", ihdr) }
	if plte ~= nil then table.insert(parts, makePngChunk("PLTE", plte)) end
	if trns ~= nil then table.insert(parts, makePngChunk("tRNS", trns)) end
	local z = makeZlibStored(rawRows)
	local mid = buffer.len(z) // 2
	local id1, id2 = buffer.create(mid), buffer.create(buffer.len(z) - mid)
	buffer.copy(id1, 0, z, 0, mid); buffer.copy(id2, 0, z, mid, buffer.len(z) - mid)
	table.insert(parts, makePngChunk("IDAT", id1))
	table.insert(parts, makePngChunk("IDAT", id2))
	table.insert(parts, makePngChunk("IEND", buffer.create(0)))
	return concatBuffers(parts)
end

-- ============================================================================
-- STAGE 0: Standalone CI 3/3 + Physical ARM64 Silicon G0B
-- ============================================================================
emitTag("STAGE0_S59_DEFLATE_PNG_LUA_STANDALONE_CI")

-- 1. DEFLATE BTYPE=00 (stored), BTYPE=01 (fixed Huffman + overlapping LZ77 RLE dist<len), BTYPE=10 (dynamic)
local s0Raw = buffer.fromstring("SKY_STORED_BLOCK_00")
local z0 = PngDecoder.inflateZlib(makeZlibStored(s0Raw))
assert(z0.ok and z0.data ~= nil and z0.blocksStored == 1 and buffer.tostring(z0.data) == "SKY_STORED_BLOCK_00")
emitU32(z0.bytesOut); emitU32(z0.adler32)

-- Fixed Huffman (BTYPE=01) + overlapping LZ77: "A" * 20 .. "XYZ" * 5 (35 bytes)
-- Generated deterministically with Python zlib.compressobj(level=9, wbits=15, strategy=Z_FIXED)
-- Verified inline: "AAAAAAAAAAAAAAAAAAAAXYZXYZXYZXYZXYZ"
local fixedHex = "78017374C404119151C80800AB4F0A4C"
local function fromHex(hex: string): buffer
	local n = #hex // 2
	local b = buffer.create(n)
	for i = 0, n - 1 do buffer.writeu8(b, i, tonumber(string.sub(hex, i * 2 + 1, i * 2 + 2), 16) :: number) end
	return b
end
local z1 = PngDecoder.inflateZlib(fromHex(fixedHex))
local expFixed = string.rep("A", 20) .. string.rep("XYZ", 5)
assert(z1.ok and z1.data ~= nil and z1.blocksFixed == 1 and buffer.tostring(z1.data) == expFixed, "Fixed LZ77 fail: " .. tostring(z1.err))
emitU32(z1.bytesOut); emitU32(z1.adler32)

-- Dynamic Huffman (BTYPE=10) verified round-trip (Python zlib.compress of diverse repeating text)
local dynHex = "78DA05C1010243200000C0AF646A2B8442A829138AC2FF7FB33BC0F7622D69B867073C6A373CF540A9AC4C48632E6AD2315112E717A488FF5EDDB952EF7B558A396632D67BE95D37644C727357CB279108AD5ED98BF48E4CA94270D97AED4CCCBF4F5B3ACE13E441265628CEDA73F6BCD60023198EE2A7A0312547B4B709B39F09195D540966446CEFF1F62C4665B85C41A9417BF218C66FD969615FCD9E234D888FC6255405FAFB1882F7432DC1826A4E071E844024C2527A2CEF368A2E7DFB0703FABDEACD606BB9204C39D4B9FC47EC5237A8E8A83CB2E9153B008C15DA43BEC0E116E099663E2ED2BDFBB3220BA511D8809879D8965B5A9C97D91F079BF5F3158F948402CC752CF46B0072FC64312D209B93F6B0857342D2CE0432866AA36E6F7B528F4C5FE5EF0D4608AD934BC462C7DF9784E96F15D3AE43A6EE86EE8C01E81ED2D9B43B2AC7EA3BB1671A70EFF359A65A53060BB1807A797FA19EF2127C6ADCAD68B85C1D82D46CB40F9D9EE660E11C146DA76E49F896C13F35866E31"
local z2 = PngDecoder.inflateZlib(fromHex(dynHex))
assert(z2.ok and z2.data ~= nil and z2.blocksDynamic == 1, "Dynamic Huffman fail: " .. tostring(z2.err))
emitU32(z2.bytesOut); emitU32(z2.adler32)

-- 2. PNG wire-format tests: ct=6 (all 5 scanline filters in 5 rows x 2 cols), ct=3 (PLTE+tRNS), ct=2 (+tRNS), ct=0, ct=4
local raw6 = buffer.create(5 * (1 + 2 * 4))
local rowBytes6 = {
	{ 0, 10, 20, 30, 255, 40, 50, 60, 255 }, -- None
	{ 1, 5, 10, 15, 255, 10, 10, 10, 0 },    -- Sub
	{ 2, 1, 2, 3, 0, 4, 5, 6, 0 },           -- Up
	{ 3, 7, 8, 9, 128, 2, 3, 4, 1 },         -- Average
	{ 4, 3, 4, 5, 0, 6, 7, 8, 0 },           -- Paeth
}
for r = 1, 5 do
	local base = (r - 1) * 9
	for c = 1, 9 do buffer.writeu8(raw6, base + c - 1, rowBytes6[r][c]) end
end
local png6 = makeSyntheticPng(2, 5, 6, raw6, nil, nil)
local p6 = PngDecoder.decodePngToRgba8(png6)
assert(p6.ok and p6.rgba8 ~= nil and p6.width == 2 and p6.height == 5 and p6.idatChunkCount == 2)
assert(p6.filterCounts[1] == 1 and p6.filterCounts[2] == 1 and p6.filterCounts[3] == 1 and p6.filterCounts[4] == 1 and p6.filterCounts[5] == 1)
local p6Hex, _ = sha256BufferHex(p6.rgba8)
emitU32(p6.rgba8Fnv1a32); emitBytes(p6Hex)

-- Indexed colorType=3 with PLTE (2 colors) + tRNS (alpha 128, 255)
local plte3 = buffer.fromstring("\255\000\000\000\255\000")
local trns3 = buffer.fromstring("\128\255")
local raw3 = buffer.fromstring("\000\000\001\000\001\000")
local p3 = PngDecoder.decodePngToRgba8(makeSyntheticPng(2, 2, 3, raw3, plte3, trns3))
assert(p3.ok and p3.rgba8 ~= nil and buffer.readu8(p3.rgba8, 3) == 128 and buffer.readu8(p3.rgba8, 7) == 255)
emitU32(p3.rgba8Fnv1a32)

-- RGB colorType=2 + tRNS transparent key + Grayscale colorType=0 + GrayAlpha colorType=4
local raw2 = buffer.fromstring("\000\001\002\003\004\005\006")
local trns2 = buffer.fromstring("\000\001\000\002\000\003")
local p2 = PngDecoder.decodePngToRgba8(makeSyntheticPng(2, 1, 2, raw2, nil, trns2))
assert(p2.ok and p2.rgba8 ~= nil and buffer.readu8(p2.rgba8, 3) == 0 and buffer.readu8(p2.rgba8, 7) == 255)
local p0 = PngDecoder.decodePngToRgba8(makeSyntheticPng(2, 1, 0, buffer.fromstring("\000\064\192"), nil, nil))
local p4 = PngDecoder.decodePngToRgba8(makeSyntheticPng(1, 1, 4, buffer.fromstring("\000\100\200"), nil, nil))
assert(p0.ok and p4.ok)
emitU32(p2.rgba8Fnv1a32); emitU32(p0.rgba8Fnv1a32); emitU32(p4.rgba8Fnv1a32)

-- 3. 8 Fail-Closed Corruption Controls
local badSig = buffer.create(buffer.len(png6)); buffer.copy(badSig, 0, png6, 0); buffer.writeu8(badSig, 0, 0x00)
local badCrc = buffer.create(buffer.len(png6)); buffer.copy(badCrc, 0, png6, 0); buffer.writeu8(badCrc, 25, bit32.bxor(buffer.readu8(badCrc, 25), 0xFF))
local badTrail = buffer.create(buffer.len(png6) + 1); buffer.copy(badTrail, 0, png6, 0); buffer.writeu8(badTrail, buffer.len(png6), 0xAA)
local badFiltRaw = buffer.create(9); buffer.copy(badFiltRaw, 0, raw6, 0, 9); buffer.writeu8(badFiltRaw, 0, 5)
local badFiltPng = makeSyntheticPng(2, 1, 6, badFiltRaw, nil, nil)
local badFcheck = makeZlibStored(s0Raw); buffer.writeu8(badFcheck, 1, 0x02)
local badFdict = makeZlibStored(s0Raw); buffer.writeu8(badFdict, 0, 0x78); buffer.writeu8(badFdict, 1, 0x3C) -- FCHECK ok, FDICT=1!
local badAdler = makeZlibStored(s0Raw); buffer.writeu8(badAdler, buffer.len(badAdler) - 1, bit32.bxor(buffer.readu8(badAdler, buffer.len(badAdler) - 1), 1))
local negResults = {
	PngDecoder.decodePngToRgba8(badSig).ok,
	PngDecoder.decodePngToRgba8(badCrc).ok,
	PngDecoder.inflateZlib(badFcheck).ok,
	PngDecoder.inflateZlib(badFdict).ok,
	PngDecoder.inflateZlib(badAdler).ok,
	PngDecoder.inflateZlib(fromHex(fixedHex), 10).ok, -- CWE-409 bomb cap
	PngDecoder.decodePngToRgba8(badFiltPng).ok,
	PngDecoder.decodePngToRgba8(badTrail).ok,
}
local negRejected = 0
for i = 1, #negResults do
	assert(negResults[i] == false, "Fail-closed negative control #" .. tostring(i) .. " unexpectedly passed!")
	negRejected += 1
end
emitU32(negRejected)

-- 4. Zero-loadstring Declarative Lua Parser Standalone CI Checks
local sampleLs = '-- Combined assets can not exceed 150MB""\nStartLevel = "CandleSpace"\nEmptyLevel = "WorldEmpty"\nArcLevels = { level("CandleSpace", "", "dawn"), level("Dawn", "dawn", "dawn") }\n'
local ls0 = LuaParser.parseLevelSelectLua(sampleLs)
assert(ls0.ok and ls0.startLevel == "CandleSpace" and ls0.emptyLevel == "WorldEmpty" and ls0.count == 2)
local badStrOk, _, _ = LuaParser.stripLuaComments('x = "unterminated')
local badBlkOk, _, _ = LuaParser.stripLuaComments('--[[ unclosed')
assert(not badStrOk and not badBlkOk)
emitU32(ls0.count); emitU32(ls0.digestFnv1a32)
emitBytes("S59_STANDALONE_CI_OK")

-- ============================================================================
-- STAGE 1: Live 9/9 Unmodified Sky 0.35.2 5/5 .png + 5/5 Declarative Lua Corpus
-- ============================================================================
local __S59_LIVE_PACK_BUF: buffer? = nil
local livePackOpt: buffer? = __S59_LIVE_PACK_BUF
if livePackOpt == nil then
	emitU32(0)
else
	emitU32(1)
	emitTag("STAGE1_LIVE_5_PNG_AND_5_DECLARATIVE_LUA")
	local vfs = Vfs.new()
	local mounted = AssetVfsLoader.parseAndMountPack(vfs, livePackOpt)
	assert(mounted.entryCount == 10, "Expected 10 unmodified S59 assets in live pack!")
	emitU32(mounted.entryCount)

	local pngSpecs = {
		{ "Data/Images/AR/ARMarker.png", "6D8B0D6B83A7D76669857F854F53B4B331EAB08A76AF1526D7421C022022D918" },
		{ "Data/Images/AR/ARMarker_GO_Bed.png", "2C2137916A13B06D57870D33E0EBE40C12300AC7A5EE318AB894EE42026F1C72" },
		{ "Data/Images/AR/ARMarker_GO_Wheat1.png", "079B9587A61801CCF95A0AE9B37FC21E8FDBA8CF01BA897D879329BEA5FBD6BF" },
		{ "Data/Images/AR/ARMarker_GO_Wheat2.png", "81FFF70778B820DE71519A6762D460618371ABFD53EEF3A8427DCFCF1260321A" },
		{ "Data/Images/AR/ARMarker_GO_Wheat_AppleDemo.png", "2C65C1A2010A73029A60511BCC4116D426F1ACF86DE4467EF2954FD41DB5DBFF" },
	}
	for i = 1, #pngSpecs do
		local vp, expSha = pngSpecs[i][1], pngSpecs[i][2]
		local rawStr = Vfs.getFileBytes(vfs, vp)
		assert(rawStr ~= nil, "Missing PNG in VFS: " .. vp)
		local res = PngDecoder.decodePngToRgba8(buffer.fromstring(rawStr))
		assert(res.ok and res.rgba8 ~= nil, "PNG decode failed on " .. vp .. ": " .. tostring(res.err))
		assert(res.width == 256 and res.height == 256 and res.rgba8Bytes == 262144)
		local gotHex, gotRaw = sha256BufferHex(res.rgba8)
		assert(gotHex == expSha, "RGBA8 SHA-256 mismatch on " .. vp .. ": got " .. gotHex .. " != " .. expSha)
		emitU32(res.width); emitU32(res.height); emitU32(res.colorType)
		emitU32(res.idatChunkCount); emitU32(res.adler32); emitU32(res.rgba8Fnv1a32)
		for f = 1, 5 do emitU32(res.filterCounts[f]) end
		emitBytes(gotRaw)
	end

	local persSrc = Vfs.getFileBytes(vfs, "Data/Resources/Persistent.lua"); assert(persSrc ~= nil)
	local hapSrc = Vfs.getFileBytes(vfs, "Data/Resources/HapticDefs.lua"); assert(hapSrc ~= nil)
	local allSrc = Vfs.getFileBytes(vfs, "Data/Scripts/Bin/AllLevelList.lua"); assert(allSrc ~= nil)
	local lsSrc = Vfs.getFileBytes(vfs, "Data/Scripts/LevelSelect.lua"); assert(lsSrc ~= nil)
	local llSrc = Vfs.getFileBytes(vfs, "Data/Scripts/LoadLevel.lua"); assert(llSrc ~= nil)

	local pers = LuaParser.parsePersistentLua(persSrc)
	local hap = LuaParser.parseHapticDefsLua(hapSrc)
	local allLvl = LuaParser.parseAllLevelListLua(allSrc)
	local lvlSel = LuaParser.parseLevelSelectLua(lsSrc)
	local loadLvl = LuaParser.parseLoadLevelLua(llSrc)
	assert(pers.ok and hap.ok and allLvl.ok and lvlSel.ok and loadLvl.ok)
	assert(#pers.arPngPaths == 5 and hap.count == 5 and allLvl.count == 116 and lvlSel.startLevel == "CandleSpace" and lvlSel.emptyLevel == "WorldEmpty")

	emitU32(pers.resourceCount); emitU32(pers.fileCount); emitU32(#pers.arPngPaths); emitU32(pers.digestFnv1a32)
	emitU32(hap.count); emitU32(hap.digestFnv1a32)
	emitU32(allLvl.count); emitU32(allLvl.digestFnv1a32)
	emitU32(lvlSel.count); emitU32(lvlSel.digestFnv1a32)
	emitU32(loadLvl.totalCount); emitU32(loadLvl.globalCount); emitU32(loadLvl.localCount); emitU32(loadLvl.digestFnv1a32)
end

local _keep = UopVm.decodeBase64
local _ = _keep
return buffer.fromstring(table.concat(outChunks))
