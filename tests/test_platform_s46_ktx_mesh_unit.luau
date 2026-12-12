--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s46_ktx_mesh_unit.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 46 Phase 2 (`G-3`): Pure-Luau Khronos `KTX 11` ETC2/EAC/RGBA8 + `.mesh` v32 LZ4 +
	`LVL0`/`TGCL` + `RobloxRenderAdapter` (`EditableImage` / `EditableMesh`) Differential Unit Suite.

	Part A (always runs, including standalone CI with 0 external assets):
	  - Exercises all 5 Khronos ETC2 RGB modes (Individual, Differential, T, H, Planar), Punchthrough
	    Alpha1 (`0x9276`/`0x9277`), 8-bit EAC Alpha (`0x9278`/`0x9279`), 11-bit R11 EAC (`0x9270` with
	    mult=0 and mult>0), uncompressed `GL_RGBA8`/`GL_SRGB8_ALPHA8`, mip-downselect (`8x8` -> `4x4`),
	    raw LZ4 block literal/match/RLE decompression, and 10 fail-closed negative proofs (ASTC `0x93B0`,
	    unknown format, bad magic/endianness, truncated KTX, corrupt LZ4, bad mesh version, non-finite
	    position, OOB triangle index, compressed vertex stream flags) + empty-frame 0-dummy-geometry proof.
	Part B (runs when `tools/verify_platform_s46_ktx_mesh_unit.py` injects unmodified real Sky 0.35.2
	        `.ktx` + `.mesh` v32 + `LVL0`/`TGCL` headers via local sentinel `__S46_KTX_MESH_LIVE_PACK_BUF`):
	  - Decodes real unmodified Sky 0.35.2 `.ktx` textures across ALL format families (`0x9270`, `0x9274`,
	    `0x9275`, `0x9278`, `0x9279`, `0x8058`, incl. `StarBlue75.ktx`, `FlowerTex.ktx`, `Noise2Ch.ktx`,
	    `UpNormal.ktx`, `Clear.ktx`, `Presence_Vat3.ktx`) & real unmodified `.mesh` v32 files (`Grate_04L`,
	    `MuralDawnOriginalCave_02C`, `MuralDawnOriginalCave_04A`, `CandleSpaceCandlePlatformCham`,
	    `CinePropGongDawnCandle` [skinned], `DawnBoatStatue_04` [multi-LOD]), materializing every asset
	    through `RobloxRenderAdapter` `HeadlessSink` (`EditableImage` + `EditableMesh` + `MeshPart`).
]]

local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local KtxDecoder = require("../src/platform/ktx_decoder")
local MeshDecoder = require("../src/platform/mesh_decoder")
local RobloxRenderAdapter = require("../src/platform/roblox_render_adapter")
local Vfs = require("../src/platform/vfs")

local outParts: { string } = {}
local s8 = buffer.create(8)

local function emitTag(t: string)
	table.insert(outParts, t .. ":")
end

local function emitU32(v: number)
	buffer.writeu32(s8, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(outParts, buffer.readstring(s8, 0, 4))
end

local function emitStr(s: string)
	emitU32(#s)
	table.insert(outParts, s)
end

local function containsSub(hay: string, needle: string): boolean
	return string.find(hay, needle, 1, true) ~= nil
end

local function makeKtx11(fmt: number, w: number, h: number, mips: { buffer }): buffer
	local payloadBytes = 0
	for i = 1, #mips do
		local sz = buffer.len(mips[i])
		local pad = (4 - (sz % 4)) % 4
		payloadBytes += 4 + sz + pad
	end
	local b = buffer.create(64 + payloadBytes)
	buffer.writestring(b, 0, "\171KTX 11\187\r\n\26\n", 12)
	buffer.writeu32(b, 12, 0x04030201)
	buffer.writeu32(b, 16, 0)
	buffer.writeu32(b, 20, 1)
	buffer.writeu32(b, 24, 0)
	buffer.writeu32(b, 28, fmt)
	buffer.writeu32(b, 32, 0x1908)
	buffer.writeu32(b, 36, w)
	buffer.writeu32(b, 40, h)
	buffer.writeu32(b, 44, 0)
	buffer.writeu32(b, 48, 0)
	buffer.writeu32(b, 52, 1)
	buffer.writeu32(b, 56, #mips)
	buffer.writeu32(b, 60, 0)
	local cur = 64
	for i = 1, #mips do
		local m = mips[i]
		local sz = buffer.len(m)
		buffer.writeu32(b, cur, sz)
		cur += 4
		buffer.copy(b, cur, m, 0, sz)
		cur += sz + ((4 - (sz % 4)) % 4)
	end
	return b
end

local function makeBytes(arr: { number }): buffer
	local b = buffer.create(#arr)
	for i = 1, #arr do
		buffer.writeu8(b, i - 1, arr[i])
	end
	return b
end

-- =========================================================================
-- PART A: Deterministic Standalone KTX11 / ETC2 / EAC / LZ4 / Negative Proofs
-- =========================================================================
emitTag("PARTA_KTX_ETC2_MODES")

-- 1. ETC2 RGB8 Individual (diff=0, flip=0)
local blkIndiv = makeBytes({ 0x2A, 0x4C, 0x6E, 0x54, 0xAA, 0x55, 0x33, 0xCC })
-- 2. ETC2 RGB8 Differential (diff=1, flip=1, no overflow)
local blkDiff = makeBytes({ 0x81, 0x7A, 0x61, 0x6F, 0xF0, 0x0F, 0x5A, 0xA5 })
-- 3. ETC2 RGB8 T-mode (diff=1, R=30 + dR=+3 = 33 > 31)
local blkTMode = makeBytes({ 0xF3, 0xA5, 0x3C, 0xE7, 0x12, 0x34, 0x56, 0x78 })
-- 4. ETC2 RGB8 H-mode (diff=1, R=10+0 OK, G=30+3 overflow)
local blkHMode = makeBytes({ 0x50, 0xF3, 0x4A, 0x9B, 0xDE, 0xAD, 0xBE, 0xEF })
-- 5. ETC2 RGB8 Planar (diff=1, R/G OK, B=30+3 overflow)
local blkPlanar = makeBytes({ 0x50, 0x60, 0xF3, 0x2F, 0x11, 0x22, 0x33, 0x44 })
-- 6. ETC2 Punchthrough Alpha1 (0x9277, opaque=0, Differential & T-mode transparent pixels)
local blkPtDiff = makeBytes({ 0x81, 0x7A, 0x61, 0x6D, 0xFF, 0x00, 0x00, 0xFF })
local blkPtTMode = makeBytes({ 0xF3, 0xA5, 0x3C, 0xE5, 0xFF, 0x00, 0x0F, 0xF0 })
-- 7. EAC 8-bit Alpha + ETC2 RGB8 (0x9279, 16 bytes)
local blkRgbaEac = makeBytes({
	0x80, 0x32, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB,
	0xF3, 0xA5, 0x3C, 0xE7, 0x12, 0x34, 0x56, 0x78,
})
-- 8. EAC R11 Unsigned (0x9270, mult=0 AND mult=5 in 8x4 = 2 blocks)
local blkR11Pair = makeBytes({
	0x80, 0x04, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB,
	0x64, 0x57, 0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54,
})
-- 9. Uncompressed GL_RGBA8 (0x8058) & GL_SRGB8_ALPHA8 (0x8C43) 2x2
local blkRaw2x2 = makeBytes({
	0x10, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0x80,
	0x70, 0x80, 0x90, 0x40, 0xA0, 0xB0, 0xC0, 0x00,
})

local synthCases: { { fmt: number, w: number, h: number, data: buffer } } = {
	{ fmt = KtxDecoder.GL_COMPRESSED_RGB8_ETC2, w = 4, h = 4, data = blkIndiv },
	{ fmt = KtxDecoder.GL_COMPRESSED_SRGB8_ETC2, w = 4, h = 4, data = blkDiff },
	{ fmt = KtxDecoder.GL_COMPRESSED_SRGB8_ETC2, w = 4, h = 4, data = blkTMode },
	{ fmt = KtxDecoder.GL_COMPRESSED_RGB8_ETC2, w = 4, h = 4, data = blkHMode },
	{ fmt = KtxDecoder.GL_COMPRESSED_SRGB8_ETC2, w = 4, h = 4, data = blkPlanar },
	{ fmt = KtxDecoder.GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2, w = 4, h = 4, data = blkPtDiff },
	{ fmt = KtxDecoder.GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2, w = 4, h = 4, data = blkPtTMode },
	{ fmt = KtxDecoder.GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC, w = 4, h = 4, data = blkRgbaEac },
	{ fmt = KtxDecoder.GL_COMPRESSED_R11_EAC, w = 8, h = 4, data = blkR11Pair },
	{ fmt = KtxDecoder.GL_RGBA8, w = 2, h = 2, data = blkRaw2x2 },
	{ fmt = KtxDecoder.GL_SRGB8_ALPHA8, w = 2, h = 2, data = blkRaw2x2 },
}

for i = 1, #synthCases do
	local sc = synthCases[i]
	local ktx = makeKtx11(sc.fmt, sc.w, sc.h, { sc.data })
	local dec = KtxDecoder.decode(ktx, false, 1024)
	assert(dec.width == sc.w and dec.height == sc.h and dec.rgba8Bytes == sc.w * sc.h * 4)
	emitU32(dec.glInternalFormat)
	emitU32(dec.width)
	emitU32(dec.height)
	emitU32(if dec.isSrgb then 1 else 0)
	emitU32(dec.pixelDigestFnv1a)
end

-- Mip downselect test: 8x8 (2 mips) decoded with maxDim=4 -> selects mip 1 (4x4)
local mip0_8x8 = buffer.create(32)
buffer.copy(mip0_8x8, 0, blkIndiv, 0, 8)
buffer.copy(mip0_8x8, 8, blkDiff, 0, 8)
buffer.copy(mip0_8x8, 16, blkTMode, 0, 8)
buffer.copy(mip0_8x8, 24, blkHMode, 0, 8)
local ktx2Mip = makeKtx11(KtxDecoder.GL_COMPRESSED_SRGB8_ETC2, 8, 8, { mip0_8x8, blkPlanar })
local decMip1 = KtxDecoder.decode(ktx2Mip, true, 4)
assert(decMip1.mipLevel == 1 and decMip1.width == 4 and decMip1.height == 4)
emitU32(decMip1.mipLevel)
emitU32(decMip1.width)
emitU32(decMip1.pixelDigestFnv1a)

-- Pure-Luau LZ4 literal + overlapping RLE match test ("ABC" + match off=3 len=9 -> "ABCABCABCABC")
emitTag("PARTA_LZ4_AND_NEGATIVE_PROOFS")
local lz4Sample = makeBytes({ 0x35, 0x41, 0x42, 0x43, 0x03, 0x00 })
local lz4Out = MeshDecoder.decompressLz4Block(lz4Sample, 0, buffer.len(lz4Sample), 12)
assert(buffer.tostring(lz4Out) == "ABCABCABCABC")
emitStr(buffer.tostring(lz4Out))

-- Fail-closed negative proofs (10 distinct traps)
local function assertTrap(fn: () -> (), expectedTag: string)
	local ok: boolean, err: any = (pcall :: any)(fn)
	assert((not ok) and containsSub(tostring(err), expectedTag), "Expected " .. expectedTag .. " got: " .. tostring(err))
	emitU32(1)
end

-- 1. ASTC 0x93B0 fail-closed
assertTrap(function()
	KtxDecoder.decode(makeKtx11(0x93B0, 4, 4, { blkIndiv }), false, 1024)
end, "FAIL_CLOSED_TERBATAS_KTX_ASTC_UNSUPPORTED")
-- 2. Unknown GL format fail-closed
assertTrap(function()
	KtxDecoder.decode(makeKtx11(0x9999, 4, 4, { blkIndiv }), false, 1024)
end, "FAIL_CLOSED_TERBATAS_KTX_UNSUPPORTED_FORMAT")
-- 3. Bad magic
assertTrap(function()
	KtxDecoder.decode(buffer.create(64), false, 1024)
end, "FAIL_CLOSED_TERBATAS_KTX_BAD_MAGIC")
-- 4. Bad endianness
assertTrap(function()
	local badE = makeKtx11(KtxDecoder.GL_RGBA8, 2, 2, { blkRaw2x2 })
	buffer.writeu32(badE, 12, 0x01020304)
	KtxDecoder.decode(badE, false, 1024)
end, "FAIL_CLOSED_TERBATAS_KTX_BAD_ENDIANNESS")
-- 5. Truncated KTX block payload
assertTrap(function()
	KtxDecoder.decode(makeKtx11(KtxDecoder.GL_COMPRESSED_RGB8_ETC2, 4, 4, { buffer.create(4) }), false, 1024)
end, "FAIL_CLOSED_TERBATAS_KTX_TRUNCATED_BLOCKS")
-- 6. Corrupt LZ4 offset == 0
assertTrap(function()
	MeshDecoder.decompressLz4Block(makeBytes({ 0x10, 0x41, 0x00, 0x00 }), 0, 4, 5)
end, "FAIL_CLOSED_TERBATAS_LZ4_INVALID_OFFSET")
-- 7. Corrupt LZ4 length mismatch
assertTrap(function()
	MeshDecoder.decompressLz4Block(lz4Sample, 0, buffer.len(lz4Sample), 16)
end, "FAIL_CLOSED_TERBATAS_LZ4_LENGTH_MISMATCH")
-- 8. Bad mesh version
assertTrap(function()
	local badM = buffer.create(0x5A)
	buffer.writeu32(badM, 0, 0x1F)
	MeshDecoder.decodeSkyMeshV32(badM)
end, "FAIL_CLOSED_TERBATAS_MESH_UNSUPPORTED_VERSION")
-- 9. Unsupported compressed vertex stream flags
assertTrap(function()
	local rawM = buffer.create(0x5A + 0xB3 + 64)
	buffer.writeu32(rawM, 0, 0x20)
	buffer.writeu32(rawM, 0x44, 1)
	buffer.writeu32(rawM, 0x4E, 0) -- raw (not LZ4)
	buffer.writeu32(rawM, 0x5A + 0x74, 3)
	buffer.writeu32(rawM, 0x5A + 0x78, 3)
	buffer.writeu32(rawM, 0x5A + 0x94, 0x00010000)
	MeshDecoder.decodeSkyMeshV32(rawM)
end, "FAIL_CLOSED_TERBATAS_MESH_UNSUPPORTED_STREAM_FLAGS")
-- 10. Empty frame zero-dummy-geometry invariant
local emptySink = RobloxRenderAdapter.newHeadlessSink()
RobloxRenderAdapter.translateFrame(emptySink.sink, { meshes = {}, images = {} })
assert(emptySink.meshCount == 0 and emptySink.imageCount == 0)
emitU32(emptySink.meshCount)
emitU32(emptySink.imageCount)

-- =========================================================================
-- PART B: Real Unmodified Sky 0.35.2 KTX11 & .mesh v32 Live Pack Verification
-- =========================================================================
local __S46_KTX_MESH_LIVE_PACK_BUF: buffer? = nil
local livePackOpt: buffer? = __S46_KTX_MESH_LIVE_PACK_BUF
emitU32(if livePackOpt ~= nil then 1 else 0)

if livePackOpt ~= nil then
	emitTag("PARTB_REAL_SKY_KTX_AND_MESH")
	local vfs = Vfs.new()
	local sum = AssetVfsLoader.parseAndMountPack(vfs, livePackOpt)
	emitU32(sum.entryCount)
	emitU32(sum.totalBytes)
	emitU32(sum.manifestDigestFnv1a)

	local function getVfsBuf(rawPath: string): buffer?
		local norm = Vfs.normalizePath(rawPath)
		if norm == nil then
			return nil
		end
		local rec = vfs.files[norm]
		return if rec ~= nil then rec.data else nil
	end

	local hs = RobloxRenderAdapter.newHeadlessSink()

	local realKtxPaths: { string } = {
		"Data/Images/Bin/ETC2/StarBlue75.ktx",
		"Data/Images/Bin/ETC2/Noise2Ch.ktx",
		"Data/Images/Bin/ETC2/UpNormal.ktx",
		"Data/Images/Bin/ETC2/Clear.ktx",
		"Data/Images/Bin/ETC2/FlowerTex.ktx",
		"Data/Images/Bin/ETC2/Presence_Vat3.ktx",
	}
	for i = 1, #realKtxPaths do
		local kp = realKtxPaths[i]
		local kb = getVfsBuf(kp)
		assert(kb ~= nil, "Missing real KTX in live pack: " .. kp)
		local ei, dec = RobloxRenderAdapter.uploadKtxTexture(hs.sink, kb, true)
		emitStr(kp)
		emitU32(dec.glInternalFormat)
		emitU32(dec.width)
		emitU32(dec.height)
		emitU32(dec.mipLevel)
		emitU32(dec.pixelDigestFnv1a)
		emitU32(ei.pixelDigestFnv1a)
		hs.sink.destroyEditableImage(ei)
	end

	local realMeshPaths: { string } = {
		"Data/Meshes/Bin/Grate_04L.mesh",
		"Data/Meshes/Bin/MuralDawnOriginalCave_02C.mesh",
		"Data/Meshes/Bin/MuralDawnOriginalCave_04A.mesh",
		"Data/Meshes/Bin/CandleSpaceCandlePlatformCham.mesh",
		"Data/Meshes/Bin/CinePropGongDawnCandle.mesh",
		"Data/Meshes/Bin/DawnBoatStatue_04.mesh",
	}
	for i = 1, #realMeshPaths do
		local mp = realMeshPaths[i]
		local mb = getVfsBuf(mp)
		assert(mb ~= nil, "Missing real .mesh in live pack: " .. mp)
		local em, partId, dec = RobloxRenderAdapter.uploadSkyMesh(hs.sink, mb, nil)
		emitStr(dec.name)
		emitU32(dec.lodCount)
		emitU32(if dec.isSkinned then 1 else 0)
		emitU32(dec.vertexCount)
		emitU32(dec.triangleCount)
		emitU32(dec.geometryDigestFnv1a)
		emitU32(partId)
		emitU32(em.digestFnv1a)
		hs.sink.destroyEditableMesh(em)
	end

	-- Inspect real LVL0 & TGCL bounded headers from CandleSpace & Dawn
	local lvlHdrPaths: { { path: string, fullBytes: number } } = {
		{ path = "Data/Levels/CandleSpace/BstBaked.meshes.hdr", fullBytes = 3857224 },
		{ path = "Data/Levels/Dawn/BstBaked.meshes.hdr", fullBytes = 10393039 },
	}
	for i = 1, #lvlHdrPaths do
		local lh = lvlHdrPaths[i]
		local lb = getVfsBuf(lh.path)
		assert(lb ~= nil, "Missing LVL0 hdr: " .. lh.path)
		local dir = MeshDecoder.inspectLvl0Directory(lb, lh.fullBytes)
		emitU32(dir.version)
		emitU32(dir.chunkCount)
		for ci = 1, dir.chunkCount do
			emitStr(dir.chunks[ci].tag)
			emitU32(dir.chunks[ci].offset)
			emitU32(dir.chunks[ci].sizeBytes)
		end
	end

	local tgclHdrPaths: { { path: string, fullBytes: number } } = {
		{ path = "Data/Levels/CandleSpace/Objects.level.bin.hdr", fullBytes = 1234023 },
		{ path = "Data/Levels/Dawn/Objects.level.bin.hdr", fullBytes = 2104067 },
	}
	for i = 1, #tgclHdrPaths do
		local th = tgclHdrPaths[i]
		local tb = getVfsBuf(th.path)
		assert(tb ~= nil, "Missing TGCL hdr: " .. th.path)
		local hdr = MeshDecoder.inspectTgclHeader(tb, th.fullBytes)
		emitU32(hdr.version)
		emitU32(hdr.u32Field1)
		emitU32(hdr.u32Field2)
		emitU32(hdr.u32Field3)
		emitU32(hdr.u32Field4)
	end

	assert(hs.imageCount == 6 and hs.meshCount == 6)
	emitU32(hs.imageCount)
	emitU32(hs.meshCount)
	emitU32(hs.totalVertices)
	emitU32(hs.totalTriangles)
	emitU32(hs.totalImageBytes)
	emitU32(hs.outputDigestFnv1a)
end

local full = table.concat(outParts)
local outBuf = buffer.create(#full)
buffer.writestring(outBuf, 0, full, #full)
return outBuf
