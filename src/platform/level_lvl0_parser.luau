--!strict
--!native
--!optimize 2

--[[
	src/platform/level_lvl0_parser.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Deterministic pure-Luau parser for unmodified *Sky* `0.35.2` `LVL0` (`BstBaked.meshes`,
	versions `0x33`/`0x3C`/`0x3D`), matching `libBootloader.so` `0x018C7460` / `0x018C93F4` /
	`0x02AB85F8` (`meshopt_decodeVertexBuffer` v0) / `0x02979074` (`LZ4_decompress_safe`):
	  - `136 B` header: `magic=0x304C564C` ("LVL0"), `version`, `chunkCount=3`, `3 x 12 B`
	    `[tag4, offset, size]` directory (`GEO0`, `LOD0`, `METR`), world AABB `6 x f32` @ `+0x70`.
	  - `GEO0`: `5 x u32` `[indexBytes, vertexCount, opaqueDraws, alphaDraws, auxCount]`, followed
	    by `u32 compVbBytes` + `meshopt` v0 (`0xA0`) `36 B/vert` vertex buffer (`+0x00 f32x3 pos`,
	    `+0x0C snorm8x4 normal`, `+0x10..+0x23` packed attributes), `indexBytes` of **`uint8`**
	    meshlet-local triangle indices (`globalVert = draw.vertexBase + idx_u8`), `56 B` draw
	    cluster records (`indexOffset`, `vertexBase`, `auxOffset`, `packed=[indexCount:16,
	    vertCount:8, auxCount:8]`, AABB, sphereError), `auxCount * 8 B`, and optional v61 groups.
	  - **Auto-Partitioning:** Groups consecutive whole draw clusters strictly along whole-triangle
	    boundaries into Roblox `EditableMesh`-compliant chunks (`<= 60,000` vertices AND
	    `<= 20,000` triangles per chunk) with compact `0..k-1` local vertex re-indexing.
	  - `LOD0`: Unbounded raw LZ4 block decompression with strict cap + entry header parser.
	  - `METR`: `64 B` (`16 x u32`) baked metrics block.

	Permanent Scenario B Lock:
	  - ZERO fabricated/dummy geometry, ZERO Roblox globals, ZERO `task.*`, ZERO host `math.*`.
]]

local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")

export type Lvl0DrawCluster = {
	indexOffset: number,
	vertexBase: number,
	auxOffset: number,
	indexCount: number,
	vertCount: number,
	auxCount: number,
	isAlpha: boolean,
	aabbMinX: number,
	aabbMinY: number,
	aabbMinZ: number,
	aabbMaxX: number,
	aabbMaxY: number,
	aabbMaxZ: number,
}

export type Lvl0MeshChunk = {
	chunkIndex: number,
	isAlpha: boolean,
	drawStart: number,
	drawCount: number,
	vertexCount: number,
	indexCount: number,
	triangleCount: number,
	positionsBuffer: buffer, -- vertexCount * 12 B (f32 x,y,z)
	normalsBuffer: buffer, -- vertexCount * 12 B (f32 nx,ny,nz)
	uvsBuffer: buffer, -- vertexCount * 8 B (f32 u,v)
	indicesBuffer: buffer, -- indexCount * 2 B (u16 local indices)
	digestFnv1a: number,
}

export type Lvl0Lod0Summary = {
	compressedBytes: number,
	uncompressedBytes: number,
	entryCount: number,
	firstEntryName: string,
	digestFnv1a: number,
}

export type DecodedLvl0Level = {
	magic: string,
	version: number,
	chunkCount: number,
	worldMinX: number,
	worldMinY: number,
	worldMinZ: number,
	worldMaxX: number,
	worldMaxY: number,
	worldMaxZ: number,
	geoVertexCount: number,
	geoIndexBytes: number,
	geoTriangleCount: number,
	opaqueDrawCount: number,
	alphaDrawCount: number,
	auxCount: number,
	vertexBufferDigestFnv1a: number,
	draws: { Lvl0DrawCluster },
	chunks: { Lvl0MeshChunk },
	lod0: Lvl0Lod0Summary?,
	metrWords: { number },
	digestFnv1a: number,
}

export type Lvl0ParseOptions = {
	maxVerticesPerChunk: number?,
	maxTrianglesPerChunk: number?,
	decodeLod0: boolean?,
	maxLod0Bytes: number?,
}

local LVL0_MAGIC_LE = 0x304C564C -- "LVL0"
local LVL0_HEADER_BYTES = 136
local GEO0_VERTEX_STRIDE = 36
local GEO0_DRAW_STRIDE = 56
local MAX_EDITABLE_MESH_VERTICES = 60000
local MAX_EDITABLE_MESH_TRIANGLES = 20000
local DEFAULT_MAX_LOD0_BYTES = 32 * 1024 * 1024
local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193

local LevelLvl0Parser = {}
LevelLvl0Parser.LVL0_MAGIC_LE = LVL0_MAGIC_LE
LevelLvl0Parser.GEO0_VERTEX_STRIDE = GEO0_VERTEX_STRIDE
LevelLvl0Parser.MAX_EDITABLE_MESH_VERTICES = MAX_EDITABLE_MESH_VERTICES
LevelLvl0Parser.MAX_EDITABLE_MESH_TRIANGLES = MAX_EDITABLE_MESH_TRIANGLES

local function fnvByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
end

local function fnvU32(h: number, v: number): number
	local c = fnvByte(h, v)
	c = fnvByte(c, bit32.rshift(v, 8))
	c = fnvByte(c, bit32.rshift(v, 16))
	return fnvByte(c, bit32.rshift(v, 24))
end

local function fnvBuf(h: number, b: buffer, len: number): number
	local cur = h
	for i = 0, len - 1 do
		cur = fnvByte(cur, buffer.readu8(b, i))
	end
	return cur
end

local function isFiniteF32Bits(bits: number): boolean
	return bit32.band(bits, 0x7F800000) ~= 0x7F800000
end

local function readFiniteF32(b: buffer, off: number, label: string): number
	local bits = buffer.readu32(b, off)
	if not isFiniteF32Bits(bits) then
		error(string.format("FAIL_CLOSED_LVL0_NONFINITE_FLOAT_%s: off=0x%X bits=0x%08X", label, off, bits))
	end
	return Float754.f32FromBits(bits)
end

local function snorm8ToF32(b: number): number
	local s = if b >= 128 then b - 256 else b
	if s <= -127 then
		return -1.0
	end
	return s / 127.0
end

local function unorm16ToF32(u: number): number
	return u / 65535.0
end

-- Exact Arseny Kapoulkine meshoptimizer v0 (`0xA0`) vertex buffer decoder,
-- bit-verified (0-byte SHA-256 diff) against `libBootloader.so` `0x02AB85F8` on CandleSpace & Dawn.
function LevelLvl0Parser.decodeMeshoptVertexBufferV0(
	src: buffer,
	srcOff: number,
	srcLen: number,
	vertexCount: number,
	vertexSize: number
): buffer
	if vertexSize <= 0 or vertexSize > 256 or bit32.band(vertexSize, 3) ~= 0 then
		error(string.format("FAIL_CLOSED_LVL0_MESHOPT_BAD_STRIDE: %d", vertexSize))
	end
	if vertexCount == 0 then
		return buffer.create(0)
	end
	local tailSize = if vertexSize >= 32 then vertexSize else 32
	if srcLen < 1 + tailSize or srcOff < 0 or srcOff + srcLen > buffer.len(src) then
		error(string.format("FAIL_CLOSED_LVL0_MESHOPT_TRUNCATED: len=%d", srcLen))
	end
	local hdr = buffer.readu8(src, srcOff)
	if hdr ~= 0xA0 then
		error(string.format("FAIL_CLOSED_LVL0_MESHOPT_BAD_HEADER: 0x%02X", hdr))
	end

	local blockSize = bit32.band(8192 // vertexSize, 0xFFFFFFF0)
	if blockSize > 256 then
		blockSize = 256
	end
	if blockSize < 16 then
		blockSize = 16
	end

	local dataEnd = srcOff + srcLen - tailSize
	local tailStart = srcOff + srcLen - vertexSize
	local lastVertex = buffer.create(vertexSize)
	buffer.copy(lastVertex, 0, src, tailStart, vertexSize)

	local out = buffer.create(vertexCount * vertexSize)
	local pos = srcOff + 1
	local vOff = 0

	while vOff < vertexCount do
		local rem = vertexCount - vOff
		local cnt = if rem < blockSize then rem else blockSize
		local cntAligned = bit32.band(cnt + 15, 0xFFFFFFF0)
		local nGroups = cntAligned // 16
		local headerBytes = (nGroups + 3) // 4

		for k = 0, vertexSize - 1 do
			if pos + headerBytes > dataEnd then
				error("FAIL_CLOSED_LVL0_MESHOPT_TRUNCATED_BLOCK_HDR")
			end
			local hdrOff = pos
			pos += headerBytes
			local prev = buffer.readu8(lastVertex, k)

			for g = 0, nGroups - 1 do
				local hByte = buffer.readu8(src, hdrOff + bit32.rshift(g, 2))
				local mode = bit32.band(bit32.rshift(hByte, bit32.band(g, 3) * 2), 3)
				local baseVi = vOff + g * 16

				if mode == 0 then
					for j = 0, 15 do
						local vi = baseVi + j
						if vi < vertexCount then
							buffer.writeu8(out, vi * vertexSize + k, prev)
						end
					end
				elseif mode == 1 then
					if pos + 4 > dataEnd then
						error("FAIL_CLOSED_LVL0_MESHOPT_TRUNCATED_2BIT")
					end
					local p0 = buffer.readu8(src, pos)
					local p1 = buffer.readu8(src, pos + 1)
					local p2 = buffer.readu8(src, pos + 2)
					local p3 = buffer.readu8(src, pos + 3)
					pos += 4
					for j = 0, 15 do
						local byteIdx = bit32.rshift(j, 2)
						local pb = if byteIdx == 0 then p0 elseif byteIdx == 1 then p1 elseif byteIdx == 2 then p2 else p3
						local v = bit32.band(bit32.rshift(pb, 6 - bit32.band(j, 3) * 2), 3)
						if v == 3 then
							if pos >= dataEnd then
								error("FAIL_CLOSED_LVL0_MESHOPT_TRUNCATED_2BIT_ESC")
							end
							v = buffer.readu8(src, pos)
							pos += 1
						end
						local delta = bit32.bxor(bit32.rshift(v, 1), if bit32.band(v, 1) ~= 0 then 0xFF else 0)
						prev = bit32.band(prev + delta, 0xFF)
						local vi = baseVi + j
						if vi < vertexCount then
							buffer.writeu8(out, vi * vertexSize + k, prev)
						end
					end
				elseif mode == 2 then
					if pos + 8 > dataEnd then
						error("FAIL_CLOSED_LVL0_MESHOPT_TRUNCATED_4BIT")
					end
					local pBase = pos
					pos += 8
					for j = 0, 15 do
						local pb = buffer.readu8(src, pBase + bit32.rshift(j, 1))
						local v = if bit32.band(j, 1) == 0 then bit32.rshift(pb, 4) else bit32.band(pb, 0xF)
						if v == 15 then
							if pos >= dataEnd then
								error("FAIL_CLOSED_LVL0_MESHOPT_TRUNCATED_4BIT_ESC")
							end
							v = buffer.readu8(src, pos)
							pos += 1
						end
						local delta = bit32.bxor(bit32.rshift(v, 1), if bit32.band(v, 1) ~= 0 then 0xFF else 0)
						prev = bit32.band(prev + delta, 0xFF)
						local vi = baseVi + j
						if vi < vertexCount then
							buffer.writeu8(out, vi * vertexSize + k, prev)
						end
					end
				else
					if pos + 16 > dataEnd then
						error("FAIL_CLOSED_LVL0_MESHOPT_TRUNCATED_8BIT")
					end
					for j = 0, 15 do
						local v = buffer.readu8(src, pos + j)
						local delta = bit32.bxor(bit32.rshift(v, 1), if bit32.band(v, 1) ~= 0 then 0xFF else 0)
						prev = bit32.band(prev + delta, 0xFF)
						local vi = baseVi + j
						if vi < vertexCount then
							buffer.writeu8(out, vi * vertexSize + k, prev)
						end
					end
					pos += 16
				end
			end
			buffer.writeu8(lastVertex, k, buffer.readu8(out, (vOff + cnt - 1) * vertexSize + k))
		end

		vOff += cnt
	end

	if pos ~= dataEnd then
		error(string.format("FAIL_CLOSED_LVL0_MESHOPT_TRAIL_MISMATCH: pos=%d end=%d", pos, dataEnd))
	end
	return out
end

-- Pure-Luau raw LZ4 block decompressor for unbounded `LOD0` streams (dynamic growth + strict cap)
function LevelLvl0Parser.decompressLz4BlockDynamic(
	src: buffer,
	srcOff: number,
	srcLen: number,
	maxOutputBytes: number
): (buffer, number)
	if srcOff < 0 or srcLen < 0 or srcOff + srcLen > buffer.len(src) then
		error("FAIL_CLOSED_LVL0_LZ4_SRC_OOB")
	end
	if srcLen == 0 then
		return buffer.create(0), 0
	end
	local cap = srcLen * 2
	if cap < 4096 then
		cap = 4096
	end
	if cap > maxOutputBytes then
		cap = maxOutputBytes
	end
	local dst = buffer.create(cap)
	local sPos = srcOff
	local sEnd = srcOff + srcLen
	local dPos = 0

	local function ensureCap(need: number)
		if need <= cap then
			return
		end
		if need > maxOutputBytes then
			error(string.format("FAIL_CLOSED_LVL0_LZ4_CAP_EXCEEDED: need=%d max=%d", need, maxOutputBytes))
		end
		local newCap = cap
		while newCap < need do
			newCap *= 2
		end
		if newCap > maxOutputBytes then
			newCap = maxOutputBytes
		end
		local nextBuf = buffer.create(newCap)
		if dPos > 0 then
			buffer.copy(nextBuf, 0, dst, 0, dPos)
		end
		dst = nextBuf
		cap = newCap
	end

	while sPos < sEnd do
		local token = buffer.readu8(src, sPos)
		sPos += 1
		local litLen = bit32.rshift(token, 4)
		if litLen == 15 then
			while true do
				if sPos >= sEnd then
					error("FAIL_CLOSED_LVL0_LZ4_TRUNC_LITLEN")
				end
				local extra = buffer.readu8(src, sPos)
				sPos += 1
				litLen += extra
				if extra ~= 255 then
					break
				end
			end
		end
		if sPos + litLen > sEnd then
			error("FAIL_CLOSED_LVL0_LZ4_TRUNC_LIT")
		end
		ensureCap(dPos + litLen)
		if litLen > 0 then
			buffer.copy(dst, dPos, src, sPos, litLen)
			sPos += litLen
			dPos += litLen
		end
		if sPos >= sEnd then
			break
		end
		if sPos + 2 > sEnd then
			error("FAIL_CLOSED_LVL0_LZ4_TRUNC_OFFSET")
		end
		local matchOff = buffer.readu16(src, sPos)
		sPos += 2
		if matchOff == 0 or matchOff > dPos then
			error(string.format("FAIL_CLOSED_LVL0_LZ4_BAD_OFFSET: off=%d dPos=%d", matchOff, dPos))
		end
		local matchLen = bit32.band(token, 0xF) + 4
		if bit32.band(token, 0xF) == 15 then
			while true do
				if sPos >= sEnd then
					error("FAIL_CLOSED_LVL0_LZ4_TRUNC_MATCHLEN")
				end
				local extra = buffer.readu8(src, sPos)
				sPos += 1
				matchLen += extra
				if extra ~= 255 then
					break
				end
			end
		end
		ensureCap(dPos + matchLen)
		local mSrc = dPos - matchOff
		if matchOff >= matchLen then
			buffer.copy(dst, dPos, dst, mSrc, matchLen)
			dPos += matchLen
		else
			for i = 0, matchLen - 1 do
				buffer.writeu8(dst, dPos + i, buffer.readu8(dst, mSrc + i))
			end
			dPos += matchLen
		end
	end

	return dst, dPos
end

local function emitChunkFromDraws(
	chunkIndex: number,
	isAlpha: boolean,
	drawStart: number,
	drawEnd: number,
	draws: { Lvl0DrawCluster },
	vb: buffer,
	geoVertexCount: number,
	idxSrc: buffer,
	idxBaseOff: number
): Lvl0MeshChunk
	-- Map global vertex indices used by this draw range to compact 0..localVertCount-1
	local globalToLocal: { [number]: number } = {}
	local localToGlobal: { number } = {}
	local totalIndices = 0

	for dIdx = drawStart, drawEnd do
		local d = draws[dIdx]
		totalIndices += d.indexCount
		local iBase = idxBaseOff + d.indexOffset
		for j = 0, d.indexCount - 1 do
			local gVert = d.vertexBase + buffer.readu8(idxSrc, iBase + j)
			if gVert >= geoVertexCount then
				error(string.format("FAIL_CLOSED_LVL0_VERT_INDEX_OOB: g=%d max=%d", gVert, geoVertexCount))
			end
			if globalToLocal[gVert] == nil then
				local lIdx = #localToGlobal
				globalToLocal[gVert] = lIdx
				table.insert(localToGlobal, gVert)
			end
		end
	end

	local localVertCount = #localToGlobal
	local positionsBuffer = buffer.create(localVertCount * 12)
	local normalsBuffer = buffer.create(localVertCount * 12)
	local uvsBuffer = buffer.create(localVertCount * 8)
	local indicesBuffer = buffer.create(totalIndices * 2)

	for l = 0, localVertCount - 1 do
		local gVert = localToGlobal[l + 1]
		local vBase = gVert * GEO0_VERTEX_STRIDE
		local px = readFiniteF32(vb, vBase + 0, "GEO0_PX")
		local py = readFiniteF32(vb, vBase + 4, "GEO0_PY")
		local pz = readFiniteF32(vb, vBase + 8, "GEO0_PZ")
		local nx = snorm8ToF32(buffer.readu8(vb, vBase + 12))
		local ny = snorm8ToF32(buffer.readu8(vb, vBase + 13))
		local nz = snorm8ToF32(buffer.readu8(vb, vBase + 14))
		-- Packed UV0 (u16 norm pair at +0x18..+0x1B)
		local u = unorm16ToF32(buffer.readu16(vb, vBase + 24))
		local v = unorm16ToF32(buffer.readu16(vb, vBase + 26))

		local pOff = l * 12
		buffer.writef32(positionsBuffer, pOff + 0, px)
		buffer.writef32(positionsBuffer, pOff + 4, py)
		buffer.writef32(positionsBuffer, pOff + 8, pz)
		buffer.writef32(normalsBuffer, pOff + 0, nx)
		buffer.writef32(normalsBuffer, pOff + 4, ny)
		buffer.writef32(normalsBuffer, pOff + 8, nz)
		local uvOff = l * 8
		buffer.writef32(uvsBuffer, uvOff + 0, u)
		buffer.writef32(uvsBuffer, uvOff + 4, v)
	end

	local outI = 0
	for dIdx = drawStart, drawEnd do
		local d = draws[dIdx]
		local iBase = idxBaseOff + d.indexOffset
		for j = 0, d.indexCount - 1 do
			local gVert = d.vertexBase + buffer.readu8(idxSrc, iBase + j)
			local lIdx = globalToLocal[gVert]
			buffer.writeu16(indicesBuffer, outI * 2, lIdx)
			outI += 1
		end
	end

	local h = FNV1A_OFFSET
	h = fnvU32(h, localVertCount)
	h = fnvU32(h, totalIndices)
	h = fnvBuf(h, positionsBuffer, localVertCount * 12)
	h = fnvBuf(h, indicesBuffer, totalIndices * 2)

	return {
		chunkIndex = chunkIndex,
		isAlpha = isAlpha,
		drawStart = drawStart,
		drawCount = drawEnd - drawStart + 1,
		vertexCount = localVertCount,
		indexCount = totalIndices,
		triangleCount = totalIndices // 3,
		positionsBuffer = positionsBuffer,
		normalsBuffer = normalsBuffer,
		uvsBuffer = uvsBuffer,
		indicesBuffer = indicesBuffer,
		digestFnv1a = h,
	}
end

function LevelLvl0Parser.parse(buf: buffer, options: Lvl0ParseOptions?): DecodedLvl0Level
	local bufLen = buffer.len(buf)
	if bufLen < LVL0_HEADER_BYTES then
		error(string.format("FAIL_CLOSED_LVL0_TRUNCATED_HEADER: len=%d", bufLen))
	end
	local magicLe = buffer.readu32(buf, 0)
	if magicLe ~= LVL0_MAGIC_LE then
		error(string.format("FAIL_CLOSED_LVL0_BAD_MAGIC: 0x%08X", magicLe))
	end
	local version = buffer.readu32(buf, 4)
	if version ~= 0x33 and version ~= 0x3C and version ~= 0x3D then
		error(string.format("FAIL_CLOSED_LVL0_UNSUPPORTED_VERSION: %d", version))
	end
	local chunkCount = buffer.readu32(buf, 8)
	if chunkCount ~= 3 then
		error(string.format("FAIL_CLOSED_LVL0_BAD_CHUNK_COUNT: %d", chunkCount))
	end

	local geoOff, geoSize = 0, 0
	local lodOff, lodSize = 0, 0
	local metrOff, metrSize = 0, 0
	local hasGeo, hasLod, hasMetr = false, false, false

	for i = 0, 2 do
		local base = 12 + i * 12
		local tag = buffer.readstring(buf, base, 4)
		local off = buffer.readu32(buf, base + 4)
		local sz = buffer.readu32(buf, base + 8)
		if off + sz > bufLen then
			error(string.format("FAIL_CLOSED_LVL0_CHUNK_OOB: tag=%s off=%d sz=%d len=%d", tag, off, sz, bufLen))
		end
		if tag == "GEO0" then
			geoOff, geoSize, hasGeo = off, sz, true
		elseif tag == "LOD0" then
			lodOff, lodSize, hasLod = off, sz, true
		elseif tag == "METR" then
			metrOff, metrSize, hasMetr = off, sz, true
		end
	end
	if not (hasGeo and hasLod and hasMetr) then
		error("FAIL_CLOSED_LVL0_MISSING_REQUIRED_CHUNK")
	end

	local worldMinX = readFiniteF32(buf, 0x70, "WMINX")
	local worldMinY = readFiniteF32(buf, 0x74, "WMINY")
	local worldMinZ = readFiniteF32(buf, 0x78, "WMINZ")
	local worldMaxX = readFiniteF32(buf, 0x7C, "WMAXX")
	local worldMaxY = readFiniteF32(buf, 0x80, "WMAXY")
	local worldMaxZ = readFiniteF32(buf, 0x84, "WMAXZ")

	local maxVerts = MAX_EDITABLE_MESH_VERTICES
	local maxTris = MAX_EDITABLE_MESH_TRIANGLES
	local decodeLod0 = true
	local maxLod0Bytes = DEFAULT_MAX_LOD0_BYTES
	if options ~= nil then
		if options.maxVerticesPerChunk ~= nil and options.maxVerticesPerChunk < maxVerts then
			maxVerts = options.maxVerticesPerChunk
		end
		if options.maxTrianglesPerChunk ~= nil and options.maxTrianglesPerChunk < maxTris then
			maxTris = options.maxTrianglesPerChunk
		end
		if options.decodeLod0 ~= nil then
			decodeLod0 = options.decodeLod0
		end
		if options.maxLod0Bytes ~= nil then
			maxLod0Bytes = options.maxLod0Bytes
		end
	end
	if maxVerts < 256 or maxTris < 256 then
		error("FAIL_CLOSED_LVL0_BAD_PARTITION_LIMITS")
	end

	-- 1. Parse GEO0
	if geoSize < 20 then
		error("FAIL_CLOSED_LVL0_GEO0_TRUNCATED")
	end
	local geoEnd = geoOff + geoSize
	local idxBytes = buffer.readu32(buf, geoOff + 0)
	local vertexCount = buffer.readu32(buf, geoOff + 4)
	local opaqueDraws = buffer.readu32(buf, geoOff + 8)
	local alphaDraws = buffer.readu32(buf, geoOff + 12)
	local auxCount = buffer.readu32(buf, geoOff + 16)
	if (idxBytes % 3) ~= 0 then
		error(string.format("FAIL_CLOSED_LVL0_GEO0_IDX_NOT_TRIS: %d", idxBytes))
	end

	local cur = geoOff + 20
	local vb = buffer.create(0)
	local vbDigest = FNV1A_OFFSET
	if vertexCount > 0 then
		if cur + 4 > geoEnd then
			error("FAIL_CLOSED_LVL0_GEO0_TRUNC_COMPVB_LEN")
		end
		local compVbLen = buffer.readu32(buf, cur)
		cur += 4
		if cur + compVbLen > geoEnd then
			error("FAIL_CLOSED_LVL0_GEO0_TRUNC_COMPVB")
		end
		vb = LevelLvl0Parser.decodeMeshoptVertexBufferV0(buf, cur, compVbLen, vertexCount, GEO0_VERTEX_STRIDE)
		vbDigest = fnvBuf(FNV1A_OFFSET, vb, vertexCount * GEO0_VERTEX_STRIDE)
		cur += compVbLen
	end

	if cur + idxBytes > geoEnd then
		error("FAIL_CLOSED_LVL0_GEO0_TRUNC_INDICES")
	end
	local idxBaseOff = cur
	cur += idxBytes

	local totalDraws = opaqueDraws + alphaDraws
	if cur + totalDraws * GEO0_DRAW_STRIDE > geoEnd then
		error("FAIL_CLOSED_LVL0_GEO0_TRUNC_DRAWS")
	end
	local draws: { Lvl0DrawCluster } = table.create(totalDraws)
	for d = 0, totalDraws - 1 do
		local dBase = cur + d * GEO0_DRAW_STRIDE
		local indexOffset = buffer.readu32(buf, dBase + 0)
		local vertexBase = buffer.readu32(buf, dBase + 4)
		local auxOffset = buffer.readu32(buf, dBase + 8)
		local packed = buffer.readu32(buf, dBase + 12)
		local indexCount = bit32.band(packed, 0xFFFF)
		local vertCount = bit32.band(bit32.rshift(packed, 16), 0xFF)
		local dAuxCount = bit32.band(bit32.rshift(packed, 24), 0xFF)
		if (indexCount % 3) ~= 0 or indexOffset + indexCount > idxBytes then
			error(string.format("FAIL_CLOSED_LVL0_DRAW_INDEX_OOB: d=%d off=%d cnt=%d max=%d", d, indexOffset, indexCount, idxBytes))
		end
		local minX = readFiniteF32(buf, dBase + 16, "DMINX")
		local minY = readFiniteF32(buf, dBase + 20, "DMINY")
		local minZ = readFiniteF32(buf, dBase + 24, "DMINZ")
		local maxX = readFiniteF32(buf, dBase + 28, "DMAXX")
		local maxY = readFiniteF32(buf, dBase + 32, "DMAXY")
		local maxZ = readFiniteF32(buf, dBase + 36, "DMAXZ")
		draws[d + 1] = {
			indexOffset = indexOffset,
			vertexBase = vertexBase,
			auxOffset = auxOffset,
			indexCount = indexCount,
			vertCount = vertCount,
			auxCount = dAuxCount,
			isAlpha = d >= opaqueDraws,
			aabbMinX = minX,
			aabbMinY = minY,
			aabbMinZ = minZ,
			aabbMaxX = maxX,
			aabbMaxY = maxY,
			aabbMaxZ = maxZ,
		}
	end

	-- Auto-partition whole draw clusters into <= maxVerts & <= maxTris EditableMesh chunks
	local chunks: { Lvl0MeshChunk } = {}
	if totalDraws > 0 and vertexCount > 0 then
		local batchStart = 1
		local batchAlpha = draws[1].isAlpha
		local batchTris = 0
		local batchVertUpper = 0
		local chunkNum = 0

		for dIdx = 1, totalDraws do
			local d = draws[dIdx]
			local dTris = d.indexCount // 3
			local dVertEst = if d.vertCount > 0 then d.vertCount else 256
			if dTris > maxTris or dVertEst > maxVerts then
				error(string.format("FAIL_CLOSED_LVL0_SINGLE_DRAW_EXCEEDS_CAP: d=%d tris=%d verts=%d", dIdx, dTris, dVertEst))
			end
			local mustFlush = (dIdx > batchStart)
				and (d.isAlpha ~= batchAlpha or (batchTris + dTris) > maxTris or (batchVertUpper + dVertEst) > maxVerts)
			if mustFlush then
				chunkNum += 1
				table.insert(
					chunks,
					emitChunkFromDraws(chunkNum, batchAlpha, batchStart, dIdx - 1, draws, vb, vertexCount, buf, idxBaseOff)
				)
				batchStart = dIdx
				batchAlpha = d.isAlpha
				batchTris = 0
				batchVertUpper = 0
			end
			batchTris += dTris
			batchVertUpper += dVertEst
		end
		chunkNum += 1
		table.insert(
			chunks,
			emitChunkFromDraws(chunkNum, batchAlpha, batchStart, totalDraws, draws, vb, vertexCount, buf, idxBaseOff)
		)
	end

	-- 2. Parse LOD0 (raw LZ4 block)
	local lod0Summary: Lvl0Lod0Summary? = nil
	if decodeLod0 and lodSize > 0 then
		local decBuf, decLen = LevelLvl0Parser.decompressLz4BlockDynamic(buf, lodOff, lodSize, maxLod0Bytes)
		local entryCount = 0
		local firstEntryName = ""
		if decLen >= 4 then
			entryCount = buffer.readu32(decBuf, 0)
			if entryCount > 0 and decLen >= 8 then
				local nLen = buffer.readu32(decBuf, 4)
				if 8 + nLen <= decLen then
					firstEntryName = buffer.readstring(decBuf, 8, nLen)
				end
			end
		end
		lod0Summary = {
			compressedBytes = lodSize,
			uncompressedBytes = decLen,
			entryCount = entryCount,
			firstEntryName = firstEntryName,
			digestFnv1a = fnvBuf(FNV1A_OFFSET, decBuf, decLen),
		}
	end

	-- 3. Parse METR (`64 B` = `16 x u32`)
	if metrSize ~= 64 then
		error(string.format("FAIL_CLOSED_LVL0_BAD_METR_SIZE: %d", metrSize))
	end
	local metrWords: { number } = table.create(16)
	for i = 0, 15 do
		metrWords[i + 1] = buffer.readu32(buf, metrOff + i * 4)
	end

	-- Deterministic overall digest
	local h = FNV1A_OFFSET
	h = fnvU32(h, version)
	h = fnvU32(h, vertexCount)
	h = fnvU32(h, idxBytes)
	h = fnvU32(h, opaqueDraws)
	h = fnvU32(h, alphaDraws)
	h = fnvU32(h, auxCount)
	h = fnvU32(h, vbDigest)
	h = fnvU32(h, #chunks)
	for i = 1, #chunks do
		h = fnvU32(h, chunks[i].digestFnv1a)
	end
	if lod0Summary ~= nil then
		h = fnvU32(h, lod0Summary.digestFnv1a)
	end
	for i = 1, 16 do
		h = fnvU32(h, metrWords[i])
	end

	return {
		magic = "LVL0",
		version = version,
		chunkCount = chunkCount,
		worldMinX = worldMinX,
		worldMinY = worldMinY,
		worldMinZ = worldMinZ,
		worldMaxX = worldMaxX,
		worldMaxY = worldMaxY,
		worldMaxZ = worldMaxZ,
		geoVertexCount = vertexCount,
		geoIndexBytes = idxBytes,
		geoTriangleCount = idxBytes // 3,
		opaqueDrawCount = opaqueDraws,
		alphaDrawCount = alphaDraws,
		auxCount = auxCount,
		vertexBufferDigestFnv1a = vbDigest,
		draws = draws,
		chunks = chunks,
		lod0 = lod0Summary,
		metrWords = metrWords,
		digestFnv1a = h,
	}
end

return LevelLvl0Parser
