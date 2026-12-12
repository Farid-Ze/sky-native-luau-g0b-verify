--!strict
--!native
--!optimize 2

--[[
	src/platform/mesh_decoder.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Deterministic pure-Luau decoder for unmodified *Sky* `0.35.2` geometry containers:
	  1. Pure-Luau Yann Collet raw LZ4 block decompressor (`decompressLz4Block`) with strict
	     bounds/offset/output-length fail-closed validation.
	  2. Standalone `.mesh` v32 (`0x00000020`, `90 B` header + raw LZ4 block at `+0x5A`):
	     extracts LOD0 finite `f32` XYZ positions (`+0xB3`, `16 B` stride w/ RGBA8 vertex color),
	     `snorm8x4` normals (`+0xB3 + v*16`), IEEE-754 `fp16` UV0 coordinates (`+0xB3 + v*20`,
	     `16 B` stride for 4 UV sets), optional `8 B` skinning detection (`sum(u32[4] @ +0xA3) > 0`),
	     and `u16`/`u32` triangle indices (`+0xB3 + v*(skinned ? 44 : 36)`), enforcing Roblox
	     `EditableMesh` caps (`<= 60,000` vertices, `<= 20,000` triangles).
	  3. Baked level `.meshes` (`LVL0` `0x4C564C30`, versions `0x33`/`0x3C`/`0x3D`) chunk directory
	     inspector (`GEO0`/`LOD0`/`METR`) + `Objects.level.bin` (`TGCL` v1) header inspector.

	Permanent Scenario B Lock:
	  - ZERO placeholder/dummy geometry, ZERO edits to `src/core/`, ZERO Roblox globals.
]]

local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")

export type DecodedSkyMesh = {
	name: string,
	version: number,
	lodCount: number,
	isLz4: boolean,
	isSkinned: boolean,
	vertexCount: number,
	indexCount: number,
	triangleCount: number,
	indexIsU32: boolean,
	positionsBuffer: buffer, -- vertexCount * 12 B (f32 x, y, z)
	normalsBuffer: buffer, -- vertexCount * 12 B (f32 nx, ny, nz)
	uvsBuffer: buffer, -- vertexCount * 8 B (f32 u, v)
	indicesBuffer: buffer, -- indexCount * (2 or 4) B
	bboxMinX: number,
	bboxMinY: number,
	bboxMinZ: number,
	bboxMaxX: number,
	bboxMaxY: number,
	bboxMaxZ: number,
	geometryDigestFnv1a: number,
}

export type Lvl0ChunkEntry = {
	tag: string,
	offset: number,
	sizeBytes: number,
}

export type Lvl0Directory = {
	magic: string,
	version: number,
	chunkCount: number,
	chunks: { Lvl0ChunkEntry },
}

export type TgclHeader = {
	magic: string,
	version: number,
	u32Field1: number,
	u32Field2: number,
	u32Field3: number,
	u32Field4: number,
	totalBytes: number,
}

local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193
local MESH_V32_VERSION = 0x00000020
local MESH_V32_HEADER_BYTES = 0x5A
local LOD_HEADER_BYTES = 0xB3
local MAX_EDITABLE_MESH_VERTICES = 60000
local MAX_EDITABLE_MESH_TRIANGLES = 20000

local MeshDecoder = {}
MeshDecoder.MESH_V32_VERSION = MESH_V32_VERSION
MeshDecoder.MAX_EDITABLE_MESH_VERTICES = MAX_EDITABLE_MESH_VERTICES
MeshDecoder.MAX_EDITABLE_MESH_TRIANGLES = MAX_EDITABLE_MESH_TRIANGLES

local function fnvByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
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

local function readF32Strict(b: buffer, off: number, label: string): number
	local bits = buffer.readu32(b, off)
	if not isFiniteF32Bits(bits) then
		error(string.format("FAIL_CLOSED_TERBATAS_MESH_NONFINITE_%s: off=0x%X bits=0x%08X", label, off, bits))
	end
	return Float754.f32FromBits(bits)
end

-- Pure-Luau IEEE-754 binary16 (fp16) -> binary32 (f32) bit conversion (zero host math)
local function fp16ToF32(h: number): number
	local sign = bit32.lshift(bit32.band(h, 0x8000), 16)
	local exp = bit32.band(bit32.rshift(h, 10), 0x1F)
	local mant = bit32.band(h, 0x03FF)
	local bits32: number
	if exp == 0 then
		if mant == 0 then
			bits32 = sign
		else
			local e = 127 - 14
			local m = mant
			while bit32.band(m, 0x0400) == 0 do
				m = bit32.lshift(m, 1)
				e -= 1
			end
			m = bit32.band(m, 0x03FF)
			bits32 = bit32.bor(sign, bit32.lshift(e, 23), bit32.lshift(m, 13))
		end
	elseif exp == 31 then
		-- Reject NaN/Inf UVs cleanly as 0.0 only if caller checks, or encode exact f32 bits
		bits32 = bit32.bor(sign, 0x7F800000, bit32.lshift(mant, 13))
	else
		bits32 = bit32.bor(sign, bit32.lshift(exp + (127 - 15), 23), bit32.lshift(mant, 13))
	end
	if not isFiniteF32Bits(bits32) then
		return 0.0
	end
	return Float754.f32FromBits(bits32)
end

-- Pure-Luau Yann Collet raw LZ4 block decompressor with fail-closed bounds validation
function MeshDecoder.decompressLz4Block(src: buffer, srcOff: number, compLen: number, uncompLen: number): buffer
	local srcTotal = buffer.len(src)
	if srcOff < 0 or compLen < 0 or uncompLen < 0 or srcOff + compLen > srcTotal then
		error(
			string.format(
				"FAIL_CLOSED_TERBATAS_LZ4_OOB_INPUT: off=%d comp=%d total=%d",
				srcOff,
				compLen,
				srcTotal
			)
		)
	end
	if uncompLen > 134217728 then
		error(string.format("FAIL_CLOSED_TERBATAS_LZ4_UNCOMP_CAP: uncomp=%d", uncompLen))
	end

	local out = buffer.create(uncompLen)
	local ip = srcOff
	local ipEnd = srcOff + compLen
	local op = 0

	while ip < ipEnd do
		local token = buffer.readu8(src, ip)
		ip += 1

		-- 1. Literal run
		local litLen = bit32.rshift(token, 4)
		if litLen == 15 then
			while true do
				if ip >= ipEnd then
					error("FAIL_CLOSED_TERBATAS_LZ4_TRUNCATED_LIT_LEN")
				end
				local extra = buffer.readu8(src, ip)
				ip += 1
				litLen += extra
				if extra ~= 255 then
					break
				end
			end
		end
		if ip + litLen > ipEnd then
			error(string.format("FAIL_CLOSED_TERBATAS_LZ4_TRUNCATED_LITERALS: need=%d rem=%d", litLen, ipEnd - ip))
		end
		if op + litLen > uncompLen then
			error(string.format("FAIL_CLOSED_TERBATAS_LZ4_OUTPUT_OVERFLOW_LIT: op=%d lit=%d cap=%d", op, litLen, uncompLen))
		end
		if litLen > 0 then
			buffer.copy(out, op, src, ip, litLen)
			ip += litLen
			op += litLen
		end
		if ip >= ipEnd then
			break
		end

		-- 2. Match offset (u16 LE) + match length
		if ip + 2 > ipEnd then
			error("FAIL_CLOSED_TERBATAS_LZ4_TRUNCATED_OFFSET")
		end
		local matchOff = buffer.readu16(src, ip)
		ip += 2
		if matchOff == 0 or matchOff > op then
			error(string.format("FAIL_CLOSED_TERBATAS_LZ4_INVALID_OFFSET: off=%d op=%d", matchOff, op))
		end

		local matchLen = bit32.band(token, 0x0F) + 4
		if bit32.band(token, 0x0F) == 15 then
			while true do
				if ip >= ipEnd then
					error("FAIL_CLOSED_TERBATAS_LZ4_TRUNCATED_MATCH_LEN")
				end
				local extra = buffer.readu8(src, ip)
				ip += 1
				matchLen += extra
				if extra ~= 255 then
					break
				end
			end
		end
		if op + matchLen > uncompLen then
			error(
				string.format(
					"FAIL_CLOSED_TERBATAS_LZ4_OUTPUT_OVERFLOW_MATCH: op=%d match=%d cap=%d",
					op,
					matchLen,
					uncompLen
				)
			)
		end

		local matchSrc = op - matchOff
		if matchOff >= matchLen then
			buffer.copy(out, op, out, matchSrc, matchLen)
			op += matchLen
		else
			-- Overlapping RLE copy byte-by-byte
			for k = 0, matchLen - 1 do
				buffer.writeu8(out, op + k, buffer.readu8(out, matchSrc + k))
			end
			op += matchLen
		end
	end

	if op ~= uncompLen then
		error(string.format("FAIL_CLOSED_TERBATAS_LZ4_LENGTH_MISMATCH: got=%d exp=%d", op, uncompLen))
	end
	return out
end

function MeshDecoder.decodeSkyMeshV32(
	meshBuf: buffer,
	maxVertsOpt: number?,
	maxTrisOpt: number?
): DecodedSkyMesh
	local totalLen = buffer.len(meshBuf)
	if totalLen < MESH_V32_HEADER_BYTES then
		error(string.format("FAIL_CLOSED_TERBATAS_MESH_TRUNCATED_HEADER: len=%d", totalLen))
	end
	local version = buffer.readu32(meshBuf, 0)
	if version ~= MESH_V32_VERSION then
		error(string.format("FAIL_CLOSED_TERBATAS_MESH_UNSUPPORTED_VERSION: 0x%08X", version))
	end

	-- Read NUL-terminated mesh name from +0x04..+0x43 (64 bytes)
	local nameLen = 64
	for i = 0, 63 do
		if buffer.readu8(meshBuf, 4 + i) == 0 then
			nameLen = i
			break
		end
	end
	local meshName = buffer.readstring(meshBuf, 4, nameLen)

	local lodCount = buffer.readu32(meshBuf, 0x44)
	if lodCount < 1 or lodCount > 16 then
		error(string.format("FAIL_CLOSED_TERBATAS_MESH_INVALID_LOD_COUNT: %d", lodCount))
	end
	local isLz4 = buffer.readu32(meshBuf, 0x4E) ~= 0
	local compBytes = buffer.readu32(meshBuf, 0x52)
	local uncompBytes = buffer.readu32(meshBuf, 0x56)

	local payload: buffer
	if isLz4 then
		if MESH_V32_HEADER_BYTES + compBytes > totalLen then
			error(
				string.format(
					"FAIL_CLOSED_TERBATAS_MESH_TRUNCATED_LZ4: comp=%d rem=%d",
					compBytes,
					totalLen - MESH_V32_HEADER_BYTES
				)
			)
		end
		payload = MeshDecoder.decompressLz4Block(meshBuf, MESH_V32_HEADER_BYTES, compBytes, uncompBytes)
	else
		local rawLen = totalLen - MESH_V32_HEADER_BYTES
		payload = buffer.create(rawLen)
		if rawLen > 0 then
			buffer.copy(payload, 0, meshBuf, MESH_V32_HEADER_BYTES, rawLen)
		end
	end

	local payLen = buffer.len(payload)
	if payLen < LOD_HEADER_BYTES then
		error(string.format("FAIL_CLOSED_TERBATAS_MESH_TRUNCATED_LOD0_HEADER: len=%d", payLen))
	end

	local bboxMinX = readF32Strict(payload, 0x04, "BBOX")
	local bboxMinY = readF32Strict(payload, 0x08, "BBOX")
	local bboxMinZ = readF32Strict(payload, 0x0C, "BBOX")
	local bboxMaxX = readF32Strict(payload, 0x10, "BBOX")
	local bboxMaxY = readF32Strict(payload, 0x14, "BBOX")
	local bboxMaxZ = readF32Strict(payload, 0x18, "BBOX")

	local vertCount = buffer.readu32(payload, 0x74)
	local idxCount = buffer.readu32(payload, 0x78)
	local streamFlags = buffer.readu32(payload, 0x94)
	if streamFlags ~= 0x00010001 then
		error(string.format("FAIL_CLOSED_TERBATAS_MESH_UNSUPPORTED_STREAM_FLAGS: 0x%08X", streamFlags))
	end
	local skinSum = buffer.readu32(payload, 0xA3)
		+ buffer.readu32(payload, 0xA7)
		+ buffer.readu32(payload, 0xAB)
		+ buffer.readu32(payload, 0xAF)
	local isSkinned = skinSum > 0

	if vertCount == 0 or idxCount < 3 or (idxCount % 3) ~= 0 then
		error(string.format("FAIL_CLOSED_TERBATAS_MESH_INVALID_COUNTS: verts=%d indices=%d", vertCount, idxCount))
	end
	local triCount = idxCount // 3
	local maxVerts = if maxVertsOpt ~= nil then maxVertsOpt else MAX_EDITABLE_MESH_VERTICES
	local maxTris = if maxTrisOpt ~= nil then maxTrisOpt else MAX_EDITABLE_MESH_TRIANGLES
	if vertCount > maxVerts or triCount > maxTris then
		error(
			string.format(
				"FAIL_CLOSED_TERBATAS_MESH_BUDGET_EXCEEDED: verts=%d/%d tris=%d/%d",
				vertCount,
				maxVerts,
				triCount,
				maxTris
			)
		)
	end

	local indexIsU32 = vertCount > 65535
	local idxStride = if indexIsU32 then 4 else 2
	local posOff = LOD_HEADER_BYTES
	local normOff = posOff + vertCount * 16
	local uvOff = normOff + vertCount * 4
	local idxOff = uvOff + vertCount * 16 + (if isSkinned then vertCount * 8 else 0)
	local idxBytes = idxCount * idxStride
	if idxOff + idxBytes > payLen then
		error(
			string.format(
				"FAIL_CLOSED_TERBATAS_MESH_TRUNCATED_GEOMETRY: need=%d payLen=%d",
				idxOff + idxBytes,
				payLen
			)
		)
	end

	local positionsBuf = buffer.create(vertCount * 12)
	local normalsBuf = buffer.create(vertCount * 12)
	local uvsBuf = buffer.create(vertCount * 8)
	local indicesBuf = buffer.create(idxBytes)

	for v = 0, vertCount - 1 do
		local pSrc = posOff + v * 16
		local px = readF32Strict(payload, pSrc + 0, "POS")
		local py = readF32Strict(payload, pSrc + 4, "POS")
		local pz = readF32Strict(payload, pSrc + 8, "POS")
		local pDst = v * 12
		buffer.writef32(positionsBuf, pDst + 0, px)
		buffer.writef32(positionsBuf, pDst + 4, py)
		buffer.writef32(positionsBuf, pDst + 8, pz)

		local nSrc = normOff + v * 4
		local nx = buffer.readi8(payload, nSrc + 0) / 127.0
		local ny = buffer.readi8(payload, nSrc + 1) / 127.0
		local nz = buffer.readi8(payload, nSrc + 2) / 127.0
		buffer.writef32(normalsBuf, pDst + 0, nx)
		buffer.writef32(normalsBuf, pDst + 4, ny)
		buffer.writef32(normalsBuf, pDst + 8, nz)

		local uSrc = uvOff + v * 16
		local u0 = fp16ToF32(buffer.readu16(payload, uSrc + 0))
		local v0 = fp16ToF32(buffer.readu16(payload, uSrc + 2))
		local uDst = v * 8
		buffer.writef32(uvsBuf, uDst + 0, u0)
		buffer.writef32(uvsBuf, uDst + 4, v0)
	end

	-- Validate every triangle index < vertCount before returning
	for i = 0, idxCount - 1 do
		local idx = if indexIsU32
			then buffer.readu32(payload, idxOff + i * 4)
			else buffer.readu16(payload, idxOff + i * 2)
		if idx >= vertCount then
			error(string.format("FAIL_CLOSED_TERBATAS_MESH_INDEX_OOB: i=%d idx=%d verts=%d", i, idx, vertCount))
		end
		if indexIsU32 then
			buffer.writeu32(indicesBuf, i * 4, idx)
		else
			buffer.writeu16(indicesBuf, i * 2, idx)
		end
	end

	local h = fnvBuf(FNV1A_OFFSET, positionsBuf, vertCount * 12)
	h = fnvBuf(h, normalsBuf, vertCount * 12)
	h = fnvBuf(h, uvsBuf, vertCount * 8)
	h = fnvBuf(h, indicesBuf, idxBytes)

	return {
		name = meshName,
		version = version,
		lodCount = lodCount,
		isLz4 = isLz4,
		isSkinned = isSkinned,
		vertexCount = vertCount,
		indexCount = idxCount,
		triangleCount = triCount,
		indexIsU32 = indexIsU32,
		positionsBuffer = positionsBuf,
		normalsBuffer = normalsBuf,
		uvsBuffer = uvsBuf,
		indicesBuffer = indicesBuf,
		bboxMinX = bboxMinX,
		bboxMinY = bboxMinY,
		bboxMinZ = bboxMinZ,
		bboxMaxX = bboxMaxX,
		bboxMaxY = bboxMaxY,
		bboxMaxZ = bboxMaxZ,
		geometryDigestFnv1a = h,
	}
end

function MeshDecoder.inspectLvl0Directory(lvlBuf: buffer, fullFileBytesOpt: number?): Lvl0Directory
	local len = buffer.len(lvlBuf)
	if len < 12 then
		error(string.format("FAIL_CLOSED_TERBATAS_LVL0_TRUNCATED: len=%d", len))
	end
	local magic = buffer.readstring(lvlBuf, 0, 4)
	if magic ~= "LVL0" then
		error("FAIL_CLOSED_TERBATAS_LVL0_BAD_MAGIC: " .. magic)
	end
	local ver = buffer.readu32(lvlBuf, 4)
	local chunkCount = buffer.readu32(lvlBuf, 8)
	if chunkCount < 1 or chunkCount > 16 or 12 + chunkCount * 12 > len then
		error(string.format("FAIL_CLOSED_TERBATAS_LVL0_INVALID_CHUNKS: count=%d len=%d", chunkCount, len))
	end
	local totalBound = if fullFileBytesOpt ~= nil then fullFileBytesOpt else len
	local chunks: { Lvl0ChunkEntry } = table.create(chunkCount)
	for i = 0, chunkCount - 1 do
		local off = 12 + i * 12
		local tag = buffer.readstring(lvlBuf, off, 4)
		local chOff = buffer.readu32(lvlBuf, off + 4)
		local chSize = buffer.readu32(lvlBuf, off + 8)
		if chOff + chSize > totalBound then
			error(
				string.format(
					"FAIL_CLOSED_TERBATAS_LVL0_CHUNK_OOB: tag=%s off=%d size=%d bound=%d",
					tag,
					chOff,
					chSize,
					totalBound
				)
			)
		end
		chunks[i + 1] = {
			tag = tag,
			offset = chOff,
			sizeBytes = chSize,
		}
	end
	return {
		magic = magic,
		version = ver,
		chunkCount = chunkCount,
		chunks = chunks,
	}
end

function MeshDecoder.inspectTgclHeader(tgclBuf: buffer, fullFileBytesOpt: number?): TgclHeader
	local len = buffer.len(tgclBuf)
	if len < 44 then
		error(string.format("FAIL_CLOSED_TERBATAS_TGCL_TRUNCATED: len=%d", len))
	end
	local magic = buffer.readstring(tgclBuf, 0, 4)
	if magic ~= "TGCL" then
		error("FAIL_CLOSED_TERBATAS_TGCL_BAD_MAGIC: " .. magic)
	end
	local ver = buffer.readu32(tgclBuf, 4)
	if ver ~= 1 then
		error(string.format("FAIL_CLOSED_TERBATAS_TGCL_UNSUPPORTED_VERSION: %d", ver))
	end
	return {
		magic = magic,
		version = ver,
		u32Field1 = buffer.readu32(tgclBuf, 8),
		u32Field2 = buffer.readu32(tgclBuf, 12),
		u32Field3 = buffer.readu32(tgclBuf, 16),
		u32Field4 = buffer.readu32(tgclBuf, 20),
		totalBytes = if fullFileBytesOpt ~= nil then fullFileBytesOpt else len,
	}
end

return MeshDecoder
