--!strict
--!native
--!optimize 2

--[[
	src/platform/asset_vfs_loader.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Deterministic pure-Luau `SKYVFS01` binary asset pack parser, validator, encoder, and read-only
	VFS mounter serving POSIX `open`/`read`/`pread`/`fstat`, C `stdio` `fopen`/`fread`/`fseek`,
	and Android NDK `AAssetManager_open`/`AAsset_read`/`AAsset_getLength`/`AAsset_getBuffer`.

	Guarantees:
	  - ZERO `io.*`, `os.*`, `debug.*`, `task.*`, `game`, `workspace`, or `script` references.
	  - ZERO synthetic default *Sky* files: empty pack mounts `0` files so every unmounted
	    *Sky* path continues failing closed with POSIX `-1` + `errno = ENOENT (2)` / `NULL (0)`.
	  - Atomic fail-closed validation: bad magic, unsupported version/flags, `..` traversal,
	    NUL bytes, duplicate normalized paths, out-of-bounds payload slices, or FNV-1a-32
	    checksum mismatches abort cleanly BEFORE mutating `vfs`.
]]

local Int64 = require("../vm/int64")
local Vfs = require("./vfs")

type VfsState = Vfs.VfsState

export type PackEntryInput = {
	path: string,
	data: buffer,
}

export type PackMountSummary = {
	magic: string,
	version: number,
	entryCount: number,
	totalBytes: number,
	manifestDigestFnv1a: number,
	mountedPaths: { string },
}

type ValidatedRecord = {
	normPath: string,
	offset: number,
	length: number,
	fnv1a32: number,
}

local SKYVFS_MAGIC = "SKYVFS01"
local SKYVFS_VERSION = 1
local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193
local MAX_PATH_LEN = 4096

local AssetVfsLoader = {}

local function fnv1aUpdateByte(h: number, b: number): number
	local x = bit32.bxor(h, bit32.band(b, 0xFF))
	return Int64.mul32(x, FNV1A_PRIME)
end

local function fnv1aUpdateU32(h: number, v: number): number
	local cur = fnv1aUpdateByte(h, v)
	cur = fnv1aUpdateByte(cur, bit32.rshift(v, 8))
	cur = fnv1aUpdateByte(cur, bit32.rshift(v, 16))
	return fnv1aUpdateByte(cur, bit32.rshift(v, 24))
end

local function fnv1aUpdateString(h: number, s: string): number
	local cur = h
	for i = 1, #s do
		cur = fnv1aUpdateByte(cur, string.byte(s, i))
	end
	return cur
end

function AssetVfsLoader.fnv1a32Buffer(buf: buffer, offset: number, length: number): number
	local cur = FNV1A_OFFSET
	for i = 0, length - 1 do
		cur = fnv1aUpdateByte(cur, buffer.readu8(buf, offset + i))
	end
	return cur
end

function AssetVfsLoader.fnv1a32String(s: string): number
	return fnv1aUpdateString(FNV1A_OFFSET, s)
end

local function validateAndNormalizePath(rawPath: string): string
	if #rawPath == 0 or #rawPath > MAX_PATH_LEN then
		error("FAIL_CLOSED_SKYVFS_INVALID_PATH_LEN: " .. tostring(#rawPath))
	end
	if string.find(rawPath, "\0", 1, true) ~= nil then
		error("FAIL_CLOSED_SKYVFS_NUL_IN_PATH")
	end
	local norm = Vfs.normalizePath(rawPath)
	if norm == nil or norm == "/" then
		error("FAIL_CLOSED_SKYVFS_INVALID_PATH: " .. rawPath)
	end
	return norm
end

function AssetVfsLoader.mountEntryList(vfs: VfsState, entries: { PackEntryInput }): PackMountSummary
	local seen: { [string]: boolean } = {}
	local staged: { { normPath: string, data: buffer, length: number, fnv1a32: number } } = {}

	-- Atomic validation pass before mutating `vfs`
	for i = 1, #entries do
		local entry = entries[i]
		local norm = validateAndNormalizePath(entry.path)
		if seen[norm] then
			error("FAIL_CLOSED_SKYVFS_DUPLICATE_PATH: " .. norm)
		end
		seen[norm] = true
		local sz = buffer.len(entry.data)
		local csum = AssetVfsLoader.fnv1a32Buffer(entry.data, 0, sz)
		table.insert(staged, {
			normPath = norm,
			data = entry.data,
			length = sz,
			fnv1a32 = csum,
		})
	end

	table.sort(staged, function(a, b)
		return a.normPath < b.normPath
	end)

	local h = fnv1aUpdateU32(FNV1A_OFFSET, #staged)
	local totalBytes = 0
	local mountedPaths: { string } = {}
	for i = 1, #staged do
		local rec = staged[i]
		Vfs.mountReadOnlyFile(vfs, rec.normPath, rec.data)
		totalBytes += rec.length
		h = fnv1aUpdateU32(h, #rec.normPath)
		h = fnv1aUpdateString(h, rec.normPath)
		h = fnv1aUpdateU32(h, rec.length)
		h = fnv1aUpdateU32(h, rec.fnv1a32)
		table.insert(mountedPaths, rec.normPath)
	end

	return {
		magic = SKYVFS_MAGIC,
		version = SKYVFS_VERSION,
		entryCount = #staged,
		totalBytes = totalBytes,
		manifestDigestFnv1a = h,
		mountedPaths = mountedPaths,
	}
end

function AssetVfsLoader.encodePack(entries: { PackEntryInput }): buffer
	local seen: { [string]: boolean } = {}
	local staged: { { normPath: string, data: buffer, length: number, fnv1a32: number } } = {}
	for i = 1, #entries do
		local entry = entries[i]
		local norm = validateAndNormalizePath(entry.path)
		if seen[norm] then
			error("FAIL_CLOSED_SKYVFS_DUPLICATE_PATH: " .. norm)
		end
		seen[norm] = true
		local sz = buffer.len(entry.data)
		table.insert(staged, {
			normPath = norm,
			data = entry.data,
			length = sz,
			fnv1a32 = AssetVfsLoader.fnv1a32Buffer(entry.data, 0, sz),
		})
	end

	table.sort(staged, function(a, b)
		return a.normPath < b.normPath
	end)

	local dirBytes = 16
	local payloadBytes = 0
	for i = 1, #staged do
		dirBytes += 16 + #staged[i].normPath
		payloadBytes += staged[i].length
	end

	local out = buffer.create(dirBytes + payloadBytes)
	buffer.writestring(out, 0, SKYVFS_MAGIC, 8)
	buffer.writeu32(out, 8, SKYVFS_VERSION)
	buffer.writeu32(out, 12, #staged)

	local dirOff = 16
	local payOff = dirBytes
	for i = 1, #staged do
		local rec = staged[i]
		local plen = #rec.normPath
		buffer.writeu16(out, dirOff + 0, plen)
		buffer.writeu16(out, dirOff + 2, 0)
		buffer.writeu32(out, dirOff + 4, payOff)
		buffer.writeu32(out, dirOff + 8, rec.length)
		buffer.writeu32(out, dirOff + 12, rec.fnv1a32)
		buffer.writestring(out, dirOff + 16, rec.normPath, plen)
		dirOff += 16 + plen
		if rec.length > 0 then
			buffer.copy(out, payOff, rec.data, 0, rec.length)
		end
		payOff += rec.length
	end

	return out
end

function AssetVfsLoader.parseAndMountPack(vfs: VfsState, packBuf: buffer): PackMountSummary
	local totalLen = buffer.len(packBuf)
	if totalLen < 16 then
		error(string.format("FAIL_CLOSED_SKYVFS_TRUNCATED_HEADER: len=%d", totalLen))
	end
	local magic = buffer.readstring(packBuf, 0, 8)
	if magic ~= SKYVFS_MAGIC then
		error("FAIL_CLOSED_SKYVFS_BAD_MAGIC: " .. magic)
	end
	local version = buffer.readu32(packBuf, 8)
	if version ~= SKYVFS_VERSION then
		error(string.format("FAIL_CLOSED_SKYVFS_UNSUPPORTED_VERSION: %d", version))
	end
	local entryCount = buffer.readu32(packBuf, 12)
	if entryCount > 1000000 or 16 + entryCount * 16 > totalLen then
		error(string.format("FAIL_CLOSED_SKYVFS_TRUNCATED_DIRECTORY: count=%d len=%d", entryCount, totalLen))
	end

	-- Pass 1: validate directory header, path normalization, uniqueness, and bounds
	local records: { ValidatedRecord } = {}
	local seen: { [string]: boolean } = {}
	local cursor = 16
	for i = 1, entryCount do
		if cursor + 16 > totalLen then
			error(string.format("FAIL_CLOSED_SKYVFS_TRUNCATED_DIR_ENTRY: idx=%d", i))
		end
		local pathLen = buffer.readu16(packBuf, cursor + 0)
		local flags = buffer.readu16(packBuf, cursor + 2)
		local byteOffset = buffer.readu32(packBuf, cursor + 4)
		local byteLen = buffer.readu32(packBuf, cursor + 8)
		local expectedFnv = buffer.readu32(packBuf, cursor + 12)
		cursor += 16

		if flags ~= 0 then
			error(string.format("FAIL_CLOSED_SKYVFS_UNSUPPORTED_FLAGS: idx=%d flags=0x%04X", i, flags))
		end
		if pathLen == 0 or pathLen > MAX_PATH_LEN or cursor + pathLen > totalLen then
			error(string.format("FAIL_CLOSED_SKYVFS_INVALID_PATH_LEN: idx=%d pathLen=%d", i, pathLen))
		end
		local rawPath = buffer.readstring(packBuf, cursor, pathLen)
		cursor += pathLen

		local norm = validateAndNormalizePath(rawPath)
		if seen[norm] then
			error("FAIL_CLOSED_SKYVFS_DUPLICATE_PATH: " .. norm)
		end
		seen[norm] = true
		table.insert(records, {
			normPath = norm,
			offset = byteOffset,
			length = byteLen,
			fnv1a32 = expectedFnv,
		})
	end

	local dirEnd = cursor
	-- Pass 2: validate payload bounds and FNV-1a-32 checksums BEFORE mutating `vfs`
	for i = 1, #records do
		local rec = records[i]
		if rec.offset < dirEnd or rec.offset + rec.length > totalLen then
			error(
				string.format(
					"FAIL_CLOSED_SKYVFS_TRUNCATED_PAYLOAD: path=%s off=%d len=%d total=%d",
					rec.normPath,
					rec.offset,
					rec.length,
					totalLen
				)
			)
		end
		local actualFnv = AssetVfsLoader.fnv1a32Buffer(packBuf, rec.offset, rec.length)
		if actualFnv ~= rec.fnv1a32 then
			error(
				string.format(
					"FAIL_CLOSED_SKYVFS_CHECKSUM_MISMATCH: path=%s exp=0x%08X got=0x%08X",
					rec.normPath,
					rec.fnv1a32,
					actualFnv
				)
			)
		end
	end

	table.sort(records, function(a, b)
		return a.normPath < b.normPath
	end)

	-- Pass 3: atomic read-only mount into `vfs`
	local h = fnv1aUpdateU32(FNV1A_OFFSET, #records)
	local totalBytes = 0
	local mountedPaths: { string } = {}
	for i = 1, #records do
		local rec = records[i]
		local slice = buffer.create(rec.length)
		if rec.length > 0 then
			buffer.copy(slice, 0, packBuf, rec.offset, rec.length)
		end
		Vfs.mountReadOnlyFile(vfs, rec.normPath, slice)
		totalBytes += rec.length
		h = fnv1aUpdateU32(h, #rec.normPath)
		h = fnv1aUpdateString(h, rec.normPath)
		h = fnv1aUpdateU32(h, rec.length)
		h = fnv1aUpdateU32(h, rec.fnv1a32)
		table.insert(mountedPaths, rec.normPath)
	end

	return {
		magic = SKYVFS_MAGIC,
		version = SKYVFS_VERSION,
		entryCount = #records,
		totalBytes = totalBytes,
		manifestDigestFnv1a = h,
		mountedPaths = mountedPaths,
	}
end

function AssetVfsLoader.parseAndMountPacks(vfs: VfsState, packs: { buffer }): PackMountSummary
	local staged: { { normPath: string, packIdx: number, offset: number, length: number, fnv1a32: number } } = {}
	local seenGlobal: { [string]: boolean } = {}

	-- Atomic pass 1 + 2 across ALL shards BEFORE mutating `vfs`
	for pIdx = 1, #packs do
		local packBuf = packs[pIdx]
		local totalLen = buffer.len(packBuf)
		if totalLen < 16 then
			error(string.format("FAIL_CLOSED_SKYVFS_TRUNCATED_HEADER: pack=%d len=%d", pIdx, totalLen))
		end
		local magic = buffer.readstring(packBuf, 0, 8)
		if magic ~= SKYVFS_MAGIC then
			error(string.format("FAIL_CLOSED_SKYVFS_BAD_MAGIC: pack=%d magic=%s", pIdx, magic))
		end
		local version = buffer.readu32(packBuf, 8)
		if version ~= SKYVFS_VERSION then
			error(string.format("FAIL_CLOSED_SKYVFS_UNSUPPORTED_VERSION: pack=%d ver=%d", pIdx, version))
		end
		local entryCount = buffer.readu32(packBuf, 12)
		if entryCount > 1000000 or 16 + entryCount * 16 > totalLen then
			error(string.format("FAIL_CLOSED_SKYVFS_TRUNCATED_DIRECTORY: pack=%d count=%d len=%d", pIdx, entryCount, totalLen))
		end

		local packRecs: { ValidatedRecord } = {}
		local cursor = 16
		for i = 1, entryCount do
			if cursor + 16 > totalLen then
				error(string.format("FAIL_CLOSED_SKYVFS_TRUNCATED_DIR_ENTRY: pack=%d idx=%d", pIdx, i))
			end
			local pathLen = buffer.readu16(packBuf, cursor + 0)
			local flags = buffer.readu16(packBuf, cursor + 2)
			local byteOffset = buffer.readu32(packBuf, cursor + 4)
			local byteLen = buffer.readu32(packBuf, cursor + 8)
			local expectedFnv = buffer.readu32(packBuf, cursor + 12)
			cursor += 16

			if flags ~= 0 then
				error(string.format("FAIL_CLOSED_SKYVFS_UNSUPPORTED_FLAGS: pack=%d idx=%d flags=0x%04X", pIdx, i, flags))
			end
			if pathLen == 0 or pathLen > MAX_PATH_LEN or cursor + pathLen > totalLen then
				error(string.format("FAIL_CLOSED_SKYVFS_INVALID_PATH_LEN: pack=%d idx=%d pathLen=%d", pIdx, i, pathLen))
			end
			local rawPath = buffer.readstring(packBuf, cursor, pathLen)
			cursor += pathLen

			local norm = validateAndNormalizePath(rawPath)
			if seenGlobal[norm] then
				error("FAIL_CLOSED_SKYVFS_DUPLICATE_PATH: " .. norm)
			end
			seenGlobal[norm] = true
			table.insert(packRecs, {
				normPath = norm,
				offset = byteOffset,
				length = byteLen,
				fnv1a32 = expectedFnv,
			})
		end

		local dirEnd = cursor
		for i = 1, #packRecs do
			local rec = packRecs[i]
			if rec.offset < dirEnd or rec.offset + rec.length > totalLen then
				error(
					string.format(
						"FAIL_CLOSED_SKYVFS_TRUNCATED_PAYLOAD: pack=%d path=%s off=%d len=%d total=%d",
						pIdx,
						rec.normPath,
						rec.offset,
						rec.length,
						totalLen
					)
				)
			end
			local actualFnv = AssetVfsLoader.fnv1a32Buffer(packBuf, rec.offset, rec.length)
			if actualFnv ~= rec.fnv1a32 then
				error(
					string.format(
						"FAIL_CLOSED_SKYVFS_CHECKSUM_MISMATCH: pack=%d path=%s exp=0x%08X got=0x%08X",
						pIdx,
						rec.normPath,
						rec.fnv1a32,
						actualFnv
					)
				)
			end
			table.insert(staged, {
				normPath = rec.normPath,
				packIdx = pIdx,
				offset = rec.offset,
				length = rec.length,
				fnv1a32 = rec.fnv1a32,
			})
		end
	end

	table.sort(staged, function(a, b)
		return a.normPath < b.normPath
	end)

	-- Pass 3: atomic read-only mount into `vfs`
	local h = fnv1aUpdateU32(FNV1A_OFFSET, #staged)
	local totalBytes = 0
	local mountedPaths: { string } = {}
	for i = 1, #staged do
		local rec = staged[i]
		local srcPack = packs[rec.packIdx]
		local slice = buffer.create(rec.length)
		if rec.length > 0 then
			buffer.copy(slice, 0, srcPack, rec.offset, rec.length)
		end
		Vfs.mountReadOnlyFile(vfs, rec.normPath, slice)
		totalBytes += rec.length
		h = fnv1aUpdateU32(h, #rec.normPath)
		h = fnv1aUpdateString(h, rec.normPath)
		h = fnv1aUpdateU32(h, rec.length)
		h = fnv1aUpdateU32(h, rec.fnv1a32)
		table.insert(mountedPaths, rec.normPath)
	end

	return {
		magic = SKYVFS_MAGIC,
		version = SKYVFS_VERSION,
		entryCount = #staged,
		totalBytes = totalBytes,
		manifestDigestFnv1a = h,
		mountedPaths = mountedPaths,
	}
end

return AssetVfsLoader
