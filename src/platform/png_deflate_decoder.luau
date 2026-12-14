--!strict
--!native
--!optimize 2

--[[
	src/platform/png_deflate_decoder.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 59 Phase 2 (`G-3`): Bit-exact Pure-Luau RFC 2083 / W3C PNG-3 decoder -> RGBA8 buffer
	(re-exporting `inflateZlib`, `crc32`, `adler32` from `zlib_rfc1951_inflate`).
	Supports color types {0, 2, 3+PLTE/tRNS, 4, 6}, 8-bit depth, multi-IDAT, IEEE 802.3 CRC-32,
	exact IEND EOF, and all 5 scanline unfilters (None/Sub/Up/Average/Paeth).
]]

local ZlibInflate = require("./zlib_rfc1951_inflate")

export type ZlibResult = ZlibInflate.ZlibResult
export type PngDecodeResult = {
	ok: boolean, err: string?, width: number, height: number,
	bitDepth: number, colorType: number, idatChunkCount: number, chunkCount: number,
	adler32: number, filterCounts: { number },
	rgba8: buffer?, rgba8Bytes: number, rgba8Fnv1a32: number,
}

local PngDecoder = {}
PngDecoder.inflateZlib = ZlibInflate.inflateZlib
PngDecoder.crc32 = ZlibInflate.crc32
PngDecoder.adler32 = ZlibInflate.adler32

local MAX_DIM = 2048
local DEFAULT_MAX_PIXELS = 2048 * 2048

local function readBeU32(buf: buffer, off: number): number
	return bit32.bor(
		bit32.lshift(buffer.readu8(buf, off), 24),
		bit32.lshift(buffer.readu8(buf, off + 1), 16),
		bit32.lshift(buffer.readu8(buf, off + 2), 8),
		buffer.readu8(buf, off + 3)
	)
end

local function fnv1a32Buffer(buf: buffer, len: number): number
	local h = 0x811C9DC5
	for i = 0, len - 1 do
		h = bit32.bxor(h, buffer.readu8(buf, i))
		local lo = bit32.band(h, 0xFFFF)
		local hi = bit32.rshift(h, 16)
		local pLo = lo * 0x0193
		local pMid = hi * 0x0193 + lo * 0x0100 + bit32.rshift(pLo, 16)
		h = bit32.bor(bit32.lshift(bit32.band(pMid, 0xFFFF), 16), bit32.band(pLo, 0xFFFF))
	end
	return h
end

local function paethPredictor(a: number, b: number, c: number): number
	local p = a + b - c
	local pa = p - a; if pa < 0 then pa = -pa end
	local pb = p - b; if pb < 0 then pb = -pb end
	local pc = p - c; if pc < 0 then pc = -pc end
	if pa <= pb and pa <= pc then return a elseif pb <= pc then return b else return c end
end

local function makeFail(err: string): PngDecodeResult
	return {
		ok = false, err = err, width = 0, height = 0, bitDepth = 0, colorType = 0,
		idatChunkCount = 0, chunkCount = 0, adler32 = 0, filterCounts = { 0, 0, 0, 0, 0 },
		rgba8 = nil, rgba8Bytes = 0, rgba8Fnv1a32 = 0,
	}
end

function PngDecoder.decodePngToRgba8(src: buffer, maxPixels: number?): PngDecodeResult
	local srcLen = buffer.len(src)
	if srcLen < 33 then return makeFail("PNG_TRUNCATED") end
	if
		buffer.readu8(src, 0) ~= 0x89 or buffer.readu8(src, 1) ~= 0x50
		or buffer.readu8(src, 2) ~= 0x4E or buffer.readu8(src, 3) ~= 0x47
		or buffer.readu8(src, 4) ~= 0x0D or buffer.readu8(src, 5) ~= 0x0A
		or buffer.readu8(src, 6) ~= 0x1A or buffer.readu8(src, 7) ~= 0x0A
	then
		return makeFail("PNG_BAD_SIGNATURE")
	end

	local pixCap = maxPixels or DEFAULT_MAX_PIXELS
	local pos, chunkCount = 8, 0
	local sawIhdr, sawIend, idatStarted, idatEnded = false, false, false, false
	local width, height, bitDepth, colorType = 0, 0, 0, 0
	local plteOff, plteLen, trnsOff, trnsLen = -1, 0, -1, 0
	local idatOffsets: { number }, idatLengths: { number }, totalIdatBytes = {}, {}, 0

	while pos < srcLen do
		if pos + 12 > srcLen then return makeFail("PNG_TRUNCATED_CHUNK_HEADER") end
		local cLen = readBeU32(src, pos)
		local typeOff, dataOff = pos + 4, pos + 8
		if cLen > 0x7FFFFFFF or dataOff + cLen + 4 > srcLen then return makeFail("PNG_CHUNK_LEN_OUT_OF_BOUNDS") end
		if ZlibInflate.crc32(src, typeOff, 4 + cLen) ~= readBeU32(src, dataOff + cLen) then
			return makeFail("PNG_CHUNK_CRC32_MISMATCH")
		end
		local ctype = buffer.readstring(src, typeOff, 4)
		chunkCount += 1; pos = dataOff + cLen + 4

		if not sawIhdr then
			if ctype ~= "IHDR" or cLen ~= 13 then return makeFail("PNG_MISSING_OR_BAD_IHDR") end
			sawIhdr = true
			width = readBeU32(src, dataOff); height = readBeU32(src, dataOff + 4)
			bitDepth = buffer.readu8(src, dataOff + 8); colorType = buffer.readu8(src, dataOff + 9)
			local comp, filt, interlace = buffer.readu8(src, dataOff + 10), buffer.readu8(src, dataOff + 11), buffer.readu8(src, dataOff + 12)
			if width < 1 or width > MAX_DIM or height < 1 or height > MAX_DIM or width * height > pixCap then
				return makeFail("PNG_UNSUPPORTED_DIMENSIONS")
			end
			if bitDepth ~= 8 then return makeFail("PNG_UNSUPPORTED_BIT_DEPTH") end
			if colorType ~= 0 and colorType ~= 2 and colorType ~= 3 and colorType ~= 4 and colorType ~= 6 then
				return makeFail("PNG_UNSUPPORTED_COLOR_TYPE")
			end
			if comp ~= 0 or filt ~= 0 or interlace ~= 0 then return makeFail("PNG_UNSUPPORTED_HEADER_FLAGS") end
		elseif ctype == "IHDR" then
			return makeFail("PNG_DUPLICATE_IHDR")
		elseif ctype == "PLTE" then
			if idatStarted or cLen == 0 or cLen % 3 ~= 0 or cLen > 768 then return makeFail("PNG_INVALID_PLTE") end
			plteOff = dataOff; plteLen = cLen
		elseif ctype == "tRNS" then
			if idatStarted then return makeFail("PNG_TRNS_AFTER_IDAT") end
			trnsOff = dataOff; trnsLen = cLen
		elseif ctype == "IDAT" then
			if idatEnded then return makeFail("PNG_NON_CONTIGUOUS_IDAT") end
			idatStarted = true
			table.insert(idatOffsets, dataOff); table.insert(idatLengths, cLen)
			totalIdatBytes += cLen
		elseif ctype == "IEND" then
			if cLen ~= 0 then return makeFail("PNG_NON_EMPTY_IEND") end
			sawIend = true
			if pos ~= srcLen then return makeFail("PNG_TRAILING_BYTES_AFTER_IEND") end
			break
		else
			if idatStarted then idatEnded = true end
			if not bit32.btest(buffer.readu8(src, typeOff), 0x20) then
				return makeFail("PNG_UNKNOWN_CRITICAL_CHUNK_" .. ctype)
			end
		end
	end

	if not sawIhdr or not sawIend then return makeFail("PNG_MISSING_IEND") end
	if #idatOffsets == 0 or totalIdatBytes < 6 then return makeFail("PNG_MISSING_IDAT") end
	if colorType == 3 and plteOff < 0 then return makeFail("PNG_INDEXED_MISSING_PLTE") end

	local srcBpp = if colorType == 0 or colorType == 3 then 1 elseif colorType == 4 then 2 elseif colorType == 2 then 3 else 4
	local stride = width * srcBpp
	local expectedRaw = height * (1 + stride)

	local idatBuf = buffer.create(totalIdatBytes)
	local wCur = 0
	for i = 1, #idatOffsets do
		local cLen = idatLengths[i]
		if cLen > 0 then buffer.copy(idatBuf, wCur, src, idatOffsets[i], cLen); wCur += cLen end
	end

	local zRes = ZlibInflate.inflateZlib(idatBuf, expectedRaw)
	if not zRes.ok or zRes.data == nil then return makeFail("PNG_ZLIB_" .. (zRes.err or "ERROR")) end
	if zRes.bytesOut ~= expectedRaw then return makeFail("PNG_INFLATED_SIZE_MISMATCH") end
	local raw = zRes.data

	local unfilt = buffer.create(height * stride)
	local filterCounts: { number } = { 0, 0, 0, 0, 0 }
	for y = 0, height - 1 do
		local rowIn = y * (1 + stride)
		local ftype = buffer.readu8(raw, rowIn)
		if ftype > 4 then return makeFail("PNG_UNKNOWN_SCANLINE_FILTER") end
		filterCounts[ftype + 1] += 1
		local dstRow, prevRow, srcRow = y * stride, (y - 1) * stride, rowIn + 1

		if ftype == 0 then
			buffer.copy(unfilt, dstRow, raw, srcRow, stride)
		elseif ftype == 1 then
			for x = 0, stride - 1 do
				local a = if x >= srcBpp then buffer.readu8(unfilt, dstRow + x - srcBpp) else 0
				buffer.writeu8(unfilt, dstRow + x, bit32.band(buffer.readu8(raw, srcRow + x) + a, 0xFF))
			end
		elseif ftype == 2 then
			for x = 0, stride - 1 do
				local b = if y > 0 then buffer.readu8(unfilt, prevRow + x) else 0
				buffer.writeu8(unfilt, dstRow + x, bit32.band(buffer.readu8(raw, srcRow + x) + b, 0xFF))
			end
		elseif ftype == 3 then
			for x = 0, stride - 1 do
				local a = if x >= srcBpp then buffer.readu8(unfilt, dstRow + x - srcBpp) else 0
				local b = if y > 0 then buffer.readu8(unfilt, prevRow + x) else 0
				buffer.writeu8(unfilt, dstRow + x, bit32.band(buffer.readu8(raw, srcRow + x) + bit32.rshift(a + b, 1), 0xFF))
			end
		else
			for x = 0, stride - 1 do
				local a = if x >= srcBpp then buffer.readu8(unfilt, dstRow + x - srcBpp) else 0
				local b = if y > 0 then buffer.readu8(unfilt, prevRow + x) else 0
				local c = if y > 0 and x >= srcBpp then buffer.readu8(unfilt, prevRow + x - srcBpp) else 0
				buffer.writeu8(unfilt, dstRow + x, bit32.band(buffer.readu8(raw, srcRow + x) + paethPredictor(a, b, c), 0xFF))
			end
		end
	end

	local pixCount = width * height
	local rgbaBytes = pixCount * 4
	local rgba = buffer.create(rgbaBytes)
	if colorType == 6 then
		buffer.copy(rgba, 0, unfilt, 0, rgbaBytes)
	elseif colorType == 2 then
		local hasKey = (trnsOff >= 0 and trnsLen == 6)
		local keyR = if hasKey then buffer.readu8(src, trnsOff + 1) else -1
		local keyG = if hasKey then buffer.readu8(src, trnsOff + 3) else -1
		local keyB = if hasKey then buffer.readu8(src, trnsOff + 5) else -1
		for i = 0, pixCount - 1 do
			local s, d = i * 3, i * 4
			local r, g, b = buffer.readu8(unfilt, s), buffer.readu8(unfilt, s + 1), buffer.readu8(unfilt, s + 2)
			local a = if hasKey and r == keyR and g == keyG and b == keyB then 0 else 255
			buffer.writeu8(rgba, d, r); buffer.writeu8(rgba, d + 1, g); buffer.writeu8(rgba, d + 2, b); buffer.writeu8(rgba, d + 3, a)
		end
	elseif colorType == 0 then
		local hasKey = (trnsOff >= 0 and trnsLen == 2)
		local keyG = if hasKey then buffer.readu8(src, trnsOff + 1) else -1
		for i = 0, pixCount - 1 do
			local g, d = buffer.readu8(unfilt, i), i * 4
			local a = if hasKey and g == keyG then 0 else 255
			buffer.writeu8(rgba, d, g); buffer.writeu8(rgba, d + 1, g); buffer.writeu8(rgba, d + 2, g); buffer.writeu8(rgba, d + 3, a)
		end
	elseif colorType == 4 then
		for i = 0, pixCount - 1 do
			local s, d = i * 2, i * 4
			local g, a = buffer.readu8(unfilt, s), buffer.readu8(unfilt, s + 1)
			buffer.writeu8(rgba, d, g); buffer.writeu8(rgba, d + 1, g); buffer.writeu8(rgba, d + 2, g); buffer.writeu8(rgba, d + 3, a)
		end
	else
		local palEntries = plteLen // 3
		for i = 0, pixCount - 1 do
			local idx = buffer.readu8(unfilt, i)
			if idx >= palEntries then return makeFail("PNG_PALETTE_INDEX_OUT_OF_RANGE") end
			local po, d = plteOff + idx * 3, i * 4
			local a = if trnsOff >= 0 and idx < trnsLen then buffer.readu8(src, trnsOff + idx) else 255
			buffer.writeu8(rgba, d, buffer.readu8(src, po)); buffer.writeu8(rgba, d + 1, buffer.readu8(src, po + 1))
			buffer.writeu8(rgba, d + 2, buffer.readu8(src, po + 2)); buffer.writeu8(rgba, d + 3, a)
		end
	end

	return {
		ok = true, err = nil, width = width, height = height, bitDepth = bitDepth, colorType = colorType,
		idatChunkCount = #idatOffsets, chunkCount = chunkCount, adler32 = zRes.adler32,
		filterCounts = filterCounts, rgba8 = rgba, rgba8Bytes = rgbaBytes, rgba8Fnv1a32 = fnv1a32Buffer(rgba, rgbaBytes),
	}
end

return PngDecoder
