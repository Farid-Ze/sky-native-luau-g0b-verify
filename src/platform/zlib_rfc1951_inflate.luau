--!strict
--!native
--!optimize 2

--[[
	src/platform/zlib_rfc1951_inflate.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 59 Phase 2 (`G-3`): Bit-exact Pure-Luau RFC 1950 (zlib) + RFC 1951 (DEFLATE),
	IEEE 802.3 CRC-32, and RFC 1950 Adler-32. CWE-409 output cap enforced.
]]

export type ZlibResult = {
	ok: boolean, err: string?, data: buffer?, bytesOut: number,
	cmf: number, flg: number, adler32: number,
	blocksStored: number, blocksFixed: number, blocksDynamic: number,
}
type HuffTable = { counts: { number }, symbols: { number }, maxBits: number }

local ZlibInflate = {}
local DEFAULT_MAX_OUT = 64 * 1024 * 1024
local ADLER_MOD = 65521

local CRC32_TABLE: { number } = table.create(256, 0)
do
	for i = 0, 255 do
		local c = i
		for _ = 1, 8 do
			c = if bit32.band(c, 1) ~= 0 then bit32.bxor(bit32.rshift(c, 1), 0xEDB88320) else bit32.rshift(c, 1)
		end
		CRC32_TABLE[i + 1] = c
	end
end

function ZlibInflate.crc32(buf: buffer, offset: number, length: number, seed: number?): number
	local crc = bit32.bxor(seed or 0, 0xFFFFFFFF)
	local tbl = CRC32_TABLE
	for i = offset, offset + length - 1 do
		local idx = bit32.band(bit32.bxor(crc, buffer.readu8(buf, i)), 0xFF)
		crc = bit32.bxor(bit32.rshift(crc, 8), tbl[idx + 1])
	end
	return bit32.bxor(crc, 0xFFFFFFFF)
end

function ZlibInflate.adler32(buf: buffer, offset: number, length: number): number
	local s1, s2, pos, rem = 1, 0, offset, length
	while rem > 0 do
		local chunk = if rem > 5552 then 5552 else rem
		for i = pos, pos + chunk - 1 do
			s1 += buffer.readu8(buf, i)
			s2 += s1
		end
		s1 = s1 % ADLER_MOD; s2 = s2 % ADLER_MOD
		pos += chunk; rem -= chunk
	end
	return bit32.bor(bit32.lshift(s2, 16), s1)
end

local LEN_BASE: { number } = {
	3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
	35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
}
local LEN_EXTRA: { number } = {
	0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
	3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
}
local DIST_BASE: { number } = {
	1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
	257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
}
local DIST_EXTRA: { number } = {
	0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
	7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
}
local CL_ORDER: { number } = { 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 }

local function buildHuffTable(lengths: { number }, count: number, maxLen: number): (HuffTable?, string?)
	local counts = table.create(maxLen + 1, 0)
	local maxBits = 0
	for i = 1, count do
		local l = lengths[i]
		if l < 0 or l > maxLen then return nil, "BAD_HUFF_LENGTH" end
		if l > 0 then
			counts[l] += 1
			if l > maxBits then maxBits = l end
		end
	end
	if maxBits == 0 then return { counts = counts, symbols = {}, maxBits = 0 }, nil end
	local left = 1
	for bits = 1, maxBits do
		left = left * 2 - counts[bits]
		if left < 0 then return nil, "OVERSUBSCRIBED_HUFF_TREE" end
	end
	local offsets = table.create(maxLen + 1, 0)
	local total = 0
	for bits = 1, maxBits do offsets[bits] = total; total += counts[bits] end
	local symbols = table.create(total, 0)
	for sym = 0, count - 1 do
		local l = lengths[sym + 1]
		if l > 0 then
			local pos = offsets[l] + 1
			offsets[l] = pos; symbols[pos] = sym
		end
	end
	return { counts = counts, symbols = symbols, maxBits = maxBits }, nil
end

local FIXED_LIT_TABLE: HuffTable
local FIXED_DIST_TABLE: HuffTable
do
	local fl = table.create(288, 0)
	for i = 0, 143 do fl[i + 1] = 8 end
	for i = 144, 255 do fl[i + 1] = 9 end
	for i = 256, 279 do fl[i + 1] = 7 end
	for i = 280, 287 do fl[i + 1] = 8 end
	local tLit, errLit = buildHuffTable(fl, 288, 15)
	assert(tLit ~= nil, errLit or "fixed lit")
	FIXED_LIT_TABLE = tLit
	local tDist, errDist = buildHuffTable(table.create(32, 5), 32, 15)
	assert(tDist ~= nil, errDist or "fixed dist")
	FIXED_DIST_TABLE = tDist
end

local function makeFail(err: string, cmf: number, flg: number): ZlibResult
	return {
		ok = false, err = err, data = nil, bytesOut = 0, cmf = cmf, flg = flg,
		adler32 = 0, blocksStored = 0, blocksFixed = 0, blocksDynamic = 0,
	}
end

function ZlibInflate.inflateZlib(src: buffer, maxOutputBytes: number?): ZlibResult
	local srcLen = buffer.len(src)
	if srcLen < 6 then return makeFail("ZLIB_TRUNCATED_HEADER", 0, 0) end
	local cmf, flg = buffer.readu8(src, 0), buffer.readu8(src, 1)
	if bit32.band(cmf, 0x0F) ~= 8 or bit32.rshift(cmf, 4) > 7 then
		return makeFail("ZLIB_BAD_CM_OR_CINFO", cmf, flg)
	end
	if (cmf * 256 + flg) % 31 ~= 0 then return makeFail("ZLIB_BAD_FCHECK", cmf, flg) end
	if bit32.btest(flg, 0x20) then return makeFail("ZLIB_UNSUPPORTED_FDICT", cmf, flg) end
	local maxOut = maxOutputBytes or DEFAULT_MAX_OUT
	if maxOut < 0 then return makeFail("ZLIB_BAD_MAX_OUT", cmf, flg) end

	local payloadEnd = srcLen - 4
	local bytePos, bitBuf, bitCount = 2, 0, 0

	local function readBits(n: number): number
		while bitCount < n do
			if bytePos >= payloadEnd then return -1 end
			bitBuf = bit32.bor(bitBuf, bit32.lshift(buffer.readu8(src, bytePos), bitCount))
			bytePos += 1; bitCount += 8
		end
		local val = bit32.band(bitBuf, bit32.lshift(1, n) - 1)
		bitBuf = bit32.rshift(bitBuf, n); bitCount -= n
		return val
	end

	local function decodeSym(ht: HuffTable): number
		local counts, symbols, maxBits = ht.counts, ht.symbols, ht.maxBits
		local code, first, index = 0, 0, 0
		for bits = 1, maxBits do
			if bitCount == 0 then
				if bytePos >= payloadEnd then return -1 end
				bitBuf = buffer.readu8(src, bytePos); bytePos += 1; bitCount = 8
			end
			code = code * 2 + bit32.band(bitBuf, 1)
			bitBuf = bit32.rshift(bitBuf, 1); bitCount -= 1
			local cnt = counts[bits]
			if code - cnt < first then return symbols[index + (code - first) + 1] end
			index += cnt; first = (first + cnt) * 2
		end
		return -1
	end

	local outCap = srcLen * 4
	if outCap < 4096 then outCap = 4096 end
	if outCap > maxOut then outCap = maxOut end
	local outBuf = buffer.create(outCap)
	local outPos = 0

	local function ensureOut(needExtra: number): boolean
		local needed = outPos + needExtra
		if needed > maxOut then return false end
		if needed <= outCap then return true end
		local nextCap = if outCap < 64 then 64 else outCap
		while nextCap < needed do nextCap = nextCap * 2 end
		if nextCap > maxOut then nextCap = maxOut end
		local nb = buffer.create(nextCap)
		if outPos > 0 then buffer.copy(nb, 0, outBuf, 0, outPos) end
		outBuf = nb; outCap = nextCap
		return true
	end

	local blocksStored, blocksFixed, blocksDynamic, bfinal = 0, 0, 0, 0
	while bfinal == 0 do
		bfinal = readBits(1)
		local btype = readBits(2)
		if bfinal < 0 or btype < 0 then return makeFail("DEFLATE_EOF_IN_BLOCK_HEADER", cmf, flg) end
		if btype == 0 then
			bitBuf = 0; bitCount = 0
			if bytePos + 4 > payloadEnd then return makeFail("DEFLATE_STORED_TRUNCATED_LEN", cmf, flg) end
			local len, nlen = buffer.readu16(src, bytePos), buffer.readu16(src, bytePos + 2)
			bytePos += 4
			if bit32.bxor(len, nlen) ~= 0xFFFF then return makeFail("DEFLATE_STORED_NLEN_MISMATCH", cmf, flg) end
			if bytePos + len > payloadEnd then return makeFail("DEFLATE_STORED_TRUNCATED_DATA", cmf, flg) end
			if not ensureOut(len) then return makeFail("DEFLATE_MAX_OUTPUT_EXCEEDED", cmf, flg) end
			if len > 0 then buffer.copy(outBuf, outPos, src, bytePos, len); bytePos += len; outPos += len end
			blocksStored += 1
		elseif btype == 1 or btype == 2 then
			local litTable: HuffTable, distTable: HuffTable
			if btype == 1 then
				litTable = FIXED_LIT_TABLE; distTable = FIXED_DIST_TABLE; blocksFixed += 1
			else
				local hlit, hdist, hclen = readBits(5), readBits(5), readBits(4)
				if hlit < 0 or hdist < 0 or hclen < 0 then return makeFail("DEFLATE_DYN_HEADER_EOF", cmf, flg) end
				hlit += 257; hdist += 1; hclen += 4
				if hlit > 286 or hdist > 30 then return makeFail("DEFLATE_DYN_INVALID_COUNTS", cmf, flg) end
				local clLens = table.create(19, 0)
				for i = 1, hclen do
					local v = readBits(3)
					if v < 0 then return makeFail("DEFLATE_DYN_CL_EOF", cmf, flg) end
					clLens[CL_ORDER[i] + 1] = v
				end
				local clTable, clErr = buildHuffTable(clLens, 19, 7)
				if clTable == nil then return makeFail(clErr or "DEFLATE_BAD_CL_TREE", cmf, flg) end
				local totalCodes = hlit + hdist
				local allLens = table.create(totalCodes, 0)
				local idx = 1
				while idx <= totalCodes do
					local sym = decodeSym(clTable)
					if sym < 0 then return makeFail("DEFLATE_DYN_CODE_EOF", cmf, flg) end
					if sym < 16 then
						allLens[idx] = sym; idx += 1
					elseif sym == 16 then
						if idx == 1 then return makeFail("DEFLATE_DYN_RLE16_AT_START", cmf, flg) end
						local rep = readBits(2)
						if rep < 0 then return makeFail("DEFLATE_DYN_RLE16_EOF", cmf, flg) end
						rep += 3
						if idx + rep - 1 > totalCodes then return makeFail("DEFLATE_DYN_RLE_OVERFLOW", cmf, flg) end
						local prev = allLens[idx - 1]
						for _ = 1, rep do allLens[idx] = prev; idx += 1 end
					elseif sym == 17 or sym == 18 then
						local rep = readBits(if sym == 17 then 3 else 7)
						if rep < 0 then return makeFail("DEFLATE_DYN_RLE_EOF", cmf, flg) end
						rep += if sym == 17 then 3 else 11
						if idx + rep - 1 > totalCodes then return makeFail("DEFLATE_DYN_RLE_OVERFLOW", cmf, flg) end
						idx += rep
					else
						return makeFail("DEFLATE_DYN_BAD_CL_SYM", cmf, flg)
					end
				end
				local lt, ltErr = buildHuffTable(allLens, hlit, 15)
				if lt == nil or lt.maxBits == 0 then return makeFail(ltErr or "DEFLATE_BAD_LIT_TREE", cmf, flg) end
				local dLens = table.create(hdist, 0)
				for i = 1, hdist do dLens[i] = allLens[hlit + i] end
				local dt, dtErr = buildHuffTable(dLens, hdist, 15)
				if dt == nil then return makeFail(dtErr or "DEFLATE_BAD_DIST_TREE", cmf, flg) end
				litTable = lt; distTable = dt; blocksDynamic += 1
			end

			while true do
				local sym = decodeSym(litTable)
				if sym < 0 then return makeFail("DEFLATE_BAD_LIT_SYM", cmf, flg) end
				if sym < 256 then
					if not ensureOut(1) then return makeFail("DEFLATE_MAX_OUTPUT_EXCEEDED", cmf, flg) end
					buffer.writeu8(outBuf, outPos, sym); outPos += 1
				elseif sym == 256 then
					break
				elseif sym <= 285 then
					local lIdx = sym - 256
					local matchLen, lExtra = LEN_BASE[lIdx], LEN_EXTRA[lIdx]
					if lExtra > 0 then
						local eb = readBits(lExtra)
						if eb < 0 then return makeFail("DEFLATE_LEN_EXTRA_EOF", cmf, flg) end
						matchLen += eb
					end
					if distTable.maxBits == 0 then return makeFail("DEFLATE_EMPTY_DIST_TREE", cmf, flg) end
					local dSym = decodeSym(distTable)
					if dSym < 0 or dSym > 29 then return makeFail("DEFLATE_BAD_DIST_SYM", cmf, flg) end
					local dist, dExtra = DIST_BASE[dSym + 1], DIST_EXTRA[dSym + 1]
					if dExtra > 0 then
						local eb = readBits(dExtra)
						if eb < 0 then return makeFail("DEFLATE_DIST_EXTRA_EOF", cmf, flg) end
						dist += eb
					end
					if dist > outPos then return makeFail("DEFLATE_DIST_BEFORE_START", cmf, flg) end
					if not ensureOut(matchLen) then return makeFail("DEFLATE_MAX_OUTPUT_EXCEEDED", cmf, flg) end
					if dist >= matchLen then
						buffer.copy(outBuf, outPos, outBuf, outPos - dist, matchLen)
					else
						local srcOff = outPos - dist
						for k = 0, matchLen - 1 do
							buffer.writeu8(outBuf, outPos + k, buffer.readu8(outBuf, srcOff + k))
						end
					end
					outPos += matchLen
				else
					return makeFail("DEFLATE_RESERVED_LIT_SYM", cmf, flg)
				end
			end
		else
			return makeFail("DEFLATE_RESERVED_BTYPE_3", cmf, flg)
		end
	end

	local finalPos = bytePos - bit32.rshift(bitCount, 3)
	if finalPos ~= payloadEnd then return makeFail("ZLIB_TRAILING_BYTES_OR_TRUNCATED_ADLER", cmf, flg) end
	local storedAdler = bit32.bor(
		bit32.lshift(buffer.readu8(src, payloadEnd), 24),
		bit32.lshift(buffer.readu8(src, payloadEnd + 1), 16),
		bit32.lshift(buffer.readu8(src, payloadEnd + 2), 8),
		buffer.readu8(src, payloadEnd + 3)
	)
	local calcAdler = ZlibInflate.adler32(outBuf, 0, outPos)
	if calcAdler ~= storedAdler then return makeFail("ZLIB_ADLER32_MISMATCH", cmf, flg) end

	local finalBuf = outBuf
	if outPos ~= outCap then
		finalBuf = buffer.create(outPos)
		if outPos > 0 then buffer.copy(finalBuf, 0, outBuf, 0, outPos) end
	end
	return {
		ok = true, err = nil, data = finalBuf, bytesOut = outPos, cmf = cmf, flg = flg,
		adler32 = calcAdler, blocksStored = blocksStored, blocksFixed = blocksFixed, blocksDynamic = blocksDynamic,
	}
end

return ZlibInflate
