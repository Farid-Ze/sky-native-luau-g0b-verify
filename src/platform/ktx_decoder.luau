--!strict
--!native
--!optimize 2

--[[
	src/platform/ktx_decoder.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Deterministic pure-Luau Khronos `KTX 11` + Data Format Specification v1.3 ETC2 / EAC / RGBA8
	software texture decoder producing tightly packed row-major `RGBA8` buffers (`width * height * 4` B)
	for Roblox `EditableImage:WritePixelsBuffer`.

	Supported `glInternalFormat` codes (100% of Sky 0.35.2's 716 real `.ktx` textures):
	  - `0x9274` (`GL_COMPRESSED_RGB8_ETC2`) & `0x9275` (`GL_COMPRESSED_SRGB8_ETC2`)
	  - `0x9276` (`GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2`) & `0x9277` (`SRGB8_PUNCHTHROUGH_ALPHA1_ETC2`)
	  - `0x9278` (`GL_COMPRESSED_RGBA8_ETC2_EAC`) & `0x9279` (`GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC`)
	  - `0x9270` (`GL_COMPRESSED_R11_EAC`)
	  - `0x8058` (`GL_RGBA8`) & `0x8C43` (`GL_SRGB8_ALPHA8`)

	Permanent Scenario B Lock:
	  - ZERO placeholder/constant-color fallback buffers.
	  - ASTC (`0x93B0..0x93DD`), truncated buffers, bad magic/endianness, or unknown formats
	    fail closed with explicit `FAIL_CLOSED_TERBATAS_KTX_*` errors.
	  - ZERO Roblox globals, ZERO host `math.random` / `os.*` / `io.*` / `@lune/*`.
]]

local Int64 = require("../vm/int64")

export type KtxHeader = {
	endianness: number,
	glType: number,
	glTypeSize: number,
	glFormat: number,
	glInternalFormat: number,
	glBaseInternalFormat: number,
	pixelWidth: number,
	pixelHeight: number,
	pixelDepth: number,
	numberOfArrayElements: number,
	numberOfFaces: number,
	numberOfMipmapLevels: number,
	bytesOfKeyValueData: number,
	isSrgb: boolean,
}

export type DecodedKtxImage = {
	width: number,
	height: number,
	mipLevel: number,
	glInternalFormat: number,
	isSrgb: boolean,
	rgba8Buffer: buffer,
	rgba8Bytes: number,
	pixelDigestFnv1a: number,
}

local KTX11_MAGIC = "\171KTX 11\187\r\n\26\n"
local KTX11_ENDIAN_LE = 0x04030201
local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193

local GL_RGBA8 = 0x8058
local GL_SRGB8_ALPHA8 = 0x8C43
local GL_COMPRESSED_R11_EAC = 0x9270
local GL_COMPRESSED_RGB8_ETC2 = 0x9274
local GL_COMPRESSED_SRGB8_ETC2 = 0x9275
local GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2 = 0x9276
local GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2 = 0x9277
local GL_COMPRESSED_RGBA8_ETC2_EAC = 0x9278
local GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC = 0x9279

-- Khronos ETC1/ETC2 intensity modifier table (8 tables x 4 entries indexed by (msb<<1)|lsb)
-- Index mapping: 0=(0,0) +small, 1=(0,1) +large, 2=(1,0) -small, 3=(1,1) -large
local ETC1_MOD: { { number } } = {
	{ 2, 8, -2, -8 },
	{ 5, 17, -5, -17 },
	{ 9, 29, -9, -29 },
	{ 13, 42, -13, -42 },
	{ 18, 60, -18, -60 },
	{ 24, 80, -24, -80 },
	{ 33, 106, -33, -106 },
	{ 47, 183, -47, -183 },
}

-- Khronos ETC2 punchthrough (opaque=0) modifier table
local ETC2_PT_MOD: { { number } } = {
	{ 0, 8, 0, -8 },
	{ 0, 17, 0, -17 },
	{ 0, 29, 0, -29 },
	{ 0, 42, 0, -42 },
	{ 0, 60, 0, -60 },
	{ 0, 80, 0, -80 },
	{ 0, 106, 0, -106 },
	{ 0, 183, 0, -183 },
}

-- Khronos ETC2 T-mode / H-mode distance table (8 entries)
local ETC2_DIST: { number } = { 3, 6, 11, 16, 23, 32, 41, 64 }

-- Khronos EAC 16x8 signed modifier table (1-based Lua indexing)
local EAC_MOD: { { number } } = {
	{ -3, -6, -9, -15, 2, 5, 8, 14 },
	{ -3, -7, -10, -13, 2, 6, 9, 12 },
	{ -2, -5, -8, -13, 1, 4, 7, 12 },
	{ -2, -4, -6, -13, 1, 3, 5, 12 },
	{ -3, -6, -8, -12, 2, 5, 7, 11 },
	{ -3, -7, -9, -11, 2, 6, 8, 10 },
	{ -4, -7, -8, -11, 3, 6, 7, 10 },
	{ -3, -5, -8, -11, 2, 4, 7, 10 },
	{ -2, -6, -8, -10, 1, 5, 7, 9 },
	{ -2, -5, -8, -10, 1, 4, 7, 9 },
	{ -2, -4, -8, -10, 1, 3, 7, 9 },
	{ -2, -5, -7, -10, 1, 4, 6, 9 },
	{ -2, -3, -6, -10, 1, 2, 5, 9 },
	{ -1, -2, -3, -10, 0, 1, 2, 9 },
	{ -4, -6, -8, -9, 3, 5, 7, 8 },
	{ -3, -5, -7, -9, 2, 4, 6, 8 },
}

local KtxDecoder = {}
KtxDecoder.MAX_EDITABLE_IMAGE_DIM = 1024
KtxDecoder.GL_RGBA8 = GL_RGBA8
KtxDecoder.GL_SRGB8_ALPHA8 = GL_SRGB8_ALPHA8
KtxDecoder.GL_COMPRESSED_R11_EAC = GL_COMPRESSED_R11_EAC
KtxDecoder.GL_COMPRESSED_RGB8_ETC2 = GL_COMPRESSED_RGB8_ETC2
KtxDecoder.GL_COMPRESSED_SRGB8_ETC2 = GL_COMPRESSED_SRGB8_ETC2
KtxDecoder.GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2 = GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2
KtxDecoder.GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2 = GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2
KtxDecoder.GL_COMPRESSED_RGBA8_ETC2_EAC = GL_COMPRESSED_RGBA8_ETC2_EAC
KtxDecoder.GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC = GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC

local function clamp255(v: number): number
	if v < 0 then
		return 0
	elseif v > 255 then
		return 255
	end
	return v
end

local function clamp2047(v: number): number
	if v < 0 then
		return 0
	elseif v > 2047 then
		return 2047
	end
	return v
end

local function signExt3(v: number): number
	if v >= 4 then
		return v - 8
	end
	return v
end

local function expand4(v: number): number
	return bit32.bor(bit32.lshift(v, 4), v)
end

local function expand5(v: number): number
	return bit32.bor(bit32.lshift(v, 3), bit32.rshift(v, 2))
end

local function expand6(v: number): number
	return bit32.bor(bit32.lshift(v, 2), bit32.rshift(v, 4))
end

local function expand7(v: number): number
	return bit32.bor(bit32.lshift(v, 1), bit32.rshift(v, 6))
end

local function readBE32(b: buffer, off: number): number
	return bit32.bor(
		bit32.lshift(buffer.readu8(b, off), 24),
		bit32.lshift(buffer.readu8(b, off + 1), 16),
		bit32.lshift(buffer.readu8(b, off + 2), 8),
		buffer.readu8(b, off + 3)
	)
end

local function fnv1aBuffer(b: buffer, len: number): number
	local h = FNV1A_OFFSET
	for i = 0, len - 1 do
		h = Int64.mul32(bit32.bxor(h, buffer.readu8(b, i)), FNV1A_PRIME)
	end
	return h
end

local function isSrgbFormat(fmt: number): boolean
	return fmt == GL_SRGB8_ALPHA8
		or fmt == GL_COMPRESSED_SRGB8_ETC2
		or fmt == GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2
		or fmt == GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC
end

local function formatBlockBytes(fmt: number): number
	if fmt == GL_COMPRESSED_RGB8_ETC2
		or fmt == GL_COMPRESSED_SRGB8_ETC2
		or fmt == GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2
		or fmt == GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2
		or fmt == GL_COMPRESSED_R11_EAC
	then
		return 8
	elseif fmt == GL_COMPRESSED_RGBA8_ETC2_EAC or fmt == GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC then
		return 16
	elseif fmt == GL_RGBA8 or fmt == GL_SRGB8_ALPHA8 then
		return 0
	elseif fmt >= 0x93B0 and fmt <= 0x93DD then
		error(string.format("FAIL_CLOSED_TERBATAS_KTX_ASTC_UNSUPPORTED: glInternalFormat=0x%04X", fmt))
	else
		error(string.format("FAIL_CLOSED_TERBATAS_KTX_UNSUPPORTED_FORMAT: glInternalFormat=0x%04X", fmt))
	end
end

function KtxDecoder.parseHeader(ktxBuf: buffer): KtxHeader
	local totalLen = buffer.len(ktxBuf)
	if totalLen < 64 then
		error(string.format("FAIL_CLOSED_TERBATAS_KTX_TRUNCATED_HEADER: len=%d", totalLen))
	end
	if buffer.readstring(ktxBuf, 0, 12) ~= KTX11_MAGIC then
		error("FAIL_CLOSED_TERBATAS_KTX_BAD_MAGIC")
	end
	local endianness = buffer.readu32(ktxBuf, 12)
	if endianness ~= KTX11_ENDIAN_LE then
		error(string.format("FAIL_CLOSED_TERBATAS_KTX_BAD_ENDIANNESS: 0x%08X", endianness))
	end
	local glType = buffer.readu32(ktxBuf, 16)
	local glTypeSize = buffer.readu32(ktxBuf, 20)
	local glFormat = buffer.readu32(ktxBuf, 24)
	local glInternalFormat = buffer.readu32(ktxBuf, 28)
	local glBaseInternalFormat = buffer.readu32(ktxBuf, 32)
	local pw = buffer.readu32(ktxBuf, 36)
	local ph = buffer.readu32(ktxBuf, 40)
	local pd = buffer.readu32(ktxBuf, 44)
	local nArr = buffer.readu32(ktxBuf, 48)
	local nFaces = buffer.readu32(ktxBuf, 52)
	local nMips = buffer.readu32(ktxBuf, 56)
	local kvBytes = buffer.readu32(ktxBuf, 60)

	if pw < 1 or ph < 1 or pw > 16384 or ph > 16384 then
		error(string.format("FAIL_CLOSED_TERBATAS_KTX_INVALID_DIMS: %dx%d", pw, ph))
	end
	if pd > 1 or nArr > 1 or nFaces ~= 1 then
		error(
			string.format(
				"FAIL_CLOSED_TERBATAS_KTX_UNSUPPORTED_TEXTURE_TARGET: depth=%d array=%d faces=%d",
				pd,
				nArr,
				nFaces
			)
		)
	end
	if 64 + kvBytes > totalLen then
		error(string.format("FAIL_CLOSED_TERBATAS_KTX_TRUNCATED_KV: kv=%d len=%d", kvBytes, totalLen))
	end
	local _ = formatBlockBytes(glInternalFormat)
	return {
		endianness = endianness,
		glType = glType,
		glTypeSize = glTypeSize,
		glFormat = glFormat,
		glInternalFormat = glInternalFormat,
		glBaseInternalFormat = glBaseInternalFormat,
		pixelWidth = pw,
		pixelHeight = ph,
		pixelDepth = pd,
		numberOfArrayElements = nArr,
		numberOfFaces = nFaces,
		numberOfMipmapLevels = if nMips == 0 then 1 else nMips,
		bytesOfKeyValueData = kvBytes,
		isSrgb = isSrgbFormat(glInternalFormat),
	}
end

-- Decodes one 8-byte ETC2 RGB8 (or punchthrough alpha1) block into `out` at block origin (bx, by).
local function decodeEtc2RgbBlock(
	src: buffer,
	blkOff: number,
	out: buffer,
	width: number,
	height: number,
	bx: number,
	by: number,
	punchthrough: boolean,
	writeAlpha: boolean
)
	local hi = readBE32(src, blkOff)
	local lo = readBE32(src, blkOff + 4)

	local diffOrOpaque = bit32.extract(hi, 1, 1)
	local flipBit = bit32.extract(hi, 0, 1)

	local r5 = bit32.extract(hi, 27, 5)
	local dr = signExt3(bit32.extract(hi, 24, 3))
	local g5 = bit32.extract(hi, 19, 5)
	local dg = signExt3(bit32.extract(hi, 16, 3))
	local b5 = bit32.extract(hi, 11, 5)
	local db = signExt3(bit32.extract(hi, 8, 3))

	local checkEtc2Modes = punchthrough or (diffOrOpaque == 1)
	local rSum = r5 + dr
	local gSum = g5 + dg
	local bSum = b5 + db

	-- 1. T-mode (R overflow)
	if checkEtc2Modes and (rSum < 0 or rSum > 31) then
		local r1 = expand4(bit32.bor(bit32.lshift(bit32.extract(hi, 27, 2), 2), bit32.extract(hi, 24, 2)))
		local g1 = expand4(bit32.extract(hi, 20, 4))
		local b1 = expand4(bit32.extract(hi, 16, 4))
		local r2 = expand4(bit32.extract(hi, 12, 4))
		local g2 = expand4(bit32.extract(hi, 8, 4))
		local b2 = expand4(bit32.extract(hi, 4, 4))
		local dIdx = bit32.bor(bit32.lshift(bit32.extract(hi, 2, 2), 1), bit32.extract(hi, 0, 1))
		local dist = ETC2_DIST[dIdx + 1]
		local pR0, pG0, pB0 = r1, g1, b1
		local pR1, pG1, pB1 = clamp255(r2 + dist), clamp255(g2 + dist), clamp255(b2 + dist)
		local pR2, pG2, pB2 = r2, g2, b2
		local pR3, pG3, pB3 = clamp255(r2 - dist), clamp255(g2 - dist), clamp255(b2 - dist)
		local ptTransparent = punchthrough and (diffOrOpaque == 0)

		for px = 0, 3 do
			local x = bx + px
			if x < width then
				local baseIdx = px * 4
				for py = 0, 3 do
					local y = by + py
					if y < height then
						local pi = baseIdx + py
						local msb = bit32.extract(lo, 16 + pi, 1)
						local lsb = bit32.extract(lo, pi, 1)
						local ci = bit32.bor(bit32.lshift(msb, 1), lsb)
						local dst = (y * width + x) * 4
						if ptTransparent and ci == 2 then
							buffer.writeu8(out, dst + 0, 0)
							buffer.writeu8(out, dst + 1, 0)
							buffer.writeu8(out, dst + 2, 0)
							if writeAlpha then
								buffer.writeu8(out, dst + 3, 0)
							end
						else
							local cr, cg, cb
							if ci == 0 then
								cr, cg, cb = pR0, pG0, pB0
							elseif ci == 1 then
								cr, cg, cb = pR1, pG1, pB1
							elseif ci == 2 then
								cr, cg, cb = pR2, pG2, pB2
							else
								cr, cg, cb = pR3, pG3, pB3
							end
							buffer.writeu8(out, dst + 0, cr)
							buffer.writeu8(out, dst + 1, cg)
							buffer.writeu8(out, dst + 2, cb)
							if writeAlpha then
								buffer.writeu8(out, dst + 3, 255)
							end
						end
					end
				end
			end
		end
		return
	end

	-- 2. H-mode (G overflow)
	if checkEtc2Modes and (gSum < 0 or gSum > 31) then
		local r1 = expand4(bit32.extract(hi, 27, 4))
		local g1 = expand4(bit32.bor(bit32.lshift(bit32.extract(hi, 24, 3), 1), bit32.extract(hi, 20, 1)))
		local b1 = expand4(bit32.bor(bit32.lshift(bit32.extract(hi, 19, 1), 3), bit32.extract(hi, 15, 3)))
		local r2 = expand4(bit32.extract(hi, 11, 4))
		local g2 = expand4(bit32.extract(hi, 7, 4))
		local b2 = expand4(bit32.extract(hi, 3, 4))
		local c1Val = r1 * 65536 + g1 * 256 + b1
		local c2Val = r2 * 65536 + g2 * 256 + b2
		local dIdx = bit32.bor(
			bit32.lshift(bit32.extract(hi, 2, 1), 2),
			bit32.lshift(bit32.extract(hi, 0, 1), 1),
			if c1Val >= c2Val then 1 else 0
		)
		local dist = ETC2_DIST[dIdx + 1]
		local pR0, pG0, pB0 = clamp255(r1 + dist), clamp255(g1 + dist), clamp255(b1 + dist)
		local pR1, pG1, pB1 = clamp255(r1 - dist), clamp255(g1 - dist), clamp255(b1 - dist)
		local pR2, pG2, pB2 = clamp255(r2 + dist), clamp255(g2 + dist), clamp255(b2 + dist)
		local pR3, pG3, pB3 = clamp255(r2 - dist), clamp255(g2 - dist), clamp255(b2 - dist)
		local ptTransparent = punchthrough and (diffOrOpaque == 0)

		for px = 0, 3 do
			local x = bx + px
			if x < width then
				local baseIdx = px * 4
				for py = 0, 3 do
					local y = by + py
					if y < height then
						local pi = baseIdx + py
						local msb = bit32.extract(lo, 16 + pi, 1)
						local lsb = bit32.extract(lo, pi, 1)
						local ci = bit32.bor(bit32.lshift(msb, 1), lsb)
						local dst = (y * width + x) * 4
						if ptTransparent and ci == 2 then
							buffer.writeu8(out, dst + 0, 0)
							buffer.writeu8(out, dst + 1, 0)
							buffer.writeu8(out, dst + 2, 0)
							if writeAlpha then
								buffer.writeu8(out, dst + 3, 0)
							end
						else
							local cr, cg, cb
							if ci == 0 then
								cr, cg, cb = pR0, pG0, pB0
							elseif ci == 1 then
								cr, cg, cb = pR1, pG1, pB1
							elseif ci == 2 then
								cr, cg, cb = pR2, pG2, pB2
							else
								cr, cg, cb = pR3, pG3, pB3
							end
							buffer.writeu8(out, dst + 0, cr)
							buffer.writeu8(out, dst + 1, cg)
							buffer.writeu8(out, dst + 2, cb)
							if writeAlpha then
								buffer.writeu8(out, dst + 3, 255)
							end
						end
					end
				end
			end
		end
		return
	end

	-- 3. Planar mode (B overflow)
	if checkEtc2Modes and (bSum < 0 or bSum > 31) then
		local ro = expand6(bit32.extract(hi, 25, 6))
		local go = expand7(bit32.bor(bit32.lshift(bit32.extract(hi, 24, 1), 6), bit32.extract(hi, 17, 6)))
		local bo = expand6(
			bit32.bor(
				bit32.lshift(bit32.extract(hi, 16, 1), 5),
				bit32.lshift(bit32.extract(hi, 11, 2), 3),
				bit32.extract(hi, 7, 3)
			)
		)
		local rh = expand6(bit32.bor(bit32.lshift(bit32.extract(hi, 2, 5), 1), bit32.extract(hi, 0, 1)))
		local gh = expand7(bit32.extract(lo, 25, 7))
		local bh = expand6(bit32.extract(lo, 19, 6))
		local rv = expand6(bit32.extract(lo, 13, 6))
		local gv = expand7(bit32.extract(lo, 6, 7))
		local bv = expand6(bit32.extract(lo, 0, 6))

		local drH = rh - ro
		local dgH = gh - go
		local dbH = bh - bo
		local drV = rv - ro
		local dgV = gv - go
		local dbV = bv - bo
		local baseR = 4 * ro + 2
		local baseG = 4 * go + 2
		local baseB = 4 * bo + 2

		for px = 0, 3 do
			local x = bx + px
			if x < width then
				for py = 0, 3 do
					local y = by + py
					if y < height then
						local dst = (y * width + x) * 4
						buffer.writeu8(out, dst + 0, clamp255((px * drH + py * drV + baseR) // 4))
						buffer.writeu8(out, dst + 1, clamp255((px * dgH + py * dgV + baseG) // 4))
						buffer.writeu8(out, dst + 2, clamp255((px * dbH + py * dbV + baseB) // 4))
						if writeAlpha then
							buffer.writeu8(out, dst + 3, 255)
						end
					end
				end
			end
		end
		return
	end

	-- 4. Individual (diffBit=0, non-punchthrough) or Differential (diffBit=1 or punchthrough)
	local r1, g1, b1, r2, g2, b2
	if checkEtc2Modes then
		r1 = expand5(r5)
		g1 = expand5(g5)
		b1 = expand5(b5)
		r2 = expand5(rSum)
		g2 = expand5(gSum)
		b2 = expand5(bSum)
	else
		r1 = expand4(bit32.extract(hi, 28, 4))
		r2 = expand4(bit32.extract(hi, 24, 4))
		g1 = expand4(bit32.extract(hi, 20, 4))
		g2 = expand4(bit32.extract(hi, 16, 4))
		b1 = expand4(bit32.extract(hi, 12, 4))
		b2 = expand4(bit32.extract(hi, 8, 4))
	end

	local cw1 = bit32.extract(hi, 5, 3) + 1
	local cw2 = bit32.extract(hi, 2, 3) + 1
	local usePtMod = punchthrough and (diffOrOpaque == 0)
	local modTbl1 = if usePtMod then ETC2_PT_MOD[cw1] else ETC1_MOD[cw1]
	local modTbl2 = if usePtMod then ETC2_PT_MOD[cw2] else ETC1_MOD[cw2]

	for px = 0, 3 do
		local x = bx + px
		if x < width then
			local baseIdx = px * 4
			for py = 0, 3 do
				local y = by + py
				if y < height then
					local pi = baseIdx + py
					local msb = bit32.extract(lo, 16 + pi, 1)
					local lsb = bit32.extract(lo, pi, 1)
					local ci = bit32.bor(bit32.lshift(msb, 1), lsb)
					local dst = (y * width + x) * 4
					if usePtMod and ci == 2 then
						buffer.writeu8(out, dst + 0, 0)
						buffer.writeu8(out, dst + 1, 0)
						buffer.writeu8(out, dst + 2, 0)
						if writeAlpha then
							buffer.writeu8(out, dst + 3, 0)
						end
					else
						local useFirst = if flipBit == 0 then (px < 2) else (py < 2)
						local delta = if useFirst then modTbl1[ci + 1] else modTbl2[ci + 1]
						if useFirst then
							buffer.writeu8(out, dst + 0, clamp255(r1 + delta))
							buffer.writeu8(out, dst + 1, clamp255(g1 + delta))
							buffer.writeu8(out, dst + 2, clamp255(b1 + delta))
						else
							buffer.writeu8(out, dst + 0, clamp255(r2 + delta))
							buffer.writeu8(out, dst + 1, clamp255(g2 + delta))
							buffer.writeu8(out, dst + 2, clamp255(b2 + delta))
						end
						if writeAlpha then
							buffer.writeu8(out, dst + 3, 255)
						end
					end
				end
			end
		end
	end
end

-- Decodes one 8-byte EAC block:
--   `r11Mode = false`: 8-bit alpha channel written to `out[dst + 3]`.
--   `r11Mode = true` : 11-bit unsigned R11 written as RGBA8 `(R, 0, 0, 255)`.
local function decodeEacBlock(
	src: buffer,
	blkOff: number,
	out: buffer,
	width: number,
	height: number,
	bx: number,
	by: number,
	r11Mode: boolean
)
	local base = buffer.readu8(src, blkOff)
	local b1 = buffer.readu8(src, blkOff + 1)
	local mult = bit32.rshift(b1, 4)
	local tbl = EAC_MOD[bit32.band(b1, 0x0F) + 1]

	-- 48-bit index payload split into top 24 bits (pixels 0..7) and bottom 24 bits (pixels 8..15)
	local idxHi24 = bit32.bor(
		bit32.lshift(buffer.readu8(src, blkOff + 2), 16),
		bit32.lshift(buffer.readu8(src, blkOff + 3), 8),
		buffer.readu8(src, blkOff + 4)
	)
	local idxLo24 = bit32.bor(
		bit32.lshift(buffer.readu8(src, blkOff + 5), 16),
		bit32.lshift(buffer.readu8(src, blkOff + 6), 8),
		buffer.readu8(src, blkOff + 7)
	)

	for px = 0, 3 do
		local x = bx + px
		if x < width then
			local baseIdx = px * 4
			for py = 0, 3 do
				local y = by + py
				if y < height then
					local pi = baseIdx + py
					local code3: number
					if pi < 8 then
						code3 = bit32.extract(idxHi24, 21 - pi * 3, 3)
					else
						code3 = bit32.extract(idxLo24, 21 - (pi - 8) * 3, 3)
					end
					local mod = tbl[code3 + 1]
					local dst = (y * width + x) * 4
					if r11Mode then
						local val11: number
						if mult == 0 then
							val11 = clamp2047(base * 8 + 4 + mod)
						else
							val11 = clamp2047(base * 8 + 4 + mod * mult * 8)
						end
						local r8 = (val11 * 255 + 1023) // 2047
						buffer.writeu8(out, dst + 0, r8)
						buffer.writeu8(out, dst + 1, 0)
						buffer.writeu8(out, dst + 2, 0)
						buffer.writeu8(out, dst + 3, 255)
					else
						buffer.writeu8(out, dst + 3, clamp255(base + mod * mult))
					end
				end
			end
		end
	end
end

function KtxDecoder.decode(ktxBuf: buffer, allowMipDownselect: boolean?, maxDimOpt: number?): DecodedKtxImage
	local hdr = KtxDecoder.parseHeader(ktxBuf)
	local totalLen = buffer.len(ktxBuf)
	local fmt = hdr.glInternalFormat
	local blkBytes = formatBlockBytes(fmt)
	local maxDim = if maxDimOpt ~= nil then maxDimOpt else KtxDecoder.MAX_EDITABLE_IMAGE_DIM
	local downselect = allowMipDownselect == true

	local cursor = 64 + hdr.bytesOfKeyValueData
	local selMip = -1
	local selW = 0
	local selH = 0
	local selOff = 0
	local selSize = 0

	for mip = 0, hdr.numberOfMipmapLevels - 1 do
		if cursor + 4 > totalLen then
			error(string.format("FAIL_CLOSED_TERBATAS_KTX_TRUNCATED_MIP_HEADER: mip=%d", mip))
		end
		local imgSize = buffer.readu32(ktxBuf, cursor)
		local dataOff = cursor + 4
		if dataOff + imgSize > totalLen then
			error(
				string.format(
					"FAIL_CLOSED_TERBATAS_KTX_TRUNCATED_MIP_DATA: mip=%d off=%d size=%d len=%d",
					mip,
					dataOff,
					imgSize,
					totalLen
				)
			)
		end
		local mw = bit32.rshift(hdr.pixelWidth, mip)
		if mw < 1 then
			mw = 1
		end
		local mh = bit32.rshift(hdr.pixelHeight, mip)
		if mh < 1 then
			mh = 1
		end

		if selMip < 0 then
			if (not downselect) or (mw <= maxDim and mh <= maxDim) then
				selMip = mip
				selW = mw
				selH = mh
				selOff = dataOff
				selSize = imgSize
				break
			end
		end

		local pad = (4 - (imgSize % 4)) % 4
		cursor = dataOff + imgSize + pad
	end

	if selMip < 0 then
		error(
			string.format(
				"FAIL_CLOSED_TERBATAS_KTX_EXCEEDS_MAX_DIM: base=%dx%d mips=%d max=%d",
				hdr.pixelWidth,
				hdr.pixelHeight,
				hdr.numberOfMipmapLevels,
				maxDim
			)
		)
	end
	if selW > maxDim or selH > maxDim then
		error(
			string.format(
				"FAIL_CLOSED_TERBATAS_KTX_EXCEEDS_MAX_DIM: selected=%dx%d max=%d",
				selW,
				selH,
				maxDim
			)
		)
	end

	local outBytes = selW * selH * 4
	local out = buffer.create(outBytes)

	if blkBytes == 0 then
		-- Uncompressed GL_RGBA8 / GL_SRGB8_ALPHA8 (GL_UNPACK_ALIGNMENT = 4; selW * 4 is already 4-byte aligned)
		if selSize < outBytes then
			error(
				string.format(
					"FAIL_CLOSED_TERBATAS_KTX_TRUNCATED_RGBA8: need=%d got=%d",
					outBytes,
					selSize
				)
			)
		end
		buffer.copy(out, 0, ktxBuf, selOff, outBytes)
	else
		local blocksX = (selW + 3) // 4
		local blocksY = (selH + 3) // 4
		local expectedSize = blocksX * blocksY * blkBytes
		if selSize < expectedSize then
			error(
				string.format(
					"FAIL_CLOSED_TERBATAS_KTX_TRUNCATED_BLOCKS: need=%d got=%d",
					expectedSize,
					selSize
				)
			)
		end
		local isPt = fmt == GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2
			or fmt == GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2
		local isRgbaEac = fmt == GL_COMPRESSED_RGBA8_ETC2_EAC or fmt == GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC
		local isR11 = fmt == GL_COMPRESSED_R11_EAC

		local pOff = selOff
		for byIdx = 0, blocksY - 1 do
			local by = byIdx * 4
			for bxIdx = 0, blocksX - 1 do
				local bx = bxIdx * 4
				if isR11 then
					decodeEacBlock(ktxBuf, pOff, out, selW, selH, bx, by, true)
				elseif isRgbaEac then
					decodeEacBlock(ktxBuf, pOff, out, selW, selH, bx, by, false)
					decodeEtc2RgbBlock(ktxBuf, pOff + 8, out, selW, selH, bx, by, false, false)
				else
					decodeEtc2RgbBlock(ktxBuf, pOff, out, selW, selH, bx, by, isPt, true)
				end
				pOff += blkBytes
			end
		end
	end

	return {
		width = selW,
		height = selH,
		mipLevel = selMip,
		glInternalFormat = fmt,
		isSrgb = hdr.isSrgb,
		rgba8Buffer = out,
		rgba8Bytes = outBytes,
		pixelDigestFnv1a = fnv1aBuffer(out, outBytes),
	}
end

return KtxDecoder
