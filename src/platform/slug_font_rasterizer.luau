--!strict
--!native
--!optimize 2

--[[
	src/platform/slug_font_rasterizer.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (segregated from pure [EKSAK 1:1] core).
	Deterministic pure-Luau CPU parser & Eric Lengyel JCGT 2017 quadratic Bezier winding-number
	rasterizer (`0x2E74` root mask, `Float754.sqrtF64Bits`) for unmodified *Sky* `0.35.2` `.slug`
	v7.0 fonts (`'guls'`, `4LFH` fp16x4 curves, `2U61` u16x2 bands) and `FontDefs.lua`.
	Explicit Classification: `custom_gpu_shaders_available = false` (`[TERBATAS]`); zero Roblox
	globals, zero `lerp`, zero host math, zero `loadstring`, zero dummy glyphs.
]]

local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")

export type FontDefEntry = { name: string, slugVfsPath: string, sourceTtf: string, fontType: string, outline: boolean, locale: string }
export type ParsedFontDefs = { entries: { FontDefEntry }, byName: { [string]: FontDefEntry }, digestFnv1a: number }
export type SlugGlyphMetrics = {
	glyphIndex: number, xmin: number, ymin: number, xmax: number, ymax: number,
	bandLocX: number, bandLocY: number, vBandCount: number, hBandCount: number,
	bandScaleX: number, bandScaleY: number, advanceWidth: number,
}
export type ParsedSlugFont = {
	name: string, version: number, curveTexWidth: number, curveTexHeight: number, curveDataOffset: number,
	bandTexWidth: number, bandTexHeight: number, bandDataOffset: number,
	cmapMaxHighByte: number, cmapPageTableOffset: number, cmapEntriesOffset: number,
	glyphCount: number, glyphTableOffset: number, ascender: number, descender: number, lineGap: number,
	rawBuf: buffer, fontDigestFnv1a: number,
}
export type RasterizedGlyph = {
	codepoint: number, glyphIndex: number, width: number, height: number, advancePx: number,
	bearingXPx: number, bearingYPx: number, litPixelCount: number, rgba8Buffer: buffer, pixelDigestFnv1a: number,
}
export type AtlasGlyphRect = {
	codepoint: number, glyphIndex: number, offsetX: number, offsetY: number, sizeW: number, sizeH: number,
	advancePx: number, bearingXPx: number, bearingYPx: number, litPixelCount: number,
}
export type RasterizedGlyphAtlas = {
	custom_gpu_shaders_available: boolean, fontName: string, pixelHeight: number, width: number, height: number,
	glyphCount: number, glyphRects: { AtlasGlyphRect }, glyphRectsByCodepoint: { [number]: AtlasGlyphRect },
	rgba8Buffer: buffer, atlasDigestFnv1a: number,
}

local FNV1A_OFFSET, FNV1A_PRIME, FONT_HDR_BASE, MAX_ATLAS_DIM = 0x811C9DC5, 0x01000193, 0x50, 1024
local SLUG_MAGIC, SLUG_VER_70, SLUG_KIND_FNT = 0x736C7567, 0x00000700, 0x00746E66
local FMT_4LFH, FMT_2U61 = 0x484C4634, 0x31365532

local SlugFontRasterizer = {}
SlugFontRasterizer.CUSTOM_GPU_SHADERS_AVAILABLE = false
SlugFontRasterizer.MAX_ATLAS_DIM = MAX_ATLAS_DIM

local function fnvByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
end
local function fnvU32(h: number, v: number): number
	return fnvByte(fnvByte(fnvByte(fnvByte(h, v), bit32.rshift(v, 8)), bit32.rshift(v, 16)), bit32.rshift(v, 24))
end
local function fnvStr(h: number, s: string): number
	local c = h
	for i = 1, #s do c = fnvByte(c, string.byte(s, i)) end
	return c
end
local function fnvBuf(h: number, b: buffer, len: number): number
	local c = h
	for i = 0, len - 1 do c = fnvByte(c, buffer.readu8(b, i)) end
	return c
end
local function sqrtF64Exact(x: number): number
	if x <= 0 then return 0 end
	local lo, hi = Float754.f64ToBits(x)
	local rLo, rHi = Float754.sqrtF64Bits(lo, hi)
	return Float754.f64FromBits(rLo, rHi)
end
local function fp16ToF32(h: number): number
	local sign = bit32.lshift(bit32.band(h, 0x8000), 16)
	local exp = bit32.band(bit32.rshift(h, 10), 0x1F)
	local mant = bit32.band(h, 0x03FF)
	if exp == 0 then
		if mant == 0 then return Float754.f32FromBits(sign) end
		local e, m = 113, mant
		while bit32.band(m, 0x0400) == 0 do m = bit32.lshift(m, 1); e -= 1 end
		return Float754.f32FromBits(bit32.bor(sign, bit32.lshift(e, 23), bit32.lshift(bit32.band(m, 0x03FF), 13)))
	elseif exp == 31 then
		return 0.0
	end
	return Float754.f32FromBits(bit32.bor(sign, bit32.lshift(exp + 112, 23), bit32.lshift(mant, 13)))
end
local function clamp01(v: number): number
	return if v < 0.0 then 0.0 elseif v > 1.0 then 1.0 else v
end
local function calcRootCode(y1: number, y2: number, y3: number): number
	local shift = (if y3 < 0.0 then 4 else 0) + (if y2 < 0.0 then 2 else 0) + (if y1 < 0.0 then 1 else 0)
	return bit32.band(bit32.rshift(0x2E74, shift), 0x0101)
end
local function solveHorizPoly(p1x: number, p1y: number, p2x: number, p2y: number, p3x: number, p3y: number): (number, number)
	local ax, ay, bx, by = p1x - 2.0 * p2x + p3x, p1y - 2.0 * p2y + p3y, p1x - p2x, p1y - p2y
	local t1: number
	local t2: number
	if math.abs(ay) < (1.0 / 65536.0) then
		t1 = if math.abs(by) > 1e-12 then p1y / (2.0 * by) else 0.0
		t2 = t1
	else
		local ra, disc = 1.0 / ay, by * by - ay * p1y
		local d = if disc > 0.0 then sqrtF64Exact(disc) else 0.0
		t1, t2 = (by - d) * ra, (by + d) * ra
	end
	return (ax * t1 - 2.0 * bx) * t1 + p1x, (ax * t2 - 2.0 * bx) * t2 + p1x
end

function SlugFontRasterizer.parseFontDefsLua(src: string): ParsedFontDefs
	if #src == 0 then error("ERR_FONTDEFS_EMPTY: FontDefs.lua source is empty") end
	local entries: { FontDefEntry } = {}
	local byName: { [string]: FontDefEntry } = {}
	local h, pos, n = FNV1A_OFFSET, 1, #src
	while pos <= n do
		local s1, e1, name, body = string.find(src, 'resource%s+"SlugFont"%s+"([^"]+)"%s*(%b{})', pos)
		if s1 == nil or e1 == nil or name == nil or body == nil then break end
		pos = e1 + 1
		local entry: FontDefEntry = {
			name = name, slugVfsPath = "Data/Fonts/Bin/" .. name .. ".slug",
			sourceTtf = string.match(body, 'source%s*=%s*"([^"]+)"') or "",
			fontType = string.match(body, 'type%s*=%s*"([^"]+)"') or "",
			outline = string.match(body, "outline%s*=%s*(true)") ~= nil,
			locale = string.match(body, 'locale%s*=%s*"([^"]+)"') or "",
		}
		table.insert(entries, entry); byName[name] = entry
		h = fnvStr(fnvStr(h, name), entry.slugVfsPath)
	end
	return { entries = entries, byName = byName, digestFnv1a = fnvU32(h, #entries) }
end

function SlugFontRasterizer.parseSlugFont(rawBuf: buffer, fontNameOpt: string?): ParsedSlugFont
	local totalLen = buffer.len(rawBuf)
	if totalLen < 0x70 then error(string.format("ERR_SLUG_TRUNCATED: len=%d < 112", totalLen)) end
	local magic, ver, kind = buffer.readu32(rawBuf, 0), buffer.readu32(rawBuf, 4), buffer.readu32(rawBuf, 8)
	if magic ~= SLUG_MAGIC or kind ~= SLUG_KIND_FNT then error(string.format("ERR_SLUG_BAD_MAGIC: 0x%08X", magic)) end
	if ver ~= SLUG_VER_70 then error(string.format("ERR_SLUG_UNSUPPORTED_VERSION: 0x%08X", ver)) end
	local cFmt, cW, cH, cOff = buffer.readu32(rawBuf, 0x20), buffer.readu32(rawBuf, 0x24), buffer.readu32(rawBuf, 0x28), buffer.readu32(rawBuf, 0x34)
	local bFmt, bW, bH, bOff = buffer.readu32(rawBuf, 0x38), buffer.readu32(rawBuf, 0x3C), buffer.readu32(rawBuf, 0x40), buffer.readu32(rawBuf, 0x4C)
	if cFmt ~= FMT_4LFH or bFmt ~= FMT_2U61 or cW ~= 4096 or bW ~= 4096 then error("ERR_SLUG_BAD_MAGIC: texture format") end
	if cOff + cW * cH * 8 > totalLen or bOff + bW * bH * 4 > totalLen then error("ERR_SLUG_TRUNCATED: texture bounds") end

	local propCnt, propOff = buffer.readu32(rawBuf, FONT_HDR_BASE), buffer.readu32(rawBuf, FONT_HDR_BASE + 4)
	local maxHi, p1Off, p2Off = buffer.readu32(rawBuf, FONT_HDR_BASE + 8), buffer.readu32(rawBuf, FONT_HDR_BASE + 12), buffer.readu32(rawBuf, FONT_HDR_BASE + 16)
	local gCnt, gTabOff = buffer.readu32(rawBuf, FONT_HDR_BASE + 20), buffer.readu32(rawBuf, FONT_HDR_BASE + 24)
	if FONT_HDR_BASE + gTabOff + gCnt * 128 > cOff then error("ERR_SLUG_TRUNCATED: glyph table") end

	local ascender, descender, lineGap = 0.8, -0.2, 0.1
	for k = 0, propCnt - 1 do
		local eo = FONT_HDR_BASE + propOff + k * 8
		if eo + 8 <= totalLen and buffer.readu32(rawBuf, eo) == 0x4D545243 then
			local mo = eo + buffer.readu32(rawBuf, eo + 4)
			if mo + 12 <= totalLen then
				ascender = Float754.f32FromBits(buffer.readu32(rawBuf, mo))
				descender = Float754.f32FromBits(buffer.readu32(rawBuf, mo + 4))
				lineGap = Float754.f32FromBits(buffer.readu32(rawBuf, mo + 8))
			end
			break
		end
	end

	return {
		name = if fontNameOpt ~= nil then fontNameOpt else "SlugFont", version = ver,
		curveTexWidth = cW, curveTexHeight = cH, curveDataOffset = cOff,
		bandTexWidth = bW, bandTexHeight = bH, bandDataOffset = bOff,
		cmapMaxHighByte = maxHi, cmapPageTableOffset = FONT_HDR_BASE + p1Off, cmapEntriesOffset = FONT_HDR_BASE + p2Off,
		glyphCount = gCnt, glyphTableOffset = FONT_HDR_BASE + gTabOff,
		ascender = ascender, descender = descender, lineGap = lineGap, rawBuf = rawBuf,
		fontDigestFnv1a = fnvU32(fnvU32(fnvU32(fnvU32(FNV1A_OFFSET, gCnt), cH), bH), totalLen),
	}
end

function SlugFontRasterizer.lookupGlyphIndex(font: ParsedSlugFont, codepoint: number): number?
	if codepoint < 0 then return nil end
	local hi = bit32.rshift(codepoint, 8)
	if hi > font.cmapMaxHighByte then return nil end
	local pg = buffer.readu16(font.rawBuf, font.cmapPageTableOffset + hi * 2)
	if pg == 0xFFFF then return nil end
	local gid = buffer.readu32(font.rawBuf, font.cmapEntriesOffset + (pg * 256 + bit32.band(codepoint, 0xFF)) * 4)
	return if gid < font.glyphCount then gid else nil
end

function SlugFontRasterizer.getGlyphMetrics(font: ParsedSlugFont, glyphIndex: number): SlugGlyphMetrics
	if glyphIndex < 0 or glyphIndex >= font.glyphCount then error(string.format("ERR_SLUG_GLYPH_OOB: %d", glyphIndex)) end
	local buf, go = font.rawBuf, font.glyphTableOffset + glyphIndex * 128
	return {
		glyphIndex = glyphIndex,
		xmin = Float754.f32FromBits(buffer.readu32(buf, go)), ymin = Float754.f32FromBits(buffer.readu32(buf, go + 4)),
		xmax = Float754.f32FromBits(buffer.readu32(buf, go + 8)), ymax = Float754.f32FromBits(buffer.readu32(buf, go + 12)),
		bandLocX = buffer.readu16(buf, go + 16), bandLocY = buffer.readu16(buf, go + 18),
		vBandCount = buffer.readu16(buf, go + 20), hBandCount = buffer.readu16(buf, go + 22),
		bandScaleX = Float754.f32FromBits(buffer.readu32(buf, go + 24)), bandScaleY = Float754.f32FromBits(buffer.readu32(buf, go + 28)),
		advanceWidth = Float754.f32FromBits(buffer.readu32(buf, go + 0x48)),
	}
end

local function evalBandCoverage(
	buf: buffer, bOff: number, cOff: number, bx: number, by: number, listOff: number, count: number,
	ex: number, ey: number, pxH: number, isVertical: boolean
): number
	local cov = 0.0
	for k = 0, count - 1 do
		local lx = bx + listOff + k
		local lPos = bOff + ((by + bit32.rshift(lx, 12)) * 4096 + bit32.band(lx, 0xFFF)) * 4
		local cx, cy = buffer.readu16(buf, lPos), buffer.readu16(buf, lPos + 2)
		local cp1, nx = cOff + (cy * 4096 + cx) * 8, cx + 1
		local cp2 = cOff + ((cy + bit32.rshift(nx, 12)) * 4096 + bit32.band(nx, 0xFFF)) * 8
		local p1x, p1y = fp16ToF32(buffer.readu16(buf, cp1)) - ex, fp16ToF32(buffer.readu16(buf, cp1 + 2)) - ey
		local p2x, p2y = fp16ToF32(buffer.readu16(buf, cp1 + 4)) - ex, fp16ToF32(buffer.readu16(buf, cp1 + 6)) - ey
		local p3x, p3y = fp16ToF32(buffer.readu16(buf, cp2)) - ex, fp16ToF32(buffer.readu16(buf, cp2 + 2)) - ey
		if not isVertical then
			if math.max(p1x, p2x, p3x) * pxH < -0.5 then break end
			local code = calcRootCode(p1y, p2y, p3y)
			if code ~= 0 then
				local r1, r2 = solveHorizPoly(p1x, p1y, p2x, p2y, p3x, p3y)
				if bit32.band(code, 1) ~= 0 then cov += clamp01(r1 * pxH + 0.5) end
				if code > 1 then cov -= clamp01(r2 * pxH + 0.5) end
			end
		else
			if math.max(p1y, p2y, p3y) * pxH < -0.5 then break end
			local code = calcRootCode(p1x, p2x, p3x)
			if code ~= 0 then
				local r1, r2 = solveHorizPoly(p1y, p1x, p2y, p2x, p3y, p3x)
				if bit32.band(code, 1) ~= 0 then cov -= clamp01(r1 * pxH + 0.5) end
				if code > 1 then cov += clamp01(r2 * pxH + 0.5) end
			end
		end
	end
	return cov
end

function SlugFontRasterizer.rasterizeGlyphToRgba8(
	font: ParsedSlugFont, codepoint: number, pixelHeight: number, rOpt: number?, gOpt: number?, bOpt: number?
): RasterizedGlyph
	if pixelHeight ~= pixelHeight or pixelHeight <= 0 or pixelHeight > 256 then error("ERR_SLUG_INVALID_SIZE") end
	local gid = SlugFontRasterizer.lookupGlyphIndex(font, codepoint)
	if gid == nil then error(string.format("ERR_SLUG_MISSING_CODEPOINT: U+%04X", codepoint)) end
	local m = SlugFontRasterizer.getGlyphMetrics(font, gid)
	local advPx = math.floor(m.advanceWidth * pixelHeight + 0.5)
	if m.hBandCount == 0 or m.vBandCount == 0 or m.xmax <= m.xmin or m.ymax <= m.ymin then
		return {
			codepoint = codepoint, glyphIndex = gid, width = 0, height = 0, advancePx = advPx,
			bearingXPx = 0, bearingYPx = 0, litPixelCount = 0, rgba8Buffer = buffer.create(0), pixelDigestFnv1a = FNV1A_OFFSET,
		}
	end
	local w = math.max(2, math.ceil((m.xmax - m.xmin) * pixelHeight) + 2)
	local h = math.max(2, math.ceil((m.ymax - m.ymin) * pixelHeight) + 2)
	local invPx, buf, bOff, cOff = 1.0 / pixelHeight, font.rawBuf, font.bandDataOffset, font.curveDataOffset
	local bx, by, hcnt, vcnt = m.bandLocX, m.bandLocY, m.hBandCount, m.vBandCount
	local cr = if rOpt ~= nil then bit32.band(rOpt, 0xFF) else 255
	local cg = if gOpt ~= nil then bit32.band(gOpt, 0xFF) else 255
	local cb = if bOpt ~= nil then bit32.band(bOpt, 0xFF) else 255
	local rgba, litCount = buffer.create(w * h * 4), 0

	for row = 0, h - 1 do
		local ey = m.ymin + ((h - 1 - row) - 0.5) * invPx
		local hbx = bx + math.clamp(math.floor((ey - m.ymin) * m.bandScaleY), 0, hcnt - 1)
		local hPos = bOff + ((by + bit32.rshift(hbx, 12)) * 4096 + bit32.band(hbx, 0xFFF)) * 4
		local hN, hList = buffer.readu16(buf, hPos), buffer.readu16(buf, hPos + 2)
		for px = 0, w - 1 do
			local ex = m.xmin + (px - 0.5) * invPx
			local xcov = evalBandCoverage(buf, bOff, cOff, bx, by, hList, hN, ex, ey, pixelHeight, false)
			local vbx = bx + hcnt + math.clamp(math.floor((ex - m.xmin) * m.bandScaleX), 0, vcnt - 1)
			local vPos = bOff + ((by + bit32.rshift(vbx, 12)) * 4096 + bit32.band(vbx, 0xFFF)) * 4
			local ycov = evalBandCoverage(buf, bOff, cOff, bx, by, buffer.readu16(buf, vPos + 2), buffer.readu16(buf, vPos), ex, ey, pixelHeight, true)
			local alpha = math.floor(clamp01(0.5 * (math.abs(xcov) + math.abs(ycov))) * 255.0 + 0.5)
			local dst = (row * w + px) * 4
			buffer.writeu8(rgba, dst, cr); buffer.writeu8(rgba, dst + 1, cg); buffer.writeu8(rgba, dst + 2, cb); buffer.writeu8(rgba, dst + 3, alpha)
			if alpha > 0 then litCount += 1 end
		end
	end
	return {
		codepoint = codepoint, glyphIndex = gid, width = w, height = h, advancePx = advPx,
		bearingXPx = math.floor(m.xmin * pixelHeight + 0.5), bearingYPx = math.floor(m.ymax * pixelHeight + 0.5),
		litPixelCount = litCount, rgba8Buffer = rgba, pixelDigestFnv1a = fnvBuf(FNV1A_OFFSET, rgba, w * h * 4),
	}
end

function SlugFontRasterizer.rasterizeGlyphAtlas(
	font: ParsedSlugFont, codepoints: { number }, pixelHeight: number, maxWOpt: number?, maxHOpt: number?
): RasterizedGlyphAtlas
	local maxW = math.min(if maxWOpt ~= nil then maxWOpt else MAX_ATLAS_DIM, MAX_ATLAS_DIM)
	local maxH = math.min(if maxHOpt ~= nil then maxHOpt else MAX_ATLAS_DIM, MAX_ATLAS_DIM)
	local glyphs: { RasterizedGlyph }, seen: { [number]: boolean } = {}, {}
	for _, cp in ipairs(codepoints) do
		if not seen[cp] and SlugFontRasterizer.lookupGlyphIndex(font, cp) ~= nil then
			seen[cp] = true; table.insert(glyphs, SlugFontRasterizer.rasterizeGlyphToRgba8(font, cp, pixelHeight))
		end
	end
	if #glyphs == 0 then
		return {
			custom_gpu_shaders_available = false, fontName = font.name, pixelHeight = pixelHeight, width = 0, height = 0,
			glyphCount = 0, glyphRects = {}, glyphRectsByCodepoint = {}, rgba8Buffer = buffer.create(0), atlasDigestFnv1a = FNV1A_OFFSET,
		}
	end
	local curX, curY, rowH, usedW, pad = 1, 1, 0, 1, 1
	local placements: { { g: RasterizedGlyph, ox: number, oy: number } } = {}
	for _, g in ipairs(glyphs) do
		if g.width > 0 and g.height > 0 then
			if curX + g.width + pad > maxW then curX = 1; curY += rowH + pad; rowH = 0 end
			if curY + g.height + pad > maxH then error("ERR_SLUG_ATLAS_OVERFLOW") end
			table.insert(placements, { g = g, ox = curX, oy = curY })
			curX += g.width + pad; if curX > usedW then usedW = curX end; if g.height > rowH then rowH = g.height end
		else
			table.insert(placements, { g = g, ox = 0, oy = 0 })
		end
	end
	local atlasW, atlasH = math.max(4, math.min(maxW, usedW)), math.max(4, math.min(maxH, curY + rowH + pad))
	local atlasBuf, rects, byCp = buffer.create(atlasW * atlasH * 4), {} :: { AtlasGlyphRect }, {} :: { [number]: AtlasGlyphRect }
	for _, pl in ipairs(placements) do
		local g = pl.g
		if g.width > 0 and g.height > 0 then
			for r = 0, g.height - 1 do
				buffer.copy(atlasBuf, ((pl.oy + r) * atlasW + pl.ox) * 4, g.rgba8Buffer, r * g.width * 4, g.width * 4)
			end
		end
		local rect: AtlasGlyphRect = {
			codepoint = g.codepoint, glyphIndex = g.glyphIndex, offsetX = pl.ox, offsetY = pl.oy, sizeW = g.width, sizeH = g.height,
			advancePx = g.advancePx, bearingXPx = g.bearingXPx, bearingYPx = g.bearingYPx, litPixelCount = g.litPixelCount,
		}
		table.insert(rects, rect); byCp[g.codepoint] = rect
	end
	return {
		custom_gpu_shaders_available = false, fontName = font.name, pixelHeight = pixelHeight, width = atlasW, height = atlasH,
		glyphCount = #rects, glyphRects = rects, glyphRectsByCodepoint = byCp, rgba8Buffer = atlasBuf,
		atlasDigestFnv1a = fnvBuf(fnvU32(fnvU32(fnvU32(FNV1A_OFFSET, atlasW), atlasH), #rects), atlasBuf, atlasW * atlasH * 4),
	}
end

return SlugFontRasterizer
