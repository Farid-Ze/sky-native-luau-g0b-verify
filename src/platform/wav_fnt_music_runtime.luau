--!strict
--!native
--!optimize 2
--[[
	src/platform/wav_fnt_music_runtime.luau [TERBATAS_PLATFORM_BRIDGE]
	Pure-Luau unmodified *Sky* `0.35.2` audio, bitmap font & music sheet runtime:
	  1. `decodeWavImaAdpcm`: Microsoft RIFF WAVE IMA-ADPCM (`0x0011`) stereo/mono decoder.
	  2. `parseBmFont` / `measureTextWidth`: exact-EOF AngelCode BMFont `.fnt` parser + kerning.
	  3. `parseFsb5SubsoundNames` + 15-key (`1..15` 3x5 diatonic grid) instrument & sheet state
	     machine (`customFmodDspAvailable = false`, `unbackedAudioPlayerCount = 0`).
	ZERO Roblox globals, ZERO `loadstring`, ZERO `math.lerp`/`vector.lerp`/host trig.
]]

local Int64 = require("../vm/int64")
local FmodBankParser = require("./fmod_bank_parser")

export type DecodedWavAudio = {
	wFormatTag: number, nChannels: number, nSamplesPerSec: number, nBlockAlign: number, wBitsPerSample: number,
	wSamplesPerBlock: number, chunks: { string }, factSamples: number?, numBlocks: number, decodedFrames: number,
	pcmInt16Buf: buffer, pcmMin: number, pcmMax: number, pcmMaxAbs: number, nonzeroSamples: number, pcmFnv1a32: number,
}
export type BmFontChar = { x: number, y: number, width: number, height: number, xoffset: number, yoffset: number, xadvance: number, page: number }
export type ParsedBmFont = {
	face: string, size: number, lineHeight: number, base: number, scaleW: number, scaleH: number, pageFiles: { string },
	charCount: number, kerningCount: number, chars: { [number]: BmFontChar }, kernings: { [number]: { [number]: number } }, digestFnv1a32: number,
}
export type ParsedFsb5Catalog = {
	fsb5Offset: number, version: number, numSamples: number, mode: number, modeName: string,
	sampleNames: { string }, instrumentPrefixes: { [string]: { string } }, allNamesFnv1a32: number,
}
export type MusicInstrumentState = {
	instruments: { [string]: { string } }, instrumentIds: { string }, sheets: { [string]: string }, sheetIds: { string },
	activeInstrument: string?, activeSheet: string?, notesPlayed: number, lastNoteIndex: number, lastNoteLabel: string,
	lastSampleName: string, customFmodDspAvailable: boolean, unbackedAudioPlayerCount: number, audioClassification: string,
}

local FNV_OFFSET, FNV_PRIME = 0x811C9DC5, 0x01000193
local IMA_INDEX_TABLE_16: { number } = table.freeze({ -1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8 })
local IMA_STEP_TABLE_89: { number } = table.freeze({
	7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
	50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
	337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
	2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
	15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
})
local DIATONIC_15_LABELS: { string } = table.freeze({
	"C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5", "D5", "E5", "F5", "G5", "A5", "B5", "C6",
})
local FSB5_CODECS: { [number]: string } = table.freeze({
	[1] = "PCM8", [2] = "PCM16", [3] = "PCM24", [4] = "PCM32", [5] = "PCMFLOAT",
	[6] = "GCADPCM", [7] = "IMAADPCM", [8] = "VAG", [9] = "HEVAG", [10] = "XMA",
	[11] = "MPEG", [12] = "CELT", [13] = "AT9", [14] = "XWMA", [15] = "VORBIS", [16] = "FADPCM", [17] = "OPUS",
})

local WavFntMusicRuntime = {}
WavFntMusicRuntime.CUSTOM_FMOD_DSP_AVAILABLE = false
WavFntMusicRuntime.UNBACKED_AUDIO_PLAYER_COUNT = 0
WavFntMusicRuntime.AUDIO_CLASSIFICATION = "[TERBATAS]"
WavFntMusicRuntime.KEY_COUNT = 15
WavFntMusicRuntime.DIATONIC_15_LABELS = DIATONIC_15_LABELS

local function fnvByte(h: number, b: number): number return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV_PRIME) end
local function fnvU32(h: number, v: number): number return fnvByte(fnvByte(fnvByte(fnvByte(h, v), bit32.rshift(v, 8)), bit32.rshift(v, 16)), bit32.rshift(v, 24)) end
local function fnvStrRaw(h: number, s: string): number
	local c = h; for i = 1, #s do c = fnvByte(c, string.byte(s, i)) end; return c
end
local function fnvBufBytes(buf: buffer, len: number): number
	local h = FNV_OFFSET; for i = 0, len - 1 do h = fnvByte(h, buffer.readu8(buf, i)) end; return h
end

local function decodeImaNibble(nib: number, pred: number, sIdx: number): (number, number)
	local step = IMA_STEP_TABLE_89[sIdx + 1]
	local diff = bit32.rshift(step, 3)
	if bit32.btest(nib, 1) then diff += bit32.rshift(step, 2) end
	if bit32.btest(nib, 2) then diff += bit32.rshift(step, 1) end
	if bit32.btest(nib, 4) then diff += step end
	local p = if bit32.btest(nib, 8) then pred - diff else pred + diff
	if p > 32767 then p = 32767 elseif p < -32768 then p = -32768 end
	local ni = sIdx + IMA_INDEX_TABLE_16[bit32.band(nib, 15) + 1]
	if ni < 0 then ni = 0 elseif ni > 88 then ni = 88 end
	return p, ni
end

function WavFntMusicRuntime.decodeWavImaAdpcm(buf: buffer): DecodedWavAudio
	local n = buffer.len(buf)
	if n < 12 or buffer.readstring(buf, 0, 4) ~= "RIFF" or buffer.readstring(buf, 8, 4) ~= "WAVE" then
		error("ERR_WAV_NOT_RIFF_WAVE")
	end
	local pos, chunks, hasFmt = 12, {} :: { string }, false
	local wFmt, nCh, sRate, blkAlign, bps, cbSz, spb = 0, 0, 0, 0, 0, 0, 0
	local factSamples: number? = nil
	local dataOff, dataSize = -1, -1
	while pos + 8 <= n do
		local tag, csz, pay = buffer.readstring(buf, pos, 4), buffer.readu32(buf, pos + 4), pos + 8
		if pay + csz > n then error("ERR_WAV_TRUNCATED_CHUNK") end
		table.insert(chunks, tag)
		if tag == "fmt " then
			if csz < 20 then error("ERR_WAV_SHORT_FMT") end
			wFmt, nCh, sRate = buffer.readu16(buf, pay), buffer.readu16(buf, pay + 2), buffer.readu32(buf, pay + 4)
			blkAlign, bps, cbSz, spb = buffer.readu16(buf, pay + 12), buffer.readu16(buf, pay + 14), buffer.readu16(buf, pay + 16), buffer.readu16(buf, pay + 18)
			hasFmt = true
		elseif tag == "fact" and csz >= 4 then factSamples = buffer.readu32(buf, pay)
		elseif tag == "data" then dataOff, dataSize = pay, csz end
		pos = pay + csz + bit32.band(csz, 1)
	end
	if not hasFmt or dataOff < 0 then error("ERR_WAV_MISSING_FMT_OR_DATA") end
	if wFmt ~= 0x0011 or (nCh ~= 1 and nCh ~= 2) or bps ~= 4 or cbSz ~= 2 then error("ERR_WAV_UNSUPPORTED_IMA_FORMAT") end
	local hdrBytes = nCh * 4
	if blkAlign < hdrBytes or (blkAlign - hdrBytes) % hdrBytes ~= 0 or dataSize % blkAlign ~= 0 then error("ERR_WAV_BAD_BLOCK_ALIGN") end
	local wordsPerCh = math.floor((blkAlign - hdrBytes) / hdrBytes)
	if spb ~= 1 + wordsPerCh * 8 then error("ERR_WAV_SPB_MISMATCH") end

	local numBlocks = math.floor(dataSize / blkAlign)
	local totalFrames = numBlocks * spb
	local targetFrames = if factSamples ~= nil and factSamples > 0 and factSamples <= totalFrames then factSamples else totalFrames
	local pcmBuf = buffer.create(targetFrames * nCh * 2)
	local outFrame, pcmMin, pcmMax, pcmMaxAbs, nonzero = 0, 32767, -32768, 0, 0
	local preds, sidxs = table.create(nCh, 0), table.create(nCh, 0)
	local chSmp: { { number } } = table.create(nCh)
	for ch = 1, nCh do chSmp[ch] = table.create(8, 0) end

	local function emitSample(frameIdx: number, chIdx: number, v: number)
		buffer.writei16(pcmBuf, (frameIdx * nCh + chIdx) * 2, v)
		if v < pcmMin then pcmMin = v end; if v > pcmMax then pcmMax = v end
		local av = if v < 0 then -v else v; if av > pcmMaxAbs then pcmMaxAbs = av end; if v ~= 0 then nonzero += 1 end
	end
	for bIdx = 0, numBlocks - 1 do
		local boff = dataOff + bIdx * blkAlign
		for ch = 0, nCh - 1 do
			local p, si = buffer.readi16(buf, boff + ch * 4), buffer.readu8(buf, boff + ch * 4 + 2)
			if si > 88 then error("ERR_WAV_BAD_STEP_INDEX") end; preds[ch + 1], sidxs[ch + 1] = p, si
		end
		if outFrame < targetFrames then for ch = 0, nCh - 1 do emitSample(outFrame, ch, preds[ch + 1]) end; outFrame += 1 end
		local cur = boff + hdrBytes
		for _w = 1, wordsPerCh do
			for ch = 1, nCh do
				local word, p, si, dst = buffer.readu32(buf, cur), preds[ch], sidxs[ch], chSmp[ch]; cur += 4
				for ni = 0, 7 do p, si = decodeImaNibble(bit32.band(bit32.rshift(word, ni * 4), 15), p, si); dst[ni + 1] = p end
				preds[ch], sidxs[ch] = p, si
			end
			for k = 1, 8 do
				if outFrame >= targetFrames then break end
				for ch = 1, nCh do emitSample(outFrame, ch - 1, chSmp[ch][k]) end; outFrame += 1
			end
		end
	end
	return {
		wFormatTag = wFmt, nChannels = nCh, nSamplesPerSec = sRate, nBlockAlign = blkAlign,
		wBitsPerSample = bps, wSamplesPerBlock = spb, chunks = chunks, factSamples = factSamples,
		numBlocks = numBlocks, decodedFrames = outFrame, pcmInt16Buf = pcmBuf, pcmMin = pcmMin,
		pcmMax = pcmMax, pcmMaxAbs = pcmMaxAbs, nonzeroSamples = nonzero, pcmFnv1a32 = fnvBufBytes(pcmBuf, targetFrames * nCh * 2),
	}
end

local function parseKvLine(rest: string): { [string]: string }
	local out: { [string]: string }, i, n = {}, 1, #rest
	while i <= n do
		while i <= n and string.byte(rest, i) <= 32 do i += 1 end
		if i > n then break end
		local eq = string.find(rest, "=", i, true)
		if eq == nil then break end
		local key, vi, val = string.sub(rest, i, eq - 1), eq + 1, ""
		if vi <= n and string.byte(rest, vi) == 34 then
			local cl = string.find(rest, '"', vi + 1, true)
			if cl == nil then error("ERR_BMFONT_UNCLOSED_QUOTE") end
			val, i = string.sub(rest, vi + 1, cl - 1), cl + 1
		else
			local sp = string.find(rest, " ", vi, true)
			local en = if sp ~= nil then sp - 1 else n
			val, i = string.sub(rest, vi, en), en + 1
		end
		out[key] = val
	end
	return out
end

function WavFntMusicRuntime.parseBmFont(buf: buffer): ParsedBmFont
	local n = buffer.len(buf)
	if n == 0 then error("ERR_BMFONT_EMPTY") end
	local text = buffer.tostring(buf)
	local face, size, lineH, base, scW, scH, declaredChars, declaredKern = "", 0, 0, 0, 0, 0, -1, 0
	local pageFiles: { string }, chars: { [number]: BmFontChar }, charIds: { number } = {}, {}, {}
	local kernings: { [number]: { [number]: number } }, kernList: { { number } } = {}, {}
	local pos = 1
	while pos <= n do
		local nl = string.find(text, "\n", pos, true)
		local ln = string.sub(text, pos, if nl ~= nil then nl - 1 else n)
		if #ln > 0 and string.byte(ln, #ln) == 13 then ln = string.sub(ln, 1, #ln - 1) end
		pos = if nl ~= nil then nl + 1 else n + 1
		if #ln > 0 then
			local sp = string.find(ln, " ", 1, true)
			local tag = if sp ~= nil then string.sub(ln, 1, sp - 1) else ln
			local kv = parseKvLine(if sp ~= nil then string.sub(ln, sp + 1) else "")
			if tag == "info" then face, size = kv["face"] or "", tonumber(kv["size"]) or 0
			elseif tag == "common" then
				lineH, base = tonumber(kv["lineHeight"]) or 0, tonumber(kv["base"]) or 0
				scW, scH = tonumber(kv["scaleW"]) or 0, tonumber(kv["scaleH"]) or 0
			elseif tag == "page" then table.insert(pageFiles, kv["file"] or "")
			elseif tag == "chars" then declaredChars = tonumber(kv["count"]) or -1
			elseif tag == "char" then
				local cid = tonumber(kv["id"])
				if cid == nil then error("ERR_BMFONT_BAD_CHAR") end
				chars[cid] = {
					x = tonumber(kv["x"]) or 0, y = tonumber(kv["y"]) or 0, width = tonumber(kv["width"]) or 0,
					height = tonumber(kv["height"]) or 0, xoffset = tonumber(kv["xoffset"]) or 0,
					yoffset = tonumber(kv["yoffset"]) or 0, xadvance = tonumber(kv["xadvance"]) or 0, page = tonumber(kv["page"]) or 0,
				}
				table.insert(charIds, cid)
			elseif tag == "kernings" then declaredKern = tonumber(kv["count"]) or 0
			elseif tag == "kerning" then
				local fId, sId, amt = tonumber(kv["first"]), tonumber(kv["second"]), tonumber(kv["amount"])
				if fId == nil or sId == nil or amt == nil then error("ERR_BMFONT_BAD_KERNING") end
				local row = kernings[fId]; if row == nil then row = {}; kernings[fId] = row end
				row[sId] = amt; table.insert(kernList, { fId, sId, amt })
			end
		end
	end
	if declaredChars < 0 or declaredChars ~= #charIds or declaredKern ~= #kernList then error("ERR_BMFONT_COUNT_MISMATCH") end
	table.sort(charIds)
	table.sort(kernList, function(a, b)
		if a[1] ~= b[1] then return a[1] < b[1] end
		return if a[2] ~= b[2] then a[2] < b[2] else a[3] < b[3]
	end)
	local h = fnvU32(fnvU32(fnvU32(fnvU32(fnvStrRaw(FNV_OFFSET, face), lineH), scW), scH), #charIds)
	for i = 1, #charIds do
		local c = chars[charIds[i]]
		h = fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(h, c.x), c.y), c.width), c.height), c.xoffset), c.yoffset), c.xadvance)
	end
	h = fnvU32(h, #kernList)
	for i = 1, #kernList do local kr = kernList[i]; h = fnvU32(fnvU32(fnvU32(h, kr[1]), kr[2]), kr[3]) end
	return {
		face = face, size = size, lineHeight = lineH, base = base, scaleW = scW, scaleH = scH,
		pageFiles = pageFiles, charCount = #charIds, kerningCount = #kernList, chars = chars, kernings = kernings, digestFnv1a32 = h,
	}
end

function WavFntMusicRuntime.measureTextWidth(font: ParsedBmFont, text: string): number
	local w, prev = 0, -1
	for i = 1, #text do
		local cp = string.byte(text, i)
		local g = font.chars[cp]
		if g ~= nil then
			local row = font.kernings[prev]
			if row ~= nil and row[cp] ~= nil then w += row[cp] end
			w += g.xadvance; prev = cp
		end
	end
	return w
end

function WavFntMusicRuntime.parseFsb5SubsoundNames(buf: buffer): ParsedFsb5Catalog
	local n = buffer.len(buf)
	if n < 12 or buffer.readstring(buf, 0, 4) ~= "RIFF" or buffer.readstring(buf, 8, 4) ~= "FEV " then error("ERR_FSB5_NOT_RIFF_FEV") end
	local pos, fsbOff = 12, -1
	while pos + 8 <= n do
		local tag, csz, pay = buffer.readstring(buf, pos, 4), buffer.readu32(buf, pos + 4), pos + 8
		if tag == "SND " then
			for s = pay, math.min(n - 60, pay + 256) do
				if buffer.readu8(buf, s) == 70 and buffer.readstring(buf, s, 4) == "FSB5" then fsbOff = s; break end
			end
			break
		end
		local nxt = pay + csz + bit32.band(csz, 1)
		if nxt > n then break end
		pos = nxt
	end
	if fsbOff < 0 or fsbOff + 60 > n then error("ERR_FSB5_HEADER_MISSING") end
	local ver, numS, shSz, ntSz, mode = buffer.readu32(buf, fsbOff + 4), buffer.readu32(buf, fsbOff + 8), buffer.readu32(buf, fsbOff + 12), buffer.readu32(buf, fsbOff + 16), buffer.readu32(buf, fsbOff + 24)
	local ntOff = fsbOff + 60 + shSz
	if ntSz == 0 or ntOff + ntSz > n or ntSz < numS * 4 then error("ERR_FSB5_TRUNCATED_NAMETABLE") end
	local names: { string }, prefixes: { [string]: { string } }, h = table.create(numS), {}, FNV_OFFSET
	for i = 0, numS - 1 do
		local absS = ntOff + buffer.readu32(buf, ntOff + i * 4)
		if absS >= ntOff + ntSz then error("ERR_FSB5_NAME_OOB") end
		local ez = absS; while ez < ntOff + ntSz and buffer.readu8(buf, ez) ~= 0 do ez += 1 end
		local nm = buffer.readstring(buf, absS, ez - absS)
		names[i + 1] = nm
		if i > 0 then h = fnvByte(h, 10) end
		h = fnvStrRaw(h, nm)
		local us = string.find(nm, "_", 1, true)
		local pref = if us ~= nil and us > 1 then string.sub(nm, 1, us - 1) else nm
		local arr = prefixes[pref]; if arr == nil then arr = {}; prefixes[pref] = arr end
		table.insert(arr, nm)
	end
	return {
		fsb5Offset = fsbOff, version = ver, numSamples = numS, mode = mode,
		modeName = FSB5_CODECS[mode] or ("UNKNOWN_" .. tostring(mode)), sampleNames = names, instrumentPrefixes = prefixes, allNamesFnv1a32 = h,
	}
end

function WavFntMusicRuntime.createMusicInstrumentState(
	stringsBank: FmodBankParser.ParsedStringsBank, instrumentCatalogs: { ParsedFsb5Catalog }
): MusicInstrumentState
	local instruments: { [string]: { string } }, instIds: { string } = {}, {}
	for ci = 1, #instrumentCatalogs do
		for pref, list in instrumentCatalogs[ci].instrumentPrefixes do
			local dst = instruments[pref]
			if dst == nil then dst = {}; instruments[pref] = dst; table.insert(instIds, pref) end
			for j = 1, #list do table.insert(dst, list[j]) end
		end
	end
	table.sort(instIds)
	for i = 1, #instIds do table.sort(instruments[instIds[i]]) end
	local sheets: { [string]: string }, sheetIds: { string } = {}, {}
	for path, guid in stringsBank.pathToGuid do
		if string.sub(path, 1, 20) == "event:/music/sheets/" then
			local sid = string.sub(path, 21); sheets[sid] = guid; table.insert(sheetIds, sid)
		end
	end
	table.sort(sheetIds)
	return {
		instruments = instruments, instrumentIds = instIds, sheets = sheets, sheetIds = sheetIds,
		activeInstrument = if #instIds > 0 then instIds[1] else nil, activeSheet = nil,
		notesPlayed = 0, lastNoteIndex = 0, lastNoteLabel = "", lastSampleName = "",
		customFmodDspAvailable = false, unbackedAudioPlayerCount = 0, audioClassification = "[TERBATAS]",
	}
end

function WavFntMusicRuntime.selectInstrument(st: MusicInstrumentState, instId: string): boolean
	if st.instruments[instId] == nil then return false end; st.activeInstrument = instId; return true
end
function WavFntMusicRuntime.selectMusicSheet(st: MusicInstrumentState, sheetId: string): boolean
	if st.sheets[sheetId] == nil then return false end; st.activeSheet = sheetId; return true
end
function WavFntMusicRuntime.playInstrumentNote(st: MusicInstrumentState, noteIndex: number): (boolean, string)
	if noteIndex < 1 or noteIndex > 15 or math.floor(noteIndex) ~= noteIndex then return false, "ERR_NOTE_OUT_OF_RANGE" end
	local inst = st.activeInstrument; if inst == nil then return false, "ERR_NO_ACTIVE_INSTRUMENT" end
	local samples = st.instruments[inst]; if samples == nil or #samples == 0 then return false, "ERR_INSTRUMENT_EMPTY" end
	local smp = samples[((noteIndex - 1) % #samples) + 1]
	st.notesPlayed += 1; st.lastNoteIndex = noteIndex; st.lastNoteLabel = DIATONIC_15_LABELS[noteIndex]; st.lastSampleName = smp
	return true, smp
end
function WavFntMusicRuntime.snapshotDigest(st: MusicInstrumentState): number
	local h = fnvU32(fnvU32(FNV_OFFSET, #st.instrumentIds), #st.sheetIds)
	h = fnvStrRaw(fnvStrRaw(h, st.activeInstrument or ""), st.activeSheet or "")
	return fnvStrRaw(fnvStrRaw(fnvU32(fnvU32(h, st.notesPlayed), st.lastNoteIndex), st.lastNoteLabel), st.lastSampleName)
end

return WavFntMusicRuntime
