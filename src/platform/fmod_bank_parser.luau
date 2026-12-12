--!strict
--!native
--!optimize 2

--[[
	src/platform/fmod_bank_parser.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (segregated from pure [EKSAK 1:1] core).
	Deterministic pure-Luau dual-format FMOD Studio bank metadata parser for unmodified *Sky* `0.35.2`:
	  1. `parseStringsBankText`: TGC CRLF plaintext `MasterBankGold.strings.bank` (`5,898` rows).
	  2. `parseRiffFevBank`: binary FMOD `RIFF`/`FEV ` `.bank` container (`FMT `, `LIST PROJ`/`BNKI`, `SND `/`FSB5` v1).
	  3. `resolveRealmAudioManifest`: maps `TGCL` sound descriptors to verified `FMOD_GUID`s;
	     `customFmodDspAvailable = false`, `unbackedAudioPlayerCount = 0` (ZERO fabricated audio).
	ZERO Roblox globals, ZERO `task.*`, ZERO host transcendentals.
]]

local Int64 = require("../vm/int64")
local LevelTgclParser = require("./level_tgcl_parser")

export type FmodGuidWords = { d1: number, d2: number, d3: number, d4: number }
export type ParsedStringsBank = {
	entryCount: number, eventCount: number, busCount: number, vcaCount: number, snapshotCount: number,
	pathToGuid: { [string]: string }, guidToPath: { [string]: string },
	basenameToPath: { [string]: string }, guidWords: { [string]: FmodGuidWords }, digestFnv1a: number,
}
export type ParsedFsb5Header = {
	version: number, numSamples: number, sampleHeadersSize: number,
	nameTableSize: number, dataSize: number, mode: number, modeName: string,
}
export type ParsedRiffFevBank = {
	totalBytes: number, riffSize: number, fileVersion: number, compatVersion: number,
	chunks: { string }, hasProjList: boolean, hasBnki: boolean,
	bankGuidHex: string, fsb5: ParsedFsb5Header?, digestFnv1a: number,
}
export type ResolvedSoundEntry = {
	kind: string, name: string, soundPath: string,
	resolvedPath: string, guid: string, resolved: boolean, robloxAssetId: string?,
}
export type RealmAudioManifest = {
	descriptorCount: number, resolvedGuidCount: number, unresolvedCount: number,
	declaredBankFiles: { string }, playableRobloxAssetCount: number, unbackedAudioPlayerCount: number,
	customFmodDspAvailable: boolean, audioClassification: string,
	entries: { ResolvedSoundEntry }, digestFnv1a: number,
}

local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193

local FSB5_CODECS: { [number]: string } = table.freeze({
	[1] = "PCM8", [2] = "PCM16", [3] = "PCM24", [4] = "PCM32", [5] = "PCMFLOAT",
	[6] = "GCADPCM", [7] = "IMAADPCM", [8] = "VAG", [9] = "HEVAG", [10] = "XMA",
	[11] = "MPEG", [12] = "CELT", [13] = "AT9", [14] = "XWMA", [15] = "VORBIS",
	[16] = "FADPCM", [17] = "OPUS",
})

local FmodBankParser = {}
FmodBankParser.CUSTOM_FMOD_DSP_AVAILABLE = false
FmodBankParser.AUDIO_CLASSIFICATION = "[TERBATAS]"

local function fnvByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
end

local function fnvU32(h: number, v: number): number
	local c = fnvByte(h, v)
	c = fnvByte(c, bit32.rshift(v, 8))
	c = fnvByte(c, bit32.rshift(v, 16))
	return fnvByte(c, bit32.rshift(v, 24))
end

local function fnvStr(h: number, s: string): number
	local c = fnvU32(h, #s)
	for i = 1, #s do
		c = fnvByte(c, string.byte(s, i))
	end
	return c
end

local function trimStr(s: string): string
	local i, j = 1, #s
	while i <= j do
		local b = string.byte(s, i)
		if b ~= 32 and b ~= 9 and b ~= 13 and b ~= 10 then break end
		i += 1
	end
	while j >= i do
		local b = string.byte(s, j)
		if b ~= 32 and b ~= 9 and b ~= 13 and b ~= 10 then break end
		j -= 1
	end
	return string.sub(s, i, j)
end

local function hexNib(b: number?): number?
	if b == nil then return nil end
	if b >= 48 and b <= 57 then return b - 48 end
	if b >= 65 and b <= 70 then return b - 55 end
	if b >= 97 and b <= 102 then return b - 87 end
	return nil
end

local function parseUuid(rawGuid: string): (string?, FmodGuidWords?)
	local g = rawGuid
	if #g == 38 and string.byte(g, 1) == 123 and string.byte(g, 38) == 125 then
		g = string.sub(g, 2, 37)
	end
	if #g ~= 36 or string.byte(g, 9) ~= 45 or string.byte(g, 14) ~= 45 or string.byte(g, 19) ~= 45 or string.byte(g, 24) ~= 45 then
		return nil, nil
	end
	local hex = string.sub(g, 1, 8) .. string.sub(g, 10, 13) .. string.sub(g, 15, 18) .. string.sub(g, 20, 23) .. string.sub(g, 25, 36)
	local bytes: { number } = table.create(16)
	for i = 1, 16 do
		local h1 = hexNib(string.byte(hex, (i - 1) * 2 + 1))
		local h2 = hexNib(string.byte(hex, (i - 1) * 2 + 2))
		if h1 == nil or h2 == nil then
			return nil, nil
		end
		bytes[i] = h1 * 16 + h2
	end
	local d1 = bit32.bor(bit32.lshift(bytes[1], 24), bit32.lshift(bytes[2], 16), bit32.lshift(bytes[3], 8), bytes[4])
	local d2 = bit32.bor(bit32.lshift(bytes[5], 8), bytes[6], bit32.lshift(bytes[7], 24), bit32.lshift(bytes[8], 16))
	local d3 = bit32.bor(bytes[9], bit32.lshift(bytes[10], 8), bit32.lshift(bytes[11], 16), bit32.lshift(bytes[12], 24))
	local d4 = bit32.bor(bytes[13], bit32.lshift(bytes[14], 8), bit32.lshift(bytes[15], 16), bit32.lshift(bytes[16], 24))
	return string.lower(g), { d1 = d1, d2 = d2, d3 = d3, d4 = d4 }
end

local function extractBasenameLower(path: string): string
	local lastSlash = 0
	for i = #path, 1, -1 do
		if string.byte(path, i) == 47 then
			lastSlash = i
			break
		end
	end
	return string.lower(string.sub(path, lastSlash + 1))
end

function FmodBankParser.parseStringsBankText(buf: buffer): ParsedStringsBank
	local len = buffer.len(buf)
	if len == 0 then
		error("ERR_INVALID_STRINGS_BANK: empty buffer")
	end
	local text = buffer.tostring(buf)
	local pathToGuid: { [string]: string } = {}
	local guidToPath: { [string]: string } = {}
	local basenameToPath: { [string]: string } = {}
	local guidWords: { [string]: FmodGuidWords } = {}
	local sortedPaths: { string } = {}
	local eventCount, busCount, vcaCount, snapshotCount = 0, 0, 0, 0

	local pos = 1
	while pos <= len do
		local nl = string.find(text, "\n", pos, true)
		local lineEnd = if nl ~= nil then nl - 1 else len
		local line = trimStr(string.sub(text, pos, lineEnd))
		pos = if nl ~= nil then nl + 1 else len + 1
		local comma = if #line > 0 then string.find(line, ",", 1, true) else nil
		if comma ~= nil then
			local pStr = trimStr(string.sub(line, 1, comma - 1))
			local gStr = trimStr(string.sub(line, comma + 1))
			local canonGuid, words = parseUuid(gStr)
			if #pStr > 0 and canonGuid ~= nil and words ~= nil and pathToGuid[pStr] == nil then
				pathToGuid[pStr] = canonGuid
				guidToPath[canonGuid] = pStr
				guidWords[pStr] = words
				table.insert(sortedPaths, pStr)
				local baseLow = extractBasenameLower(pStr)
				if basenameToPath[baseLow] == nil then
					basenameToPath[baseLow] = pStr
				end
				if string.sub(pStr, 1, 7) == "event:/" then eventCount += 1
				elseif string.sub(pStr, 1, 5) == "bus:/" then busCount += 1
				elseif string.sub(pStr, 1, 5) == "vca:/" then vcaCount += 1
				elseif string.sub(pStr, 1, 10) == "snapshot:/" then snapshotCount += 1 end
			end
		end
	end
	if #sortedPaths == 0 then
		error("ERR_INVALID_STRINGS_BANK: zero valid path,uuid rows")
	end
	table.sort(sortedPaths)
	local h = fnvU32(FNV1A_OFFSET, #sortedPaths)
	for i = 1, #sortedPaths do
		local p = sortedPaths[i]
		h = fnvStr(fnvStr(h, p), pathToGuid[p])
	end
	return {
		entryCount = #sortedPaths, eventCount = eventCount, busCount = busCount,
		vcaCount = vcaCount, snapshotCount = snapshotCount, pathToGuid = pathToGuid,
		guidToPath = guidToPath, basenameToPath = basenameToPath, guidWords = guidWords, digestFnv1a = h,
	}
end

function FmodBankParser.parseRiffFevBank(buf: buffer): ParsedRiffFevBank
	local n = buffer.len(buf)
	if n < 12 or buffer.readstring(buf, 0, 4) ~= "RIFF" or buffer.readstring(buf, 8, 4) ~= "FEV " then
		error("ERR_NOT_RIFF_FEV_BANK")
	end
	local riffSize = buffer.readu32(buf, 4)
	if riffSize < 4 then
		error("ERR_TRUNCATED_CHUNK: invalid riffSize")
	end
	local chunks: { string } = {}
	local fileVer, compatVer = 0, 0
	local hasProjList, hasBnki = false, false
	local bankGuidHex = ""
	local fsb5: ParsedFsb5Header? = nil

	local pos = 12
	while pos + 8 <= n do
		local tag = buffer.readstring(buf, pos, 4)
		local sz = buffer.readu32(buf, pos + 4)
		local payloadOff = pos + 8
		if tag ~= "SND " and payloadOff + sz > n then
			error(string.format("ERR_TRUNCATED_CHUNK: tag=%s off=%d sz=%d len=%d", tag, pos, sz, n))
		end
		table.insert(chunks, tag)
		if tag == "FMT " then
			if sz < 8 or payloadOff + 8 > n then
				error("ERR_TRUNCATED_CHUNK: FMT")
			end
			fileVer = buffer.readu32(buf, payloadOff)
			compatVer = buffer.readu32(buf, payloadOff + 4)
		elseif tag == "LIST" and sz >= 4 and payloadOff + 4 <= n and buffer.readstring(buf, payloadOff, 4) == "PROJ" then
			hasProjList = true
			if sz >= 28 and payloadOff + 28 <= n and buffer.readstring(buf, payloadOff + 4, 4) == "BNKI" then
				hasBnki = true
				local hexParts = table.create(16)
				for bi = 0, 15 do
					hexParts[bi + 1] = string.format("%02x", buffer.readu8(buf, payloadOff + 12 + bi))
				end
				bankGuidHex = table.concat(hexParts)
			end
		elseif tag == "SND " and payloadOff + 28 <= n then
			local scanLim = math.min(n - 28, payloadOff + 96)
			for s = payloadOff, scanLim do
				if buffer.readu8(buf, s) == 70 and buffer.readstring(buf, s, 4) == "FSB5" then
					local mode = buffer.readu32(buf, s + 24)
					fsb5 = {
						version = buffer.readu32(buf, s + 4), numSamples = buffer.readu32(buf, s + 8),
						sampleHeadersSize = buffer.readu32(buf, s + 12), nameTableSize = buffer.readu32(buf, s + 16),
						dataSize = buffer.readu32(buf, s + 20), mode = mode,
						modeName = FSB5_CODECS[mode] or ("UNKNOWN_" .. tostring(mode)),
					}
					break
				end
			end
		end
		pos = payloadOff + sz + (if bit32.band(sz, 1) == 1 then 1 else 0)
	end

	local h = fnvStr(fnvU32(fnvU32(fnvU32(FNV1A_OFFSET, riffSize), fileVer), compatVer), bankGuidHex)
	if fsb5 ~= nil then
		h = fnvU32(fnvU32(fnvU32(h, fsb5.version), fsb5.numSamples), fsb5.mode)
	end
	return {
		totalBytes = n, riffSize = riffSize, fileVersion = fileVer, compatVersion = compatVer,
		chunks = chunks, hasProjList = hasProjList, hasBnki = hasBnki,
		bankGuidHex = bankGuidHex, fsb5 = fsb5, digestFnv1a = h,
	}
end

function FmodBankParser.resolveRealmAudioManifest(
	tgclSoundDescs: { LevelTgclParser.ParsedSoundDescriptor },
	stringsMap: ParsedStringsBank?,
	soundDefsText: string?,
	verifiedAssetMap: { [string]: string }?
): RealmAudioManifest
	local declaredBanks: { string } = {}
	if soundDefsText ~= nil then
		local seenBank: { [string]: boolean } = {}
		local pos, len = 1, #soundDefsText
		while pos <= len do
			local f = string.find(soundDefsText, 'source = "', pos, true)
			if f == nil then
				break
			end
			local sEnd = string.find(soundDefsText, '"', f + 10, true)
			if sEnd == nil then
				break
			end
			local bname = string.sub(soundDefsText, f + 10, sEnd - 1)
			if #bname > 5 and string.sub(bname, -5) == ".bank" and not seenBank[bname] then
				seenBank[bname] = true
				table.insert(declaredBanks, bname)
			end
			pos = sEnd + 1
		end
		table.sort(declaredBanks)
	end

	local entries: { ResolvedSoundEntry } = {}
	local resolvedCount, unresolvedCount, playableCount = 0, 0, 0
	local h = fnvU32(FNV1A_OFFSET, #tgclSoundDescs)
	for i = 1, #tgclSoundDescs do
		local sd = tgclSoundDescs[i]
		local rPath, guid = "", ""
		if stringsMap ~= nil and #sd.soundPath > 0 then
			local gDirect = stringsMap.pathToGuid[sd.soundPath]
			if gDirect ~= nil then
				rPath, guid = sd.soundPath, gDirect
			else
				local evPref = "event:/" .. sd.soundPath
				local gEv = stringsMap.pathToGuid[evPref]
				if gEv ~= nil then
					rPath, guid = evPref, gEv
				else
					local baseMatch = stringsMap.basenameToPath[string.lower(sd.soundPath)]
					if baseMatch ~= nil then
						rPath, guid = baseMatch, stringsMap.pathToGuid[baseMatch] or ""
					end
				end
			end
		end
		local okRes = #guid > 0
		if okRes then
			resolvedCount += 1
		else
			unresolvedCount += 1
		end
		local rbxId: string? = nil
		if verifiedAssetMap ~= nil then
			local cand = verifiedAssetMap[rPath] or verifiedAssetMap[sd.soundPath]
			if cand ~= nil and #cand > 0 then
				rbxId = cand
				playableCount += 1
			end
		end
		table.insert(entries, {
			kind = sd.kind, name = sd.name, soundPath = sd.soundPath,
			resolvedPath = rPath, guid = guid, resolved = okRes, robloxAssetId = rbxId,
		})
		h = fnvStr(fnvStr(fnvStr(h, sd.kind), sd.soundPath), guid)
	end
	return {
		descriptorCount = #entries, resolvedGuidCount = resolvedCount, unresolvedCount = unresolvedCount,
		declaredBankFiles = declaredBanks, playableRobloxAssetCount = playableCount, unbackedAudioPlayerCount = 0,
		customFmodDspAvailable = false, audioClassification = "[TERBATAS]", entries = entries, digestFnv1a = h,
	}
end

return FmodBankParser
