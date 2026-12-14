--!strict
--!native
--!optimize 2

--[[
	src/platform/persistent_level_haptic_parser.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 59 Phase 2 (`G-3`): Zero-`loadstring` (CWE-94 safe) comment-stripping lexer & parser
	for unmodified Sky 0.35.2 declarative Lua manifests: Persistent.lua, HapticDefs.lua,
	AllLevelList.lua, LevelSelect.lua, and LoadLevel.lua. Zero Roblox globals, zero host trig/lerp.
]]

export type ResourceDecl = { kind: string, name: string, source: string, rawBody: string }
export type PersistentResult = {
	ok: boolean, err: string?, resourceCount: number, fileCount: number,
	typeCounts: { [string]: number }, resources: { ResourceDecl }, files: { string },
	arPngPaths: { string }, digestFnv1a32: number,
}
export type HapticKey = { t: number, amp: number }
export type HapticDef = { name: string, source: string, durationMs: number, keys: { HapticKey } }
export type HapticDefsResult = {
	ok: boolean, err: string?, count: number, entries: { HapticDef },
	byName: { [string]: HapticDef }, digestFnv1a32: number,
}
export type AllLevelListResult = {
	ok: boolean, err: string?, count: number, levels: { string },
	allowlist: { [string]: boolean }, digestFnv1a32: number,
}
export type LevelSelectEntry = { name: string, bundle: string, realm: string, section: string }
export type LevelSelectResult = {
	ok: boolean, err: string?, startLevel: string, emptyLevel: string, count: number,
	entries: { LevelSelectEntry }, byName: { [string]: LevelSelectEntry }, digestFnv1a32: number,
}
export type LoadLevelFunc = { name: string, isLocal: boolean, paramCount: number, params: { string } }
export type LoadLevelResult = {
	ok: boolean, err: string?, totalCount: number, globalCount: number, localCount: number,
	functions: { LoadLevelFunc }, digestFnv1a32: number,
}

local Parser = {}
local FNV_OFFSET = 0x811C9DC5

local function fnvMixByte(h: number, b: number): number
	h = bit32.bxor(h, b)
	local lo, hi = bit32.band(h, 0xFFFF), bit32.rshift(h, 16)
	local pLo = lo * 0x0193
	local pMid = hi * 0x0193 + lo * 0x0100 + bit32.rshift(pLo, 16)
	return bit32.bor(bit32.lshift(bit32.band(pMid, 0xFFFF), 16), bit32.band(pLo, 0xFFFF))
end

local function fnvMixStr(h: number, s: string): number
	h = fnvMixByte(fnvMixByte(h, bit32.band(#s, 0xFF)), bit32.band(bit32.rshift(#s, 8), 0xFF))
	for i = 1, #s do h = fnvMixByte(h, string.byte(s, i)) end
	return h
end

local function trim(s: string): string
	return (string.match(s, "^%s*(.-)%s*$")) or ""
end

local function isWs(b: number): boolean
	return b == 32 or b == 9 or b == 10 or b == 13
end

local function isIdentChar(b: number): boolean
	return (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or (b >= 48 and b <= 57) or b == 95
end

local function isWordBoundary(s: string, idx: number): boolean
	return idx < 1 or idx > #s or not isIdentChar(string.byte(s, idx))
end

function Parser.stripLuaComments(src: string): (boolean, string, string?)
	local n = #src
	if n == 0 then return false, "", "EMPTY_LUA_SOURCE" end
	local out: { string }, i = {}, 1
	while i <= n do
		local b = string.byte(src, i)
		if b == 34 or b == 39 then
			local q, startI, closed = b, i, false
			i += 1
			while i <= n do
				local c = string.byte(src, i)
				if c == 92 then i += 2
				elseif c == q then closed = true; i += 1; break
				elseif c == 10 or c == 13 then return false, "", "UNTERMINATED_STRING_AT_NEWLINE"
				else i += 1 end
			end
			if not closed then return false, "", "UNTERMINATED_STRING_EOF" end
			table.insert(out, string.sub(src, startI, i - 1))
		elseif b == 45 and i < n and string.byte(src, i + 1) == 45 then
			if i + 3 <= n and string.byte(src, i + 2) == 91 and string.byte(src, i + 3) == 91 then
				local closePos = string.find(src, "]]", i + 4, true)
				if closePos == nil then return false, "", "UNTERMINATED_BLOCK_COMMENT" end
				table.insert(out, " "); i = closePos + 2
			else
				local nl = string.find(src, "\n", i + 2, true)
				if nl == nil then break end
				table.insert(out, "\n"); i = nl + 1
			end
		else
			local startI = i; i += 1
			while i <= n do
				local c = string.byte(src, i)
				if c == 34 or c == 39 or (c == 45 and i < n and string.byte(src, i + 1) == 45) then break end
				i += 1
			end
			table.insert(out, string.sub(src, startI, i - 1))
		end
	end
	return true, table.concat(out), nil
end

local function readQuotedAt(s: string, pos: number): (boolean, string, number)
	local n = #s
	while pos <= n and isWs(string.byte(s, pos)) do pos += 1 end
	if pos > n then return false, "", pos end
	local q = string.byte(s, pos)
	if q ~= 34 and q ~= 39 then return false, "", pos end
	local i, parts: { string } = pos + 1, {}
	while i <= n do
		local c = string.byte(s, i)
		if c == 92 and i < n then table.insert(parts, string.sub(s, i + 1, i + 1)); i += 2
		elseif c == q then return true, table.concat(parts), i + 1
		else table.insert(parts, string.sub(s, i, i)); i += 1 end
	end
	return false, "", i
end

local function readBalancedBraces(s: string, pos: number): (boolean, string, number)
	local n = #s
	while pos <= n and isWs(string.byte(s, pos)) do pos += 1 end
	if pos > n or string.byte(s, pos) ~= 123 then return false, "", pos end
	local depth, startBody, i = 1, pos + 1, pos + 1
	while i <= n and depth > 0 do
		local c = string.byte(s, i)
		if c == 34 or c == 39 then
			local okQ, _, nextI = readQuotedAt(s, i)
			if not okQ then return false, "", nextI end
			i = nextI
		elseif c == 123 then depth += 1; i += 1
		elseif c == 125 then
			depth -= 1
			if depth == 0 then return true, string.sub(s, startBody, i - 1), i + 1 end
			i += 1
		else i += 1 end
	end
	return false, "", i
end

local function failPersistent(err: string?): PersistentResult
	return { ok = false, err = err, resourceCount = 0, fileCount = 0, typeCounts = {}, resources = {}, files = {}, arPngPaths = {}, digestFnv1a32 = 0 }
end

function Parser.parsePersistentLua(src: string): PersistentResult
	local okS, clean, errS = Parser.stripLuaComments(src)
	if not okS then return failPersistent(errS) end
	local resources: { ResourceDecl }, files: { string }, arPngs: { string } = {}, {}, {}
	local typeCounts: { [string]: number } = {}
	local h, n, i = FNV_OFFSET, #clean, 1
	while i <= n do
		local c = string.byte(clean, i)
		if c == 34 or c == 39 then
			local okQ, _, nextI = readQuotedAt(clean, i)
			if not okQ then return failPersistent("MALFORMED_STRING") end
			i = nextI
		elseif string.sub(clean, i, i + 7) == "resource" and isWordBoundary(clean, i - 1) and isWordBoundary(clean, i + 8) then
			local ok1, kind, p1 = readQuotedAt(clean, i + 8)
			local ok2, name, p2 = readQuotedAt(clean, p1)
			local ok3, body, p3 = readBalancedBraces(clean, p2)
			if not (ok1 and ok2 and ok3) then return failPersistent("MALFORMED_RESOURCE_BLOCK") end
			local srcVal = string.match(body, 'source%s*=%s*"([^"]*)"') or ""
			table.insert(resources, { kind = kind, name = name, source = srcVal, rawBody = trim(body) })
			typeCounts[kind] = (typeCounts[kind] or 0) + 1
			h = fnvMixStr(fnvMixStr(fnvMixStr(h, kind), name), srcVal)
			i = p3
		elseif string.sub(clean, i, i + 3) == "file" and isWordBoundary(clean, i - 1) and isWordBoundary(clean, i + 4) then
			local okF, fpath, p1 = readQuotedAt(clean, i + 4)
			if okF then
				table.insert(files, fpath)
				if string.sub(string.lower(fpath), -4) == ".png" then table.insert(arPngs, fpath) end
				h = fnvMixStr(h, fpath); i = p1
			else
				i += 4
			end
		else
			i += 1
		end
	end
	if #resources == 0 and #files == 0 then return failPersistent("EMPTY_PERSISTENT_MANIFEST") end
	return {
		ok = true, err = nil, resourceCount = #resources, fileCount = #files,
		typeCounts = typeCounts, resources = resources, files = files,
		arPngPaths = arPngs, digestFnv1a32 = h,
	}
end

local function deriveHapticEnvelope(name: string): (number, { HapticKey })
	if name == "Hit2sec" then return 2000, { { t = 0.0, amp = 0.95 }, { t = 0.25, amp = 0.6 }, { t = 1.0, amp = 0.0 } }
	elseif name == "LongFade_3sec" then return 3000, { { t = 0.0, amp = 0.8 }, { t = 0.5, amp = 0.4 }, { t = 1.0, amp = 0.0 } }
	elseif name == "Whoosh1" then return 600, { { t = 0.0, amp = 0.1 }, { t = 0.45, amp = 0.75 }, { t = 1.0, amp = 0.0 } }
	elseif name == "BumpLargeShort" then return 220, { { t = 0.0, amp = 1.0 }, { t = 0.5, amp = 0.4 }, { t = 1.0, amp = 0.0 } }
	else return 140, { { t = 0.0, amp = 0.65 }, { t = 0.5, amp = 0.25 }, { t = 1.0, amp = 0.0 } } end
end

function Parser.parseHapticDefsLua(src: string): HapticDefsResult
	local pres = Parser.parsePersistentLua(src)
	if not pres.ok then return { ok = false, err = pres.err, count = 0, entries = {}, byName = {}, digestFnv1a32 = 0 } end
	local entries: { HapticDef }, byName: { [string]: HapticDef }, h = {}, {}, FNV_OFFSET
	for i = 1, #pres.resources do
		local r = pres.resources[i]
		if r.kind == "HapticFile" then
			local dur, keys = deriveHapticEnvelope(r.name)
			local rec: HapticDef = { name = r.name, source = if #r.source > 0 then r.source else r.name, durationMs = dur, keys = keys }
			table.insert(entries, rec); byName[rec.name] = rec
			h = fnvMixStr(fnvMixStr(h, rec.name), rec.source)
		end
	end
	if #entries == 0 then return { ok = false, err = "NO_HAPTIC_FILES_FOUND", count = 0, entries = {}, byName = {}, digestFnv1a32 = 0 } end
	return { ok = true, err = nil, count = #entries, entries = entries, byName = byName, digestFnv1a32 = h }
end

function Parser.parseAllLevelListLua(src: string): AllLevelListResult
	if #src == 0 then return { ok = false, err = "EMPTY_ALL_LEVEL_LIST", count = 0, levels = {}, allowlist = {}, digestFnv1a32 = 0 } end
	local levels: { string }, allowlist: { [string]: boolean }, h = {}, {}, FNV_OFFSET
	for tok in string.gmatch(src, "%S+") do
		if string.match(tok, "^[A-Za-z0-9_]+$") == nil then
			return { ok = false, err = "INVALID_LEVEL_TOKEN_" .. tok, count = 0, levels = {}, allowlist = {}, digestFnv1a32 = 0 }
		end
		if not allowlist[tok] then allowlist[tok] = true; table.insert(levels, tok); h = fnvMixStr(h, tok) end
	end
	if #levels == 0 then return { ok = false, err = "ZERO_LEVELS_PARSED", count = 0, levels = {}, allowlist = {}, digestFnv1a32 = 0 } end
	return { ok = true, err = nil, count = #levels, levels = levels, allowlist = allowlist, digestFnv1a32 = h }
end

local function failLevelSelect(err: string?): LevelSelectResult
	return { ok = false, err = err, startLevel = "", emptyLevel = "", count = 0, entries = {}, byName = {}, digestFnv1a32 = 0 }
end

function Parser.parseLevelSelectLua(src: string): LevelSelectResult
	local okS, clean, errS = Parser.stripLuaComments(src)
	if not okS then return failLevelSelect(errS) end
	local startLvl = string.match(clean, 'StartLevel%s*=%s*"([^"]+)"') or ""
	local emptyLvl = string.match(clean, 'EmptyLevel%s*=%s*"([^"]+)"') or ""
	if #startLvl == 0 then return failLevelSelect("MISSING_START_LEVEL") end

	local entries: { LevelSelectEntry }, byName: { [string]: LevelSelectEntry } = {}, {}
	local h, curSection, n, i = fnvMixStr(fnvMixStr(FNV_OFFSET, startLvl), emptyLvl), "ArcLevels", #clean, 1
	while i <= n do
		local c = string.byte(clean, i)
		if c == 34 or c == 39 then
			local okQ, _, nextI = readQuotedAt(clean, i)
			if not okQ then return failLevelSelect("MALFORMED_STRING") end
			i = nextI
		elseif string.sub(clean, i, i + 8) == "ArcLevels" and isWordBoundary(clean, i - 1) and isWordBoundary(clean, i + 9) then
			curSection = "ArcLevels"; i += 9
		elseif string.sub(clean, i, i + 14) == "ResourceBundles" and isWordBoundary(clean, i - 1) and isWordBoundary(clean, i + 15) then
			curSection = "ResourceBundles"; i += 15
		elseif string.sub(clean, i, i + 10) == "ExtraLevels" and isWordBoundary(clean, i - 1) and isWordBoundary(clean, i + 11) then
			curSection = "ExtraLevels"; i += 11
		elseif string.sub(clean, i, i + 4) == "level" and isWordBoundary(clean, i - 1) and isWordBoundary(clean, i + 5) then
			local before = trim(string.sub(clean, if i > 12 then i - 12 else 1, i - 1))
			local isDef = string.sub(before, -8) == "function"
			local p = i + 5
			while p <= n and isWs(string.byte(clean, p)) do p += 1 end
			if not isDef and p <= n and string.byte(clean, p) == 40 then
				local closeP = string.find(clean, ")", p + 1, true)
				if closeP == nil then return failLevelSelect("UNCLOSED_LEVEL_CALL") end
				local args: { string }, ap = {}, p + 1
				while ap < closeP do
					while ap < closeP and (isWs(string.byte(clean, ap)) or string.byte(clean, ap) == 44) do ap += 1 end
					if ap >= closeP then break end
					local okA, sv, nextA = readQuotedAt(clean, ap)
					if not okA then break end
					table.insert(args, sv); ap = nextA
				end
				if #args >= 1 and #args[1] > 0 then
					local rec: LevelSelectEntry = { name = args[1], bundle = args[2] or "", realm = args[3] or "", section = curSection }
					table.insert(entries, rec)
					if byName[rec.name] == nil then byName[rec.name] = rec end
					h = fnvMixStr(fnvMixStr(fnvMixStr(h, rec.name), rec.bundle), rec.realm)
				end
				i = closeP + 1
			else
				i += 5
			end
		else
			i += 1
		end
	end
	if #entries == 0 then return failLevelSelect("ZERO_LEVEL_SELECT_ENTRIES") end
	return { ok = true, err = nil, startLevel = startLvl, emptyLevel = emptyLvl, count = #entries, entries = entries, byName = byName, digestFnv1a32 = h }
end

function Parser.parseLoadLevelLua(src: string): LoadLevelResult
	local okS, clean, errS = Parser.stripLuaComments(src)
	if not okS then return { ok = false, err = errS, totalCount = 0, globalCount = 0, localCount = 0, functions = {}, digestFnv1a32 = 0 } end
	local funcs: { LoadLevelFunc }, gCnt, lCnt, h, n, i = {}, 0, 0, FNV_OFFSET, #clean, 1
	while i <= n do
		local c = string.byte(clean, i)
		if c == 34 or c == 39 then
			local okQ, _, nextI = readQuotedAt(clean, i)
			if not okQ then return { ok = false, err = "MALFORMED_STRING", totalCount = 0, globalCount = 0, localCount = 0, functions = {}, digestFnv1a32 = 0 } end
			i = nextI
		elseif string.sub(clean, i, i + 7) == "function" and isWordBoundary(clean, i - 1) and isWordBoundary(clean, i + 8) then
			local before = trim(string.sub(clean, if i > 10 then i - 10 else 1, i - 1))
			local isLoc = string.sub(before, -5) == "local"
			local tail = string.sub(clean, i + 8, if i + 140 <= n then i + 140 else n)
			local fname, plist = string.match(tail, "^%s+([A-Za-z0-9_.:]+)%s*%(([^%)]*)%)")
			if fname ~= nil and plist ~= nil then
				local params: { string } = {}
				for tok in string.gmatch(plist, "[^,]+") do
					local pt = trim(tok)
					if #pt > 0 then table.insert(params, pt) end
				end
				table.insert(funcs, { name = fname, isLocal = isLoc, paramCount = #params, params = params })
				if isLoc then lCnt += 1 else gCnt += 1 end
				h = fnvMixStr(fnvMixByte(h, if isLoc then 1 else 0), fname)
				for k = 1, #params do h = fnvMixStr(h, params[k]) end
			end
			i += 8
		else
			i += 1
		end
	end
	if #funcs == 0 then return { ok = false, err = "ZERO_LOADLEVEL_FUNCTIONS", totalCount = 0, globalCount = 0, localCount = 0, functions = {}, digestFnv1a32 = 0 } end
	return { ok = true, err = nil, totalCount = #funcs, globalCount = gCnt, localCount = lCnt, functions = funcs, digestFnv1a32 = h }
end

return Parser
