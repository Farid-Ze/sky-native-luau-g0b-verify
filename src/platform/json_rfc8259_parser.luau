--!strict
--!native
--!optimize 2

--[[
	src/platform/json_rfc8259_parser.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (segregated from pure [EKSAK 1:1] core).
	Strict Pure-Luau RFC 8259 JSON Decoder (`parseBuffer`, `parseString`).
	ZERO `HttpService`, ZERO Roblox globals, ZERO `loadstring`, ZERO host transcendentals.
	Fail-closed on empty input, UTF-8 BOM, trailing commas/garbage, control bytes `< 0x20`,
	leading zeros/plus, trailing decimals, empty exponents, `NaN`/`Inf`, depth `> 64`,
	bad escapes, and lone UTF-16 surrogates. Uses frozen `JsonParser.NULL` sentinel.
]]

local JsonParser = {}

export type JsonNull = { __json_null: boolean }

local NULL_SENTINEL: JsonNull = table.freeze({ __json_null = true })
local MAX_DEPTH = 64

JsonParser.NULL = NULL_SENTINEL
JsonParser.MAX_DEPTH = MAX_DEPTH

local function hexVal(b: number): number
	if b >= 48 and b <= 57 then return b - 48
	elseif b >= 65 and b <= 70 then return b - 55
	elseif b >= 97 and b <= 102 then return b - 87
	end
	return -1
end

local function parseHex4(buf: buffer, pos: number, len: number): number
	if pos + 4 > len then error("ERR_JSON_BAD_ESCAPE: truncated \\uXXXX") end
	local h0 = hexVal(buffer.readu8(buf, pos))
	local h1 = hexVal(buffer.readu8(buf, pos + 1))
	local h2 = hexVal(buffer.readu8(buf, pos + 2))
	local h3 = hexVal(buffer.readu8(buf, pos + 3))
	if h0 < 0 or h1 < 0 or h2 < 0 or h3 < 0 then error("ERR_JSON_BAD_ESCAPE: bad hex") end
	return h0 * 4096 + h1 * 256 + h2 * 16 + h3
end

local function skipWs(buf: buffer, pos: number, len: number): number
	while pos < len do
		local b = buffer.readu8(buf, pos)
		if b == 32 or b == 9 or b == 10 or b == 13 then pos += 1 else break end
	end
	return pos
end

local function parseStringVal(buf: buffer, pos: number, len: number): (string, number)
	pos += 1
	local start = pos
	local parts: { string }? = nil
	while pos < len do
		local b = buffer.readu8(buf, pos)
		if b == 34 then
			if parts == nil then return buffer.readstring(buf, start, pos - start), pos + 1 end
			if pos > start then table.insert(parts, buffer.readstring(buf, start, pos - start)) end
			return table.concat(parts), pos + 1
		elseif b == 92 then
			if parts == nil then parts = {} end
			local p = parts :: { string }
			if pos > start then table.insert(p, buffer.readstring(buf, start, pos - start)) end
			pos += 1
			if pos >= len then error("ERR_JSON_BAD_ESCAPE: unterminated") end
			local esc = buffer.readu8(buf, pos)
			pos += 1
			if esc == 34 then table.insert(p, '"')
			elseif esc == 92 then table.insert(p, "\\")
			elseif esc == 47 then table.insert(p, "/")
			elseif esc == 98 then table.insert(p, "\b")
			elseif esc == 102 then table.insert(p, "\f")
			elseif esc == 110 then table.insert(p, "\n")
			elseif esc == 114 then table.insert(p, "\r")
			elseif esc == 116 then table.insert(p, "\t")
			elseif esc == 117 then
				local cp = parseHex4(buf, pos, len)
				pos += 4
				if cp >= 0xD800 and cp <= 0xDBFF then
					if pos + 6 > len or buffer.readu8(buf, pos) ~= 92 or buffer.readu8(buf, pos + 1) ~= 117 then
						error("ERR_JSON_BAD_ESCAPE: lone high surrogate")
					end
					local lo = parseHex4(buf, pos + 2, len)
					if lo < 0xDC00 or lo > 0xDFFF then error("ERR_JSON_BAD_ESCAPE: bad low surrogate") end
					pos += 6
					table.insert(p, utf8.char(0x10000 + (cp - 0xD800) * 1024 + (lo - 0xDC00)))
				elseif cp >= 0xDC00 and cp <= 0xDFFF then
					error("ERR_JSON_BAD_ESCAPE: lone low surrogate")
				else
					table.insert(p, utf8.char(cp))
				end
			else
				error(string.format("ERR_JSON_BAD_ESCAPE: 0x%02X", esc))
			end
			start = pos
		elseif b < 0x20 then
			error(string.format("ERR_JSON_SYNTAX: control byte 0x%02X", b))
		else
			pos += 1
		end
	end
	error("ERR_JSON_SYNTAX: unterminated string")
end

local function parseNumberVal(buf: buffer, pos: number, len: number): (number, number)
	local start = pos
	local b = buffer.readu8(buf, pos)
	if b == 45 then
		pos += 1
		if pos >= len then error("ERR_JSON_BAD_NUMBER: trailing minus") end
		b = buffer.readu8(buf, pos)
	end
	if b == 48 then
		pos += 1
		if pos < len then
			local nxt = buffer.readu8(buf, pos)
			if nxt >= 48 and nxt <= 57 then error("ERR_JSON_BAD_NUMBER: leading zero") end
		end
	elseif b >= 49 and b <= 57 then
		pos += 1
		while pos < len do
			local d = buffer.readu8(buf, pos)
			if d >= 48 and d <= 57 then pos += 1 else break end
		end
	else
		error("ERR_JSON_BAD_NUMBER: expected digit")
	end
	if pos < len and buffer.readu8(buf, pos) == 46 then
		pos += 1
		if pos >= len then error("ERR_JSON_BAD_NUMBER: trailing dot") end
		local d0 = buffer.readu8(buf, pos)
		if d0 < 48 or d0 > 57 then error("ERR_JSON_BAD_NUMBER: bad fraction") end
		pos += 1
		while pos < len do
			local d = buffer.readu8(buf, pos)
			if d >= 48 and d <= 57 then pos += 1 else break end
		end
	end
	if pos < len then
		local eb = buffer.readu8(buf, pos)
		if eb == 101 or eb == 69 then
			pos += 1
			if pos < len then
				local sb = buffer.readu8(buf, pos)
				if sb == 43 or sb == 45 then pos += 1 end
			end
			if pos >= len then error("ERR_JSON_BAD_NUMBER: empty exponent") end
			local d0 = buffer.readu8(buf, pos)
			if d0 < 48 or d0 > 57 then error("ERR_JSON_BAD_NUMBER: bad exponent") end
			pos += 1
			while pos < len do
				local d = buffer.readu8(buf, pos)
				if d >= 48 and d <= 57 then pos += 1 else break end
			end
		end
	end
	local numStr = buffer.readstring(buf, start, pos - start)
	local num = tonumber(numStr)
	if num == nil or num ~= num or math.abs(num) >= math.huge then
		error("ERR_JSON_BAD_NUMBER: non-finite " .. numStr)
	end
	return num, pos
end

local parseValue: (buf: buffer, pos: number, len: number, depth: number) -> (any, number)

local function parseArray(buf: buffer, pos: number, len: number, depth: number): ({ any }, number)
	if depth > MAX_DEPTH then error("ERR_JSON_MAX_DEPTH: depth > 64") end
	pos = skipWs(buf, pos + 1, len)
	local arr: { any } = {}
	if pos < len and buffer.readu8(buf, pos) == 93 then return arr, pos + 1 end
	local idx = 0
	while true do
		local val: any
		val, pos = parseValue(buf, pos, len, depth)
		idx += 1
		arr[idx] = val
		pos = skipWs(buf, pos, len)
		if pos >= len then error("ERR_JSON_SYNTAX: unterminated array") end
		local sep = buffer.readu8(buf, pos)
		if sep == 93 then return arr, pos + 1
		elseif sep == 44 then
			pos = skipWs(buf, pos + 1, len)
			if pos >= len or buffer.readu8(buf, pos) == 93 then error("ERR_JSON_SYNTAX: trailing comma") end
		else
			error("ERR_JSON_SYNTAX: expected ',' or ']'")
		end
	end
end

local function parseObject(buf: buffer, pos: number, len: number, depth: number): ({ [string]: any }, number)
	if depth > MAX_DEPTH then error("ERR_JSON_MAX_DEPTH: depth > 64") end
	pos = skipWs(buf, pos + 1, len)
	local obj: { [string]: any } = {}
	if pos < len and buffer.readu8(buf, pos) == 125 then return obj, pos + 1 end
	while true do
		if pos >= len or buffer.readu8(buf, pos) ~= 34 then error("ERR_JSON_SYNTAX: expected key") end
		local key: string
		key, pos = parseStringVal(buf, pos, len)
		pos = skipWs(buf, pos, len)
		if pos >= len or buffer.readu8(buf, pos) ~= 58 then error("ERR_JSON_SYNTAX: expected ':'") end
		pos = skipWs(buf, pos + 1, len)
		local val: any
		val, pos = parseValue(buf, pos, len, depth)
		obj[key] = val
		pos = skipWs(buf, pos, len)
		if pos >= len then error("ERR_JSON_SYNTAX: unterminated object") end
		local sep = buffer.readu8(buf, pos)
		if sep == 125 then return obj, pos + 1
		elseif sep == 44 then
			pos = skipWs(buf, pos + 1, len)
			if pos >= len or buffer.readu8(buf, pos) == 125 then error("ERR_JSON_SYNTAX: trailing comma") end
		else
			error("ERR_JSON_SYNTAX: expected ',' or '}'")
		end
	end
end

parseValue = function(buf: buffer, pos: number, len: number, depth: number): (any, number)
	pos = skipWs(buf, pos, len)
	if pos >= len then error("ERR_JSON_SYNTAX: unexpected EOF") end
	local b = buffer.readu8(buf, pos)
	if b == 123 then return parseObject(buf, pos, len, depth + 1)
	elseif b == 91 then return parseArray(buf, pos, len, depth + 1)
	elseif b == 34 then return parseStringVal(buf, pos, len)
	elseif b == 45 or (b >= 48 and b <= 57) then return parseNumberVal(buf, pos, len)
	elseif b == 116 then
		if pos + 4 <= len and buffer.readstring(buf, pos, 4) == "true" then return true, pos + 4 end
		error("ERR_JSON_SYNTAX: bad literal 't'")
	elseif b == 102 then
		if pos + 5 <= len and buffer.readstring(buf, pos, 5) == "false" then return false, pos + 5 end
		error("ERR_JSON_SYNTAX: bad literal 'f'")
	elseif b == 110 then
		if pos + 4 <= len and buffer.readstring(buf, pos, 4) == "null" then return NULL_SENTINEL, pos + 4 end
		error("ERR_JSON_SYNTAX: bad literal 'n'")
	elseif b == 43 then
		error("ERR_JSON_BAD_NUMBER: leading plus forbidden")
	end
	error(string.format("ERR_JSON_SYNTAX: unexpected byte 0x%02X at %d", b, pos))
end

function JsonParser.parseBuffer(buf: buffer): any
	local len = buffer.len(buf)
	if len <= 0 then error("ERR_JSON_SYNTAX: empty buffer") end
	if len >= 3 and buffer.readu8(buf, 0) == 0xEF and buffer.readu8(buf, 1) == 0xBB and buffer.readu8(buf, 2) == 0xBF then
		error("ERR_JSON_SYNTAX: UTF-8 BOM forbidden")
	end
	local val, pos = parseValue(buf, 0, len, 0)
	pos = skipWs(buf, pos, len)
	if pos ~= len then error(string.format("ERR_JSON_SYNTAX: trailing garbage at %d", pos)) end
	return val
end

function JsonParser.parseString(src: string): any
	if #src == 0 then error("ERR_JSON_SYNTAX: empty string") end
	return JsonParser.parseBuffer(buffer.fromstring(src))
end

return JsonParser
