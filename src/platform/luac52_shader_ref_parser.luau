--!strict
--!native
--!optimize 2

--[[
	src/platform/luac52_shader_ref_parser.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 58 Phase 2 (`G-3`): Pure-Luau bounds-checked (`CWE-125`/`CWE-190`) exact-EOF binary
	metadata parsers for unmodified Sky 0.35.2 assets:
	  1. `inspectLuac52Chunk(buf)` — PUC-Rio Lua 5.2 LP64/ILP32 `.luac` inspector (`0` loadstring,
	     opcode `< 40` verification, recursive `LoadFunction` prototype/constant/upvalue/debug tree).
	  2. `parseShaderRef(buf)` — Sky `.android.ref` (`0x00000394`, verified from `0x00D8B2EC`)
	     shader reflection parser (`stageKind in {0, 3, 4}`, interface blocks, uniforms, samplers;
	     explicitly sets `customGpuShadersAvailable = false` `[TERBATAS]`).
	Zero Roblox globals, zero host math transcendentals, zero synthetic assets.
]]

export type LuacInspectResult = {
	ok: boolean, errorCode: string?, bytes: number, sizeofSizet: number, exactEof: boolean,
	protoCount: number, instCount: number, constCount: number, upvalCount: number,
	locvarCount: number, lineinfoCount: number, maxProtoDepth: number,
	digestFnv1a32: number, sampleStrings: { string },
}

export type ShaderStageSummary = {
	stageKind: number, entries: { string }, blockCount: number,
	inAttrCount: number, outVarCount: number, stageResCount: number, pushMemberCount: number,
}

export type ShaderRefResult = {
	ok: boolean, errorCode: string?, bytes: number, magic: number, stageCount: number,
	stageKinds: { number }, entryCount: number, blockCount: number, memberCount: number,
	inAttrCount: number, outVarCount: number, stageResCount: number, pushMemberCount: number,
	uniformCount: number, resourceCount: number, exactEof: boolean, customGpuShadersAvailable: boolean,
	digestFnv1a32: number, stages: { ShaderStageSummary }, uniformNames: { string }, resourceNames: { string },
}

local Luac52ShaderRefParser = {}
local FNV_OFFSET = 0x811C9DC5
local FNV_PRIME = 0x01000193
local SHADER_REF_MAGIC = 0x00000394
local MAX_PROTO_DEPTH = 64

local function fnvByte(h: number, b: number): number
	local x = bit32.bxor(h, b)
	local lo = bit32.band(x, 0xFFFF) * FNV_PRIME
	local hi = bit32.band(bit32.rshift(x, 16) * FNV_PRIME, 0xFFFF)
	return bit32.band(lo + hi * 65536, 0xFFFFFFFF)
end

local function fnvU32(h: number, v: number): number
	local u = bit32.band(v, 0xFFFFFFFF)
	h = fnvByte(h, bit32.band(u, 0xFF))
	h = fnvByte(h, bit32.band(bit32.rshift(u, 8), 0xFF))
	h = fnvByte(h, bit32.band(bit32.rshift(u, 16), 0xFF))
	return fnvByte(h, bit32.band(bit32.rshift(u, 24), 0xFF))
end

local function fnvBufSpan(h: number, buf: buffer, off: number, len: number): number
	for i = 0, len - 1 do
		h = fnvByte(h, buffer.readu8(buf, off + i))
	end
	return h
end

local function fnvStr(h: number, s: string): number
	for i = 1, #s do
		h = fnvByte(h, string.byte(s, i))
	end
	return h
end

local function readPaddedCstr(buf: buffer, off: number, width: number): string
	local endIdx = width
	for i = 0, width - 1 do
		if buffer.readu8(buf, off + i) == 0 then
			endIdx = i
			break
		end
	end
	return if endIdx > 0 then buffer.readstring(buf, off, endIdx) else ""
end

local function failLuac(code: string, n: number): LuacInspectResult
	return {
		ok = false, errorCode = code, bytes = n, sizeofSizet = 0, exactEof = false,
		protoCount = 0, instCount = 0, constCount = 0, upvalCount = 0,
		locvarCount = 0, lineinfoCount = 0, maxProtoDepth = 0, digestFnv1a32 = 0, sampleStrings = {},
	}
end

function Luac52ShaderRefParser.inspectLuac52Chunk(buf: buffer): LuacInspectResult
	local n = buffer.len(buf)
	if n < 18 then return failLuac("LUAC_TRUNCATED_HEADER", n) end
	if buffer.readu8(buf, 0) ~= 0x1B or buffer.readu8(buf, 1) ~= 0x4C or buffer.readu8(buf, 2) ~= 0x75 or buffer.readu8(buf, 3) ~= 0x61 then
		return failLuac("LUAC_BAD_MAGIC", n)
	end
	local ver, fmt, endian, szInt = buffer.readu8(buf, 4), buffer.readu8(buf, 5), buffer.readu8(buf, 6), buffer.readu8(buf, 7)
	local szSizet, szInst, szNum, integral = buffer.readu8(buf, 8), buffer.readu8(buf, 9), buffer.readu8(buf, 10), buffer.readu8(buf, 11)
	if ver ~= 0x52 or fmt ~= 0 or endian ~= 1 or szInt ~= 4 or (szSizet ~= 4 and szSizet ~= 8) or szInst ~= 4 or szNum ~= 8 or integral ~= 0 then
		return failLuac("LUAC_UNSUPPORTED_FORMAT", n)
	end
	if buffer.readu8(buf, 12) ~= 0x19 or buffer.readu8(buf, 13) ~= 0x93 or buffer.readu8(buf, 14) ~= 0x0D or buffer.readu8(buf, 15) ~= 0x0A or buffer.readu8(buf, 16) ~= 0x1A or buffer.readu8(buf, 17) ~= 0x0A then
		return failLuac("LUAC_BAD_TAIL", n)
	end

	local pos, protoCount, instCount, constCount, upvalCount, locvarCount, lineinfoCount, maxDepth = 18, 0, 0, 0, 0, 0, 0, 0
	local fnv = FNV_OFFSET
	local sampleStrings: { string } = {}
	local errCode: string? = nil

	local function readU8(): number?
		if pos + 1 > n then errCode = "LUAC_TRUNCATED_U8"; return nil end
		local v = buffer.readu8(buf, pos); pos += 1; return v
	end
	local function readI32(): number?
		if pos + 4 > n then errCode = "LUAC_TRUNCATED_I32"; return nil end
		local v = buffer.readi32(buf, pos); pos += 4; return v
	end
	local function readU32(): number?
		if pos + 4 > n then errCode = "LUAC_TRUNCATED_U32"; return nil end
		local v = buffer.readu32(buf, pos); pos += 4; return v
	end
	local function readLString(): string?
		local slen: number = 0
		if szSizet == 8 then
			if pos + 8 > n then errCode = "LUAC_TRUNCATED_SIZET"; return nil end
			local lo, hi = buffer.readu32(buf, pos), buffer.readu32(buf, pos + 4)
			pos += 8
			if hi ~= 0 then errCode = "LUAC_SIZET_OVERFLOW"; return nil end
			slen = lo
		else
			local lo = readU32()
			if lo == nil then return nil end
			slen = lo
		end
		if slen == 0 then return "" end
		if slen > n - pos then errCode = "LUAC_TRUNCATED_STRING"; return nil end
		if buffer.readu8(buf, pos + slen - 1) ~= 0 then errCode = "LUAC_STRING_MISSING_NUL"; return nil end
		local s = if slen > 1 then buffer.readstring(buf, pos, slen - 1) else ""
		pos += slen
		return s
	end

	local function loadFunction(depth: number): boolean
		if depth > MAX_PROTO_DEPTH then errCode = "LUAC_PROTO_DEPTH_OVERFLOW"; return false end
		protoCount += 1
		if depth > maxDepth then maxDepth = depth end
		local linedef, lastlinedef = readI32(), readI32()
		local numparams, isVararg, maxstack = readU8(), readU8(), readU8()
		if linedef == nil or lastlinedef == nil or numparams == nil or isVararg == nil or maxstack == nil then return false end
		fnv = fnvU32(fnvU32(fnv, linedef), lastlinedef)
		fnv = fnvU32(fnv, bit32.bor(bit32.lshift(numparams, 16), bit32.lshift(isVararg, 8), maxstack))

		local ncode = readI32()
		if ncode == nil or ncode < 0 or ncode > math.floor((n - pos) / 4) then errCode = "LUAC_BAD_NCODE"; return false end
		fnv = fnvU32(fnv, ncode)
		for _ = 1, ncode do
			local inst = readU32()
			if inst == nil then return false end
			if bit32.band(inst, 0x3F) >= 40 then errCode = "LUAC_INVALID_OPCODE"; return false end
			fnv = fnvU32(fnv, inst)
		end
		instCount += ncode

		local nk = readI32()
		if nk == nil or nk < 0 or nk > n - pos then errCode = "LUAC_BAD_NK"; return false end
		fnv = fnvU32(fnv, nk)
		constCount += nk
		for _ = 1, nk do
			local tag = readU8()
			if tag == nil then return false end
			fnv = fnvU32(fnv, tag)
			if tag == 0 then
				-- LUA_TNIL
			elseif tag == 1 then
				local b = readU8(); if b == nil then return false end; fnv = fnvU32(fnv, b)
			elseif tag == 3 then
				local lo, hi = readU32(), readU32(); if lo == nil or hi == nil then return false end; fnv = fnvU32(fnvU32(fnv, lo), hi)
			elseif tag == 4 then
				local s = readLString(); if s == nil then return false end; fnv = fnvStr(fnv, s)
				if #sampleStrings < 12 then table.insert(sampleStrings, s) end
			else
				errCode = "LUAC_INVALID_CONST_TAG"; return false
			end
		end

		local np = readI32()
		if np == nil or np < 0 or np > n - pos then errCode = "LUAC_BAD_NP"; return false end
		fnv = fnvU32(fnv, np)
		for _ = 1, np do
			if not loadFunction(depth + 1) then return false end
		end

		local nups = readI32()
		if nups == nil or nups < 0 or nups > math.floor((n - pos) / 2) then errCode = "LUAC_BAD_NUPS"; return false end
		upvalCount += nups
		fnv = fnvU32(fnv, nups)
		for _ = 1, nups do
			local instack, idx = readU8(), readU8()
			if instack == nil or idx == nil then return false end
			fnv = fnvU32(fnv, bit32.bor(bit32.lshift(instack, 8), idx))
		end

		local src = readLString()
		if src == nil then return false end
		fnv = fnvStr(fnv, src)

		local nlines = readI32()
		if nlines == nil or nlines < 0 or nlines > math.floor((n - pos) / 4) then errCode = "LUAC_BAD_NLINES"; return false end
		lineinfoCount += nlines
		fnv = fnvU32(fnv, nlines)
		for _ = 1, nlines do
			local ln = readU32(); if ln == nil then return false end; fnv = fnvU32(fnv, ln)
		end

		local nloc = readI32()
		if nloc == nil or nloc < 0 or nloc > n - pos then errCode = "LUAC_BAD_NLOCVARS"; return false end
		locvarCount += nloc
		fnv = fnvU32(fnv, nloc)
		for _ = 1, nloc do
			local vn, spc, epc = readLString(), readI32(), readI32()
			if vn == nil or spc == nil or epc == nil then return false end
			fnv = fnvU32(fnvU32(fnvStr(fnv, vn), spc), epc)
		end

		local nupn = readI32()
		if nupn == nil or nupn < 0 or nupn > n - pos then errCode = "LUAC_BAD_NUPNAMES"; return false end
		fnv = fnvU32(fnv, nupn)
		for _ = 1, nupn do
			local un = readLString(); if un == nil then return false end; fnv = fnvStr(fnv, un)
		end
		return true
	end

	if not loadFunction(1) then return failLuac(errCode or "LUAC_PARSE_ERROR", n) end
	if pos ~= n then return failLuac("LUAC_TRAILING_BYTES", n) end
	return {
		ok = true, errorCode = nil, bytes = n, sizeofSizet = szSizet, exactEof = true,
		protoCount = protoCount, instCount = instCount, constCount = constCount, upvalCount = upvalCount,
		locvarCount = locvarCount, lineinfoCount = lineinfoCount, maxProtoDepth = maxDepth,
		digestFnv1a32 = fnv, sampleStrings = sampleStrings,
	}
end

local function failRef(code: string, n: number): ShaderRefResult
	return {
		ok = false, errorCode = code, bytes = n, magic = 0, stageCount = 0, stageKinds = {},
		entryCount = 0, blockCount = 0, memberCount = 0, inAttrCount = 0, outVarCount = 0,
		stageResCount = 0, pushMemberCount = 0, uniformCount = 0, resourceCount = 0,
		exactEof = false, customGpuShadersAvailable = false, digestFnv1a32 = 0,
		stages = {}, uniformNames = {}, resourceNames = {},
	}
end

function Luac52ShaderRefParser.parseShaderRef(buf: buffer): ShaderRefResult
	local n = buffer.len(buf)
	if n < 16 then return failRef("REF_TRUNCATED_HEADER", n) end
	local magic, stageCnt, uniformCnt, resourceCnt = buffer.readu32(buf, 0), buffer.readu32(buf, 4), buffer.readu32(buf, 8), buffer.readu32(buf, 12)
	if magic ~= SHADER_REF_MAGIC then return failRef("REF_BAD_MAGIC", n) end
	if stageCnt > 32 or uniformCnt > 4096 or resourceCnt > 4096 then return failRef("REF_COUNT_OVERFLOW", n) end

	local pos = 16
	local fnv = fnvU32(fnvU32(fnvU32(fnvU32(FNV_OFFSET, magic), stageCnt), uniformCnt), resourceCnt)
	local stages: { ShaderStageSummary } = {}
	local stageKinds: { number } = {}
	local totalEntries, totalBlocks, totalMembers, totalIn, totalOut, totalSres, totalPush = 0, 0, 0, 0, 0, 0, 0

	for _ = 1, stageCnt do
		if pos + 12 > n then return failRef("REF_TRUNCATED_STAGE", n) end
		local stageKind = buffer.readu8(buf, pos)
		local entryCnt, blockCnt = buffer.readu8(buf, pos + 1), buffer.readu8(buf, pos + 2)
		local inCnt, outCnt, sresCnt, pushCnt = buffer.readu8(buf, pos + 3), buffer.readu8(buf, pos + 4), buffer.readu8(buf, pos + 5), buffer.readu8(buf, pos + 6)
		if stageKind ~= 0 and stageKind ~= 3 and stageKind ~= 4 then return failRef("REF_INVALID_STAGE_KIND", n) end
		fnv = fnvBufSpan(fnv, buf, pos, 12); pos += 12
		table.insert(stageKinds, stageKind)

		local entries: { string } = {}
		if entryCnt * 32 > n - pos then return failRef("REF_TRUNCATED_ENTRIES", n) end
		for _ = 1, entryCnt do
			table.insert(entries, readPaddedCstr(buf, pos, 32))
			fnv = fnvBufSpan(fnv, buf, pos, 32); pos += 32
		end
		totalEntries += entryCnt

		for _ = 1, blockCnt do
			if 32 > n - pos then return failRef("REF_TRUNCATED_BLOCK", n) end
			local memCnt = buffer.readu16(buf, pos + 30)
			fnv = fnvBufSpan(fnv, buf, pos, 32); pos += 32
			local memBytes = memCnt * 36
			if memBytes > n - pos then return failRef("REF_TRUNCATED_BLOCK_MEMBERS", n) end
			fnv = fnvBufSpan(fnv, buf, pos, memBytes); pos += memBytes
			totalMembers += memCnt
		end
		totalBlocks += blockCnt

		local tailBytes = (inCnt + outCnt + sresCnt) * 32 + pushCnt * 36 + 8
		if tailBytes > n - pos then return failRef("REF_TRUNCATED_STAGE_TAIL", n) end
		fnv = fnvBufSpan(fnv, buf, pos, tailBytes); pos += tailBytes
		totalIn += inCnt; totalOut += outCnt; totalSres += sresCnt; totalPush += pushCnt
		table.insert(stages, {
			stageKind = stageKind, entries = entries, blockCount = blockCnt,
			inAttrCount = inCnt, outVarCount = outCnt, stageResCount = sresCnt, pushMemberCount = pushCnt,
		})
	end

	local globBytes = (uniformCnt + resourceCnt) * 48
	if globBytes > n - pos then return failRef("REF_TRUNCATED_GLOBAL_TAIL", n) end
	local uniformNames: { string } = {}
	for _ = 1, uniformCnt do
		if #uniformNames < 16 then table.insert(uniformNames, readPaddedCstr(buf, pos, 32)) end
		fnv = fnvBufSpan(fnv, buf, pos, 48); pos += 48
	end
	local resourceNames: { string } = {}
	for _ = 1, resourceCnt do
		if #resourceNames < 16 then table.insert(resourceNames, readPaddedCstr(buf, pos, 32)) end
		fnv = fnvBufSpan(fnv, buf, pos, 48); pos += 48
	end
	if pos ~= n then return failRef("REF_TRAILING_BYTES", n) end
	return {
		ok = true, errorCode = nil, bytes = n, magic = magic, stageCount = stageCnt, stageKinds = stageKinds,
		entryCount = totalEntries, blockCount = totalBlocks, memberCount = totalMembers,
		inAttrCount = totalIn, outVarCount = totalOut, stageResCount = totalSres, pushMemberCount = totalPush,
		uniformCount = uniformCnt, resourceCount = resourceCnt, exactEof = true,
		customGpuShadersAvailable = false, digestFnv1a32 = fnv, stages = stages,
		uniformNames = uniformNames, resourceNames = resourceNames,
	}
end

return Luac52ShaderRefParser
