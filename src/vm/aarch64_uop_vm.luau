--!strict
--!native
--!optimize 2

--[[
	src/vm/aarch64_uop_vm.luau
	Tier-2 Cold-Path Pre-Decoded Packed-uOp AArch64 Software VM (Session 32).

	Architecture:
	  - Fixed O(1) Native CodeGen footprint (~100-200 KiB x64/a64) regardless of how many
	    thousands of cold 1P Sky functions are mounted.
	  - ZERO Luau closures per cold FDE; each instruction is packed as a fixed 16-byte
	    little-endian uOp inside a single flat `buffer`:
	      +0  u16  opcode  (0..31 Control/Sys, 32..63 Int/ALU, 64..95 Mem, 96..127 Scalar FP, 128..159 NEON128)
	      +2  u8   rd
	      +3  u8   rn
	      +4  u8   rm
	      +5  u8   ra
	      +6  u16  aux
	      +8  u32  immLo
	      +12 u32  immHi
	  - Operates directly on the shared `AArch64Cpu.CpuState` (exact same GPR/SP/NZCV/Q0..Q3
	    SoA register file, 2-Tier Generation-Tagged Software TLB, LinearMemory, DeterministicHeap,
	    ELF pages, Bionic libm, libc_pure, libcxx_pure, and C++ vtables).
	  - Seamless 4-way Hybrid Tier-1 AOT-Hot <-> Tier-2 Cold-uOp-VM interoperability via
	    `cpu.fnTable` (Hot priority) and `cpu.coldFallback` (Cold fallback), using an explicit
	    non-recursive `retStack` for Cold->Cold calls (zero Lua call-stack overflow, zero GC).
	  - Strictly 100% pure Roblox Luau: zero `@lune/` imports, zero host `math.*` transcendentals,
	    zero `math.lerp`/`vector.lerp`, 0-ULP / 0-byte parity with Unicorn Engine ARM64.
]]

local AArch64Cpu = require("./aarch64_cpu")
local Int64 = require("./int64")
local Float754 = require("./float754")
local NeonFast = require("./neon128_fast")

type CpuState = AArch64Cpu.CpuState
type Lanes = { number }

export type ElfSliceSpec = {
	rva: number,
	readOnly: boolean,
	b64: string,
}

export type UopImage = {
	format: string?,
	uopCount: number,
	codeB64: string?,
	entryRvas: { number }?,
	entryPcs: { number }?,
	pcRvas: { number }?,
	pcIdxs: { number }?,
	symNames: { string }?,
	symKinds: { number }?,
	elfSlices: { ElfSliceSpec }?,
	-- v2 LZSS binary-packed fields (`format == "uop_lzss_v2"`)
	codeRawBytes: number?,
	metaRawBytes: number?,
	elfRawBytes: number?,
	codeLzB64: string?,
	metaLzB64: string?,
	elfLzB64: string?,
	-- v1.3 external canonical RO ELF page requirements (fail-closed mount verification)
	reqRoPagesRawBytes: number?,
	reqRoPagesLzB64: string?,
}

export type UopVmState = {
	codeBuf: buffer,
	uopCount: number,
	-- v1.4 Zero-LuaNode flat-buffer open-addressed power-of-2 hash tables (8 B/slot: +0 rva+1, +4 pc)
	entryHashBuf: buffer,
	entryHashMask: number,
	entryHashCap: number,
	pcHashBuf: buffer,
	pcHashMask: number,
	pcHashCap: number,
	pcMapCount: number,
	-- Empty backward-compatible placeholders (0 LuaNodes allocated) for legacy `pairs(vm.entryByRva)` callers
	entryByRva: { [number]: number },
	pcByRva: { [number]: number },
	symNames: { string },
	symKinds: { number },
	retStack: { number },
	retSp: number,
	defaultStepLimit: number,
	uopsExecuted: number,
	superOpsExecuted: number,
	coldCalls: number,
	hotBridgeCalls: number,
	maxCallDepth: number,
	mountedImages: number,
	mountedFunctions: number,
	sharedElfOverlaps: number,
	elfPageConflicts: number,
}

local TWO32: number = Int64.TWO32
local band = bit32.band
local bor = bit32.bor
local bxor = bit32.bxor
local bnot = bit32.bnot
local btest = bit32.btest
local lshift = bit32.lshift
local rshift = bit32.rshift
local arshift = bit32.arshift
local rrotate = bit32.rrotate
local extract = bit32.extract

local getW = AArch64Cpu.getW
local setW = AArch64Cpu.setW
local getX = AArch64Cpu.getX
local setX = AArch64Cpu.setX
local getWOrSP = AArch64Cpu.getWOrSP
local setWOrSP = AArch64Cpu.setWOrSP
local getXOrSP = AArch64Cpu.getXOrSP
local setXOrSP = AArch64Cpu.setXOrSP
local getS = AArch64Cpu.getS
local setS = AArch64Cpu.setS
local getD = AArch64Cpu.getD
local setD = AArch64Cpu.setD

local UopVm = {}

-- Exact condition code string table for `ccmp`/`ccmn`/`fccmp` delegation (0..15)
local COND_NAMES: { string } = {
	"eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc",
	"hi", "ls", "ge", "lt", "gt", "le", "al", "al",
}

local VAS_NAMES: { string } = {
	"8b", "16b", "4h", "8h", "2s", "4s", "1d", "2d",
}

local CMPVEC_KINDS: { string } = {
	"eq", "eq0", "gt", "gt0", "ge", "ge0",
	"lt0", "le0", "hi", "hs", "tst",
}

-- Pure Luau v1.5 Base64 decoder (zero Lua-table lookup: flat 256B B64_BUF + batched 4-byte fetch + u32 interior write)
local B64_BUF: buffer = buffer.create(256)
do
	buffer.fill(B64_BUF, 0, 255, 256)
	local alpha: string = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
	for i = 1, 64 do
		buffer.writeu8(B64_BUF, string.byte(alpha, i), i - 1)
	end
end

function UopVm.decodeBase64(b64: string): buffer
	local n: number = #b64
	if n == 0 then
		return buffer.create(0)
	end
	if (n % 4) ~= 0 then
		error("FAIL_CLOSED_UOP_INVALID_BASE64_LEN: length must be multiple of 4")
	end
	local pad: number = 0
	if string.byte(b64, n) == 61 then
		pad += 1
		if string.byte(b64, n - 1) == 61 then
			pad += 1
		end
	end
	local outLen: number = (n // 4) * 3 - pad
	local outBuf: buffer = buffer.create(outLen)
	local b64Lut: buffer = B64_BUF
	local outPos: number = 0
	-- Interior fast loop (always leaves final 4-char quantum to tail, so outPos + 4 <= outLen is guaranteed!)
	local safeEnd: number = n - 4
	local i: number = 1
	while i <= safeEnd do
		local b0, b1, b2, b3 = string.byte(b64, i, i + 3)
		local c0: number = buffer.readu8(b64Lut, b0)
		local c1: number = buffer.readu8(b64Lut, b1)
		local c2: number = buffer.readu8(b64Lut, b2)
		local c3: number = buffer.readu8(b64Lut, b3)
		if bor(c0, c1, c2, c3) >= 64 then
			error("FAIL_CLOSED_UOP_INVALID_BASE64_CHAR")
		end
		local w: number = bor(
			lshift(c0, 2),
			rshift(c1, 4),
			lshift(band(c1, 15), 12),
			lshift(rshift(c2, 2), 8),
			lshift(band(c2, 3), 22),
			lshift(c3, 16)
		)
		buffer.writeu32(outBuf, outPos, w)
		outPos += 3
		i += 4
	end
	-- Final 4-char quantum (handles pad = 0, 1, or 2 byte-exact and rejects stray '=' in b0/b1 or b2 without b3)
	local b0, b1, b2, b3 = string.byte(b64, i, i + 3)
	local c0: number = buffer.readu8(b64Lut, b0)
	local c1: number = buffer.readu8(b64Lut, b1)
	local c2: number
	local c3: number
	if b3 == 61 then
		c3 = 0
		c2 = if b2 == 61 then 0 else buffer.readu8(b64Lut, b2)
	else
		c2 = buffer.readu8(b64Lut, b2)
		c3 = buffer.readu8(b64Lut, b3)
	end
	if bor(c0, c1, c2, c3) >= 64 then
		error("FAIL_CLOSED_UOP_INVALID_BASE64_CHAR")
	end
	buffer.writeu8(outBuf, outPos, bor(lshift(c0, 2), rshift(c1, 4)))
	outPos += 1
	if outPos < outLen then
		buffer.writeu8(outBuf, outPos, bor(lshift(band(c1, 15), 4), rshift(c2, 2)))
		outPos += 1
	end
	if outPos < outLen then
		buffer.writeu8(outBuf, outPos, bor(lshift(band(c2, 3), 6), c3))
	end
	return outBuf
end

-- Pure Luau v1.5 deterministic LZSS decompressor (4 KiB sliding window, lengths 3..18, buffer.copy fast paths, 0 GC)
function UopVm.decompressLzss(srcBuf: buffer, expectedLen: number): buffer
	if expectedLen == 0 then
		return buffer.create(0)
	end
	local srcLen: number = buffer.len(srcBuf)
	local outBuf: buffer = buffer.create(expectedLen)
	local inPos: number = 0
	local outPos: number = 0
	while outPos < expectedLen do
		if inPos >= srcLen then
			error("FAIL_CLOSED_UOP_LZSS_TRUNCATED_FLAGS")
		end
		local flags: number = buffer.readu8(srcBuf, inPos)
		inPos += 1
		if flags == 0 and outPos + 8 <= expectedLen and inPos + 8 <= srcLen then
			buffer.copy(outBuf, outPos, srcBuf, inPos, 8)
			inPos += 8
			outPos += 8
			continue
		end
		local mask: number = 1
		for _ = 0, 7 do
			if outPos >= expectedLen then
				break
			end
			if btest(flags, mask) then
				if inPos + 2 > srcLen then
					error("FAIL_CLOSED_UOP_LZSS_TRUNCATED_MATCH")
				end
				local tok: number = buffer.readu16(srcBuf, inPos)
				inPos += 2
				local dist: number = band(tok, 0x0FFF) + 1
				local matchLen: number = rshift(tok, 12) + 3
				if dist > outPos or outPos + matchLen > expectedLen then
					error(
						string.format(
							"FAIL_CLOSED_UOP_LZSS_BAD_MATCH: dist=%d len=%d outPos=%d expected=%d",
							dist,
							matchLen,
							outPos,
							expectedLen
						)
					)
				end
				local srcOff: number = outPos - dist
				if dist >= matchLen then
					buffer.copy(outBuf, outPos, outBuf, srcOff, matchLen)
				else
					for k = 0, matchLen - 1 do
						buffer.writeu8(outBuf, outPos + k, buffer.readu8(outBuf, srcOff + k))
					end
				end
				outPos += matchLen
			else
				if inPos >= srcLen then
					error("FAIL_CLOSED_UOP_LZSS_TRUNCATED_LITERAL")
				end
				buffer.writeu8(outBuf, outPos, buffer.readu8(srcBuf, inPos))
				inPos += 1
				outPos += 1
			end
			mask += mask
		end
	end
	return outBuf
end

-- Dual Roblox C++ EncodingService Zstd (pcall-guarded) + pure-Luau LZSS v2 codec helper (Sec 1.2)
function UopVm.decodeZstdOrLzss(srcBuf: buffer, expectedLen: number, algorithm: string?, encodingService: any?): buffer
	if algorithm == nil or algorithm == "lzss" then
		return UopVm.decompressLzss(srcBuf, expectedLen)
	end
	if algorithm == "zstd" then
		local svc: any = encodingService
		local zstdAlgo: any = nil
		if svc == nil then
			local okGame, gSvc = pcall(function()
				local g: any = (_G :: any).game
				if g ~= nil and g.GetService ~= nil then
					return g:GetService("EncodingService")
				end
				return nil
			end)
			if okGame then
				svc = gSvc
			end
		end
		if svc ~= nil then
			local okEnum, eVal = pcall(function()
				local en: any = (_G :: any).Enum
				return en.CompressionAlgorithm.Zstd
			end)
			if okEnum and eVal ~= nil then
				zstdAlgo = eVal
			end
			local okDec, resBuf = pcall(function()
				return svc:DecompressBuffer(srcBuf, zstdAlgo)
			end)
			if okDec and typeof(resBuf) == "buffer" then
				if buffer.len(resBuf) ~= expectedLen then
					error(string.format("FAIL_CLOSED_UOP_ZSTD_SIZE: decoded=%d expected=%d", buffer.len(resBuf), expectedLen))
				end
				return resBuf
			end
		end
		error("FAIL_CLOSED_UOP_ZSTD_UNAVAILABLE_OUTSIDE_ROBLOX")
	end
	error(string.format("FAIL_CLOSED_UOP_UNKNOWN_CODEC: %s", tostring(algorithm)))
end

local function mountAuditedElfSlice(vm: UopVmState, cpu: CpuState, slRva: number, sliceBuf: buffer, readOnly: boolean)
	local slLen: number = buffer.len(sliceBuf)
	local curRva: number = slRva
	local srcOff: number = 0
	local rem: number = slLen
	while rem > 0 do
		local pageRva: number = band(curRva, 0xFFFFF000)
		local pageOff: number = band(curRva, 0xFFF)
		local room: number = 4096 - pageOff
		local chunk: number = if rem < room then rem else room
		local existing: buffer? = cpu.elfPages[pageRva]
		if existing ~= nil then
			vm.sharedElfOverlaps += 1
			if readOnly and cpu.elfReadOnlyPages[pageRva] then
				for bi = 0, chunk - 1 do
					if buffer.readu8(existing, pageOff + bi) ~= buffer.readu8(sliceBuf, srcOff + bi) then
						vm.elfPageConflicts += 1
						error(
							string.format(
								"FAIL_CLOSED_UOP_ELF_PAGE_CONFLICT: rva=0x%08X",
								curRva + bi
							)
						)
					end
				end
			end
		end
		curRva = (curRva + chunk) % TWO32
		srcOff += chunk
		rem -= chunk
	end
	AArch64Cpu.mountElfSlice(cpu, slRva, sliceBuf, readOnly)
end

-- ============================================================================
-- v1.4 Zero-LuaNode Flat-Buffer Open-Addressed Power-of-2 Hash Tables
--   Slot layout (8 B little-endian): +0 u32 (rva + 1) [0 = empty], +4 u32 pc
--   All arithmetic strictly < 2^32 (zero float64 precision drift across x64/a64)
-- ============================================================================

local function nextPow2(n: number): number
	local p: number = 64
	while p < n do
		p *= 2
	end
	return p
end

local function hashRvaSlot(rva: number, mask: number): number
	local h: number = bxor(rva, rshift(rva, 16))
	-- max = 65535 * 40503 + 65535 * 17881 = 3,826,194,990 < 2^32 (exact uint32 on x64 & ARM64!)
	h = bxor(band(h, 0xFFFF) * 0x9E37 + rshift(h, 16) * 0x45D9, rshift(h, 11))
	h = bxor(h, rshift(h, 13))
	return band(h, mask)
end

local function flatHashGet(buf: buffer, mask: number, rva: number): number?
	if rva == 0xFFFFFFFF then
		return nil
	end
	local key: number = rva + 1
	local slot: number = hashRvaSlot(rva, mask)
	while true do
		local off: number = slot * 8
		local cur: number = buffer.readu32(buf, off)
		if cur == key then
			return buffer.readu32(buf, off + 4)
		elseif cur == 0 then
			return nil
		end
		slot = band(slot + 1, mask)
	end
end

local function flatHashSet(buf: buffer, mask: number, rva: number, val: number): boolean
	if rva == 0xFFFFFFFF then
		error("FAIL_CLOSED_UOP_RESERVED_RVA_FFFFFFFF")
	end
	local key: number = rva + 1
	local slot: number = hashRvaSlot(rva, mask)
	while true do
		local off: number = slot * 8
		local cur: number = buffer.readu32(buf, off)
		if cur == 0 then
			buffer.writeu32(buf, off, key)
			buffer.writeu32(buf, off + 4, val)
			return true
		elseif cur == key then
			buffer.writeu32(buf, off + 4, val)
			return false
		end
		slot = band(slot + 1, mask)
	end
end

local function flatHashRehash(oldBuf: buffer, oldCap: number, newCap: number): (buffer, number, number)
	local newBuf: buffer = buffer.create(newCap * 8)
	local newMask: number = newCap - 1
	for i = 0, oldCap - 1 do
		local off: number = i * 8
		local cur: number = buffer.readu32(oldBuf, off)
		if cur ~= 0 then
			local rva: number = cur - 1
			local val: number = buffer.readu32(oldBuf, off + 4)
			local slot: number = hashRvaSlot(rva, newMask)
			while buffer.readu32(newBuf, slot * 8) ~= 0 do
				slot = band(slot + 1, newMask)
			end
			buffer.writeu32(newBuf, slot * 8, cur)
			buffer.writeu32(newBuf, slot * 8 + 4, val)
		end
	end
	return newBuf, newCap, newMask
end

local function ensureEntryHashCap(vm: UopVmState, neededTotal: number)
	if neededTotal * 2 > vm.entryHashCap then
		local newCap: number = nextPow2(neededTotal * 2)
		local nb, nc, nm = flatHashRehash(vm.entryHashBuf, vm.entryHashCap, newCap)
		vm.entryHashBuf = nb
		vm.entryHashCap = nc
		vm.entryHashMask = nm
	end
end

local function ensurePcHashCap(vm: UopVmState, neededTotal: number)
	if neededTotal * 2 > vm.pcHashCap then
		local newCap: number = nextPow2(neededTotal * 2)
		local nb, nc, nm = flatHashRehash(vm.pcHashBuf, vm.pcHashCap, newCap)
		vm.pcHashBuf = nb
		vm.pcHashCap = nc
		vm.pcHashMask = nm
	end
end

-- ============================================================================
-- Lifecycle, Multi-Image Mounting, Shared ELF Page Audit, & CpuState Bridge
-- ============================================================================

function UopVm.create(defaultStepLimit: number?): UopVmState
	return {
		codeBuf = buffer.create(0),
		uopCount = 0,
		entryHashBuf = buffer.create(64 * 8),
		entryHashMask = 63,
		entryHashCap = 64,
		pcHashBuf = buffer.create(64 * 8),
		pcHashMask = 63,
		pcHashCap = 64,
		pcMapCount = 0,
		entryByRva = {},
		pcByRva = {},
		symNames = {},
		symKinds = {},
		retStack = table.create(1024, 0),
		retSp = 0,
		defaultStepLimit = if defaultStepLimit ~= nil then defaultStepLimit else 5_000_000,
		uopsExecuted = 0,
		superOpsExecuted = 0,
		coldCalls = 0,
		hotBridgeCalls = 0,
		maxCallDepth = 0,
		mountedImages = 0,
		mountedFunctions = 0,
		sharedElfOverlaps = 0,
		elfPageConflicts = 0,
	}
end

function UopVm.resetStats(vm: UopVmState)
	vm.uopsExecuted = 0
	vm.superOpsExecuted = 0
	vm.coldCalls = 0
	vm.hotBridgeCalls = 0
	vm.maxCallDepth = 0
	vm.retSp = 0
end

function UopVm.getStats(vm: UopVmState): (number, number, number, number)
	return vm.uopsExecuted, vm.coldCalls, vm.hotBridgeCalls, vm.maxCallDepth
end

function UopVm.getSuperOpCount(vm: UopVmState): number
	return vm.superOpsExecuted
end

function UopVm.getHashTableStats(vm: UopVmState): (number, number, number, number)
	return vm.entryHashCap, buffer.len(vm.entryHashBuf), vm.pcHashCap, buffer.len(vm.pcHashBuf)
end

function UopVm.forEachFunction(vm: UopVmState, cb: (number, number) -> ())
	local buf: buffer = vm.entryHashBuf
	local cap: number = vm.entryHashCap
	for i = 0, cap - 1 do
		local off: number = i * 8
		local cur: number = buffer.readu32(buf, off)
		if cur ~= 0 then
			cb(cur - 1, buffer.readu32(buf, off + 4))
		end
	end
end

function UopVm.hasFunction(vm: UopVmState, rva: number): boolean
	return flatHashGet(vm.entryHashBuf, vm.entryHashMask, band(rva, 0xFFFFFFFF)) ~= nil
end

local function decodeImageCodeBuf(image: UopImage): (buffer, boolean, string)
	local addCount: number = image.uopCount
	local isZstd: boolean = image.format == "uop_zstd_v2"
	local isV2: boolean = (image.format == "uop_lzss_v2") or isZstd
	local v2Algo: string = if isZstd then "zstd" else "lzss"
	local newBuf: buffer
	if addCount == 0 then
		newBuf = buffer.create(0)
	elseif isV2 then
		local lzStr: string? = image.codeLzB64
		local rawLen: number? = image.codeRawBytes
		if lzStr == nil or rawLen == nil then
			error("FAIL_CLOSED_UOP_V2_MISSING_CODE_LZ")
		end
		newBuf = UopVm.decodeZstdOrLzss(UopVm.decodeBase64(lzStr), rawLen, v2Algo)
	else
		local cStr: string? = image.codeB64
		if cStr == nil then
			error("FAIL_CLOSED_UOP_V1_MISSING_CODE_B64")
		end
		newBuf = UopVm.decodeBase64(cStr)
	end
	if buffer.len(newBuf) ~= addCount * 16 then
		error(
			string.format(
				"FAIL_CLOSED_UOP_IMAGE_SIZE: decoded=%d expected=%d",
				buffer.len(newBuf),
				addCount * 16
			)
		)
	end
	return newBuf, isV2, v2Algo
end

local function relocateCodeBufInPlace(buf: buffer, byteOff: number, addCount: number, pcBase: number, symBase: number)
	if addCount == 0 or (pcBase == 0 and symBase == 0) then
		return
	end
	for idx = 0, addCount - 1 do
		local off: number = byteOff + idx * 16
		local op: number = buffer.readu16(buf, off)
		if op >= 1 and op <= 6 then
			if pcBase > 0 then
				buffer.writeu32(buf, off + 8, buffer.readu32(buf, off + 8) + pcBase)
			end
		elseif op == 12 then
			if symBase > 0 then
				buffer.writeu32(buf, off + 8, buffer.readu32(buf, off + 8) + symBase)
			end
		end
	end
end

local function decodeImageMetaV2(image: UopImage, v2Algo: string): buffer
	local metaLzStr: string? = image.metaLzB64
	local metaRawLen: number? = image.metaRawBytes
	if metaLzStr == nil or metaRawLen == nil then
		error("FAIL_CLOSED_UOP_V2_MISSING_META_LZ")
	end
	return UopVm.decodeZstdOrLzss(UopVm.decodeBase64(metaLzStr), metaRawLen, v2Algo)
end

local function mountImageMetaAndElf(
	vm: UopVmState,
	cpu: CpuState,
	image: UopImage,
	pcBase: number,
	isV2: boolean,
	v2Algo: string,
	verifyExistingRo: boolean,
	preMetaBuf: buffer?
)
	if isV2 then
		local metaBuf: buffer = if preMetaBuf ~= nil then preMetaBuf else decodeImageMetaV2(image, v2Algo)
		local nEntries: number = buffer.readu32(metaBuf, 0)
		local nPcMap: number = buffer.readu32(metaBuf, 4)
		local nSyms: number = buffer.readu32(metaBuf, 8)
		local nElfPages: number = buffer.readu32(metaBuf, 12)
		local pos: number = 16

		if nEntries > 0 then
			ensureEntryHashCap(vm, vm.mountedFunctions + nEntries)
			local eBuf: buffer = vm.entryHashBuf
			local eMask: number = vm.entryHashMask
			for _ = 1, nEntries do
				local rva: number = buffer.readu32(metaBuf, pos)
				local epc: number = buffer.readu32(metaBuf, pos + 4)
				pos += 8
				if flatHashSet(eBuf, eMask, rva, epc + pcBase) then
					vm.mountedFunctions += 1
				end
			end
		end

		if nPcMap > 0 then
			ensurePcHashCap(vm, vm.pcMapCount + nPcMap)
			local pBuf: buffer = vm.pcHashBuf
			local pMask: number = vm.pcHashMask
			for _ = 1, nPcMap do
				local prva: number = buffer.readu32(metaBuf, pos)
				local pidx: number = buffer.readu32(metaBuf, pos + 4)
				pos += 8
				if flatHashSet(pBuf, pMask, prva, pidx + pcBase) then
					vm.pcMapCount += 1
				end
			end
		end

		for _ = 1, nSyms do
			local skind: number = buffer.readu8(metaBuf, pos)
			local slen: number = buffer.readu16(metaBuf, pos + 1)
			pos += 3
			local sname: string = buffer.readstring(metaBuf, pos, slen)
			pos += slen
			table.insert(vm.symNames, sname)
			table.insert(vm.symKinds, skind)
		end

		if nElfPages > 0 then
			local skipAllElf: boolean = false
			if not verifyExistingRo then
				local scanPos: number = pos
				local allCachedRo: boolean = true
				for _ = 1, nElfPages do
					local pageRva: number = buffer.readu32(metaBuf, scanPos)
					local roByte: number = buffer.readu8(metaBuf, scanPos + 4)
					scanPos += 9
					if roByte == 0 or cpu.elfPages[pageRva] == nil or not cpu.elfReadOnlyPages[pageRva] then
						allCachedRo = false
						break
					end
				end
				if allCachedRo then
					vm.sharedElfOverlaps += nElfPages
					skipAllElf = true
				end
			end

			if not skipAllElf then
				local elfLzStr: string? = image.elfLzB64
				local elfRawLen: number? = image.elfRawBytes
				if elfLzStr == nil or elfRawLen == nil then
					error("FAIL_CLOSED_UOP_V2_MISSING_ELF_LZ")
				end
				local elfBlob: buffer = UopVm.decodeZstdOrLzss(UopVm.decodeBase64(elfLzStr), elfRawLen, v2Algo)
				local elfOff: number = 0
				for _ = 1, nElfPages do
					local pageRva: number = buffer.readu32(metaBuf, pos)
					local roByte: number = buffer.readu8(metaBuf, pos + 4)
					local pLen: number = buffer.readu32(metaBuf, pos + 5)
					pos += 9
					if
						(not verifyExistingRo)
						and roByte ~= 0
						and pLen == 4096
						and band(pageRva, 0xFFF) == 0
						and cpu.elfPages[pageRva] ~= nil
						and cpu.elfReadOnlyPages[pageRva]
					then
						vm.sharedElfOverlaps += 1
						elfOff += pLen
					else
						local sliceBuf: buffer = buffer.create(pLen)
						buffer.copy(sliceBuf, 0, elfBlob, elfOff, pLen)
						elfOff += pLen
						mountAuditedElfSlice(vm, cpu, pageRva, sliceBuf, roByte ~= 0)
					end
				end
			end
		end

		local reqLz: string? = image.reqRoPagesLzB64
		local reqRaw: number? = image.reqRoPagesRawBytes
		if reqLz ~= nil and reqRaw ~= nil and reqRaw > 0 then
			local reqBuf: buffer = UopVm.decodeZstdOrLzss(UopVm.decodeBase64(reqLz), reqRaw, v2Algo)
			local nReq: number = reqRaw // 4
			for i = 0, nReq - 1 do
				local pageRva: number = buffer.readu32(reqBuf, i * 4)
				if cpu.elfPages[pageRva] == nil then
					error(string.format("FAIL_CLOSED_UOP_MISSING_EXTERNAL_RO_ELF_PAGE: 0x%08X", pageRva))
				end
			end
		end
	else
		local entryRvas: { number }? = image.entryRvas
		local entryPcs: { number }? = image.entryPcs
		if entryRvas == nil or entryPcs == nil or #entryRvas ~= #entryPcs then
			error("FAIL_CLOSED_UOP_ENTRY_TABLE_MISMATCH")
		end
		if #entryRvas > 0 then
			ensureEntryHashCap(vm, vm.mountedFunctions + #entryRvas)
			local eBuf: buffer = vm.entryHashBuf
			local eMask: number = vm.entryHashMask
			for i = 1, #entryRvas do
				local rva: number = band(entryRvas[i], 0xFFFFFFFF)
				if flatHashSet(eBuf, eMask, rva, entryPcs[i] + pcBase) then
					vm.mountedFunctions += 1
				end
			end
		end

		local pcRvas: { number }? = image.pcRvas
		local pcIdxs: { number }? = image.pcIdxs
		if pcRvas ~= nil and pcIdxs ~= nil and #pcRvas > 0 then
			ensurePcHashCap(vm, vm.pcMapCount + #pcRvas)
			local pBuf: buffer = vm.pcHashBuf
			local pMask: number = vm.pcHashMask
			for i = 1, #pcRvas do
				if flatHashSet(pBuf, pMask, band(pcRvas[i], 0xFFFFFFFF), pcIdxs[i] + pcBase) then
					vm.pcMapCount += 1
				end
			end
		end

		local symNames: { string }? = image.symNames
		local symKinds: { number }? = image.symKinds
		if symNames ~= nil and symKinds ~= nil then
			for i = 1, #symNames do
				table.insert(vm.symNames, symNames[i])
				table.insert(vm.symKinds, symKinds[i])
			end
		end

		local elfSlices: { ElfSliceSpec }? = image.elfSlices
		if elfSlices ~= nil then
			for i = 1, #elfSlices do
				local sl: ElfSliceSpec = elfSlices[i]
				local pRva: number = band(sl.rva, 0xFFFFFFFF)
				if
					(not verifyExistingRo)
					and sl.readOnly
					and band(pRva, 0xFFF) == 0
					and cpu.elfPages[pRva] ~= nil
					and cpu.elfReadOnlyPages[pRva]
				then
					vm.sharedElfOverlaps += 1
				else
					local sliceBuf: buffer = UopVm.decodeBase64(sl.b64)
					mountAuditedElfSlice(vm, cpu, pRva, sliceBuf, sl.readOnly)
				end
			end
		end
	end

	vm.mountedImages += 1
end

function UopVm.mountImage(vm: UopVmState, cpu: CpuState, image: UopImage)
	local addCount: number = image.uopCount
	local newBuf, isV2, v2Algo = decodeImageCodeBuf(image)
	local pcBase: number = vm.uopCount
	local symBase: number = #vm.symNames

	relocateCodeBufInPlace(newBuf, 0, addCount, pcBase, symBase)

	if addCount > 0 then
		local totalCount: number = pcBase + addCount
		local combined: buffer = buffer.create(totalCount * 16)
		if pcBase > 0 then
			buffer.copy(combined, 0, vm.codeBuf, 0, pcBase * 16)
		end
		buffer.copy(combined, pcBase * 16, newBuf, 0, addCount * 16)
		vm.codeBuf = combined
		vm.uopCount = totalCount
	end

	mountImageMetaAndElf(vm, cpu, image, pcBase, isV2, v2Algo, true, nil)
end

-- O(N) linear-time batch mounter: single `codeBuf` + single `entryHashBuf`/`pcHashBuf` allocation,
-- zero O(K^2) copying, zero rehashing, zero LuaNode GC pressure!
function UopVm.mountImagesBatch(
	vm: UopVmState,
	cpu: CpuState,
	images: { UopImage },
	verifyExistingRo: boolean?
)
	local nImages: number = #images
	if nImages == 0 then
		return
	end
	local auditRo: boolean = if verifyExistingRo ~= nil then verifyExistingRo else false
	local origCount: number = vm.uopCount
	local totalAdd: number = 0
	local totalNewEntries: number = 0
	local totalNewPcMaps: number = 0
	local preMetas: { buffer? } = table.create(nImages)

	-- Pass 1: pre-decode metadata headers once to size `codeBuf`, `entryHashBuf`, and `pcHashBuf` ONCE!
	for i = 1, nImages do
		local img: UopImage = images[i]
		totalAdd += img.uopCount
		local isZstd: boolean = img.format == "uop_zstd_v2"
		local isV2: boolean = (img.format == "uop_lzss_v2") or isZstd
		if isV2 then
			local mb: buffer = decodeImageMetaV2(img, if isZstd then "zstd" else "lzss")
			preMetas[i] = mb
			totalNewEntries += buffer.readu32(mb, 0)
			totalNewPcMaps += buffer.readu32(mb, 4)
		else
			preMetas[i] = nil
			local er: { number }? = img.entryRvas
			if er ~= nil then
				totalNewEntries += #er
			end
			local pr: { number }? = img.pcRvas
			if pr ~= nil then
				totalNewPcMaps += #pr
			end
		end
	end

	if totalNewEntries > 0 then
		ensureEntryHashCap(vm, vm.mountedFunctions + totalNewEntries)
	end
	if totalNewPcMaps > 0 then
		ensurePcHashCap(vm, vm.pcMapCount + totalNewPcMaps)
	end

	local combined: buffer = vm.codeBuf
	if totalAdd > 0 then
		combined = buffer.create((origCount + totalAdd) * 16)
		if origCount > 0 then
			buffer.copy(combined, 0, vm.codeBuf, 0, origCount * 16)
		end
	end

	local curPcBase: number = origCount
	for i = 1, nImages do
		local img: UopImage = images[i]
		local addCount: number = img.uopCount
		local symBase: number = #vm.symNames
		local newBuf, isV2, v2Algo = decodeImageCodeBuf(img)
		if addCount > 0 then
			local byteOff: number = curPcBase * 16
			buffer.copy(combined, byteOff, newBuf, 0, addCount * 16)
			relocateCodeBufInPlace(combined, byteOff, addCount, curPcBase, symBase)
		end
		mountImageMetaAndElf(vm, cpu, img, curPcBase, isV2, v2Algo, auditRo, preMetas[i])
		preMetas[i] = nil
		curPcBase += addCount
	end

	if totalAdd > 0 then
		vm.codeBuf = combined
		vm.uopCount = curPcBase
	end
end

function UopVm.attachToCpu(vm: UopVmState, cpu: CpuState)
	AArch64Cpu.setColdFallback(cpu, function(c: CpuState, targetRva: number): boolean
		local r: number = band(targetRva, 0xFFFFFFFF)
		if flatHashGet(vm.entryHashBuf, vm.entryHashMask, r) == nil then
			return false
		end
		UopVm.execute(vm, c, r)
		return true
	end)
end

-- ============================================================================
-- Low-Level Arithmetic & Architectural Condition Helpers
-- ============================================================================

local function evalCondCode(cpu: CpuState, cond: number): boolean
	if cond == 0 then
		return cpu.z
	elseif cond == 1 then
		return not cpu.z
	elseif cond == 2 then
		return cpu.c
	elseif cond == 3 then
		return not cpu.c
	elseif cond == 4 then
		return cpu.n
	elseif cond == 5 then
		return not cpu.n
	elseif cond == 6 then
		return cpu.v
	elseif cond == 7 then
		return not cpu.v
	elseif cond == 8 then
		return cpu.c and (not cpu.z)
	elseif cond == 9 then
		return (not cpu.c) or cpu.z
	elseif cond == 10 then
		return cpu.n == cpu.v
	elseif cond == 11 then
		return cpu.n ~= cpu.v
	elseif cond == 12 then
		return (not cpu.z) and (cpu.n == cpu.v)
	elseif cond == 13 then
		return cpu.z or (cpu.n ~= cpu.v)
	else
		return true
	end
end

local function addSigned32To64(lo: number, hi: number, soff: number): (number, number)
	if soff >= 0 then
		local s: number = lo + soff
		if s >= TWO32 then
			return s - TWO32, band(hi + 1, 0xFFFFFFFF)
		end
		return s, hi
	else
		local d: number = lo + soff
		if d < 0 then
			return d + TWO32, band(hi - 1, 0xFFFFFFFF)
		end
		return d, hi
	end
end

local function applyShift32(val: number, stype: number, samt: number): number
	if samt == 0 then
		return val
	end
	if stype == 0 then
		return lshift(val, samt)
	elseif stype == 1 then
		return rshift(val, samt)
	elseif stype == 2 then
		return arshift(val, samt)
	else
		return rrotate(val, samt)
	end
end

local function applyShift64(lo: number, hi: number, stype: number, samt: number): (number, number)
	if samt == 0 then
		return lo, hi
	end
	if stype == 0 then
		return Int64.shl64(lo, hi, samt)
	elseif stype == 1 then
		return Int64.shr64(lo, hi, samt)
	elseif stype == 2 then
		return Int64.sar64(lo, hi, samt)
	else
		return Int64.ror64(lo, hi, samt)
	end
end

local function applyShiftOrExt32(val: number, kind: number, samt: number): number
	if kind <= 3 then
		return applyShift32(val, kind, samt)
	elseif kind == 4 then
		return lshift(band(val, 0xFF), samt)
	elseif kind == 5 then
		return lshift(band(val, 0xFFFF), samt)
	elseif kind == 6 or kind == 7 then
		return lshift(val, samt)
	elseif kind == 8 then
		return lshift(band(Int64.sext8(val), 0xFFFFFFFF), samt)
	elseif kind == 9 then
		return lshift(band(Int64.sext16(val), 0xFFFFFFFF), samt)
	else
		return lshift(val, samt)
	end
end

local function applyShiftOrExt64(lo: number, hi: number, kind: number, samt: number): (number, number)
	if kind <= 3 then
		return applyShift64(lo, hi, kind, samt)
	end
	local rlo: number, rhi: number
	if kind == 4 then
		rlo, rhi = band(lo, 0xFF), 0
	elseif kind == 5 then
		rlo, rhi = band(lo, 0xFFFF), 0
	elseif kind == 6 then
		rlo, rhi = lo, 0
	elseif kind == 7 then
		rlo, rhi = lo, hi
	elseif kind == 8 then
		local s8: number = Int64.sext8(lo)
		rlo = band(s8, 0xFFFFFFFF)
		rhi = if s8 < 0 then 0xFFFFFFFF else 0
	elseif kind == 9 then
		local s16: number = Int64.sext16(lo)
		rlo = band(s16, 0xFFFFFFFF)
		rhi = if s16 < 0 then 0xFFFFFFFF else 0
	elseif kind == 10 then
		rlo = lo
		rhi = if btest(lo, 0x80000000) then 0xFFFFFFFF else 0
	else
		rlo, rhi = lo, hi
	end
	if samt == 0 then
		return rlo, rhi
	end
	return Int64.shl64(rlo, rhi, samt)
end

-- ============================================================================
-- Family 0: Core Integer / ALU / Bitfield / Mul / Div / CondSel (`32 .. 63`)
-- ============================================================================

local function execIntOp(
	cpu: CpuState,
	op: number,
	rd: number,
	rn: number,
	rm: number,
	ra: number,
	aux: number,
	immLo: number,
	immHi: number
)
	if op == 32 then
		-- OP_MOV_IMM64 (aux==1 -> 32-bit zero-extended W)
		if aux == 1 then
			setW(cpu, rd, immLo)
		else
			setX(cpu, rd, immLo, immHi)
		end
	elseif op == 33 then
		-- OP_MOVK (bit0=is64, bits1..2=hw 0..3)
		local is64: boolean = btest(aux, 1)
		local hw: number = extract(aux, 1, 2)
		local u16: number = band(immLo, 0xFFFF)
		if not is64 then
			local cur: number = getW(cpu, rd)
			if hw == 0 then
				setW(cpu, rd, bor(band(cur, 0xFFFF0000), u16))
			else
				setW(cpu, rd, bor(band(cur, 0x0000FFFF), lshift(u16, 16)))
			end
		else
			local lo: number, hi: number = getX(cpu, rd)
			if hw == 0 then
				lo = bor(band(lo, 0xFFFF0000), u16)
			elseif hw == 1 then
				lo = bor(band(lo, 0x0000FFFF), lshift(u16, 16))
			elseif hw == 2 then
				hi = bor(band(hi, 0xFFFF0000), u16)
			else
				hi = bor(band(hi, 0x0000FFFF), lshift(u16, 16))
			end
			setX(cpu, rd, lo, hi)
		end
	elseif op == 34 then
		-- OP_MOV_REG (bit0=is64, bit1=rdIsSp, bit2=rnIsSp)
		local is64: boolean = btest(aux, 1)
		local rdIsSp: boolean = btest(aux, 2)
		local rnIsSp: boolean = btest(aux, 4)
		if is64 then
			local lo: number, hi: number
			if rnIsSp then
				lo, hi = getXOrSP(cpu, rn)
			else
				lo, hi = getX(cpu, rn)
			end
			if rdIsSp then
				setXOrSP(cpu, rd, lo, hi)
			else
				setX(cpu, rd, lo, hi)
			end
		else
			local w: number = if rnIsSp then getWOrSP(cpu, rn) else getW(cpu, rn)
			if rdIsSp then
				setWOrSP(cpu, rd, w)
			else
				setW(cpu, rd, w)
			end
		end
	elseif op == 35 or op == 36 then
		-- OP_ADD_IMM (35) / OP_SUB_IMM (36)
		local is64: boolean = btest(aux, 1)
		local setF: boolean = btest(aux, 2)
		local rdIsSp: boolean = btest(aux, 4)
		local rnIsSp: boolean = btest(aux, 8)
		local isSub: boolean = op == 36
		if is64 then
			local nlo: number, nhi: number
			if rnIsSp then
				nlo, nhi = getXOrSP(cpu, rn)
			else
				nlo, nhi = getX(cpu, rn)
			end
			local rlo: number, rhi: number
			if setF then
				if isSub then
					rlo, rhi = AArch64Cpu.subs64(cpu, nlo, nhi, immLo, immHi)
				else
					rlo, rhi = AArch64Cpu.adds64(cpu, nlo, nhi, immLo, immHi)
				end
			else
				if isSub then
					rlo, rhi = Int64.sub64(nlo, nhi, immLo, immHi)
				else
					rlo, rhi = Int64.add64(nlo, nhi, immLo, immHi)
				end
			end
			if rdIsSp then
				setXOrSP(cpu, rd, rlo, rhi)
			else
				setX(cpu, rd, rlo, rhi)
			end
		else
			local nw: number = if rnIsSp then getWOrSP(cpu, rn) else getW(cpu, rn)
			local rw: number
			if setF then
				rw = if isSub then AArch64Cpu.subs32(cpu, nw, immLo) else AArch64Cpu.adds32(cpu, nw, immLo)
			else
				rw = if isSub then (nw - immLo) % TWO32 else (nw + immLo) % TWO32
			end
			if rdIsSp then
				setWOrSP(cpu, rd, rw)
			else
				setW(cpu, rd, rw)
			end
		end
	elseif op == 37 or op == 38 then
		-- OP_ADD_REG (37) / OP_SUB_REG (38)
		local is64: boolean = btest(aux, 1)
		local setF: boolean = btest(aux, 2)
		local kind: number = extract(aux, 2, 4)
		local samt: number = extract(aux, 6, 6)
		local rdIsSp: boolean = btest(aux, 4096)
		local rnIsSp: boolean = btest(aux, 8192)
		local isSub: boolean = op == 38
		if is64 then
			local nlo: number, nhi: number
			if rnIsSp then
				nlo, nhi = getXOrSP(cpu, rn)
			else
				nlo, nhi = getX(cpu, rn)
			end
			local mlo0: number, mhi0: number = getX(cpu, rm)
			local mlo: number, mhi: number = applyShiftOrExt64(mlo0, mhi0, kind, samt)
			local rlo: number, rhi: number
			if setF then
				if isSub then
					rlo, rhi = AArch64Cpu.subs64(cpu, nlo, nhi, mlo, mhi)
				else
					rlo, rhi = AArch64Cpu.adds64(cpu, nlo, nhi, mlo, mhi)
				end
			else
				if isSub then
					rlo, rhi = Int64.sub64(nlo, nhi, mlo, mhi)
				else
					rlo, rhi = Int64.add64(nlo, nhi, mlo, mhi)
				end
			end
			if rdIsSp then
				setXOrSP(cpu, rd, rlo, rhi)
			else
				setX(cpu, rd, rlo, rhi)
			end
		else
			local nw: number = if rnIsSp then getWOrSP(cpu, rn) else getW(cpu, rn)
			local mw: number = applyShiftOrExt32(getW(cpu, rm), kind, samt)
			local rw: number
			if setF then
				rw = if isSub then AArch64Cpu.subs32(cpu, nw, mw) else AArch64Cpu.adds32(cpu, nw, mw)
			else
				rw = if isSub then (nw - mw) % TWO32 else (nw + mw) % TWO32
			end
			if rdIsSp then
				setWOrSP(cpu, rd, rw)
			else
				setW(cpu, rd, rw)
			end
		end
	elseif op == 39 then
		-- OP_LOGIC_IMM (bit0=is64, bit1=setFlags, bits2..4=kind 0=AND 1=ORR 2=EOR, bit5=rdIsSp)
		local is64: boolean = btest(aux, 1)
		local setF: boolean = btest(aux, 2)
		local kind: number = extract(aux, 2, 3)
		local rdIsSp: boolean = btest(aux, 32)
		if is64 then
			local nlo: number, nhi: number = getX(cpu, rn)
			local rlo: number, rhi: number
			if kind == 0 then
				if setF then
					rlo, rhi = AArch64Cpu.ands64(cpu, nlo, nhi, immLo, immHi)
				else
					rlo, rhi = band(nlo, immLo), band(nhi, immHi)
				end
			elseif kind == 1 then
				rlo, rhi = bor(nlo, immLo), bor(nhi, immHi)
			else
				rlo, rhi = bxor(nlo, immLo), bxor(nhi, immHi)
			end
			if rdIsSp then
				setXOrSP(cpu, rd, rlo, rhi)
			else
				setX(cpu, rd, rlo, rhi)
			end
		else
			local nw: number = getW(cpu, rn)
			local rw: number
			if kind == 0 then
				rw = if setF then AArch64Cpu.ands32(cpu, nw, immLo) else band(nw, immLo)
			elseif kind == 1 then
				rw = bor(nw, immLo)
			else
				rw = bxor(nw, immLo)
			end
			if rdIsSp then
				setWOrSP(cpu, rd, rw)
			else
				setW(cpu, rd, rw)
			end
		end
	elseif op == 40 then
		-- OP_LOGIC_REG (0=AND, 1=ORR, 2=EOR, 3=BIC, 4=ORN, 5=EON)
		local is64: boolean = btest(aux, 1)
		local setF: boolean = btest(aux, 2)
		local kind: number = extract(aux, 2, 3)
		local stype: number = extract(aux, 5, 2)
		local samt: number = extract(aux, 7, 6)
		if is64 then
			local nlo: number, nhi: number = getX(cpu, rn)
			local mlo0: number, mhi0: number = getX(cpu, rm)
			local mlo: number, mhi: number = applyShift64(mlo0, mhi0, stype, samt)
			if kind >= 3 then
				mlo, mhi = bnot(mlo), bnot(mhi)
				kind -= 3
			end
			local rlo: number, rhi: number
			if kind == 0 then
				if setF then
					rlo, rhi = AArch64Cpu.ands64(cpu, nlo, nhi, mlo, mhi)
				else
					rlo, rhi = band(nlo, mlo), band(nhi, mhi)
				end
			elseif kind == 1 then
				rlo, rhi = bor(nlo, mlo), bor(nhi, mhi)
			else
				rlo, rhi = bxor(nlo, mlo), bxor(nhi, mhi)
			end
			setX(cpu, rd, rlo, rhi)
		else
			local nw: number = getW(cpu, rn)
			local mw: number = applyShift32(getW(cpu, rm), stype, samt)
			if kind >= 3 then
				mw = bnot(mw)
				kind -= 3
			end
			local rw: number
			if kind == 0 then
				rw = if setF then AArch64Cpu.ands32(cpu, nw, mw) else band(nw, mw)
			elseif kind == 1 then
				rw = bor(nw, mw)
			else
				rw = bxor(nw, mw)
			end
			setW(cpu, rd, rw)
		end
	elseif op == 41 then
		-- OP_ADC_SBC (bit0=is64, bit1=setFlags, bit2=isSub)
		local is64: boolean = btest(aux, 1)
		local setF: boolean = btest(aux, 2)
		local isSub: boolean = btest(aux, 4)
		if is64 then
			local nlo: number, nhi: number = getX(cpu, rn)
			local mlo: number, mhi: number = getX(cpu, rm)
			local rlo: number, rhi: number
			if isSub then
				rlo, rhi = AArch64Cpu.sbc64(cpu, nlo, nhi, mlo, mhi, setF)
			else
				rlo, rhi = AArch64Cpu.adc64(cpu, nlo, nhi, mlo, mhi, setF)
			end
			setX(cpu, rd, rlo, rhi)
		else
			local nw: number = getW(cpu, rn)
			local mw: number = getW(cpu, rm)
			local rw: number = if isSub
				then AArch64Cpu.sbc32(cpu, nw, mw, setF)
				else AArch64Cpu.adc32(cpu, nw, mw, setF)
			setW(cpu, rd, rw)
		end
	elseif op == 42 then
		-- OP_CCMP (bit0=is64, bit1=isImm, bit2=isCmn, bits4..7=cond, bits8..11=nzcv4)
		local is64: boolean = btest(aux, 1)
		local isImm: boolean = btest(aux, 2)
		local isCmn: boolean = btest(aux, 4)
		local condStr: string = COND_NAMES[extract(aux, 4, 4) + 1]
		local nzcv4: number = extract(aux, 8, 4)
		if is64 then
			local nlo: number, nhi: number = getX(cpu, rn)
			local mlo: number, mhi: number
			if isImm then
				mlo, mhi = immLo, 0
			else
				mlo, mhi = getX(cpu, rm)
			end
			if isCmn then
				AArch64Cpu.ccmn64(cpu, condStr, nlo, nhi, mlo, mhi, nzcv4)
			else
				AArch64Cpu.ccmp64(cpu, condStr, nlo, nhi, mlo, mhi, nzcv4)
			end
		else
			local nw: number = getW(cpu, rn)
			local mw: number = if isImm then immLo else getW(cpu, rm)
			if isCmn then
				AArch64Cpu.ccmn32(cpu, condStr, nw, mw, nzcv4)
			else
				AArch64Cpu.ccmp32(cpu, condStr, nw, mw, nzcv4)
			end
		end
	elseif op == 43 then
		-- OP_CSEL (bit0=is64, bits1..2=subop 0=CSEL 1=CSINC 2=CSINV 3=CSNEG, bits4..7=cond)
		local is64: boolean = btest(aux, 1)
		local subop: number = extract(aux, 1, 2)
		local cond: number = extract(aux, 4, 4)
		local holds: boolean = evalCondCode(cpu, cond)
		if is64 then
			if holds then
				local nlo: number, nhi: number = getX(cpu, rn)
				setX(cpu, rd, nlo, nhi)
			else
				local mlo: number, mhi: number = getX(cpu, rm)
				if subop == 1 then
					mlo, mhi = Int64.add64(mlo, mhi, 1, 0)
				elseif subop == 2 then
					mlo, mhi = bnot(mlo), bnot(mhi)
				elseif subop == 3 then
					mlo, mhi = Int64.neg64(mlo, mhi)
				end
				setX(cpu, rd, mlo, mhi)
			end
		else
			if holds then
				setW(cpu, rd, getW(cpu, rn))
			else
				local mw: number = getW(cpu, rm)
				if subop == 1 then
					mw = (mw + 1) % TWO32
				elseif subop == 2 then
					mw = bnot(mw)
				elseif subop == 3 then
					mw = (-mw) % TWO32
				end
				setW(cpu, rd, mw)
			end
		end
	elseif op == 44 then
		-- OP_SHIFT (bit0=is64, bit1=isImm, bits2..3=kind 0=LSL 1=LSR 2=ASR 3=ROR)
		local is64: boolean = btest(aux, 1)
		local isImm: boolean = btest(aux, 2)
		local kind: number = extract(aux, 2, 2)
		if is64 then
			local nlo: number, nhi: number = getX(cpu, rn)
			local s: number = band(if isImm then immLo else getW(cpu, rm), 63)
			local rlo: number, rhi: number = applyShift64(nlo, nhi, kind, s)
			setX(cpu, rd, rlo, rhi)
		else
			local nw: number = getW(cpu, rn)
			local s: number = band(if isImm then immLo else getW(cpu, rm), 31)
			setW(cpu, rd, applyShift32(nw, kind, s))
		end
	elseif op == 45 then
		-- OP_MUL_DIV (bit0=is64, bits1..4=subop 0=MADD 1=MSUB 2=SMADDL 3=SMSUBL 4=UMADDL 5=UMSUBL 6=SMULH 7=UMULH 8=UDIV 9=SDIV)
		local is64: boolean = btest(aux, 1)
		local subop: number = extract(aux, 1, 4)
		if subop == 0 then
			if is64 then
				local nlo: number, nhi: number = getX(cpu, rn)
				local mlo: number, mhi: number = getX(cpu, rm)
				local alo: number, ahi: number = getX(cpu, ra)
				local plo: number, phi: number = Int64.mul64(nlo, nhi, mlo, mhi)
				local rlo: number, rhi: number = Int64.add64(alo, ahi, plo, phi)
				setX(cpu, rd, rlo, rhi)
			else
				setW(cpu, rd, Int64.madd32(getW(cpu, rn), getW(cpu, rm), getW(cpu, ra)))
			end
		elseif subop == 1 then
			if is64 then
				local nlo: number, nhi: number = getX(cpu, rn)
				local mlo: number, mhi: number = getX(cpu, rm)
				local alo: number, ahi: number = getX(cpu, ra)
				local plo: number, phi: number = Int64.mul64(nlo, nhi, mlo, mhi)
				local rlo: number, rhi: number = Int64.sub64(alo, ahi, plo, phi)
				setX(cpu, rd, rlo, rhi)
			else
				setW(cpu, rd, Int64.msub32(getW(cpu, rn), getW(cpu, rm), getW(cpu, ra)))
			end
		elseif subop == 2 or subop == 3 then
			local plo: number, phi: number = AArch64Cpu.smull32(getW(cpu, rn), getW(cpu, rm))
			local alo: number, ahi: number = getX(cpu, ra)
			local rlo: number, rhi: number
			if subop == 2 then
				rlo, rhi = Int64.add64(alo, ahi, plo, phi)
			else
				rlo, rhi = Int64.sub64(alo, ahi, plo, phi)
			end
			setX(cpu, rd, rlo, rhi)
		elseif subop == 4 or subop == 5 then
			local plo: number, phi: number = Int64.umull32(getW(cpu, rn), getW(cpu, rm))
			local alo: number, ahi: number = getX(cpu, ra)
			local rlo: number, rhi: number
			if subop == 4 then
				rlo, rhi = Int64.add64(alo, ahi, plo, phi)
			else
				rlo, rhi = Int64.sub64(alo, ahi, plo, phi)
			end
			setX(cpu, rd, rlo, rhi)
		elseif subop == 6 then
			local nlo: number, nhi: number = getX(cpu, rn)
			local mlo: number, mhi: number = getX(cpu, rm)
			local rlo: number, rhi: number = Int64.smulh64(nlo, nhi, mlo, mhi)
			setX(cpu, rd, rlo, rhi)
		elseif subop == 7 then
			local nlo: number, nhi: number = getX(cpu, rn)
			local mlo: number, mhi: number = getX(cpu, rm)
			local rlo: number, rhi: number = Int64.umulh64(nlo, nhi, mlo, mhi)
			setX(cpu, rd, rlo, rhi)
		elseif subop == 8 then
			if is64 then
				local nlo: number, nhi: number = getX(cpu, rn)
				local mlo: number, mhi: number = getX(cpu, rm)
				local rlo: number, rhi: number = Int64.aarch64Udiv64(nlo, nhi, mlo, mhi)
				setX(cpu, rd, rlo, rhi)
			else
				setW(cpu, rd, Int64.aarch64Udiv32(getW(cpu, rn), getW(cpu, rm)))
			end
		else
			if is64 then
				local nlo: number, nhi: number = getX(cpu, rn)
				local mlo: number, mhi: number = getX(cpu, rm)
				local rlo: number, rhi: number = Int64.aarch64Sdiv64(nlo, nhi, mlo, mhi)
				setX(cpu, rd, rlo, rhi)
			else
				setW(cpu, rd, Int64.aarch64Sdiv32(getW(cpu, rn), getW(cpu, rm)))
			end
		end
	elseif op == 46 then
		-- OP_BITFIELD (bit0=is64, bits1..3=subop 0=UBFX 1=SBFX 2=UBFIZ 3=SBFIZ 4=BFI 5=BFXIL 6=EXTR)
		local is64: boolean = btest(aux, 1)
		local subop: number = extract(aux, 1, 3)
		if is64 then
			local nlo: number, nhi: number = getX(cpu, rn)
			local rlo: number, rhi: number
			if subop == 0 then
				rlo, rhi = AArch64Cpu.ubfx64(nlo, nhi, immLo, immHi)
			elseif subop == 1 then
				rlo, rhi = AArch64Cpu.sbfx64(nlo, nhi, immLo, immHi)
			elseif subop == 2 then
				rlo, rhi = AArch64Cpu.ubfiz64(nlo, nhi, immLo, immHi)
			elseif subop == 3 then
				rlo, rhi = AArch64Cpu.sbfiz64(nlo, nhi, immLo, immHi)
			elseif subop == 4 then
				local dlo: number, dhi: number = getX(cpu, rd)
				rlo, rhi = Int64.bfi64(dlo, dhi, nlo, nhi, immLo, immHi)
			elseif subop == 5 then
				local dlo: number, dhi: number = getX(cpu, rd)
				rlo, rhi = AArch64Cpu.bfxil64(dlo, dhi, nlo, nhi, immLo, immHi)
			else
				local mlo: number, mhi: number = getX(cpu, rm)
				rlo, rhi = AArch64Cpu.extr64(nlo, nhi, mlo, mhi, immLo)
			end
			setX(cpu, rd, rlo, rhi)
		else
			local nw: number = getW(cpu, rn)
			local rw: number
			if subop == 0 then
				rw = AArch64Cpu.ubfx32(nw, immLo, immHi)
			elseif subop == 1 then
				rw = AArch64Cpu.sbfx32(nw, immLo, immHi)
			elseif subop == 2 then
				rw = AArch64Cpu.ubfiz32(nw, immLo, immHi)
			elseif subop == 3 then
				rw = AArch64Cpu.sbfiz32(nw, immLo, immHi)
			elseif subop == 4 then
				rw = AArch64Cpu.bfi32(getW(cpu, rd), nw, immLo, immHi)
			elseif subop == 5 then
				rw = AArch64Cpu.bfxil32(getW(cpu, rd), nw, immLo, immHi)
			else
				rw = AArch64Cpu.extr32(nw, getW(cpu, rm), immLo)
			end
			setW(cpu, rd, rw)
		end
	elseif op == 47 then
		-- OP_BITOP (bit0=is64, bits1..3=subop 0=CLZ 1=CLS 2=RBIT 3=REV 4=REV16 5=REV32)
		local is64: boolean = btest(aux, 1)
		local subop: number = extract(aux, 1, 3)
		if is64 then
			local nlo: number, nhi: number = getX(cpu, rn)
			local rlo: number, rhi: number
			if subop == 0 then
				rlo, rhi = Int64.clz64(nlo, nhi), 0
			elseif subop == 1 then
				local cnt: number = if btest(nhi, 0x80000000)
					then Int64.clz64(bnot(nlo), bnot(nhi)) - 1
					else Int64.clz64(nlo, nhi) - 1
				rlo, rhi = cnt, 0
			elseif subop == 2 then
				rlo, rhi = AArch64Cpu.rbit64(nlo, nhi)
			elseif subop == 3 then
				rlo, rhi = Int64.byteswap64(nlo, nhi)
			elseif subop == 4 then
				rlo, rhi = AArch64Cpu.rev16_64(nlo, nhi)
			else
				rlo, rhi = AArch64Cpu.rev32_64(nlo, nhi)
			end
			setX(cpu, rd, rlo, rhi)
		else
			local nw: number = getW(cpu, rn)
			local rw: number
			if subop == 0 then
				rw = bit32.countlz(nw)
			elseif subop == 1 then
				rw = bit32.countlz(if btest(nw, 0x80000000) then bnot(nw) else nw) - 1
			elseif subop == 2 then
				rw = AArch64Cpu.rbit32(nw)
			elseif subop == 3 then
				rw = bit32.byteswap(nw)
			else
				rw = AArch64Cpu.rev16_32(nw)
			end
			setW(cpu, rd, rw)
		end
	else
		error(string.format("FAIL_CLOSED_UOP_UNKNOWN_INT_OP: %d", op))
	end
end

-- ============================================================================
-- Family 1: Memory Loads / Stores / Pairs / Structs (`64 .. 95`)
-- ============================================================================

local function computeMemAddr(
	cpu: CpuState,
	rn: number,
	rm: number,
	addrMode: number,
	extKind: number,
	shiftAmt: number,
	immLo: number
): (number, number, number, number)
	local baseLo: number, baseHi: number = getXOrSP(cpu, rn)
	if addrMode == 0 then
		local effLo: number, effHi: number = addSigned32To64(baseLo, baseHi, Int64.sext32(immLo))
		return effLo, effHi, baseLo, baseHi
	elseif addrMode == 1 then
		local effLo: number, effHi: number = addSigned32To64(baseLo, baseHi, Int64.sext32(immLo))
		return effLo, effHi, effLo, effHi
	elseif addrMode == 2 then
		local wbLo: number, wbHi: number = addSigned32To64(baseLo, baseHi, Int64.sext32(immLo))
		return baseLo, baseHi, wbLo, wbHi
	else
		local mlo: number, mhi: number = getX(cpu, rm)
		local ilo: number, ihi: number
		if extKind == 1 then
			ilo, ihi = mlo, 0
		elseif extKind == 2 then
			ilo = mlo
			ihi = if btest(mlo, 0x80000000) then 0xFFFFFFFF else 0
		else
			ilo, ihi = mlo, mhi
		end
		if shiftAmt > 0 then
			ilo, ihi = Int64.shl64(ilo, ihi, shiftAmt)
		end
		local effLo: number, effHi: number = Int64.add64(baseLo, baseHi, ilo, ihi)
		return effLo, effHi, baseLo, baseHi
	end
end

local function execMemOp(
	cpu: CpuState,
	op: number,
	rd: number,
	rn: number,
	rm: number,
	ra: number,
	aux: number,
	immLo: number,
	_immHi: number
)
	if op == 64 then
		-- OP_LDR
		local kind: number = extract(aux, 0, 4)
		local addrMode: number = extract(aux, 4, 2)
		local extKind: number = extract(aux, 6, 4)
		local shiftAmt: number = extract(aux, 10, 3)
		local effLo: number, _effHi: number, wbLo: number, wbHi: number =
			computeMemAddr(cpu, rn, rm, addrMode, extKind, shiftAmt, immLo)
		if kind == 0 then
			AArch64Cpu.loadBInto(cpu, rd, effLo)
		elseif kind == 1 then
			AArch64Cpu.loadS8_32Into(cpu, rd, effLo)
		elseif kind == 2 then
			AArch64Cpu.loadS8_64Into(cpu, rd, effLo)
		elseif kind == 3 then
			AArch64Cpu.loadHInto(cpu, rd, effLo)
		elseif kind == 4 then
			AArch64Cpu.loadS16_32Into(cpu, rd, effLo)
		elseif kind == 5 then
			AArch64Cpu.loadS16_64Into(cpu, rd, effLo)
		elseif kind == 6 then
			AArch64Cpu.loadWInto(cpu, rd, effLo)
		elseif kind == 7 then
			AArch64Cpu.loadS32_64Into(cpu, rd, effLo)
		elseif kind == 8 then
			AArch64Cpu.loadXInto(cpu, rd, effLo)
		elseif kind == 9 then
			AArch64Cpu.setB(cpu, rd, AArch64Cpu.loadU8(cpu, effLo))
		elseif kind == 10 then
			AArch64Cpu.setH(cpu, rd, AArch64Cpu.loadU16(cpu, effLo))
		elseif kind == 11 then
			AArch64Cpu.loadSInto(cpu, rd, effLo)
		elseif kind == 12 then
			AArch64Cpu.loadDInto(cpu, rd, effLo)
		elseif kind == 13 then
			AArch64Cpu.loadQ128Into(cpu, rd, effLo)
		else
			error(string.format("FAIL_CLOSED_UOP_LDR_KIND: %d", kind))
		end
		if addrMode == 1 or addrMode == 2 then
			setXOrSP(cpu, rn, wbLo, wbHi)
		end
	elseif op == 65 then
		-- OP_STR
		local kind: number = extract(aux, 0, 4)
		local addrMode: number = extract(aux, 4, 2)
		local extKind: number = extract(aux, 6, 4)
		local shiftAmt: number = extract(aux, 10, 3)
		local effLo: number, _effHi: number, wbLo: number, wbHi: number =
			computeMemAddr(cpu, rn, rm, addrMode, extKind, shiftAmt, immLo)
		if kind == 0 then
			AArch64Cpu.storeU8(cpu, effLo, getW(cpu, rd))
		elseif kind == 3 then
			AArch64Cpu.storeU16(cpu, effLo, getW(cpu, rd))
		elseif kind == 6 then
			AArch64Cpu.storeU32(cpu, effLo, getW(cpu, rd))
		elseif kind == 8 then
			local vlo: number, vhi: number = getX(cpu, rd)
			AArch64Cpu.storeU64(cpu, effLo, vlo, vhi)
		elseif kind == 9 then
			AArch64Cpu.storeU8(cpu, effLo, AArch64Cpu.getB(cpu, rd))
		elseif kind == 10 then
			AArch64Cpu.storeU16(cpu, effLo, AArch64Cpu.getH(cpu, rd))
		elseif kind == 11 then
			AArch64Cpu.storeU32(cpu, effLo, getS(cpu, rd))
		elseif kind == 12 then
			local dlo: number, dhi: number = getD(cpu, rd)
			AArch64Cpu.storeU64(cpu, effLo, dlo, dhi)
		elseif kind == 13 then
			AArch64Cpu.storeQ128From(cpu, rd, effLo)
		else
			error(string.format("FAIL_CLOSED_UOP_STR_KIND: %d", kind))
		end
		if addrMode == 1 or addrMode == 2 then
			setXOrSP(cpu, rn, wbLo, wbHi)
		end
	elseif op == 66 then
		-- OP_LDP (kind: 0=W32, 1=SW64, 2=X64, 3=S32, 4=D64, 5=Q128; rd=rt1, ra=rt2)
		local kind: number = extract(aux, 0, 3)
		local addrMode: number = extract(aux, 4, 2)
		local effLo: number, _effHi: number, wbLo: number, wbHi: number =
			computeMemAddr(cpu, rn, 31, addrMode, 0, 0, immLo)
		if kind == 0 then
			AArch64Cpu.loadPairU32(cpu, rd, ra, effLo)
		elseif kind == 1 then
			local l1: number, h1: number = AArch64Cpu.loadS32_64(cpu, effLo)
			local l2: number, h2: number = AArch64Cpu.loadS32_64(cpu, (effLo + 4) % TWO32)
			setX(cpu, rd, l1, h1)
			setX(cpu, ra, l2, h2)
		elseif kind == 2 then
			AArch64Cpu.loadPairU64(cpu, rd, ra, effLo)
		elseif kind == 3 then
			local s1: number = AArch64Cpu.loadU32(cpu, effLo)
			local s2: number = AArch64Cpu.loadU32(cpu, (effLo + 4) % TWO32)
			setS(cpu, rd, s1)
			setS(cpu, ra, s2)
		elseif kind == 4 then
			AArch64Cpu.loadPairD64Into(cpu, rd, ra, effLo)
		elseif kind == 5 then
			AArch64Cpu.loadPairQ128Into(cpu, rd, ra, effLo)
		else
			error(string.format("FAIL_CLOSED_UOP_LDP_KIND: %d", kind))
		end
		if addrMode == 1 or addrMode == 2 then
			setXOrSP(cpu, rn, wbLo, wbHi)
		end
	elseif op == 67 then
		-- OP_STP
		local kind: number = extract(aux, 0, 3)
		local addrMode: number = extract(aux, 4, 2)
		local effLo: number, _effHi: number, wbLo: number, wbHi: number =
			computeMemAddr(cpu, rn, 31, addrMode, 0, 0, immLo)
		if kind == 0 then
			AArch64Cpu.storePairU32(cpu, effLo, getW(cpu, rd), getW(cpu, ra))
		elseif kind == 2 then
			local l1: number, h1: number = getX(cpu, rd)
			local l2: number, h2: number = getX(cpu, ra)
			AArch64Cpu.storePairU64(cpu, effLo, l1, h1, l2, h2)
		elseif kind == 3 then
			AArch64Cpu.storePairU32(cpu, effLo, getS(cpu, rd), getS(cpu, ra))
		elseif kind == 4 then
			AArch64Cpu.storePairD64From(cpu, rd, ra, effLo)
		elseif kind == 5 then
			AArch64Cpu.storePairQ128From(cpu, rd, ra, effLo)
		else
			error(string.format("FAIL_CLOSED_UOP_STP_KIND: %d", kind))
		end
		if addrMode == 1 or addrMode == 2 then
			setXOrSP(cpu, rn, wbLo, wbHi)
		end
	elseif op == 68 then
		-- OP_LDR_LIT (immLo = absolute RVA)
		local kind: number = extract(aux, 0, 4)
		if kind == 6 then
			AArch64Cpu.loadWInto(cpu, rd, immLo)
		elseif kind == 7 then
			AArch64Cpu.loadS32_64Into(cpu, rd, immLo)
		elseif kind == 8 then
			AArch64Cpu.loadXInto(cpu, rd, immLo)
		elseif kind == 11 then
			AArch64Cpu.loadSInto(cpu, rd, immLo)
		elseif kind == 12 then
			AArch64Cpu.loadDInto(cpu, rd, immLo)
		elseif kind == 13 then
			AArch64Cpu.loadQ128Into(cpu, rd, immLo)
		else
			error(string.format("FAIL_CLOSED_UOP_LDR_LIT_KIND: %d", kind))
		end
	elseif op == 69 or op == 70 or op == 71 or op == 72 or op == 73 then
		-- NEON struct load/store (LD1..LD4, ST1..ST4, LD1R, LD/ST lane)
		local baseLo: number, baseHi: number = getXOrSP(cpu, rn)
		local wbMode: number = extract(aux, 6, 2)
		local r0: number = rd
		local r1: number = (rd + 1) % 32
		local r2: number = (rd + 2) % 32
		local r3: number = (rd + 3) % 32
		if op == 69 then
			local nRegs: number = extract(aux, 0, 3)
			local vasId: number = extract(aux, 3, 3)
			if btest(aux, 256) then
				local is128: boolean = (vasId % 2) == 1
				for k = 0, nRegs - 1 do
					local vr: number = (rd + k) % 32
					if is128 then
						AArch64Cpu.loadQ128Into(cpu, vr, (baseLo + k * 16) % TWO32)
					else
						AArch64Cpu.loadDInto(cpu, vr, (baseLo + k * 8) % TWO32)
					end
				end
			else
				AArch64Cpu.ldStruct(cpu, r0, r1, r2, r3, nRegs, baseLo, VAS_NAMES[vasId + 1])
			end
		elseif op == 70 then
			local nRegs: number = extract(aux, 0, 3)
			local vasId: number = extract(aux, 3, 3)
			if btest(aux, 256) then
				local is128: boolean = (vasId % 2) == 1
				for k = 0, nRegs - 1 do
					local vr: number = (rd + k) % 32
					if is128 then
						AArch64Cpu.storeQ128From(cpu, vr, (baseLo + k * 16) % TWO32)
					else
						local dlo: number, dhi: number = getD(cpu, vr)
						AArch64Cpu.storeU64(cpu, (baseLo + k * 8) % TWO32, dlo, dhi)
					end
				end
			else
				AArch64Cpu.stStruct(cpu, r0, r1, r2, r3, nRegs, baseLo, VAS_NAMES[vasId + 1])
			end
		elseif op == 71 then
			local vas: string = VAS_NAMES[extract(aux, 3, 3) + 1]
			AArch64Cpu.ld1r(cpu, r0, baseLo, vas)
		elseif op == 72 then
			local nRegs: number = extract(aux, 0, 3)
			local elemBytes: number = lshift(1, extract(aux, 3, 2))
			local laneIdx: number = extract(aux, 8, 4)
			AArch64Cpu.ldStructLane(cpu, r0, r1, r2, r3, nRegs, baseLo, elemBytes, laneIdx)
		else
			local nRegs: number = extract(aux, 0, 3)
			local elemBytes: number = lshift(1, extract(aux, 3, 2))
			local laneIdx: number = extract(aux, 8, 4)
			AArch64Cpu.stStructLane(cpu, r0, r1, r2, r3, nRegs, baseLo, elemBytes, laneIdx)
		end
		if wbMode == 1 then
			local nlo: number, nhi: number = addSigned32To64(baseLo, baseHi, Int64.sext32(immLo))
			setXOrSP(cpu, rn, nlo, nhi)
		elseif wbMode == 2 then
			local mlo: number, mhi: number = getX(cpu, rm)
			local nlo: number, nhi: number = Int64.add64(baseLo, baseHi, mlo, mhi)
			setXOrSP(cpu, rn, nlo, nhi)
		end
	else
		error(string.format("FAIL_CLOSED_UOP_UNKNOWN_MEM_OP: %d", op))
	end
end

-- ============================================================================
-- Family 3: Scalar IEEE-754 FP32 / FP64 / FP16 (`96 .. 127`)
-- ============================================================================

local function fminF64Bits(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	if Float754.isNaNF64Bits(alo, ahi) then
		return alo, bor(ahi, 0x00080000)
	end
	if Float754.isNaNF64Bits(blo, bhi) then
		return blo, bor(bhi, 0x00080000)
	end
	local a: number = Float754.f64FromBits(alo, ahi)
	local b: number = Float754.f64FromBits(blo, bhi)
	if a < b then
		return alo, ahi
	elseif b < a then
		return blo, bhi
	else
		-- Signed zero: -0.0 < +0.0
		if btest(ahi, 0x80000000) then
			return alo, ahi
		end
		return blo, bhi
	end
end

local function fmaxF64Bits(alo: number, ahi: number, blo: number, bhi: number): (number, number)
	if Float754.isNaNF64Bits(alo, ahi) then
		return alo, bor(ahi, 0x00080000)
	end
	if Float754.isNaNF64Bits(blo, bhi) then
		return blo, bor(bhi, 0x00080000)
	end
	local a: number = Float754.f64FromBits(alo, ahi)
	local b: number = Float754.f64FromBits(blo, bhi)
	if a > b then
		return alo, ahi
	elseif b > a then
		return blo, bhi
	else
		-- Signed zero: +0.0 > -0.0
		if not btest(ahi, 0x80000000) then
			return alo, ahi
		end
		return blo, bhi
	end
end

local CVT_S_TO_W: { [number]: (number) -> number } = {
	[14] = Float754.fcvtzsI32FromF32Bits,
	[15] = Float754.fcvtzuU32FromF32Bits,
	[22] = Float754.fcvtmsI32FromF32Bits,
	[23] = Float754.fcvtmuU32FromF32Bits,
	[30] = Float754.fcvtpsI32FromF32Bits,
	[31] = Float754.fcvtpuU32FromF32Bits,
	[38] = Float754.fcvtasI32FromF32Bits,
	[39] = Float754.fcvtauU32FromF32Bits,
}

local CVT_S_TO_X: { [number]: (number) -> (number, number) } = {
	[16] = Float754.fcvtzsI64FromF32Bits,
	[17] = Float754.fcvtzuU64FromF32Bits,
	[24] = Float754.fcvtmsI64FromF32Bits,
	[25] = Float754.fcvtmuU64FromF32Bits,
	[32] = Float754.fcvtpsI64FromF32Bits,
	[33] = Float754.fcvtpuU64FromF32Bits,
	[40] = Float754.fcvtasI64FromF32Bits,
	[41] = Float754.fcvtauU64FromF32Bits,
}

local CVT_D_TO_W: { [number]: (number, number) -> number } = {
	[18] = Float754.fcvtzsI32FromF64Bits,
	[19] = Float754.fcvtzuU32FromF64Bits,
	[26] = Float754.fcvtmsI32FromF64Bits,
	[27] = Float754.fcvtmuU32FromF64Bits,
	[34] = Float754.fcvtpsI32FromF64Bits,
	[35] = Float754.fcvtpuU32FromF64Bits,
	[42] = Float754.fcvtasI32FromF64Bits,
	[43] = Float754.fcvtauU32FromF64Bits,
}

local CVT_D_TO_X: { [number]: (number, number) -> (number, number) } = {
	[20] = Float754.fcvtzsI64FromF64Bits,
	[21] = Float754.fcvtzuU64FromF64Bits,
	[28] = Float754.fcvtmsI64FromF64Bits,
	[29] = Float754.fcvtmuU64FromF64Bits,
	[36] = Float754.fcvtpsI64FromF64Bits,
	[37] = Float754.fcvtpuU64FromF64Bits,
	[44] = Float754.fcvtasI64FromF64Bits,
	[45] = Float754.fcvtauU64FromF64Bits,
}

local function execFpCvt(cpu: CpuState, rd: number, rn: number, aux: number, immLo: number)
	local subop: number = extract(aux, 0, 6)
	local isFixed: boolean = btest(aux, 256)
	if not isFixed then
		local fsw = CVT_S_TO_W[subop]
		if fsw ~= nil then
			setW(cpu, rd, fsw(getS(cpu, rn)))
			return
		end
		local fsx = CVT_S_TO_X[subop]
		if fsx ~= nil then
			local lo: number, hi: number = fsx(getS(cpu, rn))
			setX(cpu, rd, lo, hi)
			return
		end
		local fdw = CVT_D_TO_W[subop]
		if fdw ~= nil then
			local dlo: number, dhi: number = getD(cpu, rn)
			setW(cpu, rd, fdw(dlo, dhi))
			return
		end
		local fdx = CVT_D_TO_X[subop]
		if fdx ~= nil then
			local dlo: number, dhi: number = getD(cpu, rn)
			local lo: number, hi: number = fdx(dlo, dhi)
			setX(cpu, rd, lo, hi)
			return
		end
	end
	if subop == 0 then
		local dlo: number, dhi: number = Float754.fcvtF32ToF64Bits(getS(cpu, rn))
		setD(cpu, rd, dlo, dhi)
	elseif subop == 1 then
		local dlo: number, dhi: number = getD(cpu, rn)
		setS(cpu, rd, Float754.fcvtF64ToF32Bits(dlo, dhi))
	elseif subop == 2 then
		AArch64Cpu.setH(cpu, rd, Float754.f32ToF16Bits(getS(cpu, rn)))
	elseif subop == 3 then
		setS(cpu, rd, Float754.f16ToF32Bits(AArch64Cpu.getH(cpu, rn)))
	elseif subop == 4 then
		local dlo: number, dhi: number = getD(cpu, rn)
		AArch64Cpu.setH(cpu, rd, Float754.f32ToF16Bits(Float754.fcvtF64ToF32Bits(dlo, dhi)))
	elseif subop == 5 then
		local dlo: number, dhi: number = Float754.fcvtF32ToF64Bits(Float754.f16ToF32Bits(AArch64Cpu.getH(cpu, rn)))
		setD(cpu, rd, dlo, dhi)
	elseif subop == 6 then
		local w: number = getW(cpu, rn)
		setS(cpu, rd, if isFixed then Float754.scvtfF32FromI32FixedBits(w, immLo) else Float754.scvtfF32FromI32Bits(w))
	elseif subop == 7 then
		local w: number = getW(cpu, rn)
		setS(cpu, rd, if isFixed then Float754.ucvtfF32FromU32FixedBits(w, immLo) else Float754.ucvtfF32FromU32Bits(w))
	elseif subop == 8 then
		local lo: number, hi: number = getX(cpu, rn)
		setS(cpu, rd, if isFixed then Float754.scvtfF32FromI64FixedBits(lo, hi, immLo) else Float754.scvtfF32FromI64Bits(lo, hi))
	elseif subop == 9 then
		local lo: number, hi: number = getX(cpu, rn)
		setS(cpu, rd, if isFixed then Float754.ucvtfF32FromU64FixedBits(lo, hi, immLo) else Float754.ucvtfF32FromU64Bits(lo, hi))
	elseif subop == 10 then
		local w: number = getW(cpu, rn)
		local dlo: number, dhi: number
		if isFixed then
			dlo, dhi = Float754.scvtfF64FromI32FixedBits(w, immLo)
		else
			dlo, dhi = Float754.scvtfF64FromI32Bits(w)
		end
		setD(cpu, rd, dlo, dhi)
	elseif subop == 11 then
		local w: number = getW(cpu, rn)
		local dlo: number, dhi: number
		if isFixed then
			dlo, dhi = Float754.ucvtfF64FromU32FixedBits(w, immLo)
		else
			dlo, dhi = Float754.ucvtfF64FromU32Bits(w)
		end
		setD(cpu, rd, dlo, dhi)
	elseif subop == 12 then
		local lo: number, hi: number = getX(cpu, rn)
		local dlo: number, dhi: number
		if isFixed then
			dlo, dhi = Float754.scvtfF64FromI64FixedBits(lo, hi, immLo)
		else
			dlo, dhi = Float754.scvtfF64FromI64Bits(lo, hi)
		end
		setD(cpu, rd, dlo, dhi)
	elseif subop == 13 then
		local lo: number, hi: number = getX(cpu, rn)
		local dlo: number, dhi: number
		if isFixed then
			dlo, dhi = Float754.ucvtfF64FromU64FixedBits(lo, hi, immLo)
		else
			dlo, dhi = Float754.ucvtfF64FromU64Bits(lo, hi)
		end
		setD(cpu, rd, dlo, dhi)
	elseif subop == 14 then
		setW(cpu, rd, Float754.fcvtzsI32FromF32FixedBits(getS(cpu, rn), immLo))
	elseif subop == 15 then
		setW(cpu, rd, Float754.fcvtzuU32FromF32FixedBits(getS(cpu, rn), immLo))
	elseif subop == 16 then
		local lo: number, hi: number = Float754.fcvtzsI64FromF32FixedBits(getS(cpu, rn), immLo)
		setX(cpu, rd, lo, hi)
	elseif subop == 17 then
		local lo: number, hi: number = Float754.fcvtzuU64FromF32FixedBits(getS(cpu, rn), immLo)
		setX(cpu, rd, lo, hi)
	elseif subop == 18 then
		local dlo: number, dhi: number = getD(cpu, rn)
		setW(cpu, rd, Float754.fcvtzsI32FromF64FixedBits(dlo, dhi, immLo))
	elseif subop == 19 then
		local dlo: number, dhi: number = getD(cpu, rn)
		setW(cpu, rd, Float754.fcvtzuU32FromF64FixedBits(dlo, dhi, immLo))
	elseif subop == 20 then
		local dlo: number, dhi: number = getD(cpu, rn)
		local lo: number, hi: number = Float754.fcvtzsI64FromF64FixedBits(dlo, dhi, immLo)
		setX(cpu, rd, lo, hi)
	elseif subop == 21 then
		local dlo: number, dhi: number = getD(cpu, rn)
		local lo: number, hi: number = Float754.fcvtzuU64FromF64FixedBits(dlo, dhi, immLo)
		setX(cpu, rd, lo, hi)
	elseif subop == 46 then
		-- Scalar SIMD-register `scvtf sD, sN[, #fbits]`
		local w: number = getS(cpu, rn)
		setS(cpu, rd, if isFixed then Float754.scvtfF32FromI32FixedBits(w, immLo) else Float754.scvtfF32FromI32Bits(w))
	elseif subop == 47 then
		-- Scalar SIMD-register `ucvtf sD, sN[, #fbits]`
		local w: number = getS(cpu, rn)
		setS(cpu, rd, if isFixed then Float754.ucvtfF32FromU32FixedBits(w, immLo) else Float754.ucvtfF32FromU32Bits(w))
	elseif subop == 48 then
		-- Scalar SIMD-register `scvtf dD, dN[, #fbits]`
		local lo: number, hi: number = getD(cpu, rn)
		local rlo: number, rhi: number
		if isFixed then
			rlo, rhi = Float754.scvtfF64FromI64FixedBits(lo, hi, immLo)
		else
			rlo, rhi = Float754.scvtfF64FromI64Bits(lo, hi)
		end
		setD(cpu, rd, rlo, rhi)
	elseif subop == 49 then
		-- Scalar SIMD-register `ucvtf dD, dN[, #fbits]`
		local lo: number, hi: number = getD(cpu, rn)
		local rlo: number, rhi: number
		if isFixed then
			rlo, rhi = Float754.ucvtfF64FromU64FixedBits(lo, hi, immLo)
		else
			rlo, rhi = Float754.ucvtfF64FromU64Bits(lo, hi)
		end
		setD(cpu, rd, rlo, rhi)
	elseif subop == 50 then
		-- Scalar SIMD-register `fcvtzs sD, sN[, #fbits]`
		local s: number = getS(cpu, rn)
		setS(cpu, rd, if isFixed then Float754.fcvtzsI32FromF32FixedBits(s, immLo) else Float754.fcvtzsI32FromF32Bits(s))
	elseif subop == 51 then
		-- Scalar SIMD-register `fcvtzu sD, sN[, #fbits]`
		local s: number = getS(cpu, rn)
		setS(cpu, rd, if isFixed then Float754.fcvtzuU32FromF32FixedBits(s, immLo) else Float754.fcvtzuU32FromF32Bits(s))
	elseif subop == 52 then
		-- Scalar SIMD-register `fcvtzs dD, dN[, #fbits]`
		local dlo: number, dhi: number = getD(cpu, rn)
		local rlo: number, rhi: number
		if isFixed then
			rlo, rhi = Float754.fcvtzsI64FromF64FixedBits(dlo, dhi, immLo)
		else
			rlo, rhi = Float754.fcvtzsI64FromF64Bits(dlo, dhi)
		end
		setD(cpu, rd, rlo, rhi)
	elseif subop == 53 then
		-- Scalar SIMD-register `fcvtzu dD, dN[, #fbits]`
		local dlo: number, dhi: number = getD(cpu, rn)
		local rlo: number, rhi: number
		if isFixed then
			rlo, rhi = Float754.fcvtzuU64FromF64FixedBits(dlo, dhi, immLo)
		else
			rlo, rhi = Float754.fcvtzuU64FromF64Bits(dlo, dhi)
		end
		setD(cpu, rd, rlo, rhi)
	else
		error(string.format("FAIL_CLOSED_UOP_FP_CVT_SUBOP: %d", subop))
	end
end

local FP_UN_32: { [number]: (number) -> number } = {
	[0] = Float754.absF32Bits, [1] = Float754.negF32Bits, [2] = Float754.sqrtF32Bits,
	[3] = Float754.frintpF32Bits, [4] = Float754.frintmF32Bits, [5] = Float754.frintzF32Bits,
	[6] = Float754.frintnF32Bits, [7] = Float754.frintaF32Bits, [8] = Float754.frintxF32Bits,
	[9] = Float754.aarch64FrecpeF32Bits, [10] = Float754.aarch64FrsqrteF32Bits,
}
local FP_UN_64: { [number]: (number, number) -> (number, number) } = {
	[0] = Float754.absF64Bits, [1] = Float754.negF64Bits, [2] = Float754.sqrtF64Bits,
	[3] = Float754.frintpF64Bits, [4] = Float754.frintmF64Bits, [5] = Float754.frintzF64Bits,
	[6] = Float754.frintnF64Bits, [7] = Float754.frintaF64Bits, [8] = Float754.frintxF64Bits,
}
local FP_BIN_32: { [number]: (number, number) -> number } = {
	[0] = Float754.addF32Bits, [1] = Float754.subF32Bits, [2] = Float754.mulF32Bits, [3] = Float754.divF32Bits,
	[4] = Float754.aarch64FnmulF32Bits, [5] = Float754.aarch64FminF32Bits, [6] = Float754.aarch64FmaxF32Bits,
	[7] = Float754.aarch64FminnmF32Bits, [8] = Float754.aarch64FmaxnmF32Bits,
	[9] = Float754.aarch64FrecpsF32Bits, [10] = Float754.aarch64FrsqrtsF32Bits, [11] = Float754.abdF32Bits,
}
local FP_BIN_64: { [number]: (number, number, number, number) -> (number, number) } = {
	[0] = Float754.addF64Bits, [1] = Float754.subF64Bits, [2] = Float754.mulF64Bits, [3] = Float754.divF64Bits,
	[4] = Float754.aarch64FnmulF64Bits, [5] = fminF64Bits, [6] = fmaxF64Bits,
	[7] = Float754.aarch64FminnmF64Bits, [8] = Float754.aarch64FmaxnmF64Bits, [11] = Float754.abdF64Bits,
}
local FP_FMA_32: { [number]: (number, number, number) -> number } = {
	[0] = Float754.aarch64FmaddF32, [1] = Float754.aarch64FmsubF32,
	[2] = Float754.aarch64FnmaddF32, [3] = Float754.aarch64FnmsubF32,
}
local FP_FMA_64: { [number]: (number, number, number, number, number, number) -> (number, number) } = {
	[0] = Float754.aarch64FmaddF64, [1] = Float754.aarch64FmsubF64,
	[2] = Float754.aarch64FnmaddF64, [3] = Float754.aarch64FnmsubF64,
}

local function execFpOp(
	cpu: CpuState,
	op: number,
	rd: number,
	rn: number,
	rm: number,
	ra: number,
	aux: number,
	immLo: number,
	immHi: number
)
	if op == 96 then
		-- OP_FMOV
		if aux == 0 then
			AArch64Cpu.movS(cpu, rd, rn)
		elseif aux == 1 then
			local lo: number, hi: number = getD(cpu, rn)
			setD(cpu, rd, lo, hi)
		elseif aux == 2 then
			AArch64Cpu.movSFromW(cpu, rd, rn)
		elseif aux == 3 then
			setW(cpu, rd, getS(cpu, rn))
		elseif aux == 4 then
			local lo: number, hi: number = getX(cpu, rn)
			setD(cpu, rd, lo, hi)
		elseif aux == 5 then
			local lo: number, hi: number = getD(cpu, rn)
			setX(cpu, rd, lo, hi)
		elseif aux == 6 then
			setS(cpu, rd, immLo)
		elseif aux == 7 then
			setD(cpu, rd, immLo, immHi)
		elseif aux == 8 then
			local lo: number, hi: number = getX(cpu, rn)
			local di: number = rd + 1
			cpu.q2[di] = lo
			cpu.q3[di] = hi
		elseif aux == 9 then
			local ni: number = rn + 1
			setX(cpu, rd, cpu.q2[ni], cpu.q3[ni])
		elseif aux == 10 then
			AArch64Cpu.setH(cpu, rd, getW(cpu, rn))
		elseif aux == 11 then
			setW(cpu, rd, AArch64Cpu.getH(cpu, rn))
		else
			error(string.format("FAIL_CLOSED_UOP_FMOV_SUBOP: %d", aux))
		end
	elseif op == 97 then
		local is64: boolean = btest(aux, 1)
		local subop: number = extract(aux, 1, 4)
		if is64 then
			local fn = FP_UN_64[subop]
			if fn == nil then
				error(string.format("FAIL_CLOSED_UOP_FP_UN64_SUBOP: %d", subop))
			end
			local lo: number, hi: number = getD(cpu, rn)
			local rlo: number, rhi: number = fn(lo, hi)
			setD(cpu, rd, rlo, rhi)
		else
			local fn = FP_UN_32[subop]
			if fn == nil then
				error(string.format("FAIL_CLOSED_UOP_FP_UN32_SUBOP: %d", subop))
			end
			setS(cpu, rd, fn(getS(cpu, rn)))
		end
	elseif op == 98 then
		local is64: boolean = btest(aux, 1)
		local subop: number = extract(aux, 1, 4)
		local isLane: boolean = btest(aux, 256)
		if is64 then
			local fn = FP_BIN_64[subop]
			if fn == nil then
				error(string.format("FAIL_CLOSED_UOP_FP_BIN64_SUBOP: %d", subop))
			end
			local alo: number, ahi: number = getD(cpu, rn)
			local blo: number, bhi: number
			if isLane then
				local mi: number = rm + 1
				if ra == 0 then
					blo, bhi = cpu.q0[mi], cpu.q1[mi]
				else
					blo, bhi = cpu.q2[mi], cpu.q3[mi]
				end
			else
				blo, bhi = getD(cpu, rm)
			end
			local rlo: number, rhi: number = fn(alo, ahi, blo, bhi)
			setD(cpu, rd, rlo, rhi)
		else
			local fn = FP_BIN_32[subop]
			if fn == nil then
				error(string.format("FAIL_CLOSED_UOP_FP_BIN32_SUBOP: %d", subop))
			end
			local bBits: number
			if isLane then
				local mi: number = rm + 1
				bBits = if ra == 0 then cpu.q0[mi] elseif ra == 1 then cpu.q1[mi] elseif ra == 2 then cpu.q2[mi] else cpu.q3[mi]
			else
				bBits = getS(cpu, rm)
			end
			setS(cpu, rd, fn(getS(cpu, rn), bBits))
		end
	elseif op == 99 then
		local is64: boolean = btest(aux, 1)
		local subop: number = extract(aux, 1, 2)
		if is64 then
			local nlo: number, nhi: number = getD(cpu, rn)
			local mlo: number, mhi: number = getD(cpu, rm)
			local alo: number, ahi: number = getD(cpu, ra)
			local rlo: number, rhi: number = FP_FMA_64[subop](nlo, nhi, mlo, mhi, alo, ahi)
			setD(cpu, rd, rlo, rhi)
		else
			setS(cpu, rd, FP_FMA_32[subop](getS(cpu, rn), getS(cpu, rm), getS(cpu, ra)))
		end
	elseif op == 100 then
		-- OP_FP_CMP (bit0=is64, bit1=isZero, bit2=isCcmp, bits4..7=cond, bits8..11=nzcv4)
		local is64: boolean = btest(aux, 1)
		local isZero: boolean = btest(aux, 2)
		local isCcmp: boolean = btest(aux, 4)
		if is64 then
			local nlo: number, nhi: number = getD(cpu, rn)
			local mlo: number, mhi: number
			if isZero then
				mlo, mhi = 0, 0
			else
				mlo, mhi = getD(cpu, rm)
			end
			if isCcmp then
				AArch64Cpu.fccmp64(cpu, COND_NAMES[extract(aux, 4, 4) + 1], nlo, nhi, mlo, mhi, extract(aux, 8, 4))
			else
				AArch64Cpu.fcmp64(cpu, nlo, nhi, mlo, mhi)
			end
		else
			local sn: number = getS(cpu, rn)
			local sm: number = if isZero then 0 else getS(cpu, rm)
			if isCcmp then
				AArch64Cpu.fccmp32(cpu, COND_NAMES[extract(aux, 4, 4) + 1], sn, sm, extract(aux, 8, 4))
			else
				AArch64Cpu.fcmp32(cpu, sn, sm)
			end
		end
	elseif op == 101 then
		-- OP_FP_CSEL (bit0=is64, bits4..7=cond)
		local is64: boolean = btest(aux, 1)
		local holds: boolean = evalCondCode(cpu, extract(aux, 4, 4))
		if is64 then
			local lo: number, hi: number
			if holds then
				lo, hi = getD(cpu, rn)
			else
				lo, hi = getD(cpu, rm)
			end
			setD(cpu, rd, lo, hi)
		else
			setS(cpu, rd, if holds then getS(cpu, rn) else getS(cpu, rm))
		end
	elseif op == 102 then
		execFpCvt(cpu, rd, rn, aux, immLo)
	else
		error(string.format("FAIL_CLOSED_UOP_UNKNOWN_FP_OP: %d", op))
	end
end

-- ============================================================================
-- Family 4: ASIMD NEON128 (`128 .. 159`) — Delegated to Zero-Alloc `NeonFast`
-- ============================================================================

local function getLaneByte(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, idx: number, lane: number): number
	local w: number = if lane < 4 then q0[idx] elseif lane < 8 then q1[idx] elseif lane < 12 then q2[idx] else q3[idx]
	return extract(w, (lane % 4) * 8, 8)
end

local function getLaneHalf(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, idx: number, lane: number): number
	local w: number = if lane < 2 then q0[idx] elseif lane < 4 then q1[idx] elseif lane < 6 then q2[idx] else q3[idx]
	return extract(w, (lane % 2) * 16, 16)
end

local function getLaneWord(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, idx: number, lane: number): number
	if lane == 0 then
		return q0[idx]
	elseif lane == 1 then
		return q1[idx]
	elseif lane == 2 then
		return q2[idx]
	else
		return q3[idx]
	end
end

local function setLaneWord(q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes, idx: number, lane: number, val: number)
	local u: number = band(val, 0xFFFFFFFF)
	if lane == 0 then
		q0[idx] = u
	elseif lane == 1 then
		q1[idx] = u
	elseif lane == 2 then
		q2[idx] = u
	else
		q3[idx] = u
	end
end

local function execNeonLaneOp(
	cpu: CpuState,
	rd: number,
	rn: number,
	_rm: number,
	ra: number,
	aux: number,
	immLo: number,
	immHi: number
)
	local q0: Lanes = cpu.q0
	local q1: Lanes = cpu.q1
	local q2: Lanes = cpu.q2
	local q3: Lanes = cpu.q3
	local d: number = rd + 1
	local n: number = rn + 1
	if aux == 0 then
		-- MOV_16B
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		q0[d], q1[d], q2[d], q3[d] = a0, a1, a2, a3
	elseif aux == 1 then
		-- MOV_8B
		local a0, a1 = q0[n], q1[n]
		q0[d], q1[d], q2[d], q3[d] = a0, a1, 0, 0
	elseif aux == 2 then
		-- DUP_LANE (ra: 0=4s, 1=2s, 2=2d, 3=4h, 4=8h, 5=8b, 6=16b)
		if ra == 0 then
			NeonFast.dup4sLane(q0, q1, q2, q3, d, n, immLo)
		elseif ra == 1 then
			NeonFast.dup2sLane(q0, q1, q2, q3, d, n, immLo)
		elseif ra == 2 then
			NeonFast.dup2dLane(q0, q1, q2, q3, d, n, immLo)
		elseif ra == 3 then
			NeonFast.dup4hLane(q0, q1, q2, q3, d, n, immLo)
		elseif ra == 4 then
			NeonFast.dup8hLane(q0, q1, q2, q3, d, n, immLo)
		elseif ra == 5 then
			NeonFast.dup8bLane(q0, q1, q2, q3, d, n, immLo)
		else
			NeonFast.dup16bLane(q0, q1, q2, q3, d, n, immLo)
		end
	elseif aux == 3 then
		-- DUP_GPR
		if ra == 0 then
			NeonFast.dup4sU32(q0, q1, q2, q3, d, getW(cpu, rn))
		elseif ra == 1 then
			NeonFast.dup2sU32(q0, q1, q2, q3, d, getW(cpu, rn))
		elseif ra == 2 then
			local lo: number, hi: number = getX(cpu, rn)
			q0[d], q1[d], q2[d], q3[d] = lo, hi, lo, hi
		elseif ra == 3 then
			NeonFast.dup4hU16(q0, q1, q2, q3, d, getW(cpu, rn))
		elseif ra == 4 then
			NeonFast.dup8hU16(q0, q1, q2, q3, d, getW(cpu, rn))
		elseif ra == 5 then
			NeonFast.dup8bU8(q0, q1, q2, q3, d, getW(cpu, rn))
		else
			NeonFast.dup16bU8(q0, q1, q2, q3, d, getW(cpu, rn))
		end
	elseif aux == 4 then
		-- INS_LANE (ra: 0=B, 1=H, 2=S, 3=D; immLo=dstLane, immHi=srcLane)
		if ra == 0 then
			NeonFast.setLaneB(q0, q1, q2, q3, d, immLo, getLaneByte(q0, q1, q2, q3, n, immHi))
		elseif ra == 1 then
			NeonFast.setLaneH(q0, q1, q2, q3, d, immLo, getLaneHalf(q0, q1, q2, q3, n, immHi))
		elseif ra == 2 then
			setLaneWord(q0, q1, q2, q3, d, immLo, getLaneWord(q0, q1, q2, q3, n, immHi))
		else
			local lo: number = if immHi == 0 then q0[n] else q2[n]
			local hi: number = if immHi == 0 then q1[n] else q3[n]
			if immLo == 0 then
				q0[d], q1[d] = lo, hi
			else
				q2[d], q3[d] = lo, hi
			end
		end
	elseif aux == 5 then
		-- INS_GPR (ra: 0=B, 1=H, 2=S, 3=D; immLo=dstLane)
		if ra == 0 then
			NeonFast.setLaneB(q0, q1, q2, q3, d, immLo, getW(cpu, rn))
		elseif ra == 1 then
			NeonFast.setLaneH(q0, q1, q2, q3, d, immLo, getW(cpu, rn))
		elseif ra == 2 then
			setLaneWord(q0, q1, q2, q3, d, immLo, getW(cpu, rn))
		else
			local lo: number, hi: number = getX(cpu, rn)
			if immLo == 0 then
				q0[d], q1[d] = lo, hi
			else
				q2[d], q3[d] = lo, hi
			end
		end
	elseif aux == 6 then
		-- UMOV (ra: 0=B, 1=H, 2=S, 3=D)
		if ra == 0 then
			setW(cpu, rd, getLaneByte(q0, q1, q2, q3, n, immLo))
		elseif ra == 1 then
			setW(cpu, rd, getLaneHalf(q0, q1, q2, q3, n, immLo))
		elseif ra == 2 then
			setW(cpu, rd, getLaneWord(q0, q1, q2, q3, n, immLo))
		else
			if immLo == 0 then
				setX(cpu, rd, q0[n], q1[n])
			else
				setX(cpu, rd, q2[n], q3[n])
			end
		end
	elseif aux == 7 then
		-- SMOV (ra: 0=B32, 1=H32, 2=B64, 3=H64, 4=S64)
		if ra == 0 then
			setW(cpu, rd, band(Int64.sext8(getLaneByte(q0, q1, q2, q3, n, immLo)), 0xFFFFFFFF))
		elseif ra == 1 then
			setW(cpu, rd, band(Int64.sext16(getLaneHalf(q0, q1, q2, q3, n, immLo)), 0xFFFFFFFF))
		elseif ra == 2 then
			local s8: number = Int64.sext8(getLaneByte(q0, q1, q2, q3, n, immLo))
			setX(cpu, rd, band(s8, 0xFFFFFFFF), if s8 < 0 then 0xFFFFFFFF else 0)
		elseif ra == 3 then
			local s16: number = Int64.sext16(getLaneHalf(q0, q1, q2, q3, n, immLo))
			setX(cpu, rd, band(s16, 0xFFFFFFFF), if s16 < 0 then 0xFFFFFFFF else 0)
		else
			local w: number = getLaneWord(q0, q1, q2, q3, n, immLo)
			setX(cpu, rd, w, if btest(w, 0x80000000) then 0xFFFFFFFF else 0)
		end
	elseif aux == 8 then
		-- DUP_SCALAR (ra: 0=B, 1=H, 2=S, 3=D)
		if ra == 0 then
			AArch64Cpu.setB(cpu, rd, getLaneByte(q0, q1, q2, q3, n, immLo))
		elseif ra == 1 then
			AArch64Cpu.setH(cpu, rd, getLaneHalf(q0, q1, q2, q3, n, immLo))
		elseif ra == 2 then
			setS(cpu, rd, getLaneWord(q0, q1, q2, q3, n, immLo))
		else
			if immLo == 0 then
				setD(cpu, rd, q0[n], q1[n])
			else
				setD(cpu, rd, q2[n], q3[n])
			end
		end
	else
		error(string.format("FAIL_CLOSED_UOP_NEON_LANE_SUBOP: %d", aux))
	end
end

type Neon2Fn = (Lanes, Lanes, Lanes, Lanes, number, number) -> ()
type Neon3Fn = (Lanes, Lanes, Lanes, Lanes, number, number, number) -> ()
type Neon4Fn = (Lanes, Lanes, Lanes, Lanes, number, number, number, number) -> ()

local NEON_FP_3: { [number]: Neon3Fn } = {
	[0] = NeonFast.fadd4s, [1] = NeonFast.fsub4s, [2] = NeonFast.fmul4s, [3] = NeonFast.fdiv4s,
	[4] = NeonFast.fadd2s, [5] = NeonFast.fsub2s, [6] = NeonFast.fmul2s, [7] = NeonFast.fdiv2s,
	[8] = NeonFast.fmla4s, [9] = NeonFast.fmls4s, [10] = NeonFast.fmla2s, [11] = NeonFast.fmls2s,
	[24] = NeonFast.fabd4s, [25] = NeonFast.fabd2s,
	[26] = NeonFast.fmin4s, [27] = NeonFast.fmax4s, [28] = NeonFast.fmin2s, [29] = NeonFast.fmax2s,
	[30] = NeonFast.fminnm4s, [31] = NeonFast.fmaxnm4s, [32] = NeonFast.fminnm2s, [33] = NeonFast.fmaxnm2s,
	[36] = NeonFast.frecps4s, [37] = NeonFast.frecps2s, [40] = NeonFast.frsqrts4s, [41] = NeonFast.frsqrts2s,
	[42] = NeonFast.fcmeq4s, [43] = NeonFast.fcmge4s, [44] = NeonFast.fcmgt4s,
	[45] = NeonFast.fcmgt2s, [46] = NeonFast.fcmeq2s, [47] = NeonFast.fcmge2s,
	[53] = NeonFast.faddp4s, [54] = NeonFast.faddp2s,
	[74] = NeonFast.fadd2d, [75] = NeonFast.fsub2d, [76] = NeonFast.fmul2d, [77] = NeonFast.fdiv2d,
	[81] = NeonFast.fmla2d, [82] = NeonFast.fmls2d, [86] = NeonFast.fcmgt2d,
	[89] = NeonFast.fminnm2d, [90] = NeonFast.fmaxnm2d,
}

local NEON_FP_2: { [number]: Neon2Fn } = {
	[18] = NeonFast.fneg4s, [19] = NeonFast.fneg2s, [20] = NeonFast.fabs4s, [21] = NeonFast.fabs2s,
	[22] = NeonFast.fsqrt4s, [23] = NeonFast.fsqrt2s,
	[34] = NeonFast.frecpe4s, [35] = NeonFast.frecpe2s, [38] = NeonFast.frsqrte4s, [39] = NeonFast.frsqrte2s,
	[48] = NeonFast.fcmgtZero4s, [49] = NeonFast.fcmgtZero2s, [50] = NeonFast.fcmgeZero4s,
	[51] = NeonFast.fcmltZero4s, [52] = NeonFast.fcmltZero2s,
	[55] = NeonFast.fcvtzs4s, [56] = NeonFast.fcvtzs2s, [57] = NeonFast.fcvtzu4s, [58] = NeonFast.fcvtzu2s,
	[59] = NeonFast.scvtf4s, [60] = NeonFast.scvtf2s, [61] = NeonFast.ucvtf4s, [62] = NeonFast.ucvtf2s,
	[63] = NeonFast.fcvtl2d_2s,
	[64] = NeonFast.frinta4s, [65] = NeonFast.frintm4s, [66] = NeonFast.frintn4s, [67] = NeonFast.frintp4s, [68] = NeonFast.frintz4s,
	[69] = NeonFast.frinta2s, [70] = NeonFast.frintm2s, [71] = NeonFast.frintn2s, [72] = NeonFast.frintp2s, [73] = NeonFast.frintz2s,
	[78] = NeonFast.fneg2d, [79] = NeonFast.fabs2d, [80] = NeonFast.fsqrt2d,
	[87] = NeonFast.fcmgtZero2d, [88] = NeonFast.fcmltZero2d,
}

local NEON_FP_4: { [number]: Neon4Fn } = {
	[12] = NeonFast.fmul4sLane, [13] = NeonFast.fmul2sLane,
	[14] = NeonFast.fmla4sLane, [15] = NeonFast.fmls4sLane,
	[16] = NeonFast.fmla2sLane, [17] = NeonFast.fmls2sLane,
	[83] = NeonFast.fmul2dLane, [84] = NeonFast.fmla2dLane, [85] = NeonFast.fmls2dLane,
}

local function fcmp64Mask(alo: number, ahi: number, blo: number, bhi: number, mode: number): number
	-- mode: 0=eq, 1=ge, 2=le, 3=gt
	if Float754.isNaNF64Bits(alo, ahi) or Float754.isNaNF64Bits(blo, bhi) then
		return 0
	end
	local a: number = Float754.f64FromBits(alo, ahi)
	local b: number = Float754.f64FromBits(blo, bhi)
	local ok: boolean
	if mode == 0 then
		ok = a == b
	elseif mode == 1 then
		ok = a >= b
	elseif mode == 2 then
		ok = a <= b
	else
		ok = a > b
	end
	return if ok then 0xFFFFFFFF else 0
end

local function execNeonFpExt(cpu: CpuState, rd: number, rn: number, rm: number, ra: number, aux: number, immLo: number)
	local q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes = cpu.q0, cpu.q1, cpu.q2, cpu.q3
	local d: number, n: number, m: number = rd + 1, rn + 1, rm + 1
	if aux == 93 then
		local lane: number = getLaneWord(q0, q1, q2, q3, m, ra)
		setS(cpu, rd, Float754.aarch64FmaddF32(getS(cpu, rn), lane, getS(cpu, rd)))
	elseif aux == 94 then
		local lane: number = getLaneWord(q0, q1, q2, q3, m, ra)
		setS(cpu, rd, Float754.aarch64FmlsF32(getS(cpu, rd), getS(cpu, rn), lane))
	elseif aux == 95 or aux == 96 then
		local nlo: number, nhi: number = getD(cpu, rn)
		local alo: number, ahi: number = getD(cpu, rd)
		local mlo: number, mhi: number
		if ra == 0 then
			mlo, mhi = q0[m], q1[m]
		else
			mlo, mhi = q2[m], q3[m]
		end
		local rlo: number, rhi: number
		if aux == 95 then
			rlo, rhi = Float754.aarch64FmaddF64(nlo, nhi, mlo, mhi, alo, ahi)
		else
			rlo, rhi = Float754.aarch64FmsubF64(nlo, nhi, mlo, mhi, alo, ahi)
		end
		setD(cpu, rd, rlo, rhi)
	elseif aux == 97 then
		local a0: number, a1: number = q0[n], q1[n]
		q0[d] = if Float754.aarch64FcmpGeF32(a0, 0) then 0xFFFFFFFF else 0
		q1[d] = if Float754.aarch64FcmpGeF32(a1, 0) then 0xFFFFFFFF else 0
		q2[d], q3[d] = 0, 0
	elseif aux == 98 then
		local m0: number = fcmp64Mask(q0[n], q1[n], 0, 0, 1)
		local m1: number = fcmp64Mask(q2[n], q3[n], 0, 0, 1)
		q0[d], q1[d], q2[d], q3[d] = m0, m0, m1, m1
	elseif aux == 99 then
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		q0[d] = if Float754.aarch64FcmpEqF32(a0, 0) then 0xFFFFFFFF else 0
		q1[d] = if Float754.aarch64FcmpEqF32(a1, 0) then 0xFFFFFFFF else 0
		q2[d] = if Float754.aarch64FcmpEqF32(a2, 0) then 0xFFFFFFFF else 0
		q3[d] = if Float754.aarch64FcmpEqF32(a3, 0) then 0xFFFFFFFF else 0
	elseif aux == 100 then
		local a0, a1 = q0[n], q1[n]
		q0[d] = if Float754.aarch64FcmpEqF32(a0, 0) then 0xFFFFFFFF else 0
		q1[d] = if Float754.aarch64FcmpEqF32(a1, 0) then 0xFFFFFFFF else 0
		q2[d], q3[d] = 0, 0
	elseif aux == 101 then
		local m0: number = fcmp64Mask(q0[n], q1[n], 0, 0, 0)
		local m1: number = fcmp64Mask(q2[n], q3[n], 0, 0, 0)
		q0[d], q1[d], q2[d], q3[d] = m0, m0, m1, m1
	elseif aux == 102 then
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		q0[d] = if Float754.aarch64FcmpGeF32(0, a0) then 0xFFFFFFFF else 0
		q1[d] = if Float754.aarch64FcmpGeF32(0, a1) then 0xFFFFFFFF else 0
		q2[d] = if Float754.aarch64FcmpGeF32(0, a2) then 0xFFFFFFFF else 0
		q3[d] = if Float754.aarch64FcmpGeF32(0, a3) then 0xFFFFFFFF else 0
	elseif aux == 103 then
		local a0, a1 = q0[n], q1[n]
		q0[d] = if Float754.aarch64FcmpGeF32(0, a0) then 0xFFFFFFFF else 0
		q1[d] = if Float754.aarch64FcmpGeF32(0, a1) then 0xFFFFFFFF else 0
		q2[d], q3[d] = 0, 0
	elseif aux == 104 then
		local m0: number = fcmp64Mask(q0[n], q1[n], 0, 0, 2)
		local m1: number = fcmp64Mask(q2[n], q3[n], 0, 0, 2)
		q0[d], q1[d], q2[d], q3[d] = m0, m0, m1, m1
	elseif aux == 105 then
		local s0: number = Float754.fcvtF64ToF32Bits(q0[n], q1[n])
		local s1: number = Float754.fcvtF64ToF32Bits(q2[n], q3[n])
		q0[d], q1[d], q2[d], q3[d] = s0, s1, 0, 0
	elseif aux == 106 then
		local s0: number = Float754.fcvtF64ToF32Bits(q0[n], q1[n])
		local s1: number = Float754.fcvtF64ToF32Bits(q2[n], q3[n])
		q2[d], q3[d] = s0, s1
	elseif aux == 107 or aux == 108 then
		local h0: number = Float754.f32ToF16Bits(q0[n])
		local h1: number = Float754.f32ToF16Bits(q1[n])
		local h2: number = Float754.f32ToF16Bits(q2[n])
		local h3: number = Float754.f32ToF16Bits(q3[n])
		local w0: number = bor(h0, lshift(h1, 16))
		local w1: number = bor(h2, lshift(h3, 16))
		if aux == 107 then
			q0[d], q1[d], q2[d], q3[d] = w0, w1, 0, 0
		else
			q2[d], q3[d] = w0, w1
		end
	elseif aux == 109 or aux == 110 then
		local w0: number = if aux == 109 then q0[n] else q2[n]
		local w1: number = if aux == 109 then q1[n] else q3[n]
		q0[d] = Float754.f16ToF32Bits(band(w0, 0xFFFF))
		q1[d] = Float754.f16ToF32Bits(rshift(w0, 16))
		q2[d] = Float754.f16ToF32Bits(band(w1, 0xFFFF))
		q3[d] = Float754.f16ToF32Bits(rshift(w1, 16))
	elseif aux == 111 then
		local s2: number, s3: number = q2[n], q3[n]
		local l0: number, h0: number = Float754.fcvtF32ToF64Bits(s2)
		local l1: number, h1: number = Float754.fcvtF32ToF64Bits(s3)
		q0[d], q1[d], q2[d], q3[d] = l0, h0, l1, h1
	elseif aux == 112 or aux == 113 or aux == 114 or aux == 115 then
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		local l0: number, h0: number
		local l1: number, h1: number
		if aux == 112 then
			l0, h0 = Float754.scvtfF64FromI64Bits(a0, a1)
			l1, h1 = Float754.scvtfF64FromI64Bits(a2, a3)
		elseif aux == 113 then
			l0, h0 = Float754.ucvtfF64FromU64Bits(a0, a1)
			l1, h1 = Float754.ucvtfF64FromU64Bits(a2, a3)
		elseif aux == 114 then
			l0, h0 = Float754.fcvtzsI64FromF64Bits(a0, a1)
			l1, h1 = Float754.fcvtzsI64FromF64Bits(a2, a3)
		else
			l0, h0 = Float754.fcvtzuU64FromF64Bits(a0, a1)
			l1, h1 = Float754.fcvtzuU64FromF64Bits(a2, a3)
		end
		q0[d], q1[d], q2[d], q3[d] = l0, h0, l1, h1
	elseif aux >= 116 and aux <= 123 then
		local fn: (number, number) -> number = if aux <= 117
			then Float754.fcvtzsI32FromF32FixedBits
			elseif aux <= 119 then Float754.fcvtzuU32FromF32FixedBits
			elseif aux <= 121 then Float754.scvtfF32FromI32FixedBits
			else Float754.ucvtfF32FromU32FixedBits
		local is4: boolean = (aux % 2) == 1
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		q0[d] = fn(a0, immLo)
		q1[d] = fn(a1, immLo)
		if is4 then
			q2[d] = fn(a2, immLo)
			q3[d] = fn(a3, immLo)
		else
			q2[d], q3[d] = 0, 0
		end
	elseif aux >= 124 and aux <= 129 then
		local isGe: boolean = aux >= 127
		local sub: number = (aux - 124) % 3
		if sub == 2 then
			local m0: number = fcmp64Mask(q0[n], band(q1[n], 0x7FFFFFFF), q0[m], band(q1[m], 0x7FFFFFFF), if isGe then 1 else 3)
			local m1: number = fcmp64Mask(q2[n], band(q3[n], 0x7FFFFFFF), q2[m], band(q3[m], 0x7FFFFFFF), if isGe then 1 else 3)
			q0[d], q1[d], q2[d], q3[d] = m0, m0, m1, m1
		else
			local cmpFn: (number, number) -> boolean = if isGe then Float754.aarch64FcmpGeF32 else Float754.aarch64FcmpGtF32
			local a0, a1, a2, a3 = band(q0[n], 0x7FFFFFFF), band(q1[n], 0x7FFFFFFF), band(q2[n], 0x7FFFFFFF), band(q3[n], 0x7FFFFFFF)
			local b0, b1, b2, b3 = band(q0[m], 0x7FFFFFFF), band(q1[m], 0x7FFFFFFF), band(q2[m], 0x7FFFFFFF), band(q3[m], 0x7FFFFFFF)
			q0[d] = if cmpFn(a0, b0) then 0xFFFFFFFF else 0
			q1[d] = if cmpFn(a1, b1) then 0xFFFFFFFF else 0
			if sub == 1 then
				q2[d] = if cmpFn(a2, b2) then 0xFFFFFFFF else 0
				q3[d] = if cmpFn(a3, b3) then 0xFFFFFFFF else 0
			else
				q2[d], q3[d] = 0, 0
			end
		end
	elseif aux == 130 or aux == 131 then
		local mode: number = if aux == 130 then 1 else 0
		local m0: number = fcmp64Mask(q0[n], q1[n], q0[m], q1[m], mode)
		local m1: number = fcmp64Mask(q2[n], q3[n], q2[m], q3[m], mode)
		q0[d], q1[d], q2[d], q3[d] = m0, m0, m1, m1
	else
		error(string.format("FAIL_CLOSED_UOP_NEON_FP_SUBOP: %d", aux))
	end
end

local function execNeonFpOp(cpu: CpuState, rd: number, rn: number, rm: number, ra: number, aux: number, immLo: number)
	local q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes = cpu.q0, cpu.q1, cpu.q2, cpu.q3
	local d: number, n: number, m: number = rd + 1, rn + 1, rm + 1
	local f3 = NEON_FP_3[aux]
	if f3 ~= nil then
		f3(q0, q1, q2, q3, d, n, m)
		return
	end
	local f2 = NEON_FP_2[aux]
	if f2 ~= nil then
		f2(q0, q1, q2, q3, d, n)
		return
	end
	local f4 = NEON_FP_4[aux]
	if f4 ~= nil then
		f4(q0, q1, q2, q3, d, n, m, ra)
		return
	end
	if aux == 91 then
		setS(cpu, rd, Float754.addF32Bits(q0[n], q1[n]))
	elseif aux == 92 then
		local rlo: number, rhi: number = Float754.addF64Bits(q0[n], q1[n], q2[n], q3[n])
		setD(cpu, rd, rlo, rhi)
	else
		execNeonFpExt(cpu, rd, rn, rm, ra, aux, immLo)
	end
end

local NEON_INT_3: { [number]: Neon3Fn } = {
	[0] = NeonFast.and16b, [1] = NeonFast.and8b, [2] = NeonFast.orr16b, [3] = NeonFast.orr8b,
	[4] = NeonFast.eor16b, [5] = NeonFast.eor8b, [6] = NeonFast.bic16b, [7] = NeonFast.bic8b,
	[8] = NeonFast.orn16b, [9] = NeonFast.orn8b, [12] = NeonFast.bit16b, [13] = NeonFast.bit8b,
	[14] = NeonFast.bif16b, [15] = NeonFast.bif8b, [16] = NeonFast.bsl16b, [17] = NeonFast.bsl8b,
	[22] = NeonFast.add8b, [23] = NeonFast.add16b, [24] = NeonFast.add4h, [25] = NeonFast.add8h,
	[26] = NeonFast.add2s, [27] = NeonFast.add4s, [28] = NeonFast.add2d,
	[29] = NeonFast.sub8b, [30] = NeonFast.sub16b, [31] = NeonFast.sub4h, [32] = NeonFast.sub8h,
	[33] = NeonFast.sub2s, [34] = NeonFast.sub4s, [35] = NeonFast.sub2d,
	[36] = NeonFast.mul8b, [37] = NeonFast.mul16b, [38] = NeonFast.mul4h, [39] = NeonFast.mul8h,
	[40] = NeonFast.mul2s, [41] = NeonFast.mul4s,
	[42] = NeonFast.mla8b, [43] = NeonFast.mla16b, [44] = NeonFast.mla4h, [45] = NeonFast.mla8h,
	[46] = NeonFast.mla2s, [47] = NeonFast.mla4s,
	[62] = NeonFast.smax2s, [63] = NeonFast.smax4s, [64] = NeonFast.smin2s, [65] = NeonFast.smin4s,
	[66] = NeonFast.umax2s, [67] = NeonFast.umax4s, [68] = NeonFast.umin2s, [69] = NeonFast.umin4s,
	[72] = NeonFast.smax8b, [73] = NeonFast.smax16b, [74] = NeonFast.smin8b, [75] = NeonFast.smin16b,
	[76] = NeonFast.umax8b, [77] = NeonFast.umax16b, [78] = NeonFast.umin8b, [79] = NeonFast.umin16b,
	[80] = NeonFast.smax4h, [81] = NeonFast.smax8h, [82] = NeonFast.smin4h, [83] = NeonFast.smin8h,
	[84] = NeonFast.umax4h, [85] = NeonFast.umax8h, [86] = NeonFast.umin4h, [87] = NeonFast.umin8h,
}

local NEON_INT_2: { [number]: Neon2Fn } = {
	[10] = NeonFast.not16b, [11] = NeonFast.not8b,
	[48] = NeonFast.neg8b, [49] = NeonFast.neg16b, [50] = NeonFast.neg4h, [51] = NeonFast.neg8h,
	[52] = NeonFast.neg2s, [53] = NeonFast.neg4s, [54] = NeonFast.neg2d,
	[55] = NeonFast.abs8b, [56] = NeonFast.abs16b, [57] = NeonFast.abs4h, [58] = NeonFast.abs8h,
	[59] = NeonFast.abs2s, [60] = NeonFast.abs4s, [61] = NeonFast.abs2d,
}

local NEON_INT_IMM: { [number]: Neon3Fn } = {
	[18] = NeonFast.bic2sImm, [19] = NeonFast.bic4sImm,
	[20] = NeonFast.orr2sImm, [21] = NeonFast.orr4sImm,
}

local function execNeonIntV12(cpu: CpuState, rd: number, rn: number, rm: number, ra: number, aux: number)
	local q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes = cpu.q0, cpu.q1, cpu.q2, cpu.q3
	local d: number, n: number, m: number = rd + 1, rn + 1, rm + 1
	local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
	local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]

	if aux >= 169 and aux <= 182 then
		-- UQSUB (169..175) & SQSUB (176..182): .8b, .16b, .4h, .8h, .2s, .4s, .2d
		local isSigned: boolean = aux >= 176
		local sub: number = if isSigned then (aux - 176) else (aux - 169)
		if sub == 6 then
			local function sub64Sat(alo: number, ahi: number, blo: number, bhi: number): (number, number)
				if not isSigned then
					if ahi < bhi or (ahi == bhi and alo < blo) then
						return 0, 0
					end
					return Int64.sub64(alo, ahi, blo, bhi)
				else
					local rlo: number, rhi: number = Int64.sub64(alo, ahi, blo, bhi)
					local ov: boolean = btest(band(bxor(ahi, bhi), bxor(ahi, rhi)), 0x80000000)
					if ov then
						if btest(ahi, 0x80000000) then
							return 0, 0x80000000
						else
							return 0xFFFFFFFF, 0x7FFFFFFF
						end
					end
					return rlo, rhi
				end
			end
			local l0: number, h0: number = sub64Sat(a0, a1, b0, b1)
			local l1: number, h1: number = sub64Sat(a2, a3, b2, b3)
			q0[d], q1[d], q2[d], q3[d] = l0, h0, l1, h1
		else
			local is128: boolean = (sub % 2) == 1
			local es: number = sub // 2
			local function qsubWord(wa: number, wb: number): number
				if es == 2 then
					if not isSigned then
						return if wa >= wb then (wa - wb) else 0
					else
						local diff: number = Int64.sext32(wa) - Int64.sext32(wb)
						if diff < -2147483648 then return 0x80000000 end
						if diff > 2147483647 then return 0x7FFFFFFF end
						return diff % TWO32
					end
				elseif es == 1 then
					local outW: number = 0
					for hi = 0, 1 do
						local la: number = extract(wa, hi * 16, 16)
						local lb: number = extract(wb, hi * 16, 16)
						local r: number
						if not isSigned then
							r = if la >= lb then (la - lb) else 0
						else
							local diff: number = Int64.sext16(la) - Int64.sext16(lb)
							if diff < -32768 then diff = -32768 elseif diff > 32767 then diff = 32767 end
							r = band(diff, 0xFFFF)
						end
						outW = bor(outW, lshift(r, hi * 16))
					end
					return outW
				else
					local outW: number = 0
					for bi = 0, 3 do
						local la: number = extract(wa, bi * 8, 8)
						local lb: number = extract(wb, bi * 8, 8)
						local r: number
						if not isSigned then
							r = if la >= lb then (la - lb) else 0
						else
							local diff: number = Int64.sext8(la) - Int64.sext8(lb)
							if diff < -128 then diff = -128 elseif diff > 127 then diff = 127 end
							r = band(diff, 0xFF)
						end
						outW = bor(outW, lshift(r, bi * 8))
					end
					return outW
				end
			end
			q0[d] = qsubWord(a0, b0)
			q1[d] = qsubWord(a1, b1)
			if is128 then
				q2[d] = qsubWord(a2, b2)
				q3[d] = qsubWord(a3, b3)
			else
				q2[d], q3[d] = 0, 0
			end
		end
	elseif aux >= 183 and aux <= 190 then
		-- Scalar UQSUB (183..186: b,h,s,d) & SQSUB (187..190: b,h,s,d)
		local isSigned: boolean = aux >= 187
		local es: number = (aux - 183) % 4
		if es == 3 then
			if not isSigned then
				if a1 < b1 or (a1 == b1 and a0 < b0) then
					setD(cpu, rd, 0, 0)
				else
					local rlo: number, rhi: number = Int64.sub64(a0, a1, b0, b1)
					setD(cpu, rd, rlo, rhi)
				end
			else
				local rlo: number, rhi: number = Int64.sub64(a0, a1, b0, b1)
				local ov: boolean = btest(band(bxor(a1, b1), bxor(a1, rhi)), 0x80000000)
				if ov then
					if btest(a1, 0x80000000) then setD(cpu, rd, 0, 0x80000000) else setD(cpu, rd, 0xFFFFFFFF, 0x7FFFFFFF) end
				else
					setD(cpu, rd, rlo, rhi)
				end
			end
		elseif es == 2 then
			local r: number
			if not isSigned then
				r = if a0 >= b0 then (a0 - b0) else 0
			else
				local diff: number = Int64.sext32(a0) - Int64.sext32(b0)
				if diff < -2147483648 then r = 0x80000000 elseif diff > 2147483647 then r = 0x7FFFFFFF else r = diff % TWO32 end
			end
			setS(cpu, rd, r)
		elseif es == 1 then
			local la: number, lb: number = band(a0, 0xFFFF), band(b0, 0xFFFF)
			local r: number
			if not isSigned then
				r = if la >= lb then (la - lb) else 0
			else
				local diff: number = Int64.sext16(la) - Int64.sext16(lb)
				if diff < -32768 then diff = -32768 elseif diff > 32767 then diff = 32767 end
				r = band(diff, 0xFFFF)
			end
			AArch64Cpu.setH(cpu, rd, r)
		else
			local la: number, lb: number = band(a0, 0xFF), band(b0, 0xFF)
			local r: number
			if not isSigned then
				r = if la >= lb then (la - lb) else 0
			else
				local diff: number = Int64.sext8(la) - Int64.sext8(lb)
				if diff < -128 then diff = -128 elseif diff > 127 then diff = 127 end
				r = band(diff, 0xFF)
			end
			AArch64Cpu.setB(cpu, rd, r)
		end
	elseif aux >= 191 and aux <= 194 then
		-- Indexed vector MUL: 191=.4h, 192=.8h, 193=.2s, 194=.4s (ra = lane index)
		local is128: boolean = (aux == 192) or (aux == 194)
		if aux <= 192 then
			local mw: number = if ra < 2 then b0 elseif ra < 4 then b1 elseif ra < 6 then b2 else b3
			local elem: number = extract(mw, (ra % 2) * 16, 16)
			local function mulHWord(w: number): number
				local p0: number = band(band(w, 0xFFFF) * elem, 0xFFFF)
				local p1: number = band(rshift(w, 16) * elem, 0xFFFF)
				return bor(p0, lshift(p1, 16))
			end
			q0[d] = mulHWord(a0)
			q1[d] = mulHWord(a1)
			if is128 then
				q2[d] = mulHWord(a2)
				q3[d] = mulHWord(a3)
			else
				q2[d], q3[d] = 0, 0
			end
		else
			local elem: number = if ra == 0 then b0 elseif ra == 1 then b1 elseif ra == 2 then b2 else b3
			q0[d] = Int64.mul32(a0, elem)
			q1[d] = Int64.mul32(a1, elem)
			if is128 then
				q2[d] = Int64.mul32(a2, elem)
				q3[d] = Int64.mul32(a3, elem)
			else
				q2[d], q3[d] = 0, 0
			end
		end
	elseif aux >= 195 and aux <= 200 then
		-- Integer vector MLS: .8b, .16b, .4h, .8h, .2s, .4s (vd -= vn * vm)
		local sub: number = aux - 195
		local is128: boolean = (sub % 2) == 1
		local es: number = sub // 2
		local d0, d1, d2, d3 = q0[d], q1[d], q2[d], q3[d]
		local function mlsWord(wd: number, wa: number, wb: number): number
			if es == 2 then
				return (wd - Int64.mul32(wa, wb)) % TWO32
			elseif es == 1 then
				local r0: number = (band(wd, 0xFFFF) - band(wa, 0xFFFF) * band(wb, 0xFFFF)) % 65536
				local r1: number = (rshift(wd, 16) - rshift(wa, 16) * rshift(wb, 16)) % 65536
				return bor(r0, lshift(r1, 16))
			else
				local outW: number = 0
				for bi = 0, 3 do
					local sh: number = bi * 8
					local r: number = (extract(wd, sh, 8) - extract(wa, sh, 8) * extract(wb, sh, 8)) % 256
					outW = bor(outW, lshift(r, sh))
				end
				return outW
			end
		end
		q0[d] = mlsWord(d0, a0, b0)
		q1[d] = mlsWord(d1, a1, b1)
		if is128 then
			q2[d] = mlsWord(d2, a2, b2)
			q3[d] = mlsWord(d3, a3, b3)
		else
			q2[d], q3[d] = 0, 0
		end
	elseif aux >= 201 and aux <= 224 then
		-- UHADD (201..206), SHADD (207..212), URHADD (213..218), SRHADD (219..224)
		local grp: number = (aux - 201) // 6
		local isSigned: boolean = (grp % 2) == 1
		local rnd: number = if grp >= 2 then 1 else 0
		local sub: number = (aux - 201) % 6
		local is128: boolean = (sub % 2) == 1
		local es: number = sub // 2
		local function haddWord(wa: number, wb: number): number
			if es == 2 then
				if not isSigned then
					return math.floor((wa + wb + rnd) * 0.5) % TWO32
				else
					return math.floor((Int64.sext32(wa) + Int64.sext32(wb) + rnd) * 0.5) % TWO32
				end
			elseif es == 1 then
				local outW: number = 0
				for hi = 0, 1 do
					local la: number = extract(wa, hi * 16, 16)
					local lb: number = extract(wb, hi * 16, 16)
					if isSigned then
						la, lb = Int64.sext16(la), Int64.sext16(lb)
					end
					local r: number = band(math.floor((la + lb + rnd) * 0.5), 0xFFFF)
					outW = bor(outW, lshift(r, hi * 16))
				end
				return outW
			else
				local outW: number = 0
				for bi = 0, 3 do
					local la: number = extract(wa, bi * 8, 8)
					local lb: number = extract(wb, bi * 8, 8)
					if isSigned then
						la, lb = Int64.sext8(la), Int64.sext8(lb)
					end
					local r: number = band(math.floor((la + lb + rnd) * 0.5), 0xFF)
					outW = bor(outW, lshift(r, bi * 8))
				end
				return outW
			end
		end
		q0[d] = haddWord(a0, b0)
		q1[d] = haddWord(a1, b1)
		if is128 then
			q2[d] = haddWord(a2, b2)
			q3[d] = haddWord(a3, b3)
		else
			q2[d], q3[d] = 0, 0
		end
	elseif aux >= 225 and aux <= 236 then
		-- SMLSL/SMLSL2 (225..230) & UMLSL/UMLSL2 (231..236): vd -= widen(vn) * widen(vm)
		local isUnsigned: boolean = aux >= 231
		local k: number = (aux - 225) % 6
		local isHi: boolean = k >= 3
		local wMode: number = k % 3 -- 0=.8h<-b, 1=.4s<-h, 2=.2d<-s
		local n0: number = if isHi then a2 else a0
		local n1: number = if isHi then a3 else a1
		local m0: number = if isHi then b2 else b0
		local m1: number = if isHi then b3 else b1
		local d0, d1, d2, d3 = q0[d], q1[d], q2[d], q3[d]
		if wMode == 0 then
			local o0, o1, o2, o3 = 0, 0, 0, 0
			for i = 0, 7 do
				local nw: number = if i < 4 then n0 else n1
				local mw: number = if i < 4 then m0 else m1
				local la: number = extract(nw, (i % 4) * 8, 8)
				local lb: number = extract(mw, (i % 4) * 8, 8)
				if not isUnsigned then
					la, lb = Int64.sext8(la), Int64.sext8(lb)
				end
				local cw: number = if i < 2 then d0 elseif i < 4 then d1 elseif i < 6 then d2 else d3
				local curH: number = extract(cw, (i % 2) * 16, 16)
				local h: number = (curH - la * lb) % 65536
				if i == 0 then o0 = bor(o0, h)
				elseif i == 1 then o0 = bor(o0, lshift(h, 16))
				elseif i == 2 then o1 = bor(o1, h)
				elseif i == 3 then o1 = bor(o1, lshift(h, 16))
				elseif i == 4 then o2 = bor(o2, h)
				elseif i == 5 then o2 = bor(o2, lshift(h, 16))
				elseif i == 6 then o3 = bor(o3, h)
				else o3 = bor(o3, lshift(h, 16)) end
			end
			q0[d], q1[d], q2[d], q3[d] = o0, o1, o2, o3
		elseif wMode == 1 then
			local na0, na1, na2, na3 = band(n0, 0xFFFF), rshift(n0, 16), band(n1, 0xFFFF), rshift(n1, 16)
			local mb0, mb1, mb2, mb3 = band(m0, 0xFFFF), rshift(m0, 16), band(m1, 0xFFFF), rshift(m1, 16)
			if not isUnsigned then
				na0, na1, na2, na3 = Int64.sext16(na0), Int64.sext16(na1), Int64.sext16(na2), Int64.sext16(na3)
				mb0, mb1, mb2, mb3 = Int64.sext16(mb0), Int64.sext16(mb1), Int64.sext16(mb2), Int64.sext16(mb3)
			end
			q0[d] = (d0 - na0 * mb0) % TWO32
			q1[d] = (d1 - na1 * mb1) % TWO32
			q2[d] = (d2 - na2 * mb2) % TWO32
			q3[d] = (d3 - na3 * mb3) % TWO32
		else
			local p0lo: number, p0hi: number
			local p1lo: number, p1hi: number
			if isUnsigned then
				p0lo, p0hi = Int64.umull32(n0, m0)
				p1lo, p1hi = Int64.umull32(n1, m1)
			else
				p0lo, p0hi = AArch64Cpu.smull32(n0, m0)
				p1lo, p1hi = AArch64Cpu.smull32(n1, m1)
			end
			local r0lo: number, r0hi: number = Int64.sub64(d0, d1, p0lo, p0hi)
			local r1lo: number, r1hi: number = Int64.sub64(d2, d3, p1lo, p1hi)
			q0[d], q1[d], q2[d], q3[d] = r0lo, r0hi, r1lo, r1hi
		end
	else
		error(string.format("FAIL_CLOSED_UOP_NEON_INT_SUBOP: %d", aux))
	end
end

local function execNeonIntExt(cpu: CpuState, rd: number, rn: number, rm: number, ra: number, aux: number)
	local q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes = cpu.q0, cpu.q1, cpu.q2, cpu.q3
	local d: number, n: number, m: number = rd + 1, rn + 1, rm + 1
	if aux >= 89 and aux <= 100 then
		-- SADDW/SADDW2 (89..94) & UADDW/UADDW2 (95..100): wide(n) + ext(m[lo/hi])
		local isUnsigned: boolean = aux >= 95
		local k: number = (aux - 89) % 6
		local isHi: boolean = k >= 3
		local wMode: number = k % 3 -- 0=.8h<-b, 1=.4s<-h, 2=.2d<-s
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		local b0: number = if isHi then q2[m] else q0[m]
		local b1: number = if isHi then q3[m] else q1[m]
		if wMode == 0 then
			local o0, o1, o2, o3 = 0, 0, 0, 0
			for i = 0, 7 do
				local srcWord: number = if i < 4 then b0 else b1
				local rawB: number = extract(srcWord, (i % 4) * 8, 8)
				local extV: number = if isUnsigned then rawB else Int64.sext8(rawB)
				local dstW: number = if i < 2 then a0 elseif i < 4 then a1 elseif i < 6 then a2 else a3
				local curH: number = extract(dstW, (i % 2) * 16, 16)
				local sumH: number = band(curH + extV, 0xFFFF)
				if i == 0 then o0 = bor(o0, sumH)
				elseif i == 1 then o0 = bor(o0, lshift(sumH, 16))
				elseif i == 2 then o1 = bor(o1, sumH)
				elseif i == 3 then o1 = bor(o1, lshift(sumH, 16))
				elseif i == 4 then o2 = bor(o2, sumH)
				elseif i == 5 then o2 = bor(o2, lshift(sumH, 16))
				elseif i == 6 then o3 = bor(o3, sumH)
				else o3 = bor(o3, lshift(sumH, 16)) end
			end
			q0[d], q1[d], q2[d], q3[d] = o0, o1, o2, o3
		elseif wMode == 1 then
			local h0: number = band(b0, 0xFFFF)
			local h1: number = rshift(b0, 16)
			local h2: number = band(b1, 0xFFFF)
			local h3: number = rshift(b1, 16)
			if not isUnsigned then
				h0, h1, h2, h3 = Int64.sext16(h0), Int64.sext16(h1), Int64.sext16(h2), Int64.sext16(h3)
			end
			q0[d] = (a0 + h0) % TWO32
			q1[d] = (a1 + h1) % TWO32
			q2[d] = (a2 + h2) % TWO32
			q3[d] = (a3 + h3) % TWO32
		else
			local e0hi: number = if (not isUnsigned and btest(b0, 0x80000000)) then 0xFFFFFFFF else 0
			local e1hi: number = if (not isUnsigned and btest(b1, 0x80000000)) then 0xFFFFFFFF else 0
			local l0: number, h0: number = Int64.add64(a0, a1, b0, e0hi)
			local l1: number, h1: number = Int64.add64(a2, a3, b1, e1hi)
			q0[d], q1[d], q2[d], q3[d] = l0, h0, l1, h1
		end
	elseif aux >= 101 and aux <= 124 then
		-- SMULL/SMULL2 (101..106), UMULL/UMULL2 (107..112), UMLAL/UMLAL2 (113..118), SMLAL/SMLAL2 (119..124)
		local isAcc: boolean = aux >= 113
		local isUnsigned: boolean = (aux >= 107 and aux <= 118)
		local k: number = (aux - 101) % 6
		local isHi: boolean = k >= 3
		local wMode: number = k % 3 -- 0=.8h<-b, 1=.4s<-h, 2=.2d<-s
		local n0: number = if isHi then q2[n] else q0[n]
		local n1: number = if isHi then q3[n] else q1[n]
		local m0: number = if isHi then q2[m] else q0[m]
		local m1: number = if isHi then q3[m] else q1[m]
		local d0, d1, d2, d3 = q0[d], q1[d], q2[d], q3[d]
		if wMode == 0 then
			local o0, o1, o2, o3 = 0, 0, 0, 0
			for i = 0, 7 do
				local nw: number = if i < 4 then n0 else n1
				local mw: number = if i < 4 then m0 else m1
				local a: number = extract(nw, (i % 4) * 8, 8)
				local b: number = extract(mw, (i % 4) * 8, 8)
				if not isUnsigned then
					a, b = Int64.sext8(a), Int64.sext8(b)
				end
				local prod: number = a * b
				if isAcc then
					local cw: number = if i < 2 then d0 elseif i < 4 then d1 elseif i < 6 then d2 else d3
					prod += extract(cw, (i % 2) * 16, 16)
				end
				local h: number = band(prod, 0xFFFF)
				if i == 0 then o0 = bor(o0, h)
				elseif i == 1 then o0 = bor(o0, lshift(h, 16))
				elseif i == 2 then o1 = bor(o1, h)
				elseif i == 3 then o1 = bor(o1, lshift(h, 16))
				elseif i == 4 then o2 = bor(o2, h)
				elseif i == 5 then o2 = bor(o2, lshift(h, 16))
				elseif i == 6 then o3 = bor(o3, h)
				else o3 = bor(o3, lshift(h, 16)) end
			end
			q0[d], q1[d], q2[d], q3[d] = o0, o1, o2, o3
		elseif wMode == 1 then
			local na0, na1, na2, na3 = band(n0, 0xFFFF), rshift(n0, 16), band(n1, 0xFFFF), rshift(n1, 16)
			local mb0, mb1, mb2, mb3 = band(m0, 0xFFFF), rshift(m0, 16), band(m1, 0xFFFF), rshift(m1, 16)
			if not isUnsigned then
				na0, na1, na2, na3 = Int64.sext16(na0), Int64.sext16(na1), Int64.sext16(na2), Int64.sext16(na3)
				mb0, mb1, mb2, mb3 = Int64.sext16(mb0), Int64.sext16(mb1), Int64.sext16(mb2), Int64.sext16(mb3)
			end
			local p0: number = (na0 * mb0) % TWO32
			local p1: number = (na1 * mb1) % TWO32
			local p2: number = (na2 * mb2) % TWO32
			local p3: number = (na3 * mb3) % TWO32
			if isAcc then
				p0 = (p0 + d0) % TWO32
				p1 = (p1 + d1) % TWO32
				p2 = (p2 + d2) % TWO32
				p3 = (p3 + d3) % TWO32
			end
			q0[d], q1[d], q2[d], q3[d] = p0, p1, p2, p3
		else
			local p0lo: number, p0hi: number
			local p1lo: number, p1hi: number
			if isUnsigned then
				p0lo, p0hi = Int64.umull32(n0, m0)
				p1lo, p1hi = Int64.umull32(n1, m1)
			else
				p0lo, p0hi = AArch64Cpu.smull32(n0, m0)
				p1lo, p1hi = AArch64Cpu.smull32(n1, m1)
			end
			if isAcc then
				p0lo, p0hi = Int64.add64(d0, d1, p0lo, p0hi)
				p1lo, p1hi = Int64.add64(d2, d3, p1lo, p1hi)
			end
			q0[d], q1[d], q2[d], q3[d] = p0lo, p0hi, p1lo, p1hi
		end
	elseif aux == 125 then
		-- Scalar `addp dD, vN.2d`
		local rlo: number, rhi: number = Int64.add64(q0[n], q1[n], q2[n], q3[n])
		setD(cpu, rd, rlo, rhi)
	elseif aux >= 126 and aux <= 132 then
		-- Vector `addp` (.8b, .16b, .4h, .8h, .2s, .4s, .2d)
		local sub: number = aux - 126
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
		if sub == 6 then
			local l0: number, h0: number = Int64.add64(a0, a1, a2, a3)
			local l1: number, h1: number = Int64.add64(b0, b1, b2, b3)
			q0[d], q1[d], q2[d], q3[d] = l0, h0, l1, h1
		elseif sub == 4 then
			q0[d], q1[d], q2[d], q3[d] = (a0 + a1) % TWO32, (b0 + b1) % TWO32, 0, 0
		elseif sub == 5 then
			q0[d], q1[d], q2[d], q3[d] = (a0 + a1) % TWO32, (a2 + a3) % TWO32, (b0 + b1) % TWO32, (b2 + b3) % TWO32
		elseif sub == 2 or sub == 3 then
			local is128: boolean = sub == 3
			local function pairH(w: number): number
				return band(band(w, 0xFFFF) + rshift(w, 16), 0xFFFF)
			end
			if is128 then
				q0[d] = bor(pairH(a0), lshift(pairH(a1), 16))
				q1[d] = bor(pairH(a2), lshift(pairH(a3), 16))
				q2[d] = bor(pairH(b0), lshift(pairH(b1), 16))
				q3[d] = bor(pairH(b2), lshift(pairH(b3), 16))
			else
				q0[d] = bor(pairH(a0), lshift(pairH(a1), 16))
				q1[d] = bor(pairH(b0), lshift(pairH(b1), 16))
				q2[d], q3[d] = 0, 0
			end
		else
			local is128: boolean = sub == 1
			local function pairB(w: number): number
				local p0: number = band(band(w, 0xFF) + extract(w, 8, 8), 0xFF)
				local p1: number = band(extract(w, 16, 8) + rshift(w, 24), 0xFF)
				return bor(p0, lshift(p1, 8))
			end
			if is128 then
				q0[d] = bor(pairB(a0), lshift(pairB(a1), 16))
				q1[d] = bor(pairB(a2), lshift(pairB(a3), 16))
				q2[d] = bor(pairB(b0), lshift(pairB(b1), 16))
				q3[d] = bor(pairB(b2), lshift(pairB(b3), 16))
			else
				q0[d] = bor(pairB(a0), lshift(pairB(a1), 16))
				q1[d] = bor(pairB(b0), lshift(pairB(b1), 16))
				q2[d], q3[d] = 0, 0
			end
		end
	elseif aux >= 133 and aux <= 144 then
		-- SABD (133..138) & UABD (139..144): .8b, .16b, .4h, .8h, .2s, .4s
		local isUnsigned: boolean = aux >= 139
		local sub: number = (aux - 133) % 6
		local is128: boolean = (sub % 2) == 1
		local es: number = sub // 2 -- 0=B, 1=H, 2=S
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
		local function abdWord(wa: number, wb: number): number
			if es == 2 then
				local sa: number = if isUnsigned then wa else Int64.sext32(wa)
				local sb: number = if isUnsigned then wb else Int64.sext32(wb)
				return (if sa >= sb then sa - sb else sb - sa) % TWO32
			elseif es == 1 then
				local l0a: number = if isUnsigned then band(wa, 0xFFFF) else Int64.sext16(band(wa, 0xFFFF))
				local l0b: number = if isUnsigned then band(wb, 0xFFFF) else Int64.sext16(band(wb, 0xFFFF))
				local l1a: number = if isUnsigned then rshift(wa, 16) else Int64.sext16(rshift(wa, 16))
				local l1b: number = if isUnsigned then rshift(wb, 16) else Int64.sext16(rshift(wb, 16))
				local r0: number = band(if l0a >= l0b then l0a - l0b else l0b - l0a, 0xFFFF)
				local r1: number = band(if l1a >= l1b then l1a - l1b else l1b - l1a, 0xFFFF)
				return bor(r0, lshift(r1, 16))
			else
				local outW: number = 0
				for bi = 0, 3 do
					local la: number = extract(wa, bi * 8, 8)
					local lb: number = extract(wb, bi * 8, 8)
					if not isUnsigned then
						la, lb = Int64.sext8(la), Int64.sext8(lb)
					end
					local diff: number = band(if la >= lb then la - lb else lb - la, 0xFF)
					outW = bor(outW, lshift(diff, bi * 8))
				end
				return outW
			end
		end
		q0[d] = abdWord(a0, b0)
		q1[d] = abdWord(a1, b1)
		if is128 then
			q2[d] = abdWord(a2, b2)
			q3[d] = abdWord(a3, b3)
		else
			q2[d], q3[d] = 0, 0
		end
	elseif aux >= 145 and aux <= 168 then
		-- UMINP (145..150), UMAXP (151..156), SMINP (157..162), SMAXP (163..168)
		local grp: number = (aux - 145) // 6 -- 0=uminp, 1=umaxp, 2=sminp, 3=smaxp
		local isSigned: boolean = grp >= 2
		local isMax: boolean = (grp % 2) == 1
		local sub: number = (aux - 145) % 6
		local is128: boolean = (sub % 2) == 1
		local es: number = sub // 2
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
		local function pick(x: number, y: number, wBits: number): number
			local sx: number = x
			local sy: number = y
			if isSigned then
				if wBits == 8 then
					sx, sy = Int64.sext8(x), Int64.sext8(y)
				elseif wBits == 16 then
					sx, sy = Int64.sext16(x), Int64.sext16(y)
				else
					sx, sy = Int64.sext32(x), Int64.sext32(y)
				end
			end
			if isMax then
				return if sx >= sy then x else y
			else
				return if sx <= sy then x else y
			end
		end
		if es == 2 then
			if is128 then
				q0[d], q1[d], q2[d], q3[d] = pick(a0, a1, 32), pick(a2, a3, 32), pick(b0, b1, 32), pick(b2, b3, 32)
			else
				q0[d], q1[d], q2[d], q3[d] = pick(a0, a1, 32), pick(b0, b1, 32), 0, 0
			end
		elseif es == 1 then
			local function pH(w: number): number
				return pick(band(w, 0xFFFF), rshift(w, 16), 16)
			end
			if is128 then
				q0[d] = bor(pH(a0), lshift(pH(a1), 16))
				q1[d] = bor(pH(a2), lshift(pH(a3), 16))
				q2[d] = bor(pH(b0), lshift(pH(b1), 16))
				q3[d] = bor(pH(b2), lshift(pH(b3), 16))
			else
				q0[d] = bor(pH(a0), lshift(pH(a1), 16))
				q1[d] = bor(pH(b0), lshift(pH(b1), 16))
				q2[d], q3[d] = 0, 0
			end
		else
			local function pB(w: number): number
				return bor(pick(band(w, 0xFF), extract(w, 8, 8), 8), lshift(pick(extract(w, 16, 8), rshift(w, 24), 8), 8))
			end
			if is128 then
				q0[d] = bor(pB(a0), lshift(pB(a1), 16))
				q1[d] = bor(pB(a2), lshift(pB(a3), 16))
				q2[d] = bor(pB(b0), lshift(pB(b1), 16))
				q3[d] = bor(pB(b2), lshift(pB(b3), 16))
			else
				q0[d] = bor(pB(a0), lshift(pB(a1), 16))
				q1[d] = bor(pB(b0), lshift(pB(b1), 16))
				q2[d], q3[d] = 0, 0
			end
		end
	else
		execNeonIntV12(cpu, rd, rn, rm, ra, aux)
	end
end

local function execNeonIntOp(cpu: CpuState, rd: number, rn: number, rm: number, ra: number, aux: number, immLo: number)
	local q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes = cpu.q0, cpu.q1, cpu.q2, cpu.q3
	local d: number, n: number, m: number = rd + 1, rn + 1, rm + 1
	local f3 = NEON_INT_3[aux]
	if f3 ~= nil then
		f3(q0, q1, q2, q3, d, n, m)
		return
	end
	local f2 = NEON_INT_2[aux]
	if f2 ~= nil then
		f2(q0, q1, q2, q3, d, n)
		return
	end
	local fi = NEON_INT_IMM[aux]
	if fi ~= nil then
		fi(q0, q1, q2, q3, d, n, immLo)
		return
	end
	if aux == 70 then
		local vas: string = VAS_NAMES[ra + 1]
		local is128: boolean = (ra % 2) == 1
		if immLo == 7 then
			NeonFast.cmpVec(q0, q1, q2, q3, d, n, n, vas, "gt0")
			if is128 then
				NeonFast.not16b(q0, q1, q2, q3, d, d)
			else
				NeonFast.not8b(q0, q1, q2, q3, d, d)
			end
		elseif immLo == 10 then
			if is128 then
				NeonFast.and16b(q0, q1, q2, q3, d, n, m)
				NeonFast.cmpVec(q0, q1, q2, q3, d, d, d, vas, "eq0")
				NeonFast.not16b(q0, q1, q2, q3, d, d)
			else
				NeonFast.and8b(q0, q1, q2, q3, d, n, m)
				NeonFast.cmpVec(q0, q1, q2, q3, d, d, d, vas, "eq0")
				NeonFast.not8b(q0, q1, q2, q3, d, d)
			end
		else
			NeonFast.cmpVec(q0, q1, q2, q3, d, n, m, vas, CMPVEC_KINDS[immLo + 1])
		end
	elseif aux == 71 then
		local rlo: number, rhi: number = Int64.add64(q0[n], q1[n], q0[m], q1[m])
		setD(cpu, rd, rlo, rhi)
	elseif aux == 88 then
		local rlo: number, rhi: number = Int64.sub64(q0[n], q1[n], q0[m], q1[m])
		setD(cpu, rd, rlo, rhi)
	else
		execNeonIntExt(cpu, rd, rn, rm, ra, aux)
	end
end

local NEON_PERM_3: { [number]: Neon3Fn } = {
	[2] = NeonFast.zip1_8b, [3] = NeonFast.zip2_8b, [4] = NeonFast.zip1_16b, [5] = NeonFast.zip2_16b,
	[6] = NeonFast.zip1_4h, [7] = NeonFast.zip2_4h, [8] = NeonFast.zip1_8h, [9] = NeonFast.zip2_8h,
	[10] = NeonFast.zip1_2s, [11] = NeonFast.zip2_2s, [12] = NeonFast.zip1_4s, [13] = NeonFast.zip2_4s,
	[14] = NeonFast.zip1_2d, [15] = NeonFast.zip2_2d,
	[16] = NeonFast.uzp1_8b, [17] = NeonFast.uzp2_8b, [18] = NeonFast.uzp1_16b, [19] = NeonFast.uzp2_16b,
	[20] = NeonFast.uzp1_4h, [21] = NeonFast.uzp2_4h, [22] = NeonFast.uzp1_8h, [23] = NeonFast.uzp2_8h,
	[24] = NeonFast.uzp1_2s, [25] = NeonFast.uzp2_2s, [26] = NeonFast.uzp1_4s, [27] = NeonFast.uzp2_4s,
	[28] = NeonFast.uzp1_2d, [29] = NeonFast.uzp2_2d,
	[30] = NeonFast.trn1_8b, [31] = NeonFast.trn2_8b, [32] = NeonFast.trn1_16b, [33] = NeonFast.trn2_16b,
	[34] = NeonFast.trn1_4h, [35] = NeonFast.trn2_4h, [36] = NeonFast.trn1_8h, [37] = NeonFast.trn2_8h,
	[38] = NeonFast.trn1_2s, [39] = NeonFast.trn2_2s, [40] = NeonFast.trn1_4s, [41] = NeonFast.trn2_4s,
	[42] = NeonFast.trn1_2d, [43] = NeonFast.trn2_2d,
	[114] = NeonFast.ushl2d, [115] = NeonFast.tbl1_8b, [116] = NeonFast.tbl1_16b,
}

local NEON_PERM_2: { [number]: Neon2Fn } = {
	[44] = NeonFast.rev64_8b, [45] = NeonFast.rev64_16b, [46] = NeonFast.rev64_4h, [47] = NeonFast.rev64_8h,
	[48] = NeonFast.rev64_2s, [49] = NeonFast.rev64_4s,
	[50] = NeonFast.rev32_8b, [51] = NeonFast.rev32_16b, [52] = NeonFast.rev32_4h, [53] = NeonFast.rev32_8h,
	[77] = NeonFast.cnt8b, [78] = NeonFast.cnt16b, [79] = NeonFast.uaddlv8b, [80] = NeonFast.uaddlv16b,
	[81] = NeonFast.addv8b, [82] = NeonFast.addv16b, [83] = NeonFast.addv4h, [84] = NeonFast.addv8h, [85] = NeonFast.addv4s,
	[86] = NeonFast.umaxv8b, [87] = NeonFast.umaxv16b, [88] = NeonFast.umaxv4h, [89] = NeonFast.umaxv8h, [90] = NeonFast.umaxv4s,
	[91] = NeonFast.uminv8b, [92] = NeonFast.uminv16b, [93] = NeonFast.uminv4h, [94] = NeonFast.uminv8h, [95] = NeonFast.uminv4sQ,
	[108] = NeonFast.xtn8b_8h, [109] = NeonFast.xtn2_16b_8h, [110] = NeonFast.xtn4h_4s,
	[111] = NeonFast.xtn2_8h_4s, [112] = NeonFast.xtn2s_2d, [113] = NeonFast.xtn2_4s_2d,
}

local NEON_PERM_IMM: { [number]: Neon3Fn } = {
	[54] = NeonFast.shl8bImm, [55] = NeonFast.shl16bImm, [56] = NeonFast.shl4hImm, [57] = NeonFast.shl8hImm,
	[58] = NeonFast.shl2sImm, [59] = NeonFast.shl4sImm, [60] = NeonFast.shl2dImm,
	[61] = NeonFast.ushr8b, [62] = NeonFast.ushr16b, [63] = NeonFast.ushr4h, [64] = NeonFast.ushr8h,
	[65] = NeonFast.ushr2s, [66] = NeonFast.ushr4s, [67] = NeonFast.ushr2d,
	[68] = NeonFast.sshr8b, [69] = NeonFast.sshr16b, [70] = NeonFast.sshr4h, [71] = NeonFast.sshr8h,
	[72] = NeonFast.sshr2s, [73] = NeonFast.sshr4s, [74] = NeonFast.sshr2d,
	[75] = NeonFast.usra2s, [76] = NeonFast.usra4s,
	[96] = NeonFast.sshll8h_8b, [97] = NeonFast.sshll4s_4h, [98] = NeonFast.sshll2d_2s,
	[99] = NeonFast.sshll2_8h_16b, [100] = NeonFast.sshll2_4s_8h, [101] = NeonFast.sshll2_2d_4s,
	[102] = NeonFast.ushll8h_8b, [103] = NeonFast.ushll4s_4h, [104] = NeonFast.ushll2d_2s,
	[105] = NeonFast.ushll2_8h_16b, [106] = NeonFast.ushll2_4s_8h, [107] = NeonFast.ushll2_2d_4s,
}

local function varShiftLane(val: number, shByte: number, bits: number, isSigned: boolean): number
	local sh: number = Int64.sext8(band(shByte, 0xFF))
	local mask: number = if bits == 32 then 0xFFFFFFFF else (lshift(1, bits) - 1)
	if sh >= 0 then
		if sh >= bits then
			return 0
		end
		return band(lshift(val, sh), mask)
	else
		local r: number = -sh
		if isSigned then
			local sv: number = if bits == 8 then Int64.sext8(val) elseif bits == 16 then Int64.sext16(val) else Int64.sext32(val)
			if r >= bits then
				return if sv < 0 then mask else 0
			end
			return band(arshift(band(sv, 0xFFFFFFFF), r), mask)
		else
			if r >= bits then
				return 0
			end
			return rshift(band(val, mask), r)
		end
	end
end

local function execNeonPermExt(cpu: CpuState, rd: number, rn: number, rm: number, aux: number, immLo: number)
	local q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes = cpu.q0, cpu.q1, cpu.q2, cpu.q3
	local d: number, n: number, m: number = rd + 1, rn + 1, rm + 1
	if aux >= 123 and aux <= 135 then
		-- USHL (123..128: 8b,16b,4h,8h,2s,4s) & SSHL (129..135: 8b,16b,4h,8h,2s,4s,2d)
		local isSigned: boolean = aux >= 129
		local sub: number = if isSigned then (aux - 129) else (aux - 123)
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		local b0, b1, b2, b3 = q0[m], q1[m], q2[m], q3[m]
		if sub == 6 then
			-- SSHL .2d
			local function sshl64(lo: number, hi: number, shB: number): (number, number)
				local sh: number = Int64.sext8(band(shB, 0xFF))
				if sh >= 0 then
					if sh >= 64 then return 0, 0 end
					return Int64.shl64(lo, hi, sh)
				else
					local r: number = -sh
					if r >= 64 then
						if btest(hi, 0x80000000) then return 0xFFFFFFFF, 0xFFFFFFFF else return 0, 0 end
					end
					return Int64.sar64(lo, hi, r)
				end
			end
			local l0: number, h0: number = sshl64(a0, a1, b0)
			local l1: number, h1: number = sshl64(a2, a3, b2)
			q0[d], q1[d], q2[d], q3[d] = l0, h0, l1, h1
		else
			local is128: boolean = (sub % 2) == 1
			local es: number = sub // 2
			local function shWord(wa: number, wb: number): number
				if es == 2 then
					return varShiftLane(wa, wb, 32, isSigned)
				elseif es == 1 then
					local r0: number = varShiftLane(band(wa, 0xFFFF), band(wb, 0xFF), 16, isSigned)
					local r1: number = varShiftLane(rshift(wa, 16), extract(wb, 16, 8), 16, isSigned)
					return bor(r0, lshift(r1, 16))
				else
					local outW: number = 0
					for bi = 0, 3 do
						local r: number = varShiftLane(extract(wa, bi * 8, 8), extract(wb, bi * 8, 8), 8, isSigned)
						outW = bor(outW, lshift(r, bi * 8))
					end
					return outW
				end
			end
			q0[d] = shWord(a0, b0)
			q1[d] = shWord(a1, b1)
			if is128 then
				q2[d] = shWord(a2, b2)
				q3[d] = shWord(a3, b3)
			else
				q2[d], q3[d] = 0, 0
			end
		end
	elseif aux >= 136 and aux <= 147 then
		-- SQXTN/SQXTN2 (136..141) & SQXTUN/SQXTUN2 (142..147)
		local isUnsigOut: boolean = aux >= 142
		local k: number = (aux - 136) % 6
		local isHi: boolean = k >= 3
		local wMode: number = k % 3 -- 0=h->b, 1=s->h, 2=d->s
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		local r0: number, r1: number = 0, 0
		if wMode == 0 then
			local loMin: number = if isUnsigOut then 0 else -128
			local hiMax: number = if isUnsigOut then 255 else 127
			for i = 0, 7 do
				local w: number = if i < 2 then a0 elseif i < 4 then a1 elseif i < 6 then a2 else a3
				local sv: number = Int64.sext16(extract(w, (i % 2) * 16, 16))
				if sv < loMin then sv = loMin elseif sv > hiMax then sv = hiMax end
				local b: number = band(sv, 0xFF)
				if i < 4 then
					r0 = bor(r0, lshift(b, i * 8))
				else
					r1 = bor(r1, lshift(b, (i - 4) * 8))
				end
			end
		elseif wMode == 1 then
			local loMin: number = if isUnsigOut then 0 else -32768
			local hiMax: number = if isUnsigOut then 65535 else 32767
			local function clampH(u: number): number
				local sv: number = Int64.sext32(u)
				if sv < loMin then sv = loMin elseif sv > hiMax then sv = hiMax end
				return band(sv, 0xFFFF)
			end
			r0 = bor(clampH(a0), lshift(clampH(a1), 16))
			r1 = bor(clampH(a2), lshift(clampH(a3), 16))
		else
			local function clampS(lo: number, hi: number): number
				if isUnsigOut then
					if btest(hi, 0x80000000) then return 0 end
					if hi > 0 then return 0xFFFFFFFF end
					return lo
				else
					if btest(hi, 0x80000000) then
						if hi == 0xFFFFFFFF and btest(lo, 0x80000000) then return lo end
						return 0x80000000
					else
						if hi == 0 and not btest(lo, 0x80000000) then return lo end
						return 0x7FFFFFFF
					end
				end
			end
			r0 = clampS(a0, a1)
			r1 = clampS(a2, a3)
		end
		if isHi then
			q2[d], q3[d] = r0, r1
		else
			q0[d], q1[d], q2[d], q3[d] = r0, r1, 0, 0
		end
	elseif aux >= 148 and aux <= 153 then
		-- SHLL/SHLL2 (148..150 low, 151..153 high; 0=8h<-b#8, 1=4s<-h#16, 2=2d<-s#32)
		local isHi: boolean = aux >= 151
		local wMode: number = (aux - 148) % 3
		local w0: number = if isHi then q2[n] else q0[n]
		local w1: number = if isHi then q3[n] else q1[n]
		if wMode == 2 then
			q0[d], q1[d], q2[d], q3[d] = 0, w0, 0, w1
		elseif wMode == 1 then
			q0[d] = lshift(band(w0, 0xFFFF), 16)
			q1[d] = lshift(rshift(w0, 16), 16)
			q2[d] = lshift(band(w1, 0xFFFF), 16)
			q3[d] = lshift(rshift(w1, 16), 16)
		else
			q0[d] = bor(lshift(band(w0, 0xFF), 8), lshift(extract(w0, 8, 8), 24))
			q1[d] = bor(lshift(extract(w0, 16, 8), 8), lshift(rshift(w0, 24), 24))
			q2[d] = bor(lshift(band(w1, 0xFF), 8), lshift(extract(w1, 8, 8), 24))
			q3[d] = bor(lshift(extract(w1, 16, 8), 8), lshift(rshift(w1, 24), 24))
		end
	elseif aux >= 154 and aux <= 163 then
		-- SMINV (154..158: 8b,16b,4h,8h,4s) & SMAXV (159..163: 8b,16b,4h,8h,4s)
		local isMax: boolean = aux >= 159
		local sub: number = (aux - 154) % 5
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		if sub == 4 then
			local best: number = Int64.sext32(a0)
			local s1: number = Int64.sext32(a1)
			if (isMax and s1 > best) or (not isMax and s1 < best) then best = s1 end
			local s2: number = Int64.sext32(a2)
			if (isMax and s2 > best) or (not isMax and s2 < best) then best = s2 end
			local s3: number = Int64.sext32(a3)
			if (isMax and s3 > best) or (not isMax and s3 < best) then best = s3 end
			setS(cpu, rd, band(best, 0xFFFFFFFF))
		elseif sub == 2 or sub == 3 then
			local cnt: number = if sub == 3 then 8 else 4
			local best: number = Int64.sext16(band(a0, 0xFFFF))
			for i = 1, cnt - 1 do
				local w: number = if i < 2 then a0 elseif i < 4 then a1 elseif i < 6 then a2 else a3
				local sv: number = Int64.sext16(extract(w, (i % 2) * 16, 16))
				if (isMax and sv > best) or (not isMax and sv < best) then best = sv end
			end
			AArch64Cpu.setH(cpu, rd, band(best, 0xFFFF))
		else
			local cnt: number = if sub == 1 then 16 else 8
			local best: number = Int64.sext8(band(a0, 0xFF))
			for i = 1, cnt - 1 do
				local w: number = if i < 4 then a0 elseif i < 8 then a1 elseif i < 12 then a2 else a3
				local sv: number = Int64.sext8(extract(w, (i % 4) * 8, 8))
				if (isMax and sv > best) or (not isMax and sv < best) then best = sv end
			end
			AArch64Cpu.setB(cpu, rd, band(best, 0xFF))
		end
	elseif aux >= 164 and aux <= 175 then
		-- v1.2 USRA (164..168: 8b,16b,4h,8h,2d) & SSRA (169..175: 8b,16b,4h,8h,2s,4s,2d)
		local isSigned: boolean = aux >= 169
		local sub: number = if isSigned then (aux - 169) else (if aux == 168 then 6 else (aux - 164))
		local sh: number = immLo
		local a0, a1, a2, a3 = q0[n], q1[n], q2[n], q3[n]
		local d0, d1, d2, d3 = q0[d], q1[d], q2[d], q3[d]
		if sub == 6 then
			local function sra64(dlo: number, dhi: number, nlo: number, nhi: number): (number, number)
				local slo: number, shi: number
				if sh >= 64 then
					if isSigned and btest(nhi, 0x80000000) then
						slo, shi = 0xFFFFFFFF, 0xFFFFFFFF
					else
						slo, shi = 0, 0
					end
				elseif isSigned then
					slo, shi = Int64.sar64(nlo, nhi, sh)
				else
					slo, shi = Int64.shr64(nlo, nhi, sh)
				end
				return Int64.add64(dlo, dhi, slo, shi)
			end
			local l0: number, h0: number = sra64(d0, d1, a0, a1)
			local l1: number, h1: number = sra64(d2, d3, a2, a3)
			q0[d], q1[d], q2[d], q3[d] = l0, h0, l1, h1
		else
			local is128: boolean = (sub % 2) == 1
			local es: number = sub // 2
			local function sraWord(wd: number, wn: number): number
				if es == 2 then
					local sv: number
					if sh >= 32 then
						sv = if (isSigned and btest(wn, 0x80000000)) then 0xFFFFFFFF else 0
					elseif isSigned then
						sv = arshift(wn, sh)
					else
						sv = rshift(wn, sh)
					end
					return (wd + sv) % TWO32
				elseif es == 1 then
					local outW: number = 0
					for hi = 0, 1 do
						local ld: number = extract(wd, hi * 16, 16)
						local ln: number = extract(wn, hi * 16, 16)
						local sv: number
						if sh >= 16 then
							sv = if (isSigned and ln >= 0x8000) then 0xFFFF else 0
						elseif isSigned then
							sv = band(arshift(band(Int64.sext16(ln), 0xFFFFFFFF), sh), 0xFFFF)
						else
							sv = rshift(ln, sh)
						end
						outW = bor(outW, lshift(band(ld + sv, 0xFFFF), hi * 16))
					end
					return outW
				else
					local outW: number = 0
					for bi = 0, 3 do
						local ld: number = extract(wd, bi * 8, 8)
						local ln: number = extract(wn, bi * 8, 8)
						local sv: number
						if sh >= 8 then
							sv = if (isSigned and ln >= 0x80) then 0xFF else 0
						elseif isSigned then
							sv = band(arshift(band(Int64.sext8(ln), 0xFFFFFFFF), sh), 0xFF)
						else
							sv = rshift(ln, sh)
						end
						outW = bor(outW, lshift(band(ld + sv, 0xFF), bi * 8))
					end
					return outW
				end
			end
			q0[d] = sraWord(d0, a0)
			q1[d] = sraWord(d1, a1)
			if is128 then
				q2[d] = sraWord(d2, a2)
				q3[d] = sraWord(d3, a3)
			else
				q2[d], q3[d] = 0, 0
			end
		end
	else
		error(string.format("FAIL_CLOSED_UOP_NEON_PERM_SUBOP: %d", aux))
	end
end

local function execNeonPermOp(cpu: CpuState, rd: number, rn: number, rm: number, _ra: number, aux: number, immLo: number)
	local q0: Lanes, q1: Lanes, q2: Lanes, q3: Lanes = cpu.q0, cpu.q1, cpu.q2, cpu.q3
	local d: number, n: number, m: number = rd + 1, rn + 1, rm + 1
	local f3 = NEON_PERM_3[aux]
	if f3 ~= nil then
		f3(q0, q1, q2, q3, d, n, m)
		return
	end
	local f2 = NEON_PERM_2[aux]
	if f2 ~= nil then
		f2(q0, q1, q2, q3, d, n)
		return
	end
	local fi = NEON_PERM_IMM[aux]
	if fi ~= nil then
		fi(q0, q1, q2, q3, d, n, immLo)
		return
	end
	if aux == 0 then
		NeonFast.ext16bAny(q0, q1, q2, q3, d, n, m, immLo)
	elseif aux == 1 then
		NeonFast.ext8bAny(q0, q1, q2, q3, d, n, m, immLo)
	elseif aux == 117 then
		NeonFast.tbl2_8b(q0, q1, q2, q3, d, n, (rn + 1) % 32 + 1, m)
	elseif aux == 118 then
		NeonFast.tbl2_16b(q0, q1, q2, q3, d, n, (rn + 1) % 32 + 1, m)
	elseif aux == 119 then
		NeonFast.tbl3_8b(q0, q1, q2, q3, d, n, (rn + 1) % 32 + 1, (rn + 2) % 32 + 1, m)
	elseif aux == 120 then
		NeonFast.tbl3_16b(q0, q1, q2, q3, d, n, (rn + 1) % 32 + 1, (rn + 2) % 32 + 1, m)
	elseif aux == 121 then
		NeonFast.tbl4_8b(q0, q1, q2, q3, d, n, (rn + 1) % 32 + 1, (rn + 2) % 32 + 1, (rn + 3) % 32 + 1, m)
	elseif aux == 122 then
		NeonFast.tbl4_16b(q0, q1, q2, q3, d, n, (rn + 1) % 32 + 1, (rn + 2) % 32 + 1, (rn + 3) % 32 + 1, m)
	else
		execNeonPermExt(cpu, rd, rn, rm, aux, immLo)
	end
end

local function execPltHle(vm: UopVmState, cpu: CpuState, kind: number, symIdx: number)
	local sym: string = vm.symNames[symIdx + 1]
	if sym == nil then
		error(string.format("FAIL_CLOSED_UOP_INVALID_SYM_IDX: %d", symIdx))
	end
	if kind == 0 then
		AArch64Cpu.callLibcPure(cpu, sym)
	elseif kind == 1 then
		AArch64Cpu.callHeapHle(cpu, sym)
	elseif kind == 2 then
		AArch64Cpu.callV9Libm(cpu, sym)
	elseif kind == 3 then
		AArch64Cpu.callV10Libcxx(cpu, sym)
	elseif kind == 4 then
		AArch64Cpu.callV7AbiHle(cpu, sym)
	elseif kind == 5 then
		AArch64Cpu.callV8FmtHle(cpu, sym)
	elseif kind == 6 then
		AArch64Cpu.callAlgoHle(cpu, sym)
	else
		error(string.format("FAIL_CLOSED_UOP_UNKNOWN_HLE_KIND: %d (%s)", kind, sym))
	end
end

local function execNeonDispatch(
	cpu: CpuState,
	op: number,
	rd: number,
	rn: number,
	rm: number,
	ra: number,
	aux: number,
	immLo: number,
	immHi: number
)
	if op == 128 then
		local di: number = rd + 1
		cpu.q0[di] = immLo
		cpu.q1[di] = immHi
		if btest(aux, 1) then
			cpu.q2[di] = immLo
			cpu.q3[di] = immHi
		else
			cpu.q2[di] = 0
			cpu.q3[di] = 0
		end
	elseif op == 129 then
		execNeonLaneOp(cpu, rd, rn, rm, ra, aux, immLo, immHi)
	elseif op == 130 then
		execNeonFpOp(cpu, rd, rn, rm, ra, aux, immLo)
	elseif op == 131 then
		execNeonIntOp(cpu, rd, rn, rm, ra, aux, immLo)
	elseif op == 132 then
		execNeonPermOp(cpu, rd, rn, rm, ra, aux, immLo)
	else
		error(string.format("FAIL_CLOSED_UOP_UNKNOWN_NEON_OP: %d", op))
	end
end

-- Static helper for v1.3 memory/ADRP superinstructions (172..175) keeping `UopVm.execute` register pressure minimal
local function execSuperV13(
	cpu: CpuState,
	xLo: { number },
	xHi: { number },
	memBuf: buffer,
	arenaBaseLo: number,
	memSize: number,
	code: buffer,
	off2: number,
	op: number,
	rd: number,
	rn: number,
	rm: number,
	ra: number,
	aux: number,
	immLo: number,
	immHi: number,
	curPc: number
): number
	if op == 172 then
		-- OP_SUPER_MOVI64_ADD_IMM: `ADRP/MOVZ Xd, #imm64` + `ADD Xd2, Xn2, #imm`
		if rd < 31 then
			xLo[rd + 1] = immLo
			xHi[rd + 1] = immHi
		end
		local rd2: number = buffer.readu8(code, off2 + 2)
		if rd2 < 31 then
			local rn2: number = buffer.readu8(code, off2 + 3)
			local ilo2: number = buffer.readu32(code, off2 + 8)
			local ihi2: number = buffer.readu32(code, off2 + 12)
			local nlo: number = if rn2 == 31 then 0 else xLo[rn2 + 1]
			local nhi: number = if rn2 == 31 then 0 else xHi[rn2 + 1]
			local slo: number = nlo + ilo2
			if slo >= TWO32 then
				xLo[rd2 + 1] = slo - TWO32
				xHi[rd2 + 1] = (nhi + ihi2 + 1) % TWO32
			else
				xLo[rd2 + 1] = slo
				xHi[rd2 + 1] = (nhi + ihi2) % TWO32
			end
		end
		return curPc + 2
	elseif op == 173 then
		-- OP_SUPER_MOVI64_LDR: `ADRP/MOVZ Xd, #imm64` + unindexed `LDR W/X`
		if rd < 31 then
			xLo[rd + 1] = immLo
			xHi[rd + 1] = immHi
		end
		local rd2: number = buffer.readu8(code, off2 + 2)
		local rn2: number = buffer.readu8(code, off2 + 3)
		local aux2: number = buffer.readu16(code, off2 + 6)
		local ilo2: number = buffer.readu32(code, off2 + 8)
		local b2: number = if rn2 == 31 then cpu.spLo else xLo[rn2 + 1]
		local d2: number = if ilo2 >= 0x80000000 then ilo2 - TWO32 else ilo2
		local a2: number = b2 + d2
		local m2: number = a2 - arenaBaseLo
		if aux2 == 8 and m2 >= 0 and m2 + 8 <= memSize and a2 < TWO32 then
			if rd2 < 31 then
				xLo[rd2 + 1] = buffer.readu32(memBuf, m2)
				xHi[rd2 + 1] = buffer.readu32(memBuf, m2 + 4)
			end
		elseif aux2 == 6 and m2 >= 0 and m2 + 4 <= memSize and a2 < TWO32 then
			if rd2 < 31 then
				xLo[rd2 + 1] = buffer.readu32(memBuf, m2)
				xHi[rd2 + 1] = 0
			end
		else
			execMemOp(cpu, 64, rd2, rn2, 31, 0, aux2, ilo2, 0)
		end
		return curPc + 2
	elseif op == 174 then
		-- OP_SUPER_LDR_ADD_IMM: unindexed `LDR W/X` + `ADD W/X, #imm`
		local b1: number = if rn == 31 then cpu.spLo else xLo[rn + 1]
		local d1: number = if immLo >= 0x80000000 then immLo - TWO32 else immLo
		local a1: number = b1 + d1
		local m1: number = a1 - arenaBaseLo
		if aux == 8 and m1 >= 0 and m1 + 8 <= memSize and a1 < TWO32 then
			if rd < 31 then
				xLo[rd + 1] = buffer.readu32(memBuf, m1)
				xHi[rd + 1] = buffer.readu32(memBuf, m1 + 4)
			end
		elseif aux == 6 and m1 >= 0 and m1 + 4 <= memSize and a1 < TWO32 then
			if rd < 31 then
				xLo[rd + 1] = buffer.readu32(memBuf, m1)
				xHi[rd + 1] = 0
			end
		else
			execMemOp(cpu, 64, rd, rn, rm, ra, aux, immLo, immHi)
		end
		local rd2: number = buffer.readu8(code, off2 + 2)
		if rd2 < 31 then
			local rn2: number = buffer.readu8(code, off2 + 3)
			local aux2: number = buffer.readu16(code, off2 + 6)
			local ilo2: number = buffer.readu32(code, off2 + 8)
			if aux2 == 1 then
				local ihi2: number = buffer.readu32(code, off2 + 12)
				local nlo: number = if rn2 == 31 then 0 else xLo[rn2 + 1]
				local nhi: number = if rn2 == 31 then 0 else xHi[rn2 + 1]
				local slo: number = nlo + ilo2
				if slo >= TWO32 then
					xLo[rd2 + 1] = slo - TWO32
					xHi[rd2 + 1] = (nhi + ihi2 + 1) % TWO32
				else
					xLo[rd2 + 1] = slo
					xHi[rd2 + 1] = (nhi + ihi2) % TWO32
				end
			else
				xLo[rd2 + 1] = ((if rn2 == 31 then 0 else xLo[rn2 + 1]) + ilo2) % TWO32
				xHi[rd2 + 1] = 0
			end
		end
		return curPc + 2
	elseif op == 175 then
		-- OP_SUPER_LDR_CBZ_CBNZ (175): unindexed `LDR W/X` + `CBZ`/`CBNZ`
		local b1: number = if rn == 31 then cpu.spLo else xLo[rn + 1]
		local d1: number = if immLo >= 0x80000000 then immLo - TWO32 else immLo
		local a1: number = b1 + d1
		local m1: number = a1 - arenaBaseLo
		if aux == 8 and m1 >= 0 and m1 + 8 <= memSize and a1 < TWO32 then
			if rd < 31 then
				xLo[rd + 1] = buffer.readu32(memBuf, m1)
				xHi[rd + 1] = buffer.readu32(memBuf, m1 + 4)
			end
		elseif aux == 6 and m1 >= 0 and m1 + 4 <= memSize and a1 < TWO32 then
			if rd < 31 then
				xLo[rd + 1] = buffer.readu32(memBuf, m1)
				xHi[rd + 1] = 0
			end
		else
			execMemOp(cpu, 64, rd, rn, rm, ra, aux, immLo, immHi)
		end
		local op2: number = buffer.readu16(code, off2)
		local rn2: number = buffer.readu8(code, off2 + 3)
		local aux2: number = buffer.readu16(code, off2 + 6)
		local isZero: boolean
		if btest(aux2, 1) then
			isZero = (rn2 == 31) or (xLo[rn2 + 1] == 0 and xHi[rn2 + 1] == 0)
		else
			isZero = (rn2 == 31) or (xLo[rn2 + 1] == 0)
		end
		local take: boolean = if op2 == 3 then isZero else (not isZero)
		return if take then buffer.readu32(code, off2 + 8) else (curPc + 2)
	else
		-- OP_SUPER_ADD_IMM_LDR (181, v1.5): unshifted 64-bit `ADD Xd, Xn, #imm` + unindexed `LDR W/X`
		if rd < 31 then
			local nlo: number = if rn == 31 then 0 else xLo[rn + 1]
			local nhi: number = if rn == 31 then 0 else xHi[rn + 1]
			local slo: number = nlo + immLo
			if slo >= TWO32 then
				xLo[rd + 1] = slo - TWO32
				xHi[rd + 1] = (nhi + immHi + 1) % TWO32
			else
				xLo[rd + 1] = slo
				xHi[rd + 1] = (nhi + immHi) % TWO32
			end
		end
		local rd2: number = buffer.readu8(code, off2 + 2)
		local rn2: number = buffer.readu8(code, off2 + 3)
		local aux2: number = buffer.readu16(code, off2 + 6)
		local ilo2: number = buffer.readu32(code, off2 + 8)
		local b2: number = if rn2 == 31 then cpu.spLo else xLo[rn2 + 1]
		local d2: number = if ilo2 >= 0x80000000 then ilo2 - TWO32 else ilo2
		local a2: number = b2 + d2
		local m2: number = a2 - arenaBaseLo
		if aux2 == 8 and m2 >= 0 and m2 + 8 <= memSize and a2 < TWO32 then
			if rd2 < 31 then
				xLo[rd2 + 1] = buffer.readu32(memBuf, m2)
				xHi[rd2 + 1] = buffer.readu32(memBuf, m2 + 4)
			end
		elseif aux2 == 6 and m2 >= 0 and m2 + 4 <= memSize and a2 < TWO32 then
			if rd2 < 31 then
				xLo[rd2 + 1] = buffer.readu32(memBuf, m2)
				xHi[rd2 + 1] = 0
			end
		else
			execMemOp(cpu, 64, rd2, rn2, 31, 0, aux2, ilo2, 0)
		end
		return curPc + 2
	end
end

-- Static helper for v1.4 memory+ret/blr superops (176, 178, 179 load step) keeping execute spills minimal
local function execFastLdrOrStr(
	cpu: CpuState,
	xLo: { number },
	xHi: { number },
	memBuf: buffer,
	arenaBaseLo: number,
	memSize: number,
	isStore: boolean,
	rd: number,
	rn: number,
	rm: number,
	ra: number,
	aux: number,
	immLo: number,
	immHi: number
)
	local bLo: number = if rn == 31 then cpu.spLo else xLo[rn + 1]
	local disp: number = if immLo >= 0x80000000 then immLo - TWO32 else immLo
	local addr: number = bLo + disp
	local mo: number = addr - arenaBaseLo
	if not isStore then
		if aux == 8 and mo >= 0 and mo + 8 <= memSize and addr < TWO32 then
			if rd < 31 then
				xLo[rd + 1] = buffer.readu32(memBuf, mo)
				xHi[rd + 1] = buffer.readu32(memBuf, mo + 4)
			end
		elseif aux == 6 and mo >= 0 and mo + 4 <= memSize and addr < TWO32 then
			if rd < 31 then
				xLo[rd + 1] = buffer.readu32(memBuf, mo)
				xHi[rd + 1] = 0
			end
		else
			execMemOp(cpu, 64, rd, rn, rm, ra, aux, immLo, immHi)
		end
	else
		if aux == 8 and mo >= 0 and mo + 8 <= memSize and addr < TWO32 then
			buffer.writeu32(memBuf, mo, if rd == 31 then 0 else xLo[rd + 1])
			buffer.writeu32(memBuf, mo + 4, if rd == 31 then 0 else xHi[rd + 1])
		elseif aux == 6 and mo >= 0 and mo + 4 <= memSize and addr < TWO32 then
			buffer.writeu32(memBuf, mo, if rd == 31 then 0 else xLo[rd + 1])
		else
			execMemOp(cpu, 65, rd, rn, rm, ra, aux, immLo, immHi)
		end
	end
end

-- ============================================================================
-- Main Packed-uOp Fetch-Decode-Execute Loop v1.4 (Static Family Dispatch +
-- Flat-Buffer Hash Lookup + Superops 160..179 + 1-Entry IC, Re-Entrant, Zero GC)
-- ============================================================================

function UopVm.execute(vm: UopVmState, cpu: CpuState, entryRva: number, stepLimit: number?)
	local startRva: number = band(entryRva, 0xFFFFFFFF)
	local entryHashBuf: buffer = vm.entryHashBuf
	local entryHashMask: number = vm.entryHashMask
	local pc: number? = flatHashGet(entryHashBuf, entryHashMask, startRva)
	if pc == nil then
		error(string.format("FAIL_CLOSED_UOP_UNMOUNTED_ENTRY_RVA: 0x%08X", startRva))
	end

	local code: buffer = vm.codeBuf
	local uopCount: number = vm.uopCount
	local xLo: { number } = cpu.xLo
	local xHi: { number } = cpu.xHi
	local memBuf: buffer = cpu.memBuf
	local arenaBaseLo: number = cpu.arenaBaseLo
	local memSize: number = cpu.memSize
	local fnTable = cpu.fnTable
	local pcHashBuf: buffer = vm.pcHashBuf
	local pcHashMask: number = vm.pcHashMask
	local retStack: { number } = vm.retStack
	local baseSp: number = vm.retSp
	local sp: number = baseSp
	local limit: number = if stepLimit ~= nil then stepLimit else vm.defaultStepLimit
	local steps: number = 0
	local superCount: number = 0
	local curPc: number = pc
	-- v1.3/v1.4 1-entry inline caches for Cold OP_CALL_RVA and Cold OP_BLR
	local icCallRva: number = -1
	local icCallPc: number = -1
	local icBlrRva: number = -1
	local icBlrPc: number = -1

	vm.coldCalls += 1
	local curDepth: number = sp + 1
	if curDepth > vm.maxCallDepth then
		vm.maxCallDepth = curDepth
	end

	while true do
		steps += 1
		if steps > limit then
			vm.uopsExecuted += steps - 1
			vm.superOpsExecuted += superCount
			vm.retSp = baseSp
			error(string.format("FAIL_CLOSED_UOP_STEP_LIMIT_EXCEEDED: limit=%d entry=0x%08X pc=%d", limit, startRva, curPc))
		end
		if curPc < 0 or curPc >= uopCount then
			vm.uopsExecuted += steps - 1
			vm.superOpsExecuted += superCount
			vm.retSp = baseSp
			error(string.format("FAIL_CLOSED_UOP_PC_OUT_OF_BOUNDS: pc=%d count=%d", curPc, uopCount))
		end

		local off: number = curPc * 16
		local op: number = buffer.readu16(code, off)
		local rd: number = buffer.readu8(code, off + 2)
		local rn: number = buffer.readu8(code, off + 3)
		local rm: number = buffer.readu8(code, off + 4)
		local ra: number = buffer.readu8(code, off + 5)
		local aux: number = buffer.readu16(code, off + 6)
		local immLo: number = buffer.readu32(code, off + 8)
		local immHi: number = buffer.readu32(code, off + 12)

		if op >= 160 then
			-- Family 5: Balanced 2-Level Binary-Range Superinstruction Dispatch (v1.5: 160..181, <= 4 cmp!)
			local off2: number = off + 16
			steps += 1
			superCount += 1
			if op < 172 then
				if op < 166 then
					if op < 163 then
						if op == 160 then
							-- OP_SUPER_CMP_IMM_BCC: `SUBS/CMP Rd, Rn, #imm` + `B.<cc> target`
							if rd == 31 and aux == 2 then
								AArch64Cpu.subs32(cpu, if rn == 31 then 0 else xLo[rn + 1], immLo)
							elseif rd == 31 and aux == 3 then
								AArch64Cpu.subs64(cpu, if rn == 31 then 0 else xLo[rn + 1], if rn == 31 then 0 else xHi[rn + 1], immLo, immHi)
							else
								execIntOp(cpu, 36, rd, rn, rm, ra, aux, immLo, immHi)
							end
							if evalCondCode(cpu, buffer.readu8(code, off2 + 2)) then
								curPc = buffer.readu32(code, off2 + 8)
							else
								curPc += 2
							end
						elseif op == 161 then
							-- OP_SUPER_CMP_REG_BCC: `SUBS/CMP Rd, Rn, Rm` + `B.<cc> target`
							if rd == 31 and aux == 2 then
								AArch64Cpu.subs32(cpu, if rn == 31 then 0 else xLo[rn + 1], if rm == 31 then 0 else xLo[rm + 1])
							elseif rd == 31 and aux == 3 then
								AArch64Cpu.subs64(cpu, if rn == 31 then 0 else xLo[rn + 1], if rn == 31 then 0 else xHi[rn + 1], if rm == 31 then 0 else xLo[rm + 1], if rm == 31 then 0 else xHi[rm + 1])
							else
								execIntOp(cpu, 38, rd, rn, rm, ra, aux, immLo, immHi)
							end
							if evalCondCode(cpu, buffer.readu8(code, off2 + 2)) then
								curPc = buffer.readu32(code, off2 + 8)
							else
								curPc += 2
							end
						else
							-- OP_SUPER_FCMP_BCC (162): `FCMP/FCMPE` + `B.<cc> target`
							execFpOp(cpu, 100, rd, rn, rm, ra, aux, immLo, immHi)
							if evalCondCode(cpu, buffer.readu8(code, off2 + 2)) then
								curPc = buffer.readu32(code, off2 + 8)
							else
								curPc += 2
							end
						end
					elseif op == 163 then
						-- OP_SUPER_STP_MOV_FP: `STP Xt1, Xt2, [sp, #-N]!` + `MOV x29, sp`
						local disp: number = if immLo >= 0x80000000 then immLo - TWO32 else immLo
						local nsp: number = cpu.spLo + disp
						local mo: number = nsp - arenaBaseLo
						if mo >= 0 and mo + 16 <= memSize and nsp >= 0 and nsp < TWO32 and cpu.spHi == 0 then
							buffer.writeu32(memBuf, mo, if rd == 31 then 0 else xLo[rd + 1])
							buffer.writeu32(memBuf, mo + 4, if rd == 31 then 0 else xHi[rd + 1])
							buffer.writeu32(memBuf, mo + 8, if ra == 31 then 0 else xLo[ra + 1])
							buffer.writeu32(memBuf, mo + 12, if ra == 31 then 0 else xHi[ra + 1])
							cpu.spLo = nsp
						else
							execMemOp(cpu, 67, rd, rn, rm, ra, aux, immLo, immHi)
						end
						xLo[30] = cpu.spLo
						xHi[30] = cpu.spHi
						curPc += 2
					elseif op == 164 then
						-- OP_SUPER_LDP_RET: `LDP Xt1, Xt2, [sp], #N` + `RET`
						local disp: number = if immLo >= 0x80000000 then immLo - TWO32 else immLo
						local osp: number = cpu.spLo
						local nsp: number = osp + disp
						local mo: number = osp - arenaBaseLo
						if mo >= 0 and mo + 16 <= memSize and nsp >= 0 and nsp < TWO32 and cpu.spHi == 0 then
							local l1: number = buffer.readu32(memBuf, mo)
							local h1: number = buffer.readu32(memBuf, mo + 4)
							local l2: number = buffer.readu32(memBuf, mo + 8)
							local h2: number = buffer.readu32(memBuf, mo + 12)
							if rd < 31 then xLo[rd + 1], xHi[rd + 1] = l1, h1 end
							if ra < 31 then xLo[ra + 1], xHi[ra + 1] = l2, h2 end
							cpu.spLo = nsp
						else
							execMemOp(cpu, 66, rd, rn, rm, ra, aux, immLo, immHi)
						end
						if sp > baseSp then
							curPc = retStack[sp]
							sp -= 1
						else
							break
						end
					else
						-- OP_SUPER_LDR_LDR (165): two consecutive unindexed W/X base+imm loads
						local b1: number = if rn == 31 then cpu.spLo else xLo[rn + 1]
						local d1: number = if immLo >= 0x80000000 then immLo - TWO32 else immLo
						local a1: number = b1 + d1
						local m1: number = a1 - arenaBaseLo
						if aux == 8 and m1 >= 0 and m1 + 8 <= memSize and a1 < TWO32 then
							if rd < 31 then
								xLo[rd + 1] = buffer.readu32(memBuf, m1)
								xHi[rd + 1] = buffer.readu32(memBuf, m1 + 4)
							end
						elseif aux == 6 and m1 >= 0 and m1 + 4 <= memSize and a1 < TWO32 then
							if rd < 31 then
								xLo[rd + 1] = buffer.readu32(memBuf, m1)
								xHi[rd + 1] = 0
							end
						else
							execMemOp(cpu, 64, rd, rn, rm, ra, aux, immLo, immHi)
						end
						local rd2: number = buffer.readu8(code, off2 + 2)
						local rn2: number = buffer.readu8(code, off2 + 3)
						local aux2: number = buffer.readu16(code, off2 + 6)
						local ilo2: number = buffer.readu32(code, off2 + 8)
						local b2: number = if rn2 == 31 then cpu.spLo else xLo[rn2 + 1]
						local d2: number = if ilo2 >= 0x80000000 then ilo2 - TWO32 else ilo2
						local a2: number = b2 + d2
						local m2: number = a2 - arenaBaseLo
						if aux2 == 8 and m2 >= 0 and m2 + 8 <= memSize and a2 < TWO32 then
							if rd2 < 31 then
								xLo[rd2 + 1] = buffer.readu32(memBuf, m2)
								xHi[rd2 + 1] = buffer.readu32(memBuf, m2 + 4)
							end
						elseif aux2 == 6 and m2 >= 0 and m2 + 4 <= memSize and a2 < TWO32 then
							if rd2 < 31 then
								xLo[rd2 + 1] = buffer.readu32(memBuf, m2)
								xHi[rd2 + 1] = 0
							end
						else
							execMemOp(cpu, 64, rd2, rn2, 31, 0, aux2, ilo2, 0)
						end
						curPc += 2
					end
				elseif op < 169 then
					if op == 166 then
						-- OP_SUPER_STR_STR: two consecutive unindexed W/X base+imm stores
						local b1: number = if rn == 31 then cpu.spLo else xLo[rn + 1]
						local d1: number = if immLo >= 0x80000000 then immLo - TWO32 else immLo
						local a1: number = b1 + d1
						local m1: number = a1 - arenaBaseLo
						if aux == 8 and m1 >= 0 and m1 + 8 <= memSize and a1 < TWO32 then
							buffer.writeu32(memBuf, m1, if rd == 31 then 0 else xLo[rd + 1])
							buffer.writeu32(memBuf, m1 + 4, if rd == 31 then 0 else xHi[rd + 1])
						elseif aux == 6 and m1 >= 0 and m1 + 4 <= memSize and a1 < TWO32 then
							buffer.writeu32(memBuf, m1, if rd == 31 then 0 else xLo[rd + 1])
						else
							execMemOp(cpu, 65, rd, rn, rm, ra, aux, immLo, immHi)
						end
						local rd2: number = buffer.readu8(code, off2 + 2)
						local rn2: number = buffer.readu8(code, off2 + 3)
						local aux2: number = buffer.readu16(code, off2 + 6)
						local ilo2: number = buffer.readu32(code, off2 + 8)
						local b2: number = if rn2 == 31 then cpu.spLo else xLo[rn2 + 1]
						local d2: number = if ilo2 >= 0x80000000 then ilo2 - TWO32 else ilo2
						local a2: number = b2 + d2
						local m2: number = a2 - arenaBaseLo
						if aux2 == 8 and m2 >= 0 and m2 + 8 <= memSize and a2 < TWO32 then
							buffer.writeu32(memBuf, m2, if rd2 == 31 then 0 else xLo[rd2 + 1])
							buffer.writeu32(memBuf, m2 + 4, if rd2 == 31 then 0 else xHi[rd2 + 1])
						elseif aux2 == 6 and m2 >= 0 and m2 + 4 <= memSize and a2 < TWO32 then
							buffer.writeu32(memBuf, m2, if rd2 == 31 then 0 else xLo[rd2 + 1])
						else
							execMemOp(cpu, 65, rd2, rn2, 31, 0, aux2, ilo2, 0)
						end
						curPc += 2
					elseif op == 167 then
						-- OP_SUPER_ADD_ADD_64: two sequential unshifted 64-bit `ADD Xd, Xn, Xm`
						if rd < 31 then
							local nlo: number = if rn == 31 then 0 else xLo[rn + 1]
							local nhi: number = if rn == 31 then 0 else xHi[rn + 1]
							local mlo: number = if rm == 31 then 0 else xLo[rm + 1]
							local mhi: number = if rm == 31 then 0 else xHi[rm + 1]
							local slo: number = nlo + mlo
							if slo >= TWO32 then
								xLo[rd + 1] = slo - TWO32
								xHi[rd + 1] = (nhi + mhi + 1) % TWO32
							else
								xLo[rd + 1] = slo
								xHi[rd + 1] = (nhi + mhi) % TWO32
							end
						end
						local rd2: number = buffer.readu8(code, off2 + 2)
						if rd2 < 31 then
							local rn2: number = buffer.readu8(code, off2 + 3)
							local rm2: number = buffer.readu8(code, off2 + 4)
							local nlo: number = if rn2 == 31 then 0 else xLo[rn2 + 1]
							local nhi: number = if rn2 == 31 then 0 else xHi[rn2 + 1]
							local mlo: number = if rm2 == 31 then 0 else xLo[rm2 + 1]
							local mhi: number = if rm2 == 31 then 0 else xHi[rm2 + 1]
							local slo: number = nlo + mlo
							if slo >= TWO32 then
								xLo[rd2 + 1] = slo - TWO32
								xHi[rd2 + 1] = (nhi + mhi + 1) % TWO32
							else
								xLo[rd2 + 1] = slo
								xHi[rd2 + 1] = (nhi + mhi) % TWO32
							end
						end
						curPc += 2
					else
						-- OP_SUPER_EOR_ROR_64 (168): `EOR Xd, Xn, Xm` + `ROR Xd2, Xn2, #imm`
						if rd < 31 then
							local nlo: number = if rn == 31 then 0 else xLo[rn + 1]
							local nhi: number = if rn == 31 then 0 else xHi[rn + 1]
							local mlo: number = if rm == 31 then 0 else xLo[rm + 1]
							local mhi: number = if rm == 31 then 0 else xHi[rm + 1]
							xLo[rd + 1] = bxor(nlo, mlo)
							xHi[rd + 1] = bxor(nhi, mhi)
						end
						local rd2: number = buffer.readu8(code, off2 + 2)
						if rd2 < 31 then
							local rn2: number = buffer.readu8(code, off2 + 3)
							local s: number = band(buffer.readu32(code, off2 + 8), 63)
							local nlo: number = if rn2 == 31 then 0 else xLo[rn2 + 1]
							local nhi: number = if rn2 == 31 then 0 else xHi[rn2 + 1]
							if s == 0 then
								xLo[rd2 + 1], xHi[rd2 + 1] = nlo, nhi
							elseif s < 32 then
								local rs: number = 32 - s
								xLo[rd2 + 1] = bor(rshift(nlo, s), lshift(nhi, rs))
								xHi[rd2 + 1] = bor(rshift(nhi, s), lshift(nlo, rs))
							elseif s == 32 then
								xLo[rd2 + 1], xHi[rd2 + 1] = nhi, nlo
							else
								local s2: number = s - 32
								local rs: number = 32 - s2
								xLo[rd2 + 1] = bor(rshift(nhi, s2), lshift(nlo, rs))
								xHi[rd2 + 1] = bor(rshift(nlo, s2), lshift(nhi, rs))
							end
						end
						curPc += 2
					end
				elseif op == 169 then
					-- OP_SUPER_TST_BCC: `ANDS/TST` (ra==0 imm, ra==1 reg) + `B.<cc> target`
					execIntOp(cpu, if ra == 0 then 39 else 40, rd, rn, rm, 0, aux, immLo, immHi)
					if evalCondCode(cpu, buffer.readu8(code, off2 + 2)) then
						curPc = buffer.readu32(code, off2 + 8)
					else
						curPc += 2
					end
				elseif op == 170 then
					-- OP_SUPER_ADD_ROR_64: `ADD Xd, Xn, Xm` + `ROR Xd2, Xn2, #imm`
					if rd < 31 then
						local nlo: number = if rn == 31 then 0 else xLo[rn + 1]
						local nhi: number = if rn == 31 then 0 else xHi[rn + 1]
						local mlo: number = if rm == 31 then 0 else xLo[rm + 1]
						local mhi: number = if rm == 31 then 0 else xHi[rm + 1]
						local slo: number = nlo + mlo
						if slo >= TWO32 then
							xLo[rd + 1] = slo - TWO32
							xHi[rd + 1] = (nhi + mhi + 1) % TWO32
						else
							xLo[rd + 1] = slo
							xHi[rd + 1] = (nhi + mhi) % TWO32
						end
					end
					local rd2: number = buffer.readu8(code, off2 + 2)
					if rd2 < 31 then
						local rn2: number = buffer.readu8(code, off2 + 3)
						local s: number = band(buffer.readu32(code, off2 + 8), 63)
						local nlo: number = if rn2 == 31 then 0 else xLo[rn2 + 1]
						local nhi: number = if rn2 == 31 then 0 else xHi[rn2 + 1]
						if s == 0 then
							xLo[rd2 + 1], xHi[rd2 + 1] = nlo, nhi
						elseif s < 32 then
							local rs: number = 32 - s
							xLo[rd2 + 1] = bor(rshift(nlo, s), lshift(nhi, rs))
							xHi[rd2 + 1] = bor(rshift(nhi, s), lshift(nlo, rs))
						elseif s == 32 then
							xLo[rd2 + 1], xHi[rd2 + 1] = nhi, nlo
						else
							local s2: number = s - 32
							local rs: number = 32 - s2
							xLo[rd2 + 1] = bor(rshift(nhi, s2), lshift(nlo, rs))
							xHi[rd2 + 1] = bor(rshift(nlo, s2), lshift(nhi, rs))
						end
					end
					curPc += 2
				else
					-- OP_SUPER_ROR_EOR_64 (171): `ROR Xd, Xn, #imm` + `EOR Xd2, Xn2, Xm2`
					if rd < 31 then
						local s: number = band(immLo, 63)
						local nlo: number = if rn == 31 then 0 else xLo[rn + 1]
						local nhi: number = if rn == 31 then 0 else xHi[rn + 1]
						if s == 0 then
							xLo[rd + 1], xHi[rd + 1] = nlo, nhi
						elseif s < 32 then
							local rs: number = 32 - s
							xLo[rd + 1] = bor(rshift(nlo, s), lshift(nhi, rs))
							xHi[rd + 1] = bor(rshift(nhi, s), lshift(nlo, rs))
						elseif s == 32 then
							xLo[rd + 1], xHi[rd + 1] = nhi, nlo
						else
							local s2: number = s - 32
							local rs: number = 32 - s2
							xLo[rd + 1] = bor(rshift(nhi, s2), lshift(nlo, rs))
							xHi[rd + 1] = bor(rshift(nlo, s2), lshift(nhi, rs))
						end
					end
					local rd2: number = buffer.readu8(code, off2 + 2)
					if rd2 < 31 then
						local rn2: number = buffer.readu8(code, off2 + 3)
						local rm2: number = buffer.readu8(code, off2 + 4)
						local nlo: number = if rn2 == 31 then 0 else xLo[rn2 + 1]
						local nhi: number = if rn2 == 31 then 0 else xHi[rn2 + 1]
						local mlo: number = if rm2 == 31 then 0 else xLo[rm2 + 1]
						local mhi: number = if rm2 == 31 then 0 else xHi[rm2 + 1]
						xLo[rd2 + 1] = bxor(nlo, mlo)
						xHi[rd2 + 1] = bxor(nhi, mhi)
					end
					curPc += 2
				end
			elseif op < 176 or op == 181 then
				-- OP_SUPER 172..175 (v1.3) + 181 OP_SUPER_ADD_IMM_LDR (v1.5)
				curPc = execSuperV13(cpu, xLo, xHi, memBuf, arenaBaseLo, memSize, code, off2, op, rd, rn, rm, ra, aux, immLo, immHi, curPc)
			elseif op < 179 then
				if op == 176 then
					-- OP_SUPER_LDR_RET (v1.4): unindexed `LDR W/X` + `RET`
					execFastLdrOrStr(cpu, xLo, xHi, memBuf, arenaBaseLo, memSize, false, rd, rn, rm, ra, aux, immLo, immHi)
				elseif op == 177 then
					-- OP_SUPER_MOV_IMM_RET (v1.4): `MOV_IMM64 W/X` + `RET`
					if rd < 31 then
						xLo[rd + 1] = immLo
						xHi[rd + 1] = if aux == 1 then 0 else immHi
					end
				else
					-- OP_SUPER_STR_RET (178, v1.4): unindexed `STR W/X` + `RET`
					execFastLdrOrStr(cpu, xLo, xHi, memBuf, arenaBaseLo, memSize, true, rd, rn, rm, ra, aux, immLo, immHi)
				end
				if sp > baseSp then
					curPc = retStack[sp]
					sp -= 1
				else
					break
				end
			elseif op == 179 then
				-- OP_SUPER_LDR_BLR (v1.4): 64-bit `LDR Xd, [Xn, #imm]` + `BLR Xm` (C++ vtable virtual dispatch!)
				execFastLdrOrStr(cpu, xLo, xHi, memBuf, arenaBaseLo, memSize, false, rd, rn, rm, ra, aux, immLo, immHi)
				local rn2: number = buffer.readu8(code, off2 + 3)
				local lr2: number = buffer.readu32(code, off2 + 12)
				local tlo: number = if rn2 == 31 then 0 else xLo[rn2 + 1]
				local thi: number = if rn2 == 31 then 0 else xHi[rn2 + 1]
				if thi == 0 and tlo == icBlrRva then
					xLo[31] = lr2
					xHi[31] = 0
					cpu.indirectCallCount += 1
					sp += 1
					retStack[sp] = curPc + 2
					vm.coldCalls += 1
					if sp + 1 > vm.maxCallDepth then
						vm.maxCallDepth = sp + 1
					end
					curPc = icBlrPc
				else
					local coldPc: number? = if thi == 0 and fnTable[tlo] == nil then flatHashGet(entryHashBuf, entryHashMask, tlo) else nil
					if coldPc ~= nil then
						icBlrRva = tlo
						icBlrPc = coldPc
						xLo[31] = lr2
						xHi[31] = 0
						cpu.indirectCallCount += 1
						sp += 1
						retStack[sp] = curPc + 2
						vm.coldCalls += 1
						if sp + 1 > vm.maxCallDepth then
							vm.maxCallDepth = sp + 1
						end
						curPc = coldPc
					else
						vm.retSp = sp
						if thi == 0 and fnTable[tlo] ~= nil then
							vm.hotBridgeCalls += 1
						end
						AArch64Cpu.callIndirect(cpu, tlo, thi, lr2, 0)
						curPc += 2
					end
				end
			elseif op == 180 then
				-- OP_SUPER_MOV_REG_CALL_RVA (v1.5): `MOV W/X` (aux <= 1) + `BL targetRva` with 1-entry IC + AOT-Hot bridge
				if rd < 31 then
					if aux == 1 then
						xLo[rd + 1] = if rn == 31 then 0 else xLo[rn + 1]
						xHi[rd + 1] = if rn == 31 then 0 else xHi[rn + 1]
					else
						xLo[rd + 1] = if rn == 31 then 0 else xLo[rn + 1]
						xHi[rd + 1] = 0
					end
				end
				local tRva: number = buffer.readu32(code, off2 + 8)
				local lr2: number = buffer.readu32(code, off2 + 12)
				xLo[31] = lr2
				xHi[31] = 0
				if tRva == icCallRva then
					sp += 1
					retStack[sp] = curPc + 2
					vm.coldCalls += 1
					if sp + 1 > vm.maxCallDepth then
						vm.maxCallDepth = sp + 1
					end
					curPc = icCallPc
				else
					local hotFn: ((CpuState) -> ())? = fnTable[tRva]
					if hotFn ~= nil then
						vm.hotBridgeCalls += 1
						vm.retSp = sp
						hotFn(cpu)
						curPc += 2
					else
						local calleePc: number? = flatHashGet(entryHashBuf, entryHashMask, tRva)
						if calleePc == nil then
							vm.uopsExecuted += steps
							vm.retSp = baseSp
							error(string.format("FAIL_CLOSED_UOP_UNRESOLVED_CALL: target=0x%08X", tRva))
						end
						icCallRva = tRva
						icCallPc = calleePc
						sp += 1
						retStack[sp] = curPc + 2
						vm.coldCalls += 1
						if sp + 1 > vm.maxCallDepth then
							vm.maxCallDepth = sp + 1
						end
						curPc = calleePc
					end
				end
			else
				vm.uopsExecuted += steps - 1
				vm.superOpsExecuted += superCount - 1
				vm.retSp = baseSp
				error(string.format("FAIL_CLOSED_UOP_UNKNOWN_SUPER_OP: %d", op))
			end
		elseif op < 32 then
			-- Family 2: Control Flow & System (inline for maximum speed)
			if op == 0 then
				curPc += 1
			elseif op == 1 then
				curPc = immLo
			elseif op == 2 then
				if evalCondCode(cpu, rd) then
					curPc = immLo
				else
					curPc += 1
				end
			elseif op == 3 then
				-- OP_CBZ
				local isZero: boolean
				if btest(aux, 1) then
					local lo: number, hi: number = getX(cpu, rn)
					isZero = lo == 0 and hi == 0
				else
					isZero = getW(cpu, rn) == 0
				end
				curPc = if isZero then immLo else curPc + 1
			elseif op == 4 then
				-- OP_CBNZ
				local isNonZero: boolean
				if btest(aux, 1) then
					local lo: number, hi: number = getX(cpu, rn)
					isNonZero = lo ~= 0 or hi ~= 0
				else
					isNonZero = getW(cpu, rn) ~= 0
				end
				curPc = if isNonZero then immLo else curPc + 1
			elseif op == 5 or op == 6 then
				-- OP_TBZ (5) / OP_TBNZ (6)
				local bitPos: number = aux
				local isSet: boolean
				if bitPos < 32 then
					isSet = btest(getW(cpu, rn), lshift(1, bitPos))
				else
					local _lo: number, hi: number = getX(cpu, rn)
					isSet = btest(hi, lshift(1, bitPos - 32))
				end
				local take: boolean = if op == 5 then (not isSet) else isSet
				curPc = if take then immLo else curPc + 1
			elseif op == 7 then
				-- OP_CALL_RVA (`BL targetRva`) with v1.3 1-entry cold inline cache
				xLo[31] = immHi
				xHi[31] = 0
				if immLo == icCallRva then
					sp += 1
					retStack[sp] = curPc + 1
					vm.coldCalls += 1
					if sp + 1 > vm.maxCallDepth then
						vm.maxCallDepth = sp + 1
					end
					curPc = icCallPc
				else
					local hotFn: ((CpuState) -> ())? = fnTable[immLo]
					if hotFn ~= nil then
						vm.hotBridgeCalls += 1
						vm.retSp = sp
						hotFn(cpu)
						curPc += 1
					else
						local calleePc: number? = flatHashGet(entryHashBuf, entryHashMask, immLo)
						if calleePc == nil then
							vm.uopsExecuted += steps
							vm.retSp = baseSp
							error(string.format("FAIL_CLOSED_UOP_UNRESOLVED_CALL: target=0x%08X", immLo))
						end
						icCallRva = immLo
						icCallPc = calleePc
						sp += 1
						retStack[sp] = curPc + 1
						vm.coldCalls += 1
						if sp + 1 > vm.maxCallDepth then
							vm.maxCallDepth = sp + 1
						end
						curPc = calleePc
					end
				end
			elseif op == 8 then
				-- OP_TAIL_RVA (external tail-`B targetRva`, preserves caller `X30`)
				local hotFn: ((CpuState) -> ())? = fnTable[immLo]
				if hotFn ~= nil then
					vm.hotBridgeCalls += 1
					vm.retSp = sp
					hotFn(cpu)
					if sp > baseSp then
						curPc = retStack[sp]
						sp -= 1
					else
						break
					end
				else
					local calleePc: number? = flatHashGet(entryHashBuf, entryHashMask, immLo)
					if calleePc == nil then
						vm.uopsExecuted += steps
						vm.retSp = baseSp
						error(string.format("FAIL_CLOSED_UOP_UNRESOLVED_TAIL: target=0x%08X", immLo))
					end
					vm.coldCalls += 1
					curPc = calleePc
				end
			elseif op == 9 then
				-- OP_BLR (`BLR rn`) — v1.3 1-entry cold inline cache + zero-recursion retStack + AOT-Hot bridge
				local tlo: number = if rn == 31 then 0 else xLo[rn + 1]
				local thi: number = if rn == 31 then 0 else xHi[rn + 1]
				if thi == 0 and tlo == icBlrRva then
					xLo[31] = immHi
					xHi[31] = 0
					cpu.indirectCallCount += 1
					sp += 1
					retStack[sp] = curPc + 1
					vm.coldCalls += 1
					if sp + 1 > vm.maxCallDepth then
						vm.maxCallDepth = sp + 1
					end
					curPc = icBlrPc
				else
					local calleePc: number? = if thi == 0 and fnTable[tlo] == nil then flatHashGet(entryHashBuf, entryHashMask, tlo) else nil
					if calleePc ~= nil then
						icBlrRva = tlo
						icBlrPc = calleePc
						xLo[31] = immHi
						xHi[31] = 0
						cpu.indirectCallCount += 1
						sp += 1
						retStack[sp] = curPc + 1
						vm.coldCalls += 1
						if sp + 1 > vm.maxCallDepth then
							vm.maxCallDepth = sp + 1
						end
						curPc = calleePc
					else
						vm.retSp = sp
						if thi == 0 and fnTable[tlo] ~= nil then
							vm.hotBridgeCalls += 1
						end
						AArch64Cpu.callIndirect(cpu, tlo, thi, immHi, 0)
						curPc += 1
					end
				end
			elseif op == 10 then
				-- OP_BR (`BR rn`: intra-FDE switch jump-table OR external indirect tail-call)
				local tlo: number, thi: number = getX(cpu, rn)
				local jtPc: number? = if thi == 0 and aux == 1 then flatHashGet(pcHashBuf, pcHashMask, tlo) else nil
				if jtPc ~= nil then
					cpu.jumpTableDispatchCount += 1
					curPc = jtPc
				else
					vm.retSp = sp
					if thi == 0 and fnTable[tlo] ~= nil then
						vm.hotBridgeCalls += 1
					end
					AArch64Cpu.tailCallIndirect(cpu, tlo, thi)
					if sp > baseSp then
						curPc = retStack[sp]
						sp -= 1
					else
						break
					end
				end
			elseif op == 11 then
				-- OP_RET
				if sp > baseSp then
					curPc = retStack[sp]
					sp -= 1
				else
					break
				end
			elseif op == 12 then
				-- OP_PLT_HLE (direct pre-resolved HLE symbol call)
				vm.hotBridgeCalls += 1
				if rd == 0 then
					setX(cpu, 30, immHi, 0)
				end
				vm.retSp = sp
				execPltHle(vm, cpu, aux, immLo)
				if rd == 1 then
					if sp > baseSp then
						curPc = retStack[sp]
						sp -= 1
					else
						break
					end
				else
					curPc += 1
				end
			elseif op == 13 then
				-- OP_TRAP
				vm.uopsExecuted += steps
				vm.retSp = baseSp
				if aux == 0 then
					AArch64Cpu.trapBrk(cpu, immHi, immLo)
				elseif aux == 1 then
					AArch64Cpu.nativeAssertTrap(cpu, immLo, "uop_vm_trap")
				else
					AArch64Cpu.stackChkFailTrap(cpu, immLo)
				end
				return
			elseif op == 14 then
				-- OP_SYS_REG
				if aux == 0 then
					setX(cpu, rd, cpu.tpidrEl0Lo, cpu.tpidrEl0Hi)
				elseif aux == 1 then
					setX(cpu, rd, cpu.fpsrLo, 0)
				elseif aux == 2 then
					local lo: number, _hi: number = getX(cpu, rn)
					cpu.fpsrLo = lo
				elseif aux == 3 then
					setX(cpu, rd, lshift(AArch64Cpu.getNzcvMask(cpu), 28), 0)
				else
					local lo: number, _hi: number = getX(cpu, rn)
					AArch64Cpu.setNzcvMask(cpu, rshift(lo, 28))
				end
				curPc += 1
			else
				vm.uopsExecuted += steps
				vm.retSp = baseSp
				error(string.format("FAIL_CLOSED_UOP_UNKNOWN_CTRL_OP: %d", op))
			end
		elseif op < 64 then
			-- Family 0: Core Integer / ALU hot-op inline fast paths + static fallback
			if op == 32 then
				if rd < 31 then
					xLo[rd + 1] = immLo
					xHi[rd + 1] = if aux == 1 then 0 else immHi
				end
			elseif op == 34 and aux <= 1 then
				if rd < 31 then
					if aux == 1 then
						xLo[rd + 1] = if rn == 31 then 0 else xLo[rn + 1]
						xHi[rd + 1] = if rn == 31 then 0 else xHi[rn + 1]
					else
						xLo[rd + 1] = if rn == 31 then 0 else xLo[rn + 1]
						xHi[rd + 1] = 0
					end
				end
			elseif op == 37 and aux == 1 then
				-- Hot unshifted 64-bit `ADD Xd, Xn, Xm`
				if rd < 31 then
					local nlo: number = if rn == 31 then 0 else xLo[rn + 1]
					local nhi: number = if rn == 31 then 0 else xHi[rn + 1]
					local mlo: number = if rm == 31 then 0 else xLo[rm + 1]
					local mhi: number = if rm == 31 then 0 else xHi[rm + 1]
					local slo: number = nlo + mlo
					if slo >= TWO32 then
						slo -= TWO32
						xLo[rd + 1] = slo
						xHi[rd + 1] = (nhi + mhi + 1) % TWO32
					else
						xLo[rd + 1] = slo
						xHi[rd + 1] = (nhi + mhi) % TWO32
					end
				end
			elseif op == 35 and aux == 1 then
				-- Hot 64-bit `ADD Xd, Xn, #imm`
				if rd < 31 then
					local nlo: number = if rn == 31 then 0 else xLo[rn + 1]
					local nhi: number = if rn == 31 then 0 else xHi[rn + 1]
					local slo: number = nlo + immLo
					if slo >= TWO32 then
						slo -= TWO32
						xLo[rd + 1] = slo
						xHi[rd + 1] = (nhi + immHi + 1) % TWO32
					else
						xLo[rd + 1] = slo
						xHi[rd + 1] = (nhi + immHi) % TWO32
					end
				end
			elseif op == 35 and aux == 0 then
				if rd < 31 then
					xLo[rd + 1] = ((if rn == 31 then 0 else xLo[rn + 1]) + immLo) % TWO32
					xHi[rd + 1] = 0
				end
			elseif op == 40 and aux == 9 then
				-- Hot unshifted 64-bit `EOR Xd, Xn, Xm`
				if rd < 31 then
					local nlo: number = if rn == 31 then 0 else xLo[rn + 1]
					local nhi: number = if rn == 31 then 0 else xHi[rn + 1]
					local mlo: number = if rm == 31 then 0 else xLo[rm + 1]
					local mhi: number = if rm == 31 then 0 else xHi[rm + 1]
					xLo[rd + 1] = bxor(nlo, mlo)
					xHi[rd + 1] = bxor(nhi, mhi)
				end
			elseif op == 40 and (aux == 1 or aux == 5) then
				-- Hot unshifted 64-bit `AND` (1) / `ORR` (5)
				if rd < 31 then
					local nlo: number = if rn == 31 then 0 else xLo[rn + 1]
					local nhi: number = if rn == 31 then 0 else xHi[rn + 1]
					local mlo: number = if rm == 31 then 0 else xLo[rm + 1]
					local mhi: number = if rm == 31 then 0 else xHi[rm + 1]
					if aux == 1 then
						xLo[rd + 1] = band(nlo, mlo)
						xHi[rd + 1] = band(nhi, mhi)
					else
						xLo[rd + 1] = bor(nlo, mlo)
						xHi[rd + 1] = bor(nhi, mhi)
					end
				end
			elseif op == 44 and aux == 15 then
				-- Hot 64-bit `ROR Xd, Xn, #imm`
				if rd < 31 then
					local nlo: number = if rn == 31 then 0 else xLo[rn + 1]
					local nhi: number = if rn == 31 then 0 else xHi[rn + 1]
					local s: number = band(immLo, 63)
					if s == 0 then
						xLo[rd + 1], xHi[rd + 1] = nlo, nhi
					elseif s < 32 then
						local rs: number = 32 - s
						xLo[rd + 1] = bor(rshift(nlo, s), lshift(nhi, rs))
						xHi[rd + 1] = bor(rshift(nhi, s), lshift(nlo, rs))
					elseif s == 32 then
						xLo[rd + 1], xHi[rd + 1] = nhi, nlo
					else
						local s2: number = s - 32
						local rs: number = 32 - s2
						xLo[rd + 1] = bor(rshift(nhi, s2), lshift(nlo, rs))
						xHi[rd + 1] = bor(rshift(nlo, s2), lshift(nhi, rs))
					end
				end
			else
				execIntOp(cpu, op, rd, rn, rm, ra, aux, immLo, immHi)
			end
			curPc += 1
		elseif op < 96 then
			-- Family 1: Memory (arena fast-path for base+imm LDR/STR X [aux=8] & W [aux=6] + static fallback)
			if op == 64 and aux == 8 then
				local bLo: number = if rn == 31 then cpu.spLo else xLo[rn + 1]
				local disp: number = if immLo >= 0x80000000 then immLo - TWO32 else immLo
				local addr: number = bLo + disp
				local mo: number = addr - arenaBaseLo
				if mo >= 0 and mo + 8 <= memSize and addr < TWO32 then
					if rd < 31 then
						xLo[rd + 1] = buffer.readu32(memBuf, mo)
						xHi[rd + 1] = buffer.readu32(memBuf, mo + 4)
					end
				else
					execMemOp(cpu, op, rd, rn, rm, ra, aux, immLo, immHi)
				end
			elseif op == 64 and aux == 6 then
				local bLo: number = if rn == 31 then cpu.spLo else xLo[rn + 1]
				local disp: number = if immLo >= 0x80000000 then immLo - TWO32 else immLo
				local addr: number = bLo + disp
				local mo: number = addr - arenaBaseLo
				if mo >= 0 and mo + 4 <= memSize and addr < TWO32 then
					if rd < 31 then
						xLo[rd + 1] = buffer.readu32(memBuf, mo)
						xHi[rd + 1] = 0
					end
				else
					execMemOp(cpu, op, rd, rn, rm, ra, aux, immLo, immHi)
				end
			elseif op == 65 and aux == 8 then
				local bLo: number = if rn == 31 then cpu.spLo else xLo[rn + 1]
				local disp: number = if immLo >= 0x80000000 then immLo - TWO32 else immLo
				local addr: number = bLo + disp
				local mo: number = addr - arenaBaseLo
				if mo >= 0 and mo + 8 <= memSize and addr < TWO32 then
					buffer.writeu32(memBuf, mo, if rd == 31 then 0 else xLo[rd + 1])
					buffer.writeu32(memBuf, mo + 4, if rd == 31 then 0 else xHi[rd + 1])
				else
					execMemOp(cpu, op, rd, rn, rm, ra, aux, immLo, immHi)
				end
			elseif op == 65 and aux == 6 then
				local bLo: number = if rn == 31 then cpu.spLo else xLo[rn + 1]
				local disp: number = if immLo >= 0x80000000 then immLo - TWO32 else immLo
				local addr: number = bLo + disp
				local mo: number = addr - arenaBaseLo
				if mo >= 0 and mo + 4 <= memSize and addr < TWO32 then
					buffer.writeu32(memBuf, mo, if rd == 31 then 0 else xLo[rd + 1])
				else
					execMemOp(cpu, op, rd, rn, rm, ra, aux, immLo, immHi)
				end
			else
				execMemOp(cpu, op, rd, rn, rm, ra, aux, immLo, immHi)
			end
			curPc += 1
		elseif op < 128 then
			-- Family 3: Scalar IEEE-754 FP32 / FP64 / FP16 (static direct call)
			execFpOp(cpu, op, rd, rn, rm, ra, aux, immLo, immHi)
			curPc += 1
		elseif op < 160 then
			-- Family 4: ASIMD NEON128 (static direct call)
			execNeonDispatch(cpu, op, rd, rn, rm, ra, aux, immLo, immHi)
			curPc += 1
		else
			vm.uopsExecuted += steps
			vm.retSp = baseSp
			error(string.format("FAIL_CLOSED_UOP_UNKNOWN_FAMILY_OP: %d", op))
		end
	end

	vm.uopsExecuted += steps
	vm.superOpsExecuted += superCount
	vm.retSp = baseSp
end

return UopVm
