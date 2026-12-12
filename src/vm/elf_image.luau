--!strict
--!native
--!optimize 2

--[[
	src/vm/elf_image.luau
	Deterministic static segment & binary constant-table loader for `LinearMemory`.
	Mounts normalized ELF RVAs (`.rodata`, `.data.rel.ro`, `.data`, `.text`-embedded
	constant pools, and zero-initialized `.bss` spans) as exact `u32`/`u64` words or
	raw byte slices while enforcing strict bounds and stack-isolation invariants.
]]

local Memory = require("./memory")
local Int64 = require("./int64")
type LinearMemory = Memory.LinearMemory

export type SegmentSpec = {
	name: string,
	rvaOffset: number,
	byteLength: number,
}

export type RelativeRelocation = {
	rOffset: number,
	addendLo: number,
	addendHi: number,
}

local ElfImage = {}

local function alignUp16(n: number): number
	local rem: number = n % 16
	return if rem == 0 then n else n + (16 - rem)
end

function ElfImage.createModuleMemory(staticSpanBytes: number, stackBytes: number): LinearMemory
	if staticSpanBytes < 0 or stackBytes < 16 then
		error("Invalid staticSpanBytes or stackBytes for module LinearMemory")
	end
	local alignedStatic: number = alignUp16(staticSpanBytes)
	local alignedStack: number = alignUp16(stackBytes)
	local total: number = alignedStatic + alignedStack
	return Memory.createLinear(total, alignedStatic, total)
end

function ElfImage.validateStaticRange(mem: LinearMemory, destOff: number, byteLen: number)
	if destOff < 0 or byteLen < 0 then
		error("Negative offset or length in ElfImage static mount")
	end
	local endOff: number = destOff + byteLen
	if endOff > mem.size then
		error("ElfImage static mount exceeds LinearMemory capacity")
	end
	-- When a dedicated downward-growing stack region [stackLimit, stackBase) is configured
	-- above static memory (`stackLimit > 0`), forbid static mounts from overlapping it.
	if mem.stackLimit > 0 and destOff < mem.stackBase and endOff > mem.stackLimit then
		error("ElfImage static mount overlaps reserved AAPCS64 stack region")
	end
end

function ElfImage.zeroRegion(mem: LinearMemory, destOff: number, byteLen: number): number
	ElfImage.validateStaticRange(mem, destOff, byteLen)
	if byteLen > 0 then
		buffer.fill(mem.buf, destOff, 0, byteLen)
	end
	return byteLen
end

function ElfImage.mountBuffer(
	mem: LinearMemory,
	destOff: number,
	src: buffer,
	srcOff: number?,
	byteLen: number?
): number
	local sOff: number = if srcOff ~= nil then srcOff else 0
	local sLen: number = if byteLen ~= nil then byteLen else (buffer.len(src) - sOff)
	if sOff < 0 or sLen < 0 or sOff + sLen > buffer.len(src) then
		error("Source buffer slice out of bounds in ElfImage.mountBuffer")
	end
	ElfImage.validateStaticRange(mem, destOff, sLen)
	if sLen > 0 then
		buffer.copy(mem.buf, destOff, src, sOff, sLen)
	end
	return sLen
end

function ElfImage.mountU32Words(mem: LinearMemory, destOff: number, words: { number }): number
	local nWords: number = #words
	local byteLen: number = nWords * 4
	ElfImage.validateStaticRange(mem, destOff, byteLen)
	local buf: buffer = mem.buf
	for i = 1, nWords do
		buffer.writeu32(buf, destOff + (i - 1) * 4, words[i])
	end
	return byteLen
end

function ElfImage.mountU64Pairs(mem: LinearMemory, destOff: number, flatLoHiWords: { number }): number
	local nWords: number = #flatLoHiWords
	if nWords % 2 ~= 0 then
		error("ElfImage.mountU64Pairs requires an even count of (lo, hi) u32 words")
	end
	local byteLen: number = (nWords // 2) * 8
	ElfImage.validateStaticRange(mem, destOff, byteLen)
	local buf: buffer = mem.buf
	local outPos: number = destOff
	local i: number = 1
	while i <= nWords do
		buffer.writeu32(buf, outPos, flatLoHiWords[i])
		buffer.writeu32(buf, outPos + 4, flatLoHiWords[i + 1])
		outPos += 8
		i += 2
	end
	return byteLen
end

-- Applies ELF64 `R_AARCH64_RELATIVE` (type 1027) relocations `*(uint64_t*)(mem + rOffset) = baseBias + r_addend`
-- with strict 8-byte alignment, static-range bounds, and stack-isolation checks.
function ElfImage.applyRelativeRelocations(
	mem: LinearMemory,
	relocations: { RelativeRelocation },
	baseBiasLo: number?,
	baseBiasHi: number?
): number
	local bLo: number = if baseBiasLo ~= nil then baseBiasLo else 0
	local bHi: number = if baseBiasHi ~= nil then baseBiasHi else 0
	local buf: buffer = mem.buf
	local nRelocs: number = #relocations
	for i = 1, nRelocs do
		local rel: RelativeRelocation = relocations[i]
		local rOff: number = rel.rOffset
		if rOff % 8 ~= 0 then
			error("Unaligned R_AARCH64_RELATIVE target offset in ElfImage.applyRelativeRelocations")
		end
		ElfImage.validateStaticRange(mem, rOff, 8)
		local valLo: number, valHi: number = Int64.add64(bLo, bHi, rel.addendLo, rel.addendHi)
		Memory.writeu64(buf, rOff, valLo, valHi)
	end
	return nRelocs
end

-- Convenience flat-array loader `{ rOff0, addLo0, addHi0, rOff1, addLo1, addHi1, ... }`
function ElfImage.applyRelocationTable(
	mem: LinearMemory,
	flatTriples: { number },
	baseBiasLo: number?,
	baseBiasHi: number?
): number
	local nNums: number = #flatTriples
	if nNums % 3 ~= 0 then
		error("ElfImage.applyRelocationTable requires triples of (rOffset, addendLo, addendHi)")
	end
	local bLo: number = if baseBiasLo ~= nil then baseBiasLo else 0
	local bHi: number = if baseBiasHi ~= nil then baseBiasHi else 0
	local buf: buffer = mem.buf
	local applied: number = 0
	local i: number = 1
	while i <= nNums do
		local rOff: number = flatTriples[i]
		if rOff % 8 ~= 0 then
			error("Unaligned R_AARCH64_RELATIVE target offset in ElfImage.applyRelocationTable")
		end
		ElfImage.validateStaticRange(mem, rOff, 8)
		local valLo: number, valHi: number = Int64.add64(bLo, bHi, flatTriples[i + 1], flatTriples[i + 2])
		Memory.writeu64(buf, rOff, valLo, valHi)
		applied += 1
		i += 3
	end
	return applied
end

return ElfImage
