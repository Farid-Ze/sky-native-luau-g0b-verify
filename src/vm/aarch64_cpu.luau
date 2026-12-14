--!strict
--!native
--!optimize 2

--[[
	src/vm/aarch64_cpu.luau
	Deterministic [EKSAK 1:1] AArch64 Architectural CPU State Runtime backing the
	Static AArch64 -> Luau Auto-Lifter (`tools/lift_arm64_to_luau.py`).
	Delegates ALL 64-bit integer, IEEE-754 scalar FP, 128-bit ASIMD NEON, and linear-memory
	operations directly to `src/vm/{int64, float754, neon128, memory}.luau` with zero duplicated math.
]]

local Memory = require("./memory")
local Int64 = require("./int64")
local Float754 = require("./float754")
local Neon128 = require("./neon128")
local HeapAllocator = require("./heap_allocator")
local FmtParse = require("./fmt_parse")

type LinearMemory = Memory.LinearMemory
type Q128 = Neon128.Q128
type FmtHost = FmtParse.FmtHost
export type DeterministicHeap = HeapAllocator.DeterministicHeap
export type HeapStats = HeapAllocator.HeapStats

export type ForbiddenElfSpan = {
	startRva: number,
	endRva: number,
	reason: string,
}

export type AtExitEntry = {
	dtorRva: number,
	objVaLo: number,
	objVaHi: number,
	dsoHandleLo: number,
	dsoHandleHi: number,
}

export type CpuState = {
	xLo: { number },
	xHi: { number },
	spLo: number,
	spHi: number,
	q0: { number },
	q1: { number },
	q2: { number },
	q3: { number },
	n: boolean,
	z: boolean,
	c: boolean,
	v: boolean,
	mem: LinearMemory,
	memBuf: buffer,
	memSize: number,
	arenaBaseLo: number,
	heap: DeterministicHeap?,
	heapBuf: buffer?,
	heapBaseLo: number,
	heapSize: number,
	elfPages: { [number]: buffer },
	elfReadOnlyPages: { [number]: boolean },
	forbiddenElfSpans: { ForbiddenElfSpan },
	hasForbiddenSpans: boolean,
	tlbR0Page: number,
	tlbR0Buf: buffer?,
	tlbR1Page: number,
	tlbR1Buf: buffer?,
	tlbW0Page: number,
	tlbW0Buf: buffer?,
	tlbW1Page: number,
	tlbW1Buf: buffer?,
	tlbGen: number,
	tlbL2RPage: { number },
	tlbL2RBuf: { buffer? },
	tlbL2RGen: { number },
	tlbL2WPage: { number },
	tlbL2WBuf: { buffer? },
	tlbL2WGen: { number },
	tlbTrackStats: boolean,
	tlbHits: number,
	tlbMisses: number,
	hleCounts: { [string]: number },
	fnTable: { [number]: (CpuState) -> () },
	coldFallback: ((CpuState, number) -> boolean)?,
	indirectCallCount: number,
	tailCallIndirectCount: number,
	jumpTableDispatchCount: number,
	assertTrapCount: number,
	brkTrapCount: number,
	atexitStack: { AtExitEntry },
	strtokSavePtrLo: number,
	strtokSavePtrHi: number,
	tpidrEl0Lo: number,
	tpidrEl0Hi: number,
	fpsrLo: number,
	libmMounted: boolean,
	nothrowMounted: boolean,
	_fmtHost: FmtHost?,
}

local TWO32: number = Int64.TWO32
local PAGE_SIZE: number = 4096
local PAGE_MASK: number = 0xFFFFF000
local PAGE_OFF_MASK: number = 0xFFF

local AArch64Cpu = {}

-- ============================================================================
-- Architectural Register File & Stack State
-- ============================================================================

function AArch64Cpu.create(
	mem: LinearMemory,
	spInitLo: number?,
	spInitHi: number?,
	arenaBaseLo: number?
): CpuState
	local xLo: { number } = table.create(31, 0)
	local xHi: { number } = table.create(31, 0)
	local q0: { number } = table.create(32, 0)
	local q1: { number } = table.create(32, 0)
	local q2: { number } = table.create(32, 0)
	local q3: { number } = table.create(32, 0)
	local baseLo: number = if arenaBaseLo ~= nil then bit32.band(arenaBaseLo, 0xFFFFFFFF) else 0
	local spL: number = if spInitLo ~= nil
		then bit32.band(spInitLo, 0xFFFFFFFF)
		else bit32.band(baseLo + mem.stackBase, 0xFFFFFFFF)
	local spH: number = if spInitHi ~= nil then bit32.band(spInitHi, 0xFFFFFFFF) else 0
	return {
		xLo = xLo,
		xHi = xHi,
		spLo = spL,
		spHi = spH,
		q0 = q0,
		q1 = q1,
		q2 = q2,
		q3 = q3,
		n = false,
		z = false,
		c = false,
		v = false,
		mem = mem,
		memBuf = mem.buf,
		memSize = mem.size,
		arenaBaseLo = baseLo,
		heap = nil,
		heapBuf = nil,
		heapBaseLo = 0,
		heapSize = 0,
		elfPages = {},
		elfReadOnlyPages = {},
		forbiddenElfSpans = {},
		hasForbiddenSpans = false,
		tlbR0Page = -1,
		tlbR0Buf = nil,
		tlbR1Page = -1,
		tlbR1Buf = nil,
		tlbW0Page = -1,
		tlbW0Buf = nil,
		tlbW1Page = -1,
		tlbW1Buf = nil,
		tlbGen = 1,
		tlbL2RPage = table.create(256, -1),
		tlbL2RBuf = table.create(256) :: { buffer? },
		tlbL2RGen = table.create(256, 0),
		tlbL2WPage = table.create(256, -1),
		tlbL2WBuf = table.create(256) :: { buffer? },
		tlbL2WGen = table.create(256, 0),
		tlbTrackStats = false,
		tlbHits = 0,
		tlbMisses = 0,
		hleCounts = {},
		fnTable = {},
		coldFallback = nil,
		indirectCallCount = 0,
		tailCallIndirectCount = 0,
		jumpTableDispatchCount = 0,
		assertTrapCount = 0,
		brkTrapCount = 0,
		atexitStack = {},
		strtokSavePtrLo = 0,
		strtokSavePtrHi = 0,
		tpidrEl0Lo = 0x400F0000,
		tpidrEl0Hi = 0,
		fpsrLo = 0,
		libmMounted = false,
		nothrowMounted = false,
		_fmtHost = nil,
	}
end

function AArch64Cpu.resetRegisters(cpu: CpuState, spInitLo: number?, spInitHi: number?)
	local xLo: { number } = cpu.xLo
	local xHi: { number } = cpu.xHi
	local q0: { number } = cpu.q0
	local q1: { number } = cpu.q1
	local q2: { number } = cpu.q2
	local q3: { number } = cpu.q3
	for i = 1, 31 do
		xLo[i] = 0
		xHi[i] = 0
	end
	for i = 1, 32 do
		q0[i] = 0
		q1[i] = 0
		q2[i] = 0
		q3[i] = 0
	end
	cpu.spLo = if spInitLo ~= nil
		then bit32.band(spInitLo, 0xFFFFFFFF)
		else bit32.band(cpu.arenaBaseLo + cpu.mem.stackBase, 0xFFFFFFFF)
	cpu.spHi = if spInitHi ~= nil then bit32.band(spInitHi, 0xFFFFFFFF) else 0
	cpu.n = false
	cpu.z = false
	cpu.c = false
	cpu.v = false
	cpu.fpsrLo = 0
end

function AArch64Cpu.resetHleCounts(cpu: CpuState)
	table.clear(cpu.hleCounts)
end

function AArch64Cpu.getHleCount(cpu: CpuState, sym: string): number
	return cpu.hleCounts[sym] or 0
end

-- ============================================================================
-- Deterministic Coalescing Free-List Arena Heap Region (`[0x68000000, +size)`)
-- ============================================================================

function AArch64Cpu.setTlbTracking(cpu: CpuState, enabled: boolean)
	cpu.tlbTrackStats = enabled
end

function AArch64Cpu.resetTlbStats(cpu: CpuState, enableTracking: boolean?)
	cpu.tlbHits = 0
	cpu.tlbMisses = 0
	cpu.tlbTrackStats = if enableTracking ~= nil then enableTracking else true
end

function AArch64Cpu.getTlbStats(cpu: CpuState): (number, number)
	return cpu.tlbHits, cpu.tlbMisses
end

local function invalidateTlb(cpu: CpuState)
	cpu.tlbR0Page = -1
	cpu.tlbR0Buf = nil
	cpu.tlbR1Page = -1
	cpu.tlbR1Buf = nil
	cpu.tlbW0Page = -1
	cpu.tlbW0Buf = nil
	cpu.tlbW1Page = -1
	cpu.tlbW1Buf = nil
	cpu.tlbGen += 1
end

function AArch64Cpu.enableHeap(cpu: CpuState, heapSize: number?, baseLo: number?): DeterministicHeap
	local h: DeterministicHeap = HeapAllocator.create(heapSize, baseLo)
	cpu.heap = h
	cpu.heapBuf = h.buf
	cpu.heapBaseLo = h.baseLo
	cpu.heapSize = h.size
	return h
end

function AArch64Cpu.resetHeap(cpu: CpuState)
	local h: DeterministicHeap? = cpu.heap
	if h == nil then
		error("FAIL_CLOSED_HEAP_NOT_ENABLED: resetHeap called without enabled heap")
	end
	HeapAllocator.reset(h)
end

function AArch64Cpu.getHeapStats(cpu: CpuState): HeapStats
	local h: DeterministicHeap? = cpu.heap
	if h == nil then
		error("FAIL_CLOSED_HEAP_NOT_ENABLED: getHeapStats called without enabled heap")
	end
	return HeapAllocator.getStats(h)
end

function AArch64Cpu.heapAlloc(cpu: CpuState, size: number, align: number?, zeroFill: boolean?): number
	local h: DeterministicHeap? = cpu.heap
	if h == nil then
		error("FAIL_CLOSED_HEAP_NOT_ENABLED: heapAlloc called without enabled heap")
	end
	local effAlign: number = if align ~= nil then align else HeapAllocator.MIN_ALIGN
	local zf: boolean = if zeroFill ~= nil then zeroFill else false
	return HeapAllocator.allocRaw(h, size, 0, effAlign, zf)
end

function AArch64Cpu.heapFree(cpu: CpuState, ptrLo: number, ptrHi: number?)
	local h: DeterministicHeap? = cpu.heap
	if h == nil then
		error("FAIL_CLOSED_HEAP_NOT_ENABLED: heapFree called without enabled heap")
	end
	HeapAllocator.freeRaw(h, ptrLo, if ptrHi ~= nil then ptrHi else 0)
end

function AArch64Cpu.readHeapBytes(cpu: CpuState, ptrLo: number, byteLen: number): buffer
	local h: DeterministicHeap? = cpu.heap
	if h == nil then
		error("FAIL_CLOSED_HEAP_NOT_ENABLED: readHeapBytes called without enabled heap")
	end
	return HeapAllocator.readBytes(h, ptrLo, byteLen)
end

-- ============================================================================
-- Fail-Closed Indirect Control-Flow Runtime (`BLR`, External Tail-`BR`, Jump-Table `BR`)
-- ============================================================================

function AArch64Cpu.registerFunction(cpu: CpuState, rva: number, fn: (CpuState) -> ())
	cpu.fnTable[bit32.band(rva, 0xFFFFFFFF)] = fn
end

function AArch64Cpu.registerFunctions(cpu: CpuState, fnMap: { [number]: (CpuState) -> () })
	for rva, fn in fnMap do
		cpu.fnTable[bit32.band(rva, 0xFFFFFFFF)] = fn
	end
end

function AArch64Cpu.setColdFallback(cpu: CpuState, fn: ((CpuState, number) -> boolean)?)
	cpu.coldFallback = fn
end

function AArch64Cpu.resetIndirectCounters(cpu: CpuState)
	cpu.indirectCallCount = 0
	cpu.tailCallIndirectCount = 0
	cpu.jumpTableDispatchCount = 0
end

function AArch64Cpu.getIndirectCounts(cpu: CpuState): (number, number, number)
	return cpu.indirectCallCount, cpu.tailCallIndirectCount, cpu.jumpTableDispatchCount
end

-- ============================================================================
-- Fail-Closed External `.got` Span Guardrails & Cold-Path Native Assert Traps
-- ============================================================================

function AArch64Cpu.registerForbiddenElfSpan(cpu: CpuState, startRva: number, endRva: number, reason: string)
	local s: number = bit32.band(startRva, 0xFFFFFFFF)
	local e: number = bit32.band(endRva, 0xFFFFFFFF)
	if e <= s then
		error(string.format("FAIL_CLOSED_INVALID_FORBIDDEN_SPAN: [0x%08X..0x%08X)", s, e))
	end
	local spans: { ForbiddenElfSpan } = cpu.forbiddenElfSpans
	for i = 1, #spans do
		local cur: ForbiddenElfSpan = spans[i]
		if cur.startRva == s and cur.endRva == e then
			return
		end
	end
	table.insert(spans, {
		startRva = s,
		endRva = e,
		reason = reason,
	})
	cpu.hasForbiddenSpans = true
	invalidateTlb(cpu)
end

function AArch64Cpu.clearForbiddenElfSpans(cpu: CpuState)
	table.clear(cpu.forbiddenElfSpans)
	cpu.hasForbiddenSpans = false
	invalidateTlb(cpu)
end

function AArch64Cpu.resetAssertTrapCount(cpu: CpuState)
	cpu.assertTrapCount = 0
end

function AArch64Cpu.getAssertTrapCount(cpu: CpuState): number
	return cpu.assertTrapCount
end

function AArch64Cpu.nativeAssertTrap(cpu: CpuState, trapVa: number, kind: string)
	cpu.assertTrapCount += 1
	error(string.format("FAIL_CLOSED_NATIVE_ASSERT_TRAP: %s @ 0x%08X", kind, bit32.band(trapVa, 0xFFFFFFFF)))
end

function AArch64Cpu.callIndirect(
	cpu: CpuState,
	targetLo: number,
	targetHi: number,
	retPcLo: number,
	retPcHi: number
)
	local hi: number = bit32.band(targetHi, 0xFFFFFFFF)
	local lo: number = bit32.band(targetLo, 0xFFFFFFFF)
	if hi ~= 0 then
		error(string.format("FAIL_CLOSED_UNREGISTERED_INDIRECT_TARGET: non-zero upper32 target=0x%08X_%08X", hi, lo))
	end
	local fn: ((CpuState) -> ())? = cpu.fnTable[lo]
	if fn ~= nil then
		AArch64Cpu.setX(cpu, 30, retPcLo, retPcHi)
		cpu.indirectCallCount += 1
		fn(cpu)
		return
	end
	local cb: ((CpuState, number) -> boolean)? = cpu.coldFallback
	if cb ~= nil then
		AArch64Cpu.setX(cpu, 30, retPcLo, retPcHi)
		cpu.indirectCallCount += 1
		if cb(cpu, lo) then
			return
		end
	end
	error(string.format("FAIL_CLOSED_UNREGISTERED_INDIRECT_TARGET: target=0x%08X", lo))
end

function AArch64Cpu.tailCallIndirect(cpu: CpuState, targetLo: number, targetHi: number)
	local hi: number = bit32.band(targetHi, 0xFFFFFFFF)
	local lo: number = bit32.band(targetLo, 0xFFFFFFFF)
	if hi ~= 0 then
		error(
			string.format(
				"FAIL_CLOSED_UNREGISTERED_INDIRECT_TAIL_TARGET: non-zero upper32 target=0x%08X_%08X",
				hi,
				lo
			)
		)
	end
	local fn: ((CpuState) -> ())? = cpu.fnTable[lo]
	if fn ~= nil then
		-- Architectural ARMv8 tail-call `BR`: caller `X30` (LR) MUST remain untouched!
		cpu.tailCallIndirectCount += 1
		fn(cpu)
		return
	end
	local cb: ((CpuState, number) -> boolean)? = cpu.coldFallback
	if cb ~= nil then
		-- Architectural ARMv8 tail-call `BR`: caller `X30` (LR) MUST remain untouched!
		cpu.tailCallIndirectCount += 1
		if cb(cpu, lo) then
			return
		end
	end
	error(string.format("FAIL_CLOSED_UNREGISTERED_INDIRECT_TAIL_TARGET: target=0x%08X", lo))
end

function AArch64Cpu.resolveJumpTableTarget(
	cpu: CpuState,
	targetLo: number,
	targetHi: number,
	bbByRva: { [number]: number }
): number
	local hi: number = bit32.band(targetHi, 0xFFFFFFFF)
	local lo: number = bit32.band(targetLo, 0xFFFFFFFF)
	if hi ~= 0 then
		error(string.format("FAIL_CLOSED_INVALID_JUMP_TABLE_TARGET: non-zero upper32 target=0x%08X_%08X", hi, lo))
	end
	local bb: number? = bbByRva[lo]
	if bb == nil then
		error(string.format("FAIL_CLOSED_INVALID_JUMP_TABLE_TARGET: target=0x%08X", lo))
	end
	cpu.jumpTableDispatchCount += 1
	return bb
end

-- ============================================================================
-- Sparse 4 KiB Real-RVA ELF Section Mounting (.rodata / .data / .data.rel.ro / .bss)
-- ============================================================================

function AArch64Cpu.mountElfSlice(cpu: CpuState, rva: number, dataBuf: buffer, readOnly: boolean)
	local totalLen: number = buffer.len(dataBuf)
	if totalLen <= 0 then
		return
	end
	invalidateTlb(cpu)
	local curRva: number = bit32.band(rva, 0xFFFFFFFF)
	local srcOff: number = 0
	local remaining: number = totalLen
	while remaining > 0 do
		local pageRva: number = bit32.band(curRva, PAGE_MASK)
		local pageOff: number = bit32.band(curRva, PAGE_OFF_MASK)
		local room: number = PAGE_SIZE - pageOff
		local chunk: number = if remaining < room then remaining else room
		local existing: buffer? = cpu.elfPages[pageRva]
		local targetBuf: buffer
		if existing == nil then
			targetBuf = buffer.create(PAGE_SIZE)
			cpu.elfPages[pageRva] = targetBuf
			cpu.elfReadOnlyPages[pageRva] = readOnly
		else
			targetBuf = existing
			if readOnly then
				cpu.elfReadOnlyPages[pageRva] = true
			end
		end
		buffer.copy(targetBuf, pageOff, dataBuf, srcOff, chunk)
		curRva = (curRva + chunk) % TWO32
		srcOff += chunk
		remaining -= chunk
	end
end

function AArch64Cpu.mountElfString(cpu: CpuState, rva: number, rawStr: string, readOnly: boolean)
	if #rawStr == 0 then
		return
	end
	AArch64Cpu.mountElfSlice(cpu, rva, buffer.fromstring(rawStr), readOnly)
end

local B64_LUT: { number } = table.create(256, 255)
do
	local alpha: string = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
	for i = 1, 64 do
		B64_LUT[string.byte(alpha, i) + 1] = i - 1
	end
end

function AArch64Cpu.mountElfBase64(cpu: CpuState, rva: number, b64: string, readOnly: boolean)
	local n: number = #b64
	if n == 0 then
		return
	end
	if (n % 4) ~= 0 then
		error("FAIL_CLOSED_INVALID_BASE64_LEN: length must be multiple of 4")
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
	local outPos: number = 0
	local i: number = 1
	while i <= n do
		local c0: number = B64_LUT[string.byte(b64, i) + 1]
		local c1: number = B64_LUT[string.byte(b64, i + 1) + 1]
		local b2: number = string.byte(b64, i + 2)
		local b3: number = string.byte(b64, i + 3)
		local c2: number = if b2 == 61 then 0 else B64_LUT[b2 + 1]
		local c3: number = if b3 == 61 then 0 else B64_LUT[b3 + 1]
		if c0 == 255 or c1 == 255 or c2 == 255 or c3 == 255 then
			error("FAIL_CLOSED_INVALID_BASE64_CHAR")
		end
		local triple: number = c0 * 262144 + c1 * 4096 + c2 * 64 + c3
		buffer.writeu8(outBuf, outPos, bit32.extract(triple, 16, 8))
		outPos += 1
		if outPos < outLen then
			buffer.writeu8(outBuf, outPos, bit32.extract(triple, 8, 8))
			outPos += 1
		end
		if outPos < outLen then
			buffer.writeu8(outBuf, outPos, bit32.extract(triple, 0, 8))
			outPos += 1
		end
		i += 4
	end
	AArch64Cpu.mountElfSlice(cpu, rva, outBuf, readOnly)
end

function AArch64Cpu.mountElfU32Words(cpu: CpuState, rva: number, words: { number }, readOnly: boolean)
	local n: number = #words
	if n == 0 then
		return
	end
	local buf: buffer = buffer.create(n * 4)
	for i = 1, n do
		buffer.writeu32(buf, (i - 1) * 4, bit32.band(words[i], 0xFFFFFFFF))
	end
	AArch64Cpu.mountElfSlice(cpu, rva, buf, readOnly)
end

function AArch64Cpu.mountElfZeroSpan(cpu: CpuState, rva: number, byteLen: number, readOnly: boolean?)
	if byteLen <= 0 then
		return
	end
	invalidateTlb(cpu)
	local ro: boolean = if readOnly ~= nil then readOnly else false
	local curRva: number = bit32.band(rva, 0xFFFFFFFF)
	local remaining: number = byteLen
	while remaining > 0 do
		local pageRva: number = bit32.band(curRva, PAGE_MASK)
		local pageOff: number = bit32.band(curRva, PAGE_OFF_MASK)
		local room: number = PAGE_SIZE - pageOff
		local chunk: number = if remaining < room then remaining else room
		local existing: buffer? = cpu.elfPages[pageRva]
		if existing == nil then
			local freshBuf: buffer = buffer.create(PAGE_SIZE)
			cpu.elfPages[pageRva] = freshBuf
			cpu.elfReadOnlyPages[pageRva] = ro
		else
			buffer.fill(existing, pageOff, 0, chunk)
			if ro then
				cpu.elfReadOnlyPages[pageRva] = true
			end
		end
		curRva = (curRva + chunk) % TWO32
		remaining -= chunk
	end
end

-- GPR `W0..W30` (`r = 0..30`) and `WZR` (`r = 31`)
function AArch64Cpu.getW(cpu: CpuState, r: number): number
	if r == 31 then
		return 0
	end
	return cpu.xLo[r + 1]
end

-- ARMv8 architectural rule: writing `Wd` ALWAYS zero-extends into `Xd` (`xHi = 0`)
function AArch64Cpu.setW(cpu: CpuState, r: number, val: number)
	if r == 31 then
		return
	end
	local idx: number = r + 1
	cpu.xLo[idx] = bit32.band(val, 0xFFFFFFFF)
	cpu.xHi[idx] = 0
end

-- GPR `X0..X30` (`r = 0..30`) and `XZR` (`r = 31`)
function AArch64Cpu.getX(cpu: CpuState, r: number): (number, number)
	if r == 31 then
		return 0, 0
	end
	local idx: number = r + 1
	return cpu.xLo[idx], cpu.xHi[idx]
end

function AArch64Cpu.setX(cpu: CpuState, r: number, lo: number, hi: number)
	if r == 31 then
		return
	end
	local idx: number = r + 1
	cpu.xLo[idx] = bit32.band(lo, 0xFFFFFFFF)
	cpu.xHi[idx] = bit32.band(hi, 0xFFFFFFFF)
end

-- Base register reader where `r == 31` selects `SP` (loads/stores/ADD-imm/SUB-imm)
function AArch64Cpu.getXOrSP(cpu: CpuState, r: number): (number, number)
	if r == 31 then
		return cpu.spLo, cpu.spHi
	end
	local idx: number = r + 1
	return cpu.xLo[idx], cpu.xHi[idx]
end

function AArch64Cpu.setXOrSP(cpu: CpuState, r: number, lo: number, hi: number)
	if r == 31 then
		cpu.spLo = bit32.band(lo, 0xFFFFFFFF)
		cpu.spHi = bit32.band(hi, 0xFFFFFFFF)
		return
	end
	local idx: number = r + 1
	cpu.xLo[idx] = bit32.band(lo, 0xFFFFFFFF)
	cpu.xHi[idx] = bit32.band(hi, 0xFFFFFFFF)
end

function AArch64Cpu.getWOrSP(cpu: CpuState, r: number): number
	if r == 31 then
		return cpu.spLo
	end
	return cpu.xLo[r + 1]
end

function AArch64Cpu.setWOrSP(cpu: CpuState, r: number, val: number)
	if r == 31 then
		cpu.spLo = bit32.band(val, 0xFFFFFFFF)
		cpu.spHi = 0
		return
	end
	local idx: number = r + 1
	cpu.xLo[idx] = bit32.band(val, 0xFFFFFFFF)
	cpu.xHi[idx] = 0
end

-- Auto-Lifter v15 fused 64-bit small-immediate & register `ADD`/`SUB`/`SP` helpers (exact mod 2^64, aliasing-safe)
function AArch64Cpu.addSpImm(cpu: CpuState, imm: number)
	local s: number = cpu.spLo + imm
	if s >= TWO32 then
		cpu.spLo = s - TWO32
		cpu.spHi = bit32.band(cpu.spHi + 1, 0xFFFFFFFF)
	else
		cpu.spLo = s
	end
end

function AArch64Cpu.subSpImm(cpu: CpuState, imm: number)
	local d: number = cpu.spLo - imm
	if d < 0 then
		cpu.spLo = d + TWO32
		cpu.spHi = bit32.band(cpu.spHi - 1, 0xFFFFFFFF)
	else
		cpu.spLo = d
	end
end

function AArch64Cpu.addXFromSpImm(cpu: CpuState, rd: number, imm: number)
	local idx: number = rd + 1
	local s: number = cpu.spLo + imm
	if s >= TWO32 then
		cpu.xLo[idx] = s - TWO32
		cpu.xHi[idx] = bit32.band(cpu.spHi + 1, 0xFFFFFFFF)
	else
		cpu.xLo[idx] = s
		cpu.xHi[idx] = cpu.spHi
	end
end

function AArch64Cpu.subXFromSpImm(cpu: CpuState, rd: number, imm: number)
	local idx: number = rd + 1
	local d: number = cpu.spLo - imm
	if d < 0 then
		cpu.xLo[idx] = d + TWO32
		cpu.xHi[idx] = bit32.band(cpu.spHi - 1, 0xFFFFFFFF)
	else
		cpu.xLo[idx] = d
		cpu.xHi[idx] = cpu.spHi
	end
end

function AArch64Cpu.addXImm(cpu: CpuState, rd: number, rn: number, imm: number)
	local di: number = rd + 1
	local ni: number = rn + 1
	local xLo: { number } = cpu.xLo
	local xHi: { number } = cpu.xHi
	local s: number = xLo[ni] + imm
	if s >= TWO32 then
		xLo[di] = s - TWO32
		xHi[di] = bit32.band(xHi[ni] + 1, 0xFFFFFFFF)
	else
		xLo[di] = s
		xHi[di] = xHi[ni]
	end
end

function AArch64Cpu.subXImm(cpu: CpuState, rd: number, rn: number, imm: number)
	local di: number = rd + 1
	local ni: number = rn + 1
	local xLo: { number } = cpu.xLo
	local xHi: { number } = cpu.xHi
	local d: number = xLo[ni] - imm
	if d < 0 then
		xLo[di] = d + TWO32
		xHi[di] = bit32.band(xHi[ni] - 1, 0xFFFFFFFF)
	else
		xLo[di] = d
		xHi[di] = xHi[ni]
	end
end

function AArch64Cpu.addXReg(cpu: CpuState, rd: number, rn: number, rm: number)
	local di: number = rd + 1
	local ni: number = rn + 1
	local mi: number = rm + 1
	local xLo: { number } = cpu.xLo
	local xHi: { number } = cpu.xHi
	local slo: number = xLo[ni] + xLo[mi]
	local c0: number = if slo >= TWO32 then 1 else 0
	local rlo: number = if c0 == 1 then slo - TWO32 else slo
	local shi: number = xHi[ni] + xHi[mi] + c0
	xLo[di] = rlo
	xHi[di] = if shi >= TWO32 then shi - TWO32 else shi
end

function AArch64Cpu.subXReg(cpu: CpuState, rd: number, rn: number, rm: number)
	local di: number = rd + 1
	local ni: number = rn + 1
	local mi: number = rm + 1
	local xLo: { number } = cpu.xLo
	local xHi: { number } = cpu.xHi
	local dlo: number = xLo[ni] - xLo[mi]
	local b0: number = if dlo < 0 then 1 else 0
	local rlo: number = if b0 == 1 then dlo + TWO32 else dlo
	local dhi: number = xHi[ni] - xHi[mi] - b0
	xLo[di] = rlo
	xHi[di] = if dhi < 0 then dhi + TWO32 else dhi
end

-- Auto-Lifter v16 zero-allocation register-to-register move leaf helpers (`MOV Xd, Xn` / `MOV Wd, Wn`)
function AArch64Cpu.movX(cpu: CpuState, rd: number, rn: number)
	if rd == 31 then
		return
	end
	local di: number = rd + 1
	local xLo: { number } = cpu.xLo
	local xHi: { number } = cpu.xHi
	if rn == 31 then
		xLo[di] = 0
		xHi[di] = 0
		return
	end
	local ni: number = rn + 1
	xLo[di] = xLo[ni]
	xHi[di] = xHi[ni]
end

function AArch64Cpu.movW(cpu: CpuState, rd: number, rn: number)
	if rd == 31 then
		return
	end
	local di: number = rd + 1
	local xLo: { number } = cpu.xLo
	if rn == 31 then
		xLo[di] = 0
		cpu.xHi[di] = 0
		return
	end
	xLo[di] = xLo[rn + 1]
	cpu.xHi[di] = 0
end

-- Auto-Lifter v17 zero-allocation 32-bit integer ALU & SP-move leaf helpers (exact mod 2^32, zero-extending xHi)
function AArch64Cpu.movXFromSp(cpu: CpuState, rd: number)
	if rd == 31 then
		return
	end
	local di: number = rd + 1
	cpu.xLo[di] = cpu.spLo
	cpu.xHi[di] = cpu.spHi
end

function AArch64Cpu.addWImm(cpu: CpuState, rd: number, rn: number, imm: number)
	if rd == 31 then
		return
	end
	local xLo: { number } = cpu.xLo
	local di: number = rd + 1
	local a: number = if rn == 31 then 0 else xLo[rn + 1]
	xLo[di] = bit32.band(a + imm, 0xFFFFFFFF)
	cpu.xHi[di] = 0
end

function AArch64Cpu.subWImm(cpu: CpuState, rd: number, rn: number, imm: number)
	if rd == 31 then
		return
	end
	local xLo: { number } = cpu.xLo
	local di: number = rd + 1
	local a: number = if rn == 31 then 0 else xLo[rn + 1]
	xLo[di] = bit32.band(a - imm, 0xFFFFFFFF)
	cpu.xHi[di] = 0
end

function AArch64Cpu.addWReg(cpu: CpuState, rd: number, rn: number, rm: number)
	if rd == 31 then
		return
	end
	local xLo: { number } = cpu.xLo
	local di: number = rd + 1
	local a: number = if rn == 31 then 0 else xLo[rn + 1]
	local b: number = if rm == 31 then 0 else xLo[rm + 1]
	xLo[di] = bit32.band(a + b, 0xFFFFFFFF)
	cpu.xHi[di] = 0
end

function AArch64Cpu.subWReg(cpu: CpuState, rd: number, rn: number, rm: number)
	if rd == 31 then
		return
	end
	local xLo: { number } = cpu.xLo
	local di: number = rd + 1
	local a: number = if rn == 31 then 0 else xLo[rn + 1]
	local b: number = if rm == 31 then 0 else xLo[rm + 1]
	xLo[di] = bit32.band(a - b, 0xFFFFFFFF)
	cpu.xHi[di] = 0
end

function AArch64Cpu.andWImm(cpu: CpuState, rd: number, rn: number, imm: number)
	if rd == 31 then
		return
	end
	local xLo: { number } = cpu.xLo
	local di: number = rd + 1
	local a: number = if rn == 31 then 0 else xLo[rn + 1]
	xLo[di] = bit32.band(a, imm)
	cpu.xHi[di] = 0
end

function AArch64Cpu.orrWImm(cpu: CpuState, rd: number, rn: number, imm: number)
	if rd == 31 then
		return
	end
	local xLo: { number } = cpu.xLo
	local di: number = rd + 1
	local a: number = if rn == 31 then 0 else xLo[rn + 1]
	xLo[di] = bit32.bor(a, imm)
	cpu.xHi[di] = 0
end

-- FP / SIMD Registers (`v = 0..31`): flat SoA `q0..q3` arrays (zero GC heap table allocations on scalar/in-place writes)
function AArch64Cpu.getQ(cpu: CpuState, v: number): Q128
	local idx: number = v + 1
	return { s0 = cpu.q0[idx], s1 = cpu.q1[idx], s2 = cpu.q2[idx], s3 = cpu.q3[idx] }
end

function AArch64Cpu.setQ(cpu: CpuState, v: number, val: Q128)
	local idx: number = v + 1
	cpu.q0[idx] = bit32.band(val.s0, 0xFFFFFFFF)
	cpu.q1[idx] = bit32.band(val.s1, 0xFFFFFFFF)
	cpu.q2[idx] = bit32.band(val.s2, 0xFFFFFFFF)
	cpu.q3[idx] = bit32.band(val.s3, 0xFFFFFFFF)
end

function AArch64Cpu.getQ4(cpu: CpuState, v: number): (number, number, number, number)
	local idx: number = v + 1
	return cpu.q0[idx], cpu.q1[idx], cpu.q2[idx], cpu.q3[idx]
end

function AArch64Cpu.setQ4(cpu: CpuState, v: number, s0: number, s1: number, s2: number, s3: number)
	local idx: number = v + 1
	cpu.q0[idx] = bit32.band(s0, 0xFFFFFFFF)
	cpu.q1[idx] = bit32.band(s1, 0xFFFFFFFF)
	cpu.q2[idx] = bit32.band(s2, 0xFFFFFFFF)
	cpu.q3[idx] = bit32.band(s3, 0xFFFFFFFF)
end

function AArch64Cpu.getS(cpu: CpuState, v: number): number
	return cpu.q0[v + 1]
end

function AArch64Cpu.setS(cpu: CpuState, v: number, sBits: number)
	local idx: number = v + 1
	cpu.q0[idx] = bit32.band(sBits, 0xFFFFFFFF)
	cpu.q1[idx] = 0
	cpu.q2[idx] = 0
	cpu.q3[idx] = 0
end

-- Auto-Lifter v17 zero-allocation fused scalar Float32 ALU & move leaf helpers (100% Float754 bit-exact, zero upper 96b)
function AArch64Cpu.faddS(cpu: CpuState, vd: number, vn: number, vm: number)
	local q0: { number } = cpu.q0
	local di: number = vd + 1
	q0[di] = Float754.addF32Bits(q0[vn + 1], q0[vm + 1])
	cpu.q1[di] = 0
	cpu.q2[di] = 0
	cpu.q3[di] = 0
end

function AArch64Cpu.fsubS(cpu: CpuState, vd: number, vn: number, vm: number)
	local q0: { number } = cpu.q0
	local di: number = vd + 1
	q0[di] = Float754.subF32Bits(q0[vn + 1], q0[vm + 1])
	cpu.q1[di] = 0
	cpu.q2[di] = 0
	cpu.q3[di] = 0
end

function AArch64Cpu.fmulS(cpu: CpuState, vd: number, vn: number, vm: number)
	local q0: { number } = cpu.q0
	local di: number = vd + 1
	q0[di] = Float754.mulF32Bits(q0[vn + 1], q0[vm + 1])
	cpu.q1[di] = 0
	cpu.q2[di] = 0
	cpu.q3[di] = 0
end

function AArch64Cpu.fdivS(cpu: CpuState, vd: number, vn: number, vm: number)
	local q0: { number } = cpu.q0
	local di: number = vd + 1
	q0[di] = Float754.divF32Bits(q0[vn + 1], q0[vm + 1])
	cpu.q1[di] = 0
	cpu.q2[di] = 0
	cpu.q3[di] = 0
end

function AArch64Cpu.fmaddS(cpu: CpuState, vd: number, vn: number, vm: number, va: number)
	local q0: { number } = cpu.q0
	local di: number = vd + 1
	q0[di] = Float754.aarch64FmaddF32(q0[vn + 1], q0[vm + 1], q0[va + 1])
	cpu.q1[di] = 0
	cpu.q2[di] = 0
	cpu.q3[di] = 0
end

function AArch64Cpu.fmsubS(cpu: CpuState, vd: number, vn: number, vm: number, va: number)
	local q0: { number } = cpu.q0
	local di: number = vd + 1
	q0[di] = Float754.aarch64FmsubF32(q0[vn + 1], q0[vm + 1], q0[va + 1])
	cpu.q1[di] = 0
	cpu.q2[di] = 0
	cpu.q3[di] = 0
end

function AArch64Cpu.fsqrtS(cpu: CpuState, vd: number, vn: number)
	local q0: { number } = cpu.q0
	local di: number = vd + 1
	q0[di] = Float754.sqrtF32Bits(q0[vn + 1])
	cpu.q1[di] = 0
	cpu.q2[di] = 0
	cpu.q3[di] = 0
end

function AArch64Cpu.fmaxnmS(cpu: CpuState, vd: number, vn: number, vm: number)
	local q0: { number } = cpu.q0
	local di: number = vd + 1
	q0[di] = Float754.aarch64FmaxnmF32Bits(q0[vn + 1], q0[vm + 1])
	cpu.q1[di] = 0
	cpu.q2[di] = 0
	cpu.q3[di] = 0
end

function AArch64Cpu.fminnmS(cpu: CpuState, vd: number, vn: number, vm: number)
	local q0: { number } = cpu.q0
	local di: number = vd + 1
	q0[di] = Float754.aarch64FminnmF32Bits(q0[vn + 1], q0[vm + 1])
	cpu.q1[di] = 0
	cpu.q2[di] = 0
	cpu.q3[di] = 0
end

function AArch64Cpu.movS(cpu: CpuState, vd: number, vn: number)
	local q0: { number } = cpu.q0
	local di: number = vd + 1
	q0[di] = q0[vn + 1]
	cpu.q1[di] = 0
	cpu.q2[di] = 0
	cpu.q3[di] = 0
end

function AArch64Cpu.movSFromW(cpu: CpuState, vd: number, rn: number)
	local di: number = vd + 1
	cpu.q0[di] = if rn == 31 then 0 else cpu.xLo[rn + 1]
	cpu.q1[di] = 0
	cpu.q2[di] = 0
	cpu.q3[di] = 0
end

function AArch64Cpu.getB(cpu: CpuState, v: number): number
	return bit32.band(cpu.q0[v + 1], 0xFF)
end

function AArch64Cpu.setB(cpu: CpuState, v: number, bBits: number)
	local idx: number = v + 1
	cpu.q0[idx] = bit32.band(bBits, 0xFF)
	cpu.q1[idx] = 0
	cpu.q2[idx] = 0
	cpu.q3[idx] = 0
end

function AArch64Cpu.getH(cpu: CpuState, v: number): number
	return bit32.band(cpu.q0[v + 1], 0xFFFF)
end

function AArch64Cpu.setH(cpu: CpuState, v: number, hBits: number)
	local idx: number = v + 1
	cpu.q0[idx] = bit32.band(hBits, 0xFFFF)
	cpu.q1[idx] = 0
	cpu.q2[idx] = 0
	cpu.q3[idx] = 0
end

function AArch64Cpu.getD(cpu: CpuState, v: number): (number, number)
	local idx: number = v + 1
	return cpu.q0[idx], cpu.q1[idx]
end

function AArch64Cpu.setD(cpu: CpuState, v: number, lo: number, hi: number)
	local idx: number = v + 1
	cpu.q0[idx] = bit32.band(lo, 0xFFFFFFFF)
	cpu.q1[idx] = bit32.band(hi, 0xFFFFFFFF)
	cpu.q2[idx] = 0
	cpu.q3[idx] = 0
end

-- ============================================================================
-- Exact ARMv8 NZCV Condition Flags & All 16 Condition Predicates
-- ============================================================================

function AArch64Cpu.setFlags(cpu: CpuState, n: boolean, z: boolean, c: boolean, v: boolean)
	cpu.n = n
	cpu.z = z
	cpu.c = c
	cpu.v = v
end

function AArch64Cpu.setNzcvMask(cpu: CpuState, nzcv4: number)
	cpu.n = bit32.btest(nzcv4, 8)
	cpu.z = bit32.btest(nzcv4, 4)
	cpu.c = bit32.btest(nzcv4, 2)
	cpu.v = bit32.btest(nzcv4, 1)
end

function AArch64Cpu.getNzcvMask(cpu: CpuState): number
	return (if cpu.n then 8 else 0)
		+ (if cpu.z then 4 else 0)
		+ (if cpu.c then 2 else 0)
		+ (if cpu.v then 1 else 0)
end

-- All 16 ARMv8 condition codes (`eq/ne/hs/cs/lo/cc/mi/pl/vs/vc/hi/ls/ge/lt/gt/le/al/nv`)
function AArch64Cpu.evalCond(cpu: CpuState, cond: string): boolean
	if cond == "eq" then
		return cpu.z
	elseif cond == "ne" then
		return not cpu.z
	elseif cond == "hs" or cond == "cs" then
		return cpu.c
	elseif cond == "lo" or cond == "cc" then
		return not cpu.c
	elseif cond == "mi" then
		return cpu.n
	elseif cond == "pl" then
		return not cpu.n
	elseif cond == "vs" then
		return cpu.v
	elseif cond == "vc" then
		return not cpu.v
	elseif cond == "hi" then
		return cpu.c and (not cpu.z)
	elseif cond == "ls" then
		return (not cpu.c) or cpu.z
	elseif cond == "ge" then
		return cpu.n == cpu.v
	elseif cond == "lt" then
		return cpu.n ~= cpu.v
	elseif cond == "gt" then
		return (not cpu.z) and (cpu.n == cpu.v)
	elseif cond == "le" then
		return cpu.z or (cpu.n ~= cpu.v)
	elseif cond == "al" or cond == "nv" then
		return true
	end
	error("Unsupported AArch64 condition code: " .. cond)
end

-- `ADDS Wd, Wn, Wm` (verified live on Unicorn 2.1.4 ARM64)
function AArch64Cpu.adds32(cpu: CpuState, a: number, b: number): number
	local ua: number = bit32.band(a, 0xFFFFFFFF)
	local ub: number = bit32.band(b, 0xFFFFFFFF)
	local sum: number = ua + ub
	local carry: boolean = sum >= TWO32
	local res: number = if carry then sum - TWO32 else sum
	local aSign: boolean = ua >= 0x80000000
	local bSign: boolean = ub >= 0x80000000
	local rSign: boolean = res >= 0x80000000
	cpu.n = rSign
	cpu.z = res == 0
	cpu.c = carry
	cpu.v = (aSign == bSign) and (rSign ~= aSign)
	return res
end

-- `SUBS Wd, Wn, Wm` / `CMP Wn, Wm` (ARMv8 `C = 1` iff `ua >= ub`, no borrow!)
function AArch64Cpu.subs32(cpu: CpuState, a: number, b: number): number
	local ua: number = bit32.band(a, 0xFFFFFFFF)
	local ub: number = bit32.band(b, 0xFFFFFFFF)
	local noBorrow: boolean = ua >= ub
	local res: number = if noBorrow then ua - ub else ua - ub + TWO32
	local aSign: boolean = ua >= 0x80000000
	local bSign: boolean = ub >= 0x80000000
	local rSign: boolean = res >= 0x80000000
	cpu.n = rSign
	cpu.z = res == 0
	cpu.c = noBorrow
	cpu.v = (aSign ~= bSign) and (rSign ~= aSign)
	return res
end

-- `ANDS Wd, Wn, Wm` / `TST Wn, Wm` (`C = 0, V = 0`)
function AArch64Cpu.ands32(cpu: CpuState, a: number, b: number): number
	local res: number = bit32.band(a, b)
	cpu.n = res >= 0x80000000
	cpu.z = res == 0
	cpu.c = false
	cpu.v = false
	return res
end

-- `ADCS Wd, Wn, Wm` / `ADC Wd, Wn, Wm`
function AArch64Cpu.adc32(cpu: CpuState, a: number, b: number, setFlags: boolean): number
	local ua: number = bit32.band(a, 0xFFFFFFFF)
	local ub: number = bit32.band(b, 0xFFFFFFFF)
	local cin: number = if cpu.c then 1 else 0
	local sum: number = ua + ub + cin
	local carry: boolean = sum >= TWO32
	local res: number = if carry then sum - TWO32 else sum
	if setFlags then
		local aSign: boolean = ua >= 0x80000000
		local bSign: boolean = ub >= 0x80000000
		local rSign: boolean = res >= 0x80000000
		cpu.n = rSign
		cpu.z = res == 0
		cpu.c = carry
		cpu.v = (aSign == bSign) and (rSign ~= aSign)
	end
	return res
end

-- `SBCS Wd, Wn, Wm` / `SBC Wd, Wn, Wm` (`a + ~b + C`)
function AArch64Cpu.sbc32(cpu: CpuState, a: number, b: number, setFlags: boolean): number
	return AArch64Cpu.adc32(cpu, a, bit32.bnot(b), setFlags)
end

-- `ADDS Xd, Xn, Xm` (verified live on Unicorn 2.1.4 ARM64)
function AArch64Cpu.adds64(cpu: CpuState, alo: number, ahi: number, blo: number, bhi: number): (number, number)
	local ual: number = bit32.band(alo, 0xFFFFFFFF)
	local uah: number = bit32.band(ahi, 0xFFFFFFFF)
	local ubl: number = bit32.band(blo, 0xFFFFFFFF)
	local ubh: number = bit32.band(bhi, 0xFFFFFFFF)
	local slo: number = ual + ubl
	local c0: number = if slo >= TWO32 then 1 else 0
	local rlo: number = if c0 == 1 then slo - TWO32 else slo
	local shi: number = uah + ubh + c0
	local carry: boolean = shi >= TWO32
	local rhi: number = if carry then shi - TWO32 else shi
	local aSign: boolean = uah >= 0x80000000
	local bSign: boolean = ubh >= 0x80000000
	local rSign: boolean = rhi >= 0x80000000
	cpu.n = rSign
	cpu.z = rlo == 0 and rhi == 0
	cpu.c = carry
	cpu.v = (aSign == bSign) and (rSign ~= aSign)
	return rlo, rhi
end

-- `SUBS Xd, Xn, Xm` / `CMP Xn, Xm` (ARMv8 `C = 1` iff `unsigned(a) >= unsigned(b)`)
function AArch64Cpu.subs64(cpu: CpuState, alo: number, ahi: number, blo: number, bhi: number): (number, number)
	local ual: number = bit32.band(alo, 0xFFFFFFFF)
	local uah: number = bit32.band(ahi, 0xFFFFFFFF)
	local ubl: number = bit32.band(blo, 0xFFFFFFFF)
	local ubh: number = bit32.band(bhi, 0xFFFFFFFF)
	local noBorrow: boolean = uah > ubh or (uah == ubh and ual >= ubl)
	local rlo: number, rhi: number = Int64.sub64(ual, uah, ubl, ubh)
	local aSign: boolean = uah >= 0x80000000
	local bSign: boolean = ubh >= 0x80000000
	local rSign: boolean = rhi >= 0x80000000
	cpu.n = rSign
	cpu.z = rlo == 0 and rhi == 0
	cpu.c = noBorrow
	cpu.v = (aSign ~= bSign) and (rSign ~= aSign)
	return rlo, rhi
end

-- `ANDS Xd, Xn, Xm` / `TST Xn, Xm` (`C = 0, V = 0`)
function AArch64Cpu.ands64(cpu: CpuState, alo: number, ahi: number, blo: number, bhi: number): (number, number)
	local rlo: number = bit32.band(alo, blo)
	local rhi: number = bit32.band(ahi, bhi)
	cpu.n = rhi >= 0x80000000
	cpu.z = rlo == 0 and rhi == 0
	cpu.c = false
	cpu.v = false
	return rlo, rhi
end

-- `ADC/ADCS Xd, Xn, Xm`
function AArch64Cpu.adc64(
	cpu: CpuState,
	alo: number,
	ahi: number,
	blo: number,
	bhi: number,
	setFlags: boolean
): (number, number)
	local ual: number = bit32.band(alo, 0xFFFFFFFF)
	local uah: number = bit32.band(ahi, 0xFFFFFFFF)
	local ubl: number = bit32.band(blo, 0xFFFFFFFF)
	local ubh: number = bit32.band(bhi, 0xFFFFFFFF)
	local cin: number = if cpu.c then 1 else 0
	local slo: number = ual + ubl + cin
	local c0: number = if slo >= TWO32 then 1 else 0
	local rlo: number = if c0 == 1 then slo - TWO32 else slo
	local shi: number = uah + ubh + c0
	local carry: boolean = shi >= TWO32
	local rhi: number = if carry then shi - TWO32 else shi
	if setFlags then
		local aSign: boolean = uah >= 0x80000000
		local bSign: boolean = ubh >= 0x80000000
		local rSign: boolean = rhi >= 0x80000000
		cpu.n = rSign
		cpu.z = rlo == 0 and rhi == 0
		cpu.c = carry
		cpu.v = (aSign == bSign) and (rSign ~= aSign)
	end
	return rlo, rhi
end

function AArch64Cpu.sbc64(
	cpu: CpuState,
	alo: number,
	ahi: number,
	blo: number,
	bhi: number,
	setFlags: boolean
): (number, number)
	return AArch64Cpu.adc64(cpu, alo, ahi, bit32.bnot(blo), bit32.bnot(bhi), setFlags)
end

-- Conditional compares (`CCMP`, `CCMN`)
function AArch64Cpu.ccmp32(cpu: CpuState, cond: string, a: number, b: number, nzcv4: number)
	if AArch64Cpu.evalCond(cpu, cond) then
		AArch64Cpu.subs32(cpu, a, b)
	else
		AArch64Cpu.setNzcvMask(cpu, nzcv4)
	end
end

function AArch64Cpu.ccmn32(cpu: CpuState, cond: string, a: number, b: number, nzcv4: number)
	if AArch64Cpu.evalCond(cpu, cond) then
		AArch64Cpu.adds32(cpu, a, b)
	else
		AArch64Cpu.setNzcvMask(cpu, nzcv4)
	end
end

function AArch64Cpu.ccmp64(cpu: CpuState, cond: string, alo: number, ahi: number, blo: number, bhi: number, nzcv4: number)
	if AArch64Cpu.evalCond(cpu, cond) then
		AArch64Cpu.subs64(cpu, alo, ahi, blo, bhi)
	else
		AArch64Cpu.setNzcvMask(cpu, nzcv4)
	end
end

function AArch64Cpu.ccmn64(cpu: CpuState, cond: string, alo: number, ahi: number, blo: number, bhi: number, nzcv4: number)
	if AArch64Cpu.evalCond(cpu, cond) then
		AArch64Cpu.adds64(cpu, alo, ahi, blo, bhi)
	else
		AArch64Cpu.setNzcvMask(cpu, nzcv4)
	end
end

-- Scalar IEEE-754 `FCMP` / `FCCMP` updating `cpu.{n,z,c,v}` via `Float754`
function AArch64Cpu.fcmp32(cpu: CpuState, aBits: number, bBits: number)
	local nF: boolean, zF: boolean, cF: boolean, vF: boolean = Float754.aarch64FcmpF32NZCV(aBits, bBits)
	cpu.n = nF
	cpu.z = zF
	cpu.c = cF
	cpu.v = vF
end

function AArch64Cpu.fcmp64(cpu: CpuState, alo: number, ahi: number, blo: number, bhi: number)
	local nF: boolean, zF: boolean, cF: boolean, vF: boolean = Float754.aarch64FcmpF64NZCV(alo, ahi, blo, bhi)
	cpu.n = nF
	cpu.z = zF
	cpu.c = cF
	cpu.v = vF
end

function AArch64Cpu.fccmp32(cpu: CpuState, cond: string, aBits: number, bBits: number, nzcv4: number)
	if AArch64Cpu.evalCond(cpu, cond) then
		AArch64Cpu.fcmp32(cpu, aBits, bBits)
	else
		AArch64Cpu.setNzcvMask(cpu, nzcv4)
	end
end

function AArch64Cpu.fccmp64(cpu: CpuState, cond: string, alo: number, ahi: number, blo: number, bhi: number, nzcv4: number)
	if AArch64Cpu.evalCond(cpu, cond) then
		AArch64Cpu.fcmp64(cpu, alo, ahi, blo, bhi)
	else
		AArch64Cpu.setNzcvMask(cpu, nzcv4)
	end
end

-- ============================================================================
-- Bitfield, Extract, Bit-Reverse, Byte-Reverse, Signed Widening Multiply, & Extends
-- ============================================================================

function AArch64Cpu.ubfx32(src: number, lsb: number, width: number): number
	return bit32.extract(src, lsb, width)
end

function AArch64Cpu.sbfx32(src: number, lsb: number, width: number): number
	local f: number = bit32.extract(src, lsb, width)
	if width >= 32 then
		return f
	end
	local signBit: number = bit32.lshift(1, width - 1)
	if bit32.btest(f, signBit) then
		return bit32.bor(f, bit32.bnot(bit32.lshift(1, width) - 1))
	end
	return f
end

function AArch64Cpu.ubfiz32(src: number, lsb: number, width: number): number
	local f: number = bit32.extract(src, 0, width)
	return bit32.lshift(f, lsb)
end

function AArch64Cpu.sbfiz32(src: number, lsb: number, width: number): number
	local sx: number = AArch64Cpu.sbfx32(src, 0, width)
	return bit32.lshift(sx, lsb)
end

function AArch64Cpu.bfi32(dst: number, src: number, lsb: number, width: number): number
	return bit32.replace(dst, src, lsb, width)
end

function AArch64Cpu.bfxil32(dst: number, src: number, lsb: number, width: number): number
	local f: number = bit32.extract(src, lsb, width)
	return bit32.replace(dst, f, 0, width)
end

function AArch64Cpu.extr32(rn: number, rm: number, lsb: number): number
	local s: number = bit32.band(lsb, 31)
	if s == 0 then
		return bit32.band(rm, 0xFFFFFFFF)
	end
	return bit32.bor(bit32.lshift(rn, 32 - s), bit32.rshift(rm, s))
end

local function mask64Width(width: number): (number, number)
	if width <= 0 then
		return 0, 0
	elseif width >= 64 then
		return 0xFFFFFFFF, 0xFFFFFFFF
	elseif width == 32 then
		return 0xFFFFFFFF, 0
	elseif width < 32 then
		return bit32.lshift(1, width) - 1, 0
	else
		return 0xFFFFFFFF, bit32.lshift(1, width - 32) - 1
	end
end

function AArch64Cpu.ubfx64(lo: number, hi: number, lsb: number, width: number): (number, number)
	local slo: number, shi: number = Int64.shr64(lo, hi, lsb)
	local mlo: number, mhi: number = mask64Width(width)
	return bit32.band(slo, mlo), bit32.band(shi, mhi)
end

function AArch64Cpu.sbfx64(lo: number, hi: number, lsb: number, width: number): (number, number)
	local flo: number, fhi: number = AArch64Cpu.ubfx64(lo, hi, lsb, width)
	if width >= 64 then
		return flo, fhi
	end
	local topBit: number = width - 1
	local isNeg: boolean = if topBit < 32
		then bit32.btest(flo, bit32.lshift(1, topBit))
		else bit32.btest(fhi, bit32.lshift(1, topBit - 32))
	if not isNeg then
		return flo, fhi
	end
	local mlo: number, mhi: number = mask64Width(width)
	return bit32.bor(flo, bit32.bnot(mlo)), bit32.bor(fhi, bit32.bnot(mhi))
end

function AArch64Cpu.ubfiz64(lo: number, hi: number, lsb: number, width: number): (number, number)
	local mlo: number, mhi: number = mask64Width(width)
	return Int64.shl64(bit32.band(lo, mlo), bit32.band(hi, mhi), lsb)
end

function AArch64Cpu.sbfiz64(lo: number, hi: number, lsb: number, width: number): (number, number)
	local slo: number, shi: number = AArch64Cpu.sbfx64(lo, hi, 0, width)
	return Int64.shl64(slo, shi, lsb)
end

function AArch64Cpu.bfxil64(
	dlo: number,
	dhi: number,
	slo: number,
	shi: number,
	lsb: number,
	width: number
): (number, number)
	local flo: number, fhi: number = AArch64Cpu.ubfx64(slo, shi, lsb, width)
	return Int64.bfi64(dlo, dhi, flo, fhi, 0, width)
end

function AArch64Cpu.extr64(
	rnLo: number,
	rnHi: number,
	rmLo: number,
	rmHi: number,
	lsb: number
): (number, number)
	local s: number = bit32.band(lsb, 63)
	if s == 0 then
		return bit32.band(rmLo, 0xFFFFFFFF), bit32.band(rmHi, 0xFFFFFFFF)
	end
	local loPartLo: number, loPartHi: number = Int64.shr64(rmLo, rmHi, s)
	local hiPartLo: number, hiPartHi: number = Int64.shl64(rnLo, rnHi, 64 - s)
	return bit32.bor(loPartLo, hiPartLo), bit32.bor(loPartHi, hiPartHi)
end

function AArch64Cpu.rbit32(x: number): number
	local v: number = bit32.band(x, 0xFFFFFFFF)
	v = bit32.bor(bit32.rshift(bit32.band(v, 0xAAAAAAAA), 1), bit32.lshift(bit32.band(v, 0x55555555), 1))
	v = bit32.bor(bit32.rshift(bit32.band(v, 0xCCCCCCCC), 2), bit32.lshift(bit32.band(v, 0x33333333), 2))
	v = bit32.bor(bit32.rshift(bit32.band(v, 0xF0F0F0F0), 4), bit32.lshift(bit32.band(v, 0x0F0F0F0F), 4))
	return bit32.byteswap(v)
end

function AArch64Cpu.rbit64(lo: number, hi: number): (number, number)
	return AArch64Cpu.rbit32(hi), AArch64Cpu.rbit32(lo)
end

function AArch64Cpu.rev16_32(x: number): number
	local v: number = bit32.band(x, 0xFFFFFFFF)
	local lo16: number = bit32.bor(bit32.lshift(bit32.band(v, 0xFF), 8), bit32.band(bit32.rshift(v, 8), 0xFF))
	local hi16: number = bit32.bor(
		bit32.lshift(bit32.band(bit32.rshift(v, 16), 0xFF), 8),
		bit32.band(bit32.rshift(v, 24), 0xFF)
	)
	return bit32.bor(lo16, bit32.lshift(hi16, 16))
end

function AArch64Cpu.rev16_64(lo: number, hi: number): (number, number)
	return AArch64Cpu.rev16_32(lo), AArch64Cpu.rev16_32(hi)
end

function AArch64Cpu.rev32_64(lo: number, hi: number): (number, number)
	return bit32.byteswap(lo), bit32.byteswap(hi)
end

-- Exact signed 32x32 -> 64-bit widening multiply (`SMULL Xd, Wn, Wm`)
function AArch64Cpu.smull32(a: number, b: number): (number, number)
	local ua: number = bit32.band(a, 0xFFFFFFFF)
	local ub: number = bit32.band(b, 0xFFFFFFFF)
	local lo: number, hi: number = Int64.umull32(ua, ub)
	if ua >= 0x80000000 then
		hi = (hi - ub) % TWO32
	end
	if ub >= 0x80000000 then
		hi = (hi - ua) % TWO32
	end
	return lo, hi
end

-- ARMv8 register-extend helpers for shifted/extended `ADD`/`SUB`/`CMP`/`LDR`/`STR`
function AArch64Cpu.extendTo32(w: number, kind: string, shift: number): number
	local v: number = bit32.band(w, 0xFFFFFFFF)
	if kind == "uxtb" then
		v = bit32.band(v, 0xFF)
	elseif kind == "uxth" then
		v = bit32.band(v, 0xFFFF)
	elseif kind == "sxtb" then
		v = Int64.sext8(v) % TWO32
	elseif kind == "sxth" then
		v = Int64.sext16(v) % TWO32
	elseif kind ~= "uxtw" and kind ~= "sxtw" and kind ~= "uxtx" and kind ~= "sxtx" then
		error("Unsupported AArch64 extend kind: " .. kind)
	end
	return if shift > 0 then bit32.lshift(v, shift) else v
end

function AArch64Cpu.extendTo64(lo: number, hi: number, kind: string, shift: number): (number, number)
	local rlo: number = bit32.band(lo, 0xFFFFFFFF)
	local rhi: number = 0
	if kind == "uxtb" then
		rlo = bit32.band(rlo, 0xFF)
	elseif kind == "uxth" then
		rlo = bit32.band(rlo, 0xFFFF)
	elseif kind == "uxtw" then
		rhi = 0
	elseif kind == "uxtx" or kind == "sxtx" then
		rhi = bit32.band(hi, 0xFFFFFFFF)
	elseif kind == "sxtb" then
		local s: number = Int64.sext8(rlo)
		rlo = s % TWO32
		rhi = if s < 0 then 0xFFFFFFFF else 0
	elseif kind == "sxth" then
		local s: number = Int64.sext16(rlo)
		rlo = s % TWO32
		rhi = if s < 0 then 0xFFFFFFFF else 0
	elseif kind == "sxtw" then
		rhi = if rlo >= 0x80000000 then 0xFFFFFFFF else 0
	else
		error("Unsupported AArch64 64-bit extend kind: " .. kind)
	end
	if shift > 0 then
		return Int64.shl64(rlo, rhi, shift)
	end
	return rlo, rhi
end

-- ============================================================================
-- Unified Signed/Unsigned LinearMemory + Sparse Real-RVA ELF Load/Store Helpers
-- ============================================================================

local function checkForbiddenElfAccess(cpu: CpuState, addrLo: number, byteLen: number)
	local spans: { ForbiddenElfSpan } = cpu.forbiddenElfSpans
	local n: number = #spans
	if n == 0 then
		return
	end
	local aStart: number = bit32.band(addrLo, 0xFFFFFFFF)
	local aEnd: number = aStart + byteLen
	for i = 1, n do
		local sp: ForbiddenElfSpan = spans[i]
		if aStart < sp.endRva and aEnd > sp.startRva then
			error(
				string.format(
					"FAIL_CLOSED_EXTERNAL_GOT_LOAD: access [0x%08X..0x%08X) overlaps forbidden span [0x%08X..0x%08X) (%s)",
					aStart,
					aEnd,
					sp.startRva,
					sp.endRva,
					sp.reason
				)
			)
		end
	end
end

local function pageOverlapsForbiddenSpan(cpu: CpuState, pageRva: number): boolean
	if not cpu.hasForbiddenSpans then
		return false
	end
	local spans: { ForbiddenElfSpan } = cpu.forbiddenElfSpans
	local pEnd: number = pageRva + PAGE_SIZE
	for i = 1, #spans do
		local sp: ForbiddenElfSpan = spans[i]
		if pageRva < sp.endRva and pEnd > sp.startRva then
			return true
		end
	end
	return false
end

local function readElfPageFast(cpu: CpuState, pageRva: number, a: number, tag: string): buffer
	if pageRva == cpu.tlbR0Page then
		local tb0: buffer? = cpu.tlbR0Buf
		if tb0 ~= nil then
			if cpu.tlbTrackStats then
				cpu.tlbHits += 1
			end
			return tb0
		end
	end
	if pageRva == cpu.tlbR1Page then
		local tb1: buffer? = cpu.tlbR1Buf
		if tb1 ~= nil then
			local oldPage: number = cpu.tlbR0Page
			local oldBuf: buffer? = cpu.tlbR0Buf
			cpu.tlbR0Page = pageRva
			cpu.tlbR0Buf = tb1
			cpu.tlbR1Page = oldPage
			cpu.tlbR1Buf = oldBuf
			if cpu.tlbTrackStats then
				cpu.tlbHits += 1
			end
			return tb1
		end
	end
	local slot: number = bit32.band(bit32.rshift(pageRva, 12), 255) + 1
	local gen: number = cpu.tlbGen
	if cpu.tlbL2RGen[slot] == gen and cpu.tlbL2RPage[slot] == pageRva then
		local tb2: buffer? = cpu.tlbL2RBuf[slot]
		if tb2 ~= nil then
			cpu.tlbR1Page = cpu.tlbR0Page
			cpu.tlbR1Buf = cpu.tlbR0Buf
			cpu.tlbR0Page = pageRva
			cpu.tlbR0Buf = tb2
			if cpu.tlbTrackStats then
				cpu.tlbHits += 1
			end
			return tb2
		end
	end
	local pageBuf: buffer? = cpu.elfPages[pageRva]
	if pageBuf == nil then
		error(string.format("FAIL_CLOSED_UNMAPPED_ELF_RVA: %s at 0x%08X (page 0x%08X)", tag, a, pageRva))
	end
	if cpu.tlbTrackStats then
		cpu.tlbMisses += 1
	end
	if not pageOverlapsForbiddenSpan(cpu, pageRva) then
		cpu.tlbR1Page = cpu.tlbR0Page
		cpu.tlbR1Buf = cpu.tlbR0Buf
		cpu.tlbR0Page = pageRva
		cpu.tlbR0Buf = pageBuf
		cpu.tlbL2RPage[slot] = pageRva
		cpu.tlbL2RBuf[slot] = pageBuf
		cpu.tlbL2RGen[slot] = gen
	end
	return pageBuf
end

local function readElfByte(cpu: CpuState, addrLo: number): number
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local pageRva: number = bit32.band(a, PAGE_MASK)
	local pageBuf: buffer = readElfPageFast(cpu, pageRva, a, "read")
	return buffer.readu8(pageBuf, bit32.band(a, PAGE_OFF_MASK))
end

local function checkElfWritePage(cpu: CpuState, addrLo: number): (buffer, number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local pageRva: number = bit32.band(a, PAGE_MASK)
	if pageRva == cpu.tlbW0Page then
		local tb0: buffer? = cpu.tlbW0Buf
		if tb0 ~= nil then
			if cpu.tlbTrackStats then
				cpu.tlbHits += 1
			end
			return tb0, bit32.band(a, PAGE_OFF_MASK)
		end
	end
	if pageRva == cpu.tlbW1Page then
		local tb1: buffer? = cpu.tlbW1Buf
		if tb1 ~= nil then
			local oldPage: number = cpu.tlbW0Page
			local oldBuf: buffer? = cpu.tlbW0Buf
			cpu.tlbW0Page = pageRva
			cpu.tlbW0Buf = tb1
			cpu.tlbW1Page = oldPage
			cpu.tlbW1Buf = oldBuf
			if cpu.tlbTrackStats then
				cpu.tlbHits += 1
			end
			return tb1, bit32.band(a, PAGE_OFF_MASK)
		end
	end
	local slot: number = bit32.band(bit32.rshift(pageRva, 12), 255) + 1
	local gen: number = cpu.tlbGen
	if cpu.tlbL2WGen[slot] == gen and cpu.tlbL2WPage[slot] == pageRva then
		local tb2: buffer? = cpu.tlbL2WBuf[slot]
		if tb2 ~= nil then
			cpu.tlbW1Page = cpu.tlbW0Page
			cpu.tlbW1Buf = cpu.tlbW0Buf
			cpu.tlbW0Page = pageRva
			cpu.tlbW0Buf = tb2
			if cpu.tlbTrackStats then
				cpu.tlbHits += 1
			end
			return tb2, bit32.band(a, PAGE_OFF_MASK)
		end
	end
	local pageBuf: buffer? = cpu.elfPages[pageRva]
	if pageBuf == nil then
		error(string.format("FAIL_CLOSED_UNMAPPED_ELF_RVA: write at 0x%08X (page 0x%08X)", a, pageRva))
	end
	if cpu.elfReadOnlyPages[pageRva] then
		error(
			string.format("FAIL_CLOSED_RODATA_WRITE_PROTECT: write at 0x%08X (read-only page 0x%08X)", a, pageRva)
		)
	end
	if cpu.tlbTrackStats then
		cpu.tlbMisses += 1
	end
	if not pageOverlapsForbiddenSpan(cpu, pageRva) then
		cpu.tlbW1Page = cpu.tlbW0Page
		cpu.tlbW1Buf = cpu.tlbW0Buf
		cpu.tlbW0Page = pageRva
		cpu.tlbW0Buf = pageBuf
		cpu.tlbL2WPage[slot] = pageRva
		cpu.tlbL2WBuf[slot] = pageBuf
		cpu.tlbL2WGen[slot] = gen
	end
	return pageBuf, bit32.band(a, PAGE_OFF_MASK)
end

local function writeElfByte(cpu: CpuState, addrLo: number, byteVal: number)
	local pageBuf: buffer, pageOff: number = checkElfWritePage(cpu, addrLo)
	buffer.writeu8(pageBuf, pageOff, bit32.band(byteVal, 0xFF))
end

function AArch64Cpu.readElfBytes(cpu: CpuState, rva: number, byteLen: number): buffer
	local out: buffer = buffer.create(byteLen)
	local a: number = bit32.band(rva, 0xFFFFFFFF)
	for i = 0, byteLen - 1 do
		buffer.writeu8(out, i, readElfByte(cpu, (a + i) % TWO32))
	end
	return out
end

function AArch64Cpu.loadU8(cpu: CpuState, addrLo: number): number
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 1 <= cpu.memSize then
		return buffer.readu8(cpu.memBuf, off)
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil then
		local hoff: number = a - cpu.heapBaseLo
		if hoff >= 0 and hoff < cpu.heapSize then
			return buffer.readu8(hb, hoff)
		end
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 1)
	end
	return readElfByte(cpu, a)
end

function AArch64Cpu.loadS8_32(cpu: CpuState, addrLo: number): number
	return Int64.sext8(AArch64Cpu.loadU8(cpu, addrLo)) % TWO32
end

function AArch64Cpu.loadS8_64(cpu: CpuState, addrLo: number): (number, number)
	local s: number = Int64.sext8(AArch64Cpu.loadU8(cpu, addrLo))
	return s % TWO32, if s < 0 then 0xFFFFFFFF else 0
end

function AArch64Cpu.loadU16(cpu: CpuState, addrLo: number): number
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 2 <= cpu.memSize then
		return buffer.readu16(cpu.memBuf, off)
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil then
		local hoff: number = a - cpu.heapBaseLo
		if hoff >= 0 and hoff < cpu.heapSize then
			if hoff + 2 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: read16 at 0x%08X", a))
			end
			return buffer.readu16(hb, hoff)
		end
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 2)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 2 <= PAGE_SIZE then
		local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "read16")
		return buffer.readu16(pageBuf, pageOff)
	end
	local b0: number = readElfByte(cpu, a)
	local b1: number = readElfByte(cpu, (a + 1) % TWO32)
	return b0 + b1 * 256
end

function AArch64Cpu.loadS16_32(cpu: CpuState, addrLo: number): number
	return Int64.sext16(AArch64Cpu.loadU16(cpu, addrLo)) % TWO32
end

function AArch64Cpu.loadS16_64(cpu: CpuState, addrLo: number): (number, number)
	local s: number = Int64.sext16(AArch64Cpu.loadU16(cpu, addrLo))
	return s % TWO32, if s < 0 then 0xFFFFFFFF else 0
end

function AArch64Cpu.loadU32(cpu: CpuState, addrLo: number): number
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 4 <= cpu.memSize then
		return buffer.readu32(cpu.memBuf, off)
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil then
		local hoff: number = a - cpu.heapBaseLo
		if hoff >= 0 and hoff < cpu.heapSize then
			if hoff + 4 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: read32 at 0x%08X", a))
			end
			return buffer.readu32(hb, hoff)
		end
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 4)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 4 <= PAGE_SIZE then
		local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "read32")
		return buffer.readu32(pageBuf, pageOff)
	end
	local b0: number = readElfByte(cpu, a)
	local b1: number = readElfByte(cpu, (a + 1) % TWO32)
	local b2: number = readElfByte(cpu, (a + 2) % TWO32)
	local b3: number = readElfByte(cpu, (a + 3) % TWO32)
	return b0 + b1 * 256 + b2 * 65536 + b3 * 16777216
end

function AArch64Cpu.loadS32_64(cpu: CpuState, addrLo: number): (number, number)
	local w: number = AArch64Cpu.loadU32(cpu, addrLo)
	return w, if w >= 0x80000000 then 0xFFFFFFFF else 0
end

function AArch64Cpu.loadU64(cpu: CpuState, addrLo: number): (number, number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 8 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		return buffer.readu32(mb, off), buffer.readu32(mb, off + 4)
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil then
		local hoff: number = a - cpu.heapBaseLo
		if hoff >= 0 and hoff < cpu.heapSize then
			if hoff + 8 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: read64 at 0x%08X", a))
			end
			return buffer.readu32(hb, hoff), buffer.readu32(hb, hoff + 4)
		end
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 8)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 8 <= PAGE_SIZE then
		local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "read64")
		return buffer.readu32(pageBuf, pageOff), buffer.readu32(pageBuf, pageOff + 4)
	end
	return AArch64Cpu.loadU32(cpu, a), AArch64Cpu.loadU32(cpu, (a + 4) % TWO32)
end

-- Auto-Lifter v16 zero-allocation fused scalar load-into-register leaf helpers
-- Architectural ARMv8 invariant: memory read & fault checks ALWAYS execute even when `rd == 31` (WZR/XZR).
function AArch64Cpu.loadBInto(cpu: CpuState, rd: number, addrLo: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	local v: number
	if off >= 0 and off + 1 <= cpu.memSize then
		v = buffer.readu8(cpu.memBuf, off)
	else
		local hb: buffer? = cpu.heapBuf
		if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
			v = buffer.readu8(hb, a - cpu.heapBaseLo)
		else
			if cpu.hasForbiddenSpans then
				checkForbiddenElfAccess(cpu, a, 1)
			end
			v = readElfByte(cpu, a)
		end
	end
	if rd < 31 then
		local idx: number = rd + 1
		cpu.xLo[idx] = v
		cpu.xHi[idx] = 0
	end
end

function AArch64Cpu.loadHInto(cpu: CpuState, rd: number, addrLo: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	local v: number
	if off >= 0 and off + 2 <= cpu.memSize then
		v = buffer.readu16(cpu.memBuf, off)
	else
		local hb: buffer? = cpu.heapBuf
		if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
			local hoff: number = a - cpu.heapBaseLo
			if hoff + 2 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: read16 at 0x%08X", a))
			end
			v = buffer.readu16(hb, hoff)
		else
			if cpu.hasForbiddenSpans then
				checkForbiddenElfAccess(cpu, a, 2)
			end
			local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
			if pageOff + 2 <= PAGE_SIZE then
				local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "read16")
				v = buffer.readu16(pageBuf, pageOff)
			else
				local b0: number = readElfByte(cpu, a)
				local b1: number = readElfByte(cpu, (a + 1) % TWO32)
				v = b0 + b1 * 256
			end
		end
	end
	if rd < 31 then
		local idx: number = rd + 1
		cpu.xLo[idx] = v
		cpu.xHi[idx] = 0
	end
end

function AArch64Cpu.loadWInto(cpu: CpuState, rd: number, addrLo: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	local v: number
	if off >= 0 and off + 4 <= cpu.memSize then
		v = buffer.readu32(cpu.memBuf, off)
	else
		local hb: buffer? = cpu.heapBuf
		if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
			local hoff: number = a - cpu.heapBaseLo
			if hoff + 4 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: read32 at 0x%08X", a))
			end
			v = buffer.readu32(hb, hoff)
		else
			if cpu.hasForbiddenSpans then
				checkForbiddenElfAccess(cpu, a, 4)
			end
			local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
			if pageOff + 4 <= PAGE_SIZE then
				local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "read32")
				v = buffer.readu32(pageBuf, pageOff)
			else
				local b0: number = readElfByte(cpu, a)
				local b1: number = readElfByte(cpu, (a + 1) % TWO32)
				local b2: number = readElfByte(cpu, (a + 2) % TWO32)
				local b3: number = readElfByte(cpu, (a + 3) % TWO32)
				v = b0 + b1 * 256 + b2 * 65536 + b3 * 16777216
			end
		end
	end
	if rd < 31 then
		local idx: number = rd + 1
		cpu.xLo[idx] = v
		cpu.xHi[idx] = 0
	end
end

function AArch64Cpu.loadXInto(cpu: CpuState, rd: number, addrLo: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	local lo: number, hi: number
	if off >= 0 and off + 8 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		lo = buffer.readu32(mb, off)
		hi = buffer.readu32(mb, off + 4)
	else
		local hb: buffer? = cpu.heapBuf
		if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
			local hoff: number = a - cpu.heapBaseLo
			if hoff + 8 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: read64 at 0x%08X", a))
			end
			lo = buffer.readu32(hb, hoff)
			hi = buffer.readu32(hb, hoff + 4)
		else
			if cpu.hasForbiddenSpans then
				checkForbiddenElfAccess(cpu, a, 8)
			end
			local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
			if pageOff + 8 <= PAGE_SIZE then
				local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "read64")
				lo = buffer.readu32(pageBuf, pageOff)
				hi = buffer.readu32(pageBuf, pageOff + 4)
			else
				lo = AArch64Cpu.loadU32(cpu, a)
				hi = AArch64Cpu.loadU32(cpu, (a + 4) % TWO32)
			end
		end
	end
	if rd < 31 then
		local idx: number = rd + 1
		cpu.xLo[idx] = lo
		cpu.xHi[idx] = hi
	end
end

-- Auto-Lifter v17 zero-allocation signed scalar load-into-register leaf helpers (always fault-check even if rd == 31)
function AArch64Cpu.loadS8_32Into(cpu: CpuState, rd: number, addrLo: number)
	local v: number = AArch64Cpu.loadU8(cpu, addrLo)
	if rd < 31 then
		local idx: number = rd + 1
		cpu.xLo[idx] = if v >= 128 then v + 0xFFFFFF00 else v
		cpu.xHi[idx] = 0
	end
end

function AArch64Cpu.loadS16_32Into(cpu: CpuState, rd: number, addrLo: number)
	local v: number = AArch64Cpu.loadU16(cpu, addrLo)
	if rd < 31 then
		local idx: number = rd + 1
		cpu.xLo[idx] = if v >= 32768 then v + 0xFFFF0000 else v
		cpu.xHi[idx] = 0
	end
end

function AArch64Cpu.loadS8_64Into(cpu: CpuState, rd: number, addrLo: number)
	local v: number = AArch64Cpu.loadU8(cpu, addrLo)
	if rd < 31 then
		local idx: number = rd + 1
		if v >= 128 then
			cpu.xLo[idx] = v + 0xFFFFFF00
			cpu.xHi[idx] = 0xFFFFFFFF
		else
			cpu.xLo[idx] = v
			cpu.xHi[idx] = 0
		end
	end
end

function AArch64Cpu.loadS16_64Into(cpu: CpuState, rd: number, addrLo: number)
	local v: number = AArch64Cpu.loadU16(cpu, addrLo)
	if rd < 31 then
		local idx: number = rd + 1
		if v >= 32768 then
			cpu.xLo[idx] = v + 0xFFFF0000
			cpu.xHi[idx] = 0xFFFFFFFF
		else
			cpu.xLo[idx] = v
			cpu.xHi[idx] = 0
		end
	end
end

function AArch64Cpu.loadS32_64Into(cpu: CpuState, rd: number, addrLo: number)
	local v: number = AArch64Cpu.loadU32(cpu, addrLo)
	if rd < 31 then
		local idx: number = rd + 1
		cpu.xLo[idx] = v
		cpu.xHi[idx] = if v >= 0x80000000 then 0xFFFFFFFF else 0
	end
end

function AArch64Cpu.loadSInto(cpu: CpuState, vd: number, addrLo: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	local w: number
	if off >= 0 and off + 4 <= cpu.memSize then
		w = buffer.readu32(cpu.memBuf, off)
	else
		local hb: buffer? = cpu.heapBuf
		if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
			local hoff: number = a - cpu.heapBaseLo
			if hoff + 4 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: read32 at 0x%08X", a))
			end
			w = buffer.readu32(hb, hoff)
		else
			if cpu.hasForbiddenSpans then
				checkForbiddenElfAccess(cpu, a, 4)
			end
			local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
			if pageOff + 4 <= PAGE_SIZE then
				local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "read32")
				w = buffer.readu32(pageBuf, pageOff)
			else
				local b0: number = readElfByte(cpu, a)
				local b1: number = readElfByte(cpu, (a + 1) % TWO32)
				local b2: number = readElfByte(cpu, (a + 2) % TWO32)
				local b3: number = readElfByte(cpu, (a + 3) % TWO32)
				w = b0 + b1 * 256 + b2 * 65536 + b3 * 16777216
			end
		end
	end
	local idx: number = vd + 1
	cpu.q0[idx] = w
	cpu.q1[idx] = 0
	cpu.q2[idx] = 0
	cpu.q3[idx] = 0
end

function AArch64Cpu.loadDInto(cpu: CpuState, vd: number, addrLo: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	local lo: number, hi: number
	if off >= 0 and off + 8 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		lo = buffer.readu32(mb, off)
		hi = buffer.readu32(mb, off + 4)
	else
		local hb: buffer? = cpu.heapBuf
		if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
			local hoff: number = a - cpu.heapBaseLo
			if hoff + 8 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: read64 at 0x%08X", a))
			end
			lo = buffer.readu32(hb, hoff)
			hi = buffer.readu32(hb, hoff + 4)
		else
			if cpu.hasForbiddenSpans then
				checkForbiddenElfAccess(cpu, a, 8)
			end
			local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
			if pageOff + 8 <= PAGE_SIZE then
				local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "read64")
				lo = buffer.readu32(pageBuf, pageOff)
				hi = buffer.readu32(pageBuf, pageOff + 4)
			else
				lo = AArch64Cpu.loadU32(cpu, a)
				hi = AArch64Cpu.loadU32(cpu, (a + 4) % TWO32)
			end
		end
	end
	local idx: number = vd + 1
	cpu.q0[idx] = lo
	cpu.q1[idx] = hi
	cpu.q2[idx] = 0
	cpu.q3[idx] = 0
end

-- Zero-allocation 128-bit load directly into flat SoA `q0..q3[v+1]`
function AArch64Cpu.loadQ128Into(cpu: CpuState, v: number, addrLo: number)
	local idx: number = v + 1
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 16 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		cpu.q0[idx] = buffer.readu32(mb, off)
		cpu.q1[idx] = buffer.readu32(mb, off + 4)
		cpu.q2[idx] = buffer.readu32(mb, off + 8)
		cpu.q3[idx] = buffer.readu32(mb, off + 12)
		return
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil then
		local hoff: number = a - cpu.heapBaseLo
		if hoff >= 0 and hoff < cpu.heapSize then
			if hoff + 16 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: read128 at 0x%08X", a))
			end
			cpu.q0[idx] = buffer.readu32(hb, hoff)
			cpu.q1[idx] = buffer.readu32(hb, hoff + 4)
			cpu.q2[idx] = buffer.readu32(hb, hoff + 8)
			cpu.q3[idx] = buffer.readu32(hb, hoff + 12)
			return
		end
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 16)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 16 <= PAGE_SIZE then
		local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "read128")
		cpu.q0[idx] = buffer.readu32(pageBuf, pageOff)
		cpu.q1[idx] = buffer.readu32(pageBuf, pageOff + 4)
		cpu.q2[idx] = buffer.readu32(pageBuf, pageOff + 8)
		cpu.q3[idx] = buffer.readu32(pageBuf, pageOff + 12)
		return
	end
	cpu.q0[idx] = AArch64Cpu.loadU32(cpu, a)
	cpu.q1[idx] = AArch64Cpu.loadU32(cpu, (a + 4) % TWO32)
	cpu.q2[idx] = AArch64Cpu.loadU32(cpu, (a + 8) % TWO32)
	cpu.q3[idx] = AArch64Cpu.loadU32(cpu, (a + 12) % TWO32)
end

-- Auto-Lifter v13 zero-allocation fused paired loads (`LDP` / `LDNP` for W, X, D, Q)
function AArch64Cpu.loadPairU32(cpu: CpuState, r1: number, r2: number, addrLo: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	local w1: number, w2: number
	if off >= 0 and off + 8 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		w1 = buffer.readu32(mb, off)
		w2 = buffer.readu32(mb, off + 4)
	else
		local hb: buffer? = cpu.heapBuf
		if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
			local hoff: number = a - cpu.heapBaseLo
			if hoff + 8 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: readPair32 at 0x%08X", a))
			end
			w1 = buffer.readu32(hb, hoff)
			w2 = buffer.readu32(hb, hoff + 4)
		else
			if cpu.hasForbiddenSpans then
				checkForbiddenElfAccess(cpu, a, 8)
			end
			local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
			if pageOff + 8 <= PAGE_SIZE then
				local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "readPair32")
				w1 = buffer.readu32(pageBuf, pageOff)
				w2 = buffer.readu32(pageBuf, pageOff + 4)
			else
				w1 = AArch64Cpu.loadU32(cpu, a)
				w2 = AArch64Cpu.loadU32(cpu, (a + 4) % TWO32)
			end
		end
	end
	local xLo: { number } = cpu.xLo
	local xHi: { number } = cpu.xHi
	if r1 < 31 then
		local i1: number = r1 + 1
		xLo[i1] = w1
		xHi[i1] = 0
	end
	if r2 < 31 then
		local i2: number = r2 + 1
		xLo[i2] = w2
		xHi[i2] = 0
	end
end

function AArch64Cpu.loadPairU64(cpu: CpuState, r1: number, r2: number, addrLo: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	local l1: number, h1: number, l2: number, h2: number
	if off >= 0 and off + 16 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		l1 = buffer.readu32(mb, off)
		h1 = buffer.readu32(mb, off + 4)
		l2 = buffer.readu32(mb, off + 8)
		h2 = buffer.readu32(mb, off + 12)
	else
		local hb: buffer? = cpu.heapBuf
		if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
			local hoff: number = a - cpu.heapBaseLo
			if hoff + 16 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: readPair64 at 0x%08X", a))
			end
			l1 = buffer.readu32(hb, hoff)
			h1 = buffer.readu32(hb, hoff + 4)
			l2 = buffer.readu32(hb, hoff + 8)
			h2 = buffer.readu32(hb, hoff + 12)
		else
			if cpu.hasForbiddenSpans then
				checkForbiddenElfAccess(cpu, a, 16)
			end
			local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
			if pageOff + 16 <= PAGE_SIZE then
				local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "readPair64")
				l1 = buffer.readu32(pageBuf, pageOff)
				h1 = buffer.readu32(pageBuf, pageOff + 4)
				l2 = buffer.readu32(pageBuf, pageOff + 8)
				h2 = buffer.readu32(pageBuf, pageOff + 12)
			else
				l1, h1 = AArch64Cpu.loadU64(cpu, a)
				l2, h2 = AArch64Cpu.loadU64(cpu, (a + 8) % TWO32)
			end
		end
	end
	local xLo: { number } = cpu.xLo
	local xHi: { number } = cpu.xHi
	if r1 < 31 then
		local i1: number = r1 + 1
		xLo[i1] = l1
		xHi[i1] = h1
	end
	if r2 < 31 then
		local i2: number = r2 + 1
		xLo[i2] = l2
		xHi[i2] = h2
	end
end

function AArch64Cpu.loadPairD64Into(cpu: CpuState, v1: number, v2: number, addrLo: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	local l1: number, h1: number, l2: number, h2: number
	if off >= 0 and off + 16 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		l1 = buffer.readu32(mb, off)
		h1 = buffer.readu32(mb, off + 4)
		l2 = buffer.readu32(mb, off + 8)
		h2 = buffer.readu32(mb, off + 12)
	else
		local hb: buffer? = cpu.heapBuf
		if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
			local hoff: number = a - cpu.heapBaseLo
			if hoff + 16 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: readPairD64 at 0x%08X", a))
			end
			l1 = buffer.readu32(hb, hoff)
			h1 = buffer.readu32(hb, hoff + 4)
			l2 = buffer.readu32(hb, hoff + 8)
			h2 = buffer.readu32(hb, hoff + 12)
		else
			if cpu.hasForbiddenSpans then
				checkForbiddenElfAccess(cpu, a, 16)
			end
			local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
			if pageOff + 16 <= PAGE_SIZE then
				local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "readPairD64")
				l1 = buffer.readu32(pageBuf, pageOff)
				h1 = buffer.readu32(pageBuf, pageOff + 4)
				l2 = buffer.readu32(pageBuf, pageOff + 8)
				h2 = buffer.readu32(pageBuf, pageOff + 12)
			else
				l1, h1 = AArch64Cpu.loadU64(cpu, a)
				l2, h2 = AArch64Cpu.loadU64(cpu, (a + 8) % TWO32)
			end
		end
	end
	local i1: number = v1 + 1
	local i2: number = v2 + 1
	cpu.q0[i1] = l1; cpu.q1[i1] = h1; cpu.q2[i1] = 0; cpu.q3[i1] = 0
	cpu.q0[i2] = l2; cpu.q1[i2] = h2; cpu.q2[i2] = 0; cpu.q3[i2] = 0
end

function AArch64Cpu.loadPairQ128Into(cpu: CpuState, v1: number, v2: number, addrLo: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	local i1: number = v1 + 1
	local i2: number = v2 + 1
	if off >= 0 and off + 32 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		local a0 = buffer.readu32(mb, off); local a1 = buffer.readu32(mb, off + 4)
		local a2 = buffer.readu32(mb, off + 8); local a3 = buffer.readu32(mb, off + 12)
		local b0 = buffer.readu32(mb, off + 16); local b1 = buffer.readu32(mb, off + 20)
		local b2 = buffer.readu32(mb, off + 24); local b3 = buffer.readu32(mb, off + 28)
		cpu.q0[i1] = a0; cpu.q1[i1] = a1; cpu.q2[i1] = a2; cpu.q3[i1] = a3
		cpu.q0[i2] = b0; cpu.q1[i2] = b1; cpu.q2[i2] = b2; cpu.q3[i2] = b3
		return
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
		local hoff: number = a - cpu.heapBaseLo
		if hoff + 32 > cpu.heapSize then
			error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: readPairQ128 at 0x%08X", a))
		end
		local a0 = buffer.readu32(hb, hoff); local a1 = buffer.readu32(hb, hoff + 4)
		local a2 = buffer.readu32(hb, hoff + 8); local a3 = buffer.readu32(hb, hoff + 12)
		local b0 = buffer.readu32(hb, hoff + 16); local b1 = buffer.readu32(hb, hoff + 20)
		local b2 = buffer.readu32(hb, hoff + 24); local b3 = buffer.readu32(hb, hoff + 28)
		cpu.q0[i1] = a0; cpu.q1[i1] = a1; cpu.q2[i1] = a2; cpu.q3[i1] = a3
		cpu.q0[i2] = b0; cpu.q1[i2] = b1; cpu.q2[i2] = b2; cpu.q3[i2] = b3
		return
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 32)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 32 <= PAGE_SIZE then
		local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "readPairQ128")
		local a0 = buffer.readu32(pageBuf, pageOff); local a1 = buffer.readu32(pageBuf, pageOff + 4)
		local a2 = buffer.readu32(pageBuf, pageOff + 8); local a3 = buffer.readu32(pageBuf, pageOff + 12)
		local b0 = buffer.readu32(pageBuf, pageOff + 16); local b1 = buffer.readu32(pageBuf, pageOff + 20)
		local b2 = buffer.readu32(pageBuf, pageOff + 24); local b3 = buffer.readu32(pageBuf, pageOff + 28)
		cpu.q0[i1] = a0; cpu.q1[i1] = a1; cpu.q2[i1] = a2; cpu.q3[i1] = a3
		cpu.q0[i2] = b0; cpu.q1[i2] = b1; cpu.q2[i2] = b2; cpu.q3[i2] = b3
		return
	end
	AArch64Cpu.loadQ128Into(cpu, v1, a)
	AArch64Cpu.loadQ128Into(cpu, v2, (a + 16) % TWO32)
end

function AArch64Cpu.loadQ128(cpu: CpuState, addrLo: number): Q128
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 16 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		return {
			s0 = buffer.readu32(mb, off),
			s1 = buffer.readu32(mb, off + 4),
			s2 = buffer.readu32(mb, off + 8),
			s3 = buffer.readu32(mb, off + 12),
		}
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil then
		local hoff: number = a - cpu.heapBaseLo
		if hoff >= 0 and hoff < cpu.heapSize then
			if hoff + 16 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: read128 at 0x%08X", a))
			end
			return {
				s0 = buffer.readu32(hb, hoff),
				s1 = buffer.readu32(hb, hoff + 4),
				s2 = buffer.readu32(hb, hoff + 8),
				s3 = buffer.readu32(hb, hoff + 12),
			}
		end
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 16)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 16 <= PAGE_SIZE then
		local pageBuf: buffer = readElfPageFast(cpu, bit32.band(a, PAGE_MASK), a, "read128")
		return {
			s0 = buffer.readu32(pageBuf, pageOff),
			s1 = buffer.readu32(pageBuf, pageOff + 4),
			s2 = buffer.readu32(pageBuf, pageOff + 8),
			s3 = buffer.readu32(pageBuf, pageOff + 12),
		}
	end
	return {
		s0 = AArch64Cpu.loadU32(cpu, a),
		s1 = AArch64Cpu.loadU32(cpu, (a + 4) % TWO32),
		s2 = AArch64Cpu.loadU32(cpu, (a + 8) % TWO32),
		s3 = AArch64Cpu.loadU32(cpu, (a + 12) % TWO32),
	}
end

function AArch64Cpu.storeU8(cpu: CpuState, addrLo: number, val: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 1 <= cpu.memSize then
		buffer.writeu8(cpu.memBuf, off, bit32.band(val, 0xFF))
		return
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil then
		local hoff: number = a - cpu.heapBaseLo
		if hoff >= 0 and hoff < cpu.heapSize then
			buffer.writeu8(hb, hoff, bit32.band(val, 0xFF))
			return
		end
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 1)
	end
	writeElfByte(cpu, a, val)
end

function AArch64Cpu.storeU16(cpu: CpuState, addrLo: number, val: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 2 <= cpu.memSize then
		buffer.writeu16(cpu.memBuf, off, bit32.band(val, 0xFFFF))
		return
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil then
		local hoff: number = a - cpu.heapBaseLo
		if hoff >= 0 and hoff < cpu.heapSize then
			if hoff + 2 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: write16 at 0x%08X", a))
			end
			buffer.writeu16(hb, hoff, bit32.band(val, 0xFFFF))
			return
		end
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 2)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 2 <= PAGE_SIZE then
		local pageBuf: buffer = checkElfWritePage(cpu, a)
		buffer.writeu16(pageBuf, pageOff, bit32.band(val, 0xFFFF))
		return
	end
	-- Pre-check both pages before mutating any byte (atomic fail-closed write protect)
	checkElfWritePage(cpu, a)
	checkElfWritePage(cpu, (a + 1) % TWO32)
	writeElfByte(cpu, a, bit32.band(val, 0xFF))
	writeElfByte(cpu, (a + 1) % TWO32, bit32.band(bit32.rshift(val, 8), 0xFF))
end

function AArch64Cpu.storeU32(cpu: CpuState, addrLo: number, val: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 4 <= cpu.memSize then
		buffer.writeu32(cpu.memBuf, off, bit32.band(val, 0xFFFFFFFF))
		return
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil then
		local hoff: number = a - cpu.heapBaseLo
		if hoff >= 0 and hoff < cpu.heapSize then
			if hoff + 4 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: write32 at 0x%08X", a))
			end
			buffer.writeu32(hb, hoff, bit32.band(val, 0xFFFFFFFF))
			return
		end
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 4)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 4 <= PAGE_SIZE then
		local pageBuf: buffer = checkElfWritePage(cpu, a)
		buffer.writeu32(pageBuf, pageOff, bit32.band(val, 0xFFFFFFFF))
		return
	end
	checkElfWritePage(cpu, a)
	checkElfWritePage(cpu, (a + 3) % TWO32)
	local u: number = bit32.band(val, 0xFFFFFFFF)
	writeElfByte(cpu, a, bit32.band(u, 0xFF))
	writeElfByte(cpu, (a + 1) % TWO32, bit32.band(bit32.rshift(u, 8), 0xFF))
	writeElfByte(cpu, (a + 2) % TWO32, bit32.band(bit32.rshift(u, 16), 0xFF))
	writeElfByte(cpu, (a + 3) % TWO32, bit32.band(bit32.rshift(u, 24), 0xFF))
end

function AArch64Cpu.storeU64(cpu: CpuState, addrLo: number, lo: number, hi: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 8 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		buffer.writeu32(mb, off, bit32.band(lo, 0xFFFFFFFF))
		buffer.writeu32(mb, off + 4, bit32.band(hi, 0xFFFFFFFF))
		return
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil then
		local hoff: number = a - cpu.heapBaseLo
		if hoff >= 0 and hoff < cpu.heapSize then
			if hoff + 8 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: write64 at 0x%08X", a))
			end
			buffer.writeu32(hb, hoff, bit32.band(lo, 0xFFFFFFFF))
			buffer.writeu32(hb, hoff + 4, bit32.band(hi, 0xFFFFFFFF))
			return
		end
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 8)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 8 <= PAGE_SIZE then
		local pageBuf: buffer = checkElfWritePage(cpu, a)
		buffer.writeu32(pageBuf, pageOff, bit32.band(lo, 0xFFFFFFFF))
		buffer.writeu32(pageBuf, pageOff + 4, bit32.band(hi, 0xFFFFFFFF))
		return
	end
	checkElfWritePage(cpu, a)
	checkElfWritePage(cpu, (a + 7) % TWO32)
	AArch64Cpu.storeU32(cpu, a, lo)
	AArch64Cpu.storeU32(cpu, (a + 4) % TWO32, hi)
end

-- Zero-allocation 128-bit store directly from flat SoA `q0..q3[v+1]`
function AArch64Cpu.storeQ128From(cpu: CpuState, v: number, addrLo: number)
	local idx: number = v + 1
	local s0: number = cpu.q0[idx]
	local s1: number = cpu.q1[idx]
	local s2: number = cpu.q2[idx]
	local s3: number = cpu.q3[idx]
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 16 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		buffer.writeu32(mb, off, s0)
		buffer.writeu32(mb, off + 4, s1)
		buffer.writeu32(mb, off + 8, s2)
		buffer.writeu32(mb, off + 12, s3)
		return
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil then
		local hoff: number = a - cpu.heapBaseLo
		if hoff >= 0 and hoff < cpu.heapSize then
			if hoff + 16 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: write128 at 0x%08X", a))
			end
			buffer.writeu32(hb, hoff, s0)
			buffer.writeu32(hb, hoff + 4, s1)
			buffer.writeu32(hb, hoff + 8, s2)
			buffer.writeu32(hb, hoff + 12, s3)
			return
		end
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 16)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 16 <= PAGE_SIZE then
		local pageBuf: buffer = checkElfWritePage(cpu, a)
		buffer.writeu32(pageBuf, pageOff, s0)
		buffer.writeu32(pageBuf, pageOff + 4, s1)
		buffer.writeu32(pageBuf, pageOff + 8, s2)
		buffer.writeu32(pageBuf, pageOff + 12, s3)
		return
	end
	checkElfWritePage(cpu, a)
	checkElfWritePage(cpu, (a + 15) % TWO32)
	AArch64Cpu.storeU32(cpu, a, s0)
	AArch64Cpu.storeU32(cpu, (a + 4) % TWO32, s1)
	AArch64Cpu.storeU32(cpu, (a + 8) % TWO32, s2)
	AArch64Cpu.storeU32(cpu, (a + 12) % TWO32, s3)
end

-- Auto-Lifter v13 zero-allocation fused paired stores (`STP` / `STNP` for W, X, D, Q)
function AArch64Cpu.storePairU32(cpu: CpuState, addrLo: number, w1: number, w2: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local u1: number = bit32.band(w1, 0xFFFFFFFF)
	local u2: number = bit32.band(w2, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 8 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		buffer.writeu32(mb, off, u1)
		buffer.writeu32(mb, off + 4, u2)
		return
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
		local hoff: number = a - cpu.heapBaseLo
		if hoff + 8 > cpu.heapSize then
			error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: writePair32 at 0x%08X", a))
		end
		buffer.writeu32(hb, hoff, u1)
		buffer.writeu32(hb, hoff + 4, u2)
		return
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 8)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 8 <= PAGE_SIZE then
		local pageBuf: buffer = checkElfWritePage(cpu, a)
		buffer.writeu32(pageBuf, pageOff, u1)
		buffer.writeu32(pageBuf, pageOff + 4, u2)
		return
	end
	AArch64Cpu.storeU32(cpu, a, u1)
	AArch64Cpu.storeU32(cpu, (a + 4) % TWO32, u2)
end

function AArch64Cpu.storePairU64(cpu: CpuState, addrLo: number, lo1: number, hi1: number, lo2: number, hi2: number)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local l1: number = bit32.band(lo1, 0xFFFFFFFF)
	local h1: number = bit32.band(hi1, 0xFFFFFFFF)
	local l2: number = bit32.band(lo2, 0xFFFFFFFF)
	local h2: number = bit32.band(hi2, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 16 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		buffer.writeu32(mb, off, l1)
		buffer.writeu32(mb, off + 4, h1)
		buffer.writeu32(mb, off + 8, l2)
		buffer.writeu32(mb, off + 12, h2)
		return
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
		local hoff: number = a - cpu.heapBaseLo
		if hoff + 16 > cpu.heapSize then
			error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: writePair64 at 0x%08X", a))
		end
		buffer.writeu32(hb, hoff, l1)
		buffer.writeu32(hb, hoff + 4, h1)
		buffer.writeu32(hb, hoff + 8, l2)
		buffer.writeu32(hb, hoff + 12, h2)
		return
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 16)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 16 <= PAGE_SIZE then
		local pageBuf: buffer = checkElfWritePage(cpu, a)
		buffer.writeu32(pageBuf, pageOff, l1)
		buffer.writeu32(pageBuf, pageOff + 4, h1)
		buffer.writeu32(pageBuf, pageOff + 8, l2)
		buffer.writeu32(pageBuf, pageOff + 12, h2)
		return
	end
	AArch64Cpu.storeU64(cpu, a, l1, h1)
	AArch64Cpu.storeU64(cpu, (a + 8) % TWO32, l2, h2)
end

function AArch64Cpu.storePairD64From(cpu: CpuState, v1: number, v2: number, addrLo: number)
	local i1: number = v1 + 1
	local i2: number = v2 + 1
	AArch64Cpu.storePairU64(cpu, addrLo, cpu.q0[i1], cpu.q1[i1], cpu.q0[i2], cpu.q1[i2])
end

function AArch64Cpu.storePairQ128From(cpu: CpuState, v1: number, v2: number, addrLo: number)
	local i1: number = v1 + 1
	local i2: number = v2 + 1
	local a0: number = cpu.q0[i1]; local a1: number = cpu.q1[i1]
	local a2: number = cpu.q2[i1]; local a3: number = cpu.q3[i1]
	local b0: number = cpu.q0[i2]; local b1: number = cpu.q1[i2]
	local b2: number = cpu.q2[i2]; local b3: number = cpu.q3[i2]
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 32 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		buffer.writeu32(mb, off, a0); buffer.writeu32(mb, off + 4, a1)
		buffer.writeu32(mb, off + 8, a2); buffer.writeu32(mb, off + 12, a3)
		buffer.writeu32(mb, off + 16, b0); buffer.writeu32(mb, off + 20, b1)
		buffer.writeu32(mb, off + 24, b2); buffer.writeu32(mb, off + 28, b3)
		return
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil and a >= cpu.heapBaseLo and a < cpu.heapBaseLo + cpu.heapSize then
		local hoff: number = a - cpu.heapBaseLo
		if hoff + 32 > cpu.heapSize then
			error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: writePairQ128 at 0x%08X", a))
		end
		buffer.writeu32(hb, hoff, a0); buffer.writeu32(hb, hoff + 4, a1)
		buffer.writeu32(hb, hoff + 8, a2); buffer.writeu32(hb, hoff + 12, a3)
		buffer.writeu32(hb, hoff + 16, b0); buffer.writeu32(hb, hoff + 20, b1)
		buffer.writeu32(hb, hoff + 24, b2); buffer.writeu32(hb, hoff + 28, b3)
		return
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 32)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 32 <= PAGE_SIZE then
		local pageBuf: buffer = checkElfWritePage(cpu, a)
		buffer.writeu32(pageBuf, pageOff, a0); buffer.writeu32(pageBuf, pageOff + 4, a1)
		buffer.writeu32(pageBuf, pageOff + 8, a2); buffer.writeu32(pageBuf, pageOff + 12, a3)
		buffer.writeu32(pageBuf, pageOff + 16, b0); buffer.writeu32(pageBuf, pageOff + 20, b1)
		buffer.writeu32(pageBuf, pageOff + 24, b2); buffer.writeu32(pageBuf, pageOff + 28, b3)
		return
	end
	AArch64Cpu.storeQ128From(cpu, v1, a)
	AArch64Cpu.storeQ128From(cpu, v2, (a + 16) % TWO32)
end

function AArch64Cpu.storeQ128(cpu: CpuState, addrLo: number, qval: Q128)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local off: number = a - cpu.arenaBaseLo
	if off >= 0 and off + 16 <= cpu.memSize then
		local mb: buffer = cpu.memBuf
		buffer.writeu32(mb, off, bit32.band(qval.s0, 0xFFFFFFFF))
		buffer.writeu32(mb, off + 4, bit32.band(qval.s1, 0xFFFFFFFF))
		buffer.writeu32(mb, off + 8, bit32.band(qval.s2, 0xFFFFFFFF))
		buffer.writeu32(mb, off + 12, bit32.band(qval.s3, 0xFFFFFFFF))
		return
	end
	local hb: buffer? = cpu.heapBuf
	if hb ~= nil then
		local hoff: number = a - cpu.heapBaseLo
		if hoff >= 0 and hoff < cpu.heapSize then
			if hoff + 16 > cpu.heapSize then
				error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: write128 at 0x%08X", a))
			end
			buffer.writeu32(hb, hoff, bit32.band(qval.s0, 0xFFFFFFFF))
			buffer.writeu32(hb, hoff + 4, bit32.band(qval.s1, 0xFFFFFFFF))
			buffer.writeu32(hb, hoff + 8, bit32.band(qval.s2, 0xFFFFFFFF))
			buffer.writeu32(hb, hoff + 12, bit32.band(qval.s3, 0xFFFFFFFF))
			return
		end
	end
	if cpu.hasForbiddenSpans then
		checkForbiddenElfAccess(cpu, a, 16)
	end
	local pageOff: number = bit32.band(a, PAGE_OFF_MASK)
	if pageOff + 16 <= PAGE_SIZE then
		local pageBuf: buffer = checkElfWritePage(cpu, a)
		buffer.writeu32(pageBuf, pageOff, bit32.band(qval.s0, 0xFFFFFFFF))
		buffer.writeu32(pageBuf, pageOff + 4, bit32.band(qval.s1, 0xFFFFFFFF))
		buffer.writeu32(pageBuf, pageOff + 8, bit32.band(qval.s2, 0xFFFFFFFF))
		buffer.writeu32(pageBuf, pageOff + 12, bit32.band(qval.s3, 0xFFFFFFFF))
		return
	end
	checkElfWritePage(cpu, a)
	checkElfWritePage(cpu, (a + 15) % TWO32)
	AArch64Cpu.storeU32(cpu, a, qval.s0)
	AArch64Cpu.storeU32(cpu, (a + 4) % TWO32, qval.s1)
	AArch64Cpu.storeU32(cpu, (a + 8) % TWO32, qval.s2)
	AArch64Cpu.storeU32(cpu, (a + 12) % TWO32, qval.s3)
end

-- ============================================================================
-- Auto-Wired `libc_pure` PLT HLE Bridge (Cross-Arena & Sparse Real-RVA ELF Pages)
-- ============================================================================

function AArch64Cpu.callLibcPure(cpu: CpuState, sym: string)
	local x0Lo: number, x0Hi: number = AArch64Cpu.getX(cpu, 0)
	local x1Lo: number = cpu.xLo[2]
	local x2Lo: number, x2Hi: number = AArch64Cpu.getX(cpu, 2)

	if sym == "strcmp" then
		local diff: number = 0
		local i: number = 0
		while true do
			local c0: number = AArch64Cpu.loadU8(cpu, (x0Lo + i) % TWO32)
			local c1: number = AArch64Cpu.loadU8(cpu, (x1Lo + i) % TWO32)
			if c0 ~= c1 or c0 == 0 then
				diff = c0 - c1
				break
			end
			i += 1
		end
		AArch64Cpu.setW(cpu, 0, diff % TWO32)
	elseif sym == "strncmp" then
		if x2Hi ~= 0 then
			error("FAIL_CLOSED_LIBC_PURE_HUGE_LEN: strncmp n >= 2^32")
		end
		local diff: number = 0
		for i = 0, x2Lo - 1 do
			local c0: number = AArch64Cpu.loadU8(cpu, (x0Lo + i) % TWO32)
			local c1: number = AArch64Cpu.loadU8(cpu, (x1Lo + i) % TWO32)
			if c0 ~= c1 or c0 == 0 then
				diff = c0 - c1
				break
			end
		end
		AArch64Cpu.setW(cpu, 0, diff % TWO32)
	elseif sym == "memcmp" then
		if x2Hi ~= 0 then
			error("FAIL_CLOSED_LIBC_PURE_HUGE_LEN: memcmp n >= 2^32")
		end
		local diff: number = 0
		for i = 0, x2Lo - 1 do
			local c0: number = AArch64Cpu.loadU8(cpu, (x0Lo + i) % TWO32)
			local c1: number = AArch64Cpu.loadU8(cpu, (x1Lo + i) % TWO32)
			if c0 ~= c1 then
				diff = c0 - c1
				break
			end
		end
		AArch64Cpu.setW(cpu, 0, diff % TWO32)
	elseif sym == "strlen" then
		local len: number = 0
		while AArch64Cpu.loadU8(cpu, (x0Lo + len) % TWO32) ~= 0 do
			len += 1
		end
		AArch64Cpu.setX(cpu, 0, len, 0)
	elseif sym == "memchr" then
		if x2Hi ~= 0 then
			error("FAIL_CLOSED_LIBC_PURE_HUGE_LEN: memchr n >= 2^32")
		end
		local target: number = bit32.band(x1Lo, 0xFF)
		local found: boolean = false
		local foundOff: number = 0
		for i = 0, x2Lo - 1 do
			if AArch64Cpu.loadU8(cpu, (x0Lo + i) % TWO32) == target then
				found = true
				foundOff = i
				break
			end
		end
		if found then
			local rlo: number, rhi: number = Int64.add64(x0Lo, x0Hi, foundOff, 0)
			AArch64Cpu.setX(cpu, 0, rlo, rhi)
		else
			AArch64Cpu.setX(cpu, 0, 0, 0)
		end
	elseif sym == "memset" then
		if x2Hi ~= 0 then
			error("FAIL_CLOSED_LIBC_PURE_HUGE_LEN: memset n >= 2^32")
		end
		local bval: number = bit32.band(x1Lo, 0xFF)
		for i = 0, x2Lo - 1 do
			AArch64Cpu.storeU8(cpu, (x0Lo + i) % TWO32, bval)
		end
		AArch64Cpu.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "OPENSSL_cleanse" then
		if cpu.xHi[2] ~= 0 then
			error("FAIL_CLOSED_LIBC_PURE_HUGE_LEN: OPENSSL_cleanse len >= 2^32")
		end
		local n: number = x1Lo
		if n > 0 then
			local a: number = bit32.band(x0Lo, 0xFFFFFFFF)
			local off: number = a - cpu.arenaBaseLo
			if off >= 0 and off + n <= cpu.memSize then
				buffer.fill(cpu.memBuf, off, 0, n)
			else
				local hb: buffer? = cpu.heapBuf
				if hb ~= nil and a >= cpu.heapBaseLo and (a - cpu.heapBaseLo) + n <= cpu.heapSize then
					buffer.fill(hb, a - cpu.heapBaseLo, 0, n)
				else
					for i = 0, n - 1 do
						AArch64Cpu.storeU8(cpu, (a + i) % TWO32, 0)
					end
				end
			end
			local endLo: number, endHi: number = Int64.add64(x0Lo, x0Hi, n, 0)
			AArch64Cpu.setX(cpu, 0, endLo, endHi)
			AArch64Cpu.setX(cpu, 1, 0, 0)
		end
	elseif sym == "memcpy" or sym == "memmove" then
		if x2Hi ~= 0 then
			error("FAIL_CLOSED_LIBC_PURE_HUGE_LEN: " .. sym .. " n >= 2^32")
		end
		local n: number = x2Lo
		if n > 0 and x0Lo ~= x1Lo then
			if x0Lo < x1Lo or x0Lo >= x1Lo + n then
				for i = 0, n - 1 do
					local b: number = AArch64Cpu.loadU8(cpu, (x1Lo + i) % TWO32)
					AArch64Cpu.storeU8(cpu, (x0Lo + i) % TWO32, b)
				end
			else
				for i = n - 1, 0, -1 do
					local b: number = AArch64Cpu.loadU8(cpu, (x1Lo + i) % TWO32)
					AArch64Cpu.storeU8(cpu, (x0Lo + i) % TWO32, b)
				end
			end
		end
		AArch64Cpu.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "strcpy" then
		local i: number = 0
		while true do
			local b: number = AArch64Cpu.loadU8(cpu, (x1Lo + i) % TWO32)
			AArch64Cpu.storeU8(cpu, (x0Lo + i) % TWO32, b)
			if b == 0 then
				break
			end
			i += 1
		end
		AArch64Cpu.setX(cpu, 0, x0Lo, x0Hi)
	else
		error("FAIL_CLOSED_UNSUPPORTED_PLT_HLE: " .. sym)
	end

	cpu.hleCounts[sym] = (cpu.hleCounts[sym] or 0) + 1
end

-- ============================================================================
-- Auto-Wired Deterministic Heap Allocator PLT HLE Bridge (12/12 Allocator PLTs)
-- ============================================================================

function AArch64Cpu.callHeapHle(cpu: CpuState, sym: string)
	local heap: DeterministicHeap? = cpu.heap
	if heap == nil then
		error("FAIL_CLOSED_HEAP_NOT_ENABLED: callHeapHle(" .. sym .. ") called without enabled heap")
	end

	local x0Lo: number, x0Hi: number = AArch64Cpu.getX(cpu, 0)
	local x1Lo: number, x1Hi: number = AArch64Cpu.getX(cpu, 1)
	local x2Lo: number, x2Hi: number = AArch64Cpu.getX(cpu, 2)

	if sym == "_Znwm" or sym == "_Znam" then
		local ptr: number = HeapAllocator.newThrowing(heap, x0Lo, x0Hi)
		AArch64Cpu.setX(cpu, 0, ptr, 0)
	elseif sym == "_ZnwmRKSt9nothrow_t" then
		local ptr: number = HeapAllocator.newNothrow(heap, x0Lo, x0Hi)
		AArch64Cpu.setX(cpu, 0, ptr, 0)
	elseif sym == "_ZnwmSt11align_val_t" then
		local ptr: number = HeapAllocator.newAlignedThrowing(heap, x0Lo, x0Hi, x1Lo, x1Hi)
		AArch64Cpu.setX(cpu, 0, ptr, 0)
	elseif sym == "_ZdlPv" or sym == "_ZdaPv" or sym == "free" then
		HeapAllocator.free(heap, x0Lo, x0Hi)
	elseif sym == "_ZdlPvSt11align_val_t" then
		HeapAllocator.deleteAligned(heap, x0Lo, x0Hi, x1Lo, x1Hi)
	elseif sym == "malloc" then
		local ptr: number = HeapAllocator.malloc(heap, x0Lo, x0Hi)
		AArch64Cpu.setX(cpu, 0, ptr, 0)
	elseif sym == "calloc" then
		local ptr: number = HeapAllocator.calloc(heap, x0Lo, x0Hi, x1Lo, x1Hi)
		AArch64Cpu.setX(cpu, 0, ptr, 0)
	elseif sym == "realloc" then
		local ptr: number = HeapAllocator.realloc(heap, x0Lo, x0Hi, x1Lo, x1Hi)
		AArch64Cpu.setX(cpu, 0, ptr, 0)
	elseif sym == "posix_memalign" then
		local rc: number, ptr: number = HeapAllocator.posixMemalign(heap, x1Lo, x1Hi, x2Lo, x2Hi)
		if rc == 0 then
			if x0Hi ~= 0 then
				error(string.format("FAIL_CLOSED_UNMAPPED_ELF_RVA: posix_memalign memptr upper32=0x%08X", x0Hi))
			end
			AArch64Cpu.storeU64(cpu, x0Lo, ptr, 0)
		end
		AArch64Cpu.setW(cpu, 0, rc)
	else
		error("FAIL_CLOSED_UNSUPPORTED_HEAP_HLE: " .. sym)
	end

	cpu.hleCounts[sym] = (cpu.hleCounts[sym] or 0) + 1
end

-- ============================================================================
-- Session-20 NEON Structure Loads (`LD1R`, `LD1/LD2/LD3/LD4` Full & Single-Lane)
-- ============================================================================

function AArch64Cpu.ld1r(cpu: CpuState, dstIdx: number, addrLo: number, vas: string)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	if vas == "8b" then
		AArch64Cpu.setQ(cpu, dstIdx, Neon128.dup8bU8(AArch64Cpu.loadU8(cpu, a)))
	elseif vas == "16b" then
		AArch64Cpu.setQ(cpu, dstIdx, Neon128.dup16bU8(AArch64Cpu.loadU8(cpu, a)))
	elseif vas == "4h" then
		AArch64Cpu.setQ(cpu, dstIdx, Neon128.dup4hU16(AArch64Cpu.loadU16(cpu, a)))
	elseif vas == "8h" then
		AArch64Cpu.setQ(cpu, dstIdx, Neon128.dup8hU16(AArch64Cpu.loadU16(cpu, a)))
	elseif vas == "2s" then
		AArch64Cpu.setQ(cpu, dstIdx, Neon128.dup2sU32(AArch64Cpu.loadU32(cpu, a)))
	elseif vas == "4s" then
		AArch64Cpu.setQ(cpu, dstIdx, Neon128.dup4sU32(AArch64Cpu.loadU32(cpu, a)))
	elseif vas == "1d" then
		local lo: number, hi: number = AArch64Cpu.loadU64(cpu, a)
		AArch64Cpu.setD(cpu, dstIdx, lo, hi)
	elseif vas == "2d" then
		local lo: number, hi: number = AArch64Cpu.loadU64(cpu, a)
		AArch64Cpu.setQ(cpu, dstIdx, { s0 = lo, s1 = hi, s2 = lo, s3 = hi })
	else
		error("FAIL_CLOSED_UNSUPPORTED_LD1R_VAS: " .. vas)
	end
end

function AArch64Cpu.ldStruct(
	cpu: CpuState,
	r0: number,
	r1: number,
	r2: number,
	r3: number,
	nRegs: number,
	addrLo: number,
	vas: string
)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local regs: { number } = { r0, r1, r2, r3 }
	local elemBytes: number
	local lanes: number
	if vas == "8b" then elemBytes, lanes = 1, 8
	elseif vas == "16b" then elemBytes, lanes = 1, 16
	elseif vas == "4h" then elemBytes, lanes = 2, 4
	elseif vas == "8h" then elemBytes, lanes = 2, 8
	elseif vas == "2s" then elemBytes, lanes = 4, 2
	elseif vas == "4s" then elemBytes, lanes = 4, 4
	elseif vas == "1d" then elemBytes, lanes = 8, 1
	elseif vas == "2d" then elemBytes, lanes = 8, 2
	else
		error("FAIL_CLOSED_UNSUPPORTED_LDSTRUCT_VAS: " .. vas)
	end
	local acc: { Q128 } = table.create(nRegs)
	for k = 1, nRegs do
		acc[k] = { s0 = 0, s1 = 0, s2 = 0, s3 = 0 }
	end
	local cur: number = a
	for lane = 0, lanes - 1 do
		for k = 1, nRegs do
			if elemBytes == 1 then
				acc[k] = Neon128.setLaneB(acc[k], lane, AArch64Cpu.loadU8(cpu, cur))
			elseif elemBytes == 2 then
				acc[k] = Neon128.setLaneH(acc[k], lane, AArch64Cpu.loadU16(cpu, cur))
			elseif elemBytes == 4 then
				acc[k] = Neon128.setLaneS(acc[k], lane, AArch64Cpu.loadU32(cpu, cur))
			else
				local lo: number, hi: number = AArch64Cpu.loadU64(cpu, cur)
				acc[k] = Neon128.setLaneD(acc[k], lane, lo, hi)
			end
			cur = (cur + elemBytes) % TWO32
		end
	end
	for k = 1, nRegs do
		AArch64Cpu.setQ(cpu, regs[k], acc[k])
	end
end

function AArch64Cpu.ldStructLane(
	cpu: CpuState,
	r0: number,
	r1: number,
	r2: number,
	r3: number,
	nRegs: number,
	addrLo: number,
	elemBytes: number,
	laneIdx: number
)
	local cur: number = bit32.band(addrLo, 0xFFFFFFFF)
	local regs: { number } = { r0, r1, r2, r3 }
	for k = 1, nRegs do
		local q: Q128 = AArch64Cpu.getQ(cpu, regs[k])
		if elemBytes == 1 then
			q = Neon128.setLaneB(q, laneIdx, AArch64Cpu.loadU8(cpu, cur))
		elseif elemBytes == 2 then
			q = Neon128.setLaneH(q, laneIdx, AArch64Cpu.loadU16(cpu, cur))
		elseif elemBytes == 4 then
			q = Neon128.setLaneS(q, laneIdx, AArch64Cpu.loadU32(cpu, cur))
		elseif elemBytes == 8 then
			local lo: number, hi: number = AArch64Cpu.loadU64(cpu, cur)
			q = Neon128.setLaneD(q, laneIdx, lo, hi)
		else
			error("FAIL_CLOSED_UNSUPPORTED_LDSTRUCT_LANE_SIZE: " .. tostring(elemBytes))
		end
		AArch64Cpu.setQ(cpu, regs[k], q)
		cur = (cur + elemBytes) % TWO32
	end
end

-- ============================================================================
-- Session-20 Pure `[EKSAK 1:1]` Algorithmic, C-String & Exact IEEE-754 `fmodf`/`fmod` HLE
-- (15 Verified Pure PLT Symbols: __next_prime, std::align, fmodf, fmod,
--  strcpy, strncpy, strstr, strchr, strrchr, strcat, strncat, strnlen, strspn, strcspn, strpbrk)
-- ============================================================================

local SMALL_PRIMES: { number } = {
	0, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67,
	71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149,
	151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211,
}

local function u64Ge(aLo: number, aHi: number, bLo: number, bHi: number): boolean
	if aHi ~= bHi then return aHi > bHi end
	return aLo >= bLo
end

local function u64Le(aLo: number, aHi: number, bLo: number, bHi: number): boolean
	if aHi ~= bHi then return aHi < bHi end
	return aLo <= bLo
end

local function addMod64(aLo: number, aHi: number, bLo: number, bHi: number, mLo: number, mHi: number): (number, number)
	local dLo: number, dHi: number = Int64.sub64(mLo, mHi, bLo, bHi)
	if u64Ge(aLo, aHi, dLo, dHi) then
		return Int64.sub64(aLo, aHi, dLo, dHi)
	end
	return Int64.add64(aLo, aHi, bLo, bHi)
end

local function mulMod64(aLo: number, aHi: number, bLo: number, bHi: number, mLo: number, mHi: number): (number, number)
	local rLo: number, rHi: number = 0, 0
	local xLo: number, xHi: number = aLo, aHi
	local yLo: number, yHi: number = bLo, bHi
	while yLo ~= 0 or yHi ~= 0 do
		if bit32.btest(yLo, 1) then
			rLo, rHi = addMod64(rLo, rHi, xLo, xHi, mLo, mHi)
		end
		xLo, xHi = addMod64(xLo, xHi, xLo, xHi, mLo, mHi)
		yLo, yHi = Int64.shr64(yLo, yHi, 1)
	end
	return rLo, rHi
end

local function powMod64(base: number, eLo: number, eHi: number, mLo: number, mHi: number): (number, number)
	local rLo: number, rHi: number = 1, 0
	local _, bLo: number, _, bHi: number = 0, base, 0, 0
	if u64Ge(bLo, bHi, mLo, mHi) then
		local qLo: number, qHi: number = Int64.aarch64Udiv64(bLo, bHi, mLo, mHi)
		local pLo: number, pHi: number = Int64.mul64(qLo, qHi, mLo, mHi)
		bLo, bHi = Int64.sub64(bLo, bHi, pLo, pHi)
	end
	local expLo: number, expHi: number = eLo, eHi
	while expLo ~= 0 or expHi ~= 0 do
		if bit32.btest(expLo, 1) then
			rLo, rHi = mulMod64(rLo, rHi, bLo, bHi, mLo, mHi)
		end
		bLo, bHi = mulMod64(bLo, bHi, bLo, bHi, mLo, mHi)
		expLo, expHi = Int64.shr64(expLo, expHi, 1)
	end
	return rLo, rHi
end

local MR_BASES: { number } = { 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37 }

local function isPrimeU32(n: number): boolean
	if n < 2 then return false end
	if n == 2 or n == 3 or n == 5 then return true end
	if (n % 2) == 0 or (n % 3) == 0 or (n % 5) == 0 then return false end
	local d: number = 7
	while d * d <= n do
		if (n % d) == 0
			or (n % (d + 4)) == 0
			or (n % (d + 6)) == 0
			or (n % (d + 10)) == 0
			or (n % (d + 12)) == 0
			or (n % (d + 16)) == 0
			or (n % (d + 22)) == 0
			or (n % (d + 24)) == 0
		then
			return false
		end
		d += 30
	end
	return true
end

local function isPrimeU64(nLo: number, nHi: number): boolean
	if nHi == 0 then
		return isPrimeU32(nLo)
	end
	if not bit32.btest(nLo, 1) then return false end
	for i = 2, #MR_BASES do
		local p: number = MR_BASES[i]
		local qLo: number, qHi: number = Int64.aarch64Udiv64(nLo, nHi, p, 0)
		local pLo: number, pHi: number = Int64.mul64(qLo, qHi, p, 0)
		if pLo == nLo and pHi == nHi then return false end
	end
	local nm1Lo: number, nm1Hi: number = Int64.sub64(nLo, nHi, 1, 0)
	local dLo: number, dHi: number = nm1Lo, nm1Hi
	local s: number = 0
	while not bit32.btest(dLo, 1) do
		dLo, dHi = Int64.shr64(dLo, dHi, 1)
		s += 1
	end
	for i = 1, #MR_BASES do
		local a: number = MR_BASES[i]
		local xLo: number, xHi: number = powMod64(a, dLo, dHi, nLo, nHi)
		if not ((xLo == 1 and xHi == 0) or (xLo == nm1Lo and xHi == nm1Hi)) then
			local comp: boolean = true
			for _ = 1, s - 1 do
				xLo, xHi = mulMod64(xLo, xHi, xLo, xHi, nLo, nHi)
				if xLo == nm1Lo and xHi == nm1Hi then
					comp = false
					break
				end
			end
			if comp then return false end
		end
	end
	return true
end

-- Exact LLVM `libc++` `_ZNSt6__ndk112__next_primeEm` (`0->0`, `1->2`, smallest prime `>= n`, trap above `2^64-59`)
function AArch64Cpu.libcxxNextPrime64(nLo: number, nHi: number): (number, number)
	local lo: number = bit32.band(nLo, 0xFFFFFFFF)
	local hi: number = bit32.band(nHi, 0xFFFFFFFF)
	if hi == 0 and lo <= 211 then
		for i = 1, #SMALL_PRIMES do
			if SMALL_PRIMES[i] >= lo then
				return SMALL_PRIMES[i], 0
			end
		end
	end
	-- Largest 64-bit unsigned prime is `0xFFFFFFFFFFFFFFC5` (`2^64 - 59`)
	if hi == 0xFFFFFFFF and lo > 0xFFFFFFC5 then
		error(string.format("FAIL_CLOSED_NEXT_PRIME_OVERFLOW: n=0x%08X%08X", hi, lo))
	end
	local cLo: number, cHi: number = lo, hi
	if not bit32.btest(cLo, 1) then
		cLo, cHi = Int64.add64(cLo, cHi, 1, 0)
	end
	while true do
		if isPrimeU64(cLo, cHi) then
			return cLo, cHi
		end
		cLo, cHi = Int64.add64(cLo, cHi, 2, 0)
	end
end

function AArch64Cpu.callAlgoHle(cpu: CpuState, sym: string)
	local x0Lo: number, x0Hi: number = AArch64Cpu.getX(cpu, 0)
	local x1Lo: number, x1Hi: number = AArch64Cpu.getX(cpu, 1)
	local x2Lo: number, x2Hi: number = AArch64Cpu.getX(cpu, 2)
	local x3Lo: number, _x3Hi: number = AArch64Cpu.getX(cpu, 3)

	if sym == "_ZNSt6__ndk112__next_primeEm" then
		local pLo: number, pHi: number = AArch64Cpu.libcxxNextPrime64(x0Lo, x0Hi)
		AArch64Cpu.setX(cpu, 0, pLo, pHi)
	elseif sym == "_ZNSt6__ndk15alignEmmRPvRm" then
		local p1Lo: number, p1Hi: number = AArch64Cpu.loadU64(cpu, x2Lo)
		local spLo: number, spHi: number = AArch64Cpu.loadU64(cpu, x3Lo)
		if u64Le(x1Lo, x1Hi, spLo, spHi) then
			local am1Lo: number, am1Hi: number = Int64.sub64(x0Lo, x0Hi, 1, 0)
			local negALo: number, negAHi: number = Int64.neg64(x0Lo, x0Hi)
			local sumLo: number, sumHi: number = Int64.add64(p1Lo, p1Hi, am1Lo, am1Hi)
			local p2Lo: number = bit32.band(sumLo, negALo)
			local p2Hi: number = bit32.band(sumHi, negAHi)
			local dLo: number, dHi: number = Int64.sub64(p2Lo, p2Hi, p1Lo, p1Hi)
			local avLo: number, avHi: number = Int64.sub64(spLo, spHi, x1Lo, x1Hi)
			if u64Le(dLo, dHi, avLo, avHi) then
				local newSpLo: number, newSpHi: number = Int64.sub64(spLo, spHi, dLo, dHi)
				AArch64Cpu.storeU64(cpu, x2Lo, p2Lo, p2Hi)
				AArch64Cpu.storeU64(cpu, x3Lo, newSpLo, newSpHi)
				AArch64Cpu.setX(cpu, 0, p2Lo, p2Hi)
			else
				AArch64Cpu.setX(cpu, 0, 0, 0)
			end
		else
			AArch64Cpu.setX(cpu, 0, 0, 0)
		end
	elseif sym == "fmodf" then
		AArch64Cpu.setS(cpu, 0, Float754.fmodF32Bits(AArch64Cpu.getS(cpu, 0), AArch64Cpu.getS(cpu, 1)))
	elseif sym == "fmod" then
		local aLo: number, aHi: number = AArch64Cpu.getD(cpu, 0)
		local bLo: number, bHi: number = AArch64Cpu.getD(cpu, 1)
		local rLo: number, rHi: number = Float754.fmodF64Bits(aLo, aHi, bLo, bHi)
		AArch64Cpu.setD(cpu, 0, rLo, rHi)
	elseif sym == "strcpy" then
		local i: number = 0
		while true do
			local b: number = AArch64Cpu.loadU8(cpu, (x1Lo + i) % TWO32)
			AArch64Cpu.storeU8(cpu, (x0Lo + i) % TWO32, b)
			if b == 0 then break end
			i += 1
		end
		AArch64Cpu.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "strncpy" then
		if x2Hi ~= 0 then
			error("FAIL_CLOSED_ALGO_HLE_HUGE_LEN: strncpy n >= 2^32")
		end
		local hitNul: boolean = false
		for i = 0, x2Lo - 1 do
			if hitNul then
				AArch64Cpu.storeU8(cpu, (x0Lo + i) % TWO32, 0)
			else
				local b: number = AArch64Cpu.loadU8(cpu, (x1Lo + i) % TWO32)
				AArch64Cpu.storeU8(cpu, (x0Lo + i) % TWO32, b)
				if b == 0 then hitNul = true end
			end
		end
		AArch64Cpu.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "strchr" then
		local target: number = bit32.band(x1Lo, 0xFF)
		local i: number = 0
		local found: boolean = false
		while true do
			local b: number = AArch64Cpu.loadU8(cpu, (x0Lo + i) % TWO32)
			if b == target then
				found = true
				break
			end
			if b == 0 then break end
			i += 1
		end
		if found then
			local rLo: number, rHi: number = Int64.add64(x0Lo, x0Hi, i, 0)
			AArch64Cpu.setX(cpu, 0, rLo, rHi)
		else
			AArch64Cpu.setX(cpu, 0, 0, 0)
		end
	elseif sym == "strrchr" then
		local target: number = bit32.band(x1Lo, 0xFF)
		local i: number = 0
		local found: boolean = false
		local lastOff: number = 0
		while true do
			local b: number = AArch64Cpu.loadU8(cpu, (x0Lo + i) % TWO32)
			if b == target then
				found = true
				lastOff = i
			end
			if b == 0 then break end
			i += 1
		end
		if found then
			local rLo: number, rHi: number = Int64.add64(x0Lo, x0Hi, lastOff, 0)
			AArch64Cpu.setX(cpu, 0, rLo, rHi)
		else
			AArch64Cpu.setX(cpu, 0, 0, 0)
		end
	elseif sym == "strstr" then
		local n0: number = AArch64Cpu.loadU8(cpu, x1Lo)
		if n0 == 0 then
			AArch64Cpu.setX(cpu, 0, x0Lo, x0Hi)
		else
			local i: number = 0
			local found: boolean = false
			while true do
				local h: number = AArch64Cpu.loadU8(cpu, (x0Lo + i) % TWO32)
				if h == 0 then break end
				if h == n0 then
					local j: number = 1
					local ok: boolean = true
					while true do
						local nb: number = AArch64Cpu.loadU8(cpu, (x1Lo + j) % TWO32)
						if nb == 0 then break end
						local hb: number = AArch64Cpu.loadU8(cpu, (x0Lo + i + j) % TWO32)
						if hb ~= nb then
							ok = false
							break
						end
						j += 1
					end
					if ok then
						found = true
						break
					end
				end
				i += 1
			end
			if found then
				local rLo: number, rHi: number = Int64.add64(x0Lo, x0Hi, i, 0)
				AArch64Cpu.setX(cpu, 0, rLo, rHi)
			else
				AArch64Cpu.setX(cpu, 0, 0, 0)
			end
		end
	elseif sym == "strcat" then
		local dLen: number = 0
		while AArch64Cpu.loadU8(cpu, (x0Lo + dLen) % TWO32) ~= 0 do
			dLen += 1
		end
		local i: number = 0
		while true do
			local b: number = AArch64Cpu.loadU8(cpu, (x1Lo + i) % TWO32)
			AArch64Cpu.storeU8(cpu, (x0Lo + dLen + i) % TWO32, b)
			if b == 0 then break end
			i += 1
		end
		AArch64Cpu.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "strncat" then
		if x2Hi ~= 0 then
			error("FAIL_CLOSED_ALGO_HLE_HUGE_LEN: strncat n >= 2^32")
		end
		local dLen: number = 0
		while AArch64Cpu.loadU8(cpu, (x0Lo + dLen) % TWO32) ~= 0 do
			dLen += 1
		end
		local copied: number = 0
		while copied < x2Lo do
			local b: number = AArch64Cpu.loadU8(cpu, (x1Lo + copied) % TWO32)
			if b == 0 then break end
			AArch64Cpu.storeU8(cpu, (x0Lo + dLen + copied) % TWO32, b)
			copied += 1
		end
		AArch64Cpu.storeU8(cpu, (x0Lo + dLen + copied) % TWO32, 0)
		AArch64Cpu.setX(cpu, 0, x0Lo, x0Hi)
	elseif sym == "strnlen" then
		if x1Hi ~= 0 then
			error("FAIL_CLOSED_ALGO_HLE_HUGE_LEN: strnlen maxlen >= 2^32")
		end
		local len: number = 0
		while len < x1Lo do
			if AArch64Cpu.loadU8(cpu, (x0Lo + len) % TWO32) == 0 then break end
			len += 1
		end
		AArch64Cpu.setX(cpu, 0, len, 0)
	elseif sym == "strspn" then
		local acceptSet: { [number]: boolean } = {}
		local j: number = 0
		while true do
			local ab: number = AArch64Cpu.loadU8(cpu, (x1Lo + j) % TWO32)
			if ab == 0 then break end
			acceptSet[ab] = true
			j += 1
		end
		local len: number = 0
		while true do
			local b: number = AArch64Cpu.loadU8(cpu, (x0Lo + len) % TWO32)
			if b == 0 or not acceptSet[b] then break end
			len += 1
		end
		AArch64Cpu.setX(cpu, 0, len, 0)
	elseif sym == "strcspn" then
		local rejectSet: { [number]: boolean } = {}
		local j: number = 0
		while true do
			local rb: number = AArch64Cpu.loadU8(cpu, (x1Lo + j) % TWO32)
			if rb == 0 then break end
			rejectSet[rb] = true
			j += 1
		end
		local len: number = 0
		while true do
			local b: number = AArch64Cpu.loadU8(cpu, (x0Lo + len) % TWO32)
			if b == 0 or rejectSet[b] then break end
			len += 1
		end
		AArch64Cpu.setX(cpu, 0, len, 0)
	elseif sym == "strpbrk" then
		local acceptSet: { [number]: boolean } = {}
		local j: number = 0
		while true do
			local ab: number = AArch64Cpu.loadU8(cpu, (x1Lo + j) % TWO32)
			if ab == 0 then break end
			acceptSet[ab] = true
			j += 1
		end
		local i: number = 0
		local found: boolean = false
		while true do
			local b: number = AArch64Cpu.loadU8(cpu, (x0Lo + i) % TWO32)
			if b == 0 then break end
			if acceptSet[b] then
				found = true
				break
			end
			i += 1
		end
		if found then
			local rLo: number, rHi: number = Int64.add64(x0Lo, x0Hi, i, 0)
			AArch64Cpu.setX(cpu, 0, rLo, rHi)
		else
			AArch64Cpu.setX(cpu, 0, 0, 0)
		end
	else
		error("FAIL_CLOSED_UNSUPPORTED_ALGO_HLE: " .. sym)
	end

	cpu.hleCounts[sym] = (cpu.hleCounts[sym] or 0) + 1
end

-- ============================================================================
-- Session-21 Auto-Lifter v7 Primitives:
--   1. Interleaved Structure Stores (`ST2`/`ST3`/`ST4` Full & Single-Lane)
--   2. Deterministic Cold-Path `BRK #imm` Trap
--   3. Single-Threaded Itanium C++ ABI `__cxa_guard_acquire` / `__cxa_guard_release`
--   4. Explicit LIFO `__cxa_atexit` Destructor Stack + `AArch64Cpu.runAtExit`
--   5. Pure Wide-Char `wmemchr` (`sizeof(wchar_t) == 4`) & `atoi` / `atol` / `atoll`
-- ============================================================================

function AArch64Cpu.stStruct(
	cpu: CpuState,
	r0: number,
	r1: number,
	r2: number,
	r3: number,
	nRegs: number,
	addrLo: number,
	vas: string
)
	local a: number = bit32.band(addrLo, 0xFFFFFFFF)
	local regs: { number } = { r0, r1, r2, r3 }
	local elemBytes: number
	local lanes: number
	if vas == "8b" then elemBytes, lanes = 1, 8
	elseif vas == "16b" then elemBytes, lanes = 1, 16
	elseif vas == "4h" then elemBytes, lanes = 2, 4
	elseif vas == "8h" then elemBytes, lanes = 2, 8
	elseif vas == "2s" then elemBytes, lanes = 4, 2
	elseif vas == "4s" then elemBytes, lanes = 4, 4
	elseif vas == "1d" then elemBytes, lanes = 8, 1
	elseif vas == "2d" then elemBytes, lanes = 8, 2
	else
		error("FAIL_CLOSED_UNSUPPORTED_STSTRUCT_VAS: " .. vas)
	end
	local qRegs: { Q128 } = table.create(nRegs)
	for k = 1, nRegs do
		qRegs[k] = AArch64Cpu.getQ(cpu, regs[k])
	end
	local cur: number = a
	for lane = 0, lanes - 1 do
		for k = 1, nRegs do
			local q: Q128 = qRegs[k]
			if elemBytes == 1 then
				local w: number = if lane < 4 then q.s0 elseif lane < 8 then q.s1 elseif lane < 12 then q.s2 else q.s3
				AArch64Cpu.storeU8(cpu, cur, bit32.extract(w, (lane % 4) * 8, 8))
			elseif elemBytes == 2 then
				local w: number = if lane < 2 then q.s0 elseif lane < 4 then q.s1 elseif lane < 6 then q.s2 else q.s3
				AArch64Cpu.storeU16(cpu, cur, bit32.extract(w, (lane % 2) * 16, 16))
			elseif elemBytes == 4 then
				AArch64Cpu.storeU32(cpu, cur, Neon128.getLaneS(q, lane))
			else
				if lane == 0 then
					AArch64Cpu.storeU64(cpu, cur, q.s0, q.s1)
				else
					AArch64Cpu.storeU64(cpu, cur, q.s2, q.s3)
				end
			end
			cur = (cur + elemBytes) % TWO32
		end
	end
end

function AArch64Cpu.stStructLane(
	cpu: CpuState,
	r0: number,
	r1: number,
	r2: number,
	r3: number,
	nRegs: number,
	addrLo: number,
	elemBytes: number,
	laneIdx: number
)
	local cur: number = bit32.band(addrLo, 0xFFFFFFFF)
	local regs: { number } = { r0, r1, r2, r3 }
	for k = 1, nRegs do
		local q: Q128 = AArch64Cpu.getQ(cpu, regs[k])
		if elemBytes == 1 then
			local w: number = if laneIdx < 4 then q.s0 elseif laneIdx < 8 then q.s1 elseif laneIdx < 12 then q.s2 else q.s3
			AArch64Cpu.storeU8(cpu, cur, bit32.extract(w, (laneIdx % 4) * 8, 8))
		elseif elemBytes == 2 then
			local w: number = if laneIdx < 2 then q.s0 elseif laneIdx < 4 then q.s1 elseif laneIdx < 6 then q.s2 else q.s3
			AArch64Cpu.storeU16(cpu, cur, bit32.extract(w, (laneIdx % 2) * 16, 16))
		elseif elemBytes == 4 then
			AArch64Cpu.storeU32(cpu, cur, Neon128.getLaneS(q, laneIdx))
		elseif elemBytes == 8 then
			if laneIdx == 0 then
				AArch64Cpu.storeU64(cpu, cur, q.s0, q.s1)
			else
				AArch64Cpu.storeU64(cpu, cur, q.s2, q.s3)
			end
		else
			error("FAIL_CLOSED_UNSUPPORTED_STSTRUCT_LANE_SIZE: " .. tostring(elemBytes))
		end
		cur = (cur + elemBytes) % TWO32
	end
end

function AArch64Cpu.trapBrk(cpu: CpuState, imm16: number, siteRva: number)
	cpu.brkTrapCount += 1
	error(string.format("FAIL_CLOSED_BRK_TRAP: brk #%d @ 0x%08X", bit32.band(imm16, 0xFFFF), bit32.band(siteRva, 0xFFFFFFFF)))
end

function AArch64Cpu.getBrkTrapCount(cpu: CpuState): number
	return cpu.brkTrapCount
end

function AArch64Cpu.getAtExitCount(cpu: CpuState): number
	return #cpu.atexitStack
end

function AArch64Cpu.clearAtExitStack(cpu: CpuState)
	table.clear(cpu.atexitStack)
end

-- Executes registered `__cxa_atexit` destructors strictly in LIFO (reverse registration) order.
function AArch64Cpu.runAtExit(cpu: CpuState): number
	local executed: number = 0
	local stack: { AtExitEntry } = cpu.atexitStack
	while #stack > 0 do
		local entry: AtExitEntry = stack[#stack]
		stack[#stack] = nil
		local dtor: ((CpuState) -> ())? = cpu.fnTable[entry.dtorRva]
		if dtor == nil then
			error(
				string.format(
					"FAIL_CLOSED_UNREGISTERED_ATEXIT_DTOR: dtor=0x%08X obj=0x%08X dso=0x%08X",
					entry.dtorRva,
					entry.objVaLo,
					entry.dsoHandleLo
				)
			)
		end
		AArch64Cpu.setX(cpu, 0, entry.objVaLo, entry.objVaHi)
		dtor(cpu)
		executed += 1
	end
	return executed
end

local function parseBionicStrtol64(cpu: CpuState, strLo: number): (number, number)
	local p: number = bit32.band(strLo, 0xFFFFFFFF)
	-- Skip C locale ASCII whitespace (' ', '\t'=9, '\n'=10, '\v'=11, '\f'=12, '\r'=13)
	while true do
		local b: number = AArch64Cpu.loadU8(cpu, p)
		if b == 32 or (b >= 9 and b <= 13) then
			p = (p + 1) % TWO32
		else
			break
		end
	end
	local neg: boolean = false
	local sb: number = AArch64Cpu.loadU8(cpu, p)
	if sb == 45 then -- '-'
		neg = true
		p = (p + 1) % TWO32
	elseif sb == 43 then -- '+'
		p = (p + 1) % TWO32
	end
	local accLo: number, accHi: number = 0, 0
	local overflow: boolean = false
	local maxLastDigit: number = if neg then 8 else 7
	while true do
		local b: number = AArch64Cpu.loadU8(cpu, p)
		if b < 48 or b > 57 then
			break
		end
		local d: number = b - 48
		if not overflow then
			local cmp: number = Int64.cmpu64(accLo, accHi, 0xCCCCCCCC, 0x0CCCCCCC)
			if cmp > 0 or (cmp == 0 and d > maxLastDigit) then
				overflow = true
			else
				local s3Lo, s3Hi = Int64.shl64(accLo, accHi, 3)
				local s1Lo, s1Hi = Int64.shl64(accLo, accHi, 1)
				local tLo, tHi = Int64.add64(s3Lo, s3Hi, s1Lo, s1Hi)
				accLo, accHi = Int64.add64(tLo, tHi, d, 0)
			end
		end
		p = (p + 1) % TWO32
	end
	if overflow then
		if neg then
			return 0x00000000, 0x80000000
		end
		return 0xFFFFFFFF, 0x7FFFFFFF
	end
	if neg then
		return Int64.neg64(accLo, accHi)
	end
	return accLo, accHi
end

function AArch64Cpu.callV7AbiHle(cpu: CpuState, sym: string)
	local x0Lo: number, x0Hi: number = AArch64Cpu.getX(cpu, 0)
	local x1Lo: number, x1Hi: number = AArch64Cpu.getX(cpu, 1)
	local x2Lo: number, x2Hi: number = AArch64Cpu.getX(cpu, 2)

	if sym == "__cxa_guard_acquire" then
		if x0Hi ~= 0 then
			error(string.format("FAIL_CLOSED_CXA_GUARD_BAD_PTR: upper32=0x%08X", x0Hi))
		end
		local gVa: number = bit32.band(x0Lo, 0xFFFFFFFF)
		local b0: number = AArch64Cpu.loadU8(cpu, gVa)
		local b1: number = AArch64Cpu.loadU8(cpu, (gVa + 1) % TWO32)
		if bit32.band(b0, 1) ~= 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
		elseif b1 ~= 0 then
			error(string.format("FAIL_CLOSED_CXA_GUARD_RECURSIVE_INIT: guard=0x%08X", gVa))
		else
			AArch64Cpu.storeU8(cpu, (gVa + 1) % TWO32, 1)
			AArch64Cpu.setX(cpu, 0, 1, 0)
		end
	elseif sym == "__cxa_guard_release" then
		if x0Hi ~= 0 then
			error(string.format("FAIL_CLOSED_CXA_GUARD_BAD_PTR: upper32=0x%08X", x0Hi))
		end
		local gVa: number = bit32.band(x0Lo, 0xFFFFFFFF)
		AArch64Cpu.storeU8(cpu, gVa, 1)
		AArch64Cpu.storeU8(cpu, (gVa + 1) % TWO32, 0)
	elseif sym == "__cxa_atexit" then
		if x0Hi ~= 0 then
			error(string.format("FAIL_CLOSED_ATEXIT_BAD_DTOR: upper32=0x%08X", x0Hi))
		end
		table.insert(cpu.atexitStack, {
			dtorRva = bit32.band(x0Lo, 0xFFFFFFFF),
			objVaLo = bit32.band(x1Lo, 0xFFFFFFFF),
			objVaHi = bit32.band(x1Hi, 0xFFFFFFFF),
			dsoHandleLo = bit32.band(x2Lo, 0xFFFFFFFF),
			dsoHandleHi = bit32.band(x2Hi, 0xFFFFFFFF),
		})
		AArch64Cpu.setX(cpu, 0, 0, 0)
	elseif sym == "wmemchr" then
		-- Android ARM64 ABI: sizeof(wchar_t) == 4 (unsigned 32-bit LE)
		if x2Hi ~= 0 then
			error("FAIL_CLOSED_V7_HLE_HUGE_LEN: wmemchr n >= 2^32")
		end
		local wc: number = bit32.band(x1Lo, 0xFFFFFFFF)
		local foundIdx: number = -1
		for i = 0, x2Lo - 1 do
			if AArch64Cpu.loadU32(cpu, (x0Lo + i * 4) % TWO32) == wc then
				foundIdx = i
				break
			end
		end
		if foundIdx >= 0 then
			local rLo: number, rHi: number = Int64.add64(x0Lo, x0Hi, foundIdx * 4, 0)
			AArch64Cpu.setX(cpu, 0, rLo, rHi)
		else
			AArch64Cpu.setX(cpu, 0, 0, 0)
		end
	elseif sym == "atoi" then
		if x0Hi ~= 0 then
			error(string.format("FAIL_CLOSED_V7_HLE_BAD_PTR: atoi upper32=0x%08X", x0Hi))
		end
		local rLo: number, _ = parseBionicStrtol64(cpu, x0Lo)
		AArch64Cpu.setW(cpu, 0, rLo)
	elseif sym == "atol" or sym == "atoll" then
		if x0Hi ~= 0 then
			error(string.format("FAIL_CLOSED_V7_HLE_BAD_PTR: %s upper32=0x%08X", sym, x0Hi))
		end
		local rLo: number, rHi: number = parseBionicStrtol64(cpu, x0Lo)
		AArch64Cpu.setX(cpu, 0, rLo, rHi)
	else
		error("FAIL_CLOSED_UNSUPPORTED_V7_ABI_HLE: " .. sym)
	end

	cpu.hleCounts[sym] = (cpu.hleCounts[sym] or 0) + 1
end

local function getOrCreateFmtHost(cpu: CpuState): FmtHost
	local existing: FmtHost? = cpu._fmtHost
	if existing ~= nil then
		return existing
	end
	local host: FmtHost = {
		loadU8 = function(addrLo: number): number
			return AArch64Cpu.loadU8(cpu, addrLo)
		end,
		storeU8 = function(addrLo: number, val: number)
			AArch64Cpu.storeU8(cpu, addrLo, val)
		end,
		loadU16 = function(addrLo: number): number
			return AArch64Cpu.loadU16(cpu, addrLo)
		end,
		storeU16 = function(addrLo: number, val: number)
			AArch64Cpu.storeU16(cpu, addrLo, val)
		end,
		loadU32 = function(addrLo: number): number
			return AArch64Cpu.loadU32(cpu, addrLo)
		end,
		storeU32 = function(addrLo: number, val: number)
			AArch64Cpu.storeU32(cpu, addrLo, val)
		end,
		loadU64 = function(addrLo: number): (number, number)
			return AArch64Cpu.loadU64(cpu, addrLo)
		end,
		storeU64 = function(addrLo: number, lo: number, hi: number)
			AArch64Cpu.storeU64(cpu, addrLo, lo, hi)
		end,
		getX = function(idx: number): (number, number)
			return AArch64Cpu.getX(cpu, idx)
		end,
		setX = function(idx: number, lo: number, hi: number)
			AArch64Cpu.setX(cpu, idx, lo, hi)
		end,
		getD = function(idx: number): (number, number)
			return AArch64Cpu.getD(cpu, idx)
		end,
		setD = function(idx: number, lo: number, hi: number)
			AArch64Cpu.setD(cpu, idx, lo, hi)
		end,
		setS = function(idx: number, bits: number)
			AArch64Cpu.setS(cpu, idx, bits)
		end,
		getSpLo = function(): number
			return cpu.spLo
		end,
		allocHeap = function(sizeBytes: number): (number, number)
			local heap: DeterministicHeap? = cpu.heap
			if heap == nil then
				error("FAIL_CLOSED_HEAP_NOT_ENABLED: callV8FmtHle(strdup) called without enabled heap")
			end
			local ptr: number = HeapAllocator.malloc(heap, bit32.band(sizeBytes, 0xFFFFFFFF), 0)
			return ptr, 0
		end,
		getStrtokSave = function(): (number, number)
			return cpu.strtokSavePtrLo, cpu.strtokSavePtrHi
		end,
		setStrtokSave = function(lo: number, hi: number)
			cpu.strtokSavePtrLo = bit32.band(lo, 0xFFFFFFFF)
			cpu.strtokSavePtrHi = bit32.band(hi, 0xFFFFFFFF)
		end,
	}
	cpu._fmtHost = host
	return host
end

function AArch64Cpu.resetStrtokState(cpu: CpuState)
	cpu.strtokSavePtrLo = 0
	cpu.strtokSavePtrHi = 0
end

function AArch64Cpu.callV8FmtHle(cpu: CpuState, sym: string)
	local host: FmtHost = getOrCreateFmtHost(cpu)
	FmtParse.callHle(host, sym)
	cpu.hleCounts[sym] = (cpu.hleCounts[sym] or 0) + 1
end

-- ============================================================================
-- Auto-Lifter v9: Bionic `libm.so` Stack-Canary Trap & Dispatcher Hook
-- ============================================================================

local v9LibmHandler: ((CpuState, string) -> ())? = nil

function AArch64Cpu.setV9LibmHandler(handler: (CpuState, string) -> ())
	v9LibmHandler = handler
end

function AArch64Cpu.callV9Libm(cpu: CpuState, sym: string)
	local handler: ((CpuState, string) -> ())? = v9LibmHandler
	if handler == nil then
		error("FAIL_CLOSED_V9_LIBM_NOT_BOUND: callV9Libm(" .. sym .. ") invoked before requiring vm/libm_bionic")
	end
	handler(cpu, sym)
end

function AArch64Cpu.stackChkFailTrap(cpu: CpuState, siteVa: number)
	cpu.assertTrapCount += 1
	error(string.format("FAIL_CLOSED_NATIVE_STACK_CHK_FAIL: __stack_chk_fail @ 0x%08X", bit32.band(siteVa, 0xFFFFFFFF)))
end

-- ============================================================================
-- Auto-Lifter v10: `_ZSt7nothrow` Immutable Sentinel, Heap Helpers & Pure libc++ Hook
-- ============================================================================

AArch64Cpu.NOTHROW_TAG_VA = 0x400F1000

function AArch64Cpu.ensureNothrowMounted(cpu: CpuState)
	if not cpu.nothrowMounted then
		AArch64Cpu.mountElfZeroSpan(cpu, 0x400F1000, 4096, true)
		cpu.nothrowMounted = true
	end
end

function AArch64Cpu.allocHeapBytes(cpu: CpuState, sizeBytes: number): number
	local heap: DeterministicHeap? = cpu.heap
	if heap == nil then
		error("FAIL_CLOSED_HEAP_NOT_ENABLED: allocHeapBytes called without enabled heap")
	end
	return HeapAllocator.newThrowing(heap, bit32.band(sizeBytes, 0xFFFFFFFF), 0)
end

function AArch64Cpu.freeHeapPtr(cpu: CpuState, ptrLo: number, ptrHi: number)
	local heap: DeterministicHeap? = cpu.heap
	if heap == nil then
		error("FAIL_CLOSED_HEAP_NOT_ENABLED: freeHeapPtr called without enabled heap")
	end
	HeapAllocator.free(heap, bit32.band(ptrLo, 0xFFFFFFFF), bit32.band(ptrHi, 0xFFFFFFFF))
end

local v10LibcxxHandler: ((CpuState, string) -> ())? = nil

function AArch64Cpu.setV10LibcxxHandler(handler: (CpuState, string) -> ())
	v10LibcxxHandler = handler
end

function AArch64Cpu.callV10Libcxx(cpu: CpuState, sym: string)
	local handler: ((CpuState, string) -> ())? = v10LibcxxHandler
	if handler == nil then
		error("FAIL_CLOSED_V10_LIBCXX_NOT_BOUND: callV10Libcxx(" .. sym .. ") invoked before requiring vm/libcxx_pure")
	end
	handler(cpu, sym)
end

return AArch64Cpu
