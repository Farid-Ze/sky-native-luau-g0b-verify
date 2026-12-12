--!strict
--!native
--!optimize 2

--[[
	src/vm/heap_allocator.luau
	Deterministic [EKSAK 1:1] Coalescing Free-List Arena Heap Allocator backing
	Auto-Lifter v4 (`tools/lift_arm64_to_luau.py --v4`) and shared bit-for-bit with
	the Python/Unicorn 2.1.4 ARM64 reference twin in `tools/unicorn_arm64_oracle.py`.

	Architectural guarantees:
	  - Dedicated disjoint virtual region `[HEAP_BASE = 0x68000000, HEAP_BASE + size)`
	    (default `1 MiB = 0x100000`) backed by a Luau `buffer`.
	  - Deterministic sorted first-fit coalescing free-list with 16-byte minimum AAPCS64
	    alignment (`align >= 16` enforced for every allocated block).
	  - Deterministic memory poison:
	      * `0xCD` on fresh allocation (`malloc`, `_Znwm`, `_Znam`, `_ZnwmRKSt9nothrow_t`,
	        `_ZnwmSt11align_val_t`, `posix_memalign`, `realloc` grown tail/padding).
	      * `0x00` zero-fill on `calloc` with exact 64-bit `nmemb * size` overflow guard.
	      * `0xDD` on deallocation (`free`, `_ZdlPv`, `_ZdaPv`, `_ZdlPvSt11align_val_t`,
	        `realloc` old block).
	  - Strict fail-closed traps:
	      * `FAIL_CLOSED_HEAP_INVALID_OR_DOUBLE_FREE` on double-free, wild pointer,
	        interior pointer, arena/stack pointer, or non-zero upper32 pointer.
	      * `FAIL_CLOSED_HEAP_OOM` on throwing C++ `operator new` OOM (`_Znwm`, `_Znam`,
	        `_ZnwmSt11align_val_t`); C / nothrow allocators return `0` cleanly.
	      * `FAIL_CLOSED_HEAP_BAD_ALIGN` on non-power-of-2 / zero / upper32 `align_val_t`.
	      * `EINVAL = 22` (without clobbering `*memptr`) on invalid `posix_memalign` alignment.
]]

local Int64 = require("./int64")

export type LiveBlock = {
	reqSize: number,
	blockSize: number,
}

export type HeapStats = {
	baseLo: number,
	size: number,
	allocCount: number,
	freeCount: number,
	liveBlockCount: number,
	liveBytes: number,
	peakLiveBytes: number,
	coalesceCount: number,
	freeChunkCount: number,
	largestFreeChunk: number,
	totalFreeBytes: number,
}

export type DeterministicHeap = {
	baseLo: number,
	size: number,
	buf: buffer,
	freeStarts: { number },
	freeSizes: { number },
	liveBlocks: { [number]: LiveBlock },
	allocCount: number,
	freeCount: number,
	liveBlockCount: number,
	liveBytes: number,
	peakLiveBytes: number,
	coalesceCount: number,
}

local TWO32: number = Int64.TWO32
local HEAP_BASE: number = 0x68000000
local DEFAULT_HEAP_SIZE: number = 0x00100000 -- 1 MiB
local MIN_ALIGN: number = 16
local POISON_ALLOC: number = 0xCD
local POISON_FREE: number = 0xDD
local EINVAL: number = 22
local ENOMEM: number = 12

local HeapAllocator = {}
HeapAllocator.HEAP_BASE = HEAP_BASE
HeapAllocator.DEFAULT_HEAP_SIZE = DEFAULT_HEAP_SIZE
HeapAllocator.MIN_ALIGN = MIN_ALIGN
HeapAllocator.POISON_ALLOC = POISON_ALLOC
HeapAllocator.POISON_FREE = POISON_FREE
HeapAllocator.EINVAL = EINVAL
HeapAllocator.ENOMEM = ENOMEM

local function isValidPowerOfTwo32(lo: number, hi: number): boolean
	if bit32.band(hi, 0xFFFFFFFF) ~= 0 then
		return false
	end
	local u: number = bit32.band(lo, 0xFFFFFFFF)
	if u == 0 then
		return false
	end
	return bit32.band(u, u - 1) == 0
end

local function alignUp16(n: number): number
	if n <= 0 then
		return MIN_ALIGN
	end
	return ((n + 15) // 16) * 16
end

function HeapAllocator.create(heapSize: number?, baseLo: number?): DeterministicHeap
	local sz: number = if heapSize ~= nil then heapSize else DEFAULT_HEAP_SIZE
	local base: number = if baseLo ~= nil then bit32.band(baseLo, 0xFFFFFFFF) else HEAP_BASE
	if sz <= 0 or (sz % MIN_ALIGN) ~= 0 then
		error(string.format("FAIL_CLOSED_HEAP_BAD_CONFIG: size=%d must be positive multiple of 16", sz))
	end
	if (base % MIN_ALIGN) ~= 0 or base + sz > TWO32 then
		error(string.format("FAIL_CLOSED_HEAP_BAD_CONFIG: base=0x%08X size=0x%X out of 32-bit range", base, sz))
	end
	local buf: buffer = buffer.create(sz)
	return {
		baseLo = base,
		size = sz,
		buf = buf,
		freeStarts = { 0 },
		freeSizes = { sz },
		liveBlocks = {},
		allocCount = 0,
		freeCount = 0,
		liveBlockCount = 0,
		liveBytes = 0,
		peakLiveBytes = 0,
		coalesceCount = 0,
	}
end

function HeapAllocator.reset(heap: DeterministicHeap)
	buffer.fill(heap.buf, 0, 0, heap.size)
	table.clear(heap.freeStarts)
	table.clear(heap.freeSizes)
	heap.freeStarts[1] = 0
	heap.freeSizes[1] = heap.size
	table.clear(heap.liveBlocks)
	heap.allocCount = 0
	heap.freeCount = 0
	heap.liveBlockCount = 0
	heap.liveBytes = 0
	heap.peakLiveBytes = 0
	heap.coalesceCount = 0
end

-- Core sorted first-fit allocator returning 32-bit virtual address or 0 on OOM.
function HeapAllocator.allocRaw(
	heap: DeterministicHeap,
	reqSizeLo: number,
	reqSizeHi: number,
	align: number,
	zeroFill: boolean
): number
	local sLo: number = bit32.band(reqSizeLo, 0xFFFFFFFF)
	local sHi: number = bit32.band(reqSizeHi, 0xFFFFFFFF)
	if sHi ~= 0 or sLo > heap.size then
		return 0
	end
	local effAlign: number = if align < MIN_ALIGN then MIN_ALIGN else align
	local blockSize: number = alignUp16(sLo)
	if blockSize > heap.size then
		return 0
	end

	local freeStarts: { number } = heap.freeStarts
	local freeSizes: { number } = heap.freeSizes
	local baseLo: number = heap.baseLo
	local nChunks: number = #freeStarts

	for i = 1, nChunks do
		local cStart: number = freeStarts[i]
		local cSize: number = freeSizes[i]
		local cEnd: number = cStart + cSize
		local absStart: number = baseLo + cStart
		local alignedAbs: number = ((absStart + effAlign - 1) // effAlign) * effAlign
		local alignedOff: number = alignedAbs - baseLo
		if alignedOff + blockSize <= cEnd then
			local padFront: number = alignedOff - cStart
			local tailOff: number = alignedOff + blockSize
			local tailSize: number = cEnd - tailOff

			if padFront == 0 and tailSize == 0 then
				table.remove(freeStarts, i)
				table.remove(freeSizes, i)
			elseif padFront > 0 and tailSize == 0 then
				freeSizes[i] = padFront
			elseif padFront == 0 and tailSize > 0 then
				freeStarts[i] = tailOff
				freeSizes[i] = tailSize
			else
				freeSizes[i] = padFront
				table.insert(freeStarts, i + 1, tailOff)
				table.insert(freeSizes, i + 1, tailSize)
			end

			heap.liveBlocks[alignedOff] = {
				reqSize = sLo,
				blockSize = blockSize,
			}
			buffer.fill(heap.buf, alignedOff, if zeroFill then 0x00 else POISON_ALLOC, blockSize)

			heap.allocCount += 1
			heap.liveBlockCount += 1
			heap.liveBytes += blockSize
			if heap.liveBytes > heap.peakLiveBytes then
				heap.peakLiveBytes = heap.liveBytes
			end
			return alignedAbs
		end
	end

	return 0
end

-- Core coalescing free-list deallocator with strict fail-closed double/wild/interior free trap.
function HeapAllocator.freeRaw(heap: DeterministicHeap, ptrLo: number, ptrHi: number)
	local pLo: number = bit32.band(ptrLo, 0xFFFFFFFF)
	local pHi: number = bit32.band(ptrHi, 0xFFFFFFFF)
	if pLo == 0 and pHi == 0 then
		return
	end
	if pHi ~= 0 then
		error(string.format("FAIL_CLOSED_HEAP_INVALID_OR_DOUBLE_FREE: non-zero upper32 ptr=0x%08X_%08X", pHi, pLo))
	end
	local off: number = pLo - heap.baseLo
	if off < 0 or off >= heap.size then
		error(string.format("FAIL_CLOSED_HEAP_INVALID_OR_DOUBLE_FREE: out-of-heap ptr=0x%08X", pLo))
	end
	local blk: LiveBlock? = heap.liveBlocks[off]
	if blk == nil then
		error(string.format("FAIL_CLOSED_HEAP_INVALID_OR_DOUBLE_FREE: ptr=0x%08X", pLo))
	end

	local blockSize: number = blk.blockSize
	heap.liveBlocks[off] = nil
	buffer.fill(heap.buf, off, POISON_FREE, blockSize)

	local freeStarts: { number } = heap.freeStarts
	local freeSizes: { number } = heap.freeSizes
	local nChunks: number = #freeStarts
	local insIdx: number = nChunks + 1
	for i = 1, nChunks do
		if freeStarts[i] > off then
			insIdx = i
			break
		end
	end

	local mergedLeft: boolean = false
	if insIdx > 1 then
		local prevIdx: number = insIdx - 1
		if freeStarts[prevIdx] + freeSizes[prevIdx] == off then
			freeSizes[prevIdx] += blockSize
			heap.coalesceCount += 1
			mergedLeft = true
			if insIdx <= nChunks and freeStarts[prevIdx] + freeSizes[prevIdx] == freeStarts[insIdx] then
				freeSizes[prevIdx] += freeSizes[insIdx]
				table.remove(freeStarts, insIdx)
				table.remove(freeSizes, insIdx)
				heap.coalesceCount += 1
			end
		end
	end

	if not mergedLeft then
		if insIdx <= nChunks and off + blockSize == freeStarts[insIdx] then
			freeStarts[insIdx] = off
			freeSizes[insIdx] += blockSize
			heap.coalesceCount += 1
		else
			table.insert(freeStarts, insIdx, off)
			table.insert(freeSizes, insIdx, blockSize)
		end
	end

	heap.freeCount += 1
	heap.liveBlockCount -= 1
	heap.liveBytes -= blockSize
end

function HeapAllocator.malloc(heap: DeterministicHeap, sizeLo: number, sizeHi: number): number
	return HeapAllocator.allocRaw(heap, sizeLo, sizeHi, MIN_ALIGN, false)
end

function HeapAllocator.calloc(
	heap: DeterministicHeap,
	nmembLo: number,
	nmembHi: number,
	sizeLo: number,
	sizeHi: number
): number
	local nLo: number = bit32.band(nmembLo, 0xFFFFFFFF)
	local nHi: number = bit32.band(nmembHi, 0xFFFFFFFF)
	local sLo: number = bit32.band(sizeLo, 0xFFFFFFFF)
	local sHi: number = bit32.band(sizeHi, 0xFFFFFFFF)
	if (nLo == 0 and nHi == 0) or (sLo == 0 and sHi == 0) then
		return HeapAllocator.allocRaw(heap, 0, 0, MIN_ALIGN, true)
	end
	-- Exact 64-bit unsigned multiplication overflow check (and upper-32 non-zero OOM)
	if nHi ~= 0 or sHi ~= 0 then
		return 0
	end
	local prodLo: number, prodHi: number = Int64.umull32(nLo, sLo)
	if prodHi ~= 0 then
		return 0
	end
	return HeapAllocator.allocRaw(heap, prodLo, 0, MIN_ALIGN, true)
end

function HeapAllocator.realloc(
	heap: DeterministicHeap,
	ptrLo: number,
	ptrHi: number,
	newSizeLo: number,
	newSizeHi: number
): number
	local pLo: number = bit32.band(ptrLo, 0xFFFFFFFF)
	local pHi: number = bit32.band(ptrHi, 0xFFFFFFFF)
	local nsLo: number = bit32.band(newSizeLo, 0xFFFFFFFF)
	local nsHi: number = bit32.band(newSizeHi, 0xFFFFFFFF)

	if pLo == 0 and pHi == 0 then
		return HeapAllocator.allocRaw(heap, nsLo, nsHi, MIN_ALIGN, false)
	end
	if pHi ~= 0 then
		error(string.format("FAIL_CLOSED_HEAP_INVALID_OR_DOUBLE_FREE: realloc non-zero upper32 ptr=0x%08X_%08X", pHi, pLo))
	end
	local oldOff: number = pLo - heap.baseLo
	if oldOff < 0 or oldOff >= heap.size then
		error(string.format("FAIL_CLOSED_HEAP_INVALID_OR_DOUBLE_FREE: realloc out-of-heap ptr=0x%08X", pLo))
	end
	local oldBlk: LiveBlock? = heap.liveBlocks[oldOff]
	if oldBlk == nil then
		error(string.format("FAIL_CLOSED_HEAP_INVALID_OR_DOUBLE_FREE: realloc invalid ptr=0x%08X", pLo))
	end

	if nsLo == 0 and nsHi == 0 then
		HeapAllocator.freeRaw(heap, pLo, 0)
		return 0
	end

	local newPtr: number = HeapAllocator.allocRaw(heap, nsLo, nsHi, MIN_ALIGN, false)
	if newPtr == 0 then
		-- C99 realloc OOM: original block MUST remain live and untouched
		return 0
	end
	local copyLen: number = if oldBlk.reqSize < nsLo then oldBlk.reqSize else nsLo
	if copyLen > 0 then
		buffer.copy(heap.buf, newPtr - heap.baseLo, heap.buf, oldOff, copyLen)
	end
	HeapAllocator.freeRaw(heap, pLo, 0)
	return newPtr
end

function HeapAllocator.free(heap: DeterministicHeap, ptrLo: number, ptrHi: number)
	HeapAllocator.freeRaw(heap, ptrLo, ptrHi)
end

function HeapAllocator.newThrowing(heap: DeterministicHeap, sizeLo: number, sizeHi: number): number
	local ptr: number = HeapAllocator.allocRaw(heap, sizeLo, sizeHi, MIN_ALIGN, false)
	if ptr == 0 then
		error(
			string.format(
				"FAIL_CLOSED_HEAP_OOM: throwing operator new size=0x%08X_%08X liveBytes=%d/%d",
				bit32.band(sizeHi, 0xFFFFFFFF),
				bit32.band(sizeLo, 0xFFFFFFFF),
				heap.liveBytes,
				heap.size
			)
		)
	end
	return ptr
end

function HeapAllocator.newNothrow(heap: DeterministicHeap, sizeLo: number, sizeHi: number): number
	return HeapAllocator.allocRaw(heap, sizeLo, sizeHi, MIN_ALIGN, false)
end

function HeapAllocator.newAlignedThrowing(
	heap: DeterministicHeap,
	sizeLo: number,
	sizeHi: number,
	alignLo: number,
	alignHi: number
): number
	if not isValidPowerOfTwo32(alignLo, alignHi) then
		error(
			string.format(
				"FAIL_CLOSED_HEAP_BAD_ALIGN: align=0x%08X_%08X",
				bit32.band(alignHi, 0xFFFFFFFF),
				bit32.band(alignLo, 0xFFFFFFFF)
			)
		)
	end
	local effAlign: number = bit32.band(alignLo, 0xFFFFFFFF)
	local ptr: number = HeapAllocator.allocRaw(heap, sizeLo, sizeHi, effAlign, false)
	if ptr == 0 then
		error(
			string.format(
				"FAIL_CLOSED_HEAP_OOM: aligned operator new size=0x%08X_%08X align=0x%X liveBytes=%d/%d",
				bit32.band(sizeHi, 0xFFFFFFFF),
				bit32.band(sizeLo, 0xFFFFFFFF),
				effAlign,
				heap.liveBytes,
				heap.size
			)
		)
	end
	return ptr
end

function HeapAllocator.deleteAligned(
	heap: DeterministicHeap,
	ptrLo: number,
	ptrHi: number,
	alignLo: number,
	alignHi: number
)
	if not isValidPowerOfTwo32(alignLo, alignHi) then
		error(
			string.format(
				"FAIL_CLOSED_HEAP_BAD_ALIGN: delete align=0x%08X_%08X",
				bit32.band(alignHi, 0xFFFFFFFF),
				bit32.band(alignLo, 0xFFFFFFFF)
			)
		)
	end
	HeapAllocator.freeRaw(heap, ptrLo, ptrHi)
end

-- Returns `(errCode, allocatedPtr)`. Caller writes `*memptr = allocatedPtr` ONLY when `errCode == 0`.
function HeapAllocator.posixMemalign(
	heap: DeterministicHeap,
	alignLo: number,
	alignHi: number,
	sizeLo: number,
	sizeHi: number
): (number, number)
	if not isValidPowerOfTwo32(alignLo, alignHi) then
		return EINVAL, 0
	end
	local a: number = bit32.band(alignLo, 0xFFFFFFFF)
	if a < 8 then
		return EINVAL, 0
	end
	local ptr: number = HeapAllocator.allocRaw(heap, sizeLo, sizeHi, a, false)
	if ptr == 0 then
		return ENOMEM, 0
	end
	return 0, ptr
end

function HeapAllocator.readBytes(heap: DeterministicHeap, ptrLo: number, byteLen: number): buffer
	local pLo: number = bit32.band(ptrLo, 0xFFFFFFFF)
	local off: number = pLo - heap.baseLo
	if byteLen < 0 or off < 0 or off + byteLen > heap.size then
		error(string.format("FAIL_CLOSED_HEAP_OUT_OF_BOUNDS: readBytes ptr=0x%08X len=%d", pLo, byteLen))
	end
	local out: buffer = buffer.create(byteLen)
	if byteLen > 0 then
		buffer.copy(out, 0, heap.buf, off, byteLen)
	end
	return out
end

function HeapAllocator.getStats(heap: DeterministicHeap): HeapStats
	local freeSizes: { number } = heap.freeSizes
	local nChunks: number = #freeSizes
	local largest: number = 0
	local totalFree: number = 0
	for i = 1, nChunks do
		local sz: number = freeSizes[i]
		totalFree += sz
		if sz > largest then
			largest = sz
		end
	end
	return {
		baseLo = heap.baseLo,
		size = heap.size,
		allocCount = heap.allocCount,
		freeCount = heap.freeCount,
		liveBlockCount = heap.liveBlockCount,
		liveBytes = heap.liveBytes,
		peakLiveBytes = heap.peakLiveBytes,
		coalesceCount = heap.coalesceCount,
		freeChunkCount = nChunks,
		largestFreeChunk = largest,
		totalFreeBytes = totalFree,
	}
end

return HeapAllocator
