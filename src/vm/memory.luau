--!strict
--!native
--!optimize 2

--[[
	src/vm/memory.luau
	Deterministic flat little-endian LinearMemory (up to 1 GiB = 2^30 bytes, covering
	bin/libBootloader.so's ~58.14 MiB PT_LOAD virtual span), downward-growing 16-byte-aligned
	AAPCS64 virtual stack pointer `sp`, C99 memory primitives (memcpy/memmove/memset/memcmp),
	and Software MMU PagedMemory for cross-page/sparse virtual spaces.
]]

local MAX_BUFFER_SIZE: number = 1073741824 -- 1 GiB hard Luau buffer cap (2^30)

export type LinearMemory = {
	buf: buffer,
	size: number,
	sp: number,
	stackBase: number,
	stackLimit: number,
}

export type PagedMemory = {
	pageSize: number,
	pages: { [number]: buffer },
	scratch: buffer,
}

local Memory = {}
Memory.MAX_BUFFER_SIZE = MAX_BUFFER_SIZE

function Memory.createLinear(totalBytes: number, stackLimit: number?, stackBase: number?): LinearMemory
	if totalBytes < 0 or totalBytes > MAX_BUFFER_SIZE then
		error("LinearMemory size out of bounds [0, 1 GiB]")
	end
	local sBase: number = if stackBase ~= nil then stackBase else totalBytes
	local sLimit: number = if stackLimit ~= nil then stackLimit else 0
	-- Enforce 16-byte AAPCS64 SP alignment
	sBase = sBase - (sBase % 16)
	if sLimit < 0 or sBase > totalBytes or sLimit > sBase then
		error("Invalid AAPCS64 virtual stack bounds")
	end
	return {
		buf = buffer.create(totalBytes),
		size = totalBytes,
		sp = sBase,
		stackBase = sBase,
		stackLimit = sLimit,
	}
end

function Memory.spAlloc(mem: LinearMemory, byteCount: number): number
	if byteCount < 0 then
		error("Negative stack allocation")
	end
	local rem: number = byteCount % 16
	local aligned: number = if rem == 0 then byteCount else byteCount + (16 - rem)
	local newSp: number = mem.sp - aligned
	if newSp < mem.stackLimit then
		error("Virtual AAPCS64 stack overflow")
	end
	mem.sp = newSp
	return newSp
end

function Memory.spRestore(mem: LinearMemory, savedSp: number)
	if savedSp < mem.stackLimit or savedSp > mem.stackBase or (savedSp % 16) ~= 0 then
		error("Invalid AAPCS64 stack pointer restore")
	end
	mem.sp = savedSp
end

function Memory.readu64(b: buffer, offset: number): (number, number)
	return buffer.readu32(b, offset), buffer.readu32(b, offset + 4)
end

function Memory.writeu64(b: buffer, offset: number, lo: number, hi: number)
	buffer.writeu32(b, offset, lo)
	buffer.writeu32(b, offset + 4, hi)
end

function Memory.memcpy(dstBuf: buffer, dstOff: number, srcBuf: buffer, srcOff: number, count: number)
	if count == 0 then
		return
	end
	buffer.copy(dstBuf, dstOff, srcBuf, srcOff, count)
end

function Memory.memmove(b: buffer, dstOff: number, srcOff: number, count: number)
	if count == 0 or dstOff == srcOff then
		return
	end
	-- Luau buffer.copy guarantees C memmove semantics for overlapping same-buffer slices
	buffer.copy(b, dstOff, b, srcOff, count)
end

function Memory.memset(b: buffer, dstOff: number, byteVal: number, count: number)
	if count == 0 then
		return
	end
	buffer.fill(b, dstOff, byteVal, count)
end

function Memory.memcmp(aBuf: buffer, aOff: number, bBuf: buffer, bOff: number, count: number): number
	local i: number = 0
	-- Fast 4-byte little-endian word scan; byteswap converts first differing byte to MSB
	while i + 4 <= count do
		local wa: number = buffer.readu32(aBuf, aOff + i)
		local wb: number = buffer.readu32(bBuf, bOff + i)
		if wa ~= wb then
			local ba: number = bit32.byteswap(wa)
			local bb: number = bit32.byteswap(wb)
			return if ba < bb then -1 else 1
		end
		i += 4
	end
	while i < count do
		local xa: number = buffer.readu8(aBuf, aOff + i)
		local xb: number = buffer.readu8(bBuf, bOff + i)
		if xa ~= xb then
			return xa - xb
		end
		i += 1
	end
	return 0
end

function Memory.memcmpExactByteDiff(
	aBuf: buffer,
	aOff: number,
	bBuf: buffer,
	bOff: number,
	count: number
): number
	local i: number = 0
	-- Fast 4-byte word skip while identical; on mismatch, return exact unsigned byte difference a[k] - b[k]
	while i + 4 <= count do
		local wa: number = buffer.readu32(aBuf, aOff + i)
		local wb: number = buffer.readu32(bBuf, bOff + i)
		if wa ~= wb then
			for k = 0, 3 do
				local xa: number = buffer.readu8(aBuf, aOff + i + k)
				local xb: number = buffer.readu8(bBuf, bOff + i + k)
				if xa ~= xb then
					return xa - xb
				end
			end
		end
		i += 4
	end
	while i < count do
		local xa: number = buffer.readu8(aBuf, aOff + i)
		local xb: number = buffer.readu8(bBuf, bOff + i)
		if xa ~= xb then
			return xa - xb
		end
		i += 1
	end
	return 0
end

-- ============================================================================
-- Software MMU PagedMemory (supports >1 GiB up to 53-bit virtual addresses)
-- ============================================================================

function Memory.createPaged(pageSize: number?): PagedMemory
	local pSize: number = if pageSize ~= nil then pageSize else 4096
	if pSize < 8 or pSize > MAX_BUFFER_SIZE then
		error("Invalid PagedMemory pageSize")
	end
	return {
		pageSize = pSize,
		pages = {},
		scratch = buffer.create(16),
	}
end

function Memory.getOrAllocPage(pmem: PagedMemory, pageIdx: number): buffer
	local page = pmem.pages[pageIdx]
	if page == nil then
		page = buffer.create(pmem.pageSize)
		pmem.pages[pageIdx] = page
	end
	return page
end

function Memory.pagedWriteU8(pmem: PagedMemory, addr: number, val: number)
	local pSize: number = pmem.pageSize
	local pageIdx: number = addr // pSize
	local off: number = addr - pageIdx * pSize
	buffer.writeu8(Memory.getOrAllocPage(pmem, pageIdx), off, val)
end

function Memory.pagedReadU8(pmem: PagedMemory, addr: number): number
	local pSize: number = pmem.pageSize
	local pageIdx: number = addr // pSize
	local off: number = addr - pageIdx * pSize
	return buffer.readu8(Memory.getOrAllocPage(pmem, pageIdx), off)
end

function Memory.pagedWriteU32(pmem: PagedMemory, addr: number, val: number)
	local pSize: number = pmem.pageSize
	local pageIdx: number = addr // pSize
	local off: number = addr - pageIdx * pSize
	if off + 4 <= pSize then
		buffer.writeu32(Memory.getOrAllocPage(pmem, pageIdx), off, val)
		return
	end
	local scratch = pmem.scratch
	buffer.writeu32(scratch, 0, val)
	local p0 = Memory.getOrAllocPage(pmem, pageIdx)
	local p1 = Memory.getOrAllocPage(pmem, pageIdx + 1)
	local firstBytes: number = pSize - off
	buffer.copy(p0, off, scratch, 0, firstBytes)
	buffer.copy(p1, 0, scratch, firstBytes, 4 - firstBytes)
end

function Memory.pagedReadU32(pmem: PagedMemory, addr: number): number
	local pSize: number = pmem.pageSize
	local pageIdx: number = addr // pSize
	local off: number = addr - pageIdx * pSize
	if off + 4 <= pSize then
		return buffer.readu32(Memory.getOrAllocPage(pmem, pageIdx), off)
	end
	local p0 = Memory.getOrAllocPage(pmem, pageIdx)
	local p1 = Memory.getOrAllocPage(pmem, pageIdx + 1)
	local firstBytes: number = pSize - off
	local scratch = pmem.scratch
	buffer.copy(scratch, 0, p0, off, firstBytes)
	buffer.copy(scratch, firstBytes, p1, 0, 4 - firstBytes)
	return buffer.readu32(scratch, 0)
end

function Memory.pagedWriteU64(pmem: PagedMemory, addr: number, lo: number, hi: number)
	local pSize: number = pmem.pageSize
	local pageIdx: number = addr // pSize
	local off: number = addr - pageIdx * pSize
	if off + 8 <= pSize then
		local p = Memory.getOrAllocPage(pmem, pageIdx)
		buffer.writeu32(p, off, lo)
		buffer.writeu32(p, off + 4, hi)
		return
	end
	local scratch = pmem.scratch
	buffer.writeu32(scratch, 0, lo)
	buffer.writeu32(scratch, 4, hi)
	local p0 = Memory.getOrAllocPage(pmem, pageIdx)
	local p1 = Memory.getOrAllocPage(pmem, pageIdx + 1)
	local firstBytes: number = pSize - off
	buffer.copy(p0, off, scratch, 0, firstBytes)
	buffer.copy(p1, 0, scratch, firstBytes, 8 - firstBytes)
end

function Memory.pagedReadU64(pmem: PagedMemory, addr: number): (number, number)
	local pSize: number = pmem.pageSize
	local pageIdx: number = addr // pSize
	local off: number = addr - pageIdx * pSize
	if off + 8 <= pSize then
		local p = Memory.getOrAllocPage(pmem, pageIdx)
		return buffer.readu32(p, off), buffer.readu32(p, off + 4)
	end
	local p0 = Memory.getOrAllocPage(pmem, pageIdx)
	local p1 = Memory.getOrAllocPage(pmem, pageIdx + 1)
	local firstBytes: number = pSize - off
	local scratch = pmem.scratch
	buffer.copy(scratch, 0, p0, off, firstBytes)
	buffer.copy(scratch, firstBytes, p1, 0, 8 - firstBytes)
	return buffer.readu32(scratch, 0), buffer.readu32(scratch, 4)
end

return Memory
