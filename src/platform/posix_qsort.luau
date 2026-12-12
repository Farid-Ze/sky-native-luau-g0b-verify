--!strict
--!native
--!optimize 2

--[[
	src/platform/posix_qsort.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (Session 52 opt-in `enableS52Qsort = true`, default false).
	Deterministic index-permuted bottom-up iterative stable merge sort for `PLT<qsort>` (`0x02C4D2F0`),
	matching `tools/platform_unicorn_twin.py` (`QSORT_CMP_RET_TRAMP_VA = 0x7FFED040`) instruction-for-instruction.
	Preserves full AAPCS64 callee-saved state (`SP`, `X19..X28`, `X29`, `X30`, 128-bit `Q8..Q15`),
	enforces fail-closed pointer/overflow/alignment/recursion guards, and safely decrements `qsortDepth`
	on comparator `_longjmp` or fail-closed traps before re-throwing untouched.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")

type CpuState = AArch64Cpu.CpuState

export type QsortState = {
	qsortDepth: number,
	totalCalls: number,
	totalComparatorInvocations: number,
}

local QSORT_CMP_RET_TRAMP_VA = 0x7FFED040
local MAX_QSORT_DEPTH = 8
local MAX_NMEMB = 65536
local MAX_ELEM_SIZE = 65536
local MAX_TOTAL_BYTES = 16777216
local MASK32 = 0xFFFFFFFF

local PosixQsort = {}
PosixQsort.QSORT_CMP_RET_TRAMP_VA = QSORT_CMP_RET_TRAMP_VA
PosixQsort.MAX_QSORT_DEPTH = MAX_QSORT_DEPTH

function PosixQsort.new(): QsortState
	return {
		qsortDepth = 0,
		totalCalls = 0,
		totalComparatorInvocations = 0,
	}
end

local function readGuestBytes(cpu: CpuState, baseLo: number, totalBytes: number): buffer
	local dst = buffer.create(totalBytes)
	local off = 0
	while off + 4 <= totalBytes do
		buffer.writeu32(dst, off, AArch64Cpu.loadU32(cpu, baseLo + off))
		off += 4
	end
	while off < totalBytes do
		buffer.writeu8(dst, off, AArch64Cpu.loadU8(cpu, baseLo + off))
		off += 1
	end
	return dst
end

local function writePermutedElement(cpu: CpuState, srcBuf: buffer, srcOff: number, dstAddr: number, elemSize: number)
	local off = 0
	while off + 4 <= elemSize do
		AArch64Cpu.storeU32(cpu, dstAddr + off, buffer.readu32(srcBuf, srcOff + off))
		off += 4
	end
	while off < elemSize do
		AArch64Cpu.storeU8(cpu, dstAddr + off, buffer.readu8(srcBuf, srcOff + off))
		off += 1
	end
end

function PosixQsort.registerS52Handlers(
	state: QsortState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	regSym("qsort", function(cpu: CpuState)
		state.totalCalls += 1
		local baseLo, baseHi = AArch64Cpu.getX(cpu, 0)
		local nmembLo, nmembHi = AArch64Cpu.getX(cpu, 1)
		local sizeLo, sizeHi = AArch64Cpu.getX(cpu, 2)
		local comparLo, comparHi = AArch64Cpu.getX(cpu, 3)

		-- 1. Zero / trivial fast-path (`nmemb == 0` or `size == 0` or `nmemb == 1`)
		if (nmembHi == 0 and nmembLo == 0) or (sizeHi == 0 and sizeLo == 0) then
			return
		end
		if nmembHi == 0 and nmembLo == 1 then
			if baseHi ~= 0 or baseLo == 0 or comparHi ~= 0 or comparLo == 0 or (comparLo % 4) ~= 0 then
				error(
					string.format(
						"FAIL_CLOSED_QSORT_INVALID_PTR: base=0x%08X_%08X compar=0x%08X_%08X",
						baseHi,
						baseLo,
						comparHi,
						comparLo
					)
				)
			end
			if sizeHi ~= 0 or sizeLo > MAX_ELEM_SIZE or (baseLo + sizeLo) > MASK32 then
				error(
					string.format(
						"FAIL_CLOSED_QSORT_OVERFLOW: base=0x%08X nmemb=1 size=0x%08X_%08X",
						baseLo,
						sizeHi,
						sizeLo
					)
				)
			end
			return
		end

		-- 2. General fail-closed validation (`nmemb >= 2` and `size >= 1`)
		if baseHi ~= 0 or baseLo == 0 or comparHi ~= 0 or comparLo == 0 or (comparLo % 4) ~= 0 then
			error(
				string.format(
					"FAIL_CLOSED_QSORT_INVALID_PTR: base=0x%08X_%08X compar=0x%08X_%08X",
					baseHi,
					baseLo,
					comparHi,
					comparLo
				)
			)
		end
		if nmembHi ~= 0 or sizeHi ~= 0 or nmembLo > MAX_NMEMB or sizeLo > MAX_ELEM_SIZE then
			error(
				string.format(
					"FAIL_CLOSED_QSORT_OVERFLOW: nmemb=0x%08X_%08X size=0x%08X_%08X",
					nmembHi,
					nmembLo,
					sizeHi,
					sizeLo
				)
			)
		end
		local totalBytes = nmembLo * sizeLo
		if totalBytes > MAX_TOTAL_BYTES or (baseLo + totalBytes) > MASK32 then
			error(
				string.format(
					"FAIL_CLOSED_QSORT_OVERFLOW: base=0x%08X total=%d",
					baseLo,
					totalBytes
				)
			)
		end
		local savedSpLo = cpu.spLo
		local savedSpHi = cpu.spHi
		if savedSpHi ~= 0 or (savedSpLo % 16) ~= 0 then
			error(
				string.format(
					"FAIL_CLOSED_QSORT_UNALIGNED_SP: sp=0x%08X_%08X",
					savedSpHi,
					savedSpLo
				)
			)
		end
		if state.qsortDepth >= MAX_QSORT_DEPTH then
			error(string.format("FAIL_CLOSED_QSORT_MAX_DEPTH: depth=%d", state.qsortDepth))
		end

		-- 3. Snapshot full AAPCS64 callee-saved registers (`SP`, `X19..X28`, `X29`, `X30`, 128-bit `Q8..Q15`)
		local savedLrLo, savedLrHi = AArch64Cpu.getX(cpu, 30)
		local savedXLo: { number } = table.create(11, 0)
		local savedXHi: { number } = table.create(11, 0)
		for idxReg = 1, 11 do
			local r = 18 + idxReg -- X19..X29
			local lo, hi = AArch64Cpu.getX(cpu, r)
			savedXLo[idxReg] = lo
			savedXHi[idxReg] = hi
		end
		local savedQ0: { number } = table.create(8, 0)
		local savedQ1: { number } = table.create(8, 0)
		local savedQ2: { number } = table.create(8, 0)
		local savedQ3: { number } = table.create(8, 0)
		for qi = 1, 8 do
			local slot = 8 + qi -- Q8..Q15 (1-based indices 9..16)
			savedQ0[qi] = cpu.q0[slot]
			savedQ1[qi] = cpu.q1[slot]
			savedQ2[qi] = cpu.q2[slot]
			savedQ3[qi] = cpu.q3[slot]
		end

		-- 4. Exact index-permuted bottom-up iterative stable merge sort
		local idx: { number } = table.create(nmembLo, 0)
		local tmp: { number } = table.create(nmembLo, 0)
		for r = 0, nmembLo - 1 do
			idx[r + 1] = r
		end

		state.qsortDepth += 1
		local ok, err = pcall(function()
			local width = 1
			while width < nmembLo do
				local left = 0
				while left < nmembLo do
					local mid = left + width
					if mid > nmembLo then
						mid = nmembLo
					end
					local right = left + 2 * width
					if right > nmembLo then
						right = nmembLo
					end
					local i = left
					local j = mid
					local k = left
					while i < mid and j < right do
						local ptrA = baseLo + idx[i + 1] * sizeLo
						local ptrB = baseLo + idx[j + 1] * sizeLo
						cpu.spLo = savedSpLo
						cpu.spHi = savedSpHi
						AArch64Cpu.setX(cpu, 0, ptrA, 0)
						AArch64Cpu.setX(cpu, 1, ptrB, 0)
						state.totalComparatorInvocations += 1
						AArch64Cpu.callIndirect(cpu, comparLo, 0, QSORT_CMP_RET_TRAMP_VA, 0)
						if cpu.spLo ~= savedSpLo or cpu.spHi ~= savedSpHi then
							error(
								string.format(
									"FAIL_CLOSED_QSORT_SP_CLOBBERED: expected=0x%08X got=0x%08X",
									savedSpLo,
									cpu.spLo
								)
							)
						end
						local w0 = AArch64Cpu.getW(cpu, 0)
						local cmpRes = if w0 >= 0x80000000 then w0 - 0x100000000 else w0
						if cmpRes <= 0 then
							tmp[k + 1] = idx[i + 1]
							i += 1
						else
							tmp[k + 1] = idx[j + 1]
							j += 1
						end
						k += 1
					end
					while i < mid do
						tmp[k + 1] = idx[i + 1]
						i += 1
						k += 1
					end
					while j < right do
						tmp[k + 1] = idx[j + 1]
						j += 1
						k += 1
					end
					for p = left + 1, right do
						idx[p] = tmp[p]
					end
					left += 2 * width
				end
				width *= 2
			end
		end)
		state.qsortDepth -= 1
		if not ok then
			error(err, 0)
		end

		-- 5. Single host-buffered permutation commit & callee-saved register restore
		local origBytes = readGuestBytes(cpu, baseLo, totalBytes)
		for r = 0, nmembLo - 1 do
			local srcOff = idx[r + 1] * sizeLo
			local dstAddr = baseLo + r * sizeLo
			writePermutedElement(cpu, origBytes, srcOff, dstAddr, sizeLo)
		end

		cpu.spLo = savedSpLo
		cpu.spHi = savedSpHi
		for idxReg = 1, 11 do
			AArch64Cpu.setX(cpu, 18 + idxReg, savedXLo[idxReg], savedXHi[idxReg])
		end
		for qi = 1, 8 do
			local slot = 8 + qi
			cpu.q0[slot] = savedQ0[qi]
			cpu.q1[slot] = savedQ1[qi]
			cpu.q2[slot] = savedQ2[qi]
			cpu.q3[slot] = savedQ3[qi]
		end
		AArch64Cpu.setX(cpu, 30, savedLrLo, savedLrHi)
	end)
end

return PosixQsort
