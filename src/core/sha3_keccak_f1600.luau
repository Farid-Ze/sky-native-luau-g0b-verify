--!strict
--!native
--!optimize 2

--[[
	src/core/sha3_keccak_f1600.luau
	Slice #2: Deterministic [EKSAK 1:1] multi-function compositional reconstruction of the
	3-level FIPS-202 / BoringSSL AArch64 sponge subsystem in `bin/libBootloader.so`:
	  1. `KeccakF1600_inner` (`0x02C08B00 .. 0x02C08D40`, 576 B, 144 insns, custom 25-lane register ABI)
	  2. `KeccakF1600`       (`0x02C08D40 .. 0x02C08E00`, 192 B,  48 insns, AAPCS64 internal helper)
	  3. `SHA3_absorb`       (`0x02C08E00 .. 0x02C09060`, 608 B, 152 insns, exported `.dynsym` AAPCS64)
	  4. `SHA3_squeeze`      (`0x02C09060 .. 0x02C09138`, 216 B,  54 insns, exported `.dynsym` AAPCS64)

	Binary Provenance Witnesses:
	  - Embedded `.text` Round Constants (`iotas[0..23]`):
	      RVA `0x02C08A40 .. 0x02C08B00` (192 bytes = 24 x uint64_t little-endian), addressed via
	      `0x02C08B00: adr x28, #0x2c08a40` and terminated via `0x02C08C78: tst x27, #0xff`.
	      Mounted deterministically at offset `0x40` of static module memory via `src/vm/elf_image.luau`.
	  - Verified Exported Signatures (proven from `0x02C08E00..0x02C09138` machine code):
	      * `size_t SHA3_absorb(uint64_t A[25] /*X0*/, const uint8_t *inp /*X1*/, size_t len /*X2*/, size_t r /*X3*/)`
	        -> returns remaining unabsorbed byte count `rem < r` in `X0`.
	      * `void SHA3_squeeze(uint64_t A[25] /*X0*/, uint8_t *out /*X1*/, size_t len /*X2*/, size_t r /*X3*/)`
	        -> 4-argument ABI (`0x02C09084: ldr x4, [x0], #8` overwrites `X4` on entry; calls `KeccakF1600`
	           @ `0x02C08D40` whenever a full rate block `r` is exhausted while remaining `len > 0`).
]]

local Memory = require("../vm/memory")
local Int64 = require("../vm/int64")
local ElfImage = require("../vm/elf_image")

type LinearMemory = Memory.LinearMemory

-- Exact 24 x uint64_t Keccak-f[1600] iota round constants extracted byte-for-byte from
-- `bin/libBootloader.so` `.text` RVA `0x02C08A40 .. 0x02C08B00` as `(lo, hi)` u32 pairs:
local IOTAS_FLAT_U32: { number } = {
	0x00000001, 0x00000000, -- [0]  0x02C08A40
	0x00008082, 0x00000000, -- [1]  0x02C08A48
	0x0000808A, 0x80000000, -- [2]  0x02C08A50
	0x80008000, 0x80000000, -- [3]  0x02C08A58
	0x0000808B, 0x00000000, -- [4]  0x02C08A60
	0x80000001, 0x00000000, -- [5]  0x02C08A68
	0x80008081, 0x80000000, -- [6]  0x02C08A70
	0x00008009, 0x80000000, -- [7]  0x02C08A78
	0x0000008A, 0x00000000, -- [8]  0x02C08A80
	0x00000088, 0x00000000, -- [9]  0x02C08A88
	0x80008009, 0x00000000, -- [10] 0x02C08A90
	0x8000000A, 0x00000000, -- [11] 0x02C08A98
	0x8000808B, 0x00000000, -- [12] 0x02C08AA0
	0x0000008B, 0x80000000, -- [13] 0x02C08AA8
	0x00008089, 0x80000000, -- [14] 0x02C08AB0
	0x00008003, 0x80000000, -- [15] 0x02C08AB8
	0x00008002, 0x80000000, -- [16] 0x02C08AC0
	0x00000080, 0x80000000, -- [17] 0x02C08AC8
	0x0000800A, 0x00000000, -- [18] 0x02C08AD0
	0x8000000A, 0x80000000, -- [19] 0x02C08AD8
	0x80008081, 0x80000000, -- [20] 0x02C08AE0
	0x00008080, 0x80000000, -- [21] 0x02C08AE8
	0x80000001, 0x00000000, -- [22] 0x02C08AF0
	0x80008008, 0x80000000, -- [23] 0x02C08AF8
}

-- Mount static `.text` constant page slice `[0x02C08A00..0x02C08B00)` at sub-page offset `0x40`
local STATIC_CONST_MEM: LinearMemory = ElfImage.createModuleMemory(256, 64)
local IOTAS_STATIC_OFF: number = 0x40
ElfImage.mountU64Pairs(STATIC_CONST_MEM, IOTAS_STATIC_OFF, IOTAS_FLAT_U32)

local IOTAS_RAW_SLICE: buffer = buffer.create(192)
buffer.copy(IOTAS_RAW_SLICE, 0, STATIC_CONST_MEM.buf, IOTAS_STATIC_OFF, 192)

-- Dedicated 25-lane register file (`x0..x17, x25, x19..x24`) + 5-lane Theta scratch
local REG_LANES: buffer = buffer.create(200)
local THETA_C: buffer = buffer.create(40)
local THETA_D: buffer = buffer.create(40)

-- Rho+Pi destination/source/ror64 schedule matching `0x02C08BE4..0x02C08C30` (first 20 steps)
local RHO_PI_DST: { number } = {
	1, 2, 3, 4, 6, 12, 18, 24, 9, 13, 17, 21, 22, 19, 11, 8, 14, 23, 7, 16,
}
local RHO_PI_SRC: { number } = {
	6, 12, 18, 24, 9, 13, 17, 21, 22, 19, 11, 8, 14, 23, 7, 16, 20, 15, 10, 5,
}
local RHO_PI_ROR: { number } = {
	20, 21, 43, 50, 44, 39, 49, 62, 3, 56, 54, 9, 25, 8, 58, 19, 46, 23, 61, 28,
}

local Slice02 = {}
Slice02.RVA_IOTAS_START = 0x02C08A40
Slice02.RVA_IOTAS_END = 0x02C08B00
Slice02.RVA_KECCAK_INNER = 0x02C08B00
Slice02.RVA_KECCAK_WRAPPER = 0x02C08D40
Slice02.RVA_SHA3_ABSORB = 0x02C08E00
Slice02.RVA_SHA3_SQUEEZE = 0x02C09060
Slice02.RVA_SLICE_END = 0x02C09138
Slice02.STATE_BYTE_LEN = 200
Slice02.IOTAS_BUFFER = IOTAS_RAW_SLICE

-- Level 3 Leaf: `__KeccakF1600` (`0x02C08B00 .. 0x02C08D40`)
-- Operates on caller's 25-lane register state `s` (`200` B) and caller's pre-allocated stack scratch `[mem.sp + 0x00..0x1F]`.
function Slice02.keccakF1600Inner(mem: LinearMemory, s: buffer)
	local spScratch: number = mem.sp
	local memBuf: buffer = mem.buf
	local cBuf: buffer = THETA_C
	local dBuf: buffer = THETA_D
	local iotasBuf: buffer = STATIC_CONST_MEM.buf
	local iotaCursor: number = IOTAS_STATIC_OFF -- `0x02C08B00: adr x28, #0x2c08a40`

	-- `0x02C08B08: stp x28, x30, [sp, #0x10]`
	Memory.writeu64(memBuf, spScratch + 0x10, iotaCursor, 0)
	Memory.writeu64(memBuf, spScratch + 0x18, 0, 0)

	while true do
		-- `0x02C08B14: stp x4, x9, [sp]`
		buffer.copy(memBuf, spScratch, s, 4 * 8, 8)
		buffer.copy(memBuf, spScratch + 8, s, 9 * 8, 8)

		-- 1. Theta (`0x02C08B10 .. 0x02C08BDC`)
		do
			for x = 0, 4 do
				local xOff: number = x * 8
				local cLo: number = bit32.bxor(
					buffer.readu32(s, xOff),
					buffer.readu32(s, xOff + 40),
					buffer.readu32(s, xOff + 80),
					buffer.readu32(s, xOff + 120),
					buffer.readu32(s, xOff + 160)
				)
				local cHi: number = bit32.bxor(
					buffer.readu32(s, xOff + 4),
					buffer.readu32(s, xOff + 44),
					buffer.readu32(s, xOff + 84),
					buffer.readu32(s, xOff + 124),
					buffer.readu32(s, xOff + 164)
				)
				buffer.writeu32(cBuf, xOff, cLo)
				buffer.writeu32(cBuf, xOff + 4, cHi)
			end

			for x = 0, 4 do
				local prevOff: number = ((x + 4) % 5) * 8
				local nextOff: number = ((x + 1) % 5) * 8
				local rLo: number, rHi: number = Int64.ror64(
					buffer.readu32(cBuf, nextOff),
					buffer.readu32(cBuf, nextOff + 4),
					63
				)
				local dOff: number = x * 8
				buffer.writeu32(dBuf, dOff, bit32.bxor(buffer.readu32(cBuf, prevOff), rLo))
				buffer.writeu32(dBuf, dOff + 4, bit32.bxor(buffer.readu32(cBuf, prevOff + 4), rHi))
			end

			for y = 0, 4 do
				local rowOff: number = y * 40
				for x = 0, 4 do
					local dOff: number = x * 8
					local aOff: number = rowOff + dOff
					buffer.writeu32(s, aOff, bit32.bxor(buffer.readu32(s, aOff), buffer.readu32(dBuf, dOff)))
					buffer.writeu32(
						s,
						aOff + 4,
						bit32.bxor(buffer.readu32(s, aOff + 4), buffer.readu32(dBuf, dOff + 4))
					)
				end
			end
		end

		-- 2. Rho + Pi (`0x02C08BE0 .. 0x02C08C40`)
		do
			local old1Lo: number = buffer.readu32(s, 8)
			local old1Hi: number = buffer.readu32(s, 12)
			local old2Lo: number = buffer.readu32(s, 16)
			local old2Hi: number = buffer.readu32(s, 20)
			local old3Lo: number = buffer.readu32(s, 24)
			local old3Hi: number = buffer.readu32(s, 28)
			local old4Lo: number = buffer.readu32(s, 32)
			local old4Hi: number = buffer.readu32(s, 36)

			for step = 1, 20 do
				local sOff: number = RHO_PI_SRC[step] * 8
				local dOff: number = RHO_PI_DST[step] * 8
				local nLo: number, nHi: number =
					Int64.ror64(buffer.readu32(s, sOff), buffer.readu32(s, sOff + 4), RHO_PI_ROR[step])
				buffer.writeu32(s, dOff, nLo)
				buffer.writeu32(s, dOff + 4, nHi)
			end

			-- Final 4 steps from saved post-Theta lanes 3, 1, 4, 2 (`0x02C08C34..0x02C08C40`)
			local l5Lo: number, l5Hi: number = Int64.ror64(old3Lo, old3Hi, 36)
			buffer.writeu32(s, 5 * 8, l5Lo)
			buffer.writeu32(s, 5 * 8 + 4, l5Hi)

			local l10Lo: number, l10Hi: number = Int64.ror64(old1Lo, old1Hi, 63)
			buffer.writeu32(s, 10 * 8, l10Lo)
			buffer.writeu32(s, 10 * 8 + 4, l10Hi)

			local l15Lo: number, l15Hi: number = Int64.ror64(old4Lo, old4Hi, 37)
			buffer.writeu32(s, 15 * 8, l15Lo)
			buffer.writeu32(s, 15 * 8 + 4, l15Hi)

			local l20Lo: number, l20Hi: number = Int64.ror64(old2Lo, old2Hi, 2)
			buffer.writeu32(s, 20 * 8, l20Lo)
			buffer.writeu32(s, 20 * 8 + 4, l20Hi)
		end

		-- 3. Chi + Iota (`0x02C08C44 .. 0x02C08D20`)
		local curIotaOff: number = buffer.readu32(memBuf, spScratch + 0x10)
		local rcLo: number = buffer.readu32(iotasBuf, curIotaOff)
		local rcHi: number = buffer.readu32(iotasBuf, curIotaOff + 4)
		local nextIotaOff: number = curIotaOff + 8
		Memory.writeu64(memBuf, spScratch + 0x10, nextIotaOff, 0)

		do
			for y = 0, 4 do
				local rOff: number = y * 40
				local a0L: number, a0H: number = buffer.readu32(s, rOff), buffer.readu32(s, rOff + 4)
				local a1L: number, a1H: number = buffer.readu32(s, rOff + 8), buffer.readu32(s, rOff + 12)
				local a2L: number, a2H: number = buffer.readu32(s, rOff + 16), buffer.readu32(s, rOff + 20)
				local a3L: number, a3H: number = buffer.readu32(s, rOff + 24), buffer.readu32(s, rOff + 28)
				local a4L: number, a4H: number = buffer.readu32(s, rOff + 32), buffer.readu32(s, rOff + 36)

				buffer.writeu32(s, rOff, bit32.bxor(a0L, bit32.band(a2L, bit32.bnot(a1L))))
				buffer.writeu32(s, rOff + 4, bit32.bxor(a0H, bit32.band(a2H, bit32.bnot(a1H))))

				buffer.writeu32(s, rOff + 8, bit32.bxor(a1L, bit32.band(a3L, bit32.bnot(a2L))))
				buffer.writeu32(s, rOff + 12, bit32.bxor(a1H, bit32.band(a3H, bit32.bnot(a2H))))

				buffer.writeu32(s, rOff + 16, bit32.bxor(a2L, bit32.band(a4L, bit32.bnot(a3L))))
				buffer.writeu32(s, rOff + 20, bit32.bxor(a2H, bit32.band(a4H, bit32.bnot(a3H))))

				buffer.writeu32(s, rOff + 24, bit32.bxor(a3L, bit32.band(a0L, bit32.bnot(a4L))))
				buffer.writeu32(s, rOff + 28, bit32.bxor(a3H, bit32.band(a0H, bit32.bnot(a4H))))

				buffer.writeu32(s, rOff + 32, bit32.bxor(a4L, bit32.band(a1L, bit32.bnot(a0L))))
				buffer.writeu32(s, rOff + 36, bit32.bxor(a4H, bit32.band(a1H, bit32.bnot(a0H))))
			end

			-- `0x02C08C88: eor x0, x0, x30`
			buffer.writeu32(s, 0, bit32.bxor(buffer.readu32(s, 0), rcLo))
			buffer.writeu32(s, 4, bit32.bxor(buffer.readu32(s, 4), rcHi))
		end

		-- `0x02C08C78: tst x27, #0xff` ... `0x02C08D20: b.ne #0x2c08b10`
		if bit32.band(nextIotaOff, 0xFF) == 0 then
			break
		end
	end
end

-- Level 2 Wrapper: `KeccakF1600` (`0x02C08D40 .. 0x02C08E00`, AAPCS64 `void KeccakF1600(uint64_t A[25])`)
function Slice02.keccakF1600(mem: LinearMemory, aAddr: number)
	-- `stp x29, x30, [sp, #-0x80]!; ...; sub sp, sp, #0x30` -> 0xB0 bytes
	local savedSp: number = mem.sp
	local frameSp: number = Memory.spAlloc(mem, 0xB0)
	local buf: buffer = mem.buf
	Memory.writeu64(buf, frameSp + 0x20, aAddr, 0)

	buffer.copy(REG_LANES, 0, buf, aAddr, 200)
	Slice02.keccakF1600Inner(mem, REG_LANES)
	local reloadA: number = buffer.readu32(buf, frameSp + 0x20)
	buffer.copy(buf, reloadA, REG_LANES, 0, 200)

	Memory.spRestore(mem, savedSp)
end

-- Exact lane-count cascade matching `0x02C08E8C .. 0x02C08FE0` (`cmp x30, #0x10 .. #0xC0` with `b.lo`/`b.eq`)
local function computeAbsorbLaneCount(rLo: number, rHi: number): number
	if rHi ~= 0 or rLo > 0xC0 then
		return 25
	end
	for k = 1, 12 do
		local thr: number = k * 16
		if rLo < thr then
			return 2 * k - 1
		elseif rLo == thr then
			return 2 * k
		end
	end
	return 25
end

-- Level 1 Exported Entrypoint: `SHA3_absorb` (`0x02C08E00 .. 0x02C09060`)
-- `size_t SHA3_absorb(uint64_t A[25] /*X0*/, const uint8_t *inp /*X1*/, size_t len /*X2*/, size_t r /*X3*/)`
function Slice02.sha3Absorb(
	mem: LinearMemory,
	aAddr: number,
	inpAddr: number,
	lenLo: number,
	lenHi: number,
	rLo: number,
	rHi: number
): (number, number)
	-- `stp x29, x30, [sp, #-0x80]!; ...; sub sp, sp, #0x40` -> 0xC0 bytes
	local savedSp: number = mem.sp
	local frameSp: number = Memory.spAlloc(mem, 0xC0)
	local buf: buffer = mem.buf

	Memory.writeu64(buf, frameSp + 0x20, aAddr, 0)
	Memory.writeu64(buf, frameSp + 0x28, inpAddr, 0)
	Memory.writeu64(buf, frameSp + 0x30, lenLo, lenHi)
	Memory.writeu64(buf, frameSp + 0x38, rLo, rHi)

	-- `0x02C08E3C..0x02C08E6C`: Load all 25 state lanes into registers upfront
	buffer.copy(REG_LANES, 0, buf, aAddr, 200)

	local curInp: number = inpAddr
	local remLo: number = lenLo
	local remHi: number = lenHi
	local curRLo: number = rLo
	local curRHi: number = rHi

	while true do
		-- `0x02C08E80: subs x26, x28, x30; b.lo #0x2c09000`
		if Int64.cmpu64(remLo, remHi, curRLo, curRHi) < 0 then
			break
		end
		local nextRemLo: number, nextRemHi: number = Int64.sub64(remLo, remHi, curRLo, curRHi)
		Memory.writeu64(buf, frameSp + 0x30, nextRemLo, nextRemHi)

		local lanesToXor: number = computeAbsorbLaneCount(curRLo, curRHi)
		for laneIdx = 0, lanesToXor - 1 do
			local laneOff: number = laneIdx * 8
			local wLo: number = buffer.readu32(buf, curInp)
			local wHi: number = buffer.readu32(buf, curInp + 4)
			curInp += 8
			buffer.writeu32(REG_LANES, laneOff, bit32.bxor(buffer.readu32(REG_LANES, laneOff), wLo))
			buffer.writeu32(REG_LANES, laneOff + 4, bit32.bxor(buffer.readu32(REG_LANES, laneOff + 4), wHi))
		end

		Memory.writeu64(buf, frameSp + 0x28, curInp, 0)
		Slice02.keccakF1600Inner(mem, REG_LANES)

		curInp = buffer.readu32(buf, frameSp + 0x28)
		remLo, remHi = Memory.readu64(buf, frameSp + 0x30)
		curRLo, curRHi = Memory.readu64(buf, frameSp + 0x38)
	end

	-- `0x02C09000..0x02C09034`: Store all 25 state lanes back to `[A]`
	local dstA: number = buffer.readu32(buf, frameSp + 0x20)
	buffer.copy(buf, dstA, REG_LANES, 0, 200)

	Memory.spRestore(mem, savedSp)
	return remLo, remHi
end

-- Level 1 Exported Entrypoint: `SHA3_squeeze` (`0x02C09060 .. 0x02C09138`)
-- `void SHA3_squeeze(uint64_t A[25] /*X0*/, uint8_t *out /*X1*/, size_t len /*X2*/, size_t r /*X3*/)`
function Slice02.sha3Squeeze(
	mem: LinearMemory,
	aAddr: number,
	outAddr: number,
	lenLo: number,
	lenHi: number,
	rLo: number,
	rHi: number
)
	-- `0x02C09064: stp x29, x30, [sp, #-0x30]!` -> 0x30 bytes
	local savedSp: number = mem.sp
	local _frameSp: number = Memory.spAlloc(mem, 0x30)
	local buf: buffer = mem.buf

	local curA: number = aAddr
	local curOut: number = outAddr
	local remLenLo: number = lenLo
	local remLenHi: number = lenHi
	local remRLo: number = rLo
	local remRHi: number = rHi

	while true do
		-- `0x02C09084: ldr x4, [x0], #8`
		local wLo: number = buffer.readu32(buf, curA)
		local wHi: number = buffer.readu32(buf, curA + 4)
		curA += 8

		-- `0x02C09088: cmp x21, #8; b.lo #0x2c090c0`
		if Int64.cmpu64(remLenLo, remLenHi, 8, 0) < 0 then
			-- Unrolled up to 7 tail bytes (`0x02C090C0 .. 0x02C09120`)
			for step = 1, 7 do
				buffer.writeu8(buf, curOut, bit32.band(wLo, 0xFF))
				curOut += 1
				if step == 7 then
					break
				end
				wLo, wHi = Int64.shr64(wLo, wHi, 8)
				remLenLo, remLenHi = Int64.sub64(remLenLo, remLenHi, 1, 0)
				if remLenLo == 0 and remLenHi == 0 then
					break
				end
			end
			break
		end

		-- `0x02C09090: str x4, [x20], #8; subs x21, x21, #8; b.eq #0x2c09124`
		buffer.writeu32(buf, curOut, wLo)
		buffer.writeu32(buf, curOut + 4, wHi)
		curOut += 8
		remLenLo, remLenHi = Int64.sub64(remLenLo, remLenHi, 8, 0)
		if remLenLo == 0 and remLenHi == 0 then
			break
		end

		-- `0x02C0909C: subs x3, x3, #8; b.hi #0x2c09084`
		local hadMoreInBlock: boolean = Int64.cmpu64(remRLo, remRHi, 8, 0) > 0
		remRLo, remRHi = Int64.sub64(remRLo, remRHi, 8, 0)
		if not hadMoreInBlock then
			-- `0x02C090A4: mov x0, x19; bl #0x2c08d40; mov x0, x19; mov x3, x22`
			Slice02.keccakF1600(mem, aAddr)
			curA = aAddr
			remRLo = rLo
			remRHi = rHi
		end
	end

	Memory.spRestore(mem, savedSp)
end

return Slice02
