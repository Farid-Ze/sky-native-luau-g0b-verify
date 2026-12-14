--!strict
--!native
--!optimize 2

--[[
	src/core/sky_winged_light_progression.luau
	[EKSAK 1:1] Deterministic Luau reconstruction of Sky 0.35.2 Core Gameplay Slice #5
	(`SLICE_05_SKY_WINGED_LIGHT_PROGRESSION`, domain `AVATAR_ENERGY_FLIGHT_HEALTH`)
	from `bin/libBootloader.so` (AArch64 / AAPCS64):

	  1. `lookupWingThreshold_011882CC`            (`0x011882CC..0x01188310`,  68 B, FDE `0x00808FD4`)
	  2. `getPlayerWingLevel_01188440`             (`0x01188440..0x01188550`, 272 B, FDE `0x00809098`)
	  3. `getWingedLightRequiredForLevel_01188EF4` (`0x01188EF4..0x01188FE8`, 244 B, FDE `0x008094D8`)

	Shared `.rodata` threshold LUT @ `0x005AD1F0..0x005AD22C` (`60` B, `15 x uint32_t`,
	SHA-256 `DAF1085E9F4EBFFC3B53A28C83B5DCBB9B791E7269D4519BD060BE84EAE81E04`):
	  `[1, 2, 5, 10, 20, 35, 55, 75, 100, 120, 150, 200, 250, 300, 400]`
	Mounted verbatim into `LinearMemory` via `ElfImage.mountU32Words` and read directly
	from memory on every threshold lookup and delta-accumulation iteration.
]]

local Memory = require("../vm/memory")
local ElfImage = require("../vm/elf_image")

type LinearMemory = Memory.LinearMemory

local SkyWingedLight = {}

SkyWingedLight.RODATA_THRESHOLDS_RVA = 0x005AD1F0
SkyWingedLight.PLAYER_OWNED_WINGED_LIGHT_OFF = 0x16DA4 -- uint16_t
SkyWingedLight.PLAYER_CAP_LIMIT_B_OFF = 0x16DA6 -- uint16_t
SkyWingedLight.PLAYER_CAP_LIMIT_A_OFF = 0x16DA8 -- uint16_t
SkyWingedLight.PLAYER_CAP_OVERRIDE_FLAG_OFF = 0x16DAA -- uint8_t

-- Exact 15 uint32_t words from `bin/libBootloader.so` `.rodata` `0x005AD1F0..0x005AD22C`
SkyWingedLight.WING_THRESHOLDS_U32 = table.freeze({
	1,
	2,
	5,
	10,
	20,
	35,
	55,
	75,
	100,
	120,
	150,
	200,
	250,
	300,
	400,
})

function SkyWingedLight.mountRodataThresholds(mem: LinearMemory, tableAddr: number): number
	return ElfImage.mountU32Words(mem, tableAddr, SkyWingedLight.WING_THRESHOLDS_U32)
end

-- FDE 1: `0x011882CC..0x01188310` (`68` B, `17` insns, FDE `0x00808FD4`)
-- Direct Winged Light threshold lookup from `.rodata` `0x005AD1F0` (`15 x uint32_t`).
function SkyWingedLight.lookupWingThreshold_011882CC(mem: LinearMemory, tableAddr: number, wingLevelI32: number): number
	local w0: number = bit32.band(wingLevelI32, 0xFFFFFFFF)
	-- `cmp w0, #1; csinc w8, w0, wzr, gt` (signed `w0 > 1`)
	local s0: number = if w0 >= 0x80000000 then (w0 - 0x100000000) else w0
	local w8: number = if s0 > 1 then w0 else 1
	-- `subs w8, w8, #1; b.eq #0x1188304` -> returns `1`
	w8 = bit32.band(w8 - 1, 0xFFFFFFFF)
	if w8 == 0 then
		return 1
	end
	-- `cmp w8, #0xe; mov w9, #0xe; csel w8, w8, w9, lo` (unsigned `w8 < 14`)
	if w8 >= 14 then
		w8 = 14
	end
	return buffer.readu32(mem.buf, tableAddr + w8 * 4)
end

-- FDE 2: `0x01188440..0x01188550` (`272` B, `68` insns, FDE `0x00809098`)
-- `Player::GetWingLevel(playerPtr)` reading `[player + 0x16DAA]` (u8 cap override),
-- `min_u16([player + 0x16DA8], [player + 0x16DA6])` or `[player + 0x16DA4]` (owned Winged Light),
-- and executing the exact 2x-unrolled threshold-delta accumulation loop over `.rodata` `0x005AD1F0`.
function SkyWingedLight.getPlayerWingLevel_01188440(mem: LinearMemory, tableAddr: number, playerPtr: number): number
	local buf: buffer = mem.buf
	local overrideFlag: number = buffer.readu8(buf, playerPtr + 0x16DAA)
	local w8: number
	if overrideFlag ~= 0 then
		local capA: number = buffer.readu16(buf, playerPtr + 0x16DA8)
		local capB: number = buffer.readu16(buf, playerPtr + 0x16DA6)
		w8 = if capA < capB then capA else capB
	else
		w8 = buffer.readu16(buf, playerPtr + 0x16DA4)
	end

	local w14: number = 0
	while true do
		-- `0x01188490`: `ands w0, w14, #0xffff`; `add w11, w0, #1`
		local w0: number = bit32.band(w14, 0xFFFF)
		local w11: number = bit32.band(w0 + 1, 0xFFFFFFFF)
		local w13: number

		if w0 == 0 then
			-- `0x01188480`: `mov w13, #1`
			w13 = 1
		else
			local w12: number = w0
			local runEpilogue: boolean = true
			if w0 == 1 then
				w13 = 1
			else
				-- `0x011884AC..0x01188518`: 2x-unrolled threshold-delta loop
				local w17: number = 0
				w13 = 0
				local w16: number = bit32.band(w14, 0xFFFE)
				local w14Even: number = bit32.band(w0, 0xFFFE)
				w12 = bit32.bor(w0, 1)
				local w15: number = 1

				repeat
					local w1: number = bit32.band(w17 + 1, 0xFFFFFFFF)
					local w2: number = bit32.band(w17 + 2, 0xFFFFFFFF)
					-- `cmp w1, #0xe; csinc w17, w9, w17, hs` -> `min(w17 + 1, 14)`
					local idx1: number = if w1 >= 14 then 14 else w1
					-- `cmp w2, #0xe; csel w1, w2, w9, lo` -> `min(w17 + 2, 14)`
					local idx2: number = if w2 < 14 then w2 else 14

					local t1: number = buffer.readu32(buf, tableAddr + idx1 * 4)
					local t1Prev: number = buffer.readu32(buf, tableAddr + (idx1 - 1) * 4)
					local t2: number = buffer.readu32(buf, tableAddr + idx2 * 4)
					local t2Prev: number = buffer.readu32(buf, tableAddr + (idx2 - 1) * 4)

					local d1: number = bit32.band(t1 - t1Prev, 0xFFFFFFFF)
					local d2: number = bit32.band(t2 - t2Prev, 0xFFFFFFFF)
					w15 = bit32.band(d1 + w15, 0xFFFFFFFF)
					w13 = bit32.band(d2 + w13, 0xFFFFFFFF)
					w17 = w2
				until w16 == w2

				w13 = bit32.band(w13 + w15, 0xFFFFFFFF)
				if w14Even == w0 then
					runEpilogue = false
				end
			end

			if runEpilogue then
				-- `0x0118851C..0x01188540`: odd-level epilogue
				repeat
					local idx: number = if w12 < 14 then w12 else 14
					w12 = bit32.band(w12 + 1, 0xFFFFFFFF)
					local tCur: number = buffer.readu32(buf, tableAddr + idx * 4)
					local tPrev: number = buffer.readu32(buf, tableAddr + (idx - 1) * 4)
					local d: number = bit32.band(tCur - tPrev, 0xFFFFFFFF)
					w13 = bit32.band(d + w13, 0xFFFFFFFF)
				until w11 == w12
			end
		end

		-- `0x01188484`: `cmp w13, w8; mov w14, w11; b.hi #0x1188548` (unsigned `w13 > w8`)
		w14 = w11
		if w13 > w8 then
			return w0
		end
	end
end

-- FDE 3: `0x01188EF4..0x01188FE8` (`244` B, `61` insns, FDE `0x008094D8`)
-- `GetWingedLightRequiredForLevel(int32_t wingLevel)` with exact signed negative guard (`-> 0`),
-- zero guard (`-> 1`), 2x-unrolled threshold-delta loop, odd epilogue, and exact `u32` wraparound.
function SkyWingedLight.getWingedLightRequiredForLevel_01188EF4(
	mem: LinearMemory,
	tableAddr: number,
	wingLevelI32: number
): number
	local buf: buffer = mem.buf
	local w0: number = bit32.band(wingLevelI32, 0xFFFFFFFF)
	-- `0x01188EFC: tbnz w0, #0x1f, #0x1188FC8` -> negative signed int32 returns `0`
	if bit32.btest(w0, 0x80000000) then
		return 0
	end
	-- `0x01188F00: cbz w0, #0x1188FD8` -> level `0` returns `1`
	if w0 == 0 then
		return 1
	end

	local w8: number = w0
	local w10: number = w0
	local runEpilogue: boolean = true

	if w0 ~= 1 then
		-- `0x01188F1C..0x01188F88`: 2x-unrolled threshold-delta loop
		local w14: number = 0
		w8 = 0
		local w11: number = bit32.band(w0, 0x7FFFFFFE)
		w10 = bit32.bor(w0, 1)
		local w12: number = 1

		repeat
			local w15: number = bit32.band(w14 + 1, 0xFFFFFFFF)
			local w16: number = bit32.band(w14 + 2, 0xFFFFFFFF)
			local idx1: number = if w15 >= 14 then 14 else w15
			local idx2: number = if w16 < 14 then w16 else 14

			local t1: number = buffer.readu32(buf, tableAddr + idx1 * 4)
			local t1Prev: number = buffer.readu32(buf, tableAddr + (idx1 - 1) * 4)
			local t2: number = buffer.readu32(buf, tableAddr + idx2 * 4)
			local t2Prev: number = buffer.readu32(buf, tableAddr + (idx2 - 1) * 4)

			local d1: number = bit32.band(t1 - t1Prev, 0xFFFFFFFF)
			local d2: number = bit32.band(t2 - t2Prev, 0xFFFFFFFF)
			w12 = bit32.band(d1 + w12, 0xFFFFFFFF)
			w8 = bit32.band(d2 + w8, 0xFFFFFFFF)
			w14 = w16
		until w11 == w16

		w8 = bit32.band(w8 + w12, 0xFFFFFFFF)
		if w11 == w0 then
			runEpilogue = false
		end
	end

	if runEpilogue then
		-- `0x01188F8C..0x01188FB8`: odd-level epilogue
		local w11: number = bit32.band(w0 + 1, 0xFFFFFFFF)
		repeat
			local idx: number = if w10 < 14 then w10 else 14
			w10 = bit32.band(w10 + 1, 0xFFFFFFFF)
			local tCur: number = buffer.readu32(buf, tableAddr + idx * 4)
			local tPrev: number = buffer.readu32(buf, tableAddr + (idx - 1) * 4)
			local d: number = bit32.band(tCur - tPrev, 0xFFFFFFFF)
			w8 = bit32.band(d + w8, 0xFFFFFFFF)
		until w11 == w10
	end

	return w8
end

return SkyWingedLight
