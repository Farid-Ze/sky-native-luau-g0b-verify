--!strict
--!native
--!optimize 2

--[[
	src/core/sky_float64_clock_and_cooldown_math.luau
	Session-13 Clean-Room Deterministic Reconstruction of Sky 0.35.2 First-Party
	Double-Precision (`Float64` D-Register) Network Clock & Cooldown Module:
	  Slice #18 (`SLICE_18_SKY_FLOAT64_CLOCK_AND_COOLDOWN_MATH`,
	             domain: `NETWORK_CLOCK_WINDOW_AND_COOLDOWN_PROGRESS`)

	Source Binary: `bin/libBootloader.so` (ELF64 AArch64, Android API 26 / NDK r28c, Clang 19.0.1)
	Combined 2-FDE Module (372 B, 93 insns, 0 PLT, 0 BLR, 0 SVC):
	  1. `solveRemoteClockWindow_01A99194`  (`0x01A99194..0x01A99264`, 208 B, 52 insns, FDE `0x009D2FD0`)
	     .text SHA-256: `9E82E2FCAC5810D9EAEE785B7625BA775585C27D58E679FB6AEA014CFFCBC1CB`
	  2. `evalCooldownProgressF64_00EE390C` (`0x00EE390C..0x00EE39B0`, 164 B, 41 insns, FDE `0x0079CD8C`)
	     .text SHA-256: `1ECEAC0A03F07D64BBCAA46BE26067A62D9CC199B6C3C021574EA5E40B72E16E`

	Exercises ARMv8 `Float64` (`FADD D`, `FSUB D`, `FMUL D`, `FDIV D`, `FMAXNM D`, `FMINNM D`,
	`FCMP D` + `FCSEL D` (`gt`/`mi`) + `B.PL`, `SCVTF D, W`, `FCVT S, D`) and `UMULL X, W, W`
	+ `LSR #0x27` + `MSUB W` modulo-2000 circular ring indexing capped at 300 (`0x12C`) samples.

	Classification: [EKSAK 1:1] (bit-exact ARMv8 `Float754` F64 arithmetic, Default NaN `0x7FF80000_00000000`,
	and `Int64.umull32` modulo indexing; zero host FPU NaN-sign dependence).
]]

local Memory = require("../vm/memory")
local Int64 = require("../vm/int64")
local Float754 = require("../vm/float754")

export type LinearMemory = Memory.LinearMemory

local DBL_MAX_LO: number = 0xFFFFFFFF
local DBL_MAX_HI: number = 0x7FEFFFFF
local NEG_DBL_MAX_LO: number = 0xFFFFFFFF
local NEG_DBL_MAX_HI: number = 0xFFEFFFFF
local HALF_LO: number = 0x00000000
local HALF_HI: number = 0x3FE00000
local ONE_LO: number = 0x00000000
local ONE_HI: number = 0x3FF00000
local MOD2000_MAGIC: number = 0x10624DD3

local SkyClockCooldown = {}

-- Exact `[EKSAK 1:1]` reconstruction of `solveRemoteClockWindow_01A99194` (`0x01A99194..0x01A99264`)
function SkyClockCooldown.solveRemoteClockWindow_01A99194(mem: LinearMemory, objPtr: number)
	local buf: buffer = mem.buf
	local outPtr: number = objPtr + 0x1E7D20
	local count: number = buffer.readu32(buf, objPtr + 0x7D04)
	local d0Lo: number, d0Hi: number = DBL_MAX_LO, DBL_MAX_HI
	local d1Lo: number, d1Hi: number = NEG_DBL_MAX_LO, NEG_DBL_MAX_HI

	if count ~= 0 then
		local w9: number = buffer.readu32(buf, objPtr + 0x7D00)
		local w10: number = (Int64.TWO32 - count) % Int64.TWO32
		local w12: number = 0xFFFFFFFF
		local offsetBase: number = objPtr + 0x3E80

		while true do
			local pLo: number, pHi: number = Int64.umull32(w9, MOD2000_MAGIC)
			local qLo: number, _qHi: number = Int64.shr64(pLo, pHi, 39)
			local slot: number = Int64.msub32(qLo, 0x7D0, w9)
			local byteOff: number = slot * 8

			local rttLo: number, rttHi: number = Memory.readu64(buf, objPtr + byteOff)
			local offLo: number, offHi: number = Memory.readu64(buf, offsetBase + byteOff)
			local halfRttLo: number, halfRttHi: number = Float754.mulF64Bits(rttLo, rttHi, HALF_LO, HALF_HI)
			local lowLo: number, lowHi: number = Float754.subF64Bits(offLo, offHi, halfRttLo, halfRttHi)
			local highLo: number, highHi: number = Float754.addF64Bits(offLo, offHi, halfRttLo, halfRttHi)

			local gtCond: boolean = Float754.aarch64FcmpGtF64(d1Lo, d1Hi, lowLo, lowHi)
			d1Lo, d1Hi = Float754.aarch64FcselF64(gtCond, d1Lo, d1Hi, lowLo, lowHi)
			local miCond: boolean = Float754.aarch64FcmpMiF64(d0Lo, d0Hi, highLo, highHi)
			d0Lo, d0Hi = Float754.aarch64FcselF64(miCond, d0Lo, d0Hi, highLo, highHi)

			if (w12 + 0x12C) % Int64.TWO32 == 0 then
				break
			end
			local done: boolean = w10 == w12
			w12 = (w12 - 1) % Int64.TWO32
			w9 = (w9 + 1) % Int64.TWO32
			if done then
				break
			end
		end
	end

	local sumLo: number, sumHi: number = Float754.addF64Bits(d1Lo, d1Hi, d0Lo, d0Hi)
	local widthLo: number, widthHi: number = Float754.subF64Bits(d0Lo, d0Hi, d1Lo, d1Hi)
	local centerLo: number, centerHi: number = Float754.mulF64Bits(sumLo, sumHi, HALF_LO, HALF_HI)
	Memory.writeu64(buf, outPtr, widthLo, widthHi)
	Memory.writeu64(buf, outPtr + 8, centerLo, centerHi)
end

-- Negative control: naive Luau float64 `>` / `<` branches + host FPU (diverges on NaN FCSEL & x64 -Indefinite!)
function SkyClockCooldown.solveRemoteClockWindow_naiveLuauF64Control(mem: LinearMemory, objPtr: number)
	local buf: buffer = mem.buf
	local outPtr: number = objPtr + 0x1E7D20
	local count: number = buffer.readu32(buf, objPtr + 0x7D04)
	local d0: number = Float754.f64FromBits(DBL_MAX_LO, DBL_MAX_HI)
	local d1: number = Float754.f64FromBits(NEG_DBL_MAX_LO, NEG_DBL_MAX_HI)

	if count ~= 0 then
		local w9: number = buffer.readu32(buf, objPtr + 0x7D00)
		local n: number = if count > 300 then 300 else count
		for _ = 1, n do
			local slot: number = w9 % 2000
			local byteOff: number = slot * 8
			local rtt: number = buffer.readf64(buf, objPtr + byteOff)
			local offs: number = buffer.readf64(buf, objPtr + 0x3E80 + byteOff)
			local halfRtt: number = rtt * 0.5
			local low: number = offs - halfRtt
			local high: number = offs + halfRtt
			-- Deliberately uses naive Luau `>` / `<` (drops NaN instead of ARMv8 `FCMP + FCSEL GT/MI`!)
			if low > d1 then
				d1 = low
			end
			if high < d0 then
				d0 = high
			end
			w9 = (w9 + 1) % Int64.TWO32
		end
	end

	buffer.writef64(buf, outPtr, d0 - d1)
	buffer.writef64(buf, outPtr + 8, (d1 + d0) * 0.5)
end

-- Exact `[EKSAK 1:1]` reconstruction of `evalCooldownProgressF64_00EE390C` (`0x00EE390C..0x00EE39B0`)
function SkyClockCooldown.evalCooldownProgressF64_00EE390C(mem: LinearMemory, objPtr: number): number
	local buf: buffer = mem.buf
	local subPtr: number, _subHi: number = Memory.readu64(buf, objPtr + 0x190)
	local holderPtr: number, _hHi: number = Memory.readu64(buf, subPtr + 0x1B8)
	local offsetW: number = buffer.readu32(buf, subPtr + 0x178)
	local clockPtr: number, _cHi: number = Memory.readu64(buf, holderPtr + 0x1B0)

	local offLo: number, offHi: number = Float754.scvtfF64FromI32Bits(offsetW)
	local cnt: number = buffer.readu32(buf, objPtr + 0x88)
	local baseLo: number, baseHi: number = Memory.readu64(buf, clockPtr + 0xC0)
	local nowLo: number, nowHi: number = Float754.addF64Bits(baseLo, baseHi, offLo, offHi)

	local prevLo: number, prevHi: number = NEG_DBL_MAX_LO, NEG_DBL_MAX_HI
	if cnt ~= 0 then
		local cp0Lo: number, cp0Hi: number = Memory.readu64(buf, objPtr + 0x90)
		if not Float754.aarch64FcmpPlF64(cp0Lo, cp0Hi, nowLo, nowHi) then
			prevLo, prevHi = cp0Lo, cp0Hi
			if cnt ~= 1 then
				local ptr: number = objPtr + 0x98
				for _ = 1, cnt - 1 do
					local cpLo: number, cpHi: number = Memory.readu64(buf, ptr)
					if Float754.aarch64FcmpPlF64(cpLo, cpHi, nowLo, nowHi) then
						break
					end
					prevLo, prevHi = cpLo, cpHi
					ptr += 8
				end
			end
		end
	end

	local diffLo: number, diffHi: number = Float754.subF64Bits(nowLo, nowHi, prevLo, prevHi)
	local durLo: number, durHi: number = Memory.readu64(buf, objPtr + 0x80)
	local ratioLo: number, ratioHi: number = Float754.divF64Bits(diffLo, diffHi, durLo, durHi)
	ratioLo, ratioHi = Float754.aarch64FmaxnmF64Bits(ratioLo, ratioHi, 0, 0)
	ratioLo, ratioHi = Float754.aarch64FminnmF64Bits(ratioLo, ratioHi, ONE_LO, ONE_HI)
	return Float754.fcvtF64ToF32Bits(ratioLo, ratioHi)
end

-- Negative control: naive Luau `>=` scan & `<`/`>` clamp (diverges on `0/0`, NaN checkpoints, `-0.0`, & x64 `-NaN`!)
function SkyClockCooldown.evalCooldownProgressF64_naiveLuauF64Control(mem: LinearMemory, objPtr: number): number
	local buf: buffer = mem.buf
	local subPtr: number, _subHi: number = Memory.readu64(buf, objPtr + 0x190)
	local holderPtr: number, _hHi: number = Memory.readu64(buf, subPtr + 0x1B8)
	local offsetI32: number = buffer.readi32(buf, subPtr + 0x178)
	local clockPtr: number, _cHi: number = Memory.readu64(buf, holderPtr + 0x1B0)

	local cnt: number = buffer.readu32(buf, objPtr + 0x88)
	local now: number = buffer.readf64(buf, clockPtr + 0xC0) + offsetI32
	local prev: number = Float754.f64FromBits(NEG_DBL_MAX_LO, NEG_DBL_MAX_HI)
	if cnt ~= 0 then
		local cp0: number = buffer.readf64(buf, objPtr + 0x90)
		-- Naive `>=` is FALSE on NaN (whereas ARMv8 `FCMP + B.PL` is TRUE on NaN!)
		if not (cp0 >= now) then
			prev = cp0
			for i = 1, cnt - 1 do
				local cp: number = buffer.readf64(buf, objPtr + 0x90 + i * 8)
				if cp >= now then
					break
				end
				prev = cp
			end
		end
	end

	local ratio: number = (now - prev) / buffer.readf64(buf, objPtr + 0x80)
	-- Naive `<` / `>` clamp leaks NaN and fails to flip `-0.0` to `+0.0` (unlike `FMAXNM(x, +0.0)`!)
	if ratio < 0 then
		ratio = 0
	end
	if ratio > 1 then
		ratio = 1
	end
	local tmp: buffer = buffer.create(4)
	buffer.writef32(tmp, 0, ratio)
	return buffer.readu32(tmp, 0)
end

return SkyClockCooldown
