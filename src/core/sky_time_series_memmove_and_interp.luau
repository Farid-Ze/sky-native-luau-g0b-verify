--!strict
--!native
--!optimize 2

--[[
	src/core/sky_time_series_memmove_and_interp.luau
	Session-13 Clean-Room Deterministic Reconstruction of Sky 0.35.2 First-Party
	Stateful Producer->Consumer `CatmullRomInterpolateTimeSeries` C++ Class Method Pair:
	  Slice #19 (`SLICE_19_SKY_TIME_SERIES_MEMMOVE_AND_INTERP`,
	             domain: `TIME_SERIES_HISTORY_MEMMOVE_AND_LERP`)

	Source Binary: `bin/libBootloader.so` (ELF64 AArch64, Android API 26 / NDK r28c, Clang 19.0.1)
	Combined 2-FDE Module (468 B, 117 insns, `memmove@plt` `0x02C4AF50` + mounted `.rodata` `0x0059CAA8` 8 B):
	  1. `mergeTimeSeriesHistory_01858394` (`0x01858394..0x018584B8`, 292 B, 73 insns, FDE `0x009638B4`)
	     .text SHA-256: `F662652B329DD3EBF8DF6617FF424559A0BDAF1A2330E871734288B21EB7701D`
	     Calls overlapping forward-shift `memmove@plt` (`+0x60 -> +0x70`, `0x1F0` B [480 B overlap]
	     and `+0x260 -> +0x268`, `0xF8` B [240 B overlap]), updates `count = min(count + 1, 32)`,
	     sets `dirtyFlag = 1` at `+0x364`, and updates `maxDrift` at `+0x50` via NEON 3D norm.
	  2. `sampleTimeSeriesLerp_018590A4`   (`0x018590A4..0x01859154`, 176 B, 44 insns, FDE `0x00963B08`)
	     .text SHA-256: `90721B239F06E5AF7ECAEAF4B556F0ED2E4E1C59E6B64832BFA627EC9E0A15EA`
	     Consumes the exact same `SkyTimeSeries` (`0x368` B) struct via `FCMP D + B.LS`,
	     `FSUB D`, `FDIV D`, `FMAXNM D`, `FMINNM D`, `FCVT S, D`, and NEON `FSUB V.4S` + `FMLA V.4S, V.S[0]`.

	Mounted `.rodata` `0x0059CAA8..0x0059CAB0` (8 B):
	  `double 0.001` = `0x3F50624DD2F1A9FC` (SHA-256 `CB529EDDCE2EF8826D77D57B8ACB0F1B648ED6A4B1B5358696939AAB6EE2B17C`).

	Classification: [EKSAK 1:1] (exact overlapping `LibcPure.memmove` with 1:1 call-count parity,
	exact ARMv8 `Float754` F64 & `Neon128` FMA semantics).
]]

local Memory = require("../vm/memory")
local Int64 = require("../vm/int64")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")
local ElfImage = require("../vm/elf_image")
local LibcPure = require("../vm/libc_pure")

export type LinearMemory = Memory.LinearMemory
export type Q128 = Neon128.Q128

export type HleCounts = {
	memmove: number,
}

export type RodataLayout = {
	baseAddr: number,
	minDeltaTimeAddr: number,
	totalMountedBytes: number,
}

local ONE_LO: number = 0x00000000
local ONE_HI: number = 0x3FF00000

local SkyTimeSeries = {}
SkyTimeSeries.RODATA_TOTAL_BYTES = 8

function SkyTimeSeries.createHleCounts(): HleCounts
	return {
		memmove = 0,
	}
end

-- Mounts exact 8-byte `.rodata` `double 0.001` (`0x0059CAA8..0x0059CAB0`, `0x3F50624DD2F1A9FC`)
function SkyTimeSeries.mountRodata(mem: LinearMemory, baseAddr: number): RodataLayout
	local written: number = ElfImage.mountU32Words(mem, baseAddr, { 0xD2F1A9FC, 0x3F50624D })
	return {
		baseAddr = baseAddr,
		minDeltaTimeAddr = baseAddr,
		totalMountedBytes = written,
	}
end

-- Deliberately broken forward byte-by-byte copy (corrupts overlapping `dst > src` shifts!)
local function naiveForwardMemcpy(buf: buffer, dst: number, src: number, n: number)
	for i = 0, n - 1 do
		buffer.writeu8(buf, dst + i, buffer.readu8(buf, src + i))
	end
end

local function mergeTimeSeriesHistoryImpl(
	mem: LinearMemory,
	rodata: RodataLayout,
	dstPtr: number,
	anchorPtr: number,
	srcPtr: number,
	counts: HleCounts?,
	useNaiveMemcpyControl: boolean
)
	local buf: buffer = mem.buf
	local srcCount: number = buffer.readu32(buf, srcPtr + 0x360)
	local lastIdx: number = (srcCount - 1) % Int64.TWO32
	if lastIdx >= 0x80000000 then
		return
	end

	local minDtLo: number, minDtHi: number = Memory.readu64(buf, rodata.minDeltaTimeAddr)
	local dstCount: number = buffer.readu32(buf, dstPtr + 0x360)

	for idx = lastIdx, 0, -1 do
		local tsLo: number, tsHi: number = Memory.readu64(buf, srcPtr + 0x260 + idx * 8)
		buffer.writeu8(buf, dstPtr + 0x364, 1)

		local accept: boolean = dstCount == 0
		if not accept then
			local headTsLo: number, headTsHi: number = Memory.readu64(buf, dstPtr + 0x260)
			if not Float754.aarch64FcmpGeF64(headTsLo, headTsHi, tsLo, tsHi) then
				local dtLo: number, dtHi: number = Float754.subF64Bits(tsLo, tsHi, headTsLo, headTsHi)
				if Float754.aarch64FcmpPlF64(dtLo, dtHi, minDtLo, minDtHi) then
					accept = true
				end
			end
		end

		if accept then
			if useNaiveMemcpyControl then
				naiveForwardMemcpy(buf, dstPtr + 0x70, dstPtr + 0x60, 0x1F0)
				naiveForwardMemcpy(buf, dstPtr + 0x268, dstPtr + 0x260, 0xF8)
			else
				LibcPure.memmove(mem, dstPtr + 0x70, dstPtr + 0x60, 0x1F0)
				LibcPure.memmove(mem, dstPtr + 0x268, dstPtr + 0x260, 0xF8)
				if counts ~= nil then
					counts.memmove += 2
				end
			end

			local incCount: number = (dstCount + 1) % Int64.TWO32
			dstCount = if incCount >= 0x20 then 0x20 else incCount
			buffer.writeu32(buf, dstPtr + 0x360, dstCount)

			local srcPos: Q128 = Neon128.loadQ128(mem, srcPtr + 0x60 + idx * 16)
			Memory.writeu64(buf, dstPtr + 0x260, tsLo, tsHi)
			Neon128.storeQ128(mem, dstPtr + 0x60, srcPos)

			local anchorPos: Q128 = Neon128.loadQ128(mem, anchorPtr + 0x40)
			local diffQ: Q128 = Neon128.fsub4s(srcPos, anchorPos)
			local sqQ: Q128 = Neon128.fmul4s(diffQ, diffQ)
			local xySum: number = Neon128.faddpS_2s(sqQ)
			local xyzSum: number = Float754.addF32Bits(xySum, sqQ.s2)
			local oldMax: number = buffer.readu32(buf, dstPtr + 0x50)
			local dist: number = Float754.sqrtF32Bits(xyzSum)
			local newMax: number = Float754.aarch64FmaxnmF32Bits(oldMax, dist)
			buffer.writeu32(buf, dstPtr + 0x50, newMax)
		end
	end
end

-- Exact `[EKSAK 1:1]` reconstruction of `mergeTimeSeriesHistory_01858394` (`0x01858394..0x018584B8`)
function SkyTimeSeries.mergeTimeSeriesHistory_01858394(
	mem: LinearMemory,
	rodata: RodataLayout,
	dstPtr: number,
	anchorPtr: number,
	srcPtr: number,
	counts: HleCounts?
)
	mergeTimeSeriesHistoryImpl(mem, rodata, dstPtr, anchorPtr, srcPtr, counts, false)
end

-- Negative control: naive forward memcpy instead of overlapping `memmove` (corrupts `dst > src` history!)
function SkyTimeSeries.mergeTimeSeriesHistory_naiveForwardMemcpyControl(
	mem: LinearMemory,
	rodata: RodataLayout,
	dstPtr: number,
	anchorPtr: number,
	srcPtr: number
)
	mergeTimeSeriesHistoryImpl(mem, rodata, dstPtr, anchorPtr, srcPtr, nil, true)
end

local function sampleTimeSeriesLerpImpl(
	mem: LinearMemory,
	seriesPtr: number,
	delayLo: number,
	delayHi: number,
	useUnfusedControl: boolean
): Q128
	local buf: buffer = mem.buf
	local count: number = buffer.readu32(buf, seriesPtr + 0x360)
	local w9: number = (count - 1) % Int64.TWO32
	if w9 == 0 then
		return Neon128.loadQ128(mem, seriesPtr + 0x60)
	end

	local refLo: number, refHi: number = Memory.readu64(buf, seriesPtr + 0x58)
	local qLo: number, qHi: number = Float754.subF64Bits(refLo, refHi, delayLo, delayHi)
	if w9 < 2 then
		w9 = 1
	else
		local limit: number = w9 - 1
		for idx = 0, limit - 1 do
			local tLo: number, tHi: number = Memory.readu64(buf, seriesPtr + 0x268 + idx * 8)
			if Float754.aarch64FcmpLsF64(tLo, tHi, qLo, qHi) then
				w9 = idx + 1
				break
			end
		end
	end

	local w11: number = (w9 - 1) % Int64.TWO32
	local tLoL: number, tLoH: number = Memory.readu64(buf, seriesPtr + 0x260 + w9 * 8)
	local tHiL: number, tHiH: number = Memory.readu64(buf, seriesPtr + 0x260 + w11 * 8)
	local numLo: number, numHi: number = Float754.subF64Bits(qLo, qHi, tLoL, tLoH)
	local denLo: number, denHi: number = Float754.subF64Bits(tHiL, tHiH, tLoL, tLoH)
	local pHi: Q128 = Neon128.loadQ128(mem, seriesPtr + 0x60 + w11 * 16)
	local ratLo: number, ratHi: number = Float754.divF64Bits(numLo, numHi, denLo, denHi)
	ratLo, ratHi = Float754.aarch64FmaxnmF64Bits(ratLo, ratHi, 0, 0)
	ratLo, ratHi = Float754.aarch64FminnmF64Bits(ratLo, ratHi, ONE_LO, ONE_HI)

	local pLo: Q128 = Neon128.loadQ128(mem, seriesPtr + 0x60 + w9 * 16)
	local delta: Q128 = Neon128.fsub4s(pHi, pLo)
	local alphaF32: number = Float754.fcvtF64ToF32Bits(ratLo, ratHi)
	local alphaQ: Q128 = Neon128.fromU32Lanes(alphaF32, 0, 0, 0)

	if useUnfusedControl then
		return Neon128.fadd4s(pLo, Neon128.fmul4s(delta, Neon128.dup4sLane(alphaQ, 0)))
	end
	return Neon128.fmla4sLane(pLo, delta, alphaQ, 0)
end

-- Exact `[EKSAK 1:1]` reconstruction of `sampleTimeSeriesLerp_018590A4` (`0x018590A4..0x01859154`)
function SkyTimeSeries.sampleTimeSeriesLerp_018590A4(
	mem: LinearMemory,
	seriesPtr: number,
	delayLo: number,
	delayHi: number
): Q128
	return sampleTimeSeriesLerpImpl(mem, seriesPtr, delayLo, delayHi, false)
end

-- Negative control: replaces NEON `FMLA V.4S, V.S[0]` with unfused `FMUL + FADD`
function SkyTimeSeries.sampleTimeSeriesLerp_unfusedControl(
	mem: LinearMemory,
	seriesPtr: number,
	delayLo: number,
	delayHi: number
): Q128
	return sampleTimeSeriesLerpImpl(mem, seriesPtr, delayLo, delayHi, true)
end

return SkyTimeSeries
