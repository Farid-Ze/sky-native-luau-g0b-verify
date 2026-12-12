--!strict
--!native
--!optimize 2

--[[
	src/core/sky_audio_vca_and_constellation.luau
	[EKSAK 1:1] Clean-room deterministic Luau reconstruction of Slice #9
	(`SLICE_09_SKY_AUDIO_VCA_AND_CONSTELLATION`) from `bin/libBootloader.so`
	(Sky: Children of the Light 0.35.2, ELF64 AArch64, Android API 26 / Clang 19.0.1).

	Covers TWO untouched First-Party Sky Gameplay Domains (2 FDEs, 604 B, 151 insns, 0 PLT/BLR/SVC):
	  1. `evalVcaVolumeCurve_00DCC98C` (`0x00DCC98C..0x00DCCA88`, 252 B, 63 insns, FDE `0x007592F0`,
	     domain `AUDIO_EVENT_LOGIC_VS_FMOD_BOUNDARY`): pure `[EKSAK 1:1]` VCA linear/perceptual
	     volume curve remapper isolated from FMOD DSP `[TERBATAS]`. Exercises `FABD`, `FCMP/B.LE/B.PL`,
	     `FCSEL mi/gt`, `FDIV`, `FSQRT`, `3` scalar `FMADD`, and in-place `[x0]` writeback.
	  2. `evalConstellationMenuCurve_025CFB84` (`0x025CFB84..0x025CFCE4`, 352 B, 88 insns,
	     FDE `0x00BC54F4`, domain `SPIRIT_QUEST_EMOTE_SOCIAL`): `ConstellationMenu` transition
	     animation curve exercising `f64 -> f32` `FCVT S0, D0`, 5 mounted `.data`/`.bss` global
	     floats (`0x03000E78`, `0x03000E80`, `0x03000E84`, `0x03000E9C`, `0x034BCCF4`), `FABD`,
	     `FCSEL eq`, `FMAXNM`/`FMINNM`, `FDIV`, and `2` scalar `FMADD`.
]]

local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local ElfImage = require("../vm/elf_image")

type LinearMemory = Memory.LinearMemory

export type Slice09GlobalsLayout = {
	addr_03000E78: number, -- .data initial 0x3F272B02 (0.653f)
	addr_03000E80: number, -- .data initial 0x3FDE353F (1.736f)
	addr_03000E84: number, -- .data initial 0x3FC00000 (1.5f)
	addr_03000E9C: number, -- .data initial 0x3FA66666 (1.3f)
	addr_034BCCF4: number, -- .bss  initial 0x00000000 (0.0f)
}

local EPS_1E_5: number = 0x3727C5AC
local ZERO_F32: number = 0x00000000
local ONE_F32: number = 0x3F800000
local NEG_ONE_F32: number = 0xBF800000
local TWO_F32: number = 0x40000000

-- Initial on-disk ELF values for the 4 `.data` + 1 `.bss` globals referenced by `0x025CFB84`:
local ELF_INITIAL_GLOBALS_U32: { number } = {
	0x3F272B02, -- 0x03000E78 (.data)
	0x3FDE353F, -- 0x03000E80 (.data)
	0x3FC00000, -- 0x03000E84 (.data)
	0x3FA66666, -- 0x03000E9C (.data)
	0x00000000, -- 0x034BCCF4 (.bss)
}

local SkySlice09 = {}

function SkySlice09.mountInitialGlobals(mem: LinearMemory, baseOff: number): Slice09GlobalsLayout
	ElfImage.mountU32Words(mem, baseOff, ELF_INITIAL_GLOBALS_U32)
	return {
		addr_03000E78 = baseOff + 0,
		addr_03000E80 = baseOff + 4,
		addr_03000E84 = baseOff + 8,
		addr_03000E9C = baseOff + 12,
		addr_034BCCF4 = baseOff + 16,
	}
end

local function vcaCore(
	mem: LinearMemory,
	curvePtr: number,
	inputBits: number,
	useFma: boolean
): number
	local buf: buffer = mem.buf
	local isLinear: number = buffer.readu8(buf, curvePtr + 4) -- 0x00DCC994: ldrb w8, [x0, #4]
	local inMin: number = buffer.readu32(buf, curvePtr + 0x10) -- ldp s2, s3, [x0, #0x10]
	local inMax: number = buffer.readu32(buf, curvePtr + 0x14)

	local absSpan: number = Float754.abdF32Bits(inMax, inMin) -- fabd s1, s3, s2
	local s4: number = ONE_F32
	if not Float754.aarch64FcmpLeF32(absSpan, EPS_1E_5) then
		local denom: number = Float754.subF32Bits(inMax, inMin)
		local numer: number = Float754.subF32Bits(inputBits, inMin)
		s4 = Float754.divF32Bits(numer, denom)
	end

	-- Clamp s4 into [0.0, 1.0] via exact ARMv8 `FCMP`/`FCSEL mi` then `FCMP`/`FCSEL gt`
	local s0: number = Float754.aarch64FcselF32(Float754.aarch64FcmpMiF32(s4, ZERO_F32), ZERO_F32, s4)
	local outMin: number = buffer.readu32(buf, curvePtr + 0x08) -- ldp s2, s3, [x0, #8]
	local outMax: number = buffer.readu32(buf, curvePtr + 0x0C)
	s0 = Float754.aarch64FcselF32(Float754.aarch64FcmpGtF32(s0, ONE_F32), ONE_F32, s0)

	if isLinear ~= 0 then
		-- 0x00DCC9DC..0x00DCC9EC: linear path (`fmadd s0, s0, s3, s2`)
		local outSpan: number = Float754.subF32Bits(outMax, outMin)
		local res: number
		if useFma then
			res = Float754.aarch64FmaddF32(s0, outSpan, outMin)
		else
			res = Float754.addF32Bits(Float754.mulF32Bits(s0, outSpan), outMin)
		end
		buffer.writeu32(buf, curvePtr, res)
		return res
	end

	-- 0x00DCCA3C..0x00DCCA84: perceptual curve path (`cbz w8, #0xdcc9f8`)
	local shaped: number = s0
	if not Float754.aarch64FcmpPlF32(s0, ONE_F32) and not Float754.aarch64FcmpLeF32(s0, ZERO_F32) then
		if Float754.aarch64FcmpPlF32(outMin, outMax) then
			shaped = Float754.sqrtF32Bits(s0) -- 0x00DCCA70: fsqrt s0, s0
		else
			shaped = Float754.mulF32Bits(s0, s0) -- 0x00DCCA58: fmul s0, s0, s0
		end
	end
	local outSpan: number = Float754.subF32Bits(outMax, outMin)
	local res: number
	if useFma then
		-- 0x00DCCA60 & 0x00DCCA78: `fmadd s0, s2, s0, s1` (rn=outSpan, rm=shaped, ra=outMin)
		res = Float754.aarch64FmaddF32(outSpan, shaped, outMin)
	else
		res = Float754.addF32Bits(Float754.mulF32Bits(outSpan, shaped), outMin)
	end
	buffer.writeu32(buf, curvePtr, res)
	return res
end

function SkySlice09.evalVcaVolumeCurve_00DCC98C(mem: LinearMemory, curvePtr: number, inputBits: number): number
	return vcaCore(mem, curvePtr, inputBits, true)
end

function SkySlice09.evalVcaVolumeCurve_unfusedControl(mem: LinearMemory, curvePtr: number, inputBits: number): number
	return vcaCore(mem, curvePtr, inputBits, false)
end

local function constellationCore(
	mem: LinearMemory,
	globals: Slice09GlobalsLayout,
	menuPtr: number,
	clockCtxPtr: number,
	flagW2: number,
	useFma: boolean
): number
	local buf: buffer = mem.buf
	local timeSrcLo: number, timeSrcHi: number = Memory.readu64(buf, clockCtxPtr + 0x1B0)
	if timeSrcHi ~= 0 then
		error("Non-zero upper 32 bits in ConstellationClockCtx timeSourcePtr")
	end
	local s1Start: number = buffer.readu32(buf, menuPtr + 0x104) -- ldr s1, [x0, #0x104]
	local w9: number = buffer.readu32(buf, menuPtr + 0x108) -- ldr w9, [x0, #0x108]
	local d0Lo: number, d0Hi: number = Memory.readu64(buf, timeSrcLo + 0xD8) -- ldr d0, [x8, #0xd8]
	local w8: number = buffer.readu32(buf, menuPtr + 0x54) -- ldr w8, [x0, #0x54]

	local s0: number = Float754.fcvtF64ToF32Bits(d0Lo, d0Hi) -- 0x025CFBA4: fcvt s0, d0
	s0 = Float754.subF32Bits(s0, s1Start) -- 0x025CFBA8: fsub s0, s0, s1

	-- Determine denominator `s1Denom` and optional `s1 == -1.0f` reset
	local s1Denom: number
	if w9 == 1 and w8 == 1 then
		-- 0x025CFBB8..0x025CFBCC
		s1Denom = buffer.readu32(buf, globals.addr_03000E84)
		s0 = Float754.aarch64FcselF32(Float754.aarch64FcmpEqF32(s1Start, NEG_ONE_F32), ZERO_F32, s0)
	elseif w9 == 1 then
		-- 0x025CFC80..0x025CFCA8 (`w9 == 1` and `w8 ~= 1`)
		s1Denom = buffer.readu32(buf, globals.addr_03000E80)
	elseif w9 == 3 then
		-- 0x025CFCB4..0x025CFCBC
		s1Denom = buffer.readu32(buf, globals.addr_03000E9C)
	else
		-- 0x025CFCDC..0x025CFCE0
		s1Denom = buffer.readu32(buf, menuPtr + 0x138)
	end

	-- Shared normalization & clamp to [0.0, 1.0] via ARMv8 FDIV -> FMAXNM -> FMINNM
	s0 = Float754.divF32Bits(s0, s1Denom)
	s0 = Float754.aarch64FmaxnmF32Bits(s0, ZERO_F32)
	s0 = Float754.aarch64FminnmF32Bits(s0, ONE_F32)

	-- 0x025CFBE4 / 0x025CFC9C: `tbz w2, #0, #0x25cfca4`
	if bit32.band(flagW2, 1) == 0 then
		return s0
	end

	-- 0x025CFBE8..0x025CFBF8 & 0x025CFCA0
	if w9 == 1 then
		if w8 ~= 0 then
			return s0
		end
	elseif w9 ~= 3 and w8 ~= 0 then
		-- 0x025CFBFC..0x025CFC74: blended quadratic/cubic S-curve using `[0x03000E78]` and `[0x034BCCF4]`
		local gEnd: number = buffer.readu32(buf, globals.addr_03000E78) -- s5
		local gStart: number = buffer.readu32(buf, globals.addr_034BCCF4) -- s4
		local s2: number = Float754.addF32Bits(s0, NEG_ONE_F32) -- s0 - 1
		local absSpan: number = Float754.abdF32Bits(gEnd, gStart) -- fabd s6, s5, s4
		local s1: number = Float754.mulF32Bits(s0, s0) -- s0^2
		local s3: number = Float754.mulF32Bits(s2, s2) -- (s0 - 1)^2
		s2 = Float754.mulF32Bits(s3, s2) -- (s0 - 1)^3

		local blendT: number = ONE_F32
		if not Float754.aarch64FcmpLeF32(absSpan, EPS_1E_5) then
			local denom: number = Float754.subF32Bits(gEnd, gStart)
			local numer: number = Float754.subF32Bits(s0, gStart)
			blendT = Float754.divF32Bits(numer, denom)
		end

		local tClamped: number = Float754.aarch64FmaxnmF32Bits(blendT, ZERO_F32)
		tClamped = Float754.aarch64FminnmF32Bits(tClamped, ONE_F32)
		local oneMinusSq: number = Float754.subF32Bits(ONE_F32, s1) -- s3 = 1 - s0^2
		local twoMinusT: number = Float754.subF32Bits(TWO_F32, tClamped) -- s4 = 2 - t
		local delta: number = Float754.addF32Bits(oneMinusSq, s2) -- s2 = (1 - s0^2) + (s0 - 1)^3
		local weight: number = Float754.mulF32Bits(tClamped, twoMinusT) -- s0 = t * (2 - t)
		if useFma then
			return Float754.aarch64FmaddF32(weight, delta, s1) -- 0x025CFC6C: fmadd s0, s0, s2, s1
		else
			return Float754.addF32Bits(Float754.mulF32Bits(weight, delta), s1)
		end
	end

	-- 0x025CFCC0..0x025CFCD8: cubic ease-out `1.0 + (s0 - 1)^3`
	local shifted: number = Float754.addF32Bits(s0, NEG_ONE_F32)
	local sq: number = Float754.mulF32Bits(shifted, shifted)
	if useFma then
		return Float754.aarch64FmaddF32(sq, shifted, ONE_F32) -- 0x025CFCD0: fmadd s0, s1, s0, s2
	else
		return Float754.addF32Bits(Float754.mulF32Bits(sq, shifted), ONE_F32)
	end
end

function SkySlice09.evalConstellationMenuCurve_025CFB84(
	mem: LinearMemory,
	globals: Slice09GlobalsLayout,
	menuPtr: number,
	clockCtxPtr: number,
	flagW2: number
): number
	return constellationCore(mem, globals, menuPtr, clockCtxPtr, flagW2, true)
end

function SkySlice09.evalConstellationMenuCurve_unfusedControl(
	mem: LinearMemory,
	globals: Slice09GlobalsLayout,
	menuPtr: number,
	clockCtxPtr: number,
	flagW2: number
): number
	return constellationCore(mem, globals, menuPtr, clockCtxPtr, flagW2, false)
end

return SkySlice09
