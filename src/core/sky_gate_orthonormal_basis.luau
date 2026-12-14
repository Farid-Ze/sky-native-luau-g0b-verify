--!strict
--!native
--!optimize 2

--[[
	src/core/sky_gate_orthonormal_basis.luau
	[EKSAK 1:1] Clean-room deterministic Luau reconstruction of Slice #10
	(`SLICE_10_SKY_GATE_ORTHONORMAL_BASIS`) from `bin/libBootloader.so`
	(Sky: Children of the Light 0.35.2, ELF64 AArch64, Android API 26 / Clang 19.0.1).

	Target First-Party Sky Gameplay Kernel (`LEVEL_PORTAL_WORLD_STATE`):
	  `buildGateOrthonormalBasis_01291298` (`0x01291298..0x012913BC`, 292 B, 73 insns,
	  FDE `0x00839F50`, 0 PLT, 0 BLR, 0 SVC, 2 NEON 3-same FMAs: `FMLS V.4S` + `FMLA V.4S`).
	  Mounts `.rodata` `vec4` reference axes (`0x005A4AB0` = `(0, 1, 0, 0)` and
	  `0x005A62A0` = `(-0.0, -0.0, -1.0, 0.0)`), executes gimbal-lock threshold guard
	  `0x3F7FBE77` (`0.999f`) via `FCMGT V.4S` + `DUP` + `BIT V.16B`, `FNEG V.4S`, and
	  dual NEON 3D cross products returning AAPCS64 HFA `(Q0=right, Q1=up, Q2=back)`.
]]

local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")
local ElfImage = require("../vm/elf_image")

type LinearMemory = Memory.LinearMemory
type Q128 = Neon128.Q128

export type Slice10RodataLayout = {
	upDefaultAddr: number, -- 0x005A4AB0: (0.0, 1.0, 0.0, 0.0)
	upFallbackAddr: number, -- 0x005A62A0: (-0.0, -0.0, -1.0, 0.0)
	totalMountedBytes: number,
}

local EPS_1E_5: number = 0x3727C5AC
local GIMBAL_THRESH: number = 0x3F7FBE77
local ZERO_F32: number = 0x00000000

-- Programmatically extracted from `bin/libBootloader.so` `.rodata`:
--   0x005A4AB0 SHA-256: 6855960EE428276148FC8745625C44BDE7AE835A9E2FA181CC917AF9BCAD0D6A
--   0x005A62A0 SHA-256: 4A4061856CF2B7FB791CC2645D479B39B3FAF5E62A26DFE5D5395DB654D62410
local RODATA_VEC4_WORDS_U32: { number } = {
	0x00000000, 0x3F800000, 0x00000000, 0x00000000, -- 0x005A4AB0
	0x80000000, 0x80000000, 0xBF800000, 0x00000000, -- 0x005A62A0
}

local SkySlice10 = {}

function SkySlice10.mountRodata(mem: LinearMemory, baseOff: number): Slice10RodataLayout
	local written: number = ElfImage.mountU32Words(mem, baseOff, RODATA_VEC4_WORDS_U32)
	return {
		upDefaultAddr = baseOff + 0,
		upFallbackAddr = baseOff + 16,
		totalMountedBytes = written,
	}
end

local function basisCore(
	mem: LinearMemory,
	rodata: Slice10RodataLayout,
	dirPtr: number,
	useFma: boolean
): (Q128, Q128, Q128)
	-- 0x012912A0..0x012912D0: load & conditionally normalize forward vector `v1`
	local v1: Q128 = Neon128.loadQ128(mem, dirPtr) -- ldr q1, [x0]
	local sq0: Q128 = Neon128.fmul4s(v1, v1) -- fmul v0.4s, v1.4s, v1.4s
	local s2: number = Neon128.faddpS_2s(sq0) -- faddp s2, v0.2s
	local len0: number = Float754.sqrtF32Bits(Float754.addF32Bits(s2, sq0.s2)) -- fadd + fsqrt
	if not Float754.aarch64FcmpLeF32(len0, EPS_1E_5) then
		local invDup: Q128 = Neon128.fromU32Lanes(len0, len0, len0, len0) -- dup v0.4s, v0.s[0]
		v1 = Neon128.fdiv4s(v1, invDup) -- fdiv v1.4s, v1.4s, v0.4s
	end

	-- 0x012912D4..0x01291320: gimbal-lock check `|dot(v1, upDefault)| > 0.999f` via FCMGT + DUP + BIT
	local v0: Q128 = Neon128.loadQ128(mem, rodata.upDefaultAddr) -- 0x005A4AB0
	local prodDot: Q128 = Neon128.fmul4s(v1, v0) -- fmul v2.4s, v1.4s, v0.4s
	local dotXY: number = Neon128.faddpS_2s(prodDot) -- faddp s3, v2.2s
	local dot: number = Float754.addF32Bits(dotXY, prodDot.s2) -- fadd s2, s3, s2
	local negDot: number = Float754.negF32Bits(dot) -- fneg s3, s2
	local absDot: number = Float754.aarch64FcselF32(Float754.aarch64FcmpMiF32(dot, ZERO_F32), negDot, dot) -- fcsel s2, s3, s2, mi
	-- Scalar `fcsel s2` and `fmov s3, w8` clear upper lanes `s1..s3` to 0 prior to `fcmgt v2.4s` + `dup v2.4s, v2.s[0]`
	local v2Cmp: Q128 = Neon128.fcmgt4s(
		Neon128.fromU32Lanes(absDot, 0, 0, 0),
		Neon128.fromU32Lanes(GIMBAL_THRESH, 0, 0, 0)
	)
	local mask: Q128 = Neon128.dup4sLane(v2Cmp, 0) -- dup v2.4s, v2.s[0]
	local v3Fallback: Q128 = Neon128.loadQ128(mem, rodata.upFallbackAddr) -- 0x005A62A0
	v0 = Neon128.bit16b(v0, v3Fallback, mask) -- bit v0.16b, v3.16b, v2.16b

	-- 0x01291324..0x0129133C: `v2 = -v1` (back axis), first 3D cross product `v5` via UZP1 + EXT #12 + FMUL + FMLS
	local v2: Q128 = Neon128.fneg4s(v1) -- fneg v2.4s, v1.4s
	local v3: Q128 = Neon128.uzp1_4s(v0, v0) -- uzp1 v3.4s, v0.4s, v0.4s
	local v4: Q128 = Neon128.uzp1_4s(v2, v2) -- uzp1 v4.4s, v2.4s, v2.4s
	v3 = Neon128.ext16b(v3, v0, 12) -- ext v3.16b, v3.16b, v0.16b, #0xc
	local v5: Q128 = Neon128.fmul4s(v3, v2) -- fmul v5.4s, v3.4s, v2.4s
	v3 = Neon128.ext16b(v4, v2, 12) -- ext v3.16b, v4.16b, v2.16b, #0xc (reused in 2nd cross product!)
	if useFma then
		v5 = Neon128.fmls4s(v5, v0, v3) -- 0x0129133C: fmls v5.4s, v0.4s, v3.4s
	else
		v5 = Neon128.fsub4s(v5, Neon128.fmul4s(v0, v3))
	end

	-- 0x01291340..0x0129136C: compute `right` axis (`v0`) norm `(z^2 + x^2) + y^2` & swizzle + normalize
	local sqRight: Q128 = Neon128.fmul4s(v5, v5)
	local s4Sum: number = Float754.addF32Bits(sqRight.s2, sqRight.s0) -- fadd s4, s4, s0
	local rightLen: number = Float754.sqrtF32Bits(Float754.addF32Bits(s4Sum, sqRight.s1)) -- fadd s0, s4, s0; fsqrt s4, s0
	v0 = Neon128.uzp1_4s(v5, v5)
	v0 = Neon128.ext16b(v0, v5, 12)
	if not Float754.aarch64FcmpLeF32(rightLen, EPS_1E_5) then
		local rDup: Q128 = Neon128.fromU32Lanes(rightLen, rightLen, rightLen, rightLen)
		v0 = Neon128.fdiv4s(v0, rDup) -- fdiv v0.4s, v0.4s, v4.4s
	end

	-- 0x01291370..0x012913B0: second 3D cross product `up` (`v1`) via UZP1 + EXT #12 + FMUL + FMLA + normalize
	v4 = Neon128.uzp1_4s(v0, v0)
	v4 = Neon128.ext16b(v4, v0, 12)
	v1 = Neon128.fmul4s(v1, v4) -- fmul v1.4s, v1.4s, v4.4s
	if useFma then
		v1 = Neon128.fmla4s(v1, v0, v3) -- 0x01291380: fmla v1.4s, v0.4s, v3.4s
	else
		v1 = Neon128.fadd4s(v1, Neon128.fmul4s(v0, v3))
	end

	local sqUp: Q128 = Neon128.fmul4s(v1, v1)
	local upSum: number = Float754.addF32Bits(sqUp.s2, sqUp.s0) -- fadd s4, s4, s3
	local upLen: number = Float754.sqrtF32Bits(Float754.addF32Bits(upSum, sqUp.s1)) -- fadd s3, s4, s3; fsqrt s3, s3
	v4 = Neon128.uzp1_4s(v1, v1)
	v1 = Neon128.ext16b(v4, v1, 12)
	if not Float754.aarch64FcmpLeF32(upLen, EPS_1E_5) then
		local uDup: Q128 = Neon128.fromU32Lanes(upLen, upLen, upLen, upLen)
		v1 = Neon128.fdiv4s(v1, uDup) -- fdiv v1.4s, v1.4s, v3.4s
	end

	return v0, v1, v2
end

function SkySlice10.buildGateOrthonormalBasis_01291298(
	mem: LinearMemory,
	rodata: Slice10RodataLayout,
	dirPtr: number
): (Q128, Q128, Q128)
	return basisCore(mem, rodata, dirPtr, true)
end

function SkySlice10.buildGateOrthonormalBasis_unfusedControl(
	mem: LinearMemory,
	rodata: Slice10RodataLayout,
	dirPtr: number
): (Q128, Q128, Q128)
	return basisCore(mem, rodata, dirPtr, false)
end

return SkySlice10
