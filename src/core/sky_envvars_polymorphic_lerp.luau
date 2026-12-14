--!strict
--!native
--!optimize 2

--[[
	src/core/sky_envvars_polymorphic_lerp.luau
	Session-11 Clean-Room Deterministic Reconstruction of Sky 0.35.2 First-Party
	Environment / EnvVars / AmbienceSun 12-Type Polymorphic Reflection Interpolator:
	  Slice #14 (`SLICE_14_SKY_ENVVARS_POLYMORPHIC_LERP`, domain: `ENVIRONMENT_AMBIENCE_REFLECTION`)

	Source Binary: `bin/libBootloader.so` (ELF64 AArch64, Android API 26 / NDK r28c, Clang 19.0.1)
	Target FDE   : `envVarLerp_0170946C` (`0x0170946C..0x0170968C`, 544 B, 136 insns,
	               FDE `0x009259DC`, CIE `0x0072E160`, 0 PLT, 0 BLR, 0 SVC)
	.text SHA-256: `B68EDF430C573942CBB27DFF92F5CD5796E40FC24081D076F603BF45E183FF22`

	AAPCS64 Signature:
	  void envVarLerp_0170946C(
	      const SkyEnvVarFieldDesc* desc /* x0: { int32_t typeTag; uint32_t byteOffset; } */,
	      const void* envA               /* x1 */,
	      const void* envB               /* x2 */,
	      void* envOut                   /* x3 */,
	      float t                        /* s0 */
	  );

	Covers ALL 12 polymorphic reflection tags (`0=i8`, `1=u8`, `2=i16`, `3=u16`, `4=i32`, `5=u32`,
	`6=f32`, `7=f64`, `8=vec3` unaliased 12-byte `ST1 {v1.s}[2]` + `STR D1`, `9=vec4`,
	`10=clamped_color4` via `FMAXNM`/`FMINNM`, `11=bool` via `FCMP` + `CSEL LT` where NaN -> `envA`),
	plus out-of-range tags (`< 0` or `> 11` no-op leaving `envOut` strictly untouched).

	Classification: [EKSAK 1:1] (exact ARMv8 SCVTF/UCVTF, FCVTZS W vs X, FCVT D,S, FMUL D,
	FMADD D/S, FMLA.4S, FMAXNM/FMINNM sNaN vs qNaN, FCMP+CSEL LT; zero approximations).
]]

local Memory = require("../vm/memory")
local Int64 = require("../vm/int64")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")

export type LinearMemory = Memory.LinearMemory

local F32_ZERO: number = 0x00000000
local F32_HALF: number = 0x3F000000
local F32_ONE: number = 0x3F800000

local SkyEnvVarsLerp = {}

local function lerpF32Exact(aBits: number, bBits: number, tBits: number): number
	local diff: number = Float754.subF32Bits(bBits, aBits)
	return Float754.aarch64FmaddF32(diff, tBits, aBits)
end

local function lerpF32UnfusedControl(aBits: number, bBits: number, tBits: number): number
	local diff: number = Float754.subF32Bits(bBits, aBits)
	local prod: number = Float754.mulF32Bits(diff, tBits)
	return Float754.addF32Bits(aBits, prod)
end

local function lerpF64BranchExact(buf: buffer, addrA: number, addrB: number, addrOut: number, tU32: number)
	-- 0x01709618..0x0170963C:
	--   s1 = fsub(1.0f, s0); d0 = fcvt(s0); d1 = fcvt(s1);
	--   d1 = fmul(d2A, d1);  d0 = fmadd(d2B, d0, d1); str d0, [x3, x8]
	local aLo: number = buffer.readu32(buf, addrA)
	local aHi: number = buffer.readu32(buf, addrA + 4)
	local oneMinusT: number = Float754.subF32Bits(F32_ONE, tU32)
	local d0Lo: number, d0Hi: number = Float754.fcvtF32ToF64Bits(tU32)
	local d1Lo: number, d1Hi: number = Float754.fcvtF32ToF64Bits(oneMinusT)
	local pLo: number, pHi: number = Float754.mulF64Bits(aLo, aHi, d1Lo, d1Hi)
	local bLo: number = buffer.readu32(buf, addrB)
	local bHi: number = buffer.readu32(buf, addrB + 4)
	local rLo: number, rHi: number = Float754.aarch64FmaddF64(bLo, bHi, d0Lo, d0Hi, pLo, pHi)
	buffer.writeu32(buf, addrOut, rLo)
	buffer.writeu32(buf, addrOut + 4, rHi)
end

local function lerpF64BranchUnfusedControl(buf: buffer, addrA: number, addrB: number, addrOut: number, tU32: number)
	local aLo: number = buffer.readu32(buf, addrA)
	local aHi: number = buffer.readu32(buf, addrA + 4)
	local oneMinusT: number = Float754.subF32Bits(F32_ONE, tU32)
	local d0Lo: number, d0Hi: number = Float754.fcvtF32ToF64Bits(tU32)
	local d1Lo: number, d1Hi: number = Float754.fcvtF32ToF64Bits(oneMinusT)
	local pALo: number, pAHi: number = Float754.mulF64Bits(aLo, aHi, d1Lo, d1Hi)
	local bLo: number = buffer.readu32(buf, addrB)
	local bHi: number = buffer.readu32(buf, addrB + 4)
	local pBLo: number, pBHi: number = Float754.mulF64Bits(bLo, bHi, d0Lo, d0Hi)
	-- Exact binary64 addition `1.0 * pB + pA` (separate rounding from `b * t`!)
	local rLo: number, rHi: number = Float754.fmaF64Bits(0x00000000, 0x3FF00000, pBLo, pBHi, pALo, pAHi)
	buffer.writeu32(buf, addrOut, rLo)
	buffer.writeu32(buf, addrOut + 4, rHi)
end

local function lerpVec4Exact(
	mem: LinearMemory,
	addrA: number,
	addrB: number,
	tU32: number,
	clampT: boolean
): Neon128.Q128
	local qA: Neon128.Q128 = Neon128.loadQ128(mem, addrA)
	local qB: Neon128.Q128 = Neon128.loadQ128(mem, addrB)
	local tEff: number = tU32
	if clampT then
		-- 0x01709670..0x01709678: fmaxnm s0, s0, +0.0f; fminnm s0, s0, +1.0f
		tEff = Float754.aarch64FmaxnmF32Bits(tEff, F32_ZERO)
		tEff = Float754.aarch64FminnmF32Bits(tEff, F32_ONE)
	end
	local qDiff: Neon128.Q128 = Neon128.fsub4s(qB, qA)
	local qT: Neon128.Q128 = Neon128.fromU32Lanes(tEff, 0, 0, 0)
	return Neon128.fmla4sLane(qA, qDiff, qT, 0)
end

local function lerpVec4UnfusedControl(
	mem: LinearMemory,
	addrA: number,
	addrB: number,
	tU32: number,
	clampT: boolean
): Neon128.Q128
	local qA: Neon128.Q128 = Neon128.loadQ128(mem, addrA)
	local qB: Neon128.Q128 = Neon128.loadQ128(mem, addrB)
	local tEff: number = tU32
	if clampT then
		tEff = Float754.aarch64FmaxnmF32Bits(tEff, F32_ZERO)
		tEff = Float754.aarch64FminnmF32Bits(tEff, F32_ONE)
	end
	local qDiff: Neon128.Q128 = Neon128.fsub4s(qB, qA)
	local qT: Neon128.Q128 = Neon128.fromU32Lanes(tEff, 0, 0, 0)
	local qProd: Neon128.Q128 = Neon128.fmul4sLane(qDiff, qT, 0)
	return Neon128.fadd4s(qA, qProd)
end

-- Exact `[EKSAK 1:1]` reconstruction of `envVarLerp_0170946C` (`0x0170946C..0x0170968C`)
function SkyEnvVarsLerp.envVarLerp_0170946C(
	mem: LinearMemory,
	descPtr: number,
	envAPtr: number,
	envBPtr: number,
	envOutPtr: number,
	tBits: number
)
	local buf: buffer = mem.buf
	local typeTag: number = Int64.sext32(buffer.readu32(buf, descPtr))
	local byteOffset: number = buffer.readu32(buf, descPtr + 4)
	local addrA: number = envAPtr + byteOffset
	local addrB: number = envBPtr + byteOffset
	local addrOut: number = envOutPtr + byteOffset
	local tU32: number = bit32.band(tBits, 0xFFFFFFFF)

	if typeTag == 0 then
		-- i8: ldrsb -> scvtf s, w -> fsub -> fmadd -> fcvtzs w, s -> strb
		local s1: number = Float754.scvtfF32FromI32Bits(bit32.band(Int64.sext8(buffer.readu8(buf, addrA)), 0xFFFFFFFF))
		local s2: number = Float754.scvtfF32FromI32Bits(bit32.band(Int64.sext8(buffer.readu8(buf, addrB)), 0xFFFFFFFF))
		local w9: number = Float754.fcvtzsI32FromF32Bits(lerpF32Exact(s1, s2, tU32))
		buffer.writeu8(buf, addrOut, bit32.band(w9, 0xFF))
	elseif typeTag == 1 then
		-- u8: ldr b -> ucvtf s, s -> fsub -> fmadd -> fcvtzs x, s -> strb w
		local s1: number = Float754.ucvtfF32FromU32Bits(buffer.readu8(buf, addrA))
		local s2: number = Float754.ucvtfF32FromU32Bits(buffer.readu8(buf, addrB))
		local xLo: number, _xHi: number = Float754.fcvtzsI64FromF32Bits(lerpF32Exact(s1, s2, tU32))
		buffer.writeu8(buf, addrOut, bit32.band(xLo, 0xFF))
	elseif typeTag == 2 then
		-- i16: ldrsh -> scvtf s, w -> fsub -> fmadd -> fcvtzs w, s -> strh
		local s1: number = Float754.scvtfF32FromI32Bits(bit32.band(Int64.sext16(buffer.readu16(buf, addrA)), 0xFFFFFFFF))
		local s2: number = Float754.scvtfF32FromI32Bits(bit32.band(Int64.sext16(buffer.readu16(buf, addrB)), 0xFFFFFFFF))
		local w9: number = Float754.fcvtzsI32FromF32Bits(lerpF32Exact(s1, s2, tU32))
		buffer.writeu16(buf, addrOut, bit32.band(w9, 0xFFFF))
	elseif typeTag == 3 then
		-- u16: ldr h -> ucvtf s, s -> fsub -> fmadd -> fcvtzs x, s -> strh w
		local s1: number = Float754.ucvtfF32FromU32Bits(buffer.readu16(buf, addrA))
		local s2: number = Float754.ucvtfF32FromU32Bits(buffer.readu16(buf, addrB))
		local xLo: number, _xHi: number = Float754.fcvtzsI64FromF32Bits(lerpF32Exact(s1, s2, tU32))
		buffer.writeu16(buf, addrOut, bit32.band(xLo, 0xFFFF))
	elseif typeTag == 4 then
		-- i32: ldr s -> scvtf s, s -> fsub -> fmadd -> fcvtzs w, s -> str w
		local s1: number = Float754.scvtfF32FromI32Bits(buffer.readu32(buf, addrA))
		local s2: number = Float754.scvtfF32FromI32Bits(buffer.readu32(buf, addrB))
		local w9: number = Float754.fcvtzsI32FromF32Bits(lerpF32Exact(s1, s2, tU32))
		buffer.writeu32(buf, addrOut, w9)
	elseif typeTag == 5 then
		-- u32: ldr s -> ucvtf s, s -> fsub -> fmadd -> fcvtzs x, s -> str w
		local s1: number = Float754.ucvtfF32FromU32Bits(buffer.readu32(buf, addrA))
		local s2: number = Float754.ucvtfF32FromU32Bits(buffer.readu32(buf, addrB))
		local xLo: number, _xHi: number = Float754.fcvtzsI64FromF32Bits(lerpF32Exact(s1, s2, tU32))
		buffer.writeu32(buf, addrOut, xLo)
	elseif typeTag == 6 then
		-- f32: ldr s -> fsub -> fmadd -> str s
		local s1: number = buffer.readu32(buf, addrA)
		local s2: number = buffer.readu32(buf, addrB)
		buffer.writeu32(buf, addrOut, lerpF32Exact(s1, s2, tU32))
	elseif typeTag == 7 then
		lerpF64BranchExact(buf, addrA, addrB, addrOut, tU32)
	elseif typeTag == 8 then
		-- vec3: unaliased 12-byte write (`st1 {v1.s}[2], [x9]` + `str d1, [x8]`), leaves [+12..+15] untouched!
		local qRes: Neon128.Q128 = lerpVec4Exact(mem, addrA, addrB, tU32, false)
		buffer.writeu32(buf, addrOut + 8, qRes.s2)
		buffer.writeu32(buf, addrOut, qRes.s0)
		buffer.writeu32(buf, addrOut + 4, qRes.s1)
	elseif typeTag == 9 then
		Neon128.storeQ128(mem, addrOut, lerpVec4Exact(mem, addrA, addrB, tU32, false))
	elseif typeTag == 10 then
		Neon128.storeQ128(mem, addrOut, lerpVec4Exact(mem, addrA, addrB, tU32, true))
	elseif typeTag == 11 then
		-- bool: fcmp s0, #0.5; csel x9, x10, x9, lt (`LT` is `N ~= V`, TRUE when t < 0.5 OR t is NaN!)
		local srcAddr: number = if Float754.aarch64FcmpLtF32(tU32, F32_HALF) then addrA else addrB
		buffer.writeu8(buf, addrOut, buffer.readu8(buf, srcAddr))
	end
end

-- Negative control: unfused f32/f64 lerp + naive 32-bit `FCVTZS W, S` on unsigned branches (tags 1, 3, 5)
function SkyEnvVarsLerp.envVarLerp_unfusedNaiveControl(
	mem: LinearMemory,
	descPtr: number,
	envAPtr: number,
	envBPtr: number,
	envOutPtr: number,
	tBits: number
)
	local buf: buffer = mem.buf
	local typeTag: number = Int64.sext32(buffer.readu32(buf, descPtr))
	local byteOffset: number = buffer.readu32(buf, descPtr + 4)
	local addrA: number = envAPtr + byteOffset
	local addrB: number = envBPtr + byteOffset
	local addrOut: number = envOutPtr + byteOffset
	local tU32: number = bit32.band(tBits, 0xFFFFFFFF)

	if typeTag == 0 then
		local s1: number = Float754.scvtfF32FromI32Bits(bit32.band(Int64.sext8(buffer.readu8(buf, addrA)), 0xFFFFFFFF))
		local s2: number = Float754.scvtfF32FromI32Bits(bit32.band(Int64.sext8(buffer.readu8(buf, addrB)), 0xFFFFFFFF))
		buffer.writeu8(buf, addrOut, bit32.band(Float754.fcvtzsI32FromF32Bits(lerpF32UnfusedControl(s1, s2, tU32)), 0xFF))
	elseif typeTag == 1 then
		local s1: number = Float754.ucvtfF32FromU32Bits(buffer.readu8(buf, addrA))
		local s2: number = Float754.ucvtfF32FromU32Bits(buffer.readu8(buf, addrB))
		-- Deliberate bug: 32-bit FCVTZS W instead of 64-bit FCVTZS X
		buffer.writeu8(buf, addrOut, bit32.band(Float754.fcvtzsI32FromF32Bits(lerpF32UnfusedControl(s1, s2, tU32)), 0xFF))
	elseif typeTag == 2 then
		local s1: number = Float754.scvtfF32FromI32Bits(bit32.band(Int64.sext16(buffer.readu16(buf, addrA)), 0xFFFFFFFF))
		local s2: number = Float754.scvtfF32FromI32Bits(bit32.band(Int64.sext16(buffer.readu16(buf, addrB)), 0xFFFFFFFF))
		buffer.writeu16(buf, addrOut, bit32.band(Float754.fcvtzsI32FromF32Bits(lerpF32UnfusedControl(s1, s2, tU32)), 0xFFFF))
	elseif typeTag == 3 then
		local s1: number = Float754.ucvtfF32FromU32Bits(buffer.readu16(buf, addrA))
		local s2: number = Float754.ucvtfF32FromU32Bits(buffer.readu16(buf, addrB))
		buffer.writeu16(buf, addrOut, bit32.band(Float754.fcvtzsI32FromF32Bits(lerpF32UnfusedControl(s1, s2, tU32)), 0xFFFF))
	elseif typeTag == 4 then
		local s1: number = Float754.scvtfF32FromI32Bits(buffer.readu32(buf, addrA))
		local s2: number = Float754.scvtfF32FromI32Bits(buffer.readu32(buf, addrB))
		buffer.writeu32(buf, addrOut, Float754.fcvtzsI32FromF32Bits(lerpF32UnfusedControl(s1, s2, tU32)))
	elseif typeTag == 5 then
		local s1: number = Float754.ucvtfF32FromU32Bits(buffer.readu32(buf, addrA))
		local s2: number = Float754.ucvtfF32FromU32Bits(buffer.readu32(buf, addrB))
		-- Deliberate bug: 32-bit FCVTZS W saturates uint32 >= 2^31 to 0x7FFFFFFF!
		buffer.writeu32(buf, addrOut, Float754.fcvtzsI32FromF32Bits(lerpF32UnfusedControl(s1, s2, tU32)))
	elseif typeTag == 6 then
		buffer.writeu32(buf, addrOut, lerpF32UnfusedControl(buffer.readu32(buf, addrA), buffer.readu32(buf, addrB), tU32))
	elseif typeTag == 7 then
		lerpF64BranchUnfusedControl(buf, addrA, addrB, addrOut, tU32)
	elseif typeTag == 8 then
		local qRes: Neon128.Q128 = lerpVec4UnfusedControl(mem, addrA, addrB, tU32, false)
		buffer.writeu32(buf, addrOut + 8, qRes.s2)
		buffer.writeu32(buf, addrOut, qRes.s0)
		buffer.writeu32(buf, addrOut + 4, qRes.s1)
	elseif typeTag == 9 then
		Neon128.storeQ128(mem, addrOut, lerpVec4UnfusedControl(mem, addrA, addrB, tU32, false))
	elseif typeTag == 10 then
		Neon128.storeQ128(mem, addrOut, lerpVec4UnfusedControl(mem, addrA, addrB, tU32, true))
	elseif typeTag == 11 then
		local srcAddr: number = if Float754.aarch64FcmpLtF32(tU32, F32_HALF) then addrA else addrB
		buffer.writeu8(buf, addrOut, buffer.readu8(buf, srcAddr))
	end
end

return SkyEnvVarsLerp
