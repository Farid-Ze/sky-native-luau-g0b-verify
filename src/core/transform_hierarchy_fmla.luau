--!strict
--!native
--!optimize 2

--[[
	src/core/transform_hierarchy_fmla.luau
	Slice #3 (`SLICE_03_TRANSFORM_HIERARCHY_FMLA`): Deterministic [EKSAK 1:1] reconstruction
	of the compiled C++ `.eh_frame`-backed 3-function recursive 3D scene-graph transform
	subsystem in `bin/libBootloader.so` (`516` bytes, `129` instructions total):
	  1. `getTransformWorldPosition_011AC0BC` (`0x011AC0BC..0x011AC0F4`,  56 B, FDE `0x0080E108`)
	  2. `ensureAndGetWorldPos_02A5B67C`      (`0x02A5B67C..0x02A5B6A0`,  36 B, FDE `0x00C8097C`)
	  3. `updateTransformHierarchy_02A5A1E8`  (`0x02A5A1E8..0x02A5A390`, 424 B, FDE `0x00C80614`)

	Verified Binary Witnesses:
	  - Outer Holder Struct (`holderPtr` in `X0` @ `0x011AC0BC`):
	      +0x00018: `overrideVecPtr` (`const float*`, dereferenced ONLY when `[holder + 0x10A10] != 0`)
	      +0x00020: `containerPtr`   (`const InnerContainer*`, dereferenced when `[holder + 0x10A10] == 0`)
	      +0x10A10: `hasOverride`    (`uint8_t` flag)
	  - Inner Container Struct (`containerPtr`):
	      +0x00380: `transformNode`  (`TransformNode*`)
	  - `TransformNode` Struct (`nodePtr` in `X0` @ `0x02A5A1E8`):
	      +0x00..+0x0F: `localPosition`           (`4x f32`)
	      +0x10..+0x1F: `localScaleA`             (`4x f32`, lanes 0..2 scale local rotation basis)
	      +0x20..+0x2F: `hierarchyScaleB`         (`4x f32`, scales child `localPosition` and final basis `0..2`)
	      +0x30..+0x3F: `localRotationQuat`       (`4x f32`: `qx, qy, qz, qw`)
	      +0x40..+0x7F: `worldMatrixUnscaledPost` (`4x4 f32` = `q3, q4, q5, q1` inherited by children)
	      +0x80..+0xBF: `worldMatrixFinal`        (`4x4 f32` = post-scaled `q2, q3, q0, q1`; `+0xB0` = `worldPosition`)
	      +0xC0..+0xC7: `parent`                  (`TransformNode*`, nullable 64-bit pointer)
	      +0xE0       : `isDirty`                 (`uint8_t`, short-circuits when `0`; cleared to `0` at `0x02A5A374`)
	  - Local Stack Sentinel (`0x02A5A1F8..0x02A5A208`):
	      Writes self-referential intrusive list links `[sp + 0x58] = sp + 0x38` and `[sp + 0x38] = sp + 0x58`
	      inside the `0x60` stack frame with zero external/struct side effects; replicated identically.
	  - Hardware NEON `FMLA` (`0x02A5A31C..0x02A5A348`):
	      11 `FMLA Vd.4S, Vn.4S, Vm.S[lane]` instructions executed via `Neon128.fmla4sLane` (`Float754.fmaF32Bits`)
	      preserving exact single-rounding FMA and ARMv8 `FPProcessNaNs` operand priority.
]]

local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")

type LinearMemory = Memory.LinearMemory
type Q128 = Neon128.Q128

local ONE_F32_BITS: number = 0x3F800000

local Slice03 = {}
Slice03.RVA_GET_WORLD_POS = 0x011AC0BC
Slice03.RVA_ENSURE_WORLD_POS = 0x02A5B67C
Slice03.RVA_UPDATE_HIERARCHY = 0x02A5A1E8
Slice03.HOLDER_OFFSET_OVERRIDE_PTR = 0x18
Slice03.HOLDER_OFFSET_CONTAINER_PTR = 0x20
Slice03.HOLDER_OFFSET_OVERRIDE_FLAG = 0x10A10
Slice03.CONTAINER_OFFSET_NODE_PTR = 0x380
Slice03.NODE_OFFSET_LOCAL_POS = 0x00
Slice03.NODE_OFFSET_SCALE_A = 0x10
Slice03.NODE_OFFSET_SCALE_B = 0x20
Slice03.NODE_OFFSET_ROT_QUAT = 0x30
Slice03.NODE_OFFSET_WORLD_MAT_A = 0x40
Slice03.NODE_OFFSET_WORLD_MAT_B = 0x80
Slice03.NODE_OFFSET_WORLD_POS = 0xB0
Slice03.NODE_OFFSET_PARENT_PTR = 0xC0
Slice03.NODE_OFFSET_IS_DIRTY = 0xE0

-- Recursive Core FDE: `0x02A5A1E8 .. 0x02A5A390` (`424` B, `106` insns, FDE `0x00C80614`)
function Slice03.updateTransformHierarchy_02A5A1E8(mem: LinearMemory, nodeAddr: number)
	-- `0x02A5A1E8: sub sp, sp, #0x60; stp x29, x30, [sp, #0x40]; str x19, [sp, #0x50]; add x29, sp, #0x40`
	local savedSp: number = mem.sp
	local frameSp: number = Memory.spAlloc(mem, 0x60)
	local buf: buffer = mem.buf

	-- `0x02A5A1F8..0x02A5A208`: Dead local stack intrusive-list sentinel (`x29 = frameSp + 0x40`)
	local isDirty: number = buffer.readu8(buf, nodeAddr + 0xE0)
	Memory.writeu64(buf, frameSp + 0x58, frameSp + 0x38, 0)
	Memory.writeu64(buf, frameSp + 0x38, frameSp + 0x58, 0)

	-- `0x02A5A20C: cbz w9, #0x2a5a380`
	if isDirty == 0 then
		Memory.spRestore(mem, savedSp)
		return
	end

	-- `0x02A5A210..0x02A5A2C8`: Quaternion `(qx, qy, qz, qw)` -> 3x3 rotation columns `v22, v17, v21`
	local v22: Q128
	local v17: Q128
	local v21: Q128
	do
		local qRot: Q128 = Neon128.loadQ128(mem, nodeAddr + 0x30)
		local s1: number = qRot.s0 -- qx
		local s2: number = qRot.s1 -- qy (`mov s2, v1.s[1]`)
		local s0: number = qRot.s2 -- qz (`mov s0, v1.s[2]`)

		local s5: number = Float754.mulF32Bits(s1, qRot.s1) -- `fmul s5, s1, v1.s[1]`
		local s6: number = Float754.mulF32Bits(s1, qRot.s2) -- `fmul s6, s1, v1.s[2]`
		local v16: Q128 = Neon128.fmul4s(qRot, qRot) -- `fmul v16.4s, v1.4s, v1.4s`
		local s19: number = Float754.mulF32Bits(s1, qRot.s3) -- `fmul s19, s1, v1.s[3]`
		local s3: number = Float754.mulF32Bits(s2, qRot.s1) -- `fmul s3, s2, v1.s[1]`
		local s4: number = Float754.mulF32Bits(s0, qRot.s2) -- `fmul s4, s0, v1.s[2]`
		local s17: number = Float754.mulF32Bits(s0, qRot.s3) -- `fmul s17, s0, v1.s[3]`
		local s18: number = Float754.mulF32Bits(s2, qRot.s3) -- `fmul s18, s2, v1.s[3]`
		s1 = Float754.mulF32Bits(s2, qRot.s2) -- `fmul s1, s2, v1.s[2]`
		s0 = ONE_F32_BITS -- `fmov s0, #1.0`

		local s16: number = v16.s0
		local s7: number = Float754.addF32Bits(s3, s4) -- `fadd s7, s3, s4`
		s4 = Float754.addF32Bits(s4, s16) -- `fadd s4, s4, s16`
		s3 = Float754.addF32Bits(s3, s16) -- `fadd s3, s3, s16`
		local s20: number = Float754.addF32Bits(s6, s18) -- `fadd s20, s6, s18`
		s16 = Float754.subF32Bits(s1, s19) -- `fsub s16, s1, s19`
		s6 = Float754.subF32Bits(s6, s18) -- `fsub s6, s6, s18`
		s1 = Float754.addF32Bits(s1, s19) -- `fadd s1, s1, s19`
		s2 = Float754.addF32Bits(s7, s7) -- `fadd s2, s7, s7`
		s7 = Float754.subF32Bits(s5, s17) -- `fsub s7, s5, s17`
		s5 = Float754.addF32Bits(s5, s17) -- `fadd s5, s5, s17`

		s4 = Float754.addF32Bits(s4, s4) -- `fadd s4, s4, s4`
		s20 = Float754.addF32Bits(s20, s20) -- `fadd s20, s20, s20`
		s16 = Float754.addF32Bits(s16, s16) -- `fadd s16, s16, s16`
		s3 = Float754.addF32Bits(s3, s3) -- `fadd s3, s3, s3`
		s1 = Float754.addF32Bits(s1, s1) -- `fadd s1, s1, s1`
		s2 = Float754.subF32Bits(s0, s2) -- `fsub s2, s0, s2`
		s7 = Float754.addF32Bits(s7, s7) -- `fadd s7, s7, s7`
		s5 = Float754.addF32Bits(s5, s5) -- `fadd s5, s5, s5`

		local v21_0: number = s20 -- `mov v21.s[0], v20.s[0]`
		local v22_0: number = s2 -- `mov v22.s[0], v2.s[0]`
		s2 = Float754.subF32Bits(s0, s4) -- `fsub s2, s0, s4`
		local v17_0: number = s7 -- `mov v17.s[0], v7.s[0]`
		s4 = Float754.addF32Bits(s6, s6) -- `fadd s4, s6, s6`
		local v21_1: number = s16 -- `mov v21.s[1], v16.s[0]`
		local v22_1: number = s5 -- `mov v22.s[1], v5.s[0]`
		local v17_1: number = s2 -- `mov v17.s[1], v2.s[0]`
		s2 = Float754.subF32Bits(s0, s3) -- `fsub s2, s0, s3`
		local v22_2: number = s4 -- `mov v22.s[2], v4.s[0]`
		local v17_2: number = s1 -- `mov v17.s[2], v1.s[0]`
		local v21_2: number = s2 -- `mov v21.s[2], v2.s[0]`

		v22 = Neon128.fromU32Lanes(v22_0, v22_1, v22_2, 0)
		v17 = Neon128.fromU32Lanes(v17_0, v17_1, v17_2, 0)
		v21 = Neon128.fromU32Lanes(v21_0, v21_1, v21_2, 0)
	end

	-- `0x02A5A2CC..0x02A5A2E0`: Scale local rotation basis & check `parent` pointer `[x0, #0xc0]`
	local scaleA: Q128 = Neon128.loadQ128(mem, nodeAddr + 0x10)
	local parentLo: number, parentHi: number = Memory.readu64(buf, nodeAddr + 0xC0)
	local v3: Q128 = Neon128.fmul4sLane(v22, scaleA, 0)
	local v4: Q128 = Neon128.fmul4sLane(v17, scaleA, 1)
	local v5: Q128 = Neon128.fmul4sLane(v21, scaleA, 2)
	local v1: Q128

	if parentLo == 0 and parentHi == 0 then
		-- Root branch (`0x02A5A354..0x02A5A358`): `ldr q1, [x19]; mov v1.s[3], v0.s[0]` (`1.0f`)
		v1 = Neon128.loadQ128(mem, nodeAddr)
		v1 = Neon128.setLaneS(v1, 3, ONE_F32_BITS)
	else
		if parentHi ~= 0 then
			Memory.spRestore(mem, savedSp)
			error("64-bit parent TransformNode* high word non-zero in 32-bit LinearMemory")
		end
		-- Spill `q3, q4, q5` to `[sp + 0x00..0x2F]` (`0x02A5A2E4..0x02A5A2E8`)
		Neon128.storeQ128(mem, frameSp + 0x10, v4)
		Neon128.storeQ128(mem, frameSp + 0x20, v5)
		Neon128.storeQ128(mem, frameSp + 0x00, v3)

		-- Recursive update (`0x02A5A2EC: bl #0x2a5a1e8`)
		Slice03.updateTransformHierarchy_02A5A1E8(mem, parentLo)

		-- Reload `parent` pointer & spilled local basis (`0x02A5A2F0..0x02A5A304`)
		local pReloadLo: number, pReloadHi: number = Memory.readu64(buf, nodeAddr + 0xC0)
		if pReloadHi ~= 0 then
			Memory.spRestore(mem, savedSp)
			error("Reloaded 64-bit parent TransformNode* high word non-zero")
		end
		local localPos: Q128 = Neon128.loadQ128(mem, nodeAddr)
		local r7: Q128 = Neon128.loadQ128(mem, frameSp + 0x20)
		local r17: Q128 = Neon128.loadQ128(mem, frameSp + 0x00)
		local r16: Q128 = Neon128.loadQ128(mem, frameSp + 0x10)
		local parentScaleB: Q128 = Neon128.loadQ128(mem, pReloadLo + 0x20)
		local v0: Q128 = Neon128.fmul4s(localPos, parentScaleB)

		-- Multiply parent world matrix `[p + 0x40..0x7F]` x child basis (`0x02A5A308..0x02A5A34C`)
		local pCol0: Q128 = Neon128.loadQ128(mem, pReloadLo + 0x40)
		local pCol1: Q128 = Neon128.loadQ128(mem, pReloadLo + 0x50)

		v3 = Neon128.fmul4sLane(pCol0, r17, 0)
		v4 = Neon128.fmul4sLane(pCol0, r16, 0)
		v5 = Neon128.fmul4sLane(pCol0, r7, 0)
		v1 = Neon128.fmul4sLane(pCol0, v0, 0)

		v3 = Neon128.fmla4sLane(v3, pCol1, r17, 1) -- FMLA #1
		v4 = Neon128.fmla4sLane(v4, pCol1, r16, 1) -- FMLA #2
		v5 = Neon128.fmla4sLane(v5, pCol1, r7, 1) -- FMLA #3
		v1 = Neon128.fmla4sLane(v1, pCol1, v0, 1) -- FMLA #4

		local pCol2: Q128 = Neon128.loadQ128(mem, pReloadLo + 0x60)
		local pCol3: Q128 = Neon128.loadQ128(mem, pReloadLo + 0x70)

		v3 = Neon128.fmla4sLane(v3, pCol2, r17, 2) -- FMLA #5
		v4 = Neon128.fmla4sLane(v4, pCol2, r16, 2) -- FMLA #6
		v5 = Neon128.fmla4sLane(v5, pCol2, r7, 2) -- FMLA #7
		v1 = Neon128.fmla4sLane(v1, pCol2, v0, 2) -- FMLA #8

		v3 = Neon128.fmla4sLane(v3, pCol3, r17, 3) -- FMLA #9
		v4 = Neon128.fmla4sLane(v4, pCol3, r16, 3) -- FMLA #10
		v5 = Neon128.fmla4sLane(v5, pCol3, r7, 3) -- FMLA #11
		v1 = Neon128.fadd4s(v1, pCol3) -- `0x02A5A34C: fadd v1.4s, v1.4s, v6.4s`
	end

	-- Writeback `worldMatrixUnscaledPost` (`+0x40..+0x7F`), post-scale into `worldMatrixFinal` (`+0x80..+0xBF`), clear `isDirty`
	local selfScaleB: Q128 = Neon128.loadQ128(mem, nodeAddr + 0x20)
	Neon128.storeQ128(mem, nodeAddr + 0x40, v3)
	Neon128.storeQ128(mem, nodeAddr + 0x50, v4)
	Neon128.storeQ128(mem, nodeAddr + 0x60, v5)
	Neon128.storeQ128(mem, nodeAddr + 0x70, v1)

	local finalCol0: Q128 = Neon128.fmul4sLane(v3, selfScaleB, 0)
	local finalCol1: Q128 = Neon128.fmul4sLane(v4, selfScaleB, 1)
	local finalCol2: Q128 = Neon128.fmul4sLane(v5, selfScaleB, 2)

	buffer.writeu8(buf, nodeAddr + 0xE0, 0) -- `0x02A5A374: strb wzr, [x19, #0xe0]`
	Neon128.storeQ128(mem, nodeAddr + 0x80, finalCol0)
	Neon128.storeQ128(mem, nodeAddr + 0x90, finalCol1)
	Neon128.storeQ128(mem, nodeAddr + 0xA0, finalCol2)
	Neon128.storeQ128(mem, nodeAddr + 0xB0, v1)

	Memory.spRestore(mem, savedSp)
end

-- Mid FDE: `0x02A5B67C .. 0x02A5B6A0` (`36` B, `9` insns, FDE `0x00C8097C`)
function Slice03.ensureAndGetWorldPos_02A5B67C(mem: LinearMemory, nodeAddr: number): Q128
	local savedSp: number = mem.sp
	local _frameSp: number = Memory.spAlloc(mem, 0x20)
	Slice03.updateTransformHierarchy_02A5A1E8(mem, nodeAddr)
	local q0: Q128 = Neon128.loadQ128(mem, nodeAddr + 0xB0)
	Memory.spRestore(mem, savedSp)
	return q0
end

-- Root FDE: `0x011AC0BC .. 0x011AC0F4` (`56` B, `14` insns, FDE `0x0080E108`)
function Slice03.getTransformWorldPosition_011AC0BC(mem: LinearMemory, holderAddr: number): Q128
	local buf: buffer = mem.buf
	local hasOverride: number = buffer.readu8(buf, holderAddr + 0x10A10)
	if hasOverride ~= 0 then
		local ovLo: number, ovHi: number = Memory.readu64(buf, holderAddr + 0x18)
		if ovHi ~= 0 then
			error("64-bit overrideVecPtr high word non-zero in 32-bit LinearMemory")
		end
		return Neon128.loadQ128(mem, ovLo)
	end

	local savedSp: number = mem.sp
	local _frameSp: number = Memory.spAlloc(mem, 0x10)
	local contLo: number, contHi: number = Memory.readu64(buf, holderAddr + 0x20)
	if contHi ~= 0 then
		Memory.spRestore(mem, savedSp)
		error("64-bit containerPtr high word non-zero in 32-bit LinearMemory")
	end
	local nodeLo: number, nodeHi: number = Memory.readu64(buf, contLo + 0x380)
	if nodeHi ~= 0 then
		Memory.spRestore(mem, savedSp)
		error("64-bit transformNodePtr high word non-zero in 32-bit LinearMemory")
	end
	local q0: Q128 = Slice03.ensureAndGetWorldPos_02A5B67C(mem, nodeLo)
	Memory.spRestore(mem, savedSp)
	return q0
end

return Slice03
