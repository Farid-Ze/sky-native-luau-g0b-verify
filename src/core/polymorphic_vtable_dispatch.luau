--!strict
--!native
--!optimize 2

--[[
	src/core/polymorphic_vtable_dispatch.luau
	Slice #4 (`SLICE_04_POLYMORPHIC_VTABLE_DISPATCH`): Deterministic [EKSAK 1:1] reconstruction
	of the compiled C++ polymorphic `BLR X8` virtual-dispatch + `.data.rel.ro` relocation +
	`Super::method()` override chain in `bin/libBootloader.so` (`208` bytes, `52` insns, `3` FDEs):
	  1. `applyClampIfActive_016724A4` (`0x016724A4..0x01672504`, 96 B, FDE `0x0091B8E0`):
	       Polymorphic caller loading `vptr = *(uint64_t*)x0`, `fn = *(uint64_t*)(vptr + 0x58)`
	       (`slot[11]`), invoking `blr x8` (`0x016724BC`), branching on `tbz w0, #0`, chasing
	       `base = *(uint64_t*)(ctx + 0x300) + 0xA000`, clamping `f32` at `+0xACAC` and `+0xACB0`
	       to `+0.0f` strictly via ARMv8 `fcmp s0, #0.0; b.le` (preserving `±0.0`, negatives,
	       `-Inf`, and all `qNaN`/`sNaN` bit patterns untouched!), and setting `[+0xACA5] = 1`
	       and `[+0xACA6] = 1`.
	  2. `baseSlot11_019AA38C` (`0x019AA38C..0x019AA3B0`, 36 B, FDE `0x009A4C38`):
	       Base concrete implementation (`vtable 0x02CD1AF8`, `slot[11]` @ `0x02CD1B50`,
	       `.rela.dyn[56744]` `R_AARCH64_RELATIVE -> 0x019AA38C`; ctor `vptr` store @ `0x01528208`).
	       Returns `1` iff `*(uint8_t*)(*(uint64_t*)(this + 0x10) + 0x269) == *(uint8_t*)(this + 0x18)`.
	  3. `derivedSlot11_02801E04` (`0x02801E04..0x02801E50`, 76 B, FDE `0x00C0FA44`):
	       Derived concrete override (`vtable 0x02DA8468`, `slot[11]` @ `0x02DA84C0`,
	       `.rela.dyn[155355]` `R_AARCH64_RELATIVE -> 0x02801E04`; ctor `vptr` store @ `0x02800004`).
	       Writes dead local stack sentinel `[sp + 0x28] <-> [sp + 0x08]`, calls `Super::slot11`
	       (`bl 0x019AA38C`), logically ORs with `(*(uint8_t*)(this + 0x16D) ~= 0)`, masks `& 1`.
]]

local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local Dispatch = require("../vm/dispatch")
local ElfImage = require("../vm/elf_image")

type LinearMemory = Memory.LinearMemory
export type Slot11Fn = (mem: LinearMemory, thisPtr: number) -> number
export type Slot11DispatchTable = Dispatch.DispatchTable<Slot11Fn>

export type VtableRuntime = {
	dispatchTable: Slot11DispatchTable,
	baseVtableAddr: number,
	derivedVtableAddr: number,
	baseFnId: number,
	derivedFnId: number,
}

local SIG_TAG_SLOT11: number = 0x5330340B

local Slice04 = {}
Slice04.RVA_CALLER_CLAMP = 0x016724A4
Slice04.RVA_BASE_SLOT11 = 0x019AA38C
Slice04.RVA_DERIVED_SLOT11 = 0x02801E04
Slice04.ELF_VTABLE_BASE_RVA = 0x02CD1AF8
Slice04.ELF_VTABLE_BASE_SLOT11_RVA = 0x02CD1B50
Slice04.ELF_VTABLE_DERIVED_RVA = 0x02DA8468
Slice04.ELF_VTABLE_DERIVED_SLOT11_RVA = 0x02DA84C0
Slice04.SLOT11_BYTE_OFFSET = 0x58
Slice04.SIG_TAG_SLOT11 = SIG_TAG_SLOT11

-- Base Override FDE: `0x019AA38C .. 0x019AA3B0` (`36` B, `9` insns, FDE `0x009A4C38`)
function Slice04.baseSlot11_019AA38C(mem: LinearMemory, thisPtr: number): number
	local savedSp: number = mem.sp
	local _frameSp: number = Memory.spAlloc(mem, 0x10)
	local buf: buffer = mem.buf

	-- `0x019AA394..0x019AA3A4`: `ldr x8, [x0, #0x10]; ldrb w9, [x0, #0x18]; ldrb w8, [x8, #0x269]; cmp w8, w9; cset w0, eq`
	local stateLo: number, stateHi: number = Memory.readu64(buf, thisPtr + 0x10)
	if stateHi ~= 0 then
		Memory.spRestore(mem, savedSp)
		error("64-bit statePtr high word non-zero in 32-bit LinearMemory")
	end
	local expectedByte: number = buffer.readu8(buf, thisPtr + 0x18)
	local actualByte: number = buffer.readu8(buf, stateLo + 0x269)
	local eqBit: number = if actualByte == expectedByte then 1 else 0

	Memory.spRestore(mem, savedSp)
	return eqBit
end

-- Derived Override FDE: `0x02801E04 .. 0x02801E50` (`76` B, `19` insns, FDE `0x00C0FA44`)
function Slice04.derivedSlot11_02801E04(mem: LinearMemory, thisPtr: number): number
	local savedSp: number = mem.sp
	local frameSp: number = Memory.spAlloc(mem, 0x30)
	local buf: buffer = mem.buf

	-- `0x02801E14..0x02801E24`: Dead local stack intrusive-list sentinel (`x29 = frameSp + 0x10`)
	Memory.writeu64(buf, frameSp + 0x28, frameSp + 0x08, 0)
	Memory.writeu64(buf, frameSp + 0x08, frameSp + 0x28, 0)

	-- `0x02801E28`: `bl #0x019AA38C` (`Super::slot11`)
	local superRes: number = Slice04.baseSlot11_019AA38C(mem, thisPtr)

	-- `0x02801E2C..0x02801E3C`: `ldrb w8, [x19, #0x16d]; cmp w8, #0; cset w8, ne; orr w8, w0, w8; and w0, w8, #1`
	local derivedFlag: number = buffer.readu8(buf, thisPtr + 0x16D)
	local flagBit: number = if derivedFlag ~= 0 then 1 else 0
	local outBit: number = bit32.band(bit32.bor(superRes, flagBit), 1)

	Memory.spRestore(mem, savedSp)
	return outBit
end

-- Mounts zero-initialized `.data.rel.ro` vtable images and patches slot[11] (`+0x58`) strictly via
-- `ElfImage.applyRelativeRelocations` (modeling `.rela.dyn[56744]` & `.rela.dyn[155355]`).
function Slice04.createVtableRuntime(
	mem: LinearMemory,
	baseVtableAddr: number,
	derivedVtableAddr: number
): VtableRuntime
	ElfImage.zeroRegion(mem, baseVtableAddr, 0xA0)
	ElfImage.zeroRegion(mem, derivedVtableAddr, 0xA0)

	local dtbl: Slot11DispatchTable = Dispatch.createTable(4)
	local baseFnId: number = Dispatch.register(dtbl, Slice04.baseSlot11_019AA38C, SIG_TAG_SLOT11)
	local derivedFnId: number = Dispatch.register(dtbl, Slice04.derivedSlot11_02801E04, SIG_TAG_SLOT11)

	-- Gate 3 load-time `R_AARCH64_RELATIVE` relocation application on `.data.rel.ro` vtable slots
	ElfImage.applyRelativeRelocations(mem, {
		{ rOffset = baseVtableAddr + 0x58, addendLo = baseFnId, addendHi = 0 },
		{ rOffset = derivedVtableAddr + 0x58, addendLo = derivedFnId, addendHi = 0 },
	}, 0, 0)

	return {
		dispatchTable = dtbl,
		baseVtableAddr = baseVtableAddr,
		derivedVtableAddr = derivedVtableAddr,
		baseFnId = baseFnId,
		derivedFnId = derivedFnId,
	}
end

-- Polymorphic Caller FDE: `0x016724A4 .. 0x01672504` (`96` B, `24` insns, FDE `0x0091B8E0`)
function Slice04.applyClampIfActive_016724A4(
	mem: LinearMemory,
	dispatchTbl: Slot11DispatchTable,
	thisPtr: number,
	ctxPtr: number
)
	local savedSp: number = mem.sp
	local _frameSp: number = Memory.spAlloc(mem, 0x20)
	local buf: buffer = mem.buf

	-- `0x016724B0..0x016724BC`: `ldr x8, [x0]; ldr x8, [x8, #0x58]; blr x8`
	local slot11Fn: Slot11Fn =
		Dispatch.resolveVtableSlot64(mem, dispatchTbl, thisPtr, 0, 0x58, SIG_TAG_SLOT11)
	local active: number = slot11Fn(mem, thisPtr)

	-- `0x016724C0`: `tbz w0, #0, #0x16724f8`
	if bit32.band(active, 1) == 0 then
		Memory.spRestore(mem, savedSp)
		return
	end

	-- `0x016724C4..0x016724C8`: `ldr x8, [x19, #0x300]; add x8, x8, #0xa, lsl #12`
	local subLo: number, subHi: number = Memory.readu64(buf, ctxPtr + 0x300)
	if subHi ~= 0 then
		Memory.spRestore(mem, savedSp)
		error("64-bit subStatePtr high word non-zero in 32-bit LinearMemory")
	end
	local base: number = subLo + 0xA000

	-- `0x016724CC..0x016724D8`: `ldr s0, [x8, #0xcac]; fcmp s0, #0.0; b.le skip; str wzr, [x8, #0xcac]`
	local val1Bits: number = buffer.readu32(buf, base + 0xCAC)
	if not Float754.aarch64FcmpLeF32(val1Bits, 0x00000000) then
		buffer.writeu32(buf, base + 0xCAC, 0)
	end

	-- `0x016724DC..0x016724F4`: `ldr s0, [x8, #0xcb0]; strb #1, [x8, #0xca5]; fcmp s0, #0.0; b.le skip; str wzr, [x8, #0xcb0]; strb #1, [x8, #0xca6]`
	local val2Bits: number = buffer.readu32(buf, base + 0xCB0)
	buffer.writeu8(buf, base + 0xCA5, 1)
	if not Float754.aarch64FcmpLeF32(val2Bits, 0x00000000) then
		buffer.writeu32(buf, base + 0xCB0, 0)
	end
	buffer.writeu8(buf, base + 0xCA6, 1)

	Memory.spRestore(mem, savedSp)
end

return Slice04
