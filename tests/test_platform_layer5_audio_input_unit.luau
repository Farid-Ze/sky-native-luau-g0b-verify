--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_layer5_audio_input_unit.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 43 Phase 2 (`G-3`, `G-4`) 9/9 live differential unit & negative-proof suite for:
	  - Opt-in Layer-5 isolation (`enableLayer4=true` preserves `221/552` `.plt`; `enableLayer5=true`
	    binds `355/418` `.plt` = `127/127` FMOD + `48/48` `libandroid.so` + `mallinfo`).
	  - Full FMOD 2.02.22 (`0x00020222`) Studio + Core lifecycle, `"SKYAUD01"` stream serialization,
	    exact output struct bounds (`getCPUUsage` 4B+24B, `getBufferUsage` 40B, `FMOD_GUID` 16B,
	    `FMOD_STUDIO_PARAMETER_DESCRIPTION` 56B, `FMOD_3D_ATTRIBUTES` 48B), structural unit-test
	    `"TGBK0001"` callback round-trip (strictly inside `tests/`), and `[TERBATAS]` custom DSP tag.
	  - `AInputQueue_*` / `AInputEvent_*` + `ALooper_pollOnce` (`ALOOPER_ID_INPUT=2`) + `"SKYINP01"`.
	  - Headless `RobloxAudioInputAdapter` replay (`0` `AudioPlayer`s on empty/unmapped stream,
	    `1` `AudioPlayer` [AutoLoad=false] on mapped test ID, `customFmodDspAvailable=false`) and
	    pure-Luau `translateHostInput`.
	  - Bionic LP64 `80 B` `mallinfo` (`X8` indirect struct return) with post-struct canary.
	  - 10 mandatory fail-closed negative proofs.
]]

local Memory = require("../src/vm/memory")
local AArch64Cpu = require("../src/vm/aarch64_cpu")
local PlatformBridge = require("../src/platform/platform_bridge")

local FmodRecorder = PlatformBridge.FmodRecorder
local AndroidInput = PlatformBridge.AndroidInput
local Adapter = PlatformBridge.RobloxAudioInputAdapter

local ARENA_BASE = 0x60000000
local ARENA_SIZE = 0x00080000
local SP_INIT = ARENA_BASE + 0x0007F000
local CB_OPEN_ENOENT = 0x7FFED100
local CB_OPEN_MEM = 0x7FFED120
local CB_SEEK_MEM = 0x7FFED160
local CB_READ_MEM = 0x7FFED180
local CB_CLOSE_MEM = 0x7FFED200

local parts: { string } = {}

local function emitTag(t: string)
	table.insert(parts, t .. ":")
end

local function emitU32(v: number)
	local b = buffer.create(4)
	buffer.writeu32(b, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(parts, buffer.tostring(b))
end

local function emitU64(lo: number, hi: number)
	emitU32(lo)
	emitU32(hi)
end

local function emitBuf(b: buffer)
	emitU32(buffer.len(b))
	table.insert(parts, buffer.tostring(b))
end

local function emitStr(s: string)
	emitU32(#s)
	table.insert(parts, s)
end

local function writeCStr(cpu: AArch64Cpu.CpuState, va: number, text: string)
	for i = 1, #text do
		AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(text, i))
	end
	AArch64Cpu.storeU8(cpu, va + #text, 0)
end

local function readCStr(cpu: AArch64Cpu.CpuState, va: number): string
	local t: { string } = {}
	for i = 0, 255 do
		local b = AArch64Cpu.loadU8(cpu, va + i)
		if b == 0 then
			break
		end
		t[i + 1] = string.char(b)
	end
	return table.concat(t)
end

local function f32Bits(v: number): number
	local b = buffer.create(4)
	buffer.writef32(b, 0, v)
	return buffer.readu32(b, 0)
end

local function writeBytes(cpu: AArch64Cpu.CpuState, va: number, s: string)
	for i = 1, #s do
		AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(s, i))
	end
end

local function makeEnv(enableL5: boolean): (AArch64Cpu.CpuState, PlatformBridge.PlatformState)
	local mem = Memory.createLinear(ARENA_SIZE, 0, SP_INIT - ARENA_BASE)
	local cpu = AArch64Cpu.create(mem, SP_INIT, 0, ARENA_BASE)
	AArch64Cpu.enableHeap(cpu, 0x00100000, 0x68000000)
	local plat = PlatformBridge.new({
		realtimeEpochSec = 1700000000,
		monoNsLo = 500000000,
		monoNsHi = 0,
		stepNs = 1000,
		enableLayer4 = true,
		enableLayer5 = enableL5,
	})
	PlatformBridge.attach(cpu, plat)
	return cpu, plat
end

local function callSym(
	cpu: AArch64Cpu.CpuState,
	plat: PlatformBridge.PlatformState,
	sym: string,
	x0: number?,
	x1: number?,
	x2: number?,
	x3: number?,
	x4: number?,
	x5: number?
)
	AArch64Cpu.setX(cpu, 0, x0 or 0, 0)
	AArch64Cpu.setX(cpu, 1, x1 or 0, 0)
	AArch64Cpu.setX(cpu, 2, x2 or 0, 0)
	AArch64Cpu.setX(cpu, 3, x3 or 0, 0)
	AArch64Cpu.setX(cpu, 4, x4 or 0, 0)
	AArch64Cpu.setX(cpu, 5, x5 or 0, 0)
	PlatformBridge.callSymbol(cpu, plat, sym)
end

-- Build compact structural unit-test bank payload `"TGBK0001"` (strictly inside tests/)
local function buildStructuralTestBankPayload(): string
	local chunks: { string } = {}
	local function pu32(v: number)
		local b = buffer.create(4)
		buffer.writeu32(b, 0, bit32.band(v, 0xFFFFFFFF))
		table.insert(chunks, buffer.tostring(b))
	end
	local function pstr(s: string)
		pu32(#s)
		table.insert(chunks, s)
		local pad = bit32.band(-(#s), 3)
		if pad > 0 then
			table.insert(chunks, string.rep("\0", pad))
		end
	end
	local function pguid(d1: number, d2: number, d3: number, tail8: string)
		local b = buffer.create(16)
		buffer.writeu32(b, 0, d1)
		buffer.writeu16(b, 4, d2)
		buffer.writeu16(b, 6, d3)
		buffer.writestring(b, 8, tail8)
		table.insert(chunks, buffer.tostring(b))
	end

	table.insert(chunks, "TGBK0001")
	pu32(0) -- bankFlags
	pu32(1) -- eventCount
	pu32(1) -- busCount
	pu32(1) -- vcaCount
	pu32(1) -- globalParamCount
	pstr("bank:/unit_test_struct")

	-- Event 0
	pguid(0x11223344, 0x5566, 0x7788, "\x99\xAA\xBB\xCC\xDD\xEE\xFF\x00")
	pu32(5) -- flags: is3D(1) | isOneshot(4)
	pu32(2500) -- lengthMs
	pu32(f32Bits(1.5)) -- minDist
	pu32(f32Bits(35.0)) -- maxDist
	pu32(1) -- paramCount
	pstr("event:/unit/chime")
	-- Event param 0
	pu32(0x00000011); pu32(0x00000022); pu32(f32Bits(0.0)); pu32(f32Bits(1.0)); pu32(f32Bits(0.5)); pu32(0)
	pstr("intensity")

	-- Bus 0
	pguid(0xAABBCCDD, 0x1122, 0x3344, "\x55\x66\x77\x88\x99\xAA\xBB\xCC")
	pstr("bus:/master")

	-- VCA 0
	pguid(0x10203040, 0x5060, 0x7080, "\x01\x02\x03\x04\x05\x06\x07\x08")
	pstr("vca:/music")

	-- Global param 0
	pu32(0x00000033); pu32(0x00000044); pu32(f32Bits(0.0)); pu32(f32Bits(10.0)); pu32(f32Bits(2.5)); pu32(0)
	pstr("wind_level")

	return table.concat(chunks)
end

-- ============================================================================
-- 1. Opt-In Isolation & Negative Proof #10 (`enableLayer5 = false`)
-- ============================================================================
emitTag("ISO")
local cpu4, plat4 = makeEnv(false)
emitU32(plat4.implementedPltBoundCount)
emitU32(plat4.failClosedPltBoundCount)

-- Negative Proof #10: FMOD, AInputQueue, mallinfo trap fail-closed when enableLayer5=false
local function assertTrapL4(sym: string)
	local ok, err = pcall(function()
		callSym(cpu4, plat4, sym, 0, 0)
	end)
	local hit = (not ok) and (string.find(tostring(err), "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED", 1, true) ~= nil)
	emitU32(if hit then 1 else 0)
end
assertTrapL4("_ZN4FMOD6Studio6System6createEPPS1_j")
assertTrapL4("AInputQueue_getEvent")
assertTrapL4("mallinfo")

-- ============================================================================
-- 2. Layer-5 Enabled: Full FMOD Studio + Core + Structural Bank + Negative Proofs
-- ============================================================================
local cpu, plat = makeEnv(true)
local fm = plat.fmod :: PlatformBridge.FmodState
local inp = plat.androidInput :: PlatformBridge.AndroidInputState

emitTag("L5CNT")
emitU32(plat.implementedPltBoundCount)
emitU32(plat.failClosedPltBoundCount)
emitU32(if FmodRecorder.CUSTOM_FMOD_DSP_AVAILABLE then 1 else 0)

-- Register structural callback closures on `cpu.fnTable` matching Unicorn machine-code stubs 1:1
AArch64Cpu.registerFunction(cpu, CB_OPEN_ENOENT, function(c: AArch64Cpu.CpuState)
	AArch64Cpu.setW(c, 0, FmodRecorder.FMOD_ERR_FILE_NOTFOUND)
end)
AArch64Cpu.registerFunction(cpu, CB_OPEN_MEM, function(c: AArch64Cpu.CpuState)
	local fsPtr, _ = AArch64Cpu.getX(c, 1)
	local hPtr, _ = AArch64Cpu.getX(c, 2)
	local udPtr, _ = AArch64Cpu.getX(c, 3)
	local udVa = bit32.band(udPtr, 0xFFFFFFFF)
	local totalLen = AArch64Cpu.loadU32(c, udVa)
	AArch64Cpu.storeU32(c, bit32.band(fsPtr, 0xFFFFFFFF), totalLen)
	AArch64Cpu.storeU64(c, bit32.band(hPtr, 0xFFFFFFFF), udVa, 0)
	AArch64Cpu.storeU32(c, udVa + 8, 0)
	AArch64Cpu.setW(c, 0, 0)
end)
AArch64Cpu.registerFunction(cpu, CB_SEEK_MEM, function(c: AArch64Cpu.CpuState)
	local hPtr, _ = AArch64Cpu.getX(c, 0)
	local pos = AArch64Cpu.getW(c, 1)
	AArch64Cpu.storeU32(c, bit32.band(hPtr, 0xFFFFFFFF) + 8, pos)
	AArch64Cpu.setW(c, 0, 0)
end)
AArch64Cpu.registerFunction(cpu, CB_READ_MEM, function(c: AArch64Cpu.CpuState)
	local hPtr, _ = AArch64Cpu.getX(c, 0)
	local dstPtr, _ = AArch64Cpu.getX(c, 1)
	local req = AArch64Cpu.getW(c, 2)
	local brPtr, _ = AArch64Cpu.getX(c, 3)
	local hVa = bit32.band(hPtr, 0xFFFFFFFF)
	local dstVa = bit32.band(dstPtr, 0xFFFFFFFF)
	local totalLen = AArch64Cpu.loadU32(c, hVa)
	local cursor = AArch64Cpu.loadU32(c, hVa + 8)
	local rem = if totalLen > cursor then totalLen - cursor else 0
	local n = if req < rem then req else rem
	for i = 0, n - 1 do
		AArch64Cpu.storeU8(c, dstVa + i, AArch64Cpu.loadU8(c, hVa + 16 + cursor + i))
	end
	AArch64Cpu.storeU32(c, hVa + 8, cursor + n)
	AArch64Cpu.storeU32(c, bit32.band(brPtr, 0xFFFFFFFF), n)
	AArch64Cpu.setW(c, 0, if n > 0 then 0 else 16)
end)
AArch64Cpu.registerFunction(cpu, CB_CLOSE_MEM, function(c: AArch64Cpu.CpuState)
	AArch64Cpu.setW(c, 0, 0)
end)

local SCR = ARENA_BASE + 0x1000

emitTag("FMOD_INIT")
callSym(cpu, plat, "FMOD_Memory_Initialize", SCR + 0x4000, 0x40000, 0, 0, 0, 0)
emitU32(AArch64Cpu.getW(cpu, 0))
callSym(cpu, plat, "FMOD_Debug_Initialize", 2, 0, 0, 0)
emitU32(AArch64Cpu.getW(cpu, 0))
callSym(cpu, plat, "FMOD_Thread_SetAttributes", 0, 1, 0, 65536)
emitU32(AArch64Cpu.getW(cpu, 0))

-- Create Studio System
callSym(cpu, plat, "_ZN4FMOD6Studio6System6createEPPS1_j", SCR + 0x00, 0x00020222)
emitU32(AArch64Cpu.getW(cpu, 0))
local sysVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x00)
emitU32(sysVa)

-- Negative Proof #4: Uninitialized Studio::System::update() -> FMOD_ERR_STUDIO_UNINITIALIZED (75)
callSym(cpu, plat, "_ZN4FMOD6Studio6System6updateEv", sysVa)
emitU32(AArch64Cpu.getW(cpu, 0))

-- Get Core System & Version
callSym(cpu, plat, "_ZNK4FMOD6Studio6System13getCoreSystemEPPNS_6SystemE", sysVa, SCR + 0x08)
emitU32(AArch64Cpu.getW(cpu, 0))
local coreVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x08)
callSym(cpu, plat, "_ZN4FMOD6System10getVersionEPj", coreVa, SCR + 0x10)
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x10))

-- Configure & Initialize
callSym(cpu, plat, "_ZN4FMOD6System19setSoftwareChannelsEi", coreVa, 64)
callSym(cpu, plat, "_ZN4FMOD6System17setSoftwareFormatEi16FMOD_SPEAKERMODEi", coreVa, 48000, 3, 2)
callSym(cpu, plat, "_ZN4FMOD6System16setDSPBufferSizeEji", coreVa, 1024, 4)
callSym(cpu, plat, "_ZN4FMOD6System19setStreamBufferSizeEjj", coreVa, 16384, 1)
callSym(cpu, plat, "_ZN4FMOD6Studio6System10initializeEijjPv", sysVa, 512, 0, 0, 0)
emitU32(AArch64Cpu.getW(cpu, 0))

-- Read back formats, drivers, 3D settings
callSym(cpu, plat, "_ZN4FMOD6System17getSoftwareFormatEPiP16FMOD_SPEAKERMODES1_", coreVa, SCR + 0x20, SCR + 0x24, SCR + 0x28)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x20))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x24))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x28))
callSym(cpu, plat, "_ZN4FMOD6System13getNumDriversEPi", coreVa, SCR + 0x2C)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x2C))
callSym(cpu, plat, "_ZN4FMOD6System9setDriverEi", coreVa, 0)
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.setS(cpu, 0, f32Bits(1.0))
AArch64Cpu.setS(cpu, 1, f32Bits(1.0))
AArch64Cpu.setS(cpu, 2, f32Bits(1.0))
callSym(cpu, plat, "_ZN4FMOD6System13set3DSettingsEfff", coreVa)
emitU32(AArch64Cpu.getW(cpu, 0))

-- Master ChannelGroup, SoundGroup, Built-In DSP + Custom [TERBATAS] DSP
callSym(cpu, plat, "_ZN4FMOD6System21getMasterChannelGroupEPPNS_12ChannelGroupE", coreVa, SCR + 0x30)
local mcgVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x30)
writeCStr(cpu, SCR + 0x40, "sfx_group")
callSym(cpu, plat, "_ZN4FMOD6System16createSoundGroupEPKcPPNS_10SoundGroupE", coreVa, SCR + 0x40, SCR + 0x58)
local sgVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x58)
AArch64Cpu.setS(cpu, 0, f32Bits(0.75))
callSym(cpu, plat, "_ZN4FMOD10SoundGroup9setVolumeEf", sgVa)
emitU32(AArch64Cpu.getW(cpu, 0))

-- Built-in SFXREVERB (23) DSP
callSym(cpu, plat, "_ZN4FMOD6System15createDSPByTypeE13FMOD_DSP_TYPEPPNS_3DSPE", coreVa, 23, SCR + 0x60)
local dspB, _ = AArch64Cpu.loadU64(cpu, SCR + 0x60)
callSym(cpu, plat, "_ZN4FMOD14ChannelControl6addDSPEiPNS_3DSPE", mcgVa, 0, dspB)
AArch64Cpu.setS(cpu, 0, f32Bits(1200.0))
callSym(cpu, plat, "_ZN4FMOD3DSP17setParameterFloatEif", dspB, 0)
callSym(cpu, plat, "_ZN4FMOD3DSP17getParameterFloatEiPfPci", dspB, 0, SCR + 0x68, 0, 0)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x68))
callSym(cpu, plat, "_ZN4FMOD3DSP15setParameterIntEii", dspB, 1, 3)
callSym(cpu, plat, "_ZN4FMOD3DSP9setBypassEb", dspB, 0)
callSym(cpu, plat, "_ZN4FMOD3DSP9setActiveEb", dspB, 1)
callSym(cpu, plat, "_ZN4FMOD3DSP7getTypeEP13FMOD_DSP_TYPE", dspB, SCR + 0x6C)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x6C))

-- Negative Proof #7: Custom FMOD_DSP_DESCRIPTION -> tagged [TERBATAS] (flag 1)
AArch64Cpu.storeU32(cpu, SCR + 0x100, 0x00020222)
writeCStr(cpu, SCR + 0x104, "sky_custom_dsp")
callSym(cpu, plat, "_ZN4FMOD6System9createDSPEPK20FMOD_DSP_DESCRIPTIONPPNS_3DSPE", coreVa, SCR + 0x100, SCR + 0x70)
local dspC, _ = AArch64Cpu.loadU64(cpu, SCR + 0x70)
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(fm.terbatasCustomDspCount)

-- ChannelControl pitch & 3D level
AArch64Cpu.setS(cpu, 0, f32Bits(1.25))
callSym(cpu, plat, "_ZN4FMOD14ChannelControl8setPitchEf", mcgVa)
AArch64Cpu.setS(cpu, 0, f32Bits(0.5))
callSym(cpu, plat, "_ZN4FMOD14ChannelControl10set3DLevelEf", mcgVa)
callSym(cpu, plat, "_ZN4FMOD14ChannelControl10get3DLevelEPf", mcgVa, SCR + 0x78)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x78))

-- Negative Proof #5: NaN & Inf in S0 -> FMOD_ERR_INVALID_FLOAT (29)
AArch64Cpu.setS(cpu, 0, 0x7FC00000) -- qNaN
callSym(cpu, plat, "_ZN4FMOD10SoundGroup9setVolumeEf", sgVa)
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.setS(cpu, 0, 0x7F800000) -- +Inf
callSym(cpu, plat, "_ZN4FMOD3DSP17setParameterFloatEif", dspB, 0)
emitU32(AArch64Cpu.getW(cpu, 0))

-- Exact struct output sizes with stack-frame canaries: getCPUUsage (4B + 24B) & getBufferUsage (40B)
emitTag("STRUCTS")
AArch64Cpu.storeU32(cpu, SCR + 0x204, 0xCAFEBABE) -- canary right after 4B studio usage
AArch64Cpu.storeU32(cpu, SCR + 0x228, 0xDEADBEEF) -- canary right after 24B core usage (0x210..0x227)
callSym(cpu, plat, "_ZNK4FMOD6Studio6System11getCPUUsageEP21FMOD_STUDIO_CPU_USAGEP14FMOD_CPU_USAGE", sysVa, SCR + 0x200, SCR + 0x210)
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x204))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x228))

AArch64Cpu.storeU32(cpu, SCR + 0x268, 0x13579BDF) -- canary right after 40B buffer usage (0x240..0x267)
callSym(cpu, plat, "_ZNK4FMOD6Studio6System14getBufferUsageEP24FMOD_STUDIO_BUFFER_USAGE", sysVa, SCR + 0x240)
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x248))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x268))

callSym(cpu, plat, "FMOD_Memory_GetStats", SCR + 0x270, SCR + 0x274, 0)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x270))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x274))

-- FMOD_Studio_ParseID valid & Negative Proof #6 malformed
writeCStr(cpu, SCR + 0x280, "{11223344-5566-7788-99aa-bbccddeeff00}")
callSym(cpu, plat, "FMOD_Studio_ParseID", SCR + 0x280, SCR + 0x2C0)
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x2C0))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x2C4))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x2C8))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x2CC))

writeCStr(cpu, SCR + 0x2E0, "not-a-valid-guid")
callSym(cpu, plat, "FMOD_Studio_ParseID", SCR + 0x2E0, SCR + 0x2C0)
emitU32(AArch64Cpu.getW(cpu, 0))

-- Listener 48B attributes
local LA = SCR + 0x300
local lVals = { 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0 }
for i = 1, 12 do
	AArch64Cpu.storeU32(cpu, LA + (i - 1) * 4, f32Bits(lVals[i]))
end
callSym(cpu, plat, "_ZN4FMOD6Studio6System21setListenerAttributesEiPK18FMOD_3D_ATTRIBUTESPK11FMOD_VECTOR", sysVa, 0, LA, 0)
emitU32(AArch64Cpu.getW(cpu, 0))

-- Negative Proof #1: Missing .bank via loadBankCustom -> FMOD_ERR_FILE_NOTFOUND (18) & *bankOut == 0
emitTag("BANK_ENOENT")
local BI = SCR + 0x380
AArch64Cpu.storeU32(cpu, BI + 0x00, 0x38) -- size = 56
AArch64Cpu.storeU64(cpu, BI + 0x08, 0, 0)
AArch64Cpu.storeU32(cpu, BI + 0x10, 0)
AArch64Cpu.storeU64(cpu, BI + 0x18, CB_OPEN_ENOENT, 0)
AArch64Cpu.storeU64(cpu, BI + 0x20, CB_CLOSE_MEM, 0)
AArch64Cpu.storeU64(cpu, BI + 0x28, CB_READ_MEM, 0)
AArch64Cpu.storeU64(cpu, BI + 0x30, CB_SEEK_MEM, 0)
AArch64Cpu.storeU64(cpu, SCR + 0x3F0, 0x11223344, 0)
callSym(cpu, plat, "_ZN4FMOD6Studio6System14loadBankCustomEPK21FMOD_STUDIO_BANK_INFOjPPNS0_4BankE", sysVa, BI, 0, SCR + 0x3F0)
emitU32(AArch64Cpu.getW(cpu, 0))
local bnLo, bnHi = AArch64Cpu.loadU64(cpu, SCR + 0x3F0)
emitU64(bnLo, bnHi)

-- Snapshot stream before structural test bank load (Negative Proof #8: failed bank -> 0 AudioPlayers)
local failStream = FmodRecorder.serializeStream(fm)
local failSink = Adapter.newHeadlessSink()
local failSummary = Adapter.replayAudioStream(failStream, failSink.sink, nil)
emitU32(failSummary.audioPlayerCount)
emitU32(failSummary.failedBankLoadCount)

-- Structural unit-test bank `"TGBK0001"` callback round-trip (strictly in tests/)
emitTag("BANK_STRUCT")
local payload = buildStructuralTestBankPayload()
local UD_VA = SCR + 0x500
AArch64Cpu.storeU32(cpu, UD_VA + 0, #payload)
AArch64Cpu.storeU32(cpu, UD_VA + 8, 0)
writeBytes(cpu, UD_VA + 16, payload)

AArch64Cpu.storeU32(cpu, BI + 0x00, 0x38)
AArch64Cpu.storeU64(cpu, BI + 0x08, UD_VA, 0)
AArch64Cpu.storeU32(cpu, BI + 0x10, 0) -- pass pointer directly (in-place cursor)
AArch64Cpu.storeU64(cpu, BI + 0x18, CB_OPEN_MEM, 0)
AArch64Cpu.storeU64(cpu, BI + 0x20, CB_CLOSE_MEM, 0)
AArch64Cpu.storeU64(cpu, BI + 0x28, CB_READ_MEM, 0)
AArch64Cpu.storeU64(cpu, BI + 0x30, CB_SEEK_MEM, 0)
callSym(cpu, plat, "_ZN4FMOD6Studio6System14loadBankCustomEPK21FMOD_STUDIO_BANK_INFOjPPNS0_4BankE", sysVa, BI, 0, SCR + 0x3F8)
emitU32(AArch64Cpu.getW(cpu, 0))
local bankVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x3F8)
emitU32(bankVa)

callSym(cpu, plat, "_ZNK4FMOD6Studio4Bank15getLoadingStateEP25FMOD_STUDIO_LOADING_STATE", bankVa, SCR + 0x400)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x400))
callSym(cpu, plat, "_ZNK4FMOD6Studio4Bank7getPathEPciPi", bankVa, SCR + 0x410, 64, SCR + 0x404)
emitStr(readCStr(cpu, SCR + 0x410))
callSym(cpu, plat, "_ZNK4FMOD6Studio4Bank13getEventCountEPi", bankVa, SCR + 0x408)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x408))
callSym(cpu, plat, "_ZNK4FMOD6Studio4Bank12getEventListEPPNS0_16EventDescriptionEiPi", bankVa, SCR + 0x450, 4, SCR + 0x40C)
local edVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x450)
local edId = fm.handles[edVa].id
callSym(cpu, plat, "_ZNK4FMOD6Studio16EventDescription7getPathEPciPi", edVa, SCR + 0x460, 64, SCR + 0x458)
emitStr(readCStr(cpu, SCR + 0x460))
callSym(cpu, plat, "_ZNK4FMOD6Studio16EventDescription9getLengthEPi", edVa, SCR + 0x4A0)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x4A0))
callSym(cpu, plat, "_ZNK4FMOD6Studio16EventDescription30getParameterDescriptionByIndexEiP33FMOD_STUDIO_PARAMETER_DESCRIPTION", edVa, 0, SCR + 0x4B0)
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x4B0 + 0x08))
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x4B0 + 0x0C))

-- Bus & VCA lookup + Negative Proof #3 (`isValid`)
writeCStr(cpu, SCR + 0x800, "{aabbccdd-1122-3344-5566-778899aabbcc}")
callSym(cpu, plat, "FMOD_Studio_ParseID", SCR + 0x800, SCR + 0x830)
callSym(cpu, plat, "_ZNK4FMOD6Studio6System10getBusByIDEPK9FMOD_GUIDPPNS0_3BusE", sysVa, SCR + 0x830, SCR + 0x840)
local busVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x840)
callSym(cpu, plat, "_ZNK4FMOD6Studio3Bus7isValidEv", busVa)
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.setS(cpu, 0, f32Bits(0.8))
callSym(cpu, plat, "_ZN4FMOD6Studio3Bus9setVolumeEf", busVa)

writeCStr(cpu, SCR + 0x850, "{10203040-5060-7080-0102-030405060708}")
callSym(cpu, plat, "FMOD_Studio_ParseID", SCR + 0x850, SCR + 0x880)
callSym(cpu, plat, "_ZNK4FMOD6Studio6System10getVCAByIDEPK9FMOD_GUIDPPNS0_3VCAE", sysVa, SCR + 0x880, SCR + 0x890)
local vcaVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x890)
AArch64Cpu.setS(cpu, 0, f32Bits(0.9))
callSym(cpu, plat, "_ZN4FMOD6Studio3VCA9setVolumeEf", vcaVa)

-- EventInstance create -> setParameterByID (X1 packed 8B + S0) -> start -> update -> stop -> release
callSym(cpu, plat, "_ZNK4FMOD6Studio16EventDescription14createInstanceEPPNS0_13EventInstanceE", edVa, SCR + 0x8A0)
local instVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x8A0)
callSym(cpu, plat, "_ZNK4FMOD6Studio13EventInstance7isValidEv", instVa)
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.setX(cpu, 0, instVa, 0)
AArch64Cpu.setX(cpu, 1, 0x00000011, 0x00000022)
AArch64Cpu.setS(cpu, 0, f32Bits(0.65))
AArch64Cpu.setW(cpu, 2, 1)
PlatformBridge.callSymbol(cpu, plat, "_ZN4FMOD6Studio13EventInstance16setParameterByIDE24FMOD_STUDIO_PARAMETER_IDfb")
AArch64Cpu.setX(cpu, 0, instVa, 0)
AArch64Cpu.setX(cpu, 1, 0x00000011, 0x00000022)
AArch64Cpu.setX(cpu, 2, SCR + 0x8B0, 0)
AArch64Cpu.setX(cpu, 3, SCR + 0x8B4, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNK4FMOD6Studio13EventInstance16getParameterByIDE24FMOD_STUDIO_PARAMETER_IDPfS3_")
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x8B0))

AArch64Cpu.setS(cpu, 0, f32Bits(0.85))
callSym(cpu, plat, "_ZN4FMOD6Studio13EventInstance9setVolumeEf", instVa)
AArch64Cpu.setS(cpu, 0, f32Bits(1.1))
callSym(cpu, plat, "_ZN4FMOD6Studio13EventInstance8setPitchEf", instVa)
callSym(cpu, plat, "_ZN4FMOD6Studio13EventInstance15set3DAttributesEPK18FMOD_3D_ATTRIBUTES", instVa, LA)
callSym(cpu, plat, "_ZN4FMOD6Studio13EventInstance19setTimelinePositionEi", instVa, 250)
callSym(cpu, plat, "_ZN4FMOD6Studio13EventInstance5startEv", instVa)
callSym(cpu, plat, "_ZN4FMOD6Studio6System6updateEv", sysVa)
callSym(cpu, plat, "_ZN4FMOD14ChannelControl11getDSPClockEPyS1_", mcgVa, SCR + 0x8C0, SCR + 0x8C8)
local clkLo, _ = AArch64Cpu.loadU64(cpu, SCR + 0x8C0)
emitU32(clkLo)
callSym(cpu, plat, "_ZN4FMOD6Studio13EventInstance4stopE21FMOD_STUDIO_STOP_MODE", instVa, 0)
callSym(cpu, plat, "_ZN4FMOD6Studio13EventInstance7releaseEv", instVa)
-- Negative Proof #2 & #3: released handle -> isValid()==0, start() -> FMOD_ERR_INVALID_HANDLE (30)
callSym(cpu, plat, "_ZNK4FMOD6Studio13EventInstance7isValidEv", instVa)
emitU32(AArch64Cpu.getW(cpu, 0))
callSym(cpu, plat, "_ZN4FMOD6Studio13EventInstance5startEv", instVa)
emitU32(AArch64Cpu.getW(cpu, 0))
callSym(cpu, plat, "_ZN4FMOD6Studio13EventInstance5startEv", 0)
emitU32(AArch64Cpu.getW(cpu, 0))

callSym(cpu, plat, "_ZN4FMOD3DSP7releaseEv", dspB)
callSym(cpu, plat, "_ZN4FMOD3DSP7releaseEv", dspC)
callSym(cpu, plat, "_ZN4FMOD6Studio4Bank6unloadEv", bankVa)
callSym(cpu, plat, "_ZNK4FMOD6Studio3Bus7isValidEv", busVa)
emitU32(AArch64Cpu.getW(cpu, 0))

local audStream = FmodRecorder.serializeStream(fm)
emitTag("SKYAUD01")
emitBuf(audStream)

-- ============================================================================
-- 3. Headless RobloxAudioInputAdapter Replay (Empty + Unmapped + Mapped)
-- ============================================================================
emitTag("ROBLOX_ADAPTER")
-- Negative Proof #8: empty SKYAUD01 stream -> 0 AudioPlayer instances
local emptyAud = FmodRecorder.serializeStream(FmodRecorder.new())
local emptySink = Adapter.newHeadlessSink()
local emptySum = Adapter.replayAudioStream(emptyAud, emptySink.sink, nil)
emitU32(emptySum.audioPlayerCount)
emitU32(emptySink.digestFnv1a)

-- Full stream unmapped -> STILL 0 AudioPlayers!
local unmapSink = Adapter.newHeadlessSink()
local unmapSum = Adapter.replayAudioStream(audStream, unmapSink.sink, nil)
emitU32(unmapSum.audioPlayerCount)
emitU32(unmapSum.builtInDspCount)
emitU32(unmapSum.terbatasCustomDspCount)
emitU32(if unmapSum.customFmodDspAvailable then 1 else 0)
emitU32(unmapSink.digestFnv1a)

-- Full stream with explicit test content ID -> 1 AudioPlayer (AutoLoad=false), play & stop replayed
local mapSink = Adapter.newHeadlessSink()
local mapSum = Adapter.replayAudioStream(audStream, mapSink.sink, { [edId] = "rbxassetid://99900001" })
emitU32(mapSum.audioPlayerCount)
emitU32(mapSum.playEventCount)
emitU32(mapSum.stopEventCount)
emitU32(mapSink.digestFnv1a)

-- ============================================================================
-- 4. AInputQueue + ALooper (ALOOPER_ID_INPUT=2) + translateHostInput + SKYINP01
-- ============================================================================
emitTag("INPUT")
callSym(cpu, plat, "ALooper_prepare", 0)
local looperVa, _ = AArch64Cpu.getX(cpu, 0)
local qVa = AndroidInput.createQueue(inp)
callSym(cpu, plat, "AInputQueue_attachLooper", qVa, looperVa, AndroidInput.ALOOPER_ID_INPUT, 0, SCR + 0x900)

-- Negative Proof #9: empty AInputQueue_getEvent -> -11 (-EAGAIN) without clobbering *outEvent
AArch64Cpu.storeU64(cpu, SCR + 0x910, 0x11223344, 0xDEADBEEF)
callSym(cpu, plat, "AInputQueue_getEvent", qVa, SCR + 0x910)
emitU32(AArch64Cpu.getW(cpu, 0))
local cLo, cHi = AArch64Cpu.loadU64(cpu, SCR + 0x910)
emitU64(cLo, cHi)

-- Translate host Touch + Keyboard Escape descriptors and enqueue onto AInputQueue
local tTouch = Adapter.translateHostInput({
	inputType = "Touch",
	inputState = "Begin",
	pointerId = 3,
	activePointers = 1,
	x = 640.0,
	y = 360.0,
})
local tKey = Adapter.translateHostInput({
	inputType = "Keyboard",
	inputState = "Begin",
	pointerId = 0,
	x = 0.0,
	y = 0.0,
	keyCode = "Escape",
})
emitU32(tTouch.androidAction); emitU32(tTouch.xBits); emitU32(tTouch.yBits)
emitU32(tKey.source); emitU32(tKey.codeOrPointer)

AndroidInput.enqueueEvent(inp, cpu, qVa, tTouch.eventType, tTouch.androidAction, tTouch.codeOrPointer, tTouch.xBits, tTouch.yBits, false)
AndroidInput.enqueueEvent(inp, cpu, qVa, tKey.eventType, tKey.androidAction, tKey.codeOrPointer, 0, 0, true)

-- ALooper_pollOnce wakes with ALOOPER_ID_INPUT = 2 & outData = SCR + 0x900
callSym(cpu, plat, "ALooper_pollOnce", 0, SCR + 0x920, SCR + 0x924, SCR + 0x928)
emitU32(AArch64Cpu.getW(cpu, 0))
local odLo, _ = AArch64Cpu.loadU64(cpu, SCR + 0x928)
emitU32(odLo)

-- Drain both events via AInputQueue_getEvent -> getType -> preDispatch -> finishEvent
for _ = 1, 2 do
	callSym(cpu, plat, "AInputQueue_getEvent", qVa, SCR + 0x930)
	emitU32(AArch64Cpu.getW(cpu, 0))
	local evVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x930)
	callSym(cpu, plat, "AInputEvent_getType", evVa)
	emitU32(AArch64Cpu.getW(cpu, 0))
	callSym(cpu, plat, "AInputQueue_preDispatchEvent", qVa, evVa)
	emitU32(AArch64Cpu.getW(cpu, 0))
	callSym(cpu, plat, "AInputQueue_finishEvent", qVa, evVa, 1)
end
callSym(cpu, plat, "AInputQueue_detachLooper", qVa)

local inpStream = AndroidInput.serializeStream(inp)
emitTag("SKYINP01")
emitBuf(inpStream)

-- ============================================================================
-- 5. Android Bionic LP64 80-byte `mallinfo` (X8 indirect struct return + canary)
-- ============================================================================
emitTag("MALLINFO")
AArch64Cpu.setX(cpu, 0, 1024, 0)
AArch64Cpu.callHeapHle(cpu, "malloc")
local p1Lo, _ = AArch64Cpu.getX(cpu, 0)
AArch64Cpu.setX(cpu, 0, 2048, 0)
AArch64Cpu.callHeapHle(cpu, "malloc")
AArch64Cpu.setX(cpu, 0, p1Lo, 0)
AArch64Cpu.callHeapHle(cpu, "free")

local MI_VA = SCR + 0xA00
AArch64Cpu.storeU32(cpu, MI_VA + 0x50, 0x55AA66BB) -- post-80B canary
AArch64Cpu.setX(cpu, 8, MI_VA, 0)
PlatformBridge.callSymbol(cpu, plat, "mallinfo")
for off = 0, 72, 8 do
	local lo, hi = AArch64Cpu.loadU64(cpu, MI_VA + off)
	emitU64(lo, hi)
end
emitU32(AArch64Cpu.loadU32(cpu, MI_VA + 0x50))

local fullStr = table.concat(parts)
local outBuf = buffer.create(#fullStr)
buffer.writestring(outBuf, 0, fullStr)
return outBuf
