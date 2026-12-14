--!strict
--!native
--!optimize 2

--[[
	src/platform/fmod_recorder.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	custom_fmod_dsp_available = false (`[TERBATAS]`: published Roblox servers cannot execute raw
	FMOD `.bank`/FSB5 binary containers or custom C++ `FMOD_DSP_DESCRIPTION` callbacks).

	Session 43 Layer-5 deterministic FMOD 2.02.22 (`FMOD_VERSION = 0x00020222`) Studio + Core
	127-PLT command-stream recorder (`68` `libfmodstudio.so` + `59` `libfmod.so` = `127/127`).
	Emits canonical `"SKYAUD01"` binary stream (`20 B` header + 4-byte-aligned records).
	Mirrored 100% bit-for-bit in `tools/platform_layer5_twin.py`.

	ZERO synthetic `.bank`/FSB5 assets embedded or mounted! Missing `.bank` lookups return
	real `FMOD_ERR_FILE_NOTFOUND` (`18` / `0x12`) with `*bankOut = 0`.
	`loadBankCustom` (`0x02C4C7E0`) runs guest callbacks via reserved continuation trampolines
	(`0x7F101400..0x7F101410`) with ZERO direct `UopVm` import and ZERO edits to `src/vm/**`.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local ErrnoDefs = require("./errno_defs")

type CpuState = AArch64Cpu.CpuState

-- Exact FMOD 2.02.22 `FMOD_RESULT` codes (verified against `0x005A83E4` PIC table)
local FMOD_OK = 0
local FMOD_ERR_FILE_EOF = 16
local FMOD_ERR_FILE_NOTFOUND = 18
local FMOD_ERR_INVALID_FLOAT = 29
local FMOD_ERR_INVALID_HANDLE = 30
local FMOD_ERR_INVALID_PARAM = 31
local FMOD_ERR_TRUNCATED = 52
local FMOD_ERR_UNINITIALIZED = 67
local FMOD_ERR_EVENT_NOTFOUND = 74
local FMOD_ERR_STUDIO_UNINITIALIZED = 75
local FMOD_ERR_INVALID_STRING = 77

local FMOD_VERSION = 0x00020222
local FMOD_STUDIO_LOADING_STATE_UNLOADED = 2
local FMOD_STUDIO_LOADING_STATE_LOADED = 3
local FMOD_STUDIO_BANK_INFO_SIZE = 0x38 -- 56 bytes on LP64 AArch64
local FLAG_TERBATAS = 1
local ONE_F32_BITS = 0x3F800000
local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193

-- Scratch sub-layout inside `ErrnoDefs.FMOD_CB_SCRATCH_BASE` (`0x7FFD7800..0x7FFD7FFF`, 2 KiB)
local SCR_FILESIZE_VA = ErrnoDefs.FMOD_CB_SCRATCH_BASE + 0x000
local SCR_HANDLE_VA = ErrnoDefs.FMOD_CB_SCRATCH_BASE + 0x008
local SCR_BYTESREAD_VA = ErrnoDefs.FMOD_CB_SCRATCH_BASE + 0x010
local SCR_USERDATA_VA = ErrnoDefs.FMOD_CB_SCRATCH_BASE + 0x020
local SCR_USERDATA_MAX = 0x200 -- 512 B
local SCR_READBUF_VA = ErrnoDefs.FMOD_CB_SCRATCH_BASE + 0x220
local SCR_READBUF_CAP = 0x400 -- 1024 B
local SCR_STRPOOL_BASE = ErrnoDefs.FMOD_CB_SCRATCH_BASE + 0x620
local SCR_STRPOOL_LIMIT = ErrnoDefs.FMOD_CB_SCRATCH_BASE + 0x800 -- 480 B
local MAX_BANK_STREAM_BYTES = 65536
local MAX_BANK_CAPTURE_BYTES = 4096

-- Canonical `"SKYAUD01"` opcodes (shared with `roblox_audio_input_adapter.luau` & Python twin)
local OP_SYS_CREATE = 0x0001
local OP_SYS_INIT = 0x0002
local OP_SYS_UPDATE = 0x0003
local OP_SYS_RELEASE = 0x0004
local OP_SYS_MIXER_SUSPEND = 0x0005
local OP_SYS_MIXER_RESUME = 0x0006
local OP_SYS_3D_SETTINGS = 0x0007
local OP_SYS_PARAM_BY_ID = 0x0008
local OP_SYS_SET_DRIVER = 0x0009
local OP_SYS_REVERB = 0x000A
local OP_BANK_LOAD_CUSTOM = 0x0010
local OP_BANK_LOAD_FAILED = 0x0011
local OP_BANK_UNLOAD = 0x0012
local OP_BUS_SET_VOLUME = 0x0020
local OP_VCA_SET_VOLUME = 0x0021
local OP_SGRP_SET_VOLUME = 0x0022
local OP_SGRP_STOP = 0x0023
local OP_CHCTL_SET_PITCH = 0x0024
local OP_CHCTL_SET_3DLEVEL = 0x0025
local OP_CHCTL_ADD_DSP = 0x0026
local OP_INST_CREATE = 0x0030
local OP_INST_START = 0x0031
local OP_INST_STOP = 0x0032
local OP_INST_SET_PAUSED = 0x0033
local OP_INST_KEYOFF = 0x0034
local OP_INST_RELEASE = 0x0035
local OP_INST_SET_VOLUME = 0x0036
local OP_INST_SET_PITCH = 0x0037
local OP_INST_SET_PARAM_ID = 0x0038
local OP_INST_SET_REVERB = 0x0039
local OP_INST_SET_PROP = 0x003A
local OP_INST_SET_TIMELINE = 0x003B
local OP_INST_SET_CB = 0x003C
local OP_INST_3D_ATTR = 0x0040
local OP_LISTENER_ATTR = 0x0041
local OP_DSP_CREATE_CUSTOM = 0x0050
local OP_DSP_CREATE_TYPE = 0x0051
local OP_DSP_SET_BYPASS = 0x0052
local OP_DSP_SET_ACTIVE = 0x0053
local OP_DSP_SET_PARAM_F = 0x0054
local OP_DSP_RELEASE = 0x0055
local OP_DSP_SET_PARAM_I = 0x0056
local OP_DSP_SET_METERING = 0x0057
local OP_SOUND_CREATE = 0x0060
local OP_SOUND_RELEASE = 0x0061
local OP_SGRP_CREATE = 0x0062
local OP_DESC_SAMPLE_LOAD = 0x0063
local OP_DESC_SAMPLE_UNLOAD = 0x0064
local OP_MEM_INIT = 0x0070
local OP_DBG_INIT = 0x0071
local OP_THREAD_ATTR = 0x0072

export type ParamDescRec = {
	name: string,
	nameVa: number,
	id1: number,
	id2: number,
	minBits: number,
	maxBits: number,
	defBits: number,
	ptype: number,
	flags: number,
	guidKey: string,
}

export type FmodHandle = {
	id: number,
	va: number,
	kind: string, -- "StudioSystem"|"CoreSystem"|"Bank"|"EventDescription"|"EventInstance"|"Bus"|"VCA"|"ChannelGroup"|"SoundGroup"|"Sound"|"DSP"
	alive: boolean,
	ownerSysId: number,
	-- Common / subclass fields
	initialized: boolean,
	pairedId: number,
	masterCgVa: number,
	defaultSgVa: number,
	sampleRate: number,
	speakerMode: number,
	numRawSpeakers: number,
	dspBufLen: number,
	dspNumBufs: number,
	streamBufSize: number,
	streamBufType: number,
	softwareChannels: number,
	numListeners: number,
	driverIdx: number,
	mixerSuspended: boolean,
	userDataLo: number,
	userDataHi: number,
	cbRva: number,
	cbMask: number,
	updateCount: number,
	dspClockLo: number,
	-- String / GUID metadata
	name: string,
	guidBytes: buffer?,
	guidKey: string,
	-- Scalar f32 bits / ints / bools
	volBits: number,
	pitchBits: number,
	level3dBits: number,
	paused: boolean,
	started: boolean,
	timelineMs: number,
	lengthMs: number,
	minDistBits: number,
	maxDistBits: number,
	is3D: boolean,
	isSnapshot: boolean,
	isOneshot: boolean,
	loadingState: number,
	sampleLoadingState: number,
	bankByteLen: number,
	bankFnv1a: number,
	isTerbatasRawBank: boolean,
	maxAudible: number,
	maxAudibleBehavior: number,
	dspType: number,
	dspBypass: boolean,
	dspActive: boolean,
	dspIsCustom: boolean,
	dspMeterIn: boolean,
	dspMeterOut: boolean,
	dspParamsF: { [number]: number },
	dspParamsI: { [number]: number },
	reverbLevels: { [number]: number },
	props: { [number]: number },
	paramsById: { [string]: number },
	attr3d: { number }, -- 12 u32 f32 bits
	-- Containers
	dsps: { number }, -- DSP handle VAs
	childGroups: { number },
	bankVas: { number },
	eventDescVas: { number },
	instanceVas: { number },
	paramDescs: { ParamDescRec },
	busByGuid: { [string]: number },
	vcaByGuid: { [string]: number },
	globalParamByName: { [string]: ParamDescRec },
	soundGroupVa: number,
	channelGroupVa: number,
	ownerDescVa: number,
	ownerBankVa: number,
}

export type AudioRecord = {
	opcode: number,
	flags: number,
	payload: buffer,
}

type SavedCalleeCtx = {
	xLo: { number },
	xHi: { number },
	spLo: number,
	spHi: number,
	q0: { number },
	q1: { number },
	q2: { number },
	q3: { number },
	lrLo: number,
	lrHi: number,
}

type BankCbFrame = {
	sysVa: number,
	sysId: number,
	flags: number,
	bankOutVa: number,
	userdataVa: number,
	openCb: number,
	closeCb: number,
	readCb: number,
	seekCb: number,
	stage: string, -- "OPEN"|"SEEK"|"READ"|"CLOSE"|"DONE"
	fileSize: number,
	fileHandleLo: number,
	fileHandleHi: number,
	totalRead: number,
	streamFnv1a: number,
	captured: { number },
	result: number,
	saved: SavedCalleeCtx,
}

export type FmodState = {
	nextHandleId: number,
	handles: { [number]: FmodHandle },
	handlesById: { [number]: FmodHandle },
	records: { AudioRecord },
	rollingFnv1a: number,
	memCurrent: number,
	memPeak: number,
	memPoolSize: number,
	debugFlags: number,
	debugMode: number,
	strPoolCursor: number,
	strIntern: { [string]: number },
	terbatasCustomDspCount: number,
	terbatasRawBankCount: number,
	failedBankLoadCount: number,
	loadedBankCount: number,
	bankCbStack: { BankCbFrame },
	customFmodDspAvailable: boolean,
}

local FmodRecorder = {}
FmodRecorder.FMOD_VERSION = FMOD_VERSION
FmodRecorder.FMOD_OK = FMOD_OK
FmodRecorder.FMOD_ERR_FILE_NOTFOUND = FMOD_ERR_FILE_NOTFOUND
FmodRecorder.FMOD_ERR_INVALID_FLOAT = FMOD_ERR_INVALID_FLOAT
FmodRecorder.FMOD_ERR_INVALID_HANDLE = FMOD_ERR_INVALID_HANDLE
FmodRecorder.FMOD_ERR_INVALID_PARAM = FMOD_ERR_INVALID_PARAM
FmodRecorder.FMOD_ERR_UNINITIALIZED = FMOD_ERR_UNINITIALIZED
FmodRecorder.FMOD_ERR_EVENT_NOTFOUND = FMOD_ERR_EVENT_NOTFOUND
FmodRecorder.FMOD_ERR_STUDIO_UNINITIALIZED = FMOD_ERR_STUDIO_UNINITIALIZED
FmodRecorder.FMOD_ERR_INVALID_STRING = FMOD_ERR_INVALID_STRING
FmodRecorder.FLAG_TERBATAS = FLAG_TERBATAS
FmodRecorder.CUSTOM_FMOD_DSP_AVAILABLE = false

local function mul32(a: number, b: number): number
	local ah = bit32.rshift(a, 16)
	local al = bit32.band(a, 0xFFFF)
	local bh = bit32.rshift(b, 16)
	local bl = bit32.band(b, 0xFFFF)
	local lo = al * bl
	local mid = bit32.band(ah * bl + al * bh, 0xFFFF)
	return bit32.band(lo + bit32.lshift(mid, 16), 0xFFFFFFFF)
end

local function fnvByte(h: number, b: number): number
	return mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
end

local function fnvU16(h: number, v: number): number
	h = fnvByte(h, v)
	return fnvByte(h, bit32.rshift(v, 8))
end

local function fnvU32(h: number, v: number): number
	h = fnvByte(h, v)
	h = fnvByte(h, bit32.rshift(v, 8))
	h = fnvByte(h, bit32.rshift(v, 16))
	return fnvByte(h, bit32.rshift(v, 24))
end

local function isFiniteF32Bits(bits: number): boolean
	return bit32.band(bit32.rshift(bits, 23), 0xFF) ~= 0xFF
end

local function packU32s(vals: { number }): buffer
	local n = #vals
	local b = buffer.create(n * 4)
	for i = 1, n do
		buffer.writeu32(b, (i - 1) * 4, bit32.band(vals[i], 0xFFFFFFFF))
	end
	return b
end

local function appendRec(st: FmodState, opcode: number, flags: number, payload: buffer)
	local plen = buffer.len(payload)
	local h = st.rollingFnv1a
	h = fnvU16(h, opcode)
	h = fnvU16(h, flags)
	h = fnvU32(h, plen)
	for i = 0, plen - 1 do
		h = fnvByte(h, buffer.readu8(payload, i))
	end
	st.rollingFnv1a = h
	table.insert(st.records, { opcode = opcode, flags = flags, payload = payload })
end

local function bumpMem(st: FmodState, delta: number)
	st.memCurrent += delta
	if st.memCurrent < 0 then
		st.memCurrent = 0
	end
	if st.memCurrent > st.memPeak then
		st.memPeak = st.memCurrent
	end
end

local function defaultAttr3d(): { number }
	-- pos=(0,0,0), vel=(0,0,0), forward=(0,0,1), up=(0,1,0)
	return { 0, 0, 0, 0, 0, 0, 0, 0, ONE_F32_BITS, 0, ONE_F32_BITS, 0 }
end

local function allocHandle(st: FmodState, kind: string, ownerSysId: number, memCost: number): FmodHandle
	local id = st.nextHandleId
	st.nextHandleId = id + 1
	local va = ErrnoDefs.FMOD_HANDLE_BASE + id * 16
	local rec: FmodHandle = {
		id = id,
		va = va,
		kind = kind,
		alive = true,
		ownerSysId = ownerSysId,
		initialized = false,
		pairedId = 0,
		masterCgVa = 0,
		defaultSgVa = 0,
		sampleRate = 48000,
		speakerMode = 3, -- FMOD_SPEAKERMODE_STEREO
		numRawSpeakers = 2,
		dspBufLen = 1024,
		dspNumBufs = 4,
		streamBufSize = 16384,
		streamBufType = 1, -- FMOD_TIMEUNIT_MS
		softwareChannels = 64,
		numListeners = 1,
		driverIdx = 0,
		mixerSuspended = false,
		userDataLo = 0,
		userDataHi = 0,
		cbRva = 0,
		cbMask = 0,
		updateCount = 0,
		dspClockLo = 0,
		name = "",
		guidBytes = nil,
		guidKey = "",
		volBits = ONE_F32_BITS,
		pitchBits = ONE_F32_BITS,
		level3dBits = ONE_F32_BITS,
		paused = false,
		started = false,
		timelineMs = 0,
		lengthMs = 0,
		minDistBits = ONE_F32_BITS,
		maxDistBits = 0x41A00000, -- 20.0f
		is3D = false,
		isSnapshot = false,
		isOneshot = true,
		loadingState = FMOD_STUDIO_LOADING_STATE_UNLOADED,
		sampleLoadingState = FMOD_STUDIO_LOADING_STATE_UNLOADED,
		bankByteLen = 0,
		bankFnv1a = FNV1A_OFFSET,
		isTerbatasRawBank = false,
		maxAudible = -1,
		maxAudibleBehavior = 0,
		dspType = 0,
		dspBypass = false,
		dspActive = true,
		dspIsCustom = false,
		dspMeterIn = false,
		dspMeterOut = false,
		dspParamsF = {},
		dspParamsI = {},
		reverbLevels = {},
		props = {},
		paramsById = {},
		attr3d = defaultAttr3d(),
		dsps = {},
		childGroups = {},
		bankVas = {},
		eventDescVas = {},
		instanceVas = {},
		paramDescs = {},
		busByGuid = {},
		vcaByGuid = {},
		globalParamByName = {},
		soundGroupVa = 0,
		channelGroupVa = 0,
		ownerDescVa = 0,
		ownerBankVa = 0,
	}
	st.handles[va] = rec
	st.handlesById[id] = rec
	bumpMem(st, memCost)
	return rec
end

local function getHandle(st: FmodState, lo: number, hi: number, kind: string): FmodHandle?
	if hi ~= 0 or lo == 0 then
		return nil
	end
	local h = st.handles[bit32.band(lo, 0xFFFFFFFF)]
	if h == nil or not h.alive then
		return nil
	end
	if kind == "ChannelControl" then
		if h.kind ~= "ChannelGroup" then
			return nil
		end
	elseif h.kind ~= kind then
		return nil
	end
	return h
end

local function isStudioInit(st: FmodState, sys: FmodHandle): boolean
	if sys.kind == "StudioSystem" then
		return sys.initialized
	end
	local owner = st.handlesById[sys.ownerSysId]
	return owner ~= nil and owner.alive and owner.initialized
end

local function writeCStrBounded(cpu: CpuState, dstVa: number, cap: number, text: string, retrievedPtrVa: number): number
	local needed = #text + 1
	if retrievedPtrVa ~= 0 then
		AArch64Cpu.storeU32(cpu, retrievedPtrVa, needed)
	end
	if dstVa == 0 or cap <= 0 then
		return if retrievedPtrVa ~= 0 then FMOD_OK else FMOD_ERR_INVALID_PARAM
	end
	local copyN = if #text < cap - 1 then #text else cap - 1
	for i = 1, copyN do
		AArch64Cpu.storeU8(cpu, dstVa + i - 1, string.byte(text, i))
	end
	AArch64Cpu.storeU8(cpu, dstVa + copyN, 0)
	return if needed > cap then FMOD_ERR_TRUNCATED else FMOD_OK
end

local function internGuestStr(st: FmodState, cpu: CpuState, text: string): number
	local existing = st.strIntern[text]
	if existing ~= nil then
		return existing
	end
	local n = #text + 1
	if st.strPoolCursor + n > SCR_STRPOOL_LIMIT then
		return SCR_STRPOOL_BASE
	end
	local va = st.strPoolCursor
	st.strPoolCursor = va + n
	for i = 1, #text do
		AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(text, i))
	end
	AArch64Cpu.storeU8(cpu, va + #text, 0)
	st.strIntern[text] = va
	return va
end

local function hexVal(ch: number): number
	if ch >= 48 and ch <= 57 then
		return ch - 48
	elseif ch >= 65 and ch <= 70 then
		return ch - 55
	elseif ch >= 97 and ch <= 102 then
		return ch - 87
	end
	return -1
end

local function parseHexSlice(s: string, start1: number, count: number): number?
	local acc = 0
	for i = 0, count - 1 do
		local v = hexVal(string.byte(s, start1 + i))
		if v < 0 then
			return nil
		end
		acc = acc * 16 + v
	end
	return acc
end

local function parseGuidString(s: string): buffer?
	-- Canonical FMOD GUID format: `{xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx}` (38 chars)
	if #s ~= 38 then
		return nil
	end
	if string.byte(s, 1) ~= 123 or string.byte(s, 38) ~= 125 then
		return nil
	end
	if string.byte(s, 10) ~= 45 or string.byte(s, 15) ~= 45 or string.byte(s, 20) ~= 45 or string.byte(s, 25) ~= 45 then
		return nil
	end
	local d1 = parseHexSlice(s, 2, 8)
	local d2 = parseHexSlice(s, 11, 4)
	local d3 = parseHexSlice(s, 16, 4)
	if d1 == nil or d2 == nil or d3 == nil then
		return nil
	end
	local out = buffer.create(16)
	buffer.writeu32(out, 0, bit32.band(d1, 0xFFFFFFFF))
	buffer.writeu16(out, 4, bit32.band(d2, 0xFFFF))
	buffer.writeu16(out, 6, bit32.band(d3, 0xFFFF))
	local b0 = parseHexSlice(s, 21, 2)
	local b1 = parseHexSlice(s, 23, 2)
	if b0 == nil or b1 == nil then
		return nil
	end
	buffer.writeu8(out, 8, b0)
	buffer.writeu8(out, 9, b1)
	for k = 0, 5 do
		local bk = parseHexSlice(s, 26 + k * 2, 2)
		if bk == nil then
			return nil
		end
		buffer.writeu8(out, 10 + k, bk)
	end
	return out
end

local function guidKeyFromBuf(b: buffer, off: number): string
	local parts = table.create(16)
	for i = 0, 15 do
		parts[i + 1] = string.format("%02x", buffer.readu8(b, off + i))
	end
	return table.concat(parts)
end

local function readGuidKeyFromGuest(cpu: CpuState, va: number): string
	local parts = table.create(16)
	for i = 0, 15 do
		parts[i + 1] = string.format("%02x", AArch64Cpu.loadU8(cpu, va + i))
	end
	return table.concat(parts)
end

local function writeGuidToGuest(cpu: CpuState, va: number, gb: buffer?)
	for i = 0, 15 do
		AArch64Cpu.storeU8(cpu, va + i, if gb ~= nil then buffer.readu8(gb, i) else 0)
	end
end

local function writeParamDesc56(st: FmodState, cpu: CpuState, dstVa: number, p: ParamDescRec)
	local nva = if p.nameVa ~= 0 then p.nameVa else internGuestStr(st, cpu, p.name)
	p.nameVa = nva
	AArch64Cpu.storeU64(cpu, dstVa + 0x00, nva, 0)
	AArch64Cpu.storeU32(cpu, dstVa + 0x08, p.id1)
	AArch64Cpu.storeU32(cpu, dstVa + 0x0C, p.id2)
	AArch64Cpu.storeU32(cpu, dstVa + 0x10, p.minBits)
	AArch64Cpu.storeU32(cpu, dstVa + 0x14, p.maxBits)
	AArch64Cpu.storeU32(cpu, dstVa + 0x18, p.defBits)
	AArch64Cpu.storeU32(cpu, dstVa + 0x1C, p.ptype)
	AArch64Cpu.storeU32(cpu, dstVa + 0x20, p.flags)
	for i = 0, 15 do
		local hv = if #p.guidKey == 32 then (parseHexSlice(p.guidKey, i * 2 + 1, 2) or 0) else 0
		AArch64Cpu.storeU8(cpu, dstVa + 0x24 + i, hv)
	end
	AArch64Cpu.storeU32(cpu, dstVa + 0x34, 0)
end

local function saveCalleeCtx(cpu: CpuState): SavedCalleeCtx
	local xLo = table.create(11, 0)
	local xHi = table.create(11, 0)
	for i = 1, 11 do
		xLo[i] = cpu.xLo[19 + i] -- X19..X29
		xHi[i] = cpu.xHi[19 + i]
	end
	local q0 = table.create(8, 0)
	local q1 = table.create(8, 0)
	local q2 = table.create(8, 0)
	local q3 = table.create(8, 0)
	for i = 1, 8 do
		q0[i] = cpu.q0[8 + i] -- Q8..Q15
		q1[i] = cpu.q1[8 + i]
		q2[i] = cpu.q2[8 + i]
		q3[i] = cpu.q3[8 + i]
	end
	local lrLo, lrHi = AArch64Cpu.getX(cpu, 30)
	return {
		xLo = xLo,
		xHi = xHi,
		spLo = cpu.spLo,
		spHi = cpu.spHi,
		q0 = q0,
		q1 = q1,
		q2 = q2,
		q3 = q3,
		lrLo = lrLo,
		lrHi = lrHi,
	}
end

local function restoreCalleeCtx(cpu: CpuState, ctx: SavedCalleeCtx)
	for i = 1, 11 do
		cpu.xLo[19 + i] = ctx.xLo[i]
		cpu.xHi[19 + i] = ctx.xHi[i]
	end
	cpu.spLo = ctx.spLo
	cpu.spHi = ctx.spHi
	for i = 1, 8 do
		cpu.q0[8 + i] = ctx.q0[i]
		cpu.q1[8 + i] = ctx.q1[i]
		cpu.q2[8 + i] = ctx.q2[i]
		cpu.q3[8 + i] = ctx.q3[i]
	end
	AArch64Cpu.setX(cpu, 30, ctx.lrLo, ctx.lrHi)
end

-- Parse optional compact structural unit-test bank header `"TGBK0001"` (strictly supplied by `tests/`).
local function populateBankFromCaptured(st: FmodState, sys: FmodHandle, bank: FmodHandle, rawBytes: { number })
	local n = #rawBytes
	if n < 32 then
		bank.isTerbatasRawBank = true
		return
	end
	local buf = buffer.create(n)
	for i = 1, n do
		buffer.writeu8(buf, i - 1, rawBytes[i])
	end
	if buffer.readstring(buf, 0, 8) ~= "TGBK0001" then
		bank.isTerbatasRawBank = true
		return
	end
	local evCnt = math.min(buffer.readu32(buf, 12), 8)
	local busCnt = math.min(buffer.readu32(buf, 16), 4)
	local vcaCnt = math.min(buffer.readu32(buf, 20), 4)
	local gpCnt = math.min(buffer.readu32(buf, 24), 4)
	local pLen = buffer.readu32(buf, 28)
	local off = 32
	if off + pLen > n then
		bank.isTerbatasRawBank = true
		return
	end
	bank.name = if pLen > 0 then buffer.readstring(buf, off, pLen) else ""
	off += bit32.band(pLen + 3, 0xFFFFFFFC)

	local function readParam(): ParamDescRec?
		if off + 28 > n then
			return nil
		end
		local id1 = buffer.readu32(buf, off)
		local id2 = buffer.readu32(buf, off + 4)
		local minB = buffer.readu32(buf, off + 8)
		local maxB = buffer.readu32(buf, off + 12)
		local defB = buffer.readu32(buf, off + 16)
		local ptype = buffer.readu32(buf, off + 20)
		local nlen = buffer.readu32(buf, off + 24)
		off += 28
		if off + nlen > n then
			return nil
		end
		local nm = if nlen > 0 then buffer.readstring(buf, off, nlen) else ""
		off += bit32.band(nlen + 3, 0xFFFFFFFC)
		return {
			name = nm,
			nameVa = 0,
			id1 = id1,
			id2 = id2,
			minBits = minB,
			maxBits = maxB,
			defBits = defB,
			ptype = ptype,
			flags = 0,
			guidKey = string.format("%08x%08x0000000000000000", id1, id2),
		}
	end

	for _ = 1, evCnt do
		if off + 40 > n then
			break
		end
		local gb = buffer.create(16)
		buffer.copy(gb, 0, buf, off, 16)
		local eflags = buffer.readu32(buf, off + 16)
		local lenMs = buffer.readu32(buf, off + 20)
		local minDB = buffer.readu32(buf, off + 24)
		local maxDB = buffer.readu32(buf, off + 28)
		local pc = math.min(buffer.readu32(buf, off + 32), 8)
		local elen = buffer.readu32(buf, off + 36)
		off += 40
		if off + elen > n then
			break
		end
		local ename = if elen > 0 then buffer.readstring(buf, off, elen) else ""
		off += bit32.band(elen + 3, 0xFFFFFFFC)
		local ed = allocHandle(st, "EventDescription", sys.id, 128)
		ed.ownerBankVa = bank.va
		ed.guidBytes = gb
		ed.guidKey = guidKeyFromBuf(gb, 0)
		ed.name = ename
		ed.is3D = bit32.band(eflags, 1) ~= 0
		ed.isSnapshot = bit32.band(eflags, 2) ~= 0
		ed.isOneshot = bit32.band(eflags, 4) ~= 0
		ed.lengthMs = lenMs
		ed.minDistBits = minDB
		ed.maxDistBits = maxDB
		for _ = 1, pc do
			local pr = readParam()
			if pr == nil then
				break
			end
			table.insert(ed.paramDescs, pr)
		end
		table.insert(bank.eventDescVas, ed.va)
	end

	for _ = 1, busCnt do
		if off + 20 > n then
			break
		end
		local gb = buffer.create(16)
		buffer.copy(gb, 0, buf, off, 16)
		local blen = buffer.readu32(buf, off + 16)
		off += 20
		if off + blen > n then
			break
		end
		local bname = if blen > 0 then buffer.readstring(buf, off, blen) else ""
		off += bit32.band(blen + 3, 0xFFFFFFFC)
		local bus = allocHandle(st, "Bus", sys.id, 64)
		local cg = allocHandle(st, "ChannelGroup", sys.id, 64)
		cg.name = bname
		bus.ownerBankVa = bank.va
		bus.guidBytes = gb
		bus.guidKey = guidKeyFromBuf(gb, 0)
		bus.name = bname
		bus.channelGroupVa = cg.va
		sys.busByGuid[bus.guidKey] = bus.va
	end

	for _ = 1, vcaCnt do
		if off + 20 > n then
			break
		end
		local gb = buffer.create(16)
		buffer.copy(gb, 0, buf, off, 16)
		local vlen = buffer.readu32(buf, off + 16)
		off += 20
		if off + vlen > n then
			break
		end
		local vname = if vlen > 0 then buffer.readstring(buf, off, vlen) else ""
		off += bit32.band(vlen + 3, 0xFFFFFFFC)
		local vca = allocHandle(st, "VCA", sys.id, 64)
		vca.ownerBankVa = bank.va
		vca.guidBytes = gb
		vca.guidKey = guidKeyFromBuf(gb, 0)
		vca.name = vname
		sys.vcaByGuid[vca.guidKey] = vca.va
	end

	for _ = 1, gpCnt do
		local pr = readParam()
		if pr == nil then
			break
		end
		sys.globalParamByName[pr.name] = pr
	end
end

function FmodRecorder.new(): FmodState
	return {
		nextHandleId = 1,
		handles = {},
		handlesById = {},
		records = {},
		rollingFnv1a = FNV1A_OFFSET,
		memCurrent = 0,
		memPeak = 0,
		memPoolSize = 0,
		debugFlags = 0,
		debugMode = 0,
		strPoolCursor = SCR_STRPOOL_BASE,
		strIntern = {},
		terbatasCustomDspCount = 0,
		terbatasRawBankCount = 0,
		failedBankLoadCount = 0,
		loadedBankCount = 0,
		bankCbStack = {},
		customFmodDspAvailable = false,
	}
end

function FmodRecorder.serializeStream(st: FmodState): buffer
	local bodyBytes = 0
	for i = 1, #st.records do
		local plen = buffer.len(st.records[i].payload)
		bodyBytes += 8 + bit32.band(plen + 3, 0xFFFFFFFC)
	end
	local out = buffer.create(20 + bodyBytes)
	buffer.writestring(out, 0, "SKYAUD01")
	buffer.writeu32(out, 8, 1)
	buffer.writeu32(out, 12, #st.records)
	buffer.writeu32(out, 16, bit32.band(st.rollingFnv1a, 0xFFFFFFFF))
	local off = 20
	for i = 1, #st.records do
		local r = st.records[i]
		local plen = buffer.len(r.payload)
		buffer.writeu16(out, off, r.opcode)
		buffer.writeu16(out, off + 2, r.flags)
		buffer.writeu32(out, off + 4, plen)
		if plen > 0 then
			buffer.copy(out, off + 8, r.payload, 0, plen)
		end
		off += 8 + bit32.band(plen + 3, 0xFFFFFFFC)
	end
	return out
end

-- Sub-registrar 1: Global C APIs (5) + FMOD::System Core (24)
local function registerCoreSystem(st: FmodState, regSym: (string, (CpuState) -> ()) -> ())
	regSym("FMOD_Memory_GetStats", function(cpu: CpuState)
		local cLo, cHi = AArch64Cpu.getX(cpu, 0)
		local mLo, mHi = AArch64Cpu.getX(cpu, 1)
		if cHi == 0 and cLo ~= 0 then
			AArch64Cpu.storeU32(cpu, bit32.band(cLo, 0xFFFFFFFF), bit32.band(st.memCurrent, 0xFFFFFFFF))
		end
		if mHi == 0 and mLo ~= 0 then
			AArch64Cpu.storeU32(cpu, bit32.band(mLo, 0xFFFFFFFF), bit32.band(st.memPeak, 0xFFFFFFFF))
		end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("FMOD_Memory_Initialize", function(cpu: CpuState)
		local poolLo, _ = AArch64Cpu.getX(cpu, 0)
		local poolLen = AArch64Cpu.getW(cpu, 1)
		local flags = AArch64Cpu.getW(cpu, 5)
		st.memPoolSize = poolLen
		appendRec(st, OP_MEM_INIT, 0, packU32s({ poolLo, poolLen, flags }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("FMOD_Debug_Initialize", function(cpu: CpuState)
		local flags = AArch64Cpu.getW(cpu, 0)
		local mode = AArch64Cpu.getW(cpu, 1)
		st.debugFlags = flags
		st.debugMode = mode
		appendRec(st, OP_DBG_INIT, 0, packU32s({ flags, mode }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("FMOD_Thread_SetAttributes", function(cpu: CpuState)
		local ttype = AArch64Cpu.getW(cpu, 0)
		local affLo, affHi = AArch64Cpu.getX(cpu, 1)
		local prio = AArch64Cpu.getW(cpu, 2)
		local stackSz = AArch64Cpu.getW(cpu, 3)
		appendRec(st, OP_THREAD_ATTR, 0, packU32s({ ttype, affLo, affHi, prio, stackSz }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("FMOD_Studio_ParseID", function(cpu: CpuState)
		local sLo, sHi = AArch64Cpu.getX(cpu, 0)
		local outLo, outHi = AArch64Cpu.getX(cpu, 1)
		if (sLo == 0 and sHi == 0) or (outLo == 0 and outHi == 0) or outHi ~= 0 then
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM)
			return
		end
		local s = ErrnoDefs.readGuestCStr(cpu, sLo, sHi, 128)
		if s == nil then
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_STRING)
			return
		end
		local gb = parseGuidString(s)
		if gb == nil then
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_STRING)
			return
		end
		writeGuidToGuest(cpu, bit32.band(outLo, 0xFFFFFFFF), gb)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	local function getCore(cpu: CpuState): FmodHandle?
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		return getHandle(st, lo, hi, "CoreSystem")
	end

	regSym("_ZN4FMOD6System15getOutputHandleEPPv", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), 0, 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System21getMasterChannelGroupEPPNS_12ChannelGroupE", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not isStudioInit(st, sys) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_UNINITIALIZED); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), sys.masterCgVa, 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System11createSoundEPKcjP22FMOD_CREATESOUNDEXINFOPPNS_5SoundE", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not isStudioInit(st, sys) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_UNINITIALIZED); return end
		local nLo, nHi = AArch64Cpu.getX(cpu, 1)
		local mode = AArch64Cpu.getW(cpu, 2)
		local oLo, oHi = AArch64Cpu.getX(cpu, 4)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local isOpenMem = bit32.band(mode, 0x00000800) ~= 0 or bit32.band(mode, 0x10000000) ~= 0
		if not isOpenMem and nLo ~= 0 and nHi == 0 then
			-- Scenario B fail-closed: file-backed sound without mounted VFS returns FILE_NOTFOUND
			AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), 0, 0)
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_FILE_NOTFOUND)
			return
		end
		local snd = allocHandle(st, "Sound", sys.ownerSysId, 256)
		snd.soundGroupVa = sys.defaultSgVa
		snd.name = "mem_sound"
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), snd.va, 0)
		appendRec(st, OP_SOUND_CREATE, FLAG_TERBATAS, packU32s({ sys.id, snd.id, mode }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System10getVersionEPj", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), FMOD_VERSION)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System19setSoftwareChannelsEi", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		sys.softwareChannels = AArch64Cpu.getW(cpu, 1)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System17setSoftwareFormatEi16FMOD_SPEAKERMODEi", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local sr = AArch64Cpu.getW(cpu, 1)
		if sr ~= 0 then sys.sampleRate = sr end
		sys.speakerMode = AArch64Cpu.getW(cpu, 2)
		local raw = AArch64Cpu.getW(cpu, 3)
		if raw ~= 0 then sys.numRawSpeakers = raw end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System17getSoftwareFormatEPiP16FMOD_SPEAKERMODES1_", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local p1, h1 = AArch64Cpu.getX(cpu, 1)
		local p2, h2 = AArch64Cpu.getX(cpu, 2)
		local p3, h3 = AArch64Cpu.getX(cpu, 3)
		if h1 == 0 and p1 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p1, 0xFFFFFFFF), sys.sampleRate) end
		if h2 == 0 and p2 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p2, 0xFFFFFFFF), sys.speakerMode) end
		if h3 == 0 and p3 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p3, 0xFFFFFFFF), sys.numRawSpeakers) end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System16setDSPBufferSizeEji", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		sys.dspBufLen = AArch64Cpu.getW(cpu, 1)
		sys.dspNumBufs = AArch64Cpu.getW(cpu, 2)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System16getDSPBufferSizeEPjPi", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local p1, h1 = AArch64Cpu.getX(cpu, 1)
		local p2, h2 = AArch64Cpu.getX(cpu, 2)
		if h1 == 0 and p1 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p1, 0xFFFFFFFF), sys.dspBufLen) end
		if h2 == 0 and p2 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p2, 0xFFFFFFFF), sys.dspNumBufs) end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System19setStreamBufferSizeEjj", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		sys.streamBufSize = AArch64Cpu.getW(cpu, 1)
		sys.streamBufType = AArch64Cpu.getW(cpu, 2)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System19getStreamBufferSizeEPjS1_", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local p1, h1 = AArch64Cpu.getX(cpu, 1)
		local p2, h2 = AArch64Cpu.getX(cpu, 2)
		if h1 == 0 and p1 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p1, 0xFFFFFFFF), sys.streamBufSize) end
		if h2 == 0 and p2 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p2, 0xFFFFFFFF), sys.streamBufType) end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System19setAdvancedSettingsEP21FMOD_ADVANCEDSETTINGS", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local pLo, pHi = AArch64Cpu.getX(cpu, 1)
		if pHi ~= 0 or pLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System13set3DSettingsEfff", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local b0 = AArch64Cpu.getS(cpu, 0)
		local b1 = AArch64Cpu.getS(cpu, 1)
		local b2 = AArch64Cpu.getS(cpu, 2)
		if not isFiniteF32Bits(b0) or not isFiniteF32Bits(b1) or not isFiniteF32Bits(b2) then
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT)
			return
		end
		appendRec(st, OP_SYS_3D_SETTINGS, 0, packU32s({ sys.id, b0, b1, b2 }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System11setUserDataEPv", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		sys.userDataLo, sys.userDataHi = AArch64Cpu.getX(cpu, 1)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System11setCallbackEPF11FMOD_RESULTP11FMOD_SYSTEMjPvS4_S4_Ej", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local cbLo, _ = AArch64Cpu.getX(cpu, 1)
		sys.cbRva = bit32.band(cbLo, 0xFFFFFFFF)
		sys.cbMask = AArch64Cpu.getW(cpu, 2)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System16createSoundGroupEPKcPPNS_10SoundGroupE", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not isStudioInit(st, sys) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_UNINITIALIZED); return end
		local nLo, nHi = AArch64Cpu.getX(cpu, 1)
		local oLo, oHi = AArch64Cpu.getX(cpu, 2)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local nm = ErrnoDefs.readGuestCStr(cpu, nLo, nHi, 128) or ""
		local sg = allocHandle(st, "SoundGroup", sys.ownerSysId, 64)
		sg.name = nm
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), sg.va, 0)
		appendRec(st, OP_SGRP_CREATE, 0, packU32s({ sys.id, sg.id, #nm }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System9createDSPEPK20FMOD_DSP_DESCRIPTIONPPNS_3DSPE", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not isStudioInit(st, sys) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_UNINITIALIZED); return end
		local dLo, dHi = AArch64Cpu.getX(cpu, 1)
		local oLo, oHi = AArch64Cpu.getX(cpu, 2)
		if dHi ~= 0 or dLo == 0 or oHi ~= 0 or oLo == 0 then
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM)
			return
		end
		local dva = bit32.band(dLo, 0xFFFFFFFF)
		local sdkVer = AArch64Cpu.loadU32(cpu, dva)
		local dsp = allocHandle(st, "DSP", sys.ownerSysId, 128)
		dsp.dspType = 0 -- FMOD_DSP_TYPE_UNKNOWN (custom plugin)
		dsp.dspIsCustom = true
		dsp.name = ErrnoDefs.readGuestCStr(cpu, dva + 4, 0, 32) or "custom_dsp"
		st.terbatasCustomDspCount += 1
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), dsp.va, 0)
		-- Custom C++ DSP descriptions are honestly tagged `[TERBATAS]` (flags bit 0 = 1)
		appendRec(st, OP_DSP_CREATE_CUSTOM, FLAG_TERBATAS, packU32s({ sys.id, dsp.id, sdkVer }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System15createDSPByTypeE13FMOD_DSP_TYPEPPNS_3DSPE", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not isStudioInit(st, sys) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_UNINITIALIZED); return end
		local dtype = AArch64Cpu.getW(cpu, 1)
		local oLo, oHi = AArch64Cpu.getX(cpu, 2)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local dsp = allocHandle(st, "DSP", sys.ownerSysId, 128)
		dsp.dspType = dtype
		dsp.dspIsCustom = false
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), dsp.va, 0)
		appendRec(st, OP_DSP_CREATE_TYPE, 0, packU32s({ dsp.id, dtype }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System19getOutputNeedsResetEv", function(cpu: CpuState)
		AArch64Cpu.setW(cpu, 0, 0) -- bool false
	end)

	regSym("_ZN4FMOD6System19setReverbPropertiesEiPK22FMOD_REVERB_PROPERTIES", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local inst = AArch64Cpu.getW(cpu, 1)
		local pLo, _ = AArch64Cpu.getX(cpu, 2)
		local decayBits = if pLo ~= 0 then AArch64Cpu.loadU32(cpu, bit32.band(pLo, 0xFFFFFFFF)) else 0
		appendRec(st, OP_SYS_REVERB, 0, packU32s({ sys.id, inst, decayBits }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System13getNumDriversEPi", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), 1)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System9setDriverEi", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local idx = AArch64Cpu.getW(cpu, 1)
		if idx >= 1 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		sys.driverIdx = idx
		appendRec(st, OP_SYS_SET_DRIVER, 0, packU32s({ sys.id, idx }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System12mixerSuspendEv", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		sys.mixerSuspended = true
		appendRec(st, OP_SYS_MIXER_SUSPEND, 0, packU32s({ sys.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6System11mixerResumeEv", function(cpu: CpuState)
		local sys = getCore(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		sys.mixerSuspended = false
		appendRec(st, OP_SYS_MIXER_RESUME, 0, packU32s({ sys.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)
end

-- Sub-registrar 2: ChannelControl (7) + ChannelGroup (4) + SoundGroup (5) + Sound (6) + DSP (9)
local function registerChannelSoundDsp(st: FmodState, regSym: (string, (CpuState) -> ()) -> ())
	regSym("_ZN4FMOD14ChannelControl8setPitchEf", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local cc = getHandle(st, lo, hi, "ChannelControl")
		if cc == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local bits = AArch64Cpu.getS(cpu, 0)
		if not isFiniteF32Bits(bits) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
		cc.pitchBits = bits
		appendRec(st, OP_CHCTL_SET_PITCH, 0, packU32s({ cc.id, bits }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD14ChannelControl11getDSPClockEPyS1_", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local cc = getHandle(st, lo, hi, "ChannelControl")
		if cc == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local p1, h1 = AArch64Cpu.getX(cpu, 1)
		local p2, h2 = AArch64Cpu.getX(cpu, 2)
		if h1 == 0 and p1 ~= 0 then AArch64Cpu.storeU64(cpu, bit32.band(p1, 0xFFFFFFFF), cc.dspClockLo, 0) end
		if h2 == 0 and p2 ~= 0 then AArch64Cpu.storeU64(cpu, bit32.band(p2, 0xFFFFFFFF), cc.dspClockLo, 0) end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD14ChannelControl6addDSPEiPNS_3DSPE", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local cc = getHandle(st, lo, hi, "ChannelControl")
		if cc == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local idx = AArch64Cpu.getW(cpu, 1)
		local dLo, dHi = AArch64Cpu.getX(cpu, 2)
		local dsp = getHandle(st, dLo, dHi, "DSP")
		if dsp == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		table.insert(cc.dsps, dsp.va)
		appendRec(st, OP_CHCTL_ADD_DSP, if dsp.dspIsCustom then FLAG_TERBATAS else 0, packU32s({ cc.id, idx, dsp.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD14ChannelControl6getDSPEiPPNS_3DSPE", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local cc = getHandle(st, lo, hi, "ChannelControl")
		if cc == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local idx = AArch64Cpu.getW(cpu, 1)
		local oLo, oHi = AArch64Cpu.getX(cpu, 2)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local signed = if idx >= 0x80000000 then idx - 4294967296 else idx
		local targetIdx = if signed < 0 then #cc.dsps else (signed + 1)
		local dva = cc.dsps[targetIdx]
		if dva == nil then
			AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), 0, 0)
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM)
			return
		end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), dva, 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD14ChannelControl10getNumDSPsEPi", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local cc = getHandle(st, lo, hi, "ChannelControl")
		if cc == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), #cc.dsps)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD14ChannelControl10set3DLevelEf", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local cc = getHandle(st, lo, hi, "ChannelControl")
		if cc == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local bits = AArch64Cpu.getS(cpu, 0)
		if not isFiniteF32Bits(bits) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
		cc.level3dBits = bits
		appendRec(st, OP_CHCTL_SET_3DLEVEL, 0, packU32s({ cc.id, bits }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD14ChannelControl10get3DLevelEPf", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local cc = getHandle(st, lo, hi, "ChannelControl")
		if cc == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), cc.level3dBits)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	-- ChannelGroup (4)
	regSym("_ZN4FMOD12ChannelGroup7getNameEPci", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local cg = getHandle(st, lo, hi, "ChannelGroup")
		if cg == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local dLo, dHi = AArch64Cpu.getX(cpu, 1)
		local cap = AArch64Cpu.getW(cpu, 2)
		if dHi ~= 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.setW(cpu, 0, writeCStrBounded(cpu, bit32.band(dLo, 0xFFFFFFFF), cap, cg.name, 0))
	end)

	regSym("_ZN4FMOD12ChannelGroup14getNumChannelsEPi", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local cg = getHandle(st, lo, hi, "ChannelGroup")
		if cg == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD12ChannelGroup12getNumGroupsEPi", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local cg = getHandle(st, lo, hi, "ChannelGroup")
		if cg == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), #cg.childGroups)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD12ChannelGroup8getGroupEiPPS0_", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local cg = getHandle(st, lo, hi, "ChannelGroup")
		if cg == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local idx = AArch64Cpu.getW(cpu, 1)
		local oLo, oHi = AArch64Cpu.getX(cpu, 2)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local child = cg.childGroups[idx + 1]
		if child == nil then
			AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), 0, 0)
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM)
			return
		end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), child, 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	-- SoundGroup (5)
	regSym("_ZN4FMOD10SoundGroup13getNumPlayingEPi", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local sg = getHandle(st, lo, hi, "SoundGroup")
		if sg == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD10SoundGroup9setVolumeEf", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local sg = getHandle(st, lo, hi, "SoundGroup")
		if sg == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local bits = AArch64Cpu.getS(cpu, 0)
		if not isFiniteF32Bits(bits) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
		sg.volBits = bits
		appendRec(st, OP_SGRP_SET_VOLUME, 0, packU32s({ sg.id, bits }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD10SoundGroup4stopEv", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local sg = getHandle(st, lo, hi, "SoundGroup")
		if sg == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		appendRec(st, OP_SGRP_STOP, 0, packU32s({ sg.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD10SoundGroup13setMaxAudibleEi", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local sg = getHandle(st, lo, hi, "SoundGroup")
		if sg == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		sg.maxAudible = AArch64Cpu.getW(cpu, 1)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD10SoundGroup21setMaxAudibleBehaviorE24FMOD_SOUNDGROUP_BEHAVIOR", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local sg = getHandle(st, lo, hi, "SoundGroup")
		if sg == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		sg.maxAudibleBehavior = AArch64Cpu.getW(cpu, 1)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	-- Sound (6)
	regSym("_ZN4FMOD5Sound11setUserDataEPv", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local snd = getHandle(st, lo, hi, "Sound")
		if snd == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		snd.userDataLo, snd.userDataHi = AArch64Cpu.getX(cpu, 1)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD5Sound11getUserDataEPPv", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local snd = getHandle(st, lo, hi, "Sound")
		if snd == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), snd.userDataLo, snd.userDataHi)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD5Sound7releaseEv", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local snd = getHandle(st, lo, hi, "Sound")
		if snd == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		snd.alive = false
		bumpMem(st, -256)
		appendRec(st, OP_SOUND_RELEASE, 0, packU32s({ snd.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD5Sound13getSoundGroupEPPNS_10SoundGroupE", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local snd = getHandle(st, lo, hi, "Sound")
		if snd == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), snd.soundGroupVa, 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD5Sound7getNameEPci", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local snd = getHandle(st, lo, hi, "Sound")
		if snd == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local dLo, dHi = AArch64Cpu.getX(cpu, 1)
		local cap = AArch64Cpu.getW(cpu, 2)
		if dHi ~= 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.setW(cpu, 0, writeCStrBounded(cpu, bit32.band(dLo, 0xFFFFFFFF), cap, snd.name, 0))
	end)

	regSym("_ZN4FMOD5Sound9getFormatEP15FMOD_SOUND_TYPEP17FMOD_SOUND_FORMATPiS5_", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local snd = getHandle(st, lo, hi, "Sound")
		if snd == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local p1, h1 = AArch64Cpu.getX(cpu, 1)
		local p2, h2 = AArch64Cpu.getX(cpu, 2)
		local p3, h3 = AArch64Cpu.getX(cpu, 3)
		local p4, h4 = AArch64Cpu.getX(cpu, 4)
		if h1 == 0 and p1 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p1, 0xFFFFFFFF), 0) end
		if h2 == 0 and p2 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p2, 0xFFFFFFFF), 2) end -- PCM16
		if h3 == 0 and p3 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p3, 0xFFFFFFFF), 2) end
		if h4 == 0 and p4 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p4, 0xFFFFFFFF), 16) end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	-- DSP (9)
	regSym("_ZN4FMOD3DSP9setBypassEb", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local dsp = getHandle(st, lo, hi, "DSP")
		if dsp == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local bp = bit32.band(AArch64Cpu.getW(cpu, 1), 0xFF) ~= 0
		dsp.dspBypass = bp
		appendRec(st, OP_DSP_SET_BYPASS, if dsp.dspIsCustom then FLAG_TERBATAS else 0, packU32s({ dsp.id, if bp then 1 else 0 }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD3DSP9setActiveEb", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local dsp = getHandle(st, lo, hi, "DSP")
		if dsp == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local act = bit32.band(AArch64Cpu.getW(cpu, 1), 0xFF) ~= 0
		dsp.dspActive = act
		appendRec(st, OP_DSP_SET_ACTIVE, if dsp.dspIsCustom then FLAG_TERBATAS else 0, packU32s({ dsp.id, if act then 1 else 0 }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD3DSP15getMeteringInfoEP22FMOD_DSP_METERING_INFOS2_", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local dsp = getHandle(st, lo, hi, "DSP")
		if dsp == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		-- FMOD_DSP_METERING_INFO is 264 bytes (`int numsamples; float peaklevel[32]; float rmslevel[32]; short numchannels;` + pad)
		for argI = 1, 2 do
			local pLo, pHi = AArch64Cpu.getX(cpu, argI)
			if pHi == 0 and pLo ~= 0 then
				local base = bit32.band(pLo, 0xFFFFFFFF)
				for off = 0, 260, 4 do
					AArch64Cpu.storeU32(cpu, base + off, 0)
				end
			end
		end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD3DSP7releaseEv", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local dsp = getHandle(st, lo, hi, "DSP")
		if dsp == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		dsp.alive = false
		bumpMem(st, -128)
		appendRec(st, OP_DSP_RELEASE, if dsp.dspIsCustom then FLAG_TERBATAS else 0, packU32s({ dsp.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD3DSP17setParameterFloatEif", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local dsp = getHandle(st, lo, hi, "DSP")
		if dsp == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local idx = AArch64Cpu.getW(cpu, 1)
		local bits = AArch64Cpu.getS(cpu, 0)
		if not isFiniteF32Bits(bits) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
		dsp.dspParamsF[idx] = bits
		appendRec(st, OP_DSP_SET_PARAM_F, if dsp.dspIsCustom then FLAG_TERBATAS else 0, packU32s({ dsp.id, idx, bits }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD3DSP17getParameterFloatEiPfPci", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local dsp = getHandle(st, lo, hi, "DSP")
		if dsp == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local idx = AArch64Cpu.getW(cpu, 1)
		local vLo, vHi = AArch64Cpu.getX(cpu, 2)
		local sLo, sHi = AArch64Cpu.getX(cpu, 3)
		local sLen = AArch64Cpu.getW(cpu, 4)
		local bits = dsp.dspParamsF[idx] or 0
		if vHi == 0 and vLo ~= 0 then
			AArch64Cpu.storeU32(cpu, bit32.band(vLo, 0xFFFFFFFF), bits)
		end
		if sHi == 0 and sLo ~= 0 and sLen > 0 then
			AArch64Cpu.storeU8(cpu, bit32.band(sLo, 0xFFFFFFFF), 0)
		end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD3DSP15setParameterIntEii", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local dsp = getHandle(st, lo, hi, "DSP")
		if dsp == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local idx = AArch64Cpu.getW(cpu, 1)
		local val = AArch64Cpu.getW(cpu, 2)
		dsp.dspParamsI[idx] = val
		appendRec(st, OP_DSP_SET_PARAM_I, if dsp.dspIsCustom then FLAG_TERBATAS else 0, packU32s({ dsp.id, idx, val }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD3DSP18setMeteringEnabledEbb", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local dsp = getHandle(st, lo, hi, "DSP")
		if dsp == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local inp = bit32.band(AArch64Cpu.getW(cpu, 1), 0xFF) ~= 0
		local outp = bit32.band(AArch64Cpu.getW(cpu, 2), 0xFF) ~= 0
		dsp.dspMeterIn = inp
		dsp.dspMeterOut = outp
		appendRec(st, OP_DSP_SET_METERING, 0, packU32s({ dsp.id, if inp then 1 else 0, if outp then 1 else 0 }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD3DSP7getTypeEP13FMOD_DSP_TYPE", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local dsp = getHandle(st, lo, hi, "DSP")
		if dsp == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), dsp.dspType)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)
end

-- Sub-registrar 3: Studio::System (18) incl. non-reentrant loadBankCustom continuation trampolines
local function registerStudioSystem(
	st: FmodState,
	regSym: (string, (CpuState) -> ()) -> (),
	regRva: (number, (CpuState) -> ()) -> ()
)
	local function getStudio(cpu: CpuState): FmodHandle?
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		return getHandle(st, lo, hi, "StudioSystem")
	end

	local function finishBankFrame(cpu: CpuState, fr: BankCbFrame, errCode: number)
		fr.stage = "DONE"
		fr.result = errCode
		restoreCalleeCtx(cpu, fr.saved)
		local sys = st.handles[fr.sysVa]
		if errCode ~= FMOD_OK or sys == nil or not sys.alive then
			st.failedBankLoadCount += 1
			AArch64Cpu.storeU64(cpu, fr.bankOutVa, 0, 0)
			appendRec(st, OP_BANK_LOAD_FAILED, 0, packU32s({ fr.sysId, errCode, fr.flags }))
			AArch64Cpu.setW(cpu, 0, errCode)
			return
		end
		local bank = allocHandle(st, "Bank", sys.id, 512)
		bank.loadingState = FMOD_STUDIO_LOADING_STATE_LOADED
		bank.bankByteLen = fr.totalRead
		bank.bankFnv1a = fr.streamFnv1a
		populateBankFromCaptured(st, sys, bank, fr.captured)
		if bank.isTerbatasRawBank then
			st.terbatasRawBankCount += 1
		end
		st.loadedBankCount += 1
		table.insert(sys.bankVas, bank.va)
		AArch64Cpu.storeU64(cpu, fr.bankOutVa, bank.va, 0)
		local recFlags = if bank.isTerbatasRawBank then FLAG_TERBATAS else 0
		appendRec(st, OP_BANK_LOAD_CUSTOM, recFlags, packU32s({ sys.id, bank.id, fr.fileSize, fr.totalRead, fr.streamFnv1a, #bank.eventDescVas }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end

	-- Reserved continuation trampolines (`0x7F101400..0x7F101410`), matching Unicorn's flat hooks 1:1
	regRva(ErrnoDefs.TRAMP_FMOD_BANK_OPEN_RET, function(cpu: CpuState)
		local fr = st.bankCbStack[#st.bankCbStack]
		if fr == nil then error("FAIL_CLOSED_FMOD_BANK_CB_STACK_UNDERFLOW") end
		local res = AArch64Cpu.getW(cpu, 0)
		if res ~= FMOD_OK then
			table.remove(st.bankCbStack)
			finishBankFrame(cpu, fr, res)
			return
		end
		fr.fileSize = AArch64Cpu.loadU32(cpu, SCR_FILESIZE_VA)
		fr.fileHandleLo, fr.fileHandleHi = AArch64Cpu.loadU64(cpu, SCR_HANDLE_VA)
		if fr.seekCb ~= 0 then
			fr.stage = "SEEK"
		else
			fr.stage = "READ"
		end
	end)

	regRva(ErrnoDefs.TRAMP_FMOD_BANK_SEEK_RET, function(cpu: CpuState)
		local fr = st.bankCbStack[#st.bankCbStack]
		if fr == nil then error("FAIL_CLOSED_FMOD_BANK_CB_STACK_UNDERFLOW") end
		local res = AArch64Cpu.getW(cpu, 0)
		if res ~= FMOD_OK then
			fr.result = res
			fr.stage = "CLOSE"
			return
		end
		fr.stage = "READ"
	end)

	regRva(ErrnoDefs.TRAMP_FMOD_BANK_READ_RET, function(cpu: CpuState)
		local fr = st.bankCbStack[#st.bankCbStack]
		if fr == nil then error("FAIL_CLOSED_FMOD_BANK_CB_STACK_UNDERFLOW") end
		local res = AArch64Cpu.getW(cpu, 0)
		local got = AArch64Cpu.loadU32(cpu, SCR_BYTESREAD_VA)
		if res ~= FMOD_OK and res ~= FMOD_ERR_FILE_EOF then
			fr.result = res
			fr.stage = "CLOSE"
			return
		end
		local take = math.min(got, SCR_READBUF_CAP)
		for i = 0, take - 1 do
			local b = AArch64Cpu.loadU8(cpu, SCR_READBUF_VA + i)
			fr.streamFnv1a = fnvByte(fr.streamFnv1a, b)
			if #fr.captured < MAX_BANK_CAPTURE_BYTES then
				table.insert(fr.captured, b)
			end
		end
		fr.totalRead += take
		local targetLen = math.min(fr.fileSize, MAX_BANK_STREAM_BYTES)
		if res == FMOD_ERR_FILE_EOF or take == 0 or fr.totalRead >= targetLen then
			fr.result = FMOD_OK
			fr.stage = "CLOSE"
		else
			fr.stage = "READ"
		end
	end)

	regRva(ErrnoDefs.TRAMP_FMOD_BANK_CLOSE_RET, function(cpu: CpuState)
		local fr = table.remove(st.bankCbStack)
		if fr == nil then error("FAIL_CLOSED_FMOD_BANK_CB_STACK_UNDERFLOW") end
		finishBankFrame(cpu, fr, fr.result)
	end)

	regRva(ErrnoDefs.TRAMP_FMOD_EVENT_CB_RET, function(_cpu: CpuState)
		-- Reserved return trampoline for `EventInstance::setCallback` continuations
	end)

	regSym("_ZN4FMOD6Studio6System6createEPPS1_j", function(cpu: CpuState)
		local oLo, oHi = AArch64Cpu.getX(cpu, 0)
		local headerVer = AArch64Cpu.getW(cpu, 1)
		if oHi ~= 0 or oLo == 0 then
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM)
			return
		end
		local studio = allocHandle(st, "StudioSystem", 0, 1024)
		studio.ownerSysId = studio.id
		local core = allocHandle(st, "CoreSystem", studio.id, 1024)
		local masterCg = allocHandle(st, "ChannelGroup", studio.id, 128)
		masterCg.name = "master"
		local defSg = allocHandle(st, "SoundGroup", studio.id, 64)
		defSg.name = "master_soundgroup"
		studio.pairedId = core.id
		core.pairedId = studio.id
		core.masterCgVa = masterCg.va
		core.defaultSgVa = defSg.va
		studio.masterCgVa = masterCg.va
		studio.defaultSgVa = defSg.va
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), studio.va, 0)
		appendRec(st, OP_SYS_CREATE, 0, packU32s({ studio.id, core.id, headerVer }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio6System13getCoreSystemEPPNS_6SystemE", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local core = st.handlesById[sys.pairedId]
		if core == nil or not core.alive then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), core.va, 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio6System19setAdvancedSettingsEP28FMOD_STUDIO_ADVANCEDSETTINGS", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local pLo, pHi = AArch64Cpu.getX(cpu, 1)
		if pHi ~= 0 or pLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio6System10initializeEijjPv", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local maxCh = AArch64Cpu.getW(cpu, 1)
		local sFlags = AArch64Cpu.getW(cpu, 2)
		local cFlags = AArch64Cpu.getW(cpu, 3)
		sys.initialized = true
		local core = st.handlesById[sys.pairedId]
		if core ~= nil then core.initialized = true end
		appendRec(st, OP_SYS_INIT, 0, packU32s({ sys.id, maxCh, sFlags, cFlags }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio6System6updateEv", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		sys.updateCount += 1
		local cg = st.handles[sys.masterCgVa]
		if cg ~= nil then
			cg.dspClockLo = bit32.band(cg.dspClockLo + 1024, 0xFFFFFFFF)
		end
		appendRec(st, OP_SYS_UPDATE, 0, packU32s({ sys.id, sys.updateCount }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio6System7releaseEv", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local sid = sys.id
		for _, h in pairs(st.handles) do
			if h.ownerSysId == sid and h.alive then
				h.alive = false
			end
		end
		st.memCurrent = 0
		appendRec(st, OP_SYS_RELEASE, 0, packU32s({ sid }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio6System15setNumListenersEi", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		local n = AArch64Cpu.getW(cpu, 1)
		if n < 1 or n > 8 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		sys.numListeners = n
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio6System11getCPUUsageEP21FMOD_STUDIO_CPU_USAGEP14FMOD_CPU_USAGE", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		local uLo, uHi = AArch64Cpu.getX(cpu, 1)
		local cLo, cHi = AArch64Cpu.getX(cpu, 2)
		-- EXACT FMOD 2.02.22 stack-frame safety: `4 B` for Studio usage (`1 x f32 update`), `24 B` for Core (`6 x f32`)
		if uHi == 0 and uLo ~= 0 then
			AArch64Cpu.storeU32(cpu, bit32.band(uLo, 0xFFFFFFFF), 0)
		end
		if cHi == 0 and cLo ~= 0 then
			local base = bit32.band(cLo, 0xFFFFFFFF)
			for off = 0, 20, 4 do
				AArch64Cpu.storeU32(cpu, base + off, 0)
			end
		end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio6System14getBufferUsageEP24FMOD_STUDIO_BUFFER_USAGE", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		local bLo, bHi = AArch64Cpu.getX(cpu, 1)
		if bHi ~= 0 or bLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		-- EXACT 40 B (`2 x 20 B` FMOD_STUDIO_BUFFER_INFO)
		local base = bit32.band(bLo, 0xFFFFFFFF)
		for off = 0, 36, 4 do
			AArch64Cpu.storeU32(cpu, base + off, 0)
		end
		AArch64Cpu.storeU32(cpu, base + 8, 32768) -- studiocommandqueue.capacity
		AArch64Cpu.storeU32(cpu, base + 28, 32768) -- studiohandle.capacity
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio6System21setListenerAttributesEiPK18FMOD_3D_ATTRIBUTESPK11FMOD_VECTOR", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		local lIdx = AArch64Cpu.getW(cpu, 1)
		local aLo, aHi = AArch64Cpu.getX(cpu, 2)
		if aHi ~= 0 or aLo == 0 or lIdx >= sys.numListeners then
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM)
			return
		end
		local base = bit32.band(aLo, 0xFFFFFFFF)
		local vals = table.create(13, 0)
		vals[1] = lIdx
		for i = 0, 11 do
			local fb = AArch64Cpu.loadU32(cpu, base + i * 4)
			if not isFiniteF32Bits(fb) then
				AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT)
				return
			end
			vals[i + 2] = fb
		end
		appendRec(st, OP_LISTENER_ATTR, 0, packU32s(vals))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio6System12getSoundInfoEPKcP22FMOD_STUDIO_SOUND_INFO", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		AArch64Cpu.setW(cpu, 0, FMOD_ERR_EVENT_NOTFOUND)
	end)

	regSym("_ZNK4FMOD6Studio6System11getBankListEPPNS0_4BankEiPi", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		local arrLo, arrHi = AArch64Cpu.getX(cpu, 1)
		local cap = AArch64Cpu.getW(cpu, 2)
		local cntLo, cntHi = AArch64Cpu.getX(cpu, 3)
		local aliveBanks: { number } = {}
		for i = 1, #sys.bankVas do
			local b = st.handles[sys.bankVas[i]]
			if b ~= nil and b.alive then
				table.insert(aliveBanks, b.va)
			end
		end
		local written = 0
		if arrHi == 0 and arrLo ~= 0 and cap > 0 then
			local base = bit32.band(arrLo, 0xFFFFFFFF)
			written = math.min(#aliveBanks, cap)
			for i = 1, written do
				AArch64Cpu.storeU64(cpu, base + (i - 1) * 8, aliveBanks[i], 0)
			end
		end
		if cntHi == 0 and cntLo ~= 0 then
			AArch64Cpu.storeU32(cpu, bit32.band(cntLo, 0xFFFFFFFF), if arrLo ~= 0 then written else #aliveBanks)
		end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio6System7getBankEPKcPPNS0_4BankE", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		local pLo, pHi = AArch64Cpu.getX(cpu, 1)
		local oLo, oHi = AArch64Cpu.getX(cpu, 2)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local path = ErrnoDefs.readGuestCStr(cpu, pLo, pHi, 256)
		if path == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		for i = 1, #sys.bankVas do
			local b = st.handles[sys.bankVas[i]]
			if b ~= nil and b.alive and b.name == path then
				AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), b.va, 0)
				AArch64Cpu.setW(cpu, 0, FMOD_OK)
				return
			end
		end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), 0, 0)
		AArch64Cpu.setW(cpu, 0, FMOD_ERR_EVENT_NOTFOUND)
	end)

	regSym("_ZNK4FMOD6Studio6System10getBusByIDEPK9FMOD_GUIDPPNS0_3BusE", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		local gLo, gHi = AArch64Cpu.getX(cpu, 1)
		local oLo, oHi = AArch64Cpu.getX(cpu, 2)
		if gHi ~= 0 or gLo == 0 or oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local key = readGuidKeyFromGuest(cpu, bit32.band(gLo, 0xFFFFFFFF))
		local bva = sys.busByGuid[key]
		local bus = if bva ~= nil then st.handles[bva] else nil
		if bus == nil or not bus.alive then
			AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), 0, 0)
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_EVENT_NOTFOUND)
			return
		end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), bus.va, 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio6System10getVCAByIDEPK9FMOD_GUIDPPNS0_3VCAE", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		local gLo, gHi = AArch64Cpu.getX(cpu, 1)
		local oLo, oHi = AArch64Cpu.getX(cpu, 2)
		if gHi ~= 0 or gLo == 0 or oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local key = readGuidKeyFromGuest(cpu, bit32.band(gLo, 0xFFFFFFFF))
		local vva = sys.vcaByGuid[key]
		local vca = if vva ~= nil then st.handles[vva] else nil
		if vca == nil or not vca.alive then
			AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), 0, 0)
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_EVENT_NOTFOUND)
			return
		end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), vca.va, 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio6System16setParameterByIDE24FMOD_STUDIO_PARAMETER_IDfb", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		-- Exact AAPCS64: 8B struct FMOD_STUDIO_PARAMETER_ID packed in X1 (data1=lo, data2=hi), float in S0, bool in W2
		local id1, id2 = AArch64Cpu.getX(cpu, 1)
		local valBits = AArch64Cpu.getS(cpu, 0)
		local ign = bit32.band(AArch64Cpu.getW(cpu, 2), 0xFF)
		if not isFiniteF32Bits(valBits) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
		sys.paramsById[string.format("%08x:%08x", id1, id2)] = valBits
		appendRec(st, OP_SYS_PARAM_BY_ID, 0, packU32s({ sys.id, id1, id2, valBits, ign }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio6System29getParameterDescriptionByNameEPKcP33FMOD_STUDIO_PARAMETER_DESCRIPTION", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		local nLo, nHi = AArch64Cpu.getX(cpu, 1)
		local oLo, oHi = AArch64Cpu.getX(cpu, 2)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local nm = ErrnoDefs.readGuestCStr(cpu, nLo, nHi, 128)
		if nm == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local pr = sys.globalParamByName[nm]
		if pr == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_EVENT_NOTFOUND); return end
		writeParamDesc56(st, cpu, bit32.band(oLo, 0xFFFFFFFF), pr)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio6System14loadBankCustomEPK21FMOD_STUDIO_BANK_INFOjPPNS0_4BankE", function(cpu: CpuState)
		local sys = getStudio(cpu)
		if sys == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		if not sys.initialized then AArch64Cpu.setW(cpu, 0, FMOD_ERR_STUDIO_UNINITIALIZED); return end
		local iLo, iHi = AArch64Cpu.getX(cpu, 1)
		local flags = AArch64Cpu.getW(cpu, 2)
		local oLo, oHi = AArch64Cpu.getX(cpu, 3)
		if iHi ~= 0 or iLo == 0 or oHi ~= 0 or oLo == 0 then
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM)
			return
		end
		local iva = bit32.band(iLo, 0xFFFFFFFF)
		local outVa = bit32.band(oLo, 0xFFFFFFFF)
		local sz = AArch64Cpu.loadU32(cpu, iva + 0x00)
		if sz ~= FMOD_STUDIO_BANK_INFO_SIZE then
			AArch64Cpu.storeU64(cpu, outVa, 0, 0)
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM)
			return
		end
		-- LP64 FMOD_STUDIO_BANK_INFO (56 B):
		-- +0x00 int size, +0x08 void* userdata, +0x10 int userdatalength,
		-- +0x18 opencallback, +0x20 closecallback, +0x28 readcallback, +0x30 seekcallback
		local udLo, udHi = AArch64Cpu.loadU64(cpu, iva + 0x08)
		local udLen = AArch64Cpu.loadU32(cpu, iva + 0x10)
		local openLo, openHi = AArch64Cpu.loadU64(cpu, iva + 0x18)
		local closeLo, closeHi = AArch64Cpu.loadU64(cpu, iva + 0x20)
		local readLo, readHi = AArch64Cpu.loadU64(cpu, iva + 0x28)
		local seekLo, seekHi = AArch64Cpu.loadU64(cpu, iva + 0x30)
		if openHi ~= 0 or closeHi ~= 0 or readHi ~= 0 or seekHi ~= 0 or openLo == 0 or closeLo == 0 or readLo == 0 then
			AArch64Cpu.storeU64(cpu, outVa, 0, 0)
			AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM)
			return
		end
		local udCopyVa = bit32.band(udLo, 0xFFFFFFFF)
		if udLen > 0 and udLo ~= 0 and udHi == 0 then
			local copyN = math.min(udLen, SCR_USERDATA_MAX)
			local src = bit32.band(udLo, 0xFFFFFFFF)
			for i = 0, copyN - 1 do
				AArch64Cpu.storeU8(cpu, SCR_USERDATA_VA + i, AArch64Cpu.loadU8(cpu, src + i))
			end
			udCopyVa = SCR_USERDATA_VA
		end
		AArch64Cpu.storeU32(cpu, SCR_FILESIZE_VA, 0)
		AArch64Cpu.storeU64(cpu, SCR_HANDLE_VA, 0, 0)
		AArch64Cpu.storeU32(cpu, SCR_BYTESREAD_VA, 0)

		local fr: BankCbFrame = {
			sysVa = sys.va,
			sysId = sys.id,
			flags = flags,
			bankOutVa = outVa,
			userdataVa = udCopyVa,
			openCb = bit32.band(openLo, 0xFFFFFFFF),
			closeCb = bit32.band(closeLo, 0xFFFFFFFF),
			readCb = bit32.band(readLo, 0xFFFFFFFF),
			seekCb = bit32.band(seekLo, 0xFFFFFFFF),
			stage = "OPEN",
			fileSize = 0,
			fileHandleLo = 0,
			fileHandleHi = 0,
			totalRead = 0,
			streamFnv1a = FNV1A_OFFSET,
			captured = {},
			result = FMOD_OK,
			saved = saveCalleeCtx(cpu),
		}
		table.insert(st.bankCbStack, fr)

		-- Flat trampoline-driven state machine (mirrors Unicorn's 0x7F101400..0x7F10140C hooks 1:1)
		while fr.stage ~= "DONE" do
			if fr.stage == "OPEN" then
				AArch64Cpu.setX(cpu, 0, 0, 0) -- name = NULL for loadBankCustom
				AArch64Cpu.setX(cpu, 1, SCR_FILESIZE_VA, 0)
				AArch64Cpu.setX(cpu, 2, SCR_HANDLE_VA, 0)
				AArch64Cpu.setX(cpu, 3, fr.userdataVa, 0)
				AArch64Cpu.setX(cpu, 30, ErrnoDefs.TRAMP_FMOD_BANK_OPEN_RET, 0)
				AArch64Cpu.tailCallIndirect(cpu, fr.openCb, 0)
				AArch64Cpu.tailCallIndirect(cpu, ErrnoDefs.TRAMP_FMOD_BANK_OPEN_RET, 0)
			elseif fr.stage == "SEEK" then
				AArch64Cpu.setX(cpu, 0, fr.fileHandleLo, fr.fileHandleHi)
				AArch64Cpu.setW(cpu, 1, 0)
				AArch64Cpu.setX(cpu, 2, fr.userdataVa, 0)
				AArch64Cpu.setX(cpu, 30, ErrnoDefs.TRAMP_FMOD_BANK_SEEK_RET, 0)
				AArch64Cpu.tailCallIndirect(cpu, fr.seekCb, 0)
				AArch64Cpu.tailCallIndirect(cpu, ErrnoDefs.TRAMP_FMOD_BANK_SEEK_RET, 0)
			elseif fr.stage == "READ" then
				local targetLen = math.min(fr.fileSize, MAX_BANK_STREAM_BYTES)
				local rem = targetLen - fr.totalRead
				if rem <= 0 then
					fr.result = FMOD_OK
					fr.stage = "CLOSE"
				else
					local chunk = math.min(rem, SCR_READBUF_CAP)
					AArch64Cpu.storeU32(cpu, SCR_BYTESREAD_VA, 0)
					AArch64Cpu.setX(cpu, 0, fr.fileHandleLo, fr.fileHandleHi)
					AArch64Cpu.setX(cpu, 1, SCR_READBUF_VA, 0)
					AArch64Cpu.setW(cpu, 2, chunk)
					AArch64Cpu.setX(cpu, 3, SCR_BYTESREAD_VA, 0)
					AArch64Cpu.setX(cpu, 4, fr.userdataVa, 0)
					AArch64Cpu.setX(cpu, 30, ErrnoDefs.TRAMP_FMOD_BANK_READ_RET, 0)
					AArch64Cpu.tailCallIndirect(cpu, fr.readCb, 0)
					AArch64Cpu.tailCallIndirect(cpu, ErrnoDefs.TRAMP_FMOD_BANK_READ_RET, 0)
				end
			elseif fr.stage == "CLOSE" then
				AArch64Cpu.setX(cpu, 0, fr.fileHandleLo, fr.fileHandleHi)
				AArch64Cpu.setX(cpu, 1, fr.userdataVa, 0)
				AArch64Cpu.setX(cpu, 30, ErrnoDefs.TRAMP_FMOD_BANK_CLOSE_RET, 0)
				AArch64Cpu.tailCallIndirect(cpu, fr.closeCb, 0)
				AArch64Cpu.tailCallIndirect(cpu, ErrnoDefs.TRAMP_FMOD_BANK_CLOSE_RET, 0)
			end
		end
	end)
end

-- Sub-registrar 4: Bank (5) + Bus (5) + VCA (1) + EventDescription (16)
local function registerBankBusVcaDesc(st: FmodState, regSym: (string, (CpuState) -> ()) -> ())
	-- Bank (5)
	regSym("_ZNK4FMOD6Studio4Bank13getEventCountEPi", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local bk = getHandle(st, lo, hi, "Bank")
		if bk == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), #bk.eventDescVas)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio4Bank12getEventListEPPNS0_16EventDescriptionEiPi", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local bk = getHandle(st, lo, hi, "Bank")
		if bk == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local arrLo, arrHi = AArch64Cpu.getX(cpu, 1)
		local cap = AArch64Cpu.getW(cpu, 2)
		local cntLo, cntHi = AArch64Cpu.getX(cpu, 3)
		local written = 0
		if arrHi == 0 and arrLo ~= 0 and cap > 0 then
			local base = bit32.band(arrLo, 0xFFFFFFFF)
			written = math.min(#bk.eventDescVas, cap)
			for i = 1, written do
				AArch64Cpu.storeU64(cpu, base + (i - 1) * 8, bk.eventDescVas[i], 0)
			end
		end
		if cntHi == 0 and cntLo ~= 0 then
			AArch64Cpu.storeU32(cpu, bit32.band(cntLo, 0xFFFFFFFF), if arrLo ~= 0 then written else #bk.eventDescVas)
		end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio4Bank7getPathEPciPi", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local bk = getHandle(st, lo, hi, "Bank")
		if bk == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local pLo, pHi = AArch64Cpu.getX(cpu, 1)
		local cap = AArch64Cpu.getW(cpu, 2)
		local rLo, rHi = AArch64Cpu.getX(cpu, 3)
		if pHi ~= 0 or rHi ~= 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.setW(cpu, 0, writeCStrBounded(cpu, bit32.band(pLo, 0xFFFFFFFF), cap, bk.name, bit32.band(rLo, 0xFFFFFFFF)))
	end)

	regSym("_ZN4FMOD6Studio4Bank6unloadEv", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local bk = getHandle(st, lo, hi, "Bank")
		if bk == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local bva = bk.va
		bk.alive = false
		bk.loadingState = FMOD_STUDIO_LOADING_STATE_UNLOADED
		for _, h in pairs(st.handles) do
			if h.ownerBankVa == bva and h.alive then
				h.alive = false
			end
		end
		bumpMem(st, -512)
		appendRec(st, OP_BANK_UNLOAD, 0, packU32s({ bk.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio4Bank15getLoadingStateEP25FMOD_STUDIO_LOADING_STATE", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local bk = getHandle(st, lo, hi, "Bank")
		if bk == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), bk.loadingState)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	-- Bus (5) + VCA (1)
	regSym("_ZNK4FMOD6Studio3Bus7isValidEv", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		AArch64Cpu.setW(cpu, 0, if getHandle(st, lo, hi, "Bus") ~= nil then 1 else 0)
	end)

	regSym("_ZN4FMOD6Studio3Bus9setVolumeEf", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local bus = getHandle(st, lo, hi, "Bus")
		if bus == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local bits = AArch64Cpu.getS(cpu, 0)
		if not isFiniteF32Bits(bits) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
		bus.volBits = bits
		appendRec(st, OP_BUS_SET_VOLUME, 0, packU32s({ bus.id, bits }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio3Bus9getVolumeEPfS2_", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local bus = getHandle(st, lo, hi, "Bus")
		if bus == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local vLo, vHi = AArch64Cpu.getX(cpu, 1)
		local fLo, fHi = AArch64Cpu.getX(cpu, 2)
		if vHi == 0 and vLo ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(vLo, 0xFFFFFFFF), bus.volBits) end
		if fHi == 0 and fLo ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(fLo, 0xFFFFFFFF), bus.volBits) end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio3Bus5getIDEP9FMOD_GUID", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local bus = getHandle(st, lo, hi, "Bus")
		if bus == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		writeGuidToGuest(cpu, bit32.band(oLo, 0xFFFFFFFF), bus.guidBytes)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio3Bus15getChannelGroupEPPNS_12ChannelGroupE", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local bus = getHandle(st, lo, hi, "Bus")
		if bus == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), bus.channelGroupVa, 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio3VCA9setVolumeEf", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local vca = getHandle(st, lo, hi, "VCA")
		if vca == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local bits = AArch64Cpu.getS(cpu, 0)
		if not isFiniteF32Bits(bits) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
		vca.volBits = bits
		appendRec(st, OP_VCA_SET_VOLUME, 0, packU32s({ vca.id, bits }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	-- EventDescription (16)
	regSym("_ZNK4FMOD6Studio16EventDescription5getIDEP9FMOD_GUID", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		writeGuidToGuest(cpu, bit32.band(oLo, 0xFFFFFFFF), ed.guidBytes)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio16EventDescription7getPathEPciPi", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local pLo, pHi = AArch64Cpu.getX(cpu, 1)
		local cap = AArch64Cpu.getW(cpu, 2)
		local rLo, rHi = AArch64Cpu.getX(cpu, 3)
		if pHi ~= 0 or rHi ~= 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.setW(cpu, 0, writeCStrBounded(cpu, bit32.band(pLo, 0xFFFFFFFF), cap, ed.name, bit32.band(rLo, 0xFFFFFFFF)))
	end)

	regSym("_ZNK4FMOD6Studio16EventDescription14createInstanceEPPNS0_13EventInstanceE", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local inst = allocHandle(st, "EventInstance", ed.ownerSysId, 192)
		local cg = allocHandle(st, "ChannelGroup", ed.ownerSysId, 64)
		cg.name = ed.name
		inst.ownerDescVa = ed.va
		inst.ownerBankVa = ed.ownerBankVa
		inst.channelGroupVa = cg.va
		for i = 1, #ed.paramDescs do
			local pr = ed.paramDescs[i]
			inst.paramsById[string.format("%08x:%08x", pr.id1, pr.id2)] = pr.defBits
		end
		table.insert(ed.instanceVas, inst.va)
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), inst.va, 0)
		appendRec(st, OP_INST_CREATE, 0, packU32s({ ed.id, inst.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio16EventDescription28getParameterDescriptionCountEPi", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), #ed.paramDescs)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio16EventDescription30getParameterDescriptionByIndexEiP33FMOD_STUDIO_PARAMETER_DESCRIPTION", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local idx = AArch64Cpu.getW(cpu, 1)
		local oLo, oHi = AArch64Cpu.getX(cpu, 2)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local pr = ed.paramDescs[idx + 1]
		if pr == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_EVENT_NOTFOUND); return end
		writeParamDesc56(st, cpu, bit32.band(oLo, 0xFFFFFFFF), pr)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio16EventDescription9getLengthEPi", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), ed.lengthMs)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio16EventDescription15getUserPropertyEPKcP25FMOD_STUDIO_USER_PROPERTY", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		AArch64Cpu.setW(cpu, 0, FMOD_ERR_EVENT_NOTFOUND)
	end)

	regSym("_ZNK4FMOD6Studio16EventDescription17getMinMaxDistanceEPfS2_", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local p1, h1 = AArch64Cpu.getX(cpu, 1)
		local p2, h2 = AArch64Cpu.getX(cpu, 2)
		if h1 == 0 and p1 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p1, 0xFFFFFFFF), ed.minDistBits) end
		if h2 == 0 and p2 ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(p2, 0xFFFFFFFF), ed.maxDistBits) end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio16EventDescription4is3DEPb", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU8(cpu, bit32.band(oLo, 0xFFFFFFFF), if ed.is3D then 1 else 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio16EventDescription10isSnapshotEPb", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU8(cpu, bit32.band(oLo, 0xFFFFFFFF), if ed.isSnapshot then 1 else 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio16EventDescription9isOneshotEPb", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU8(cpu, bit32.band(oLo, 0xFFFFFFFF), if ed.isOneshot then 1 else 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio16EventDescription16getInstanceCountEPi", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local cnt = 0
		for i = 1, #ed.instanceVas do
			local ins = st.handles[ed.instanceVas[i]]
			if ins ~= nil and ins.alive then cnt += 1 end
		end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), cnt)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio16EventDescription19releaseAllInstancesEv", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		for i = 1, #ed.instanceVas do
			local ins = st.handles[ed.instanceVas[i]]
			if ins ~= nil and ins.alive then
				ins.alive = false
				bumpMem(st, -192)
				appendRec(st, OP_INST_RELEASE, 0, packU32s({ ins.id }))
			end
		end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio16EventDescription21getSampleLoadingStateEP25FMOD_STUDIO_LOADING_STATE", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), ed.sampleLoadingState)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio16EventDescription14loadSampleDataEv", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		ed.sampleLoadingState = FMOD_STUDIO_LOADING_STATE_LOADED
		appendRec(st, OP_DESC_SAMPLE_LOAD, 0, packU32s({ ed.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio16EventDescription16unloadSampleDataEv", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local ed = getHandle(st, lo, hi, "EventDescription")
		if ed == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		ed.sampleLoadingState = FMOD_STUDIO_LOADING_STATE_UNLOADED
		appendRec(st, OP_DESC_SAMPLE_UNLOAD, 0, packU32s({ ed.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)
end

-- Sub-registrar 5: Studio::EventInstance (22)
local function registerEventInstance(st: FmodState, regSym: (string, (CpuState) -> ()) -> ())
	local function getInst(cpu: CpuState): FmodHandle?
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		return getHandle(st, lo, hi, "EventInstance")
	end

	regSym("_ZNK4FMOD6Studio13EventInstance7isValidEv", function(cpu: CpuState)
		AArch64Cpu.setW(cpu, 0, if getInst(cpu) ~= nil then 1 else 0)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance11setUserDataEPv", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		ins.userDataLo, ins.userDataHi = AArch64Cpu.getX(cpu, 1)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio13EventInstance11getUserDataEPPv", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), ins.userDataLo, ins.userDataHi)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance11setCallbackEPF11FMOD_RESULTjP25FMOD_STUDIO_EVENTINSTANCEPvEj", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local cbLo, _ = AArch64Cpu.getX(cpu, 1)
		ins.cbRva = bit32.band(cbLo, 0xFFFFFFFF)
		ins.cbMask = AArch64Cpu.getW(cpu, 2)
		appendRec(st, OP_INST_SET_CB, 0, packU32s({ ins.id, ins.cbRva, ins.cbMask }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance14setReverbLevelEif", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local idx = AArch64Cpu.getW(cpu, 1)
		local bits = AArch64Cpu.getS(cpu, 0)
		if not isFiniteF32Bits(bits) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
		ins.reverbLevels[idx] = bits
		appendRec(st, OP_INST_SET_REVERB, 0, packU32s({ ins.id, idx, bits }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance5startEv", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		ins.started = true
		appendRec(st, OP_INST_START, 0, packU32s({ ins.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance4stopE21FMOD_STUDIO_STOP_MODE", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local mode = AArch64Cpu.getW(cpu, 1)
		ins.started = false
		appendRec(st, OP_INST_STOP, 0, packU32s({ ins.id, mode }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance9setPausedEb", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local p = bit32.band(AArch64Cpu.getW(cpu, 1), 0xFF) ~= 0
		ins.paused = p
		appendRec(st, OP_INST_SET_PAUSED, 0, packU32s({ ins.id, if p then 1 else 0 }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance7releaseEv", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		ins.alive = false
		bumpMem(st, -192)
		appendRec(st, OP_INST_RELEASE, 0, packU32s({ ins.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance9setVolumeEf", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local bits = AArch64Cpu.getS(cpu, 0)
		if not isFiniteF32Bits(bits) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
		ins.volBits = bits
		appendRec(st, OP_INST_SET_VOLUME, 0, packU32s({ ins.id, bits }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio13EventInstance9getVolumeEPfS2_", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local vLo, vHi = AArch64Cpu.getX(cpu, 1)
		local fLo, fHi = AArch64Cpu.getX(cpu, 2)
		if vHi == 0 and vLo ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(vLo, 0xFFFFFFFF), ins.volBits) end
		if fHi == 0 and fLo ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(fLo, 0xFFFFFFFF), ins.volBits) end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance8setPitchEf", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local bits = AArch64Cpu.getS(cpu, 0)
		if not isFiniteF32Bits(bits) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
		ins.pitchBits = bits
		appendRec(st, OP_INST_SET_PITCH, 0, packU32s({ ins.id, bits }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance11setPropertyE26FMOD_STUDIO_EVENT_PROPERTYf", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local prop = AArch64Cpu.getW(cpu, 1)
		local bits = AArch64Cpu.getS(cpu, 0)
		if not isFiniteF32Bits(bits) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
		ins.props[prop] = bits
		appendRec(st, OP_INST_SET_PROP, 0, packU32s({ ins.id, prop, bits }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio13EventInstance11getPropertyE26FMOD_STUDIO_EVENT_PROPERTYPf", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local prop = AArch64Cpu.getW(cpu, 1)
		local oLo, oHi = AArch64Cpu.getX(cpu, 2)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), ins.props[prop] or 0xBF800000) -- -1.0f default
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance15set3DAttributesEPK18FMOD_3D_ATTRIBUTES", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local aLo, aHi = AArch64Cpu.getX(cpu, 1)
		if aHi ~= 0 or aLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local base = bit32.band(aLo, 0xFFFFFFFF)
		local vals = table.create(13, 0)
		vals[1] = ins.id
		for i = 0, 11 do
			local fb = AArch64Cpu.loadU32(cpu, base + i * 4)
			if not isFiniteF32Bits(fb) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
			vals[i + 2] = fb
		end
		for i = 1, 12 do
			ins.attr3d[i] = vals[i + 1]
		end
		appendRec(st, OP_INST_3D_ATTR, 0, packU32s(vals))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio13EventInstance15get3DAttributesEP18FMOD_3D_ATTRIBUTES", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		local base = bit32.band(oLo, 0xFFFFFFFF)
		for i = 0, 11 do
			AArch64Cpu.storeU32(cpu, base + i * 4, ins.attr3d[i + 1])
		end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance19setTimelinePositionEi", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		ins.timelineMs = AArch64Cpu.getW(cpu, 1)
		appendRec(st, OP_INST_SET_TIMELINE, 0, packU32s({ ins.id, ins.timelineMs }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio13EventInstance19getTimelinePositionEPi", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU32(cpu, bit32.band(oLo, 0xFFFFFFFF), ins.timelineMs)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance16setParameterByIDE24FMOD_STUDIO_PARAMETER_IDfb", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local id1, id2 = AArch64Cpu.getX(cpu, 1)
		local bits = AArch64Cpu.getS(cpu, 0)
		local ign = bit32.band(AArch64Cpu.getW(cpu, 2), 0xFF)
		if not isFiniteF32Bits(bits) then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_FLOAT); return end
		ins.paramsById[string.format("%08x:%08x", id1, id2)] = bits
		appendRec(st, OP_INST_SET_PARAM_ID, 0, packU32s({ ins.id, id1, id2, bits, ign }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio13EventInstance16getParameterByIDE24FMOD_STUDIO_PARAMETER_IDPfS3_", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local id1, id2 = AArch64Cpu.getX(cpu, 1)
		local vLo, vHi = AArch64Cpu.getX(cpu, 2)
		local fLo, fHi = AArch64Cpu.getX(cpu, 3)
		local bits = ins.paramsById[string.format("%08x:%08x", id1, id2)] or 0
		if vHi == 0 and vLo ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(vLo, 0xFFFFFFFF), bits) end
		if fHi == 0 and fLo ~= 0 then AArch64Cpu.storeU32(cpu, bit32.band(fLo, 0xFFFFFFFF), bits) end
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZN4FMOD6Studio13EventInstance6keyOffEv", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		appendRec(st, OP_INST_KEYOFF, 0, packU32s({ ins.id }))
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)

	regSym("_ZNK4FMOD6Studio13EventInstance15getChannelGroupEPPNS_12ChannelGroupE", function(cpu: CpuState)
		local ins = getInst(cpu)
		if ins == nil then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_HANDLE); return end
		local oLo, oHi = AArch64Cpu.getX(cpu, 1)
		if oHi ~= 0 or oLo == 0 then AArch64Cpu.setW(cpu, 0, FMOD_ERR_INVALID_PARAM); return end
		AArch64Cpu.storeU64(cpu, bit32.band(oLo, 0xFFFFFFFF), ins.channelGroupVa, 0)
		AArch64Cpu.setW(cpu, 0, FMOD_OK)
	end)
end

function FmodRecorder.registerLayer5Handlers(
	st: FmodState,
	regSym: (string, (CpuState) -> ()) -> (),
	regRva: (number, (CpuState) -> ()) -> ()
)
	registerCoreSystem(st, regSym)
	registerChannelSoundDsp(st, regSym)
	registerStudioSystem(st, regSym, regRva)
	registerBankBusVcaDesc(st, regSym)
	registerEventInstance(st, regSym)
end

return FmodRecorder
