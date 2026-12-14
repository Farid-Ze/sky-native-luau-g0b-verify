--!strict
--!native
--!optimize 2

--[[
	src/platform/roblox_audio_input_adapter.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	custom_fmod_dsp_available = false (`[TERBATAS]`: published Roblox servers cannot execute raw
	FMOD `.bank`/FSB5 containers or custom C++ `FMOD_DSP_DESCRIPTION` callbacks).

	ZERO direct Roblox globals (`game`, `Instance`, `Enum`, `Vector3`, `UserInputService`, `SoundService`)!
	Exposes:
	  1. Typed dependency-injected `RobloxAudioInputSink` matching Roblox Creator Docs & Studio 0.747
	     Audio API (`AudioPlayer` [AutoLoad=false, ONLY when assetContentId is mapped], `AudioFader`,
	     `AudioEmitter`, `AudioListener` CFrame, built-in DSP nodes, `Wire`, `SoundGroup`/bus volume).
	  2. Deterministic `"SKYAUD01"` stream replayer enforcing the Zero-Synthetic-Audio Invariant
	     (empty stream or unmapped/failed bank loads emit `0` `AudioPlayer` instances).
	  3. Pure-Luau headless inspection sink computing rolling FNV-1a digest (mirrored 1:1 in Python).
	  4. Pure-Luau `translateHostInput` converting Roblox `InputObject`-shaped descriptors into
	     deterministic Android touch actions (`0,1,2,3,5,6`), dual-stick floats, and Android keycodes.
]]

local Float754 = require("../vm/float754")

export type RobloxAudioInputSink = {
	createAudioPlayer: (assetContentId: string, autoLoad: boolean) -> number,
	createAudioFader: (volume: number) -> number,
	createAudioEmitter: (minDist: number, maxDist: number) -> number,
	setListenerCFrame: (components12: { number }) -> (),
	createBuiltInDsp: (kind: string, bypass: boolean) -> number,
	wireNodes: (srcId: number, srcPin: string, dstId: number, dstPin: string) -> (),
	setBusOrVcaVolume: (pathOrGuid: string, volume: number) -> (),
	playEvent: (playerId: number, pitchRatio: number, volume: number) -> (),
	stopEvent: (playerId: number, allowFadeOut: boolean) -> (),
	destroyNode: (nodeId: number) -> (),
}

export type HeadlessAudioSinkState = {
	sink: RobloxAudioInputSink,
	nextNodeId: number,
	audioPlayerCount: number,
	audioFaderCount: number,
	audioEmitterCount: number,
	builtInDspCount: number,
	wireCount: number,
	busVolumeUpdates: number,
	playCount: number,
	stopCount: number,
	destroyCount: number,
	listenerUpdates: number,
	digestFnv1a: number,
}

export type AudioReplaySummary = {
	recordCount: number,
	audioPlayerCount: number,
	builtInDspCount: number,
	terbatasCustomDspCount: number,
	terbatasRawBankCount: number,
	failedBankLoadCount: number,
	busOrVcaVolumeCount: number,
	playEventCount: number,
	stopEventCount: number,
	listenerUpdateCount: number,
	customFmodDspAvailable: boolean,
	classification: string,
}

export type HostInputDescriptor = {
	inputType: string, -- "Touch" | "Gamepad1" | "Keyboard" | "MouseButton1" | "MouseMovement"
	inputState: string, -- "Begin" | "Change" | "End" | "Cancel"
	pointerId: number,
	activePointers: number?,
	x: number,
	y: number,
	lx: number?,
	ly: number?,
	rx: number?,
	ry: number?,
	keyCode: string?,
}

export type TranslatedAndroidInput = {
	kind: string, -- "touch" | "stick" | "button" | "mouse"
	eventType: number, -- 1=KEY, 2=MOTION
	androidAction: number, -- 0=DOWN,1=UP,2=MOVE,3=CANCEL,5=POINTER_DOWN,6=POINTER_UP
	source: number, -- 0=system, 1=gamepad, 2=keyboard, 3=mouse
	codeOrPointer: number,
	xBits: number,
	yBits: number,
	lxBits: number,
	lyBits: number,
	rxBits: number,
	ryBits: number,
	pressed: number,
}

local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193

-- Canonical `"SKYAUD01"` opcodes shared with `src/platform/fmod_recorder.luau`
local OP_BANK_LOAD_CUSTOM = 0x0010
local OP_BANK_LOAD_FAILED = 0x0011
local OP_BUS_SET_VOLUME = 0x0020
local OP_VCA_SET_VOLUME = 0x0021
local OP_SGRP_SET_VOLUME = 0x0022
local OP_INST_CREATE = 0x0030
local OP_INST_START = 0x0031
local OP_INST_STOP = 0x0032
local OP_INST_RELEASE = 0x0035
local OP_INST_SET_VOLUME = 0x0036
local OP_INST_SET_PITCH = 0x0037
local OP_LISTENER_ATTR = 0x0041
local OP_DSP_CREATE_CUSTOM = 0x0050
local OP_DSP_CREATE_TYPE = 0x0051
local OP_DSP_RELEASE = 0x0055

local FLAG_TERBATAS = 1

-- Standard FMOD_DSP_TYPE -> Roblox Audio API built-in node class names
local BUILTIN_DSP_MAP: { [number]: string } = {
	[3] = "AudioFader", -- FMOD_DSP_TYPE_MIXER
	[4] = "AudioFilter", -- FMOD_DSP_TYPE_OSCILLATOR
	[5] = "AudioFilter", -- FMOD_DSP_TYPE_LOWPASS
	[7] = "AudioFlanger", -- FMOD_DSP_TYPE_FLANGE
	[8] = "AudioDistortion", -- FMOD_DSP_TYPE_DISTORTION
	[9] = "AudioCompressor", -- FMOD_DSP_TYPE_NORMALIZE
	[10] = "AudioLimiter", -- FMOD_DSP_TYPE_LIMITER
	[11] = "AudioEqualizer", -- FMOD_DSP_TYPE_PARAMEQ
	[12] = "AudioPitchShifter", -- FMOD_DSP_TYPE_PITCHSHIFT
	[13] = "AudioChorus", -- FMOD_DSP_TYPE_CHORUS
	[17] = "AudioEcho", -- FMOD_DSP_TYPE_ECHO
	[18] = "AudioFader", -- FMOD_DSP_TYPE_FADER
	[20] = "AudioEqualizer", -- FMOD_DSP_TYPE_THREE_EQ
	[22] = "AudioCompressor", -- FMOD_DSP_TYPE_COMPRESSOR
	[23] = "AudioReverb", -- FMOD_DSP_TYPE_SFXREVERB
	[24] = "AudioFilter", -- FMOD_DSP_TYPE_LOWPASS_SIMPLE
	[26] = "AudioEqualizer", -- FMOD_DSP_TYPE_MULTIBAND_EQ
	[30] = "AudioFilter", -- FMOD_DSP_TYPE_HIGHPASS
	[31] = "AudioFilter", -- FMOD_DSP_TYPE_HIGHPASS_SIMPLE
	[32] = "AudioTremolo", -- FMOD_DSP_TYPE_TREMOLO
}

local KEYCODE_TO_ANDROID: { [string]: { source: number, code: number } } = {
	Escape = { source = 0, code = 4 }, -- Android KEYCODE_BACK (system back -> 0x74)
	ButtonA = { source = 1, code = 96 }, -- AKEYCODE_BUTTON_A
	ButtonB = { source = 1, code = 97 }, -- AKEYCODE_BUTTON_B
	ButtonX = { source = 1, code = 99 }, -- AKEYCODE_BUTTON_X
	ButtonY = { source = 1, code = 100 }, -- AKEYCODE_BUTTON_Y
	ButtonL1 = { source = 1, code = 102 }, -- AKEYCODE_BUTTON_L1
	ButtonR1 = { source = 1, code = 103 }, -- AKEYCODE_BUTTON_R1
	ButtonStart = { source = 1, code = 108 }, -- AKEYCODE_BUTTON_START
	ButtonSelect = { source = 1, code = 109 }, -- AKEYCODE_BUTTON_SELECT
	W = { source = 2, code = 51 }, -- AKEYCODE_W
	A = { source = 2, code = 29 }, -- AKEYCODE_A
	S = { source = 2, code = 47 }, -- AKEYCODE_S
	D = { source = 2, code = 32 }, -- AKEYCODE_D
	Space = { source = 2, code = 62 }, -- AKEYCODE_SPACE
	Return = { source = 2, code = 66 }, -- AKEYCODE_ENTER
	MouseLeft = { source = 3, code = 1 },
	MouseRight = { source = 3, code = 2 },
}

local RobloxAudioInputAdapter = {}
RobloxAudioInputAdapter.CUSTOM_FMOD_DSP_AVAILABLE = false
RobloxAudioInputAdapter.SHADER_AND_DSP_CLASSIFICATION = "[TERBATAS]"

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

local function fnvU32(h: number, v: number): number
	h = fnvByte(h, v)
	h = fnvByte(h, bit32.rshift(v, 8))
	h = fnvByte(h, bit32.rshift(v, 16))
	return fnvByte(h, bit32.rshift(v, 24))
end

local function fnvStr(h: number, s: string): number
	h = fnvU32(h, #s)
	for i = 1, #s do
		h = fnvByte(h, string.byte(s, i))
	end
	return h
end

local function clampVolume(v: number): number
	if v ~= v or v == math.huge or v == -math.huge then
		return 0
	end
	if v < 0 then
		return 0
	elseif v > 10 then
		return 10
	end
	return v
end

local function safeF32FromBits(bits: number): number
	local exp = bit32.band(bit32.rshift(bits, 23), 0xFF)
	if exp == 0xFF then
		return 0
	end
	return Float754.f32FromBits(bits)
end

local function f32BitsOf(v: number): number
	if v ~= v or v == math.huge or v == -math.huge then
		return 0
	end
	local b = buffer.create(4)
	buffer.writef32(b, 0, v)
	return buffer.readu32(b, 0)
end

function RobloxAudioInputAdapter.mapBuiltInDspType(dspType: number): string?
	return BUILTIN_DSP_MAP[dspType]
end

function RobloxAudioInputAdapter.newHeadlessSink(): HeadlessAudioSinkState
	local state: HeadlessAudioSinkState
	local function mixTag(tag: number)
		state.digestFnv1a = fnvU32(state.digestFnv1a, tag)
	end
	local sink: RobloxAudioInputSink = {
		createAudioPlayer = function(assetContentId: string, autoLoad: boolean): number
			if #assetContentId == 0 then
				error("FAIL_CLOSED_ROBLOX_EMPTY_AUDIO_ASSET_ID")
			end
			if autoLoad then
				error("FAIL_CLOSED_ROBLOX_AUDIO_AUTOLOAD_MUST_BE_FALSE")
			end
			local id = state.nextNodeId
			state.nextNodeId += 1
			state.audioPlayerCount += 1
			mixTag(1)
			state.digestFnv1a = fnvU32(state.digestFnv1a, id)
			state.digestFnv1a = fnvStr(state.digestFnv1a, assetContentId)
			return id
		end,
		createAudioFader = function(volume: number): number
			local id = state.nextNodeId
			state.nextNodeId += 1
			state.audioFaderCount += 1
			mixTag(2)
			state.digestFnv1a = fnvU32(state.digestFnv1a, id)
			state.digestFnv1a = fnvU32(state.digestFnv1a, f32BitsOf(clampVolume(volume)))
			return id
		end,
		createAudioEmitter = function(minDist: number, maxDist: number): number
			local id = state.nextNodeId
			state.nextNodeId += 1
			state.audioEmitterCount += 1
			mixTag(3)
			state.digestFnv1a = fnvU32(state.digestFnv1a, id)
			state.digestFnv1a = fnvU32(state.digestFnv1a, f32BitsOf(minDist))
			state.digestFnv1a = fnvU32(state.digestFnv1a, f32BitsOf(maxDist))
			return id
		end,
		setListenerCFrame = function(components12: { number })
			state.listenerUpdates += 1
			mixTag(4)
			for i = 1, 12 do
				state.digestFnv1a = fnvU32(state.digestFnv1a, f32BitsOf(components12[i] or 0))
			end
		end,
		createBuiltInDsp = function(kind: string, bypass: boolean): number
			local id = state.nextNodeId
			state.nextNodeId += 1
			state.builtInDspCount += 1
			mixTag(5)
			state.digestFnv1a = fnvU32(state.digestFnv1a, id)
			state.digestFnv1a = fnvStr(state.digestFnv1a, kind)
			state.digestFnv1a = fnvU32(state.digestFnv1a, if bypass then 1 else 0)
			return id
		end,
		wireNodes = function(srcId: number, srcPin: string, dstId: number, dstPin: string)
			state.wireCount += 1
			mixTag(6)
			state.digestFnv1a = fnvU32(state.digestFnv1a, srcId)
			state.digestFnv1a = fnvStr(state.digestFnv1a, srcPin)
			state.digestFnv1a = fnvU32(state.digestFnv1a, dstId)
			state.digestFnv1a = fnvStr(state.digestFnv1a, dstPin)
		end,
		setBusOrVcaVolume = function(pathOrGuid: string, volume: number)
			state.busVolumeUpdates += 1
			mixTag(7)
			state.digestFnv1a = fnvStr(state.digestFnv1a, pathOrGuid)
			state.digestFnv1a = fnvU32(state.digestFnv1a, f32BitsOf(clampVolume(volume)))
		end,
		playEvent = function(playerId: number, pitchRatio: number, volume: number)
			state.playCount += 1
			mixTag(8)
			state.digestFnv1a = fnvU32(state.digestFnv1a, playerId)
			state.digestFnv1a = fnvU32(state.digestFnv1a, f32BitsOf(pitchRatio))
			state.digestFnv1a = fnvU32(state.digestFnv1a, f32BitsOf(clampVolume(volume)))
		end,
		stopEvent = function(playerId: number, allowFadeOut: boolean)
			state.stopCount += 1
			mixTag(9)
			state.digestFnv1a = fnvU32(state.digestFnv1a, playerId)
			state.digestFnv1a = fnvU32(state.digestFnv1a, if allowFadeOut then 1 else 0)
		end,
		destroyNode = function(nodeId: number)
			state.destroyCount += 1
			mixTag(10)
			state.digestFnv1a = fnvU32(state.digestFnv1a, nodeId)
		end,
	}
	state = {
		sink = sink,
		nextNodeId = 1,
		audioPlayerCount = 0,
		audioFaderCount = 0,
		audioEmitterCount = 0,
		builtInDspCount = 0,
		wireCount = 0,
		busVolumeUpdates = 0,
		playCount = 0,
		stopCount = 0,
		destroyCount = 0,
		listenerUpdates = 0,
		digestFnv1a = FNV1A_OFFSET,
	}
	return state
end

function RobloxAudioInputAdapter.replayAudioStream(
	streamBuf: buffer,
	sink: RobloxAudioInputSink,
	assetContentMap: { [number]: string }?
): AudioReplaySummary
	local totalLen = buffer.len(streamBuf)
	if totalLen < 20 then
		error(string.format("FAIL_CLOSED_SKYAUD01_TRUNCATED_HEADER: len=%d", totalLen))
	end
	local magic = buffer.readstring(streamBuf, 0, 8)
	if magic ~= "SKYAUD01" then
		error("FAIL_CLOSED_SKYAUD01_BAD_MAGIC: " .. magic)
	end
	local ver = buffer.readu32(streamBuf, 8)
	if ver ~= 1 then
		error(string.format("FAIL_CLOSED_SKYAUD01_BAD_VERSION: %d", ver))
	end
	local recCount = buffer.readu32(streamBuf, 12)
	local mapped = assetContentMap or ({} :: { [number]: string })

	local instPlayerId: { [number]: number } = {}
	local instVol: { [number]: number } = {}
	local instPitch: { [number]: number } = {}
	local dspNodeId: { [number]: number } = {}

	local audioPlayers = 0
	local builtInDsps = 0
	local customDsps = 0
	local rawBanks = 0
	local failedBanks = 0
	local busVolCnt = 0
	local playCnt = 0
	local stopCnt = 0
	local listenerCnt = 0

	local off = 20
	for _ = 1, recCount do
		if off + 8 > totalLen then
			error("FAIL_CLOSED_SKYAUD01_TRUNCATED_RECORD_HDR")
		end
		local opcode = buffer.readu16(streamBuf, off)
		local flags = buffer.readu16(streamBuf, off + 2)
		local plen = buffer.readu32(streamBuf, off + 4)
		local pOff = off + 8
		local padded = bit32.band(plen + 3, 0xFFFFFFFC)
		if pOff + padded > totalLen then
			error("FAIL_CLOSED_SKYAUD01_TRUNCATED_RECORD_BODY")
		end

		if opcode == OP_BANK_LOAD_CUSTOM then
			if bit32.band(flags, FLAG_TERBATAS) ~= 0 then
				rawBanks += 1
			end
		elseif opcode == OP_BANK_LOAD_FAILED then
			failedBanks += 1
		elseif opcode == OP_BUS_SET_VOLUME or opcode == OP_VCA_SET_VOLUME or opcode == OP_SGRP_SET_VOLUME then
			if plen >= 8 then
				local hId = buffer.readu32(streamBuf, pOff)
				local vBits = buffer.readu32(streamBuf, pOff + 4)
				local prefix = if opcode == OP_BUS_SET_VOLUME
					then "bus:"
					elseif opcode == OP_VCA_SET_VOLUME then "vca:"
					else "sgrp:"
				sink.setBusOrVcaVolume(string.format("%s%d", prefix, hId), clampVolume(safeF32FromBits(vBits)))
				busVolCnt += 1
			end
		elseif opcode == OP_INST_CREATE then
			if plen >= 8 then
				local descId = buffer.readu32(streamBuf, pOff)
				local instId = buffer.readu32(streamBuf, pOff + 4)
				instVol[instId] = 1.0
				instPitch[instId] = 1.0
				local contentId = mapped[descId]
				if contentId ~= nil and #contentId > 0 then
					-- AutoLoad MUST be false; NEVER create empty/placeholder AudioPlayer shells!
					local pid = sink.createAudioPlayer(contentId, false)
					instPlayerId[instId] = pid
					audioPlayers += 1
				end
			end
		elseif opcode == OP_INST_SET_VOLUME then
			if plen >= 8 then
				local instId = buffer.readu32(streamBuf, pOff)
				local vBits = buffer.readu32(streamBuf, pOff + 4)
				instVol[instId] = clampVolume(safeF32FromBits(vBits))
			end
		elseif opcode == OP_INST_SET_PITCH then
			if plen >= 8 then
				local instId = buffer.readu32(streamBuf, pOff)
				local pBits = buffer.readu32(streamBuf, pOff + 4)
				local p = safeF32FromBits(pBits)
				instPitch[instId] = if p > 0 then p else 1.0
			end
		elseif opcode == OP_INST_START then
			if plen >= 4 then
				local instId = buffer.readu32(streamBuf, pOff)
				local pid = instPlayerId[instId]
				if pid ~= nil then
					sink.playEvent(pid, instPitch[instId] or 1.0, instVol[instId] or 1.0)
					playCnt += 1
				end
			end
		elseif opcode == OP_INST_STOP then
			if plen >= 8 then
				local instId = buffer.readu32(streamBuf, pOff)
				local mode = buffer.readu32(streamBuf, pOff + 4)
				local pid = instPlayerId[instId]
				if pid ~= nil then
					sink.stopEvent(pid, mode == 0)
					stopCnt += 1
				end
			end
		elseif opcode == OP_INST_RELEASE then
			if plen >= 4 then
				local instId = buffer.readu32(streamBuf, pOff)
				local pid = instPlayerId[instId]
				if pid ~= nil then
					sink.destroyNode(pid)
					instPlayerId[instId] = nil
				end
			end
		elseif opcode == OP_LISTENER_ATTR then
			if plen >= 52 then
				-- FMOD_3D_ATTRIBUTES at +4: pos(3), vel(3), forward(3), up(3) -> right-handed CFrame 12 floats
				local px = safeF32FromBits(buffer.readu32(streamBuf, pOff + 4))
				local py = safeF32FromBits(buffer.readu32(streamBuf, pOff + 8))
				local pz = safeF32FromBits(buffer.readu32(streamBuf, pOff + 12))
				local fx = safeF32FromBits(buffer.readu32(streamBuf, pOff + 28))
				local fy = safeF32FromBits(buffer.readu32(streamBuf, pOff + 32))
				local fz = safeF32FromBits(buffer.readu32(streamBuf, pOff + 36))
				local ux = safeF32FromBits(buffer.readu32(streamBuf, pOff + 40))
				local uy = safeF32FromBits(buffer.readu32(streamBuf, pOff + 44))
				local uz = safeF32FromBits(buffer.readu32(streamBuf, pOff + 48))
				-- right = cross(forward, up); back = -forward
				local rx = fy * uz - fz * uy
				local ry = fz * ux - fx * uz
				local rz = fx * uy - fy * ux
				sink.setListenerCFrame({ px, py, pz, rx, ux, -fx, ry, uy, -fy, rz, uz, -fz })
				listenerCnt += 1
			end
		elseif opcode == OP_DSP_CREATE_CUSTOM then
			customDsps += 1
		elseif opcode == OP_DSP_CREATE_TYPE then
			if plen >= 8 then
				local dspId = buffer.readu32(streamBuf, pOff)
				local dspType = buffer.readu32(streamBuf, pOff + 4)
				local kind = BUILTIN_DSP_MAP[dspType]
				if kind ~= nil then
					local nid = sink.createBuiltInDsp(kind, false)
					dspNodeId[dspId] = nid
					builtInDsps += 1
				else
					customDsps += 1
				end
			end
		elseif opcode == OP_DSP_RELEASE then
			if plen >= 4 then
				local dspId = buffer.readu32(streamBuf, pOff)
				local nid = dspNodeId[dspId]
				if nid ~= nil then
					sink.destroyNode(nid)
					dspNodeId[dspId] = nil
				end
			end
		end

		off = pOff + padded
	end

	return {
		recordCount = recCount,
		audioPlayerCount = audioPlayers,
		builtInDspCount = builtInDsps,
		terbatasCustomDspCount = customDsps,
		terbatasRawBankCount = rawBanks,
		failedBankLoadCount = failedBanks,
		busOrVcaVolumeCount = busVolCnt,
		playEventCount = playCnt,
		stopEventCount = stopCnt,
		listenerUpdateCount = listenerCnt,
		customFmodDspAvailable = false,
		classification = "[TERBATAS]",
	}
end

function RobloxAudioInputAdapter.translateHostInput(desc: HostInputDescriptor): TranslatedAndroidInput
	local it = desc.inputType
	local st = desc.inputState
	local xB = f32BitsOf(desc.x)
	local yB = f32BitsOf(desc.y)
	local lxB = f32BitsOf(desc.lx or 0)
	local lyB = f32BitsOf(desc.ly or 0)
	local rxB = f32BitsOf(desc.rx or 0)
	local ryB = f32BitsOf(desc.ry or 0)

	if it == "Touch" then
		local active = desc.activePointers or 1
		local action = 2 -- ACTION_MOVE
		if st == "Begin" then
			action = if active > 1 then 5 else 0 -- POINTER_DOWN vs DOWN
		elseif st == "End" then
			action = if active > 1 then 6 else 1 -- POINTER_UP vs UP
		elseif st == "Cancel" then
			action = 3 -- ACTION_CANCEL
		end
		return {
			kind = "touch",
			eventType = 2,
			androidAction = action,
			source = 0,
			codeOrPointer = bit32.band(desc.pointerId, 0xFFFFFFFF),
			xBits = xB,
			yBits = yB,
			lxBits = 0,
			lyBits = 0,
			rxBits = 0,
			ryBits = 0,
			pressed = if st == "Begin" or st == "Change" then 1 else 0,
		}
	elseif it == "Gamepad1" and (desc.keyCode == nil or desc.keyCode == "Thumbstick1" or desc.keyCode == "Thumbstick2") then
		return {
			kind = "stick",
			eventType = 2,
			androidAction = 2,
			source = 1,
			codeOrPointer = 0,
			xBits = 0,
			yBits = 0,
			lxBits = lxB,
			lyBits = lyB,
			rxBits = rxB,
			ryBits = ryB,
			pressed = 1,
		}
	elseif it == "MouseMovement" then
		return {
			kind = "mouse",
			eventType = 2,
			androidAction = 2,
			source = 3,
			codeOrPointer = 0,
			xBits = xB,
			yBits = yB,
			lxBits = 0,
			lyBits = 0,
			rxBits = 0,
			ryBits = 0,
			pressed = 0,
		}
	else
		local kc = desc.keyCode or (if it == "MouseButton1" then "MouseLeft" else "")
		local mapped = KEYCODE_TO_ANDROID[kc]
		local src = if mapped ~= nil
			then mapped.source
			elseif it == "Gamepad1" then 1
			elseif it == "MouseButton1" then 3
			else 2
		local code = if mapped ~= nil then mapped.code else 0
		local pressed = if st == "Begin" then 1 else 0
		return {
			kind = "button",
			eventType = 1,
			androidAction = if pressed == 1 then 0 else 1,
			source = src,
			codeOrPointer = code,
			xBits = xB,
			yBits = yB,
			lxBits = 0,
			lyBits = 0,
			rxBits = 0,
			ryBits = 0,
			pressed = pressed,
		}
	end
end

return RobloxAudioInputAdapter
