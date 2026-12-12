--!strict
--!native
--!optimize 2

--[[
	src/platform/android_input.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 43 Layer-5 opt-in `libandroid.so` `AInputQueue_*` / `AInputEvent_*` bridge (completing
	48/48 `libandroid.so` imports in `plt_manifest.luau`) and canonical `"SKYINP01"` input stream
	recorder, mirrored bit-for-bit in `tools/platform_layer5_twin.py`.

	Bound `.plt` symbols (ONLY when `enableLayer5 = true`):
	  1. `AInputQueue_attachLooper` (`0x02C4ADC0`)
	  2. `AInputQueue_detachLooper` (`0x02C4ABA0`)
	  3. `AInputQueue_getEvent` (`0x02C4AD50`)
	  4. `AInputQueue_preDispatchEvent` (`0x02C4AD80`)
	  5. `AInputQueue_finishEvent` (`0x02C4AD60`)
	  6. `AInputEvent_getType` (`0x02C4AD70`)
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local ErrnoDefs = require("./errno_defs")
local CoopLooper = require("./coop_looper")

type CpuState = AArch64Cpu.CpuState
type CoopLooperState = CoopLooper.CoopLooperState

export type InputEventRec = {
	handleVa: number,
	queueVa: number,
	eventType: number, -- 1=KEY, 2=MOTION
	action: number,
	keyOrPointer: number,
	xBits: number,
	yBits: number,
	preDispatched: boolean,
	popped: boolean,
	finished: boolean,
	handled: number,
}

export type InputQueueRec = {
	handleVa: number,
	looperVa: number,
	attached: boolean,
	ident: number,
	callbackRva: number,
	dataVa: number,
	pending: { number }, -- ordered FIFO of event handles
	pendingHead: number,
}

export type InputRecord = {
	opcode: number,
	flags: number,
	payload: buffer,
}

export type AndroidInputState = {
	queues: { [number]: InputQueueRec },
	queueOrder: { number },
	nextQueueSlot: number,
	events: { [number]: InputEventRec },
	nextEventSlot: number,
	records: { InputRecord },
	rollingFnv1a: number,
	getEventCount: number,
	finishEventCount: number,
	preDispatchCount: number,
}

local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193
local MAX_QUEUES = 16
local MAX_EVENTS = 28
local QUEUE_STRIDE = 16
local EVENT_STRIDE = 64

local AndroidInput = {}

AndroidInput.AINPUT_EVENT_TYPE_KEY = 1
AndroidInput.AINPUT_EVENT_TYPE_MOTION = 2
AndroidInput.ALOOPER_ID_INPUT = 2

-- Canonical `"SKYINP01"` opcodes
AndroidInput.OP_QUEUE_CREATE = 0x0001
AndroidInput.OP_QUEUE_ATTACH = 0x0002
AndroidInput.OP_QUEUE_DETACH = 0x0003
AndroidInput.OP_EVENT_ENQUEUE = 0x0004
AndroidInput.OP_EVENT_GET = 0x0005
AndroidInput.OP_EVENT_PREDISPATCH = 0x0006
AndroidInput.OP_EVENT_FINISH = 0x0007
AndroidInput.OP_EVENT_GET_TYPE = 0x0008
AndroidInput.OP_JNI_TOUCH = 0x0010
AndroidInput.OP_JNI_STICK = 0x0011
AndroidInput.OP_JNI_BUTTON = 0x0012
AndroidInput.OP_JNI_BACK = 0x0013
AndroidInput.OP_JNI_GAMEPAD_CONN = 0x0014
AndroidInput.OP_JNI_MOUSE = 0x0015
AndroidInput.OP_JNI_AUDIO_EVENT = 0x0016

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

local function appendRec(st: AndroidInputState, opcode: number, flags: number, payload: buffer)
	local plen = buffer.len(payload)
	local h = st.rollingFnv1a
	h = fnvU16(h, opcode)
	h = fnvU16(h, flags)
	h = fnvU32(h, plen)
	for i = 0, plen - 1 do
		h = fnvByte(h, buffer.readu8(payload, i))
	end
	st.rollingFnv1a = h
	table.insert(st.records, {
		opcode = opcode,
		flags = flags,
		payload = payload,
	})
end

local function packU32s(vals: { number }): buffer
	local n = #vals
	local b = buffer.create(n * 4)
	for i = 1, n do
		buffer.writeu32(b, (i - 1) * 4, bit32.band(vals[i], 0xFFFFFFFF))
	end
	return b
end

function AndroidInput.new(): AndroidInputState
	return {
		queues = {},
		queueOrder = {},
		nextQueueSlot = 0,
		events = {},
		nextEventSlot = 0,
		records = {},
		rollingFnv1a = FNV1A_OFFSET,
		getEventCount = 0,
		finishEventCount = 0,
		preDispatchCount = 0,
	}
end

function AndroidInput.createQueue(st: AndroidInputState): number
	local slot = st.nextQueueSlot
	if slot >= MAX_QUEUES then
		error("FAIL_CLOSED_AINPUTQUEUE_POOL_EXHAUSTED")
	end
	st.nextQueueSlot = slot + 1
	local handleVa = ErrnoDefs.AINPUT_QUEUE_POOL_BASE + slot * QUEUE_STRIDE
	st.queues[handleVa] = {
		handleVa = handleVa,
		looperVa = 0,
		attached = false,
		ident = 0,
		callbackRva = 0,
		dataVa = 0,
		pending = {},
		pendingHead = 1,
	}
	table.insert(st.queueOrder, handleVa)
	appendRec(st, AndroidInput.OP_QUEUE_CREATE, 0, packU32s({ handleVa }))
	return handleVa
end

function AndroidInput.enqueueEvent(
	st: AndroidInputState,
	cpu: CpuState?,
	queueVa: number,
	eventType: number,
	action: number,
	keyOrPointer: number,
	xBits: number,
	yBits: number,
	preDispatched: boolean?
): number
	local q = st.queues[bit32.band(queueVa, 0xFFFFFFFF)]
	if q == nil then
		error(string.format("FAIL_CLOSED_AINPUTQUEUE_INVALID_HANDLE: 0x%08X", queueVa))
	end
	local slot = st.nextEventSlot
	if slot >= MAX_EVENTS then
		error("FAIL_CLOSED_AINPUTEVENT_POOL_EXHAUSTED")
	end
	st.nextEventSlot = slot + 1
	local evVa = ErrnoDefs.AINPUT_EVENT_POOL_BASE + slot * EVENT_STRIDE
	local pre = preDispatched == true
	st.events[evVa] = {
		handleVa = evVa,
		queueVa = q.handleVa,
		eventType = bit32.band(eventType, 0xFFFFFFFF),
		action = bit32.band(action, 0xFFFFFFFF),
		keyOrPointer = bit32.band(keyOrPointer, 0xFFFFFFFF),
		xBits = bit32.band(xBits, 0xFFFFFFFF),
		yBits = bit32.band(yBits, 0xFFFFFFFF),
		preDispatched = pre,
		popped = false,
		finished = false,
		handled = 0,
	}
	if cpu ~= nil then
		AArch64Cpu.storeU32(cpu, evVa + 0, eventType)
		AArch64Cpu.storeU32(cpu, evVa + 4, action)
		AArch64Cpu.storeU32(cpu, evVa + 8, keyOrPointer)
		AArch64Cpu.storeU32(cpu, evVa + 12, xBits)
		AArch64Cpu.storeU32(cpu, evVa + 16, yBits)
		AArch64Cpu.storeU32(cpu, evVa + 20, if pre then 1 else 0)
	end
	table.insert(q.pending, evVa)
	appendRec(
		st,
		AndroidInput.OP_EVENT_ENQUEUE,
		if pre then 1 else 0,
		packU32s({ q.handleVa, evVa, eventType, action, keyOrPointer, xBits, yBits })
	)
	return evVa
end

function AndroidInput.recordJniEvent(st: AndroidInputState, opcode: number, flags: number, args: { number })
	appendRec(st, opcode, flags, packU32s(args))
end

function AndroidInput.pendingCount(st: AndroidInputState, queueVa: number): number
	local q = st.queues[bit32.band(queueVa, 0xFFFFFFFF)]
	if q == nil then
		return 0
	end
	local rem = #q.pending - q.pendingHead + 1
	return if rem > 0 then rem else 0
end

function AndroidInput.pollReadyQueue(st: AndroidInputState): (number, number, number)
	for i = 1, #st.queueOrder do
		local q = st.queues[st.queueOrder[i]]
		if q ~= nil and q.attached and q.pendingHead <= #q.pending then
			return q.ident, q.callbackRva, q.dataVa
		end
	end
	return -1, 0, 0
end

function AndroidInput.serializeStream(st: AndroidInputState): buffer
	local bodyBytes = 0
	for i = 1, #st.records do
		local plen = buffer.len(st.records[i].payload)
		local padded = bit32.band(plen + 3, 0xFFFFFFFC)
		bodyBytes += 8 + padded
	end
	local out = buffer.create(20 + bodyBytes)
	buffer.writestring(out, 0, "SKYINP01")
	buffer.writeu32(out, 8, 1) -- version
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

function AndroidInput.registerLayer5Handlers(
	st: AndroidInputState,
	coop: CoopLooperState?,
	regSym: (string, (CpuState) -> ()) -> ()
)
	if coop ~= nil then
		coop.inputReadyHook = function(): (number, number, number)
			return AndroidInput.pollReadyQueue(st)
		end
	end

	-- void AInputQueue_attachLooper(AInputQueue* queue, ALooper* looper, int ident, ALooper_callbackFunc cb, void* data)
	regSym("AInputQueue_attachLooper", function(cpu: CpuState)
		local qLo, qHi = AArch64Cpu.getX(cpu, 0)
		local lLo, _ = AArch64Cpu.getX(cpu, 1)
		local ident = AArch64Cpu.getW(cpu, 2)
		local cbLo, _ = AArch64Cpu.getX(cpu, 3)
		local dataLo, _ = AArch64Cpu.getX(cpu, 4)
		if qHi ~= 0 or qLo == 0 then
			error("FAIL_CLOSED_AINPUTQUEUE_INVALID_HANDLE: NULL queue in attachLooper")
		end
		local qVa = bit32.band(qLo, 0xFFFFFFFF)
		local q = st.queues[qVa]
		if q == nil then
			error(string.format("FAIL_CLOSED_AINPUTQUEUE_INVALID_HANDLE: 0x%08X", qVa))
		end
		local signedIdent = if ident >= 0x80000000 then ident - 4294967296 else ident
		q.looperVa = bit32.band(lLo, 0xFFFFFFFF)
		q.attached = true
		q.ident = signedIdent
		q.callbackRva = bit32.band(cbLo, 0xFFFFFFFF)
		q.dataVa = bit32.band(dataLo, 0xFFFFFFFF)
		appendRec(st, AndroidInput.OP_QUEUE_ATTACH, 0, packU32s({ qVa, q.looperVa, ident, q.callbackRva, q.dataVa }))
	end)

	-- void AInputQueue_detachLooper(AInputQueue* queue)
	regSym("AInputQueue_detachLooper", function(cpu: CpuState)
		local qLo, qHi = AArch64Cpu.getX(cpu, 0)
		if qHi ~= 0 or qLo == 0 then
			error("FAIL_CLOSED_AINPUTQUEUE_INVALID_HANDLE: NULL queue in detachLooper")
		end
		local qVa = bit32.band(qLo, 0xFFFFFFFF)
		local q = st.queues[qVa]
		if q == nil then
			error(string.format("FAIL_CLOSED_AINPUTQUEUE_INVALID_HANDLE: 0x%08X", qVa))
		end
		q.attached = false
		q.looperVa = 0
		q.callbackRva = 0
		q.dataVa = 0
		appendRec(st, AndroidInput.OP_QUEUE_DETACH, 0, packU32s({ qVa }))
	end)

	-- int32_t AInputQueue_getEvent(AInputQueue* queue, AInputEvent** outEvent)
	regSym("AInputQueue_getEvent", function(cpu: CpuState)
		local qLo, qHi = AArch64Cpu.getX(cpu, 0)
		local outLo, outHi = AArch64Cpu.getX(cpu, 1)
		if qHi ~= 0 or qLo == 0 or (outLo == 0 and outHi == 0) then
			AArch64Cpu.setW(cpu, 0, bit32.band(-ErrnoDefs.EINVAL, 0xFFFFFFFF))
			return
		end
		local qVa = bit32.band(qLo, 0xFFFFFFFF)
		local q = st.queues[qVa]
		if q == nil then
			AArch64Cpu.setW(cpu, 0, bit32.band(-ErrnoDefs.EINVAL, 0xFFFFFFFF))
			return
		end
		st.getEventCount += 1
		if q.pendingHead > #q.pending then
			-- Empty queue: return -EAGAIN (-11) WITHOUT clobbering *outEvent
			AArch64Cpu.setW(cpu, 0, bit32.band(-ErrnoDefs.EAGAIN, 0xFFFFFFFF))
			return
		end
		local evVa = q.pending[q.pendingHead]
		q.pendingHead += 1
		local ev = st.events[evVa]
		if ev ~= nil then
			ev.popped = true
		end
		AArch64Cpu.storeU64(cpu, bit32.band(outLo, 0xFFFFFFFF), evVa, 0)
		appendRec(st, AndroidInput.OP_EVENT_GET, 0, packU32s({ qVa, evVa }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- int32_t AInputQueue_preDispatchEvent(AInputQueue* queue, AInputEvent* event)
	regSym("AInputQueue_preDispatchEvent", function(cpu: CpuState)
		local qLo, qHi = AArch64Cpu.getX(cpu, 0)
		local eLo, eHi = AArch64Cpu.getX(cpu, 1)
		if qHi ~= 0 or qLo == 0 or eHi ~= 0 or eLo == 0 then
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local qVa = bit32.band(qLo, 0xFFFFFFFF)
		local evVa = bit32.band(eLo, 0xFFFFFFFF)
		local ev = st.events[evVa]
		if st.queues[qVa] == nil or ev == nil or ev.queueVa ~= qVa or ev.finished then
			error(string.format("FAIL_CLOSED_AINPUTEVENT_INVALID: q=0x%08X ev=0x%08X", qVa, evVa))
		end
		st.preDispatchCount += 1
		local consumed = if ev.preDispatched then 1 else 0
		appendRec(st, AndroidInput.OP_EVENT_PREDISPATCH, consumed, packU32s({ qVa, evVa, consumed }))
		AArch64Cpu.setW(cpu, 0, consumed)
	end)

	-- void AInputQueue_finishEvent(AInputQueue* queue, AInputEvent* event, int handled)
	regSym("AInputQueue_finishEvent", function(cpu: CpuState)
		local qLo, qHi = AArch64Cpu.getX(cpu, 0)
		local eLo, eHi = AArch64Cpu.getX(cpu, 1)
		local handled = if AArch64Cpu.getW(cpu, 2) ~= 0 then 1 else 0
		if qHi ~= 0 or qLo == 0 or eHi ~= 0 or eLo == 0 then
			error("FAIL_CLOSED_AINPUTEVENT_INVALID: NULL in finishEvent")
		end
		local qVa = bit32.band(qLo, 0xFFFFFFFF)
		local evVa = bit32.band(eLo, 0xFFFFFFFF)
		local ev = st.events[evVa]
		if st.queues[qVa] == nil or ev == nil or ev.queueVa ~= qVa or ev.finished then
			error(string.format("FAIL_CLOSED_AINPUTEVENT_INVALID: finish q=0x%08X ev=0x%08X", qVa, evVa))
		end
		ev.finished = true
		ev.handled = handled
		st.finishEventCount += 1
		appendRec(st, AndroidInput.OP_EVENT_FINISH, handled, packU32s({ qVa, evVa, handled }))
	end)

	-- int32_t AInputEvent_getType(const AInputEvent* event)
	regSym("AInputEvent_getType", function(cpu: CpuState)
		local eLo, eHi = AArch64Cpu.getX(cpu, 0)
		if eHi ~= 0 or eLo == 0 then
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local evVa = bit32.band(eLo, 0xFFFFFFFF)
		local ev = st.events[evVa]
		if ev == nil then
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		appendRec(st, AndroidInput.OP_EVENT_GET_TYPE, 0, packU32s({ evVa, ev.eventType }))
		AArch64Cpu.setW(cpu, 0, ev.eventType)
	end)
end

return AndroidInput
