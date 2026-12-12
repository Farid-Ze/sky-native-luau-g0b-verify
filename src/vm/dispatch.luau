--!strict
--!native
--!optimize 2

--[[
	src/vm/dispatch.luau
	Dense integer-indexed indirect function/vtable dispatch tables (`table.create`)
	and deterministic virtual AAPCS64 `sp` checkpointing + LIFO RAII cleanup stack
	unwound under stackless `pcall`/`xpcall` (Reference Spec Section 2.2).
]]

local Memory = require("./memory")
type LinearMemory = Memory.LinearMemory

export type DestructorFn = (mem: LinearMemory, objPtr: number) -> ()

export type CleanupEntry = {
	dtorId: number,
	objPtr: number,
}

export type UnwindState = {
	mem: LinearMemory,
	cleanupStack: { CleanupEntry },
	cleanupTop: number,
	dtorTable: { DestructorFn },
}

export type DispatchTable<Fn> = {
	funcs: { Fn },
	sigTags: { number },
	count: number,
}

local Dispatch = {}

function Dispatch.createTable<Fn>(capacity: number): DispatchTable<Fn>
	return {
		funcs = table.create(capacity),
		sigTags = table.create(capacity, 0),
		count = 0,
	}
end

function Dispatch.register<Fn>(tbl: DispatchTable<Fn>, fn: Fn, sigTag: number?): number
	local id: number = tbl.count + 1
	tbl.count = id
	tbl.funcs[id] = fn
	tbl.sigTags[id] = if sigTag ~= nil then sigTag else 0
	return id
end

function Dispatch.resolve<Fn>(tbl: DispatchTable<Fn>, fnId: number, expectedSigTag: number?): Fn
	if fnId < 1 or fnId > tbl.count then
		error("Invalid indirect function ID dispatch trap")
	end
	if expectedSigTag ~= nil and tbl.sigTags[fnId] ~= expectedSigTag then
		error("Indirect function signature tag mismatch trap")
	end
	return tbl.funcs[fnId]
end

function Dispatch.resolveVtableSlot<Fn>(
	mem: LinearMemory,
	tbl: DispatchTable<Fn>,
	thisPtr: number,
	slotByteOffset: number,
	expectedSigTag: number?
): Fn
	local vptr: number = buffer.readu32(mem.buf, thisPtr)
	local fnId: number = buffer.readu32(mem.buf, vptr + slotByteOffset)
	return Dispatch.resolve(tbl, fnId, expectedSigTag)
end

function Dispatch.resolveVtableSlot64<Fn>(
	mem: LinearMemory,
	tbl: DispatchTable<Fn>,
	thisPtrLo: number,
	thisPtrHi: number,
	slotByteOffset: number,
	expectedSigTag: number?
): Fn
	if thisPtrHi ~= 0 then
		error("64-bit thisPtr high word non-zero in 32-bit LinearMemory dispatch trap")
	end
	local buf: buffer = mem.buf
	local vptrLo: number, vptrHi: number = Memory.readu64(buf, thisPtrLo)
	if vptrHi ~= 0 then
		error("64-bit vptr high word non-zero in 32-bit LinearMemory dispatch trap")
	end
	local fnIdLo: number, fnIdHi: number = Memory.readu64(buf, vptrLo + slotByteOffset)
	if fnIdHi ~= 0 then
		error("64-bit vtable slot fnId high word non-zero dispatch trap")
	end
	return Dispatch.resolve(tbl, fnIdLo, expectedSigTag)
end

function Dispatch.createUnwindState(mem: LinearMemory, dtorCapacity: number?): UnwindState
	local cap: number = if dtorCapacity ~= nil then dtorCapacity else 32
	return {
		mem = mem,
		cleanupStack = table.create(cap),
		cleanupTop = 0,
		dtorTable = table.create(cap),
	}
end

function Dispatch.registerDestructor(state: UnwindState, dtor: DestructorFn): number
	local id: number = #state.dtorTable + 1
	state.dtorTable[id] = dtor
	return id
end

function Dispatch.pushCleanup(state: UnwindState, dtorId: number, objPtr: number)
	local top: number = state.cleanupTop + 1
	state.cleanupTop = top
	state.cleanupStack[top] = {
		dtorId = dtorId,
		objPtr = objPtr,
	}
end

function Dispatch.unwindTo(state: UnwindState, savedSp: number, savedCleanupTop: number)
	while state.cleanupTop > savedCleanupTop do
		local idx: number = state.cleanupTop
		local entry: CleanupEntry = state.cleanupStack[idx]
		state.cleanupStack[idx] = nil :: any
		state.cleanupTop = idx - 1
		local dtor: DestructorFn = state.dtorTable[entry.dtorId]
		dtor(state.mem, entry.objPtr)
	end
	Memory.spRestore(state.mem, savedSp)
end

function Dispatch.tryScope(
	state: UnwindState,
	body: () -> number,
	catchHandler: (err: any) -> number
): number
	local savedSp: number = state.mem.sp
	local savedTop: number = state.cleanupTop
	local ok: boolean, res: any = pcall(body)
	if ok then
		Dispatch.unwindTo(state, savedSp, savedTop)
		return res :: number
	else
		Dispatch.unwindTo(state, savedSp, savedTop)
		return catchHandler(res)
	end
end

return Dispatch
