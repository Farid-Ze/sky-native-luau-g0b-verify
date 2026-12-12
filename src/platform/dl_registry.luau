--!strict
--!native
--!optimize 2

--[[
	src/platform/dl_registry.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Deterministic dynamic linker (`dlopen`, `dlsym`, `dlclose`, `dlerror`) registry.
	Empty by default: ZERO fake libraries or dummy pointers pre-populated.
	Unregistered libraries (e.g. `libvulkan.so` / `libvulkan.so.1` in Layer 2) return `NULL (0)`
	and record a POSIX-compliant one-shot error string in `ErrnoDefs.DLERROR_BUF_VA` (`0x7FFD0400`).
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local ErrnoDefs = require("./errno_defs")

type CpuState = AArch64Cpu.CpuState

export type DlLibraryRecord = {
	name: string,
	handleVa: number,
	refCount: number,
	symbols: { [string]: number },
}

export type DlState = {
	librariesByName: { [string]: DlLibraryRecord },
	librariesByHandle: { [number]: DlLibraryRecord },
	nextHandleOffset: number,
	pendingError: string?,
	openCalls: number,
	symCalls: number,
	closeCalls: number,
	failedOpens: { string },
	failedSyms: { string },
}

local DL_HANDLE_STRIDE = 16
local DLERROR_MAX_BYTES = 511

local DlRegistry = {}

function DlRegistry.new(initialLibraries: { [string]: { [string]: number } }?): DlState
	local st: DlState = {
		librariesByName = {},
		librariesByHandle = {},
		nextHandleOffset = 0,
		pendingError = nil,
		openCalls = 0,
		symCalls = 0,
		closeCalls = 0,
		failedOpens = {},
		failedSyms = {},
	}
	if initialLibraries ~= nil then
		-- Deterministic ascending key registration
		local names: { string } = {}
		for k in pairs(initialLibraries) do
			table.insert(names, k)
		end
		table.sort(names)
		for i = 1, #names do
			local nm = names[i]
			DlRegistry.registerLibrary(st, nm, initialLibraries[nm])
		end
	end
	return st
end

function DlRegistry.registerLibrary(st: DlState, soname: string, symbolMap: { [string]: number }): number
	local existing = st.librariesByName[soname]
	if existing ~= nil then
		for k, v in pairs(symbolMap) do
			existing.symbols[k] = bit32.band(v, 0xFFFFFFFF)
		end
		return existing.handleVa
	end
	local handleVa = ErrnoDefs.DL_HANDLE_BASE + st.nextHandleOffset
	st.nextHandleOffset += DL_HANDLE_STRIDE
	local symsCopy: { [string]: number } = {}
	for k, v in pairs(symbolMap) do
		symsCopy[k] = bit32.band(v, 0xFFFFFFFF)
	end
	local rec: DlLibraryRecord = {
		name = soname,
		handleVa = handleVa,
		refCount = 0,
		symbols = symsCopy,
	}
	st.librariesByName[soname] = rec
	st.librariesByHandle[handleVa] = rec
	return handleVa
end

local function setPendingError(st: DlState, cpu: CpuState, msg: string)
	local truncated = if #msg > DLERROR_MAX_BYTES then string.sub(msg, 1, DLERROR_MAX_BYTES) else msg
	st.pendingError = truncated
	local base = ErrnoDefs.DLERROR_BUF_VA
	for i = 1, #truncated do
		AArch64Cpu.storeU8(cpu, base + i - 1, string.byte(truncated, i))
	end
	AArch64Cpu.storeU8(cpu, base + #truncated, 0)
end

function DlRegistry.registerLayer2Handlers(st: DlState, regSym: (string, (CpuState) -> ()) -> ())
	regSym("dlopen", function(cpu: CpuState)
		st.openCalls += 1
		local nameLo, nameHi = AArch64Cpu.getX(cpu, 0)
		local name = ErrnoDefs.readGuestCStr(cpu, nameLo, nameHi, 1024)
		if name == nil then
			-- POSIX `dlopen(NULL, flags)` returns handle to global/main table if any registered
			local mainRec = st.librariesByName["__MAIN__"]
			if mainRec ~= nil then
				mainRec.refCount += 1
				AArch64Cpu.setX(cpu, 0, mainRec.handleVa, 0)
				return
			end
			setPendingError(st, cpu, "dlopen failed: library not registered in Scenario B sandbox: <NULL>")
			table.insert(st.failedOpens, "<NULL>")
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local rec = st.librariesByName[name]
		if rec == nil then
			setPendingError(st, cpu, "dlopen failed: library not registered in Scenario B sandbox: " .. name)
			table.insert(st.failedOpens, name)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		rec.refCount += 1
		AArch64Cpu.setX(cpu, 0, rec.handleVa, 0)
	end)

	regSym("dlsym", function(cpu: CpuState)
		st.symCalls += 1
		local hLo, hHi = AArch64Cpu.getX(cpu, 0)
		local symLo, symHi = AArch64Cpu.getX(cpu, 1)
		local sym = ErrnoDefs.readGuestCStr(cpu, symLo, symHi, 1024)
		if sym == nil or #sym == 0 then
			setPendingError(st, cpu, "dlsym failed: symbol not registered: <NULL>")
			table.insert(st.failedSyms, "<NULL>")
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		-- RTLD_DEFAULT (0) searches explicitly registered libraries in deterministic handle order
		if hLo == 0 and hHi == 0 then
			local foundRva: number? = nil
			local bestHandle = 0xFFFFFFFF
			for handleVa, rec in pairs(st.librariesByHandle) do
				local rva = rec.symbols[sym]
				if rva ~= nil and handleVa < bestHandle then
					bestHandle = handleVa
					foundRva = rva
				end
			end
			if foundRva ~= nil then
				AArch64Cpu.setX(cpu, 0, foundRva, 0)
				return
			end
			setPendingError(st, cpu, "dlsym failed: symbol not registered: " .. sym)
			table.insert(st.failedSyms, sym)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		if hHi ~= 0 then
			setPendingError(st, cpu, "dlsym failed: invalid library handle for symbol: " .. sym)
			table.insert(st.failedSyms, sym)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local rec = st.librariesByHandle[bit32.band(hLo, 0xFFFFFFFF)]
		if rec == nil or rec.refCount <= 0 then
			setPendingError(st, cpu, "dlsym failed: invalid or closed handle for symbol: " .. sym)
			table.insert(st.failedSyms, sym)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local rva = rec.symbols[sym]
		if rva == nil then
			setPendingError(st, cpu, "dlsym failed: symbol not registered: " .. sym)
			table.insert(st.failedSyms, sym)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		AArch64Cpu.setX(cpu, 0, rva, 0)
	end)

	regSym("dlclose", function(cpu: CpuState)
		st.closeCalls += 1
		local hLo, hHi = AArch64Cpu.getX(cpu, 0)
		if hHi ~= 0 then
			setPendingError(st, cpu, "dlclose failed: invalid handle")
			AArch64Cpu.setW(cpu, 0, 0xFFFFFFFF)
			return
		end
		local rec = st.librariesByHandle[bit32.band(hLo, 0xFFFFFFFF)]
		if rec == nil or rec.refCount <= 0 then
			setPendingError(st, cpu, "dlclose failed: invalid or already-closed handle")
			AArch64Cpu.setW(cpu, 0, 0xFFFFFFFF)
			return
		end
		rec.refCount -= 1
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("dlerror", function(cpu: CpuState)
		if st.pendingError == nil then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		-- POSIX: returning dlerror clears pending error so next call returns NULL
		st.pendingError = nil
		AArch64Cpu.setX(cpu, 0, ErrnoDefs.DLERROR_BUF_VA, 0)
	end)
end

return DlRegistry
