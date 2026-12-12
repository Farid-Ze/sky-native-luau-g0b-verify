--!strict
--!native
--!optimize 2

--[[
	src/platform/posix_clock_env.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Deterministic virtual monotonic & wall-clock engine, civil calendar (`gmtime_r`/`localtime_r`/
	`localtime`/`strftime`), Android OS environment (`getauxval`, `__system_property_get`, `getenv`,
	`sysconf`, `getpid`, `gettid`, `pthread_gettid_np`, `sched_yield`), guest signal-mask bookkeeping
	(`sigemptyset`/`sigfillset`/`sigaddset`/`sigdelset`/`sigprocmask`/`pthread_sigmask`/`sigaction`/
	`sigsetjmp`/`_armv7_tick`), and structured ring-buffer `__android_log_{write,print,vprint}`
	delegating varargs/`va_list` formatting to frozen `src/vm/fmt_parse.luau`.
	ZERO host `os.*`/`io.*`/`debug.*` calls, ZERO silent log discard.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local Int64 = require("../vm/int64")
local Float754 = require("../vm/float754")
local FmtParse = require("../vm/fmt_parse")
local ErrnoDefs = require("./errno_defs")

type CpuState = AArch64Cpu.CpuState
export type UopVmState = { retSp: number }
type FmtHost = FmtParse.FmtHost

export type LogEntry = {
	priority: number,
	tag: string,
	message: string,
}

export type ClockEnvConfig = {
	realtimeEpochSec: number?,
	monoNsLo: number?,
	monoNsHi: number?,
	stepNs: number?,
	sysProps: { [string]: string }?,
	env: { [string]: string }?,
	logRingCap: number?,
}

export type ClockEnvState = {
	realtimeEpochSec: number,
	monoNsLo: number,
	monoNsHi: number,
	stepNs: number,
	sysProps: { [string]: string },
	env: { [string]: string },
	envGuestVas: { [string]: number },
	sigMaskLo: number,
	sigMaskHi: number,
	sigActions: { [number]: buffer },
	logRing: { LogEntry },
	logRingCap: number,
	logTotalCount: number,
	logDigestFnv1a: number,
	longjmpCount: number,
	pendingUnwindEnv: number,
}

local NS_PER_SEC = 1000000000
local PID_CONST = 1001
local HWCAP_ARMV8_BASE = 0x000000FF -- FP|ASIMD|EVTSTRM|AES|PMULL|SHA1|SHA2|CRC32 (HWCAP_CPUID bit 11 = 0)
local SIGACTION_BYTES = 32
local DEFAULT_EPOCH_SEC = 1700000000
local DEFAULT_LOG_CAP = 256

local PosixClockEnv = {}

local function fnv1aUpdateByte(h: number, b: number): number
	local x = bit32.bxor(h, bit32.band(b, 0xFF))
	-- 32-bit FNV prime 16777619 = 0x01000193 (exact via Int64.mul32)
	return Int64.mul32(x, 0x01000193)
end

local function fnv1aUpdateStr(h: number, s: string): number
	local cur = h
	for i = 1, #s do
		cur = fnv1aUpdateByte(cur, string.byte(s, i))
	end
	return cur
end

local function fnv1aUpdateU32(h: number, v: number): number
	local cur = fnv1aUpdateByte(h, v)
	cur = fnv1aUpdateByte(cur, bit32.rshift(v, 8))
	cur = fnv1aUpdateByte(cur, bit32.rshift(v, 16))
	return fnv1aUpdateByte(cur, bit32.rshift(v, 24))
end

function PosixClockEnv.new(config: ClockEnvConfig?): ClockEnvState
	local cfg = config or ({} :: ClockEnvConfig)
	local sysPropsCopy: { [string]: string } = {}
	if cfg.sysProps ~= nil then
		for k, v in pairs(cfg.sysProps) do
			sysPropsCopy[k] = v
		end
	end
	local envCopy: { [string]: string } = {}
	if cfg.env ~= nil then
		for k, v in pairs(cfg.env) do
			envCopy[k] = v
		end
	end
	return {
		realtimeEpochSec = if cfg.realtimeEpochSec ~= nil then cfg.realtimeEpochSec else DEFAULT_EPOCH_SEC,
		monoNsLo = if cfg.monoNsLo ~= nil then bit32.band(cfg.monoNsLo, 0xFFFFFFFF) else 0,
		monoNsHi = if cfg.monoNsHi ~= nil then bit32.band(cfg.monoNsHi, 0xFFFFFFFF) else 0,
		stepNs = if cfg.stepNs ~= nil then bit32.band(cfg.stepNs, 0xFFFFFFFF) else 0,
		sysProps = sysPropsCopy,
		env = envCopy,
		envGuestVas = {},
		sigMaskLo = 0,
		sigMaskHi = 0,
		sigActions = {},
		logRing = {},
		logRingCap = if cfg.logRingCap ~= nil and cfg.logRingCap > 0 then cfg.logRingCap else DEFAULT_LOG_CAP,
		logTotalCount = 0,
		logDigestFnv1a = 0x811C9DC5,
		longjmpCount = 0,
		pendingUnwindEnv = 0,
	}
end

function PosixClockEnv.materializeEnvStrings(cpu: CpuState, st: ClockEnvState)
	table.clear(st.envGuestVas)
	local keys: { string } = {}
	for k in pairs(st.env) do
		table.insert(keys, k)
	end
	table.sort(keys)
	local cursor = ErrnoDefs.ENV_STR_POOL_BASE
	for i = 1, #keys do
		local k = keys[i]
		local val = st.env[k]
		local need = #val + 1
		if cursor + need > ErrnoDefs.ENV_STR_POOL_LIMIT then
			error("FAIL_CLOSED_PLATFORM_ENV_POOL_OVERFLOW")
		end
		st.envGuestVas[k] = cursor
		for j = 1, #val do
			AArch64Cpu.storeU8(cpu, cursor + j - 1, string.byte(val, j))
		end
		AArch64Cpu.storeU8(cpu, cursor + #val, 0)
		cursor += need
	end
end

function PosixClockEnv.advanceNs(st: ClockEnvState, deltaLo: number, deltaHi: number)
	local nLo, nHi = Int64.add64(st.monoNsLo, st.monoNsHi, bit32.band(deltaLo, 0xFFFFFFFF), bit32.band(deltaHi, 0xFFFFFFFF))
	st.monoNsLo = nLo
	st.monoNsHi = nHi
end

local function stepClock(st: ClockEnvState)
	if st.stepNs > 0 then
		PosixClockEnv.advanceNs(st, st.stepNs, 0)
	end
end

local function splitMonoSecNsec(st: ClockEnvState): (number, number, number)
	local qLo, qHi, rLo, _ = Int64.udivmod64(st.monoNsLo, st.monoNsHi, NS_PER_SEC, 0)
	return qLo, qHi, rLo
end

local function epochToU64(sec: number): (number, number)
	if sec >= 0 then
		local hi = math.floor(sec / 4294967296)
		local lo = sec - hi * 4294967296
		return bit32.band(lo, 0xFFFFFFFF), bit32.band(hi, 0xFFFFFFFF)
	end
	local pos = -sec
	local hi = math.floor(pos / 4294967296)
	local lo = pos - hi * 4294967296
	return Int64.neg64(bit32.band(lo, 0xFFFFFFFF), bit32.band(hi, 0xFFFFFFFF))
end

local function getRealtimeSecNsec(st: ClockEnvState): (number, number, number)
	local mSecLo, mSecHi, nsec = splitMonoSecNsec(st)
	local baseLo, baseHi = epochToU64(st.realtimeEpochSec)
	local rSecLo, rSecHi = Int64.add64(baseLo, baseHi, mSecLo, mSecHi)
	return rSecLo, rSecHi, nsec
end

local function appendLog(st: ClockEnvState, prio: number, tag: string, msg: string)
	st.logTotalCount += 1
	local p32 = bit32.band(prio, 0xFFFFFFFF)
	local h = st.logDigestFnv1a
	h = fnv1aUpdateU32(h, p32)
	h = fnv1aUpdateU32(h, #tag)
	h = fnv1aUpdateStr(h, tag)
	h = fnv1aUpdateU32(h, #msg)
	h = fnv1aUpdateStr(h, msg)
	st.logDigestFnv1a = h

	local entry: LogEntry = {
		priority = p32,
		tag = tag,
		message = msg,
	}
	if #st.logRing < st.logRingCap then
		table.insert(st.logRing, entry)
	else
		local slot = ((st.logTotalCount - 1) % st.logRingCap) + 1
		st.logRing[slot] = entry
	end
end

-- Helper using frozen `src/vm/fmt_parse.luau` with zero duplication of IEEE-754 formatting
function PosixClockEnv.formatWithFmtParse(
	cpu: CpuState,
	mode: string,
	fmtLo: number,
	fmtHi: number,
	arg3Lo: number,
	arg3Hi: number
): string
	local captured: { string } = {}
	local reportedLen = 0
	local maxLen = 16384
	local scratchBase = ErrnoDefs.FMT_SCRATCH_VA
	local host: FmtHost = {
		loadU8 = function(addr: number): number
			return AArch64Cpu.loadU8(cpu, addr)
		end,
		storeU8 = function(addr: number, val: number)
			local off = bit32.band(addr - scratchBase, 0xFFFFFFFF)
			if off < maxLen then
				captured[off + 1] = string.char(bit32.band(val, 0xFF))
			end
		end,
		loadU16 = function(addr: number): number
			return AArch64Cpu.loadU16(cpu, addr)
		end,
		storeU16 = function(addr: number, val: number)
			AArch64Cpu.storeU16(cpu, addr, val)
		end,
		loadU32 = function(addr: number): number
			return AArch64Cpu.loadU32(cpu, addr)
		end,
		storeU32 = function(addr: number, val: number)
			AArch64Cpu.storeU32(cpu, addr, val)
		end,
		loadU64 = function(addr: number): (number, number)
			return AArch64Cpu.loadU64(cpu, addr)
		end,
		storeU64 = function(addr: number, lo: number, hi: number)
			AArch64Cpu.storeU64(cpu, addr, lo, hi)
		end,
		getX = function(r: number): (number, number)
			if mode == "snprintf" or mode == "vsnprintf" then
				if r == 0 then
					return scratchBase, 0
				elseif r == 1 then
					return maxLen, 0
				elseif r == 2 then
					return fmtLo, fmtHi
				elseif r == 3 and mode == "vsnprintf" then
					return arg3Lo, arg3Hi
				end
			elseif mode == "sprintf" then
				if r == 0 then
					return scratchBase, 0
				elseif r == 1 then
					return fmtLo, fmtHi
				end
			end
			return AArch64Cpu.getX(cpu, r)
		end,
		setX = function(r: number, lo: number, _hi: number)
			if r == 0 then
				reportedLen = lo
			end
		end,
		getD = function(v: number): (number, number)
			return AArch64Cpu.getD(cpu, v)
		end,
		setD = function(v: number, lo: number, hi: number)
			AArch64Cpu.setD(cpu, v, lo, hi)
		end,
		setS = function(v: number, sBits: number)
			AArch64Cpu.setS(cpu, v, sBits)
		end,
		getSpLo = function(): number
			return cpu.spLo
		end,
		allocHeap = function(sz: number): (number, number)
			local p = AArch64Cpu.heapAlloc(cpu, sz, 16, false)
			return p, 0
		end,
		getStrtokSave = function(): (number, number)
			return cpu.strtokSavePtrLo, cpu.strtokSavePtrHi
		end,
		setStrtokSave = function(lo: number, hi: number)
			cpu.strtokSavePtrLo = lo
			cpu.strtokSavePtrHi = hi
		end,
	}
	FmtParse.callHle(host, mode)
	local keep = if mode == "sprintf"
		then (if reportedLen < maxLen then reportedLen else maxLen)
		else (if reportedLen < maxLen - 1 then reportedLen else maxLen - 1)
	if keep <= 0 then
		return ""
	end
	return table.concat(captured, "", 1, keep)
end

-- Full AAPCS64 `printf(fmt [X0], X1..X7, D0..D7, [SP+0]...)` via virtual `va_list` over frozen `FmtParse`
function PosixClockEnv.formatPrintf(cpu: CpuState, fmtLo: number, fmtHi: number): string
	local captured: { string } = {}
	local reportedLen = 0
	local maxLen = 16384
	local scratchBase = ErrnoDefs.FMT_SCRATCH_VA
	local vVaBase = 0x7FF00000
	local vGrBase = 0x7FF00100
	local vGrTop = vGrBase + 56 -- 7 GP regs X1..X7
	local vVrBase = 0x7FF00200
	local vVrTop = vVrBase + 128 -- 8 FP regs D0..D7 (16 B stride)

	local host: FmtHost = {
		loadU8 = function(addr: number): number
			return AArch64Cpu.loadU8(cpu, addr)
		end,
		storeU8 = function(addr: number, val: number)
			local off = bit32.band(addr - scratchBase, 0xFFFFFFFF)
			if off < maxLen then
				captured[off + 1] = string.char(bit32.band(val, 0xFF))
			end
		end,
		loadU16 = function(addr: number): number
			return AArch64Cpu.loadU16(cpu, addr)
		end,
		storeU16 = function(addr: number, val: number)
			AArch64Cpu.storeU16(cpu, addr, val)
		end,
		loadU32 = function(addr: number): number
			local a = bit32.band(addr, 0xFFFFFFFF)
			if a == vVaBase + 24 then
				return 0xFFFFFFC8 -- __gr_offs = -56
			elseif a == vVaBase + 28 then
				return 0xFFFFFF80 -- __vr_offs = -128
			end
			return AArch64Cpu.loadU32(cpu, a)
		end,
		storeU32 = function(addr: number, val: number)
			AArch64Cpu.storeU32(cpu, addr, val)
		end,
		loadU64 = function(addr: number): (number, number)
			local a = bit32.band(addr, 0xFFFFFFFF)
			if a == vVaBase + 0 then
				return cpu.spLo, cpu.spHi
			elseif a == vVaBase + 8 then
				return vGrTop, 0
			elseif a == vVaBase + 16 then
				return vVrTop, 0
			elseif a >= vGrBase and a < vGrTop then
				local idx = math.floor((a - vGrBase) / 8)
				return AArch64Cpu.getX(cpu, 1 + idx)
			elseif a >= vVrBase and a < vVrTop then
				local idx = math.floor((a - vVrBase) / 16)
				return AArch64Cpu.getD(cpu, idx)
			end
			return AArch64Cpu.loadU64(cpu, a)
		end,
		storeU64 = function(addr: number, lo: number, hi: number)
			AArch64Cpu.storeU64(cpu, addr, lo, hi)
		end,
		getX = function(r: number): (number, number)
			if r == 0 then
				return scratchBase, 0
			elseif r == 1 then
				return maxLen, 0
			elseif r == 2 then
				return fmtLo, fmtHi
			elseif r == 3 then
				return vVaBase, 0
			end
			return AArch64Cpu.getX(cpu, r)
		end,
		setX = function(r: number, lo: number, _hi: number)
			if r == 0 then
				reportedLen = lo
			end
		end,
		getD = function(v: number): (number, number)
			return AArch64Cpu.getD(cpu, v)
		end,
		setD = function(v: number, lo: number, hi: number)
			AArch64Cpu.setD(cpu, v, lo, hi)
		end,
		setS = function(v: number, sBits: number)
			AArch64Cpu.setS(cpu, v, sBits)
		end,
		getSpLo = function(): number
			return cpu.spLo
		end,
		allocHeap = function(sz: number): (number, number)
			local p = AArch64Cpu.heapAlloc(cpu, sz, 16, false)
			return p, 0
		end,
		getStrtokSave = function(): (number, number)
			return cpu.strtokSavePtrLo, cpu.strtokSavePtrHi
		end,
		setStrtokSave = function(lo: number, hi: number)
			cpu.strtokSavePtrLo = lo
			cpu.strtokSavePtrHi = hi
		end,
	}
	FmtParse.callHle(host, "vsnprintf")
	local keep = if reportedLen < maxLen - 1 then reportedLen else maxLen - 1
	if keep <= 0 then
		return ""
	end
	return table.concat(captured, "", 1, keep)
end

local YDAY_OFFSETS: { number } = { 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334 }

-- Exact Howard Hinnant `civil_from_days` for signed 64-bit UNIX timestamp (UTC)
local function decomposeUnixTimeToTm(cpu: CpuState, tLo: number, tHi: number, outVa: number)
	-- Signed divide by 86400 (Euclidean floor)
	local qLo, qHi, rLo, rHi = Int64.sdivmod64(tLo, tHi, 86400, 0)
	local isRemNeg = bit32.band(rHi, 0x80000000) ~= 0
	local remSec = if isRemNeg then (rLo - 4294967296) else rLo
	if remSec < 0 then
		remSec += 86400
		qLo, qHi = Int64.sub64(qLo, qHi, 1, 0)
	end
	local isDaysNeg = bit32.band(qHi, 0x80000000) ~= 0
	local days = if isDaysNeg
		then -((bit32.bnot(qHi) * 4294967296) + bit32.bnot(qLo) + 1)
		else (qHi * 4294967296 + qLo)

	local hour = math.floor(remSec / 3600)
	local remMin = remSec - hour * 3600
	local minute = math.floor(remMin / 60)
	local second = remMin - minute * 60

	-- 1970-01-01 was Thursday (wday = 4)
	local wday = (days + 4) % 7
	if wday < 0 then
		wday += 7
	end

	-- Howard Hinnant exact civil_from_days
	local z = days + 719468
	local era = math.floor(z / 146097)
	local doe = z - era * 146097 -- [0, 146096]
	local yoe = math.floor((doe - math.floor(doe / 1460) + math.floor(doe / 36524) - math.floor(doe / 146096)) / 365) -- [0, 399]
	local y = yoe + era * 400
	local doy = doe - (365 * yoe + math.floor(yoe / 4) - math.floor(yoe / 100)) -- [0, 365] from Mar 1
	local mp = math.floor((5 * doy + 2) / 153) -- [0, 11]
	local d = doy - math.floor((153 * mp + 2) / 5) + 1 -- [1, 31]
	local m = if mp < 10 then mp + 3 else mp - 9 -- [1, 12]
	if m <= 2 then
		y += 1
	end

	local isLeap = (y % 4 == 0) and ((y % 100 ~= 0) or (y % 400 == 0))
	local yday = YDAY_OFFSETS[m] + (d - 1)
	if isLeap and m > 2 then
		yday += 1
	end

	local dst = bit32.band(outVa, 0xFFFFFFFF)
	AArch64Cpu.storeU32(cpu, dst + 0, bit32.band(second, 0xFFFFFFFF))
	AArch64Cpu.storeU32(cpu, dst + 4, bit32.band(minute, 0xFFFFFFFF))
	AArch64Cpu.storeU32(cpu, dst + 8, bit32.band(hour, 0xFFFFFFFF))
	AArch64Cpu.storeU32(cpu, dst + 12, bit32.band(d, 0xFFFFFFFF))
	AArch64Cpu.storeU32(cpu, dst + 16, bit32.band(m - 1, 0xFFFFFFFF))
	AArch64Cpu.storeU32(cpu, dst + 20, bit32.band(y - 1900, 0xFFFFFFFF))
	AArch64Cpu.storeU32(cpu, dst + 24, bit32.band(wday, 0xFFFFFFFF))
	AArch64Cpu.storeU32(cpu, dst + 28, bit32.band(yday, 0xFFFFFFFF))
	AArch64Cpu.storeU32(cpu, dst + 32, 0) -- tm_isdst
	AArch64Cpu.storeU32(cpu, dst + 36, 0) -- padding
	AArch64Cpu.storeU64(cpu, dst + 40, 0, 0) -- tm_gmtoff = 0 (UTC)
	AArch64Cpu.storeU64(cpu, dst + 48, ErrnoDefs.STATIC_UTC_STR_VA, 0) -- tm_zone = "UTC"
end

local function readS32(cpu: CpuState, addr: number): number
	local u = AArch64Cpu.loadU32(cpu, addr)
	return if u >= 0x80000000 then u - 4294967296 else u
end

local function padDec(val: number, width: number): string
	if val < 0 then
		return "-" .. string.format("%0" .. tostring(width - 1) .. "d", -val)
	end
	return string.format("%0" .. tostring(width) .. "d", val)
end

function PosixClockEnv.registerHandlers(
	st: ClockEnvState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	regSym("clock_gettime", function(cpu: CpuState)
		local clkId = AArch64Cpu.getW(cpu, 0)
		local tpLo, tpHi = AArch64Cpu.getX(cpu, 1)
		if clkId > 7 or (tpLo == 0 and tpHi == 0) then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		stepClock(st)
		local dst = bit32.band(tpLo, 0xFFFFFFFF)
		if clkId == 0 or clkId == 5 then
			local secLo, secHi, nsec = getRealtimeSecNsec(st)
			AArch64Cpu.storeU64(cpu, dst, secLo, secHi)
			AArch64Cpu.storeU64(cpu, dst + 8, nsec, 0)
		else
			local secLo, secHi, nsec = splitMonoSecNsec(st)
			AArch64Cpu.storeU64(cpu, dst, secLo, secHi)
			AArch64Cpu.storeU64(cpu, dst + 8, nsec, 0)
		end
		AArch64Cpu.setX(cpu, 0, 0, 0)
	end)

	regSym("clock_getres", function(cpu: CpuState)
		local clkId = AArch64Cpu.getW(cpu, 0)
		local resLo, resHi = AArch64Cpu.getX(cpu, 1)
		if clkId > 7 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		if resLo ~= 0 or resHi ~= 0 then
			local dst = bit32.band(resLo, 0xFFFFFFFF)
			AArch64Cpu.storeU64(cpu, dst, 0, 0)
			AArch64Cpu.storeU64(cpu, dst + 8, 1, 0)
		end
		AArch64Cpu.setX(cpu, 0, 0, 0)
	end)

	regSym("gettimeofday", function(cpu: CpuState)
		local tvLo, tvHi = AArch64Cpu.getX(cpu, 0)
		local tzLo, tzHi = AArch64Cpu.getX(cpu, 1)
		stepClock(st)
		if tvLo ~= 0 or tvHi ~= 0 then
			local secLo, secHi, nsec = getRealtimeSecNsec(st)
			local usec = math.floor(nsec / 1000)
			local dst = bit32.band(tvLo, 0xFFFFFFFF)
			AArch64Cpu.storeU64(cpu, dst, secLo, secHi)
			AArch64Cpu.storeU64(cpu, dst + 8, usec, 0)
		end
		if tzLo ~= 0 or tzHi ~= 0 then
			local tzDst = bit32.band(tzLo, 0xFFFFFFFF)
			AArch64Cpu.storeU32(cpu, tzDst, 0)
			AArch64Cpu.storeU32(cpu, tzDst + 4, 0)
		end
		AArch64Cpu.setX(cpu, 0, 0, 0)
	end)

	regSym("time", function(cpu: CpuState)
		local tlocLo, tlocHi = AArch64Cpu.getX(cpu, 0)
		stepClock(st)
		local secLo, secHi, _ = getRealtimeSecNsec(st)
		if tlocLo ~= 0 or tlocHi ~= 0 then
			AArch64Cpu.storeU64(cpu, bit32.band(tlocLo, 0xFFFFFFFF), secLo, secHi)
		end
		AArch64Cpu.setX(cpu, 0, secLo, secHi)
	end)

	regSym("clock", function(cpu: CpuState)
		-- CLOCKS_PER_SEC == 1,000,000 on POSIX/Bionic
		stepClock(st)
		local qLo, qHi, _, _ = Int64.udivmod64(st.monoNsLo, st.monoNsHi, 1000, 0)
		AArch64Cpu.setX(cpu, 0, qLo, qHi)
	end)

	regSym("difftime", function(cpu: CpuState)
		local t1Lo, t1Hi = AArch64Cpu.getX(cpu, 0)
		local t0Lo, t0Hi = AArch64Cpu.getX(cpu, 1)
		local dLo, dHi = Int64.sub64(t1Lo, t1Hi, t0Lo, t0Hi)
		local fLo, fHi = Float754.scvtfF64FromI64Bits(dLo, dHi)
		AArch64Cpu.setD(cpu, 0, fLo, fHi)
	end)

	regSym("usleep", function(cpu: CpuState)
		local usec = AArch64Cpu.getW(cpu, 0)
		local nsLo, nsHi = Int64.umull32(usec, 1000)
		PosixClockEnv.advanceNs(st, nsLo, nsHi)
		AArch64Cpu.setX(cpu, 0, 0, 0)
	end)

	regSym("nanosleep", function(cpu: CpuState)
		local reqLo, reqHi = AArch64Cpu.getX(cpu, 0)
		local remLo, remHi = AArch64Cpu.getX(cpu, 1)
		if reqLo == 0 and reqHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		local req = bit32.band(reqLo, 0xFFFFFFFF)
		local secLo, secHi = AArch64Cpu.loadU64(cpu, req)
		local nsLo, nsHi = AArch64Cpu.loadU64(cpu, req + 8)
		if bit32.band(secHi, 0x80000000) ~= 0 or bit32.band(nsHi, 0x80000000) ~= 0 or nsHi > 0 or nsLo >= NS_PER_SEC then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		local sNsLo, sNsHi = Int64.mul64(secLo, secHi, NS_PER_SEC, 0)
		local totLo, totHi = Int64.add64(sNsLo, sNsHi, nsLo, nsHi)
		PosixClockEnv.advanceNs(st, totLo, totHi)
		if remLo ~= 0 or remHi ~= 0 then
			local rem = bit32.band(remLo, 0xFFFFFFFF)
			AArch64Cpu.storeU64(cpu, rem, 0, 0)
			AArch64Cpu.storeU64(cpu, rem + 8, 0, 0)
		end
		AArch64Cpu.setX(cpu, 0, 0, 0)
	end)

	local function handleGmtimeR(cpu: CpuState)
		local tPtrLo, tPtrHi = AArch64Cpu.getX(cpu, 0)
		local resLo, resHi = AArch64Cpu.getX(cpu, 1)
		if (tPtrLo == 0 and tPtrHi == 0) or (resLo == 0 and resHi == 0) then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local tLo, tHi = AArch64Cpu.loadU64(cpu, bit32.band(tPtrLo, 0xFFFFFFFF))
		decomposeUnixTimeToTm(cpu, tLo, tHi, resLo)
		AArch64Cpu.setX(cpu, 0, bit32.band(resLo, 0xFFFFFFFF), 0)
	end

	regSym("gmtime_r", handleGmtimeR)
	regSym("localtime_r", handleGmtimeR)

	regSym("localtime", function(cpu: CpuState)
		local tPtrLo, tPtrHi = AArch64Cpu.getX(cpu, 0)
		if tPtrLo == 0 and tPtrHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local tLo, tHi = AArch64Cpu.loadU64(cpu, bit32.band(tPtrLo, 0xFFFFFFFF))
		decomposeUnixTimeToTm(cpu, tLo, tHi, ErrnoDefs.STATIC_TM_VA)
		AArch64Cpu.setX(cpu, 0, ErrnoDefs.STATIC_TM_VA, 0)
	end)

	regSym("strftime", function(cpu: CpuState)
		local dstLo, dstHi = AArch64Cpu.getX(cpu, 0)
		local maxLo, maxHi = AArch64Cpu.getX(cpu, 1)
		local fmtLo, fmtHi = AArch64Cpu.getX(cpu, 2)
		local tmLo, tmHi = AArch64Cpu.getX(cpu, 3)
		if (dstLo == 0 and dstHi == 0) or (fmtLo == 0 and fmtHi == 0) or (tmLo == 0 and tmHi == 0) then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local maxSz = if maxHi > 0 then 0xFFFFFFFF else maxLo
		if maxSz == 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local fmt = ErrnoDefs.readGuestCStr(cpu, fmtLo, fmtHi, 4096)
		if fmt == nil then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local tmAddr = bit32.band(tmLo, 0xFFFFFFFF)
		local sec = readS32(cpu, tmAddr + 0)
		local minute = readS32(cpu, tmAddr + 4)
		local hour = readS32(cpu, tmAddr + 8)
		local mday = readS32(cpu, tmAddr + 12)
		local mon = readS32(cpu, tmAddr + 16) + 1
		local year = readS32(cpu, tmAddr + 20) + 1900

		local parts: { string } = {}
		local i = 1
		local flen = #fmt
		while i <= flen do
			local ch = string.sub(fmt, i, i)
			if ch == "%" then
				if i == flen then
					error("FAIL_CLOSED_STRFTIME_TRAILING_PERCENT")
				end
				local spec = string.sub(fmt, i + 1, i + 1)
				if spec == "Y" then
					table.insert(parts, padDec(year, 4))
				elseif spec == "m" then
					table.insert(parts, padDec(mon, 2))
				elseif spec == "d" then
					table.insert(parts, padDec(mday, 2))
				elseif spec == "H" then
					table.insert(parts, padDec(hour, 2))
				elseif spec == "M" then
					table.insert(parts, padDec(minute, 2))
				elseif spec == "S" then
					table.insert(parts, padDec(sec, 2))
				elseif spec == "F" then
					table.insert(parts, padDec(year, 4) .. "-" .. padDec(mon, 2) .. "-" .. padDec(mday, 2))
				elseif spec == "T" then
					table.insert(parts, padDec(hour, 2) .. ":" .. padDec(minute, 2) .. ":" .. padDec(sec, 2))
				elseif spec == "%" then
					table.insert(parts, "%")
				else
					error("FAIL_CLOSED_STRFTIME_UNSUPPORTED_SPEC: %" .. spec)
				end
				i += 2
			else
				table.insert(parts, ch)
				i += 1
			end
		end
		local out = table.concat(parts)
		local outLen = #out
		if outLen + 1 > maxSz then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local dst = bit32.band(dstLo, 0xFFFFFFFF)
		for k = 1, outLen do
			AArch64Cpu.storeU8(cpu, dst + k - 1, string.byte(out, k))
		end
		AArch64Cpu.storeU8(cpu, dst + outLen, 0)
		AArch64Cpu.setX(cpu, 0, outLen, 0)
	end)

	regSym("_ZNSt6__ndk16chrono12steady_clock3nowEv", function(cpu: CpuState)
		stepClock(st)
		AArch64Cpu.setX(cpu, 0, st.monoNsLo, st.monoNsHi)
	end)

	regSym("_ZNSt6__ndk16chrono12system_clock3nowEv", function(cpu: CpuState)
		-- libc++ Android system_clock::period is microseconds (ratio<1, 1000000>)
		stepClock(st)
		local secLo, secHi, nsec = getRealtimeSecNsec(st)
		local usSecLo, usSecHi = Int64.mul64(secLo, secHi, 1000000, 0)
		local totLo, totHi = Int64.add64(usSecLo, usSecHi, math.floor(nsec / 1000), 0)
		AArch64Cpu.setX(cpu, 0, totLo, totHi)
	end)

	regSym(
		"_ZNSt6__ndk16chrono12system_clock9to_time_tERKNS0_10time_pointIS1_NS0_8durationIxNS_5ratioILl1ELl1000000EEEEEEE",
		function(cpu: CpuState)
			local tpLo, _ = AArch64Cpu.getX(cpu, 0)
			local usLo, usHi = AArch64Cpu.loadU64(cpu, bit32.band(tpLo, 0xFFFFFFFF))
			local sLo, sHi, _, _ = Int64.sdivmod64(usLo, usHi, 1000000, 0)
			AArch64Cpu.setX(cpu, 0, sLo, sHi)
		end
	)

	regSym(
		"_ZNSt6__ndk111this_thread9sleep_forERKNS_6chrono8durationIxNS_5ratioILl1ELl1000000000EEEEE",
		function(cpu: CpuState)
			local durLo, durHi = AArch64Cpu.getX(cpu, 0)
			if durLo ~= 0 or durHi ~= 0 then
				local nsLo, nsHi = AArch64Cpu.loadU64(cpu, bit32.band(durLo, 0xFFFFFFFF))
				if bit32.band(nsHi, 0x80000000) == 0 and (nsLo ~= 0 or nsHi ~= 0) then
					PosixClockEnv.advanceNs(st, nsLo, nsHi)
				end
			end
		end
	)

	regSym("getauxval", function(cpu: CpuState)
		local typLo, typHi = AArch64Cpu.getX(cpu, 0)
		if typHi == 0 and typLo == 6 then
			-- AT_PAGESZ
			AArch64Cpu.setX(cpu, 0, 4096, 0)
		elseif typHi == 0 and typLo == 16 then
			-- AT_HWCAP (baseline ARMv8.0-A, HWCAP_CPUID bit 11 = 0)
			AArch64Cpu.setX(cpu, 0, HWCAP_ARMV8_BASE, 0)
		elseif typHi == 0 and typLo == 26 then
			-- AT_HWCAP2
			AArch64Cpu.setX(cpu, 0, 0, 0)
		else
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOENT)
			AArch64Cpu.setX(cpu, 0, 0, 0)
		end
	end)

	regSym("__system_property_get", function(cpu: CpuState)
		local nameLo, nameHi = AArch64Cpu.getX(cpu, 0)
		local valLo, valHi = AArch64Cpu.getX(cpu, 1)
		local name = ErrnoDefs.readGuestCStr(cpu, nameLo, nameHi, 256)
		if valLo == 0 and valHi == 0 then
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local dst = bit32.band(valLo, 0xFFFFFFFF)
		if name == nil then
			AArch64Cpu.storeU8(cpu, dst, 0)
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local val = st.sysProps[name]
		if val == nil then
			AArch64Cpu.storeU8(cpu, dst, 0)
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local n = if #val > 91 then 91 else #val
		for i = 1, n do
			AArch64Cpu.storeU8(cpu, dst + i - 1, string.byte(val, i))
		end
		AArch64Cpu.storeU8(cpu, dst + n, 0)
		AArch64Cpu.setW(cpu, 0, n)
	end)

	regSym("getenv", function(cpu: CpuState)
		local nameLo, nameHi = AArch64Cpu.getX(cpu, 0)
		local name = ErrnoDefs.readGuestCStr(cpu, nameLo, nameHi, 4096)
		if name == nil then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local va = st.envGuestVas[name]
		if va ~= nil then
			AArch64Cpu.setX(cpu, 0, va, 0)
		else
			AArch64Cpu.setX(cpu, 0, 0, 0)
		end
	end)

	regSym("sysconf", function(cpu: CpuState)
		local name = AArch64Cpu.getW(cpu, 0)
		if name == 30 or name == 39 then
			-- _SC_PAGESIZE / _SC_PAGE_SIZE (Bionic defines _SC_PAGESIZE=39 and POSIX/glibc=30)
			AArch64Cpu.setX(cpu, 0, 4096, 0)
		elseif name == 83 or name == 84 or name == 96 or name == 97 then
			-- _SC_NPROCESSORS_CONF / _SC_NPROCESSORS_ONLN (83/84 Linux, 96/97 Bionic)
			AArch64Cpu.setX(cpu, 0, 1, 0)
		elseif name == 2 or name == 6 then
			-- _SC_CLK_TCK (2 glibc/spec, 6 Bionic)
			AArch64Cpu.setX(cpu, 0, 100, 0)
		else
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
		end
	end)

	local function retPid(cpu: CpuState)
		AArch64Cpu.setW(cpu, 0, PID_CONST)
	end
	regSym("getpid", retPid)
	regSym("gettid", retPid)
	regSym("pthread_gettid_np", retPid)

	regSym("sched_yield", function(cpu: CpuState)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- Signal mask & sigaction bookkeeping (used by OpenSSL boot probes like init_array[799])
	regSym("sigemptyset", function(cpu: CpuState)
		local setLo, setHi = AArch64Cpu.getX(cpu, 0)
		if setLo == 0 and setHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		AArch64Cpu.storeU64(cpu, bit32.band(setLo, 0xFFFFFFFF), 0, 0)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("sigfillset", function(cpu: CpuState)
		local setLo, setHi = AArch64Cpu.getX(cpu, 0)
		if setLo == 0 and setHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		AArch64Cpu.storeU64(cpu, bit32.band(setLo, 0xFFFFFFFF), 0xFFFFFFFF, 0xFFFFFFFF)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("sigaddset", function(cpu: CpuState)
		local setLo, setHi = AArch64Cpu.getX(cpu, 0)
		local signum = AArch64Cpu.getW(cpu, 1)
		if (setLo == 0 and setHi == 0) or signum < 1 or signum > 64 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		local addr = bit32.band(setLo, 0xFFFFFFFF)
		local lo, hi = AArch64Cpu.loadU64(cpu, addr)
		local bitIdx = signum - 1
		if bitIdx < 32 then
			lo = bit32.bor(lo, bit32.lshift(1, bitIdx))
		else
			hi = bit32.bor(hi, bit32.lshift(1, bitIdx - 32))
		end
		AArch64Cpu.storeU64(cpu, addr, lo, hi)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("sigdelset", function(cpu: CpuState)
		local setLo, setHi = AArch64Cpu.getX(cpu, 0)
		local signum = AArch64Cpu.getW(cpu, 1)
		if (setLo == 0 and setHi == 0) or signum < 1 or signum > 64 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		local addr = bit32.band(setLo, 0xFFFFFFFF)
		local lo, hi = AArch64Cpu.loadU64(cpu, addr)
		local bitIdx = signum - 1
		if bitIdx < 32 then
			lo = bit32.band(lo, bit32.bnot(bit32.lshift(1, bitIdx)))
		else
			hi = bit32.band(hi, bit32.bnot(bit32.lshift(1, bitIdx - 32)))
		end
		AArch64Cpu.storeU64(cpu, addr, lo, hi)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	local function handleSigMask(cpu: CpuState, isPthread: boolean)
		local how = AArch64Cpu.getW(cpu, 0)
		local setLo, setHi = AArch64Cpu.getX(cpu, 1)
		local oldLo, oldHi = AArch64Cpu.getX(cpu, 2)
		if oldLo ~= 0 or oldHi ~= 0 then
			AArch64Cpu.storeU64(cpu, bit32.band(oldLo, 0xFFFFFFFF), st.sigMaskLo, st.sigMaskHi)
		end
		if setLo ~= 0 or setHi ~= 0 then
			local nLo, nHi = AArch64Cpu.loadU64(cpu, bit32.band(setLo, 0xFFFFFFFF))
			if how == 0 then
				-- SIG_BLOCK
				st.sigMaskLo = bit32.bor(st.sigMaskLo, nLo)
				st.sigMaskHi = bit32.bor(st.sigMaskHi, nHi)
			elseif how == 1 then
				-- SIG_UNBLOCK
				st.sigMaskLo = bit32.band(st.sigMaskLo, bit32.bnot(nLo))
				st.sigMaskHi = bit32.band(st.sigMaskHi, bit32.bnot(nHi))
			elseif how == 2 then
				-- SIG_SETMASK
				st.sigMaskLo = nLo
				st.sigMaskHi = nHi
			else
				if isPthread then
					AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
				else
					ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
					AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
				end
				return
			end
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end

	regSym("sigprocmask", function(cpu: CpuState)
		handleSigMask(cpu, false)
	end)
	regSym("pthread_sigmask", function(cpu: CpuState)
		handleSigMask(cpu, true)
	end)

	regSym("sigaction", function(cpu: CpuState)
		local signum = AArch64Cpu.getW(cpu, 0)
		local actLo, actHi = AArch64Cpu.getX(cpu, 1)
		local oldLo, oldHi = AArch64Cpu.getX(cpu, 2)
		if signum < 1 or signum > 64 or signum == 9 or signum == 19 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		if oldLo ~= 0 or oldHi ~= 0 then
			local dst = bit32.band(oldLo, 0xFFFFFFFF)
			local prev = st.sigActions[signum]
			if prev ~= nil then
				for i = 0, SIGACTION_BYTES - 1 do
					AArch64Cpu.storeU8(cpu, dst + i, buffer.readu8(prev, i))
				end
			else
				for i = 0, SIGACTION_BYTES - 1 do
					AArch64Cpu.storeU8(cpu, dst + i, 0)
				end
			end
		end
		if actLo ~= 0 or actHi ~= 0 then
			local src = bit32.band(actLo, 0xFFFFFFFF)
			local copy = buffer.create(SIGACTION_BYTES)
			for i = 0, SIGACTION_BYTES - 1 do
				buffer.writeu8(copy, i, AArch64Cpu.loadU8(cpu, src + i))
			end
			st.sigActions[signum] = copy
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("sigsetjmp", function(cpu: CpuState)
		local envLo, envHi = AArch64Cpu.getX(cpu, 0)
		local savesigs = AArch64Cpu.getW(cpu, 1)
		if envLo ~= 0 or envHi ~= 0 then
			local dst = bit32.band(envLo, 0xFFFFFFFF)
			AArch64Cpu.storeU32(cpu, dst, if savesigs ~= 0 then 1 else 0)
			if savesigs ~= 0 then
				AArch64Cpu.storeU64(cpu, dst + 8, st.sigMaskLo, st.sigMaskHi)
			end
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("_armv7_tick", function(cpu: CpuState)
		AArch64Cpu.setX(cpu, 0, st.monoNsLo, 0)
	end)

	-- Structured ring-buffer Android logger (ZERO silent discard)
	regSym("__android_log_write", function(cpu: CpuState)
		local prio = AArch64Cpu.getW(cpu, 0)
		local tagLo, tagHi = AArch64Cpu.getX(cpu, 1)
		local txtLo, txtHi = AArch64Cpu.getX(cpu, 2)
		local tag = ErrnoDefs.readGuestCStr(cpu, tagLo, tagHi, 1024) or ""
		local msg = ErrnoDefs.readGuestCStr(cpu, txtLo, txtHi, 16384) or ""
		appendLog(st, prio, tag, msg)
		AArch64Cpu.setW(cpu, 0, #msg + 1)
	end)

	regSym("__android_log_print", function(cpu: CpuState)
		local prio = AArch64Cpu.getW(cpu, 0)
		local tagLo, tagHi = AArch64Cpu.getX(cpu, 1)
		local fmtLo, fmtHi = AArch64Cpu.getX(cpu, 2)
		local tag = ErrnoDefs.readGuestCStr(cpu, tagLo, tagHi, 1024) or ""
		local msg = if fmtLo == 0 and fmtHi == 0
			then ""
			else PosixClockEnv.formatWithFmtParse(cpu, "snprintf", fmtLo, fmtHi, 0, 0)
		appendLog(st, prio, tag, msg)
		AArch64Cpu.setW(cpu, 0, #msg + 1)
	end)

	regSym("__android_log_vprint", function(cpu: CpuState)
		local prio = AArch64Cpu.getW(cpu, 0)
		local tagLo, tagHi = AArch64Cpu.getX(cpu, 1)
		local fmtLo, fmtHi = AArch64Cpu.getX(cpu, 2)
		local vaLo, vaHi = AArch64Cpu.getX(cpu, 3)
		local tag = ErrnoDefs.readGuestCStr(cpu, tagLo, tagHi, 1024) or ""
		local msg = if fmtLo == 0 and fmtHi == 0
			then ""
			else PosixClockEnv.formatWithFmtParse(cpu, "vsnprintf", fmtLo, fmtHi, vaLo, vaHi)
		appendLog(st, prio, tag, msg)
		AArch64Cpu.setW(cpu, 0, #msg + 1)
	end)
end

function PosixClockEnv.registerLayer3Handlers(
	_st: ClockEnvState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	-- Layer-3 opt-in `_setjmp` (`0x02C4B4A0`, used by Lua 5.2 `luaD_rawrunprotected` `0x00D3AF34`):
	-- snapshots caller SP/X30/X29 into `jmp_buf` and returns `0` (`_longjmp` remains fail-closed).
	regSym("_setjmp", function(cpu: CpuState)
		local envLo, envHi = AArch64Cpu.getX(cpu, 0)
		if envLo ~= 0 or envHi ~= 0 then
			local dst = bit32.band(envLo, 0xFFFFFFFF)
			local lrLo, lrHi = AArch64Cpu.getX(cpu, 30)
			local fpLo, fpHi = AArch64Cpu.getX(cpu, 29)
			AArch64Cpu.storeU64(cpu, dst + 0, cpu.spLo, cpu.spHi)
			AArch64Cpu.storeU64(cpu, dst + 8, lrLo, lrHi)
			AArch64Cpu.storeU64(cpu, dst + 16, fpLo, fpHi)
		end
		AArch64Cpu.setX(cpu, 0, 0, 0)
	end)

	-- Layer-3 opt-in `malloc_usable_size` (`0x02C4D460`, used by TGC `ArenaAlloc` `0x02A39180` -> `0x029F8FFC`):
	-- reads exact allocated block size directly from `cpu.heap.liveBlocks` (ZERO edits to `src/vm/**`).
	regSym("malloc_usable_size", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		local heap = cpu.heap
		if pHi ~= 0 or pLo == 0 or heap == nil then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local off = bit32.band(pLo, 0xFFFFFFFF) - heap.baseLo
		local blk = heap.liveBlocks[off]
		if blk ~= nil then
			AArch64Cpu.setX(cpu, 0, bit32.band(blk.blockSize, 0xFFFFFFFF), 0)
		else
			AArch64Cpu.setX(cpu, 0, 0, 0)
		end
	end)
end

function PosixClockEnv.registerLayer5Handlers(
	_st: ClockEnvState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	-- Layer-5 opt-in Android Bionic LP64 `struct mallinfo mallinfo(void)` (`0x02C4D290`):
	-- AAPCS64 indirect result pointer arrives in `X8` (`80` bytes = `10 x uint64_t size_t`).
	-- `0x02A46E18` reads `uordblks` at `[sp + 0x38]` (`offset 56`).
	regSym("mallinfo", function(cpu: CpuState)
		local outLo, outHi = AArch64Cpu.getX(cpu, 8)
		if outHi ~= 0 or outLo == 0 then
			error(string.format("FAIL_CLOSED_MALLINFO_NULL_OUT: x8=0x%08X_%08X", outHi, outLo))
		end
		local dst = bit32.band(outLo, 0xFFFFFFFF)
		local arena = 0
		local ordblks = 0
		local usmblks = 0
		local uordblks = 0
		local fordblks = 0
		local keepcost = 0
		local heap = cpu.heap
		if heap ~= nil then
			arena = heap.size
			local fs = heap.freeSizes
			local fstart = heap.freeStarts
			ordblks = #fs
			for i = 1, ordblks do
				fordblks += fs[i]
			end
			if ordblks > 0 and (fstart[ordblks] + fs[ordblks]) == arena then
				keepcost = fs[ordblks]
			end
			usmblks = heap.peakLiveBytes
			uordblks = heap.liveBytes
		end
		local function writeU64Val(off: number, val: number)
			local lo = bit32.band(val % 4294967296, 0xFFFFFFFF)
			local hi = bit32.band(math.floor(val / 4294967296), 0xFFFFFFFF)
			AArch64Cpu.storeU64(cpu, dst + off, lo, hi)
		end
		writeU64Val(0x00, arena)
		writeU64Val(0x08, ordblks)
		writeU64Val(0x10, 0) -- smblks
		writeU64Val(0x18, 0) -- hblks
		writeU64Val(0x20, 0) -- hblkhd
		writeU64Val(0x28, usmblks)
		writeU64Val(0x30, 0) -- fsmblks
		writeU64Val(0x38, uordblks)
		writeU64Val(0x40, fordblks)
		writeU64Val(0x48, keepcost)
	end)
end

function PosixClockEnv.registerPostL6TailHandlers(
	st: ClockEnvState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	-- Post-Layer-6 opt-in `printf(const char *fmt [X0], ...) -> W0` (`0x02C4C610`)
	regSym("printf", function(cpu: CpuState)
		local fmtLo, fmtHi = AArch64Cpu.getX(cpu, 0)
		if fmtLo == 0 and fmtHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		local msg = PosixClockEnv.formatPrintf(cpu, fmtLo, fmtHi)
		appendLog(st, 4, "STDOUT", msg)
		AArch64Cpu.setW(cpu, 0, #msg)
	end)

	-- Post-Layer-6 opt-in `puts(const char *s [X0]) -> W0` (`0x02C4C410`)
	regSym("puts", function(cpu: CpuState)
		local sLo, sHi = AArch64Cpu.getX(cpu, 0)
		if sLo == 0 and sHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		local s = ErrnoDefs.readGuestCStr(cpu, sLo, sHi, 16384) or ""
		local msg = s .. "\n"
		appendLog(st, 4, "STDOUT", msg)
		AArch64Cpu.setW(cpu, 0, #msg)
	end)
end

-- ============================================================================
-- Session 47 Opt-In Non-Local Jump Bridge (`enableS47Unwind = true`):
--   Bit-exact Bionic LP64 192-byte `jmp_buf` (`_setjmp`, `_longjmp`, `sigsetjmp`,
--   `siglongjmp`) + protected `luaD_rawrunprotected` (`0x00D3AF34`) unwind frame.
--   ZERO edits to `src/vm/**`; default OFF so all Layer 1..PostL6Tail locks stay untouched.
-- ============================================================================

local JB_COOKIE_HI = 0x534B594A -- "SKYJ"
local JB_COOKIE_LO_BASE = 0x42554600 -- "BUF\0"
local JB_COOKIE_LO_MASK = 0xFFFFFFFE
local S47_UNWIND_SENTINEL = "__SKY_S47_LONGJMP_UNWIND__"

local function computeJmpBufChecksum(cpu: CpuState, dst: number): (number, number)
	local h1 = 0x811C9DC5
	local h2 = 0x243F6A88
	for k = 0, 22 do
		local lo, hi = AArch64Cpu.loadU64(cpu, dst + k * 8)
		h1 = fnv1aUpdateU32(h1, lo)
		h1 = fnv1aUpdateU32(h1, hi)
		h2 = fnv1aUpdateU32(h2, bit32.bxor(hi, 0xA5A55A5A))
		h2 = fnv1aUpdateU32(h2, bit32.bxor(lo, 0x5A5AA5A5))
	end
	return h1, h2
end

function PosixClockEnv.snapshotJmpBufS47(cpu: CpuState, st: ClockEnvState, envLo: number, envHi: number, saveSigs: boolean)
	if envHi ~= 0 or envLo == 0 or bit32.band(envLo, 3) ~= 0 then
		error(string.format("FAIL_CLOSED_INVALID_JMP_BUF: env=0x%08X_%08X", envHi, envLo), 0)
	end
	local dst = bit32.band(envLo, 0xFFFFFFFF)
	local flagBit = if saveSigs then 1 else 0
	AArch64Cpu.storeU64(cpu, dst + 0x00, bit32.bor(JB_COOKIE_LO_BASE, flagBit), JB_COOKIE_HI)
	if saveSigs then
		AArch64Cpu.storeU64(cpu, dst + 0x08, st.sigMaskLo, st.sigMaskHi)
	else
		AArch64Cpu.storeU64(cpu, dst + 0x08, 0, 0)
	end
	for i = 0, 11 do
		local rLo, rHi = AArch64Cpu.getX(cpu, 19 + i)
		AArch64Cpu.storeU64(cpu, dst + 0x10 + i * 8, rLo, rHi)
	end
	AArch64Cpu.storeU64(cpu, dst + 0x70, cpu.spLo, cpu.spHi)
	for i = 0, 7 do
		local dLo, dHi = AArch64Cpu.getD(cpu, 8 + i)
		AArch64Cpu.storeU64(cpu, dst + 0x78 + i * 8, dLo, dHi)
	end
	local chkLo, chkHi = computeJmpBufChecksum(cpu, dst)
	AArch64Cpu.storeU64(cpu, dst + 0xB8, chkLo, chkHi)
	AArch64Cpu.setX(cpu, 0, 0, 0)
end

local function performLongjmpS47(cpu: CpuState, st: ClockEnvState, isSigLongjmp: boolean)
	local envLo, envHi = AArch64Cpu.getX(cpu, 0)
	local rawVal = AArch64Cpu.getW(cpu, 1)
	if envHi ~= 0 or envLo == 0 or bit32.band(envLo, 3) ~= 0 then
		error(string.format("FAIL_CLOSED_INVALID_JMP_BUF: env=0x%08X_%08X", envHi, envLo), 0)
	end
	local dst = bit32.band(envLo, 0xFFFFFFFF)
	local flagLo, flagHi = AArch64Cpu.loadU64(cpu, dst + 0x00)
	if flagHi ~= JB_COOKIE_HI or bit32.band(flagLo, JB_COOKIE_LO_MASK) ~= JB_COOKIE_LO_BASE then
		error(string.format("FAIL_CLOSED_INVALID_JMP_BUF: bad_cookie=0x%08X_%08X", flagHi, flagLo), 0)
	end
	local expLo, expHi = computeJmpBufChecksum(cpu, dst)
	local gotLo, gotHi = AArch64Cpu.loadU64(cpu, dst + 0xB8)
	if gotLo ~= expLo or gotHi ~= expHi then
		error("FAIL_CLOSED_INVALID_JMP_BUF: checksum_mismatch", 0)
	end
	local spLo, spHi = AArch64Cpu.loadU64(cpu, dst + 0x70)
	if bit32.band(spLo, 0xF) ~= 0 then
		error(string.format("FAIL_CLOSED_INVALID_JMP_BUF: unaligned_sp=0x%08X_%08X", spHi, spLo), 0)
	end
	if isSigLongjmp and bit32.band(flagLo, 1) ~= 0 then
		local mLo, mHi = AArch64Cpu.loadU64(cpu, dst + 0x08)
		st.sigMaskLo = mLo
		st.sigMaskHi = mHi
	end
	for i = 0, 11 do
		local rLo, rHi = AArch64Cpu.loadU64(cpu, dst + 0x10 + i * 8)
		AArch64Cpu.setX(cpu, 19 + i, rLo, rHi)
	end
	cpu.spLo = spLo
	cpu.spHi = spHi
	for i = 0, 7 do
		local dLo, dHi = AArch64Cpu.loadU64(cpu, dst + 0x78 + i * 8)
		AArch64Cpu.setD(cpu, 8 + i, dLo, dHi)
	end
	local retVal = if rawVal ~= 0 then bit32.band(rawVal, 0xFFFFFFFF) else 1
	AArch64Cpu.setX(cpu, 0, retVal, 0)
	st.longjmpCount += 1
	st.pendingUnwindEnv = dst
	error(S47_UNWIND_SENTINEL, 0)
end

function PosixClockEnv.runProtectedSetjmpRegion(
	cpu: CpuState,
	st: ClockEnvState,
	vm: UopVmState?,
	envAddr: number,
	saveSigs: boolean,
	savedLrLo: number,
	bodyFn: () -> ()
): number
	AArch64Cpu.setX(cpu, 30, bit32.band(savedLrLo, 0xFFFFFFFF), 0)
	PosixClockEnv.snapshotJmpBufS47(cpu, st, envAddr, 0, saveSigs)
	local savedRetSp = if vm ~= nil then vm.retSp else 0
	local ok, err = (pcall :: any)(bodyFn)
	if not ok then
		if vm ~= nil then
			vm.retSp = savedRetSp
		end
		if type(err) == "string" and string.find(err, S47_UNWIND_SENTINEL, 1, true) ~= nil and st.pendingUnwindEnv == envAddr then
			st.pendingUnwindEnv = 0
			return AArch64Cpu.getW(cpu, 0)
		end
		error(err, 0)
	end
	return 0
end

function PosixClockEnv.registerS47UnwindHandlers(
	st: ClockEnvState,
	cpu: CpuState,
	vm: UopVmState?,
	symHandlers: { [string]: (CpuState) -> () },
	regSym: (string, (CpuState) -> ()) -> ()
)
	regSym("_setjmp", function(c: CpuState)
		local envLo, envHi = AArch64Cpu.getX(c, 0)
		PosixClockEnv.snapshotJmpBufS47(c, st, envLo, envHi, false)
	end)

	regSym("sigsetjmp", function(c: CpuState)
		local envLo, envHi = AArch64Cpu.getX(c, 0)
		local savesigs = AArch64Cpu.getW(c, 1)
		PosixClockEnv.snapshotJmpBufS47(c, st, envLo, envHi, savesigs ~= 0)
	end)

	regSym("_longjmp", function(c: CpuState)
		performLongjmpS47(c, st, false)
	end)

	regSym("siglongjmp", function(c: CpuState)
		performLongjmpS47(c, st, true)
	end)

	-- Exact protected ARM64 `luaD_rawrunprotected` (`0x00D3AF34..0x00D3AFBC`, 35 insns):
	-- intercepts only matching `_longjmp` unwinds, restores `vm.retSp`, and re-throws any outer
	-- unwind or real fail-closed trap immediately without swallowing errors.
	AArch64Cpu.registerFunction(cpu, 0x00D3AF34, function(c: CpuState)
		local spLo, spHi = Int64.sub64(c.spLo, c.spHi, 0x160, 0)
		c.spLo = spLo
		c.spHi = spHi

		local x19Lo, x19Hi = AArch64Cpu.getX(c, 19)
		local x20Lo, x20Hi = AArch64Cpu.getX(c, 20)
		local x21Lo, x21Hi = AArch64Cpu.getX(c, 21)
		local x22Lo, x22Hi = AArch64Cpu.getX(c, 22)
		local x28Lo, x28Hi = AArch64Cpu.getX(c, 28)
		local x29Lo, x29Hi = AArch64Cpu.getX(c, 29)
		local x30Lo, x30Hi = AArch64Cpu.getX(c, 30)

		AArch64Cpu.storeU64(c, spLo + 0x120, x29Lo, x29Hi)
		AArch64Cpu.storeU64(c, spLo + 0x128, x30Lo, x30Hi)
		AArch64Cpu.storeU64(c, spLo + 0x130, x28Lo, x28Hi)
		AArch64Cpu.storeU64(c, spLo + 0x140, x22Lo, x22Hi)
		AArch64Cpu.storeU64(c, spLo + 0x148, x21Lo, x21Hi)
		AArch64Cpu.storeU64(c, spLo + 0x150, x20Lo, x20Hi)
		AArch64Cpu.storeU64(c, spLo + 0x158, x19Lo, x19Hi)

		local fpLo = bit32.band(spLo + 0x120, 0xFFFFFFFF)
		AArch64Cpu.setX(c, 29, fpLo, spHi)
		local arg0Lo, arg0Hi = AArch64Cpu.getX(c, 0)
		local arg1Lo, arg1Hi = AArch64Cpu.getX(c, 1)
		local arg2Lo, arg2Hi = AArch64Cpu.getX(c, 2)

		local oldNCcalls = AArch64Cpu.loadU16(c, arg0Lo + 0x46)
		AArch64Cpu.setX(c, 22, oldNCcalls, 0)
		AArch64Cpu.setX(c, 19, arg0Lo, arg0Hi)
		AArch64Cpu.storeU64(c, fpLo + 0x18, bit32.band(fpLo - 8, 0xFFFFFFFF), spHi)
		AArch64Cpu.setX(c, 21, arg2Lo, arg2Hi)
		AArch64Cpu.storeU64(c, fpLo - 8, bit32.band(fpLo + 0x18, 0xFFFFFFFF), spHi)
		AArch64Cpu.setX(c, 20, arg1Lo, arg1Hi)

		local ljAddr = bit32.band(spLo + 8, 0xFFFFFFFF)
		local envAddr = bit32.band(spLo + 0x10, 0xFFFFFFFF)
		AArch64Cpu.storeU32(c, spLo + 0x110, 0)
		local prevLjLo, prevLjHi = AArch64Cpu.loadU64(c, arg0Lo + 0x70)
		AArch64Cpu.storeU64(c, arg0Lo + 0x70, ljAddr, spHi)
		AArch64Cpu.storeU64(c, spLo + 8, prevLjLo, prevLjHi)

		-- Call real `_setjmp` handler with LR = 0x00D3AF88 and X0 = envAddr
		AArch64Cpu.setX(c, 0, envAddr, spHi)
		AArch64Cpu.setX(c, 30, 0x00D3AF88, 0)
		local setjmpFn = symHandlers["_setjmp"]
		if setjmpFn ~= nil then
			setjmpFn(c)
		else
			PosixClockEnv.snapshotJmpBufS47(c, st, envAddr, spHi, false)
		end

		if AArch64Cpu.getW(c, 0) == 0 then
			local savedRetSp = if vm ~= nil then vm.retSp else 0
			local fLo, fHi = AArch64Cpu.getX(c, 20)
			local curL_Lo, curL_Hi = AArch64Cpu.getX(c, 19)
			local curUd_Lo, curUd_Hi = AArch64Cpu.getX(c, 21)
			AArch64Cpu.setX(c, 0, curL_Lo, curL_Hi)
			AArch64Cpu.setX(c, 1, curUd_Lo, curUd_Hi)
			local ok, err = (pcall :: any)(AArch64Cpu.callIndirect, c, fLo, fHi, 0x00D3AF98, 0)
			if not ok then
				if vm ~= nil then
					vm.retSp = savedRetSp
				end
				if type(err) == "string" and string.find(err, S47_UNWIND_SENTINEL, 1, true) ~= nil and st.pendingUnwindEnv == envAddr then
					st.pendingUnwindEnv = 0
				else
					error(err, 0)
				end
			end
		end

		-- Exact epilogue `0x00D3AF98..0x00D3AFBC`
		local curSpLo = c.spLo
		local curSpHi = c.spHi
		local curX19Lo, _ = AArch64Cpu.getX(c, 19)
		local curW22 = AArch64Cpu.getW(c, 22)
		local restPrevLo, restPrevHi = AArch64Cpu.loadU64(c, curSpLo + 8)
		AArch64Cpu.storeU16(c, curX19Lo + 0x46, curW22)
		AArch64Cpu.storeU64(c, curX19Lo + 0x70, restPrevLo, restPrevHi)
		local status = AArch64Cpu.loadU32(c, curSpLo + 0x110)
		AArch64Cpu.setW(c, 0, status)

		local r20Lo, r20Hi = AArch64Cpu.loadU64(c, curSpLo + 0x150)
		local r19Lo, r19Hi = AArch64Cpu.loadU64(c, curSpLo + 0x158)
		local r28Lo, r28Hi = AArch64Cpu.loadU64(c, curSpLo + 0x130)
		local r22Lo, r22Hi = AArch64Cpu.loadU64(c, curSpLo + 0x140)
		local r21Lo, r21Hi = AArch64Cpu.loadU64(c, curSpLo + 0x148)
		local r29Lo, r29Hi = AArch64Cpu.loadU64(c, curSpLo + 0x120)
		local r30Lo, r30Hi = AArch64Cpu.loadU64(c, curSpLo + 0x128)
		AArch64Cpu.setX(c, 20, r20Lo, r20Hi)
		AArch64Cpu.setX(c, 19, r19Lo, r19Hi)
		AArch64Cpu.setX(c, 28, r28Lo, r28Hi)
		AArch64Cpu.setX(c, 22, r22Lo, r22Hi)
		AArch64Cpu.setX(c, 21, r21Lo, r21Hi)
		AArch64Cpu.setX(c, 29, r29Lo, r29Hi)
		AArch64Cpu.setX(c, 30, r30Lo, r30Hi)
		local nextSpLo, nextSpHi = Int64.add64(curSpLo, curSpHi, 0x160, 0)
		c.spLo = nextSpLo
		c.spHi = nextSpHi
	end)
end

return PosixClockEnv
