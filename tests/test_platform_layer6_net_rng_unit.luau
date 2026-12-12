--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_layer6_net_rng_unit.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 44 Phase 2 (`G-3`, `G-4`) 9/9 live differential unit & negative-proof suite for:
	  - Opt-in Layer-6 isolation (`enableLayer5=true` preserves `355/418` `.plt` & `0x7FFE8100..`
	    guest errno page untouched; `enableLayer6=true` binds `387/386` `.plt` + `22/234` JNI).
	  - All 6/6 RNG/Entropy PLTs (`srand`, `rand`, `getentropy`, `std::__ndk1::random_device`
	    `C2`/`clEv`/`D1Ev` with strict 4-byte object canary guard at `[this + 4]`).
	  - All 26/26 Domain-10 POSIX Socket/DNS PLTs + unified VFS/socket FD namespace (`close`,
	    `fcntl`, `read`, `write`, `ENOTSOCK=88`, `EBADF=9`), LP64 Bionic 48B `struct addrinfo`
	    (`+0x18 ai_canonname`, `+0x20 ai_addr`, `+0x28 ai_next`), positive `EAI_AGAIN=2`,
	    fail-closed offline `connect -> -1 + ENETUNREACH=101`, FORTIFY `__FD_SET_chk`/`__FD_ISSET_chk`
	    trap proof, intra-VM loopback TCP/UDP/`sendmsg`/`recvmsg`/`poll`/`select`, `"SKYNET01"`
	    stream serialization, and `RobloxNetworkAdapter` fail-closed zero-emission proofs.
]]

local Memory = require("../src/vm/memory")
local AArch64Cpu = require("../src/vm/aarch64_cpu")
local PlatformBridge = require("../src/platform/platform_bridge")

local ErrnoDefs = PlatformBridge.ErrnoDefs
local PosixNet = PlatformBridge.PosixNet
local Vfs = PlatformBridge.Vfs
local NetAdapter = PlatformBridge.RobloxNetworkAdapter

local ARENA_BASE = 0x60000000
local ARENA_SIZE = 0x00080000
local SP_INIT = ARENA_BASE + 0x0007F000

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

local function emitStr(s: string)
	emitU32(#s)
	table.insert(parts, s)
end

local function emitBuf(b: buffer)
	emitU32(buffer.len(b))
	table.insert(parts, buffer.tostring(b))
end

local function writeCStr(cpu: AArch64Cpu.CpuState, va: number, text: string)
	for i = 1, #text do
		AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(text, i))
	end
	AArch64Cpu.storeU8(cpu, va + #text, 0)
end

local function readCStr(cpu: AArch64Cpu.CpuState, va: number): string
	if va == 0 then
		return "<NULL>"
	end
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

local function writeBytes(cpu: AArch64Cpu.CpuState, va: number, s: string)
	for i = 1, #s do
		AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(s, i))
	end
end

local function readBytes(cpu: AArch64Cpu.CpuState, va: number, len: number): string
	local b = buffer.create(len)
	for i = 0, len - 1 do
		buffer.writeu8(b, i, AArch64Cpu.loadU8(cpu, va + i))
	end
	return buffer.tostring(b)
end

local function fnv1aGuestRange(cpu: AArch64Cpu.CpuState, va: number, len: number): number
	local h = 0x811C9DC5
	for i = 0, len - 1 do
		local b = AArch64Cpu.loadU8(cpu, va + i)
		local x = bit32.bxor(h, b)
		local lo = bit32.band(x, 0xFFFF)
		local hi = bit32.rshift(x, 16)
		local prodLo = lo * 0x0193 + bit32.band(lo * 0x0100, 0xFFFF) * 65536
		local prodHi = bit32.band(hi * 0x0193, 0xFFFF) * 65536
		h = bit32.band(prodLo + prodHi, 0xFFFFFFFF)
	end
	return h
end

local function makeEnv(enableL6: boolean, offlineFlag: boolean?): (AArch64Cpu.CpuState, PlatformBridge.PlatformState)
	local mem = Memory.createLinear(ARENA_SIZE, 0, SP_INIT - ARENA_BASE)
	local cpu = AArch64Cpu.create(mem, SP_INIT, 0, ARENA_BASE)
	AArch64Cpu.enableHeap(cpu, 0x00100000, 0x68000000)
	local plat = PlatformBridge.new({
		realtimeEpochSec = 1700000000,
		monoNsLo = 500000000,
		monoNsHi = 0,
		stepNs = 1000,
		enableLayer5 = true,
		enableLayer6 = enableL6,
		netConfig = if offlineFlag ~= nil then { offlineFailClosed = offlineFlag } else nil,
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
	x5: number?,
	x6: number?
): (number, number)
	AArch64Cpu.setX(cpu, 0, x0 or 0, 0)
	AArch64Cpu.setX(cpu, 1, x1 or 0, 0)
	AArch64Cpu.setX(cpu, 2, x2 or 0, 0)
	AArch64Cpu.setX(cpu, 3, x3 or 0, 0)
	AArch64Cpu.setX(cpu, 4, x4 or 0, 0)
	AArch64Cpu.setX(cpu, 5, x5 or 0, 0)
	AArch64Cpu.setX(cpu, 6, x6 or 0, 0)
	AArch64Cpu.setX(cpu, 30, 0x00CE0004, 0)
	PlatformBridge.callSymbol(cpu, plat, sym)
	return AArch64Cpu.getX(cpu, 0)
end

local function writeSockaddrIn(cpu: AArch64Cpu.CpuState, va: number, port: number, a: number, b: number, c: number, d: number)
	for i = 0, 15 do
		AArch64Cpu.storeU8(cpu, va + i, 0)
	end
	AArch64Cpu.storeU16(cpu, va + 0, 2) -- AF_INET
	AArch64Cpu.storeU8(cpu, va + 2, bit32.rshift(port, 8))
	AArch64Cpu.storeU8(cpu, va + 3, bit32.band(port, 0xFF))
	AArch64Cpu.storeU8(cpu, va + 4, a)
	AArch64Cpu.storeU8(cpu, va + 5, b)
	AArch64Cpu.storeU8(cpu, va + 6, c)
	AArch64Cpu.storeU8(cpu, va + 7, d)
end

local function writeSockaddrIn6Loopback(cpu: AArch64Cpu.CpuState, va: number, port: number)
	for i = 0, 27 do
		AArch64Cpu.storeU8(cpu, va + i, 0)
	end
	AArch64Cpu.storeU16(cpu, va + 0, 10) -- AF_INET6
	AArch64Cpu.storeU8(cpu, va + 2, bit32.rshift(port, 8))
	AArch64Cpu.storeU8(cpu, va + 3, bit32.band(port, 0xFF))
	AArch64Cpu.storeU8(cpu, va + 23, 1) -- ::1
end

-- =========================================================================
-- 1. Opt-In Layer-6 Isolation & Guest Errno Page Immutability Proof
-- =========================================================================
emitTag("ISOLATION")
local cpuL5, platL5 = makeEnv(false, nil)
local l5ErrnoHash = fnv1aGuestRange(cpuL5, ErrnoDefs.STRERROR_TABLE_BASE, 0x0E80)
emitU32(platL5.implementedPltBoundCount) -- 355
emitU32(platL5.failClosedPltBoundCount) -- 418
emitU32(l5ErrnoHash)

local trapCountL5 = 0
for _, sym in ipairs({ "srand", "socket", "getaddrinfo" }) do
	local ok, err = pcall(function()
		callSym(cpuL5, platL5, sym, 0, 0, 0)
	end)
	if not ok and string.find(tostring(err), "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED", 1, true) ~= nil then
		trapCountL5 += 1
	end
end
emitU32(trapCountL5) -- 3

local cpu, plat = makeEnv(true, true)
local l6ErrnoHash = fnv1aGuestRange(cpu, ErrnoDefs.STRERROR_TABLE_BASE, 0x0E80)
emitU32(plat.implementedPltBoundCount) -- 387
emitU32(plat.failClosedPltBoundCount) -- 386
emitU32(if l6ErrnoHash == l5ErrnoHash then 1 else 0) -- 1 (0-byte shift!)
emitU32(if plat.jni ~= nil then plat.jni.implementedSlotsCount else 0) -- 22
emitU32(if plat.jni ~= nil then plat.jni.failClosedSlotsCount else 0) -- 234

-- =========================================================================
-- 2. All 6/6 Deterministic RNG & Entropy PLTs + 4-Byte Object Canary
-- =========================================================================
emitTag("RNG6")
local rDef, _ = callSym(cpu, plat, "rand")
emitU32(rDef)
callSym(cpu, plat, "srand", 42)
local r42a, _ = callSym(cpu, plat, "rand")
local r42b, _ = callSym(cpu, plat, "rand")
local r42c, _ = callSym(cpu, plat, "rand")
callSym(cpu, plat, "srand", 42)
local r42rep, _ = callSym(cpu, plat, "rand")
emitU32(r42a)
emitU32(r42b)
emitU32(r42c)
emitU32(if r42a == r42rep then 1 else 0)

local entBuf = ARENA_BASE + 0x1000
local ge0, _ = callSym(cpu, plat, "getentropy", entBuf, 0)
local ge32, _ = callSym(cpu, plat, "getentropy", entBuf, 32)
emitU32(ge0)
emitU32(ge32)
emitStr(readBytes(cpu, entBuf, 32))
local ge256, _ = callSym(cpu, plat, "getentropy", entBuf + 0x40, 256)
emitU32(ge256)
emitU32(fnv1aGuestRange(cpu, entBuf + 0x40, 256))
local geOverLo, geOverHi = callSym(cpu, plat, "getentropy", entBuf, 257)
emitU64(geOverLo, geOverHi)
emitU32(ErrnoDefs.getErrno(cpu)) -- EIO = 5
local geNullLo, geNullHi = callSym(cpu, plat, "getentropy", 0, 16)
emitU64(geNullLo, geNullHi)
emitU32(ErrnoDefs.getErrno(cpu)) -- EFAULT = 14

-- `std::__ndk1::random_device` 4-byte object guard at `[rdVa + 4]`
local rdVa = ARENA_BASE + 0x1200
local rdStrVa = rdVa + 4 -- Adjacent SSO string header at +4!
AArch64Cpu.storeU32(cpu, rdStrVa, 0xDEADBEEF)
callSym(
	cpu,
	plat,
	"_ZNSt6__ndk113random_deviceC2ERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE",
	rdVa,
	rdStrVa
)
emitU32(AArch64Cpu.loadU32(cpu, rdVa))
emitU32(AArch64Cpu.loadU32(cpu, rdStrVa)) -- MUST stay 0xDEADBEEF!
local rdV1, _ = callSym(cpu, plat, "_ZNSt6__ndk113random_deviceclEv", rdVa)
local rdV2, _ = callSym(cpu, plat, "_ZNSt6__ndk113random_deviceclEv", rdVa)
callSym(cpu, plat, "_ZNSt6__ndk113random_deviceD1Ev", rdVa)
emitU32(rdV1)
emitU32(rdV2)
emitU32(AArch64Cpu.loadU32(cpu, rdVa)) -- 0xFFFFFFFF after dtor
emitU32(AArch64Cpu.loadU32(cpu, rdStrVa)) -- STILL 0xDEADBEEF!

-- =========================================================================
-- 3. `inet_pton` / `inet_ntop` (IPv4 + IPv6 + Negatives)
-- =========================================================================
emitTag("INET")
local scratch = ARENA_BASE + 0x2000
writeCStr(cpu, scratch, "10.20.30.40")
local pton4, _ = callSym(cpu, plat, "inet_pton", 2, scratch, scratch + 0x100)
emitU32(pton4)
emitStr(readBytes(cpu, scratch + 0x100, 4))
local ntop4Va, _ = callSym(cpu, plat, "inet_ntop", 2, scratch + 0x100, scratch + 0x140, 32)
emitU32(if ntop4Va == scratch + 0x140 then 1 else 0)
emitStr(readCStr(cpu, ntop4Va))

writeCStr(cpu, scratch + 0x20, "01.2.3.4")
local ptonBad, _ = callSym(cpu, plat, "inet_pton", 2, scratch + 0x20, scratch + 0x100)
emitU32(ptonBad) -- 0
local ptonAfLo, _ = callSym(cpu, plat, "inet_pton", 99, scratch, scratch + 0x100)
emitU32(ptonAfLo) -- 0xFFFFFFFF
emitU32(ErrnoDefs.getErrno(cpu)) -- EAFNOSUPPORT = 97

writeCStr(cpu, scratch + 0x40, "2001:db8::1")
local pton6, _ = callSym(cpu, plat, "inet_pton", 10, scratch + 0x40, scratch + 0x110)
emitU32(pton6)
emitStr(readBytes(cpu, scratch + 0x110, 16))
local ntop6Va, _ = callSym(cpu, plat, "inet_ntop", 10, scratch + 0x110, scratch + 0x180, 64)
emitStr(readCStr(cpu, ntop6Va))
local ntopTiny, _ = callSym(cpu, plat, "inet_ntop", 10, scratch + 0x110, scratch + 0x180, 4)
emitU32(ntopTiny) -- 0 (NULL)
emitU32(ErrnoDefs.getErrno(cpu)) -- ENOSPC = 28

-- =========================================================================
-- 4. `getaddrinfo` / `freeaddrinfo` / `gai_strerror` / `getnameinfo` / `gethostbyname`
-- =========================================================================
emitTag("DNS")
local hintsVa = scratch + 0x200
local resPtrVa = scratch + 0x240
for i = 0, 47 do
	AArch64Cpu.storeU8(cpu, hintsVa + i, 0)
end
AArch64Cpu.storeU32(cpu, hintsVa + 0, 4) -- AI_NUMERICHOST
AArch64Cpu.storeU32(cpu, hintsVa + 4, 2) -- AF_INET
AArch64Cpu.storeU32(cpu, hintsVa + 8, 1) -- SOCK_STREAM
writeCStr(cpu, scratch + 0x260, "127.0.0.1")
writeCStr(cpu, scratch + 0x280, "8080")
local gaiOk, _ = callSym(cpu, plat, "getaddrinfo", scratch + 0x260, scratch + 0x280, hintsVa, resPtrVa)
local aiPtr, _ = AArch64Cpu.loadU64(cpu, resPtrVa)
emitU32(gaiOk) -- 0
emitU32(AArch64Cpu.loadU32(cpu, aiPtr + 4)) -- ai_family = 2
emitU32(AArch64Cpu.loadU32(cpu, aiPtr + 8)) -- ai_socktype = 1
emitU32(AArch64Cpu.loadU32(cpu, aiPtr + 16)) -- ai_addrlen = 16
local canonLo, _ = AArch64Cpu.loadU64(cpu, aiPtr + 24) -- +0x18 ai_canonname
local saLo, _ = AArch64Cpu.loadU64(cpu, aiPtr + 32) -- +0x20 ai_addr
local nextLo, _ = AArch64Cpu.loadU64(cpu, aiPtr + 40) -- +0x28 ai_next
emitU32(canonLo)
emitU32(if saLo == aiPtr + 48 then 1 else 0)
emitU32(nextLo)
emitStr(readBytes(cpu, saLo, 16))

-- `getnameinfo` numeric & offline reverse-DNS fail-closed
local niHost = scratch + 0x300
local niServ = scratch + 0x340
local gniNum, _ = callSym(cpu, plat, "getnameinfo", saLo, 16, niHost, 64, niServ, 16, 10) -- NI_NUMERICHOST|NI_NUMERICSERV
emitU32(gniNum)
emitStr(readCStr(cpu, niHost))
emitStr(readCStr(cpu, niServ))
local gniRev, _ = callSym(cpu, plat, "getnameinfo", saLo, 16, niHost, 64, niServ, 16, 0)
emitU32(gniRev) -- EAI_AGAIN = 2
local gniOvf, _ = callSym(cpu, plat, "getnameinfo", saLo, 16, niHost, 4, niServ, 16, 10)
emitU32(gniOvf) -- EAI_OVERFLOW = 14
callSym(cpu, plat, "freeaddrinfo", aiPtr)

-- Offline hostname DNS failure (`EAI_AGAIN = 2`) + `gai_strerror` + `gethostbyname` NULL
writeCStr(cpu, scratch + 0x2A0, "live.thatskygame.com")
AArch64Cpu.storeU32(cpu, hintsVa + 0, 0)
local gaiOff, _ = callSym(cpu, plat, "getaddrinfo", scratch + 0x2A0, scratch + 0x280, hintsVa, resPtrVa)
local resNullLo, _ = AArch64Cpu.loadU64(cpu, resPtrVa)
emitU32(gaiOff) -- 2 (positive EAI_AGAIN)
emitU32(resNullLo) -- 0
local gaiStr2, _ = callSym(cpu, plat, "gai_strerror", 2)
local gaiStr8, _ = callSym(cpu, plat, "gai_strerror", 8)
emitStr(readCStr(cpu, gaiStr2))
emitStr(readCStr(cpu, gaiStr8))
local ghbn, _ = callSym(cpu, plat, "gethostbyname", scratch + 0x2A0)
emitU32(ghbn) -- 0 (NULL)

-- =========================================================================
-- 5. Unified VFS/Socket FD Table, Offline Fail-Closed `ENETUNREACH (101)` & `ENOTSOCK (88)`
-- =========================================================================
emitTag("UNIFIED_OFFLINE")
Vfs.mountWritableDir(plat.vfs, "/tmp")
writeCStr(cpu, scratch + 0x400, "/tmp/fdcheck.txt")
local fileFd, _ = callSym(cpu, plat, "open", scratch + 0x400, 0x42, 0x1A4) -- O_RDWR|O_CREAT
emitU32(fileFd) -- 3
local optValVa = scratch + 0x440
local optLenVa = scratch + 0x448
AArch64Cpu.storeU32(cpu, optValVa, 1)
local notSockLo, _ = callSym(cpu, plat, "setsockopt", fileFd, 1, 2, optValVa, 4)
emitU32(notSockLo) -- 0xFFFFFFFF
emitU32(ErrnoDefs.getErrno(cpu)) -- ENOTSOCK = 88

local badFdLo, _ = callSym(cpu, plat, "connect", 99, scratch + 0x500, 16)
emitU32(badFdLo) -- 0xFFFFFFFF
emitU32(ErrnoDefs.getErrno(cpu)) -- EBADF = 9

local offSock, _ = callSym(cpu, plat, "socket", 2, 1, 0)
emitU32(offSock) -- 4 (does not collide with fileFd = 3!)
local flOrig, _ = callSym(cpu, plat, "fcntl", offSock, 3, 0) -- F_GETFL
local flSet, _ = callSym(cpu, plat, "fcntl", offSock, 4, 0x800) -- F_SETFL O_NONBLOCK
local flAfter, _ = callSym(cpu, plat, "fcntl", offSock, 3, 0)
emitU32(flOrig)
emitU32(flSet)
emitU32(flAfter)

local remoteSa = scratch + 0x500
writeSockaddrIn(cpu, remoteSa, 3439, 10, 0, 0, 1)
local connOff, _ = callSym(cpu, plat, "connect", offSock, remoteSa, 16)
local connOffErr = ErrnoDefs.getErrno(cpu)
local str101Va, _ = callSym(cpu, plat, "strerror", connOffErr)
emitU32(connOff) -- 0xFFFFFFFF
emitU32(connOffErr) -- ENETUNREACH = 101
emitStr(readCStr(cpu, str101Va)) -- "Network is unreachable"

AArch64Cpu.storeU32(cpu, optLenVa, 4)
local gsErr1, _ = callSym(cpu, plat, "getsockopt", offSock, 1, 4, optValVa, optLenVa) -- SO_ERROR
local soErr1 = AArch64Cpu.loadU32(cpu, optValVa)
AArch64Cpu.storeU32(cpu, optLenVa, 4)
callSym(cpu, plat, "getsockopt", offSock, 1, 4, optValVa, optLenVa)
local soErr2 = AArch64Cpu.loadU32(cpu, optValVa)
emitU32(gsErr1)
emitU32(soErr1) -- 101
emitU32(soErr2) -- 0 (cleared!)

local unconnSend, _ = callSym(cpu, plat, "send", offSock, scratch + 0x400, 4, 0)
emitU32(unconnSend) -- 0xFFFFFFFF
emitU32(ErrnoDefs.getErrno(cpu)) -- ENOTCONN = 107

-- Snapshot offline-only SKYNET01 stream & prove RobloxNetworkAdapter emits 0 outbound calls
local offlineStream = PosixNet.serializeStream(plat.net :: PlatformBridge.NetState)
local sinkHttp = 0
local sinkRem = 0
local offSummary = NetAdapter.applyStream(offlineStream, {
	requestAsync = function(_u: string, _m: string, _b: string)
		sinkHttp += 1
		return true, 200, ""
	end,
	fireServer = function(_ch: string, _p: string, _pt: number, _pl: string)
		sinkRem += 1
	end,
}, true)
emitU32(offSummary.recordCount)
emitU32(offSummary.offlineRejectedCount)
emitU32(offSummary.dnsRejectedCount)
emitU32(offSummary.httpRequestsEmitted) -- 0!
emitU32(offSummary.remoteEventsEmitted) -- 0!
emitU32(sinkHttp + sinkRem) -- 0!
emitU32(offSummary.digestFnv1a)

callSym(cpu, plat, "close", offSock)
callSym(cpu, plat, "close", fileFd)

-- =========================================================================
-- 6. Intra-VM Loopback TCP + `poll` + `select` + `__FD_SET_chk` / `__FD_ISSET_chk` + `read`/`write`
-- =========================================================================
emitTag("TCP_LOOPBACK")
local srvFd, _ = callSym(cpu, plat, "socket", 2, 1, 0)
AArch64Cpu.storeU32(cpu, optValVa, 1)
callSym(cpu, plat, "setsockopt", srvFd, 1, 2, optValVa, 4) -- SO_REUSEADDR
callSym(cpu, plat, "setsockopt", srvFd, 6, 1, optValVa, 4) -- TCP_NODELAY
local badOpt, _ = callSym(cpu, plat, "setsockopt", srvFd, 1, 999, optValVa, 4)
emitU32(badOpt) -- 0xFFFFFFFF
emitU32(ErrnoDefs.getErrno(cpu)) -- ENOPROTOOPT = 92

local srvSa = scratch + 0x540
writeSockaddrIn(cpu, srvSa, 18080, 127, 0, 0, 1)
local bindRc, _ = callSym(cpu, plat, "bind", srvFd, srvSa, 16)
local listenRc, _ = callSym(cpu, plat, "listen", srvFd, 8)
local emptyAcc, _ = callSym(cpu, plat, "accept", srvFd, 0, 0)
emitU32(bindRc)
emitU32(listenRc)
emitU32(emptyAcc) -- 0xFFFFFFFF
emitU32(ErrnoDefs.getErrno(cpu)) -- EAGAIN = 11

local outSa = scratch + 0x580
local outSaLen = scratch + 0x5C0
AArch64Cpu.storeU32(cpu, outSaLen, 16)
local gsnRc, _ = callSym(cpu, plat, "getsockname", srvFd, outSa, outSaLen)
emitU32(gsnRc)
emitU32(AArch64Cpu.loadU32(cpu, outSaLen))
emitStr(readBytes(cpu, outSa, 16))

local cliFd, _ = callSym(cpu, plat, "socket", 2, 1, 0)
local connOk, _ = callSym(cpu, plat, "connect", cliFd, srvSa, 16)
emitU32(connOk) -- 0

-- `poll` listener for POLLIN (pending accept)
local pollVa = scratch + 0x600
AArch64Cpu.storeU32(cpu, pollVa + 0, srvFd)
AArch64Cpu.storeU16(cpu, pollVa + 4, 1) -- POLLIN
AArch64Cpu.storeU16(cpu, pollVa + 6, 0)
local pollRdy, _ = callSym(cpu, plat, "poll", pollVa, 1, 0)
emitU32(pollRdy) -- 1
emitU32(AArch64Cpu.loadU16(cpu, pollVa + 6)) -- 1 (POLLIN)

AArch64Cpu.storeU32(cpu, outSaLen, 16)
local accFd, _ = callSym(cpu, plat, "accept", srvFd, outSa, outSaLen)
emitU32(accFd)

-- Send from client -> select + __FD_SET_chk / __FD_ISSET_chk -> peek & recv on accepted socket
local txBuf = scratch + 0x700
local rxBuf = scratch + 0x780
writeBytes(cpu, txBuf, "HELLO_TCP")
local sentN, _ = callSym(cpu, plat, "send", cliFd, txBuf, 9, 0)
emitU32(sentN) -- 9

local rsetVa = scratch + 0x800
for i = 0, 127 do
	AArch64Cpu.storeU8(cpu, rsetVa + i, 0)
end
callSym(cpu, plat, "__FD_SET_chk", accFd, rsetVa, 128)
callSym(cpu, plat, "__FD_SET_chk", cliFd, rsetVa, 128)
local isSetBefore, _ = callSym(cpu, plat, "__FD_ISSET_chk", accFd, rsetVa, 128)
local selRdy, _ = callSym(cpu, plat, "select", accFd + 2, rsetVa, 0, 0, 0)
local accReady, _ = callSym(cpu, plat, "__FD_ISSET_chk", accFd, rsetVa, 128)
local cliReady, _ = callSym(cpu, plat, "__FD_ISSET_chk", cliFd, rsetVa, 128)
emitU32(isSetBefore) -- 1
emitU32(selRdy) -- 1
emitU32(accReady) -- 1
emitU32(cliReady) -- 0

local peekN, _ = callSym(cpu, plat, "recv", accFd, rxBuf, 5, 2) -- MSG_PEEK
emitU32(peekN)
emitStr(readBytes(cpu, rxBuf, 5)) -- "HELLO"
local recvN, _ = callSym(cpu, plat, "recv", accFd, rxBuf, 16, 0)
emitU32(recvN) -- 9
emitStr(readBytes(cpu, rxBuf, 9)) -- "HELLO_TCP"

-- Unified `write` / `read` over socket FD
writeBytes(cpu, txBuf, "ACK!")
local wrN, _ = callSym(cpu, plat, "write", accFd, txBuf, 4)
local rdN, _ = callSym(cpu, plat, "read", cliFd, rxBuf, 16)
emitU32(wrN)
emitU32(rdN)
emitStr(readBytes(cpu, rxBuf, 4))

-- `shutdown(SHUT_WR)` -> peer `recv` returns 0 EOF
local shutRc, _ = callSym(cpu, plat, "shutdown", cliFd, 1)
local eofN, _ = callSym(cpu, plat, "recv", accFd, rxBuf, 16, 0)
emitU32(shutRc)
emitU32(eofN) -- 0

-- FORTIFY `__FD_SET_chk` overflow trap proof
local fortifyTrap = 0
local okF1, errF1 = pcall(function()
	callSym(cpu, plat, "__FD_SET_chk", 1024, rsetVa, 128)
end)
if not okF1 and string.find(tostring(errF1), "FAIL_CLOSED_FORTIFY_FD_SET_OVERFLOW", 1, true) ~= nil then
	fortifyTrap += 1
end
local okF2, errF2 = pcall(function()
	callSym(cpu, plat, "__FD_ISSET_chk", accFd, rsetVa, 64)
end)
if not okF2 and string.find(tostring(errF2), "FAIL_CLOSED_FORTIFY_FD_SET_OVERFLOW", 1, true) ~= nil then
	fortifyTrap += 1
end
emitU32(fortifyTrap) -- 2

callSym(cpu, plat, "close", accFd)
callSym(cpu, plat, "close", cliFd)
callSym(cpu, plat, "close", srvFd)

-- =========================================================================
-- 7. Intra-VM Loopback UDP `sendto`/`recvfrom` & `sendmsg`/`recvmsg` (56 B `msghdr`)
-- =========================================================================
emitTag("UDP_MSG")
local u1, _ = callSym(cpu, plat, "socket", 2, 2, 0) -- UDP IPv4
local u2, _ = callSym(cpu, plat, "socket", 2, 2, 0)
local udpSa = scratch + 0x900
writeSockaddrIn(cpu, udpSa, 19090, 127, 0, 0, 1)
callSym(cpu, plat, "bind", u1, udpSa, 16)

writeBytes(cpu, txBuf, "UDP_PING")
local stN, _ = callSym(cpu, plat, "sendto", u2, txBuf, 8, 0, udpSa, 16)
AArch64Cpu.storeU32(cpu, outSaLen, 16)
local rfN, _ = callSym(cpu, plat, "recvfrom", u1, rxBuf, 32, 0, outSa, outSaLen)
emitU32(stN) -- 8
emitU32(rfN) -- 8
emitStr(readBytes(cpu, rxBuf, 8))

-- Offline `sendto` -> `-1 + ENETUNREACH (101)`
local stOff, _ = callSym(cpu, plat, "sendto", u2, txBuf, 8, 0, remoteSa, 16)
emitU32(stOff)
emitU32(ErrnoDefs.getErrno(cpu)) -- 101

-- `sendmsg` / `recvmsg` scatter-gather `2` `iovec`s over IPv6 `[::1]:19091`
local u6a, _ = callSym(cpu, plat, "socket", 10, 2, 0)
local u6b, _ = callSym(cpu, plat, "socket", 10, 2, 0)
local udp6Sa = scratch + 0x940
writeSockaddrIn6Loopback(cpu, udp6Sa, 19091)
callSym(cpu, plat, "bind", u6a, udp6Sa, 28)

local iovTx = scratch + 0xA00
local iovRx = scratch + 0xA40
local msgTx = scratch + 0xA80
local msgRx = scratch + 0xAC0
writeBytes(cpu, scratch + 0xB00, "SKY_")
writeBytes(cpu, scratch + 0xB10, "MSG")
AArch64Cpu.storeU64(cpu, iovTx + 0, scratch + 0xB00, 0)
AArch64Cpu.storeU64(cpu, iovTx + 8, 4, 0)
AArch64Cpu.storeU64(cpu, iovTx + 16, scratch + 0xB10, 0)
AArch64Cpu.storeU64(cpu, iovTx + 24, 3, 0)
for i = 0, 55 do
	AArch64Cpu.storeU8(cpu, msgTx + i, 0)
	AArch64Cpu.storeU8(cpu, msgRx + i, 0)
end
AArch64Cpu.storeU64(cpu, msgTx + 0, udp6Sa, 0) -- msg_name
AArch64Cpu.storeU32(cpu, msgTx + 8, 28) -- msg_namelen
AArch64Cpu.storeU64(cpu, msgTx + 16, iovTx, 0) -- msg_iov
AArch64Cpu.storeU64(cpu, msgTx + 24, 2, 0) -- msg_iovlen
local smN, _ = callSym(cpu, plat, "sendmsg", u6b, msgTx, 0)

AArch64Cpu.storeU64(cpu, iovRx + 0, scratch + 0xB40, 0)
AArch64Cpu.storeU64(cpu, iovRx + 8, 3, 0)
AArch64Cpu.storeU64(cpu, iovRx + 16, scratch + 0xB50, 0)
AArch64Cpu.storeU64(cpu, iovRx + 24, 8, 0)
AArch64Cpu.storeU64(cpu, msgRx + 0, scratch + 0xB80, 0)
AArch64Cpu.storeU32(cpu, msgRx + 8, 28)
AArch64Cpu.storeU64(cpu, msgRx + 16, iovRx, 0)
AArch64Cpu.storeU64(cpu, msgRx + 24, 2, 0)
local rmN, _ = callSym(cpu, plat, "recvmsg", u6a, msgRx, 0)
emitU32(smN) -- 7
emitU32(rmN) -- 7
emitStr(readBytes(cpu, scratch + 0xB40, 3) .. readBytes(cpu, scratch + 0xB50, 4)) -- "SKY_MSG"
emitU32(AArch64Cpu.loadU32(cpu, msgRx + 8)) -- 28
emitU32(AArch64Cpu.loadU32(cpu, msgRx + 48)) -- msg_flags = 0

callSym(cpu, plat, "close", u1)
callSym(cpu, plat, "close", u2)
callSym(cpu, plat, "close", u6a)
callSym(cpu, plat, "close", u6b)

-- =========================================================================
-- 8. Full `"SKYNET01"` Stream + Empty & Online Adapter Replay Proofs
-- =========================================================================
emitTag("SKYNET_STREAM")
local fullStream = PosixNet.serializeStream(plat.net :: PlatformBridge.NetState)
emitBuf(fullStream)

-- Empty stream -> 0 outbound calls
local emptyNet = PosixNet.new({ offlineFailClosed = false })
local emptyStream = PosixNet.serializeStream(emptyNet)
local emptySum = NetAdapter.applyStream(emptyStream, {
	fireServer = function()
		error("MUST_NOT_FIRE_ON_EMPTY_STREAM")
	end,
}, true)
emitU32(emptySum.recordCount) -- 0
emitU32(emptySum.remoteEventsEmitted) -- 0

-- Online-mode stream replay with injected RemoteEvent sink
local onlineBuf = buffer.create(buffer.len(fullStream))
buffer.copy(onlineBuf, 0, fullStream, 0, buffer.len(fullStream))
buffer.writeu32(onlineBuf, 12, 0) -- flip offlineFailClosed=0 to test online sink dispatch
local dispatched = 0
local onlineSum = NetAdapter.applyStream(onlineBuf, {
	fireServer = function(_ch: string, _p: string, _pt: number, pl: string)
		dispatched += #pl
	end,
}, true)
emitU32(onlineSum.remoteEventsEmitted)
emitU32(onlineSum.bytesDispatched)
emitU32(dispatched)
emitU32(onlineSum.digestFnv1a)

local finalBytes = table.concat(parts)
local outBuf = buffer.create(#finalBytes)
buffer.writestring(outBuf, 0, finalBytes)
return outBuf
