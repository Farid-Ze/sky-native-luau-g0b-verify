--!strict
--!native
--!optimize 2

--[[
	src/platform/posix_net.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Opt-in Layer-6 Domain-10 POSIX Socket / DNS bridge (`enableLayer6 = true`):
	  - Binds ALL 26/26 Domain-10 `.plt` symbols from `bin/libBootloader.so` (`libc.so`)
	  - Shares unified FD namespace (`fd >= 3`, `< 1024`) with `src/platform/vfs.luau`
	  - Wraps `close`, `fcntl`, `read`, `write` strictly when `enableLayer6 == true`
	  - Enforces Scenario B fail-closed offline default (`connect` -> `-1 + ENETUNREACH (101)`,
	    `getaddrinfo`/`getnameinfo` hostname -> positive Bionic `EAI_AGAIN (2)`,
	    `gethostbyname` -> `NULL (0)`), with explicit intra-VM loopback (`127.0.0.1` / `::1`)
	    for unit tests binding their own listener/UDP peer inside the same guest VM
	  - Emits deterministic binary `"SKYNET01"` command stream for `RobloxNetworkAdapter`
	ZERO host sockets, ZERO synthetic remote servers, 1:1 mirrored in `tools/platform_layer6_twin.py`.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local ErrnoDefs = require("./errno_defs")
local Vfs = require("./vfs")
local RobloxNetworkAdapter = require("./roblox_network_adapter")

type CpuState = AArch64Cpu.CpuState
type VfsState = Vfs.VfsState

export type NetConfig = {
	offlineFailClosed: boolean?,
}

type DgramPacket = {
	data: string,
	srcFamily: number,
	srcPort: number,
	srcAddrBytes: string,
}

type SocketRecord = {
	fd: number,
	family: number,
	sockType: number,
	protocol: number,
	nonBlock: boolean,
	cloExec: boolean,
	bound: boolean,
	boundAddrBytes: string,
	boundPort: number,
	listening: boolean,
	backlog: number,
	connected: boolean,
	peerFd: number,
	peerAddrBytes: string,
	peerPort: number,
	shutRd: boolean,
	shutWr: boolean,
	peerShutWr: boolean,
	soReuseAddr: number,
	soReusePort: number,
	soBroadcast: number,
	soKeepAlive: number,
	soSndBuf: number,
	soRcvBuf: number,
	soError: number,
	tcpNoDelay: number,
	ipv6Only: number,
	rcvTimeoSec: number,
	rcvTimeoUsec: number,
	sndTimeoSec: number,
	sndTimeoUsec: number,
	recvBuf: string,
	acceptQueue: { number },
	dgramQueue: { DgramPacket },
}

type NetStreamRec = {
	op: number,
	fd: number,
	family: number,
	port: number,
	result: number,
	errCode: number,
	peerText: string,
	payload: string,
}

export type NetState = {
	offlineFailClosed: boolean,
	sockets: { [number]: SocketRecord },
	nextEphemeralPort: number,
	addrinfoSlotsUsed: { [number]: boolean },
	records: { NetStreamRec },
	totalSocketCalls: number,
	offlineConnectRejects: number,
	dnsOfflineRejects: number,
}

-- Android Bionic ARM64 socket/poll/addrinfo constants
local AF_UNSPEC = 0
local AF_INET = 2
local AF_INET6 = 10

local SOCK_STREAM = 1
local SOCK_DGRAM = 2
local SOCK_TYPE_MASK = 0xFF
local SOCK_NONBLOCK = 0x800
local SOCK_CLOEXEC = 0x80000

local SOL_SOCKET = 1
local IPPROTO_TCP = 6
local IPPROTO_UDP = 17
local IPPROTO_IPV6 = 41

local SO_REUSEADDR = 2
local SO_TYPE = 3
local SO_ERROR = 4
local SO_BROADCAST = 6
local SO_SNDBUF = 7
local SO_RCVBUF = 8
local SO_KEEPALIVE = 9
local SO_REUSEPORT = 15
local SO_RCVTIMEO = 20
local SO_SNDTIMEO = 21

local TCP_NODELAY = 1
local IPV6_V6ONLY = 26

local SHUT_RD = 0
local SHUT_WR = 1
local SHUT_RDWR = 2

local POLLIN = 0x0001
local POLLOUT = 0x0004
local POLLHUP = 0x0010
local POLLNVAL = 0x0020

local MSG_PEEK = 0x02
local MSG_TRUNC = 0x20

local AI_PASSIVE = 0x01
local AI_NUMERICHOST = 0x04

local NI_NUMERICHOST = 0x02

local EAI_AGAIN = 2
local EAI_FAIL = 4
local EAI_FAMILY = 5
local EAI_MEMORY = 6
local EAI_NONAME = 8
local EAI_SERVICE = 9
local EAI_SOCKTYPE = 10
local EAI_OVERFLOW = 14

local F_GETFD = 1
local F_SETFD = 2
local F_GETFL = 3
local F_SETFL = 4
local O_RDWR = 2
local O_NONBLOCK = 0x800
local FD_CLOEXEC = 1

local ZERO_IPV4 = "\0\0\0\0"
local LOOPBACK_IPV4 = "\127\0\0\1"
local ZERO_IPV6 = string.rep("\0", 16)
local LOOPBACK_IPV6 = string.rep("\0", 15) .. "\1"

local function setRetS64(cpu: CpuState, val: number)
	if val < 0 then
		local pos = -val
		local hi = math.floor(pos / 4294967296)
		local lo = bit32.band(pos - hi * 4294967296, 0xFFFFFFFF)
		local nLo = bit32.band(bit32.bnot(lo) + 1, 0xFFFFFFFF)
		local carry = if nLo == 0 then 1 else 0
		local nHi = bit32.band(bit32.bnot(hi) + carry, 0xFFFFFFFF)
		AArch64Cpu.setX(cpu, 0, nLo, nHi)
	else
		local hi = math.floor(val / 4294967296)
		local lo = bit32.band(val - hi * 4294967296, 0xFFFFFFFF)
		AArch64Cpu.setX(cpu, 0, lo, hi)
	end
end

local function failErrno(cpu: CpuState, code: number)
	ErrnoDefs.setErrno(cpu, code)
	setRetS64(cpu, -1)
end

local function pushRec(
	net: NetState,
	op: number,
	fd: number,
	family: number,
	port: number,
	result: number,
	errCode: number,
	peerText: string,
	payload: string
)
	local clippedPeer = if #peerText > 255 then string.sub(peerText, 1, 255) else peerText
	local clippedPay = if #payload > 1024 then string.sub(payload, 1, 1024) else payload
	net.records[#net.records + 1] = {
		op = op,
		fd = fd,
		family = family,
		port = bit32.band(port, 0xFFFF),
		result = result,
		errCode = errCode,
		peerText = clippedPeer,
		payload = clippedPay,
	}
end

local function parseIpv4(s: string): string?
	local octets: { number } = {}
	local idx = 1
	local n = #s
	if n == 0 then
		return nil
	end
	for part = 1, 4 do
		if idx > n then
			return nil
		end
		local dotPos = string.find(s, ".", idx, true)
		local tok: string
		if part < 4 then
			if dotPos == nil then
				return nil
			end
			tok = string.sub(s, idx, dotPos - 1)
			idx = dotPos + 1
		else
			if dotPos ~= nil then
				return nil
			end
			tok = string.sub(s, idx, n)
		end
		if #tok == 0 or #tok > 3 then
			return nil
		end
		if #tok > 1 and string.byte(tok, 1) == 48 then
			return nil -- Reject leading zeros per POSIX `inet_pton`
		end
		local val = 0
		for j = 1, #tok do
			local c = string.byte(tok, j)
			if c < 48 or c > 57 then
				return nil
			end
			val = val * 10 + (c - 48)
		end
		if val > 255 then
			return nil
		end
		octets[part] = val
	end
	return string.char(octets[1], octets[2], octets[3], octets[4])
end

local function formatIpv4(raw: string): string
	if #raw ~= 4 then
		return "0.0.0.0"
	end
	return string.format(
		"%d.%d.%d.%d",
		string.byte(raw, 1),
		string.byte(raw, 2),
		string.byte(raw, 3),
		string.byte(raw, 4)
	)
end

local function parseHexGroup(tok: string): number?
	if #tok == 0 or #tok > 4 then
		return nil
	end
	local v = 0
	for i = 1, #tok do
		local c = string.byte(tok, i)
		local d = -1
		if c >= 48 and c <= 57 then
			d = c - 48
		elseif c >= 65 and c <= 70 then
			d = c - 55
		elseif c >= 97 and c <= 102 then
			d = c - 87
		else
			return nil
		end
		v = v * 16 + d
	end
	return v
end

local function parseIpv6Side(part: string): { number }?
	if part == "" then
		return {}
	end
	local groups: { number } = {}
	local idx = 1
	local n = #part
	while idx <= n do
		local colon = string.find(part, ":", idx, true)
		local tok: string
		if colon ~= nil then
			tok = string.sub(part, idx, colon - 1)
			idx = colon + 1
			if idx > n then
				return nil -- trailing single ':'
			end
		else
			tok = string.sub(part, idx, n)
			idx = n + 1
		end
		if string.find(tok, ".", 1, true) ~= nil then
			if idx <= n then
				return nil -- IPv4 tail must be last
			end
			local v4 = parseIpv4(tok)
			if v4 == nil then
				return nil
			end
			groups[#groups + 1] = string.byte(v4, 1) * 256 + string.byte(v4, 2)
			groups[#groups + 1] = string.byte(v4, 3) * 256 + string.byte(v4, 4)
		else
			local g = parseHexGroup(tok)
			if g == nil then
				return nil
			end
			groups[#groups + 1] = g
		end
	end
	return groups
end

local function parseIpv6(s: string): string?
	if #s < 2 then
		return nil
	end
	local dd = string.find(s, "::", 1, true)
	local words: { number } = {}
	if dd ~= nil then
		if string.find(s, "::", dd + 2, true) ~= nil then
			return nil -- Multiple `::` illegal
		end
		local leftStr = string.sub(s, 1, dd - 1)
		local rightStr = string.sub(s, dd + 2)
		local left = parseIpv6Side(leftStr)
		local right = parseIpv6Side(rightStr)
		if left == nil or right == nil then
			return nil
		end
		local fill = 8 - (#left + #right)
		if fill < 1 then
			return nil
		end
		for i = 1, #left do
			words[#words + 1] = left[i]
		end
		for _ = 1, fill do
			words[#words + 1] = 0
		end
		for i = 1, #right do
			words[#words + 1] = right[i]
		end
	else
		local all = parseIpv6Side(s)
		if all == nil or #all ~= 8 then
			return nil
		end
		words = all
	end
	local bytes: { string } = {}
	for i = 1, 8 do
		local w = words[i]
		bytes[#bytes + 1] = string.char(bit32.rshift(w, 8), bit32.band(w, 0xFF))
	end
	return table.concat(bytes)
end

local function formatIpv6(raw: string): string
	if #raw ~= 16 then
		return "::"
	end
	local words: { number } = {}
	for i = 1, 8 do
		local b0 = string.byte(raw, (i - 1) * 2 + 1)
		local b1 = string.byte(raw, (i - 1) * 2 + 2)
		words[i] = b0 * 256 + b1
	end
	-- RFC 5952 longest run of zeros (len >= 2)
	local bestStart = 0
	local bestLen = 0
	local curStart = 0
	local curLen = 0
	for i = 1, 8 do
		if words[i] == 0 then
			if curLen == 0 then
				curStart = i
			end
			curLen += 1
			if curLen > bestLen then
				bestStart = curStart
				bestLen = curLen
			end
		else
			curLen = 0
		end
	end
	if bestLen < 2 then
		bestStart = 0
		bestLen = 0
	end
	local out: { string } = {}
	local i = 1
	while i <= 8 do
		if bestLen >= 2 and i == bestStart then
			if i == 1 then
				out[#out + 1] = "::"
			else
				out[#out + 1] = ":"
			end
			i += bestLen
		else
			if i > 1 and not (bestLen >= 2 and i == bestStart + bestLen) then
				out[#out + 1] = ":"
			end
			out[#out + 1] = string.format("%x", words[i])
			i += 1
		end
	end
	return table.concat(out)
end

local function formatIp(family: number, raw: string): string
	if family == AF_INET6 then
		return formatIpv6(raw)
	end
	return formatIpv4(raw)
end

local function isLoopbackOrAny(family: number, raw: string): boolean
	if family == AF_INET then
		return raw == LOOPBACK_IPV4 or raw == ZERO_IPV4
	elseif family == AF_INET6 then
		return raw == LOOPBACK_IPV6 or raw == ZERO_IPV6
	end
	return false
end

local function readGuestBytes(cpu: CpuState, va: number, len: number): string
	if len <= 0 then
		return ""
	end
	local addr = bit32.band(va, 0xFFFFFFFF)
	local buf = buffer.create(len)
	for i = 0, len - 1 do
		buffer.writeu8(buf, i, AArch64Cpu.loadU8(cpu, addr + i))
	end
	return buffer.tostring(buf)
end

local function writeGuestBytes(cpu: CpuState, va: number, data: string, maxLen: number): number
	local n = if #data < maxLen then #data else maxLen
	local addr = bit32.band(va, 0xFFFFFFFF)
	for i = 1, n do
		AArch64Cpu.storeU8(cpu, addr + i - 1, string.byte(data, i))
	end
	return n
end

local function readSockaddr(cpu: CpuState, saLo: number, saHi: number, saLen: number): (number?, number?, string?, number)
	if saLo == 0 and saHi == 0 then
		return nil, nil, nil, ErrnoDefs.EFAULT
	end
	if saHi ~= 0 or saLen < 2 then
		return nil, nil, nil, ErrnoDefs.EINVAL
	end
	local addr = bit32.band(saLo, 0xFFFFFFFF)
	local fam = AArch64Cpu.loadU16(cpu, addr)
	if fam == AF_INET then
		if saLen < 16 then
			return nil, nil, nil, ErrnoDefs.EINVAL
		end
		local portHi = AArch64Cpu.loadU8(cpu, addr + 2)
		local portLo = AArch64Cpu.loadU8(cpu, addr + 3)
		local port = portHi * 256 + portLo
		local ipBytes = readGuestBytes(cpu, addr + 4, 4)
		return AF_INET, port, ipBytes, 0
	elseif fam == AF_INET6 then
		if saLen < 28 then
			return nil, nil, nil, ErrnoDefs.EINVAL
		end
		local portHi = AArch64Cpu.loadU8(cpu, addr + 2)
		local portLo = AArch64Cpu.loadU8(cpu, addr + 3)
		local port = portHi * 256 + portLo
		local ipBytes = readGuestBytes(cpu, addr + 8, 16)
		return AF_INET6, port, ipBytes, 0
	end
	return nil, nil, nil, ErrnoDefs.EAFNOSUPPORT
end

local function buildSockaddrBytes(family: number, port: number, ipBytes: string): string
	local pHi = bit32.band(bit32.rshift(port, 8), 0xFF)
	local pLo = bit32.band(port, 0xFF)
	if family == AF_INET6 then
		local ip16 = if #ipBytes == 16 then ipBytes else ZERO_IPV6
		return string.char(10, 0, pHi, pLo, 0, 0, 0, 0) .. ip16 .. "\0\0\0\0"
	end
	local ip4 = if #ipBytes == 4 then ipBytes else ZERO_IPV4
	return string.char(2, 0, pHi, pLo) .. ip4 .. "\0\0\0\0\0\0\0\0"
end

local function writeSockaddrOut(
	cpu: CpuState,
	outLo: number,
	outHi: number,
	lenPtrLo: number,
	lenPtrHi: number,
	family: number,
	port: number,
	ipBytes: string
)
	if (outLo == 0 and outHi == 0) or (lenPtrLo == 0 and lenPtrHi == 0) then
		return
	end
	local raw = buildSockaddrBytes(family, port, ipBytes)
	local lenVa = bit32.band(lenPtrLo, 0xFFFFFFFF)
	local cap = AArch64Cpu.loadU32(cpu, lenVa)
	writeGuestBytes(cpu, outLo, raw, cap)
	AArch64Cpu.storeU32(cpu, lenVa, #raw)
end

local function lookupSock(cpu: CpuState, net: NetState, vfs: VfsState, fd: number): SocketRecord?
	local s = net.sockets[fd]
	if s ~= nil then
		return s
	end
	if Vfs.isOpenFileFd(vfs, fd) then
		failErrno(cpu, ErrnoDefs.ENOTSOCK)
	else
		failErrno(cpu, ErrnoDefs.EBADF)
	end
	return nil
end

local function allocEphemeralPort(net: NetState): number
	local p = net.nextEphemeralPort
	net.nextEphemeralPort += 1
	if net.nextEphemeralPort > 65000 then
		net.nextEphemeralPort = 49152
	end
	return p
end

local function findBoundSocket(
	net: NetState,
	family: number,
	sockType: number,
	targetIp: string,
	port: number,
	requireListening: boolean
): SocketRecord?
	if not isLoopbackOrAny(family, targetIp) then
		return nil
	end
	local bestFd = -1
	local bestSock: SocketRecord? = nil
	for fd, s in pairs(net.sockets) do
		if
			s.family == family
			and s.sockType == sockType
			and s.bound
			and s.boundPort == port
			and (not requireListening or s.listening)
			and isLoopbackOrAny(family, s.boundAddrBytes)
		then
			if bestFd < 0 or fd < bestFd then
				bestFd = fd
				bestSock = s
			end
		end
	end
	return bestSock
end

local function parseNumericPort(serv: string?): number?
	if serv == nil or serv == "" then
		return 0
	end
	if #serv > 5 then
		return nil
	end
	local v = 0
	for i = 1, #serv do
		local c = string.byte(serv, i)
		if c < 48 or c > 57 then
			return nil
		end
		v = v * 10 + (c - 48)
	end
	if v > 65535 then
		return nil
	end
	return v
end

local function checkFdSetBounds(fd: number, setLo: number, setHi: number, setSizeLo: number, setSizeHi: number)
	local sfd = if fd >= 0x80000000 then fd - 4294967296 else fd
	if sfd < 0 or sfd >= 1024 or (setLo == 0 and setHi == 0) or (setSizeHi == 0 and setSizeLo < 128) then
		error(
			string.format(
				"FAIL_CLOSED_FORTIFY_FD_SET_OVERFLOW: fd=%d set=0x%08X size=%d",
				sfd,
				bit32.band(setLo, 0xFFFFFFFF),
				setSizeLo
			)
		)
	end
end

local function isFdReadable(net: NetState, vfs: VfsState, fd: number): (boolean, boolean, boolean)
	-- returns (exists, readable, hup)
	local s = net.sockets[fd]
	if s ~= nil then
		if s.listening then
			return true, #s.acceptQueue > 0, false
		elseif s.sockType == SOCK_DGRAM then
			return true, #s.dgramQueue > 0 or s.shutRd, false
		else
			local rdy = #s.recvBuf > 0 or s.peerShutWr or s.shutRd
			return true, rdy, s.peerShutWr
		end
	end
	local pipeAvail = Vfs.pipeReadableBytes(vfs, fd)
	if pipeAvail >= 0 then
		return true, pipeAvail > 0, false
	end
	if Vfs.isOpenFileFd(vfs, fd) then
		return true, true, false
	end
	return false, false, false
end

local function isFdWritable(net: NetState, vfs: VfsState, fd: number): (boolean, boolean)
	local s = net.sockets[fd]
	if s ~= nil then
		if s.listening then
			return true, false
		end
		if s.sockType == SOCK_DGRAM then
			return true, not s.shutWr
		end
		return true, s.connected and not s.shutWr
	end
	if Vfs.isOpenFileFd(vfs, fd) then
		return true, true
	end
	return false, false
end

local PosixNet = {}

function PosixNet.new(cfg: NetConfig?): NetState
	local c = cfg or ({} :: NetConfig)
	local offline = if c.offlineFailClosed ~= nil then c.offlineFailClosed else true
	return {
		offlineFailClosed = offline,
		sockets = {},
		nextEphemeralPort = 49152,
		addrinfoSlotsUsed = {},
		records = {},
		totalSocketCalls = 0,
		offlineConnectRejects = 0,
		dnsOfflineRejects = 0,
	}
end

function PosixNet.serializeStream(net: NetState): buffer
	local totalLen = 20
	for i = 1, #net.records do
		local r = net.records[i]
		totalLen += 20 + #r.peerText + #r.payload
	end
	local out = buffer.create(totalLen)
	buffer.writestring(out, 0, RobloxNetworkAdapter.MAGIC, 8)
	buffer.writeu32(out, 8, RobloxNetworkAdapter.VERSION)
	buffer.writeu32(out, 12, if net.offlineFailClosed then 1 else 0)
	buffer.writeu32(out, 16, #net.records)
	local pos = 20
	for i = 1, #net.records do
		local r = net.records[i]
		buffer.writeu8(out, pos, bit32.band(r.op, 0xFF))
		buffer.writeu8(out, pos + 1, bit32.band(r.family, 0xFF))
		buffer.writeu16(out, pos + 2, bit32.band(r.port, 0xFFFF))
		buffer.writei32(out, pos + 4, r.fd)
		buffer.writei32(out, pos + 8, r.result)
		buffer.writeu32(out, pos + 12, bit32.band(r.errCode, 0xFFFFFFFF))
		buffer.writeu16(out, pos + 16, #r.peerText)
		buffer.writeu16(out, pos + 18, #r.payload)
		pos += 20
		if #r.peerText > 0 then
			buffer.writestring(out, pos, r.peerText, #r.peerText)
			pos += #r.peerText
		end
		if #r.payload > 0 then
			buffer.writestring(out, pos, r.payload, #r.payload)
			pos += #r.payload
		end
	end
	return out
end

function PosixNet.registerLayer6Handlers(
	net: NetState,
	vfs: VfsState,
	symHandlers: { [string]: (CpuState) -> () },
	callCounts: { [string]: number },
	regSym: (string, (CpuState) -> ()) -> ()
)
	local function sendPayload(
		cpu: CpuState,
		s: SocketRecord,
		payload: string,
		destFam: number?,
		destPort: number?,
		destIp: string?
	): number
		if s.shutWr then
			failErrno(cpu, ErrnoDefs.EPIPE)
			pushRec(net, RobloxNetworkAdapter.OP_SEND, s.fd, s.family, s.peerPort, -1, ErrnoDefs.EPIPE, "", "")
			return -1
		end
		if destFam ~= nil and destPort ~= nil and destIp ~= nil then
			if destFam ~= s.family then
				failErrno(cpu, ErrnoDefs.EAFNOSUPPORT)
				return -1
			end
			local peer = findBoundSocket(net, destFam, s.sockType, destIp, destPort, false)
			if peer == nil then
				net.offlineConnectRejects += 1
				failErrno(cpu, ErrnoDefs.ENETUNREACH)
				pushRec(
					net,
					RobloxNetworkAdapter.OP_SEND,
					s.fd,
					destFam,
					destPort,
					-1,
					ErrnoDefs.ENETUNREACH,
					formatIp(destFam, destIp),
					""
				)
				return -1
			end
			if not s.bound then
				s.bound = true
				s.boundPort = allocEphemeralPort(net)
				s.boundAddrBytes = if s.family == AF_INET6 then LOOPBACK_IPV6 else LOOPBACK_IPV4
			end
			peer.dgramQueue[#peer.dgramQueue + 1] = {
				data = payload,
				srcFamily = s.family,
				srcPort = s.boundPort,
				srcAddrBytes = s.boundAddrBytes,
			}
			pushRec(
				net,
				RobloxNetworkAdapter.OP_SEND,
				s.fd,
				destFam,
				destPort,
				#payload,
				0,
				formatIp(destFam, destIp),
				payload
			)
			setRetS64(cpu, #payload)
			return #payload
		end

		if not s.connected then
			failErrno(cpu, ErrnoDefs.ENOTCONN)
			pushRec(net, RobloxNetworkAdapter.OP_SEND, s.fd, s.family, 0, -1, ErrnoDefs.ENOTCONN, "", "")
			return -1
		end
		local peer = net.sockets[s.peerFd]
		if peer == nil or peer.shutRd then
			failErrno(cpu, ErrnoDefs.EPIPE)
			pushRec(
				net,
				RobloxNetworkAdapter.OP_SEND,
				s.fd,
				s.family,
				s.peerPort,
				-1,
				ErrnoDefs.EPIPE,
				formatIp(s.family, s.peerAddrBytes),
				""
			)
			return -1
		end
		if s.sockType == SOCK_DGRAM then
			peer.dgramQueue[#peer.dgramQueue + 1] = {
				data = payload,
				srcFamily = s.family,
				srcPort = s.boundPort,
				srcAddrBytes = s.boundAddrBytes,
			}
		else
			peer.recvBuf = peer.recvBuf .. payload
		end
		pushRec(
			net,
			RobloxNetworkAdapter.OP_SEND,
			s.fd,
			s.family,
			s.peerPort,
			#payload,
			0,
			formatIp(s.family, s.peerAddrBytes),
			payload
		)
		setRetS64(cpu, #payload)
		return #payload
	end

	local function recvPayload(
		cpu: CpuState,
		s: SocketRecord,
		maxLen: number,
		flags: number
	): (string?, number, number, string, boolean)
		local peek = bit32.band(flags, MSG_PEEK) ~= 0
		if s.sockType == SOCK_DGRAM then
			if #s.dgramQueue == 0 then
				failErrno(cpu, ErrnoDefs.EAGAIN)
				return nil, s.family, 0, ZERO_IPV4, false
			end
			local pkt = s.dgramQueue[1]
			if not peek then
				table.remove(s.dgramQueue, 1)
			end
			local truncated = #pkt.data > maxLen
			local chunk = if truncated then string.sub(pkt.data, 1, maxLen) else pkt.data
			pushRec(
				net,
				RobloxNetworkAdapter.OP_RECV,
				s.fd,
				pkt.srcFamily,
				pkt.srcPort,
				#chunk,
				0,
				formatIp(pkt.srcFamily, pkt.srcAddrBytes),
				chunk
			)
			return chunk, pkt.srcFamily, pkt.srcPort, pkt.srcAddrBytes, truncated
		end

		if not s.connected then
			failErrno(cpu, ErrnoDefs.ENOTCONN)
			return nil, s.family, 0, ZERO_IPV4, false
		end
		if #s.recvBuf == 0 then
			if s.peerShutWr or s.shutRd then
				pushRec(
					net,
					RobloxNetworkAdapter.OP_RECV,
					s.fd,
					s.family,
					s.peerPort,
					0,
					0,
					formatIp(s.family, s.peerAddrBytes),
					""
				)
				return "", s.family, s.peerPort, s.peerAddrBytes, false
			end
			failErrno(cpu, ErrnoDefs.EAGAIN)
			return nil, s.family, s.peerPort, s.peerAddrBytes, false
		end
		local take = if #s.recvBuf < maxLen then #s.recvBuf else maxLen
		local chunk = string.sub(s.recvBuf, 1, take)
		if not peek then
			s.recvBuf = string.sub(s.recvBuf, take + 1)
		end
		pushRec(
			net,
			RobloxNetworkAdapter.OP_RECV,
			s.fd,
			s.family,
			s.peerPort,
			#chunk,
			0,
			formatIp(s.family, s.peerAddrBytes),
			chunk
		)
		return chunk, s.family, s.peerPort, s.peerAddrBytes, false
	end

	-- 1. `inet_pton` (`0x02C4AF90`)
	regSym("inet_pton", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local af = AArch64Cpu.getW(cpu, 0)
		local srcLo, srcHi = AArch64Cpu.getX(cpu, 1)
		local dstLo, dstHi = AArch64Cpu.getX(cpu, 2)
		if af ~= AF_INET and af ~= AF_INET6 then
			failErrno(cpu, ErrnoDefs.EAFNOSUPPORT)
			return
		end
		local txt = ErrnoDefs.readGuestCStr(cpu, srcLo, srcHi, 128)
		if txt == nil or (dstLo == 0 and dstHi == 0) then
			failErrno(cpu, ErrnoDefs.EFAULT)
			return
		end
		local raw = if af == AF_INET then parseIpv4(txt) else parseIpv6(txt)
		if raw == nil then
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		writeGuestBytes(cpu, dstLo, raw, #raw)
		AArch64Cpu.setW(cpu, 0, 1)
	end)

	-- 2. `inet_ntop` (`0x02C4D3E0`)
	regSym("inet_ntop", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local af = AArch64Cpu.getW(cpu, 0)
		local srcLo, srcHi = AArch64Cpu.getX(cpu, 1)
		local dstLo, dstHi = AArch64Cpu.getX(cpu, 2)
		local size = AArch64Cpu.getW(cpu, 3)
		if af ~= AF_INET and af ~= AF_INET6 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EAFNOSUPPORT)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		if (srcLo == 0 and srcHi == 0) or (dstLo == 0 and dstHi == 0) then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local raw = readGuestBytes(cpu, srcLo, if af == AF_INET then 4 else 16)
		local text = formatIp(af, raw)
		if #text + 1 > size then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOSPC)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local dst = bit32.band(dstLo, 0xFFFFFFFF)
		writeGuestBytes(cpu, dst, text, #text)
		AArch64Cpu.storeU8(cpu, dst + #text, 0)
		AArch64Cpu.setX(cpu, 0, dst, 0)
	end)

	-- 3. `socket` (`0x02C4AFA0`)
	regSym("socket", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local domain = AArch64Cpu.getW(cpu, 0)
		local rawType = AArch64Cpu.getW(cpu, 1)
		local proto = AArch64Cpu.getW(cpu, 2)
		if domain ~= AF_INET and domain ~= AF_INET6 then
			failErrno(cpu, ErrnoDefs.EAFNOSUPPORT)
			return
		end
		local sockType = bit32.band(rawType, SOCK_TYPE_MASK)
		if sockType ~= SOCK_STREAM and sockType ~= SOCK_DGRAM then
			failErrno(cpu, ErrnoDefs.EPROTOTYPE)
			return
		end
		if proto ~= 0 then
			if (sockType == SOCK_STREAM and proto ~= IPPROTO_TCP) or (sockType == SOCK_DGRAM and proto ~= IPPROTO_UDP) then
				failErrno(cpu, ErrnoDefs.EPROTONOSUPPORT)
				return
			end
		else
			proto = if sockType == SOCK_STREAM then IPPROTO_TCP else IPPROTO_UDP
		end
		local fd = Vfs.allocExternalFd(vfs)
		if fd == nil then
			failErrno(cpu, ErrnoDefs.EMFILE)
			return
		end
		local s: SocketRecord = {
			fd = fd,
			family = domain,
			sockType = sockType,
			protocol = proto,
			nonBlock = bit32.band(rawType, SOCK_NONBLOCK) ~= 0,
			cloExec = bit32.band(rawType, SOCK_CLOEXEC) ~= 0,
			bound = false,
			boundAddrBytes = if domain == AF_INET6 then ZERO_IPV6 else ZERO_IPV4,
			boundPort = 0,
			listening = false,
			backlog = 0,
			connected = false,
			peerFd = -1,
			peerAddrBytes = if domain == AF_INET6 then ZERO_IPV6 else ZERO_IPV4,
			peerPort = 0,
			shutRd = false,
			shutWr = false,
			peerShutWr = false,
			soReuseAddr = 0,
			soReusePort = 0,
			soBroadcast = 0,
			soKeepAlive = 0,
			soSndBuf = 65536,
			soRcvBuf = 65536,
			soError = 0,
			tcpNoDelay = 0,
			ipv6Only = 0,
			rcvTimeoSec = 0,
			rcvTimeoUsec = 0,
			sndTimeoSec = 0,
			sndTimeoUsec = 0,
			recvBuf = "",
			acceptQueue = {},
			dgramQueue = {},
		}
		net.sockets[fd] = s
		pushRec(net, RobloxNetworkAdapter.OP_SOCKET_OPEN, fd, domain, sockType, fd, 0, "", "")
		AArch64Cpu.setW(cpu, 0, fd)
	end)

	-- 4. `setsockopt` (`0x02C4AFD0`)
	regSym("setsockopt", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local level = AArch64Cpu.getW(cpu, 1)
		local optname = AArch64Cpu.getW(cpu, 2)
		local valLo, valHi = AArch64Cpu.getX(cpu, 3)
		local optlen = AArch64Cpu.getW(cpu, 4)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		if valLo == 0 and valHi == 0 then
			failErrno(cpu, ErrnoDefs.EFAULT)
			return
		end
		local va = bit32.band(valLo, 0xFFFFFFFF)
		if level == SOL_SOCKET then
			if optname == SO_RCVTIMEO or optname == SO_SNDTIMEO then
				if optlen < 16 then
					failErrno(cpu, ErrnoDefs.EINVAL)
					return
				end
				local secLo, _ = AArch64Cpu.loadU64(cpu, va)
				local usecLo, _ = AArch64Cpu.loadU64(cpu, va + 8)
				if optname == SO_RCVTIMEO then
					s.rcvTimeoSec = secLo
					s.rcvTimeoUsec = usecLo
				else
					s.sndTimeoSec = secLo
					s.sndTimeoUsec = usecLo
				end
			else
				if optlen < 4 then
					failErrno(cpu, ErrnoDefs.EINVAL)
					return
				end
				local v = AArch64Cpu.loadU32(cpu, va)
				if optname == SO_REUSEADDR then
					s.soReuseAddr = if v ~= 0 then 1 else 0
				elseif optname == SO_REUSEPORT then
					s.soReusePort = if v ~= 0 then 1 else 0
				elseif optname == SO_BROADCAST then
					s.soBroadcast = if v ~= 0 then 1 else 0
				elseif optname == SO_KEEPALIVE then
					s.soKeepAlive = if v ~= 0 then 1 else 0
				elseif optname == SO_SNDBUF then
					s.soSndBuf = v
				elseif optname == SO_RCVBUF then
					s.soRcvBuf = v
				else
					failErrno(cpu, ErrnoDefs.ENOPROTOOPT)
					return
				end
			end
		elseif level == IPPROTO_TCP and optname == TCP_NODELAY then
			if optlen < 4 then
				failErrno(cpu, ErrnoDefs.EINVAL)
				return
			end
			s.tcpNoDelay = if AArch64Cpu.loadU32(cpu, va) ~= 0 then 1 else 0
		elseif level == IPPROTO_IPV6 and optname == IPV6_V6ONLY then
			if optlen < 4 then
				failErrno(cpu, ErrnoDefs.EINVAL)
				return
			end
			s.ipv6Only = if AArch64Cpu.loadU32(cpu, va) ~= 0 then 1 else 0
		else
			failErrno(cpu, ErrnoDefs.ENOPROTOOPT)
			return
		end
		pushRec(net, RobloxNetworkAdapter.OP_SOCKOPT, fd, level, optname, 0, 0, "", "")
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 5. `getsockopt` (`0x02C4B000`)
	regSym("getsockopt", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local level = AArch64Cpu.getW(cpu, 1)
		local optname = AArch64Cpu.getW(cpu, 2)
		local valLo, valHi = AArch64Cpu.getX(cpu, 3)
		local lenPtrLo, lenPtrHi = AArch64Cpu.getX(cpu, 4)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		if (valLo == 0 and valHi == 0) or (lenPtrLo == 0 and lenPtrHi == 0) then
			failErrno(cpu, ErrnoDefs.EFAULT)
			return
		end
		local va = bit32.band(valLo, 0xFFFFFFFF)
		local lva = bit32.band(lenPtrLo, 0xFFFFFFFF)
		local cap = AArch64Cpu.loadU32(cpu, lva)
		if level == SOL_SOCKET and (optname == SO_RCVTIMEO or optname == SO_SNDTIMEO) then
			if cap < 16 then
				failErrno(cpu, ErrnoDefs.EINVAL)
				return
			end
			if optname == SO_RCVTIMEO then
				AArch64Cpu.storeU64(cpu, va, s.rcvTimeoSec, 0)
				AArch64Cpu.storeU64(cpu, va + 8, s.rcvTimeoUsec, 0)
			else
				AArch64Cpu.storeU64(cpu, va, s.sndTimeoSec, 0)
				AArch64Cpu.storeU64(cpu, va + 8, s.sndTimeoUsec, 0)
			end
			AArch64Cpu.storeU32(cpu, lva, 16)
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		if cap < 4 then
			failErrno(cpu, ErrnoDefs.EINVAL)
			return
		end
		local outVal = 0
		if level == SOL_SOCKET then
			if optname == SO_REUSEADDR then
				outVal = s.soReuseAddr
			elseif optname == SO_TYPE then
				outVal = s.sockType
			elseif optname == SO_ERROR then
				outVal = s.soError
				s.soError = 0
			elseif optname == SO_BROADCAST then
				outVal = s.soBroadcast
			elseif optname == SO_SNDBUF then
				outVal = s.soSndBuf
			elseif optname == SO_RCVBUF then
				outVal = s.soRcvBuf
			elseif optname == SO_KEEPALIVE then
				outVal = s.soKeepAlive
			elseif optname == SO_REUSEPORT then
				outVal = s.soReusePort
			else
				failErrno(cpu, ErrnoDefs.ENOPROTOOPT)
				return
			end
		elseif level == IPPROTO_TCP and optname == TCP_NODELAY then
			outVal = s.tcpNoDelay
		elseif level == IPPROTO_IPV6 and optname == IPV6_V6ONLY then
			outVal = s.ipv6Only
		else
			failErrno(cpu, ErrnoDefs.ENOPROTOOPT)
			return
		end
		AArch64Cpu.storeU32(cpu, va, outVal)
		AArch64Cpu.storeU32(cpu, lva, 4)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 6. `bind` (`0x02C4B060`)
	regSym("bind", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local saLo, saHi = AArch64Cpu.getX(cpu, 1)
		local saLen = AArch64Cpu.getW(cpu, 2)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		if s.bound then
			failErrno(cpu, ErrnoDefs.EINVAL)
			return
		end
		local fam, port, ipBytes, err = readSockaddr(cpu, saLo, saHi, saLen)
		if fam == nil or port == nil or ipBytes == nil then
			failErrno(cpu, err)
			return
		end
		if fam ~= s.family then
			failErrno(cpu, ErrnoDefs.EAFNOSUPPORT)
			return
		end
		local bindPort = if port == 0 then allocEphemeralPort(net) else port
		for otherFd, other in pairs(net.sockets) do
			if
				otherFd ~= fd
				and other.bound
				and other.family == fam
				and other.sockType == s.sockType
				and other.boundPort == bindPort
				and other.boundAddrBytes == ipBytes
				and s.soReuseAddr == 0
			then
				failErrno(cpu, ErrnoDefs.EADDRINUSE)
				return
			end
		end
		s.bound = true
		s.boundPort = bindPort
		s.boundAddrBytes = ipBytes
		pushRec(net, RobloxNetworkAdapter.OP_BIND, fd, fam, bindPort, 0, 0, formatIp(fam, ipBytes), "")
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 7. `listen` (`0x02C4B070`)
	regSym("listen", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local backlog = AArch64Cpu.getW(cpu, 1)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		if s.sockType ~= SOCK_STREAM then
			failErrno(cpu, ErrnoDefs.ENOTSUP)
			return
		end
		local sb = if backlog >= 0x80000000 then 1 else backlog
		if sb < 1 then
			sb = 1
		elseif sb > 128 then
			sb = 128
		end
		s.listening = true
		s.backlog = sb
		pushRec(net, RobloxNetworkAdapter.OP_LISTEN, fd, s.family, s.boundPort, 0, 0, formatIp(s.family, s.boundAddrBytes), "")
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 8. `connect` (`0x02C4AFC0`)
	regSym("connect", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local saLo, saHi = AArch64Cpu.getX(cpu, 1)
		local saLen = AArch64Cpu.getW(cpu, 2)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		local fam, port, ipBytes, err = readSockaddr(cpu, saLo, saHi, saLen)
		if fam == nil or port == nil or ipBytes == nil then
			failErrno(cpu, err)
			return
		end
		if fam ~= s.family then
			failErrno(cpu, ErrnoDefs.EAFNOSUPPORT)
			return
		end
		if s.connected and s.sockType == SOCK_STREAM then
			failErrno(cpu, ErrnoDefs.EISCONN)
			return
		end
		local peerText = formatIp(fam, ipBytes)
		local target = findBoundSocket(net, fam, s.sockType, ipBytes, port, s.sockType == SOCK_STREAM)
		if target == nil then
			-- Scenario B fail-closed offline contract: ZERO fabricated external peers!
			net.offlineConnectRejects += 1
			s.soError = ErrnoDefs.ENETUNREACH
			failErrno(cpu, ErrnoDefs.ENETUNREACH)
			pushRec(net, RobloxNetworkAdapter.OP_CONNECT, fd, fam, port, -1, ErrnoDefs.ENETUNREACH, peerText, "")
			return
		end
		if not s.bound then
			s.bound = true
			s.boundPort = allocEphemeralPort(net)
			s.boundAddrBytes = if fam == AF_INET6 then LOOPBACK_IPV6 else LOOPBACK_IPV4
		end
		if s.sockType == SOCK_STREAM then
			if #target.acceptQueue >= target.backlog then
				failErrno(cpu, ErrnoDefs.ECONNREFUSED)
				pushRec(net, RobloxNetworkAdapter.OP_CONNECT, fd, fam, port, -1, ErrnoDefs.ECONNREFUSED, peerText, "")
				return
			end
			s.connected = true
			s.peerAddrBytes = ipBytes
			s.peerPort = port
			s.peerFd = -1 -- Linked when server calls `accept`
			target.acceptQueue[#target.acceptQueue + 1] = fd
		else
			s.connected = true
			s.peerAddrBytes = ipBytes
			s.peerPort = port
			s.peerFd = target.fd
		end
		pushRec(net, RobloxNetworkAdapter.OP_CONNECT, fd, fam, port, 0, 0, peerText, "")
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 9. `accept` (`0x02C4B080`)
	regSym("accept", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local addrLo, addrHi = AArch64Cpu.getX(cpu, 1)
		local lenPtrLo, lenPtrHi = AArch64Cpu.getX(cpu, 2)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		if not s.listening then
			failErrno(cpu, ErrnoDefs.EINVAL)
			return
		end
		if #s.acceptQueue == 0 then
			failErrno(cpu, ErrnoDefs.EAGAIN)
			return
		end
		local clientFd = table.remove(s.acceptQueue, 1) :: number
		local client = net.sockets[clientFd]
		if client == nil then
			failErrno(cpu, ErrnoDefs.ECONNABORTED)
			return
		end
		local newFd = Vfs.allocExternalFd(vfs)
		if newFd == nil then
			failErrno(cpu, ErrnoDefs.EMFILE)
			return
		end
		local srvSock: SocketRecord = {
			fd = newFd,
			family = s.family,
			sockType = SOCK_STREAM,
			protocol = s.protocol,
			nonBlock = false,
			cloExec = false,
			bound = true,
			boundAddrBytes = s.boundAddrBytes,
			boundPort = s.boundPort,
			listening = false,
			backlog = 0,
			connected = true,
			peerFd = clientFd,
			peerAddrBytes = client.boundAddrBytes,
			peerPort = client.boundPort,
			shutRd = false,
			shutWr = false,
			peerShutWr = client.shutWr,
			soReuseAddr = s.soReuseAddr,
			soReusePort = 0,
			soBroadcast = 0,
			soKeepAlive = 0,
			soSndBuf = s.soSndBuf,
			soRcvBuf = s.soRcvBuf,
			soError = 0,
			tcpNoDelay = s.tcpNoDelay,
			ipv6Only = s.ipv6Only,
			rcvTimeoSec = 0,
			rcvTimeoUsec = 0,
			sndTimeoSec = 0,
			sndTimeoUsec = 0,
			recvBuf = "",
			acceptQueue = {},
			dgramQueue = {},
		}
		net.sockets[newFd] = srvSock
		client.peerFd = newFd
		writeSockaddrOut(cpu, addrLo, addrHi, lenPtrLo, lenPtrHi, srvSock.family, srvSock.peerPort, srvSock.peerAddrBytes)
		pushRec(
			net,
			RobloxNetworkAdapter.OP_ACCEPT,
			newFd,
			srvSock.family,
			srvSock.peerPort,
			newFd,
			0,
			formatIp(srvSock.family, srvSock.peerAddrBytes),
			""
		)
		AArch64Cpu.setW(cpu, 0, newFd)
	end)

	-- 10. `getsockname` (`0x02C4D160`)
	regSym("getsockname", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local outLo, outHi = AArch64Cpu.getX(cpu, 1)
		local lenPtrLo, lenPtrHi = AArch64Cpu.getX(cpu, 2)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		if (outLo == 0 and outHi == 0) or (lenPtrLo == 0 and lenPtrHi == 0) then
			failErrno(cpu, ErrnoDefs.EFAULT)
			return
		end
		writeSockaddrOut(cpu, outLo, outHi, lenPtrLo, lenPtrHi, s.family, s.boundPort, s.boundAddrBytes)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 11. `shutdown` (`0x02C4D2E0`)
	regSym("shutdown", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local how = AArch64Cpu.getW(cpu, 1)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		if how ~= SHUT_RD and how ~= SHUT_WR and how ~= SHUT_RDWR then
			failErrno(cpu, ErrnoDefs.EINVAL)
			return
		end
		if how == SHUT_RD or how == SHUT_RDWR then
			s.shutRd = true
		end
		if how == SHUT_WR or how == SHUT_RDWR then
			s.shutWr = true
			if s.peerFd >= 0 then
				local peer = net.sockets[s.peerFd]
				if peer ~= nil then
					peer.peerShutWr = true
				end
			end
		end
		pushRec(net, RobloxNetworkAdapter.OP_SHUTDOWN, fd, s.family, how, 0, 0, "", "")
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 12. `send` (`0x02C4B0F0`)
	regSym("send", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
		local lenLo, lenHi = AArch64Cpu.getX(cpu, 2)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		local req = if lenHi > 0 then 0xFFFFFFFF else lenLo
		if req > 0 and bufLo == 0 and bufHi == 0 then
			failErrno(cpu, ErrnoDefs.EFAULT)
			return
		end
		local data = readGuestBytes(cpu, bufLo, req)
		sendPayload(cpu, s, data, nil, nil, nil)
	end)

	-- 13. `recv` (`0x02C4B0A0`)
	regSym("recv", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
		local lenLo, lenHi = AArch64Cpu.getX(cpu, 2)
		local flags = AArch64Cpu.getW(cpu, 3)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		local req = if lenHi > 0 then 0xFFFFFFFF else lenLo
		if req > 0 and bufLo == 0 and bufHi == 0 then
			failErrno(cpu, ErrnoDefs.EFAULT)
			return
		end
		local chunk, _, _, _, _ = recvPayload(cpu, s, req, flags)
		if chunk == nil then
			return
		end
		writeGuestBytes(cpu, bufLo, chunk, req)
		setRetS64(cpu, #chunk)
	end)

	-- 14. `sendto` (`0x02C4D100`)
	regSym("sendto", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
		local lenLo, lenHi = AArch64Cpu.getX(cpu, 2)
		local destLo, destHi = AArch64Cpu.getX(cpu, 4)
		local destLen = AArch64Cpu.getW(cpu, 5)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		local req = if lenHi > 0 then 0xFFFFFFFF else lenLo
		if req > 0 and bufLo == 0 and bufHi == 0 then
			failErrno(cpu, ErrnoDefs.EFAULT)
			return
		end
		local data = readGuestBytes(cpu, bufLo, req)
		if destLo == 0 and destHi == 0 then
			sendPayload(cpu, s, data, nil, nil, nil)
			return
		end
		local fam, port, ipBytes, err = readSockaddr(cpu, destLo, destHi, destLen)
		if fam == nil or port == nil or ipBytes == nil then
			failErrno(cpu, err)
			return
		end
		sendPayload(cpu, s, data, fam, port, ipBytes)
	end)

	-- 15. `recvfrom` (`0x02C4D2D0`)
	regSym("recvfrom", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
		local lenLo, lenHi = AArch64Cpu.getX(cpu, 2)
		local flags = AArch64Cpu.getW(cpu, 3)
		local srcLo, srcHi = AArch64Cpu.getX(cpu, 4)
		local srcLenPtrLo, srcLenPtrHi = AArch64Cpu.getX(cpu, 5)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		local req = if lenHi > 0 then 0xFFFFFFFF else lenLo
		if req > 0 and bufLo == 0 and bufHi == 0 then
			failErrno(cpu, ErrnoDefs.EFAULT)
			return
		end
		local chunk, sfam, sport, sip, _ = recvPayload(cpu, s, req, flags)
		if chunk == nil then
			return
		end
		writeGuestBytes(cpu, bufLo, chunk, req)
		writeSockaddrOut(cpu, srcLo, srcHi, srcLenPtrLo, srcLenPtrHi, sfam, sport, sip)
		setRetS64(cpu, #chunk)
	end)

	-- 16. `sendmsg` (`0x02C4D2A0`) — exact LP64 Bionic `struct msghdr` (56 B)
	regSym("sendmsg", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local msgLo, msgHi = AArch64Cpu.getX(cpu, 1)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		if msgLo == 0 and msgHi == 0 then
			failErrno(cpu, ErrnoDefs.EFAULT)
			return
		end
		local mva = bit32.band(msgLo, 0xFFFFFFFF)
		local nameLo, nameHi = AArch64Cpu.loadU64(cpu, mva + 0)
		local nameLen = AArch64Cpu.loadU32(cpu, mva + 8)
		local iovLo, iovHi = AArch64Cpu.loadU64(cpu, mva + 16)
		local iovLenLo, _ = AArch64Cpu.loadU64(cpu, mva + 24)
		local parts: { string } = {}
		if iovLenLo > 0 then
			if iovLo == 0 and iovHi == 0 then
				failErrno(cpu, ErrnoDefs.EFAULT)
				return
			end
			local baseIov = bit32.band(iovLo, 0xFFFFFFFF)
			for i = 0, iovLenLo - 1 do
				local bLo, _ = AArch64Cpu.loadU64(cpu, baseIov + i * 16)
				local lLo, _ = AArch64Cpu.loadU64(cpu, baseIov + i * 16 + 8)
				if lLo > 0 then
					parts[#parts + 1] = readGuestBytes(cpu, bLo, lLo)
				end
			end
		end
		local payload = table.concat(parts)
		if (nameLo ~= 0 or nameHi ~= 0) and nameLen > 0 then
			local fam, port, ipBytes, err = readSockaddr(cpu, nameLo, nameHi, nameLen)
			if fam == nil or port == nil or ipBytes == nil then
				failErrno(cpu, err)
				return
			end
			sendPayload(cpu, s, payload, fam, port, ipBytes)
		else
			sendPayload(cpu, s, payload, nil, nil, nil)
		end
	end)

	-- 17. `recvmsg` (`0x02C4D360`) — exact LP64 Bionic `struct msghdr` (56 B)
	regSym("recvmsg", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local msgLo, msgHi = AArch64Cpu.getX(cpu, 1)
		local flags = AArch64Cpu.getW(cpu, 2)
		local s = lookupSock(cpu, net, vfs, fd)
		if s == nil then
			return
		end
		if msgLo == 0 and msgHi == 0 then
			failErrno(cpu, ErrnoDefs.EFAULT)
			return
		end
		local mva = bit32.band(msgLo, 0xFFFFFFFF)
		local nameLo, nameHi = AArch64Cpu.loadU64(cpu, mva + 0)
		local nameLen = AArch64Cpu.loadU32(cpu, mva + 8)
		local iovLo, iovHi = AArch64Cpu.loadU64(cpu, mva + 16)
		local iovLenLo, _ = AArch64Cpu.loadU64(cpu, mva + 24)
		local totalCap = 0
		local baseIov = bit32.band(iovLo, 0xFFFFFFFF)
		if iovLenLo > 0 then
			if iovLo == 0 and iovHi == 0 then
				failErrno(cpu, ErrnoDefs.EFAULT)
				return
			end
			for i = 0, iovLenLo - 1 do
				local lLo, _ = AArch64Cpu.loadU64(cpu, baseIov + i * 16 + 8)
				totalCap += lLo
			end
		end
		local chunk, sfam, sport, sip, truncated = recvPayload(cpu, s, totalCap, flags)
		if chunk == nil then
			return
		end
		local off = 1
		local rem = #chunk
		for i = 0, iovLenLo - 1 do
			if rem <= 0 then
				break
			end
			local bLo, _ = AArch64Cpu.loadU64(cpu, baseIov + i * 16)
			local lLo, _ = AArch64Cpu.loadU64(cpu, baseIov + i * 16 + 8)
			local take = if rem < lLo then rem else lLo
			if take > 0 then
				writeGuestBytes(cpu, bLo, string.sub(chunk, off, off + take - 1), take)
				off += take
				rem -= take
			end
		end
		if (nameLo ~= 0 or nameHi ~= 0) and nameLen > 0 then
			local rawSa = buildSockaddrBytes(sfam, sport, sip)
			writeGuestBytes(cpu, nameLo, rawSa, nameLen)
			AArch64Cpu.storeU32(cpu, mva + 8, #rawSa)
		end
		AArch64Cpu.storeU64(cpu, mva + 40, 0, 0) -- msg_controllen = 0
		AArch64Cpu.storeU32(cpu, mva + 48, if truncated then MSG_TRUNC else 0)
		setRetS64(cpu, #chunk)
	end)

	-- 18. `poll` (`0x02C4AFF0`)
	regSym("poll", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fdsLo, fdsHi = AArch64Cpu.getX(cpu, 0)
		local nfdsLo, _ = AArch64Cpu.getX(cpu, 1)
		if nfdsLo > 0 and fdsLo == 0 and fdsHi == 0 then
			failErrno(cpu, ErrnoDefs.EFAULT)
			return
		end
		local base = bit32.band(fdsLo, 0xFFFFFFFF)
		local ready = 0
		for i = 0, nfdsLo - 1 do
			local pva = base + i * 8
			local rawFd = AArch64Cpu.loadU32(cpu, pva)
			local sfd = if rawFd >= 0x80000000 then rawFd - 4294967296 else rawFd
			local events = AArch64Cpu.loadU16(cpu, pva + 4)
			local revents = 0
			if sfd >= 0 then
				local exists, canR, hup = isFdReadable(net, vfs, sfd)
				if not exists then
					revents = POLLNVAL
				else
					if bit32.band(events, POLLIN) ~= 0 and canR then
						revents = bit32.bor(revents, POLLIN)
					end
					if bit32.band(events, POLLOUT) ~= 0 then
						local _, canW = isFdWritable(net, vfs, sfd)
						if canW then
							revents = bit32.bor(revents, POLLOUT)
						end
					end
					if hup then
						revents = bit32.bor(revents, POLLHUP)
					end
				end
			end
			AArch64Cpu.storeU16(cpu, pva + 6, revents)
			if revents ~= 0 then
				ready += 1
			end
		end
		pushRec(net, RobloxNetworkAdapter.OP_POLL_SELECT, nfdsLo, 0, 0, ready, 0, "poll", "")
		AArch64Cpu.setW(cpu, 0, ready)
	end)

	-- 19. `select` (`0x02C4D4A0`)
	regSym("select", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local rawNfds = AArch64Cpu.getW(cpu, 0)
		local nfds = if rawNfds >= 0x80000000 then rawNfds - 4294967296 else rawNfds
		if nfds < 0 or nfds > 1024 then
			failErrno(cpu, ErrnoDefs.EINVAL)
			return
		end
		local rLo, rHi = AArch64Cpu.getX(cpu, 1)
		local wLo, wHi = AArch64Cpu.getX(cpu, 2)
		local eLo, eHi = AArch64Cpu.getX(cpu, 3)
		local hasR = (rLo ~= 0 or rHi ~= 0)
		local hasW = (wLo ~= 0 or wHi ~= 0)
		local hasE = (eLo ~= 0 or eHi ~= 0)
		local rBase = bit32.band(rLo, 0xFFFFFFFF)
		local wBase = bit32.band(wLo, 0xFFFFFFFF)
		local eBase = bit32.band(eLo, 0xFFFFFFFF)

		-- Validate all referenced FDs first (EBADF if any set bit is closed)
		for fd = 0, nfds - 1 do
			local bIdx = bit32.rshift(fd, 3)
			local mask = bit32.lshift(1, bit32.band(fd, 7))
			local inR = hasR and bit32.band(AArch64Cpu.loadU8(cpu, rBase + bIdx), mask) ~= 0
			local inW = hasW and bit32.band(AArch64Cpu.loadU8(cpu, wBase + bIdx), mask) ~= 0
			local inE = hasE and bit32.band(AArch64Cpu.loadU8(cpu, eBase + bIdx), mask) ~= 0
			if inR or inW or inE then
				local exists, _, _ = isFdReadable(net, vfs, fd)
				if not exists then
					failErrno(cpu, ErrnoDefs.EBADF)
					return
				end
			end
		end

		local totalReady = 0
		for fd = 0, nfds - 1 do
			local bIdx = bit32.rshift(fd, 3)
			local mask = bit32.lshift(1, bit32.band(fd, 7))
			if hasR then
				local byteVal = AArch64Cpu.loadU8(cpu, rBase + bIdx)
				if bit32.band(byteVal, mask) ~= 0 then
					local _, canR, _ = isFdReadable(net, vfs, fd)
					if canR then
						totalReady += 1
					else
						AArch64Cpu.storeU8(cpu, rBase + bIdx, bit32.band(byteVal, bit32.bnot(mask)))
					end
				end
			end
			if hasW then
				local byteVal = AArch64Cpu.loadU8(cpu, wBase + bIdx)
				if bit32.band(byteVal, mask) ~= 0 then
					local _, canW = isFdWritable(net, vfs, fd)
					if canW then
						totalReady += 1
					else
						AArch64Cpu.storeU8(cpu, wBase + bIdx, bit32.band(byteVal, bit32.bnot(mask)))
					end
				end
			end
			if hasE then
				local byteVal = AArch64Cpu.loadU8(cpu, eBase + bIdx)
				if bit32.band(byteVal, mask) ~= 0 then
					AArch64Cpu.storeU8(cpu, eBase + bIdx, bit32.band(byteVal, bit32.bnot(mask)))
				end
			end
		end
		pushRec(net, RobloxNetworkAdapter.OP_POLL_SELECT, nfds, 0, 1, totalReady, 0, "select", "")
		AArch64Cpu.setW(cpu, 0, totalReady)
	end)

	-- 20. `__FD_SET_chk` (`0x02C4D270`)
	regSym("__FD_SET_chk", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local setLo, setHi = AArch64Cpu.getX(cpu, 1)
		local szLo, szHi = AArch64Cpu.getX(cpu, 2)
		checkFdSetBounds(fd, setLo, setHi, szLo, szHi)
		local va = bit32.band(setLo, 0xFFFFFFFF) + bit32.rshift(fd, 3)
		local cur = AArch64Cpu.loadU8(cpu, va)
		AArch64Cpu.storeU8(cpu, va, bit32.bor(cur, bit32.lshift(1, bit32.band(fd, 7))))
	end)

	-- 21. `__FD_ISSET_chk` (`0x02C4D400`)
	regSym("__FD_ISSET_chk", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local fd = AArch64Cpu.getW(cpu, 0)
		local setLo, setHi = AArch64Cpu.getX(cpu, 1)
		local szLo, szHi = AArch64Cpu.getX(cpu, 2)
		checkFdSetBounds(fd, setLo, setHi, szLo, szHi)
		local va = bit32.band(setLo, 0xFFFFFFFF) + bit32.rshift(fd, 3)
		local cur = AArch64Cpu.loadU8(cpu, va)
		local isSet = bit32.band(cur, bit32.lshift(1, bit32.band(fd, 7))) ~= 0
		AArch64Cpu.setW(cpu, 0, if isSet then 1 else 0)
	end)

	-- 22. `getaddrinfo` (`0x02C4D0E0`) — exact 48 B LP64 Bionic `struct addrinfo`
	regSym("getaddrinfo", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local nodeLo, nodeHi = AArch64Cpu.getX(cpu, 0)
		local servLo, servHi = AArch64Cpu.getX(cpu, 1)
		local hintsLo, hintsHi = AArch64Cpu.getX(cpu, 2)
		local resLo, resHi = AArch64Cpu.getX(cpu, 3)
		if resLo == 0 and resHi == 0 then
			AArch64Cpu.setW(cpu, 0, EAI_FAIL)
			return
		end
		local resVa = bit32.band(resLo, 0xFFFFFFFF)
		AArch64Cpu.storeU64(cpu, resVa, 0, 0)

		local node = ErrnoDefs.readGuestCStr(cpu, nodeLo, nodeHi, 512)
		local serv = ErrnoDefs.readGuestCStr(cpu, servLo, servHi, 64)
		if node == nil and serv == nil then
			AArch64Cpu.setW(cpu, 0, EAI_NONAME)
			return
		end
		local hFlags = 0
		local hFamily = AF_UNSPEC
		local hSockType = 0
		local hProto = 0
		if hintsLo ~= 0 or hintsHi ~= 0 then
			local hva = bit32.band(hintsLo, 0xFFFFFFFF)
			hFlags = AArch64Cpu.loadU32(cpu, hva + 0)
			hFamily = AArch64Cpu.loadU32(cpu, hva + 4)
			hSockType = AArch64Cpu.loadU32(cpu, hva + 8)
			hProto = AArch64Cpu.loadU32(cpu, hva + 12)
		end
		if hFamily ~= AF_UNSPEC and hFamily ~= AF_INET and hFamily ~= AF_INET6 then
			AArch64Cpu.setW(cpu, 0, EAI_FAMILY)
			return
		end
		if hSockType ~= 0 and hSockType ~= SOCK_STREAM and hSockType ~= SOCK_DGRAM then
			AArch64Cpu.setW(cpu, 0, EAI_SOCKTYPE)
			return
		end
		local port = parseNumericPort(serv)
		if port == nil then
			AArch64Cpu.setW(cpu, 0, EAI_SERVICE)
			return
		end

		local resolvedFam = 0
		local resolvedIp: string? = nil
		if node == nil then
			local passive = bit32.band(hFlags, AI_PASSIVE) ~= 0
			if hFamily == AF_INET6 then
				resolvedFam = AF_INET6
				resolvedIp = if passive then ZERO_IPV6 else LOOPBACK_IPV6
			else
				resolvedFam = AF_INET
				resolvedIp = if passive then ZERO_IPV4 else LOOPBACK_IPV4
			end
		else
			local v4 = parseIpv4(node)
			if v4 ~= nil and (hFamily == AF_UNSPEC or hFamily == AF_INET) then
				resolvedFam = AF_INET
				resolvedIp = v4
			else
				local v6 = parseIpv6(node)
				if v6 ~= nil and (hFamily == AF_UNSPEC or hFamily == AF_INET6) then
					resolvedFam = AF_INET6
					resolvedIp = v6
				end
			end
		end

		if resolvedIp == nil then
			local eai = if bit32.band(hFlags, AI_NUMERICHOST) ~= 0 then EAI_NONAME else EAI_AGAIN
			net.dnsOfflineRejects += 1
			pushRec(net, RobloxNetworkAdapter.OP_DNS_QUERY, -1, hFamily, port, eai, eai, node or "", "")
			AArch64Cpu.setW(cpu, 0, eai)
			return
		end

		-- Allocate deterministic 128 B slot from `0x7F103000..0x7F103FFF`
		local slotIdx = -1
		for s = 0, ErrnoDefs.L6_ADDRINFO_POOL_SLOTS - 1 do
			if not net.addrinfoSlotsUsed[s] then
				slotIdx = s
				break
			end
		end
		if slotIdx < 0 then
			AArch64Cpu.setW(cpu, 0, EAI_MEMORY)
			return
		end
		net.addrinfoSlotsUsed[slotIdx] = true
		local slotVa = ErrnoDefs.L6_ADDRINFO_POOL_BASE + slotIdx * ErrnoDefs.L6_ADDRINFO_SLOT_STRIDE
		local saVa = slotVa + 48
		local saBytes = buildSockaddrBytes(resolvedFam, port, resolvedIp)
		local outSockType = if hSockType ~= 0 then hSockType else SOCK_STREAM
		local outProto = if hProto ~= 0 then hProto elseif outSockType == SOCK_DGRAM then IPPROTO_UDP else IPPROTO_TCP

		-- Exact LP64 Bionic `struct addrinfo` (48 B):
		-- +0x00 ai_flags, +0x04 ai_family, +0x08 ai_socktype, +0x0C ai_protocol,
		-- +0x10 ai_addrlen (+4B pad), +0x18 ai_canonname, +0x20 ai_addr, +0x28 ai_next
		AArch64Cpu.storeU32(cpu, slotVa + 0, hFlags)
		AArch64Cpu.storeU32(cpu, slotVa + 4, resolvedFam)
		AArch64Cpu.storeU32(cpu, slotVa + 8, outSockType)
		AArch64Cpu.storeU32(cpu, slotVa + 12, outProto)
		AArch64Cpu.storeU32(cpu, slotVa + 16, #saBytes)
		AArch64Cpu.storeU32(cpu, slotVa + 20, 0)
		AArch64Cpu.storeU64(cpu, slotVa + 24, 0, 0) -- ai_canonname = NULL
		AArch64Cpu.storeU64(cpu, slotVa + 32, saVa, 0) -- ai_addr = saVa
		AArch64Cpu.storeU64(cpu, slotVa + 40, 0, 0) -- ai_next = NULL
		writeGuestBytes(cpu, saVa, saBytes, #saBytes)
		AArch64Cpu.storeU64(cpu, resVa, slotVa, 0)

		pushRec(net, RobloxNetworkAdapter.OP_DNS_QUERY, -1, resolvedFam, port, 0, 0, formatIp(resolvedFam, resolvedIp), "")
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 23. `freeaddrinfo` (`0x02C4D300`)
	regSym("freeaddrinfo", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local curLo, curHi = AArch64Cpu.getX(cpu, 0)
		local steps = 0
		while (curLo ~= 0 or curHi ~= 0) and steps < ErrnoDefs.L6_ADDRINFO_POOL_SLOTS do
			local va = bit32.band(curLo, 0xFFFFFFFF)
			local nextLo, nextHi = AArch64Cpu.loadU64(cpu, va + 40)
			local base = ErrnoDefs.L6_ADDRINFO_POOL_BASE
			local span = ErrnoDefs.L6_ADDRINFO_POOL_SLOTS * ErrnoDefs.L6_ADDRINFO_SLOT_STRIDE
			if va >= base and va < base + span and (va - base) % ErrnoDefs.L6_ADDRINFO_SLOT_STRIDE == 0 then
				local idx = math.floor((va - base) / ErrnoDefs.L6_ADDRINFO_SLOT_STRIDE)
				net.addrinfoSlotsUsed[idx] = nil
				AArch64Cpu.storeU64(cpu, va + 32, 0, 0)
				AArch64Cpu.storeU64(cpu, va + 40, 0, 0)
			end
			curLo = nextLo
			curHi = nextHi
			steps += 1
		end
	end)

	-- 24. `gai_strerror` (`0x02C4D240`)
	regSym("gai_strerror", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local ecode = AArch64Cpu.getW(cpu, 0)
		AArch64Cpu.setX(cpu, 0, ErrnoDefs.getGaiStrerrorVa(ecode), 0)
	end)

	-- 25. `getnameinfo` (`0x02C4D390`)
	regSym("getnameinfo", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local saLo, saHi = AArch64Cpu.getX(cpu, 0)
		local saLen = AArch64Cpu.getW(cpu, 1)
		local hostLo, hostHi = AArch64Cpu.getX(cpu, 2)
		local hostLen = AArch64Cpu.getW(cpu, 3)
		local servLo, servHi = AArch64Cpu.getX(cpu, 4)
		local servLen = AArch64Cpu.getW(cpu, 5)
		local flags = AArch64Cpu.getW(cpu, 6)
		local fam, port, ipBytes, err = readSockaddr(cpu, saLo, saHi, saLen)
		if fam == nil or port == nil or ipBytes == nil then
			AArch64Cpu.setW(cpu, 0, if err == ErrnoDefs.EAFNOSUPPORT then EAI_FAMILY else EAI_FAIL)
			return
		end
		if (hostLo ~= 0 or hostHi ~= 0) and hostLen > 0 then
			if bit32.band(flags, NI_NUMERICHOST) == 0 then
				-- Reverse DNS lookup requires network -> fail closed offline with EAI_AGAIN (2)
				net.dnsOfflineRejects += 1
				pushRec(net, RobloxNetworkAdapter.OP_DNS_QUERY, -1, fam, port, EAI_AGAIN, EAI_AGAIN, formatIp(fam, ipBytes), "getnameinfo")
				AArch64Cpu.setW(cpu, 0, EAI_AGAIN)
				return
			end
			local hTxt = formatIp(fam, ipBytes)
			if #hTxt + 1 > hostLen then
				AArch64Cpu.setW(cpu, 0, EAI_OVERFLOW)
				return
			end
			local dst = bit32.band(hostLo, 0xFFFFFFFF)
			writeGuestBytes(cpu, dst, hTxt, #hTxt)
			AArch64Cpu.storeU8(cpu, dst + #hTxt, 0)
		end
		if (servLo ~= 0 or servHi ~= 0) and servLen > 0 then
			local sTxt = tostring(port)
			if #sTxt + 1 > servLen then
				AArch64Cpu.setW(cpu, 0, EAI_OVERFLOW)
				return
			end
			local dst = bit32.band(servLo, 0xFFFFFFFF)
			writeGuestBytes(cpu, dst, sTxt, #sTxt)
			AArch64Cpu.storeU8(cpu, dst + #sTxt, 0)
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 26. `gethostbyname` (`0x02C4D210`) — fail-closed offline NULL
	regSym("gethostbyname", function(cpu: CpuState)
		net.totalSocketCalls += 1
		local nameLo, nameHi = AArch64Cpu.getX(cpu, 0)
		local host = ErrnoDefs.readGuestCStr(cpu, nameLo, nameHi, 256) or ""
		net.dnsOfflineRejects += 1
		pushRec(net, RobloxNetworkAdapter.OP_DNS_QUERY, -1, AF_INET, 0, -1, EAI_AGAIN, host, "gethostbyname")
		AArch64Cpu.setX(cpu, 0, 0, 0)
	end)

	-- Unified FD wrappers for `close`, `fcntl`, `read`, `write` (strictly active when `enableLayer6 == true`)
	local prevClose = symHandlers["close"]
	regSym("close", function(cpu: CpuState)
		local fd = AArch64Cpu.getW(cpu, 0)
		local s = net.sockets[fd]
		if s ~= nil then
			if s.peerFd >= 0 then
				local peer = net.sockets[s.peerFd]
				if peer ~= nil then
					peer.peerShutWr = true
					if peer.peerFd == fd then
						peer.peerFd = -1
					end
				end
			end
			net.sockets[fd] = nil
			Vfs.freeExternalFd(vfs, fd)
			pushRec(net, RobloxNetworkAdapter.OP_CLOSE, fd, s.family, s.boundPort, 0, 0, "", "")
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		if prevClose ~= nil then
			callCounts["close"] = (callCounts["close"] or 1) - 1
			prevClose(cpu)
		end
	end)

	local prevFcntl = symHandlers["fcntl"]
	regSym("fcntl", function(cpu: CpuState)
		local fd = AArch64Cpu.getW(cpu, 0)
		local s = net.sockets[fd]
		if s ~= nil then
			local cmd = AArch64Cpu.getW(cpu, 1)
			local arg = AArch64Cpu.getW(cpu, 2)
			if cmd == F_GETFD then
				AArch64Cpu.setW(cpu, 0, if s.cloExec then FD_CLOEXEC else 0)
			elseif cmd == F_SETFD then
				s.cloExec = bit32.band(arg, FD_CLOEXEC) ~= 0
				AArch64Cpu.setW(cpu, 0, 0)
			elseif cmd == F_GETFL then
				AArch64Cpu.setW(cpu, 0, bit32.bor(O_RDWR, if s.nonBlock then O_NONBLOCK else 0))
			elseif cmd == F_SETFL then
				s.nonBlock = bit32.band(arg, O_NONBLOCK) ~= 0
				AArch64Cpu.setW(cpu, 0, 0)
			else
				failErrno(cpu, ErrnoDefs.EINVAL)
			end
			return
		end
		if prevFcntl ~= nil then
			callCounts["fcntl"] = (callCounts["fcntl"] or 1) - 1
			prevFcntl(cpu)
		end
	end)

	local prevRead = symHandlers["read"]
	regSym("read", function(cpu: CpuState)
		local fd = AArch64Cpu.getW(cpu, 0)
		local s = net.sockets[fd]
		if s ~= nil then
			local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
			local lenLo, lenHi = AArch64Cpu.getX(cpu, 2)
			local req = if lenHi > 0 then 0xFFFFFFFF else lenLo
			if req > 0 and bufLo == 0 and bufHi == 0 then
				failErrno(cpu, ErrnoDefs.EFAULT)
				return
			end
			local chunk, _, _, _, _ = recvPayload(cpu, s, req, 0)
			if chunk == nil then
				return
			end
			writeGuestBytes(cpu, bufLo, chunk, req)
			setRetS64(cpu, #chunk)
			return
		end
		if prevRead ~= nil then
			callCounts["read"] = (callCounts["read"] or 1) - 1
			prevRead(cpu)
		end
	end)

	local prevWrite = symHandlers["write"]
	regSym("write", function(cpu: CpuState)
		local fd = AArch64Cpu.getW(cpu, 0)
		local s = net.sockets[fd]
		if s ~= nil then
			local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
			local lenLo, lenHi = AArch64Cpu.getX(cpu, 2)
			local req = if lenHi > 0 then 0xFFFFFFFF else lenLo
			if req > 0 and bufLo == 0 and bufHi == 0 then
				failErrno(cpu, ErrnoDefs.EFAULT)
				return
			end
			local data = readGuestBytes(cpu, bufLo, req)
			sendPayload(cpu, s, data, nil, nil, nil)
			return
		end
		if prevWrite ~= nil then
			callCounts["write"] = (callCounts["write"] or 1) - 1
			prevWrite(cpu)
		end
	end)
end

return PosixNet
