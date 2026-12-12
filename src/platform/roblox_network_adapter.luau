--!strict
--!native
--!optimize 2

--[[
	src/platform/roblox_network_adapter.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Headless-safe pure-Luau `"SKYNET01"` command-stream parser and Roblox transport bridge.
	ZERO direct Roblox globals (`game`, `HttpService`, `RemoteEvent`, `task`, etc.); all
	live Studio transport callbacks are injected via typed `NetworkTransportSink`.

	Scenario B Policy Lock:
	  - Empty streams or fail-closed offline-only streams (`offlineFlag == 1` or failed/offline
	    records with `result < 0`) MUST emit `0` outbound `requestAsync` and `0` `fireServer` calls.
	  - ZERO fabricated Sky live-server responses.
]]

export type NetStreamRecord = {
	op: number,
	fd: number,
	family: number,
	port: number,
	result: number,
	errCode: number,
	peerText: string,
	payload: string,
}

export type ParsedNetStream = {
	version: number,
	offlineFailClosed: boolean,
	recordCount: number,
	records: { NetStreamRecord },
}

export type NetworkTransportSink = {
	requestAsync: ((url: string, method: string, body: string) -> (boolean, number, string))?,
	fireServer: ((channel: string, peer: string, port: number, payload: string) -> ())?,
}

export type AdapterApplySummary = {
	recordCount: number,
	offlineFailClosed: boolean,
	offlineRejectedCount: number,
	dnsRejectedCount: number,
	httpRequestsEmitted: number,
	remoteEventsEmitted: number,
	bytesDispatched: number,
	digestFnv1a: number,
}

local RobloxNetworkAdapter = {}

RobloxNetworkAdapter.MAGIC = "SKYNET01"
RobloxNetworkAdapter.VERSION = 1

-- Canonical `"SKYNET01"` record opcodes (1:1 with `src/platform/posix_net.luau` & `tools/platform_layer6_twin.py`)
RobloxNetworkAdapter.OP_SOCKET_OPEN = 1
RobloxNetworkAdapter.OP_SOCKOPT = 2
RobloxNetworkAdapter.OP_BIND = 3
RobloxNetworkAdapter.OP_LISTEN = 4
RobloxNetworkAdapter.OP_CONNECT = 5
RobloxNetworkAdapter.OP_ACCEPT = 6
RobloxNetworkAdapter.OP_SEND = 7
RobloxNetworkAdapter.OP_RECV = 8
RobloxNetworkAdapter.OP_POLL_SELECT = 9
RobloxNetworkAdapter.OP_SHUTDOWN = 10
RobloxNetworkAdapter.OP_CLOSE = 11
RobloxNetworkAdapter.OP_DNS_QUERY = 12

local function isFiniteNum(v: number): boolean
	return v == v and v ~= math.huge and v ~= -math.huge
end

local function fnv1aByte(h: number, b: number): number
	local x = bit32.bxor(h, bit32.band(b, 0xFF))
	local lo = bit32.band(x, 0xFFFF)
	local hi = bit32.rshift(x, 16)
	local prodLo = lo * 0x0193 + bit32.band(lo * 0x0100, 0xFFFF) * 65536
	local prodHi = bit32.band(hi * 0x0193, 0xFFFF) * 65536
	return bit32.band(prodLo + prodHi, 0xFFFFFFFF)
end

local function fnv1aU32(h: number, v: number): number
	local u = bit32.band(v, 0xFFFFFFFF)
	h = fnv1aByte(h, u)
	h = fnv1aByte(h, bit32.rshift(u, 8))
	h = fnv1aByte(h, bit32.rshift(u, 16))
	return fnv1aByte(h, bit32.rshift(u, 24))
end

local function fnv1aStr(h: number, s: string): number
	for i = 1, #s do
		h = fnv1aByte(h, string.byte(s, i))
	end
	return h
end

function RobloxNetworkAdapter.parseStream(buf: buffer): ParsedNetStream
	local totalLen = buffer.len(buf)
	if totalLen < 20 then
		error(string.format("FAIL_CLOSED_SKYNET_TRUNCATED_HEADER: len=%d", totalLen))
	end
	local magic = buffer.readstring(buf, 0, 8)
	if magic ~= RobloxNetworkAdapter.MAGIC then
		error("FAIL_CLOSED_SKYNET_BAD_MAGIC: " .. magic)
	end
	local version = buffer.readu32(buf, 8)
	if version ~= RobloxNetworkAdapter.VERSION then
		error(string.format("FAIL_CLOSED_SKYNET_BAD_VERSION: %d", version))
	end
	local offlineFlag = buffer.readu32(buf, 12)
	if offlineFlag ~= 0 and offlineFlag ~= 1 then
		error(string.format("FAIL_CLOSED_SKYNET_BAD_OFFLINE_FLAG: %d", offlineFlag))
	end
	local recCount = buffer.readu32(buf, 16)
	local pos = 20
	local records: { NetStreamRecord } = {}
	for i = 1, recCount do
		if pos + 20 > totalLen then
			error(string.format("FAIL_CLOSED_SKYNET_TRUNCATED_RECORD: idx=%d pos=%d len=%d", i, pos, totalLen))
		end
		local op = buffer.readu8(buf, pos)
		local family = buffer.readu8(buf, pos + 1)
		local port = buffer.readu16(buf, pos + 2)
		local fd = buffer.readi32(buf, pos + 4)
		local result = buffer.readi32(buf, pos + 8)
		local errCode = buffer.readu32(buf, pos + 12)
		local peerLen = buffer.readu16(buf, pos + 16)
		local payLen = buffer.readu16(buf, pos + 18)
		pos += 20
		if pos + peerLen + payLen > totalLen then
			error(string.format("FAIL_CLOSED_SKYNET_TRUNCATED_PAYLOAD: idx=%d", i))
		end
		local peerText = if peerLen > 0 then buffer.readstring(buf, pos, peerLen) else ""
		pos += peerLen
		local payload = if payLen > 0 then buffer.readstring(buf, pos, payLen) else ""
		pos += payLen
		if
			not isFiniteNum(op)
			or not isFiniteNum(family)
			or not isFiniteNum(port)
			or not isFiniteNum(fd)
			or not isFiniteNum(result)
			or not isFiniteNum(errCode)
		then
			error("FAIL_CLOSED_SKYNET_NONFINITE_FIELD")
		end
		records[i] = {
			op = op,
			fd = fd,
			family = family,
			port = port,
			result = result,
			errCode = errCode,
			peerText = peerText,
			payload = payload,
		}
	end
	if pos ~= totalLen then
		error(string.format("FAIL_CLOSED_SKYNET_TRAILING_BYTES: pos=%d len=%d", pos, totalLen))
	end
	return {
		version = version,
		offlineFailClosed = offlineFlag == 1,
		recordCount = recCount,
		records = records,
	}
end

function RobloxNetworkAdapter.applyStream(
	buf: buffer,
	sink: NetworkTransportSink?,
	allowOutboundWhenOnline: boolean?
): AdapterApplySummary
	local parsed = RobloxNetworkAdapter.parseStream(buf)
	local allowOutbound = (allowOutboundWhenOnline == true) and (not parsed.offlineFailClosed)
	local offlineRej = 0
	local dnsRej = 0
	local httpEmitted = 0
	local remoteEmitted = 0
	local bytesDispatched = 0
	local digest = 0x811C9DC5

	for i = 1, parsed.recordCount do
		local r = parsed.records[i]
		digest = fnv1aU32(digest, r.op)
		digest = fnv1aU32(digest, r.fd)
		digest = fnv1aU32(digest, r.family * 65536 + r.port)
		digest = fnv1aU32(digest, r.result)
		digest = fnv1aU32(digest, r.errCode)
		digest = fnv1aStr(digest, r.peerText)
		digest = fnv1aStr(digest, r.payload)

		if (r.op == RobloxNetworkAdapter.OP_CONNECT or r.op == RobloxNetworkAdapter.OP_SEND) and r.result < 0 then
			offlineRej += 1
		elseif r.op == RobloxNetworkAdapter.OP_DNS_QUERY and r.result ~= 0 then
			dnsRej += 1
		elseif r.op == RobloxNetworkAdapter.OP_SEND and r.result > 0 and #r.payload > 0 then
			-- Scenario B guarantee: NEVER emit outbound HTTP/Remote calls while offlineFailClosed == true
			if allowOutbound and sink ~= nil then
				if sink.fireServer ~= nil then
					sink.fireServer("SKYNET_SEND", r.peerText, r.port, r.payload)
					remoteEmitted += 1
					bytesDispatched += #r.payload
				elseif sink.requestAsync ~= nil then
					local url = string.format("https://%s:%d/skynet", r.peerText, r.port)
					sink.requestAsync(url, "POST", r.payload)
					httpEmitted += 1
					bytesDispatched += #r.payload
				end
			end
		end
	end

	return {
		recordCount = parsed.recordCount,
		offlineFailClosed = parsed.offlineFailClosed,
		offlineRejectedCount = offlineRej,
		dnsRejectedCount = dnsRej,
		httpRequestsEmitted = httpEmitted,
		remoteEventsEmitted = remoteEmitted,
		bytesDispatched = bytesDispatched,
		digestFnv1a = digest,
	}
end

return RobloxNetworkAdapter
