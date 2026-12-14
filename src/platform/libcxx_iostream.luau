--!strict
--!native
--!optimize 2

--[[
	src/platform/libcxx_iostream.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Domain-11 Android NDK `libc++` Layer-2 core:
	  - Exact Itanium/LLVM ARM64 `__shared_count` / `__shared_weak_count` control-block refcounting
	    (`+0x00 vptr`, `+0x08 __shared_owners_` signed i64 [0-based], `+0x10 __shared_weak_owners_`
	    signed i64 [0-based], virtual `__on_zero_shared` @ `vtable[+0x10]` & `__on_zero_shared_weak`
	    @ `vtable[+0x20]`).
	  - Memory-backed `ios_base` / `basic_ios` / `basic_streambuf` / `basic_stringbuf::str()`
	    (exact 24-byte Android `libc++` SSO/long `basic_string<char>` via `X8` `sret`),
	    `basic_ostream` (`sentry`, `put`, `write`, `flush`, all 11 `operator<<` overloads using
	    `vm/fmt_parse` exact deterministic IEEE-754 decimal formatting — ZERO host `string.format` float),
	    `basic_istream` (`sentry`, `rsERi`, `rsERf`, `seekg`), and `"C"` `locale` core.
	  - Exception-throwing (`__throw_system_error`, `rethrow_exception`, `exception_ptr`) and
	    hardware-entropy (`random_device`) symbols remain honestly fail-closed.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local Float754 = require("../vm/float754")
local FmtParse = require("../vm/fmt_parse")
local Int64 = require("../vm/int64")
local ErrnoDefs = require("./errno_defs")

type CpuState = AArch64Cpu.CpuState

export type StreamBufRecord = {
	chunks: { string },
	readPos: number,
	rdstate: number, -- 0=goodbit, 1=badbit, 2=eofbit, 4=failbit
	destroyed: boolean,
}

export type LibcxxIoState = {
	streamBufs: { [number]: StreamBufRecord },
	iosToBuf: { [number]: number },
	sharedZeroCalls: number,
	weakZeroCalls: number,
	ostreamOps: number,
	istreamOps: number,
	enablePostL6Tail: boolean,
	enableS61LibcxxStream: boolean,
}

local SENTINEL_RET = 0x7FFF0000
local TWO32 = 4294967296

local LibcxxIostream = {}

function LibcxxIostream.new(enablePostL6Tail: boolean?, enableS61LibcxxStream: boolean?): LibcxxIoState
	return {
		streamBufs = {},
		iosToBuf = {},
		sharedZeroCalls = 0,
		weakZeroCalls = 0,
		ostreamOps = 0,
		istreamOps = 0,
		enablePostL6Tail = enablePostL6Tail == true,
		enableS61LibcxxStream = enableS61LibcxxStream == true,
	}
end

function LibcxxIostream.initGuestCells(cpu: CpuState)
	-- "C\0" locale string @ 0x7FFD0910
	AArch64Cpu.storeU8(cpu, ErrnoDefs.CXX_C_LOCALE_STR_VA, string.byte("C"))
	AArch64Cpu.storeU8(cpu, ErrnoDefs.CXX_C_LOCALE_STR_VA + 1, 0)
	-- Minimal `ctype<char>` facet sentinel @ 0x7FFD0920
	AArch64Cpu.storeU64(cpu, ErrnoDefs.CXX_CTYPE_FACET_VA, 0, 0)
	-- Fail-closed `stdout` / `stderr` global FILE* pointers for .got `0x02DEF4C0` / `0x02DEF4C8`
	AArch64Cpu.storeU64(cpu, ErrnoDefs.STDIO_STDOUT_PTR_VA, ErrnoDefs.STDIO_STDOUT_SENTINEL, 0)
	AArch64Cpu.storeU64(cpu, ErrnoDefs.STDIO_STDERR_PTR_VA, ErrnoDefs.STDIO_STDERR_SENTINEL, 0)
end

local function getOrCreateBuf(st: LibcxxIoState, keyVa: number): StreamBufRecord
	local mapped = st.iosToBuf[keyVa]
	local bufKey = if mapped ~= nil then mapped else keyVa
	local rec = st.streamBufs[bufKey]
	if rec == nil then
		rec = {
			chunks = {},
			readPos = 0,
			rdstate = 0,
			destroyed = false,
		}
		st.streamBufs[bufKey] = rec
	end
	return rec
end

function LibcxxIostream.getStreamText(st: LibcxxIoState, streamOrBufVa: number): string
	local k = bit32.band(streamOrBufVa, 0xFFFFFFFF)
	local mapped = st.iosToBuf[k]
	local bufKey = if mapped ~= nil then mapped else k
	local rec = st.streamBufs[bufKey]
	if rec == nil then
		return ""
	end
	return table.concat(rec.chunks)
end

function LibcxxIostream.setStreamText(st: LibcxxIoState, streamOrBufVa: number, text: string)
	local k = bit32.band(streamOrBufVa, 0xFFFFFFFF)
	local rec = getOrCreateBuf(st, k)
	rec.chunks = if #text > 0 then { text } else {}
	rec.readPos = 0
	rec.rdstate = 0
end

-- Exact unsigned 64-bit decimal formatter (zero float precision loss!)
local function formatU64Dec(lo: number, hi: number): string
	local aLo = bit32.band(lo, 0xFFFFFFFF)
	local aHi = bit32.band(hi, 0xFFFFFFFF)
	if aHi == 0 then
		return string.format("%u", aLo)
	end
	local digits: { string } = {}
	while aHi ~= 0 or aLo ~= 0 do
		local qHi = math.floor(aHi / 10)
		local rHi = aHi - qHi * 10
		local comb = rHi * TWO32 + aLo
		local qLo = math.floor(comb / 10)
		local rem = comb - qLo * 10
		table.insert(digits, string.char(48 + rem))
		aHi = qHi
		aLo = qLo
	end
	local n = #digits
	local rev: { string } = table.create(n)
	for i = 1, n do
		rev[i] = digits[n - i + 1]
	end
	return table.concat(rev)
end

local function formatS64Dec(lo: number, hi: number): string
	if bit32.band(hi, 0x80000000) ~= 0 then
		local nLo, nHi = Int64.neg64(lo, hi)
		return "-" .. formatU64Dec(nLo, nHi)
	end
	return formatU64Dec(lo, hi)
end

local function formatS32Dec(w: number): string
	local u = bit32.band(w, 0xFFFFFFFF)
	if u >= 0x80000000 then
		return "-" .. string.format("%u", TWO32 - u)
	end
	return string.format("%u", u)
end

local function formatS16Dec(w: number): string
	local u = bit32.band(w, 0xFFFF)
	if u >= 0x8000 then
		return "-" .. string.format("%u", 65536 - u)
	end
	return string.format("%u", u)
end

local function formatHexPtr(lo: number, hi: number): string
	local aLo = bit32.band(lo, 0xFFFFFFFF)
	local aHi = bit32.band(hi, 0xFFFFFFFF)
	if aLo == 0 and aHi == 0 then
		return "0x0"
	end
	if aHi == 0 then
		return string.format("0x%x", aLo)
	end
	return string.format("0x%x%08x", aHi, aLo)
end

-- Exact IEEE-754 double -> decimal `%g` (prec=6, matches C++ default ostream precision=6)
local function formatF64G6(lo: number, hi: number): string
	local signPref, body, _isSpec = FmtParse.formatF64Bits(lo, hi, "g", 6, false, false, false)
	return signPref .. body
end

-- Exact 24-byte Android `libc++` little-endian `std::string` writer into `dstVa` (SSO <= 22 bytes, else heap)
local function writeLibcxxString24(cpu: CpuState, dstVa: number, text: string)
	local dst = bit32.band(dstVa, 0xFFFFFFFF)
	local n = #text
	for i = 0, 20, 4 do
		AArch64Cpu.storeU32(cpu, dst + i, 0)
	end
	if n <= 22 then
		-- Short string layout: byte[0] = (len << 1), bytes[1..n] = chars, byte[n+1] = 0
		AArch64Cpu.storeU8(cpu, dst, bit32.lshift(n, 1))
		for i = 1, n do
			AArch64Cpu.storeU8(cpu, dst + i, string.byte(text, i))
		end
		AArch64Cpu.storeU8(cpu, dst + n + 1, 0)
	else
		-- Long string layout: [0..7] = cap|1 (odd LSB), [8..15] = size, [16..23] = data ptr
		local cap = ((n + 16) // 16) * 16
		local ptr = AArch64Cpu.heapAlloc(cpu, cap, 16, true)
		if ptr == 0 then
			error("FAIL_CLOSED_LIBCXX_STRINGBUF_OOM")
		end
		for i = 1, n do
			AArch64Cpu.storeU8(cpu, ptr + i - 1, string.byte(text, i))
		end
		AArch64Cpu.storeU8(cpu, ptr + n, 0)
		AArch64Cpu.storeU64(cpu, dst + 0, bit32.bor(cap, 1), 0)
		AArch64Cpu.storeU64(cpu, dst + 8, n, 0)
		AArch64Cpu.storeU64(cpu, dst + 16, ptr, 0)
	end
end

-- Exact LLVM `libc++` `__shared_weak_count::__release_weak()` (and helper for `__release_shared()`)
local function releaseWeakInternal(st: LibcxxIoState, cpu: CpuState, ctrlVa: number)
	local a = bit32.band(ctrlVa, 0xFFFFFFFF)
	if a == 0 then
		return
	end
	local wLo, wHi = AArch64Cpu.loadU64(cpu, a + 16)
	-- Signed decrement by 1: if old value was 0 (now -1), invoke `__on_zero_shared_weak()` @ vtable[+0x20]
	local newLo, newHi = Int64.sub64(wLo, wHi, 1, 0)
	AArch64Cpu.storeU64(cpu, a + 16, newLo, newHi)
	if wLo == 0 and wHi == 0 then
		st.weakZeroCalls += 1
		local vtLo, vtHi = AArch64Cpu.loadU64(cpu, a + 0)
		if vtLo ~= 0 or vtHi ~= 0 then
			local fnLo, fnHi = AArch64Cpu.loadU64(cpu, bit32.band(vtLo, 0xFFFFFFFF) + 0x20)
			if fnLo ~= 0 or fnHi ~= 0 then
				local savedLrLo, savedLrHi = AArch64Cpu.getX(cpu, 30)
				AArch64Cpu.setX(cpu, 0, a, 0)
				AArch64Cpu.callIndirect(cpu, fnLo, fnHi, SENTINEL_RET, 0)
				AArch64Cpu.setX(cpu, 30, savedLrLo, savedLrHi)
			end
		end
	end
end

function LibcxxIostream.releaseShared(st: LibcxxIoState, cpu: CpuState, ctrlVa: number)
	local a = bit32.band(ctrlVa, 0xFFFFFFFF)
	if a == 0 then
		return
	end
	local sLo, sHi = AArch64Cpu.loadU64(cpu, a + 8)
	local newLo, newHi = Int64.sub64(sLo, sHi, 1, 0)
	AArch64Cpu.storeU64(cpu, a + 8, newLo, newHi)
	if sLo == 0 and sHi == 0 then
		st.sharedZeroCalls += 1
		local vtLo, vtHi = AArch64Cpu.loadU64(cpu, a + 0)
		if vtLo ~= 0 or vtHi ~= 0 then
			local fnLo, fnHi = AArch64Cpu.loadU64(cpu, bit32.band(vtLo, 0xFFFFFFFF) + 0x10)
			if fnLo ~= 0 or fnHi ~= 0 then
				local savedLrLo, savedLrHi = AArch64Cpu.getX(cpu, 30)
				AArch64Cpu.setX(cpu, 0, a, 0)
				AArch64Cpu.callIndirect(cpu, fnLo, fnHi, SENTINEL_RET, 0)
				AArch64Cpu.setX(cpu, 30, savedLrLo, savedLrHi)
			end
		end
		releaseWeakInternal(st, cpu, a)
	end
end

local function isAsciiSpace(b: number): boolean
	return b == 32 or b == 9 or b == 10 or b == 11 or b == 12 or b == 13
end

function LibcxxIostream.registerLayer2Handlers(
	st: LibcxxIoState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	-- 1. Shared-pointer control blocks
	regSym("_ZNSt6__ndk114__shared_countD2Ev", function(_cpu: CpuState)
		-- Base destructor: control-block memory owned by derived class
	end)
	regSym("_ZNSt6__ndk119__shared_weak_countD2Ev", function(_cpu: CpuState)
		-- Base destructor: control-block memory owned by derived class
	end)
	regSym("_ZNSt6__ndk119__shared_weak_count14__release_weakEv", function(cpu: CpuState)
		local ctrlLo, _ = AArch64Cpu.getX(cpu, 0)
		releaseWeakInternal(st, cpu, ctrlLo)
	end)

	-- 2. ios_base / basic_ios / basic_streambuf / basic_stringbuf
	regSym("_ZNSt6__ndk18ios_base4initEPv", function(cpu: CpuState)
		local iosLo, _ = AArch64Cpu.getX(cpu, 0)
		local sbLo, _ = AArch64Cpu.getX(cpu, 1)
		local iosA = bit32.band(iosLo, 0xFFFFFFFF)
		local sbA = bit32.band(sbLo, 0xFFFFFFFF)
		local bufKey = if sbA ~= 0 then sbA else iosA
		st.iosToBuf[iosA] = bufKey
		local rec = getOrCreateBuf(st, bufKey)
		rec.rdstate = if sbA == 0 then 1 else 0
		if st.enablePostL6Tail then
			-- Full LLVM libc++ ios_base::init fields (strictly gated behind enablePostL6Tail so L1..L6 memory stays byte-identical)
			AArch64Cpu.storeU32(cpu, iosA + 0x08, 0x1002) -- dec | skipws
			AArch64Cpu.storeU64(cpu, iosA + 0x10, 6, 0) -- precision = 6
			AArch64Cpu.storeU64(cpu, iosA + 0x18, 0, 0) -- width = 0
			AArch64Cpu.storeU32(cpu, iosA + 0x24, 0) -- exceptions = 0
			AArch64Cpu.storeU64(cpu, iosA + 0x88, 0, 0) -- __tie_ = nullptr
			AArch64Cpu.storeU32(cpu, iosA + 0x90, 0xFFFFFFFF) -- __fill_ = EOF (-1)
		end
		AArch64Cpu.storeU32(cpu, iosA + 0x20, rec.rdstate)
		AArch64Cpu.storeU64(cpu, iosA + 0x28, sbA, 0)
	end)

	regSym("_ZNSt6__ndk18ios_base5clearEj", function(cpu: CpuState)
		local iosLo, _ = AArch64Cpu.getX(cpu, 0)
		local state = AArch64Cpu.getW(cpu, 1)
		local iosA = bit32.band(iosLo, 0xFFFFFFFF)
		local rec = getOrCreateBuf(st, iosA)
		rec.rdstate = bit32.band(state, 0x7)
		AArch64Cpu.storeU32(cpu, iosA + 0x20, rec.rdstate)
	end)

	regSym("_ZNKSt6__ndk18ios_base6getlocEv", function(cpu: CpuState)
		-- Returns `std::locale` object by value via `X8` (8-byte struct storing locale ptr)
		local sretLo, sretHi = AArch64Cpu.getX(cpu, 8)
		if sretLo ~= 0 or sretHi ~= 0 then
			AArch64Cpu.storeU64(cpu, bit32.band(sretLo, 0xFFFFFFFF), ErrnoDefs.CXX_C_LOCALE_STR_VA, 0)
		end
		AArch64Cpu.setX(cpu, 0, ErrnoDefs.CXX_C_LOCALE_STR_VA, 0)
	end)

	regSym("_ZNSt6__ndk19basic_iosIcNS_11char_traitsIcEEED2Ev", function(cpu: CpuState)
		local iosLo, _ = AArch64Cpu.getX(cpu, 0)
		st.iosToBuf[bit32.band(iosLo, 0xFFFFFFFF)] = nil
	end)

	regSym("_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEEC2Ev", function(cpu: CpuState)
		local sbLo, _ = AArch64Cpu.getX(cpu, 0)
		local sbA = bit32.band(sbLo, 0xFFFFFFFF)
		st.streamBufs[sbA] = { chunks = {}, readPos = 0, rdstate = 0, destroyed = false }
		for i = 0, 56, 8 do
			AArch64Cpu.storeU64(cpu, sbA + i, 0, 0)
		end
	end)

	regSym("_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEED2Ev", function(cpu: CpuState)
		local sbLo, _ = AArch64Cpu.getX(cpu, 0)
		local rec = st.streamBufs[bit32.band(sbLo, 0xFFFFFFFF)]
		if rec ~= nil then
			rec.destroyed = true
		end
	end)

	regSym("_ZNKSt6__ndk115basic_stringbufIcNS_11char_traitsIcEENS_9allocatorIcEEE3strEv", function(cpu: CpuState)
		local sbLo, _ = AArch64Cpu.getX(cpu, 0)
		local sretLo, sretHi = AArch64Cpu.getX(cpu, 8)
		local txt = LibcxxIostream.getStreamText(st, sbLo)
		if sretLo ~= 0 or sretHi ~= 0 then
			writeLibcxxString24(cpu, sretLo, txt)
		end
	end)

	-- 3. "C" locale core
	regSym("_ZNSt6__ndk16localeC1ERKS0_", function(cpu: CpuState)
		local dstLo, _ = AArch64Cpu.getX(cpu, 0)
		local srcLo, _ = AArch64Cpu.getX(cpu, 1)
		local vLo, vHi = AArch64Cpu.loadU64(cpu, bit32.band(srcLo, 0xFFFFFFFF))
		AArch64Cpu.storeU64(cpu, bit32.band(dstLo, 0xFFFFFFFF), vLo, vHi)
	end)

	regSym("_ZNSt6__ndk16localeD1Ev", function(_cpu: CpuState)
		-- Static "C" locale singleton; nothing to free
	end)

	regSym("_ZNKSt6__ndk16locale9use_facetERNS0_2idE", function(cpu: CpuState)
		AArch64Cpu.setX(cpu, 0, ErrnoDefs.CXX_CTYPE_FACET_VA, 0)
	end)

	regSym("_ZNKSt6__ndk16locale9has_facetERNS0_2idE", function(cpu: CpuState)
		AArch64Cpu.setW(cpu, 0, 1)
	end)

	regSym("setlocale", function(cpu: CpuState)
		local locLo, locHi = AArch64Cpu.getX(cpu, 1)
		local loc = ErrnoDefs.readGuestCStr(cpu, locLo, locHi, 128)
		if loc == nil or loc == "" or loc == "C" or loc == "POSIX" then
			AArch64Cpu.setX(cpu, 0, ErrnoDefs.CXX_C_LOCALE_STR_VA, 0)
		else
			AArch64Cpu.setX(cpu, 0, 0, 0)
		end
	end)

	-- 4. basic_ostream (`sentry`, `put`, `write`, `flush`, `D2Ev`, `operator<<`)
	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEED2Ev", function(_cpu: CpuState) end)
	regSym("_ZNSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED2Ev", function(_cpu: CpuState) end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE6sentryC1ERS3_", function(cpu: CpuState)
		local sentryLo, _ = AArch64Cpu.getX(cpu, 0)
		local osLo, _ = AArch64Cpu.getX(cpu, 1)
		local sA = bit32.band(sentryLo, 0xFFFFFFFF)
		local osA = bit32.band(osLo, 0xFFFFFFFF)
		local rec = getOrCreateBuf(st, osA)
		local ok = if rec.rdstate == 0 then 1 else 0
		AArch64Cpu.storeU8(cpu, sA, ok)
		AArch64Cpu.storeU64(cpu, sA + 8, osA, 0)
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE6sentryD1Ev", function(_cpu: CpuState) end)

	local function appendOstream(cpu: CpuState, text: string)
		st.ostreamOps += 1
		local osLo, osHi = AArch64Cpu.getX(cpu, 0)
		local osA = bit32.band(osLo, 0xFFFFFFFF)
		local rec = getOrCreateBuf(st, osA)
		if rec.rdstate == 0 and #text > 0 then
			table.insert(rec.chunks, text)
			if st.enablePostL6Tail then
				-- Mirror formatted bytes into guest basic_streambuf [pptr..epptr) (resolving Itanium virtual-base basic_ios if needed)
				local sbA = st.iosToBuf[osA]
				if sbA == nil then
					local vptrLo, vptrHi = AArch64Cpu.loadU64(cpu, osA)
					if vptrHi == 0 and vptrLo >= 0x00400000 and vptrLo < 0x03800000 then
						local vboLo, vboHi = AArch64Cpu.loadU64(cpu, vptrLo - 0x18)
						if vboHi == 0 and vboLo <= 0x2000 then
							sbA = st.iosToBuf[bit32.band(osA + vboLo, 0xFFFFFFFF)]
						end
					end
				end
				if sbA ~= nil then
					local pptrLo, pptrHi = AArch64Cpu.loadU64(cpu, sbA + 0x30)
					local epptrLo, epptrHi = AArch64Cpu.loadU64(cpu, sbA + 0x38)
					if pptrHi == 0 and epptrHi == 0 and pptrLo ~= 0 and epptrLo > pptrLo then
						local avail = epptrLo - pptrLo
						local w = if #text < avail then #text else avail
						for i = 1, w do
							AArch64Cpu.storeU8(cpu, pptrLo + i - 1, string.byte(text, i))
						end
						AArch64Cpu.storeU64(cpu, sbA + 0x30, pptrLo + w, 0)
					end
				end
			end
		end
		AArch64Cpu.setX(cpu, 0, osLo, osHi)
	end

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE3putEc", function(cpu: CpuState)
		local ch = bit32.band(AArch64Cpu.getW(cpu, 1), 0xFF)
		appendOstream(cpu, string.char(ch))
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE5writeEPKcl", function(cpu: CpuState)
		local ptrLo, ptrHi = AArch64Cpu.getX(cpu, 1)
		local lenLo, lenHi = AArch64Cpu.getX(cpu, 2)
		if (ptrLo == 0 and ptrHi == 0) or bit32.band(lenHi, 0x80000000) ~= 0 then
			local osLo, osHi = AArch64Cpu.getX(cpu, 0)
			AArch64Cpu.setX(cpu, 0, osLo, osHi)
			return
		end
		local n = if lenHi > 0 then 65536 else math.min(lenLo, 65536)
		local src = bit32.band(ptrLo, 0xFFFFFFFF)
		local chars: { string } = table.create(n)
		for i = 0, n - 1 do
			chars[i + 1] = string.char(AArch64Cpu.loadU8(cpu, src + i))
		end
		appendOstream(cpu, table.concat(chars))
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE5flushEv", function(cpu: CpuState)
		st.ostreamOps += 1
		local osLo, osHi = AArch64Cpu.getX(cpu, 0)
		AArch64Cpu.setX(cpu, 0, osLo, osHi)
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEb", function(cpu: CpuState)
		local v = bit32.band(AArch64Cpu.getW(cpu, 1), 0xFF)
		appendOstream(cpu, if v ~= 0 then "1" else "0")
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEs", function(cpu: CpuState)
		appendOstream(cpu, formatS16Dec(AArch64Cpu.getW(cpu, 1)))
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEt", function(cpu: CpuState)
		appendOstream(cpu, string.format("%u", bit32.band(AArch64Cpu.getW(cpu, 1), 0xFFFF)))
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEi", function(cpu: CpuState)
		appendOstream(cpu, formatS32Dec(AArch64Cpu.getW(cpu, 1)))
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEj", function(cpu: CpuState)
		appendOstream(cpu, string.format("%u", bit32.band(AArch64Cpu.getW(cpu, 1), 0xFFFFFFFF)))
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEl", function(cpu: CpuState)
		local vLo, vHi = AArch64Cpu.getX(cpu, 1)
		appendOstream(cpu, formatS64Dec(vLo, vHi))
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEm", function(cpu: CpuState)
		local vLo, vHi = AArch64Cpu.getX(cpu, 1)
		appendOstream(cpu, formatU64Dec(vLo, vHi))
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEf", function(cpu: CpuState)
		local f32Bits = AArch64Cpu.getS(cpu, 0)
		local dLo, dHi = Float754.fcvtF32ToF64Bits(f32Bits)
		appendOstream(cpu, formatF64G6(dLo, dHi))
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEd", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getD(cpu, 0)
		appendOstream(cpu, formatF64G6(dLo, dHi))
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEPKv", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 1)
		appendOstream(cpu, formatHexPtr(pLo, pHi))
	end)

	regSym("_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEPNS_15basic_streambufIcS2_EE", function(cpu: CpuState)
		local sbLo, _ = AArch64Cpu.getX(cpu, 1)
		local srcText = LibcxxIostream.getStreamText(st, sbLo)
		appendOstream(cpu, srcText)
	end)

	-- 5. basic_istream (`D2Ev`, `sentry`, `operator>> int/float`, `seekg`)
	regSym("_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEED2Ev", function(_cpu: CpuState) end)

	local function resolveGuestIstreamBuf(cpu: CpuState, isVa: number): (number, number, number, number)
		if not st.enableS61LibcxxStream then return 0, 0, 0, 0 end
		local a = bit32.band(isVa, 0xFFFFFFFF)
		if a < 0x1000 then return 0, 0, 0, 0 end
		local vpLo, vpHi = AArch64Cpu.loadU64(cpu, a)
		if vpHi ~= 0 or vpLo ~= ErrnoDefs.S61_SS_VTABLE_VA + 0x18 then return 0, 0, 0, 0 end
		local vbLo, _ = AArch64Cpu.loadU64(cpu, vpLo - 0x18)
		local iosA = bit32.band(a + vbLo, 0xFFFFFFFF)
		local sbLo, sbHi = AArch64Cpu.loadU64(cpu, iosA + 0x28)
		if sbHi ~= 0 or sbLo == 0 then return 0, 0, 0, 0 end
		local gpLo, gpHi = AArch64Cpu.loadU64(cpu, sbLo + 0x18)
		local egLo, egHi = AArch64Cpu.loadU64(cpu, sbLo + 0x20)
		if gpHi ~= 0 or egHi ~= 0 or gpLo == 0 or egLo < gpLo then return 0, 0, 0, 0 end
		return iosA, sbLo, gpLo, egLo
	end

	regSym("_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE6sentryC1ERS3_b", function(cpu: CpuState)
		local sentryLo, _ = AArch64Cpu.getX(cpu, 0)
		local isLo, _ = AArch64Cpu.getX(cpu, 1)
		local noskipws = bit32.band(AArch64Cpu.getW(cpu, 2), 0xFF) ~= 0
		local iosA, sbA, gptr, egptr = resolveGuestIstreamBuf(cpu, isLo)
		if iosA ~= 0 then
			local rds = AArch64Cpu.loadU32(cpu, iosA + 0x20)
			if rds == 0 and not noskipws then
				while gptr < egptr and isAsciiSpace(AArch64Cpu.loadU8(cpu, gptr)) do
					gptr += 1
				end
				AArch64Cpu.storeU64(cpu, sbA + 0x18, gptr, 0)
				if gptr >= egptr then
					rds = bit32.bor(rds, 6)
					AArch64Cpu.storeU32(cpu, iosA + 0x20, rds)
				end
			end
			AArch64Cpu.storeU8(cpu, bit32.band(sentryLo, 0xFFFFFFFF), if rds == 0 then 1 else 0)
			return
		end
		local rec = getOrCreateBuf(st, bit32.band(isLo, 0xFFFFFFFF))
		if rec.rdstate == 0 and not noskipws then
			local full = table.concat(rec.chunks)
			local n = #full
			while rec.readPos < n and isAsciiSpace(string.byte(full, rec.readPos + 1)) do
				rec.readPos += 1
			end
		end
		local ok = if rec.rdstate == 0 then 1 else 0
		AArch64Cpu.storeU8(cpu, bit32.band(sentryLo, 0xFFFFFFFF), ok)
	end)

	regSym("_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERi", function(cpu: CpuState)
		st.istreamOps += 1
		local isLo, isHi = AArch64Cpu.getX(cpu, 0)
		local outLo, _ = AArch64Cpu.getX(cpu, 1)
		local iosA, sbA, gptr, egptr = resolveGuestIstreamBuf(cpu, isLo)
		if iosA ~= 0 then
			local rds = AArch64Cpu.loadU32(cpu, iosA + 0x20)
			while gptr < egptr and isAsciiSpace(AArch64Cpu.loadU8(cpu, gptr)) do
				gptr += 1
			end
			if gptr >= egptr then
				AArch64Cpu.storeU64(cpu, sbA + 0x18, gptr, 0)
				AArch64Cpu.storeU32(cpu, iosA + 0x20, bit32.bor(rds, 6))
				AArch64Cpu.setX(cpu, 0, isLo, isHi)
				return
			end
			local avail = egptr - gptr
			local take = if avail > 64 then 64 else avail
			local tmp = buffer.create(take)
			for i = 0, take - 1 do buffer.writeu8(tmp, i, AArch64Cpu.loadU8(cpu, gptr + i)) end
			local vLo, _vHi, consumed = FmtParse.parseStrInt64(buffer.tostring(tmp), 10, false)
			if consumed == 0 then
				AArch64Cpu.storeU32(cpu, iosA + 0x20, bit32.bor(rds, 4))
			else
				gptr += consumed
				AArch64Cpu.storeU64(cpu, sbA + 0x18, gptr, 0)
				AArch64Cpu.storeU32(cpu, bit32.band(outLo, 0xFFFFFFFF), bit32.band(vLo, 0xFFFFFFFF))
				if gptr >= egptr then AArch64Cpu.storeU32(cpu, iosA + 0x20, bit32.bor(rds, 2)) end
			end
			AArch64Cpu.setX(cpu, 0, isLo, isHi)
			return
		end
		local rec = getOrCreateBuf(st, bit32.band(isLo, 0xFFFFFFFF))
		local full = table.concat(rec.chunks)
		local n = #full
		while rec.readPos < n and isAsciiSpace(string.byte(full, rec.readPos + 1)) do
			rec.readPos += 1
		end
		if rec.readPos >= n then
			rec.rdstate = bit32.bor(rec.rdstate, 6) -- eofbit | failbit
			AArch64Cpu.setX(cpu, 0, isLo, isHi)
			return
		end
		local sub = string.sub(full, rec.readPos + 1)
		local vLo, _vHi, consumed = FmtParse.parseStrInt64(sub, 10, false)
		if consumed == 0 then
			rec.rdstate = bit32.bor(rec.rdstate, 4) -- failbit
		else
			rec.readPos += consumed
			AArch64Cpu.storeU32(cpu, bit32.band(outLo, 0xFFFFFFFF), bit32.band(vLo, 0xFFFFFFFF))
		end
		AArch64Cpu.setX(cpu, 0, isLo, isHi)
	end)

	regSym("_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERf", function(cpu: CpuState)
		st.istreamOps += 1
		local isLo, isHi = AArch64Cpu.getX(cpu, 0)
		local outLo, _ = AArch64Cpu.getX(cpu, 1)
		local iosA, sbA, gptr, egptr = resolveGuestIstreamBuf(cpu, isLo)
		if iosA ~= 0 then
			local rds = AArch64Cpu.loadU32(cpu, iosA + 0x20)
			while gptr < egptr and isAsciiSpace(AArch64Cpu.loadU8(cpu, gptr)) do
				gptr += 1
			end
			if gptr >= egptr then
				AArch64Cpu.storeU64(cpu, sbA + 0x18, gptr, 0)
				AArch64Cpu.storeU32(cpu, iosA + 0x20, bit32.bor(rds, 6))
				AArch64Cpu.setX(cpu, 0, isLo, isHi)
				return
			end
			local avail = egptr - gptr
			local take = if avail > 64 then 64 else avail
			local tmp = buffer.create(take)
			for i = 0, take - 1 do buffer.writeu8(tmp, i, AArch64Cpu.loadU8(cpu, gptr + i)) end
			local fBits, consumed = FmtParse.parseDecimalOrHexF32(buffer.tostring(tmp))
			if consumed == 0 then
				AArch64Cpu.storeU32(cpu, iosA + 0x20, bit32.bor(rds, 4))
			else
				gptr += consumed
				AArch64Cpu.storeU64(cpu, sbA + 0x18, gptr, 0)
				AArch64Cpu.storeU32(cpu, bit32.band(outLo, 0xFFFFFFFF), fBits)
				if gptr >= egptr then AArch64Cpu.storeU32(cpu, iosA + 0x20, bit32.bor(rds, 2)) end
			end
			AArch64Cpu.setX(cpu, 0, isLo, isHi)
			return
		end
		local rec = getOrCreateBuf(st, bit32.band(isLo, 0xFFFFFFFF))
		local full = table.concat(rec.chunks)
		local n = #full
		while rec.readPos < n and isAsciiSpace(string.byte(full, rec.readPos + 1)) do
			rec.readPos += 1
		end
		if rec.readPos >= n then
			rec.rdstate = bit32.bor(rec.rdstate, 6)
			AArch64Cpu.setX(cpu, 0, isLo, isHi)
			return
		end
		local sub = string.sub(full, rec.readPos + 1)
		local fBits, consumed = FmtParse.parseDecimalOrHexF32(sub)
		if consumed == 0 then
			rec.rdstate = bit32.bor(rec.rdstate, 4)
		else
			rec.readPos += consumed
			AArch64Cpu.storeU32(cpu, bit32.band(outLo, 0xFFFFFFFF), fBits)
		end
		AArch64Cpu.setX(cpu, 0, isLo, isHi)
	end)

	regSym("_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE5seekgENS_4fposI9mbstate_tEE", function(cpu: CpuState)
		st.istreamOps += 1
		local isLo, isHi = AArch64Cpu.getX(cpu, 0)
		local posLo, posHi = AArch64Cpu.getX(cpu, 1)
		local rec = getOrCreateBuf(st, bit32.band(isLo, 0xFFFFFFFF))
		if bit32.band(posHi, 0x80000000) ~= 0 then
			rec.rdstate = bit32.bor(rec.rdstate, 4)
		else
			rec.readPos = posLo
			rec.rdstate = bit32.band(rec.rdstate, bit32.bnot(2)) -- clear eofbit
		end
		AArch64Cpu.setX(cpu, 0, isLo, isHi)
	end)
end

-- Opt-in Post-Layer-6 `libc++_shared.so` `"C"` locale `ctype<char>::do_widen` & `LogStreamBuf`
-- `R_AARCH64_ABS64` relocation bindings (strictly gated behind `enablePostL6Tail == true`).
function LibcxxIostream.initPostL6Relocations(
	cpu: CpuState,
	st: LibcxxIoState,
	regRva: (number, (CpuState) -> ()) -> ()
)
	-- 1. Wire real `"C"` locale `ctype<char>` vtable[+0x38] = `do_widen(this, char c) -> c`
	for off = 0, 0x40, 8 do
		AArch64Cpu.storeU64(cpu, ErrnoDefs.POST_L6_CTYPE_VT_VA + off, 0, 0)
	end
	AArch64Cpu.storeU64(cpu, ErrnoDefs.POST_L6_CTYPE_VT_VA + 0x38, ErrnoDefs.POST_L6_TRAMP_CTYPE_DO_WIDEN, 0)
	AArch64Cpu.storeU64(cpu, ErrnoDefs.CXX_CTYPE_FACET_VA, ErrnoDefs.POST_L6_CTYPE_VT_VA, 0)

	regRva(ErrnoDefs.POST_L6_TRAMP_CTYPE_DO_WIDEN, function(c: CpuState)
		local ch = bit32.band(AArch64Cpu.getW(c, 1), 0xFF)
		AArch64Cpu.setX(c, 0, ch, 0)
	end)

	-- 2. Clone page `0x02DBC000` (if mounted from CanonicalRoElf) so we never mutate shared RO buffers,
	--    and resolve `LogStreamBuf` vtable `R_AARCH64_ABS64` slots `+0x60` (`xsputn`) & `+0x68` (`overflow`).
	local logVtPage = bit32.band(ErrnoDefs.LOG_STREAMBUF_XSPUTN_SLOT, 0xFFFFF000)
	local existingPage = cpu.elfPages[logVtPage]
	if existingPage ~= nil then
		local cloned = buffer.create(4096)
		buffer.copy(cloned, 0, existingPage, 0, 4096)
		cpu.elfPages[logVtPage] = cloned
		AArch64Cpu.mountElfU32Words(cpu, ErrnoDefs.LOG_STREAMBUF_XSPUTN_SLOT, {
			ErrnoDefs.POST_L6_TRAMP_SB_XSPUTN,
			0,
			ErrnoDefs.POST_L6_TRAMP_SB_OVERFLOW,
			0,
		}, true)
	end

	regRva(ErrnoDefs.POST_L6_TRAMP_SB_XSPUTN, function(c: CpuState)
		local sbLo, _ = AArch64Cpu.getX(c, 0)
		local srcLo, _ = AArch64Cpu.getX(c, 1)
		local nLo, _ = AArch64Cpu.getX(c, 2)
		local sb = bit32.band(sbLo, 0xFFFFFFFF)
		local src = bit32.band(srcLo, 0xFFFFFFFF)
		local n = bit32.band(nLo, 0xFFFFFFFF)
		local pptrLo, pptrHi = AArch64Cpu.loadU64(c, sb + 0x30)
		local epptrLo, epptrHi = AArch64Cpu.loadU64(c, sb + 0x38)
		if pptrHi == 0 and epptrHi == 0 and pptrLo ~= 0 and epptrLo >= pptrLo then
			local avail = epptrLo - pptrLo
			local w = if n < avail then n else avail
			for i = 0, w - 1 do
				AArch64Cpu.storeU8(c, pptrLo + i, AArch64Cpu.loadU8(c, src + i))
			end
			AArch64Cpu.storeU64(c, sb + 0x30, pptrLo + w, 0)
			AArch64Cpu.setX(c, 0, w, 0)
		else
			local rec = getOrCreateBuf(st, sb)
			if n > 0 then
				local tmp = buffer.create(n)
				for i = 0, n - 1 do
					buffer.writeu8(tmp, i, AArch64Cpu.loadU8(c, src + i))
				end
				table.insert(rec.chunks, buffer.tostring(tmp))
			end
			AArch64Cpu.setX(c, 0, n, 0)
		end
	end)

	regRva(ErrnoDefs.POST_L6_TRAMP_SB_OVERFLOW, function(c: CpuState)
		local sbLo, _ = AArch64Cpu.getX(c, 0)
		local ch = AArch64Cpu.getW(c, 1)
		local sb = bit32.band(sbLo, 0xFFFFFFFF)
		if ch == 0xFFFFFFFF then
			AArch64Cpu.setW(c, 0, 0)
			return
		end
		local pptrLo, pptrHi = AArch64Cpu.loadU64(c, sb + 0x30)
		local epptrLo, epptrHi = AArch64Cpu.loadU64(c, sb + 0x38)
		if pptrHi == 0 and epptrHi == 0 and pptrLo ~= 0 and pptrLo < epptrLo then
			local b = bit32.band(ch, 0xFF)
			AArch64Cpu.storeU8(c, pptrLo, b)
			AArch64Cpu.storeU64(c, sb + 0x30, pptrLo + 1, 0)
			AArch64Cpu.setW(c, 0, b)
		else
			AArch64Cpu.setW(c, 0, 0xFFFFFFFF)
		end
	end)
end

-- Opt-in Session 61 `libc++_shared.so` Itanium ABI vtable/VTT tables for `std::basic_stringstream<char>`,
-- `std::basic_stringbuf<char>`, and classic `"C"` `ctype<char>` mask table (`enableS61LibcxxStream == true`).
function LibcxxIostream.initS61LibcxxStreamRelocations(
	cpu: CpuState,
	regRva: (number, (CpuState) -> ()) -> ()
)
	AArch64Cpu.storeU64(cpu, ErrnoDefs.S61_CTYPE_ID_VA, 1, 0)
	AArch64Cpu.storeU64(cpu, ErrnoDefs.CXX_CTYPE_FACET_VA + 0x10, ErrnoDefs.S61_CTYPE_TABLE_VA, 0)
	for ch = 0, 127 do
		local mask = if isAsciiSpace(ch) then 1 else 0
		AArch64Cpu.storeU64(cpu, ErrnoDefs.S61_CTYPE_TABLE_VA + ch * 8, mask, 0)
	end

	local ssVt = ErrnoDefs.S61_SS_VTABLE_VA
	local ret0 = ErrnoDefs.S61_TRAMP_RET0
	local eofT = ErrnoDefs.S61_TRAMP_SB_EOF
	for off = 0, 0x68, 8 do AArch64Cpu.storeU64(cpu, ssVt + off, 0, 0) end
	AArch64Cpu.storeU64(cpu, ssVt + 0x00, 0x80, 0) -- istream vbase_offset (+0x80 -> basic_ios)
	AArch64Cpu.storeU64(cpu, ssVt + 0x18, ret0, 0)
	AArch64Cpu.storeU64(cpu, ssVt + 0x20, ret0, 0)
	AArch64Cpu.storeU64(cpu, ssVt + 0x28, 0x70, 0) -- ostream vbase_offset (+0x70 -> basic_ios)
	AArch64Cpu.storeU64(cpu, ssVt + 0x30, 0xFFFFFFF0, 0xFFFFFFFF)
	AArch64Cpu.storeU64(cpu, ssVt + 0x40, ret0, 0)
	AArch64Cpu.storeU64(cpu, ssVt + 0x48, ret0, 0)
	AArch64Cpu.storeU64(cpu, ssVt + 0x58, 0xFFFFFF80, 0xFFFFFFFF)
	AArch64Cpu.storeU64(cpu, ssVt + 0x68, ret0, 0)

	local vtt = ErrnoDefs.S61_SS_VTT_VA
	AArch64Cpu.storeU64(cpu, vtt + 0x00, ssVt + 0x18, 0)
	AArch64Cpu.storeU64(cpu, vtt + 0x08, ssVt + 0x18, 0)
	AArch64Cpu.storeU64(cpu, vtt + 0x10, ssVt + 0x18, 0)
	AArch64Cpu.storeU64(cpu, vtt + 0x18, ssVt + 0x68, 0)
	AArch64Cpu.storeU64(cpu, vtt + 0x20, ssVt + 0x40, 0)
	AArch64Cpu.storeU64(cpu, vtt + 0x28, ssVt + 0x68, 0)
	AArch64Cpu.storeU64(cpu, vtt + 0x30, ssVt + 0x68, 0)

	local sbVt = ErrnoDefs.S61_SB_VTABLE_VA
	for off = 0, 0x88, 8 do AArch64Cpu.storeU64(cpu, sbVt + off, 0, 0) end
	AArch64Cpu.storeU64(cpu, sbVt + 0x10, ret0, 0)
	AArch64Cpu.storeU64(cpu, sbVt + 0x18, ret0, 0)
	AArch64Cpu.storeU64(cpu, sbVt + 0x58, eofT, 0) -- [vptr+0x48] underflow() -> EOF (-1)
	AArch64Cpu.storeU64(cpu, sbVt + 0x60, eofT, 0) -- [vptr+0x50] uflow() -> EOF (-1)
	AArch64Cpu.storeU64(cpu, sbVt + 0x70, ErrnoDefs.POST_L6_TRAMP_SB_XSPUTN, 0)
	AArch64Cpu.storeU64(cpu, sbVt + 0x78, ErrnoDefs.POST_L6_TRAMP_SB_OVERFLOW, 0)

	regRva(eofT, function(c: CpuState)
		AArch64Cpu.setX(c, 0, 0xFFFFFFFF, 0xFFFFFFFF)
	end)
	regRva(ret0, function(c: CpuState)
		AArch64Cpu.setX(c, 0, 0, 0)
	end)

	-- Clone `.got` page `0x02DEF000` if mounted from CanonicalRoElf so direct/indirect `.got` loads match Unicorn
	local gotPage = bit32.band(ErrnoDefs.GOT_LIBCXX_STRINGBUF_VTABLE, 0xFFFFF000)
	local existingGot = cpu.elfPages[gotPage]
	if existingGot ~= nil then
		local cloned = buffer.create(4096)
		buffer.copy(cloned, 0, existingGot, 0, 4096)
		cpu.elfPages[gotPage] = cloned
		AArch64Cpu.mountElfU32Words(cpu, ErrnoDefs.GOT_LIBCXX_STRINGBUF_VTABLE, { sbVt, 0, ssVt, 0 }, true)
		AArch64Cpu.mountElfU32Words(cpu, ErrnoDefs.GOT_LIBCXX_STRINGSTREAM_VTT, { vtt, 0, ErrnoDefs.S61_CTYPE_ID_VA, 0 }, true)
	end
end

return LibcxxIostream
