--!strict
--!native
--!optimize 2

--[[
	src/platform/errno_defs.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Exact Android Bionic ARM64 `errno` definitions, dedicated guest `errno` cell at `0x7FFE8000`,
	and deterministic static `strerror` / `strerror_r` / `__gnu_strerror_r` C-string table at
	`0x7FFE8100..0x7FFE8FFF`. Zero host OS calls, zero placeholders.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")

type CpuState = AArch64Cpu.CpuState

local ErrnoDefs = {}

-- Exact reserved guest virtual addresses (`0x7FFE8000..0x7FFEF000`)
ErrnoDefs.PLATFORM_PAGE_BASE = 0x7FFE8000
ErrnoDefs.PLATFORM_PAGE_SPAN = 0x00008000 -- 8 x 4 KiB pages (0x7FFE8000..0x7FFEFFFF)
ErrnoDefs.ERRNO_CELL_VA = 0x7FFE8000
ErrnoDefs.STATIC_TM_VA = 0x7FFE8010 -- 56-byte Bionic ARM64 `struct tm` for `localtime`
ErrnoDefs.STATIC_UTC_STR_VA = 0x7FFE8050 -- "UTC\0"
ErrnoDefs.STRERROR_TABLE_BASE = 0x7FFE8100
ErrnoDefs.STRERROR_UNKNOWN_VA = 0x7FFE8F80
ErrnoDefs.PTHREAD_SELF_HANDLE = 0x7FFE9000
ErrnoDefs.STDIO_POOL_BASE = 0x7FFEA000
ErrnoDefs.AASSET_MGR_HANDLE = 0x7FFEB000
ErrnoDefs.AASSET_POOL_BASE = 0x7FFEB100
ErrnoDefs.ENV_STR_POOL_BASE = 0x7FFEC000
ErrnoDefs.ENV_STR_POOL_LIMIT = 0x7FFED000
ErrnoDefs.FMT_SCRATCH_VA = 0x7FFEE000

-- Reserved Layer-2 guest virtual addresses (`0x7FFB0000..0x7FFDFFFF`, 192 KiB; strictly disjoint from Layer-1 & Unicorn code page)
ErrnoDefs.L2_PAGE_BASE = 0x7FFB0000
ErrnoDefs.L2_PAGE_SPAN = 0x00030000 -- 48 x 4 KiB pages
ErrnoDefs.COOP_STACK_0_BASE = 0x7FFB0000
ErrnoDefs.COOP_STACK_0_TOP = 0x7FFBFF00 -- 64 KiB dedicated worker stack #0
ErrnoDefs.COOP_STACK_1_BASE = 0x7FFC0000
ErrnoDefs.COOP_STACK_1_TOP = 0x7FFCFF00 -- 64 KiB dedicated worker stack #1
ErrnoDefs.ALOOPER_HANDLE = 0x7FFD0000
ErrnoDefs.ACONFIG_POOL_BASE = 0x7FFD0100
ErrnoDefs.DLERROR_BUF_VA = 0x7FFD0400
ErrnoDefs.DL_HANDLE_BASE = 0x7FFD0800
ErrnoDefs.CXX_TLS_KEY_CELL_VA = 0x7FFD0900
ErrnoDefs.CXX_C_LOCALE_STR_VA = 0x7FFD0910
ErrnoDefs.CXX_CTYPE_FACET_VA = 0x7FFD0920
ErrnoDefs.STDIO_STDOUT_PTR_VA = 0x7FFD0940
ErrnoDefs.STDIO_STDERR_PTR_VA = 0x7FFD0948
ErrnoDefs.STDIO_STDOUT_SENTINEL = 0x7FFEAF80
ErrnoDefs.STDIO_STDERR_SENTINEL = 0x7FFEAFC0
ErrnoDefs.JAVAVM_VTABLE_VA = 0x7FFD1000
ErrnoDefs.JAVAVM_OBJ_VA = 0x7FFD1200
ErrnoDefs.JNIENV_VTABLE_VA = 0x7FFD2000
ErrnoDefs.JNIENV_OBJ_VA = 0x7FFD2C00
ErrnoDefs.JNI_HANDLE_POOL_BASE = 0x7FFD3000
ErrnoDefs.JNI_STR_POOL_BASE = 0x7FFD3200
ErrnoDefs.JNI_STR_POOL_LIMIT = 0x7FFD4000
ErrnoDefs.ANATIVE_ACTIVITY_VA = 0x7FFD4000
ErrnoDefs.ANATIVE_CALLBACKS_VA = 0x7FFD4100

-- Reserved Layer-4 guest virtual addresses (`0x7FFD5000..0x7FFDFFFF` inside L2/L4 RW span + `0x7F101000` RX Vulkan trampolines)
ErrnoDefs.ANATIVE_WINDOW_POOL_BASE = 0x7FFD5000
ErrnoDefs.AHARDWARE_BUFFER_POOL_BASE = 0x7FFD6000
ErrnoDefs.VK_MAP_ARENA_BASE = 0x7FFD8000
ErrnoDefs.VK_MAP_ARENA_LIMIT = 0x7FFE0000 -- 32 KiB host-visible mapped memory arena
ErrnoDefs.VK_TRAMP_PAGE_BASE = 0x7F101000
ErrnoDefs.VK_TRAMP_PAGE_SPAN = 0x00001000
ErrnoDefs.VK_HANDLE_BASE = 0x7FE00000

-- Reserved Layer-5 guest virtual addresses (strictly disjoint from L1..L4 & `0x80000000+` large arenas)
ErrnoDefs.AINPUT_QUEUE_POOL_BASE = 0x7FFD7000 -- 256 B inside L2 RW span (0x7FFD7000..0x7FFD70FF)
ErrnoDefs.AINPUT_EVENT_POOL_BASE = 0x7FFD7100 -- 28 x 64 B event slots (0x7FFD7100..0x7FFD77FF)
ErrnoDefs.FMOD_CB_SCRATCH_BASE = 0x7FFD7800 -- 2 KiB FMOD loadBankCustom callback scratch (0x7FFD7800..0x7FFD7FFF)
ErrnoDefs.FMOD_HANDLE_BASE = 0x7FE80000 -- Opaque 64-bit FMOD handles (`0x7FE80000 + id * 16`)
ErrnoDefs.FMOD_TRAMP_BASE = 0x7F101400 -- Inside VK_TRAMP_PAGE_BASE RX page (`0x7F101400..0x7F1014FF`)
ErrnoDefs.TRAMP_FMOD_BANK_OPEN_RET = 0x7F101400
ErrnoDefs.TRAMP_FMOD_BANK_SEEK_RET = 0x7F101404
ErrnoDefs.TRAMP_FMOD_BANK_READ_RET = 0x7F101408
ErrnoDefs.TRAMP_FMOD_BANK_CLOSE_RET = 0x7F10140C
ErrnoDefs.TRAMP_FMOD_EVENT_CB_RET = 0x7F101410

-- Reserved Layer-6 guest virtual addresses (`0x7F102000..0x7F103FFF`, 8 KiB; strictly gated behind `enableLayer6 == true`)
ErrnoDefs.L6_PAGE_BASE = 0x7F102000
ErrnoDefs.L6_PAGE_SPAN = 0x00002000
ErrnoDefs.L6_STRERROR_TABLE_BASE = 0x7F102000 -- 20 network errno C-strings x 48 B (`0x7F102000..0x7F1023BF`)
ErrnoDefs.L6_GAI_STRERROR_BASE = 0x7F102800 -- 14 Bionic positive EAI_* C-strings x 48 B (`0x7F102800..0x7F102A9F`)
ErrnoDefs.L6_GAI_UNKNOWN_VA = 0x7F102B80 -- "Unknown error\0"
ErrnoDefs.STDIO_STDIN_PTR_VA = 0x7F102F00 -- Layer-6 `stdin` FILE* pointer cell for .got `0x02DEF510`
ErrnoDefs.STDIO_STDIN_SENTINEL = 0x7FFEAF40 -- Opaque `stdin` FILE* sentinel (strictly opt-in Layer-6)
ErrnoDefs.L6_ADDRINFO_POOL_BASE = 0x7F103000 -- 32 slots x 128 B (`48 B addrinfo + 28 B sockaddr`)
ErrnoDefs.L6_ADDRINFO_POOL_SLOTS = 32
ErrnoDefs.L6_ADDRINFO_SLOT_STRIDE = 128

-- Reserved Post-Layer-6 extra cooperative worker stacks (`0x7F200000..0x7F2BFFFF`, 12 x 64 KiB; strictly opt-in `enablePostL6Tail == true`)
ErrnoDefs.POST_L6_COOP_STACK_BASE = 0x7F200000
ErrnoDefs.POST_L6_COOP_STACK_SPAN = 0x000C0000
ErrnoDefs.POST_L6_MAX_COOP_STACKS = 14
-- Opt-in Post-Layer-6 `libc++` `"C"` locale `ctype<char>` vtable & `LogStreamBuf` `R_AARCH64_ABS64` trampolines (disjoint from L1..L6)
ErrnoDefs.POST_L6_CTYPE_VT_VA = 0x7FFD0A00
ErrnoDefs.POST_L6_TRAMP_CTYPE_DO_WIDEN = 0x7F101420
ErrnoDefs.POST_L6_TRAMP_SB_XSPUTN = 0x7F101424
ErrnoDefs.POST_L6_TRAMP_SB_OVERFLOW = 0x7F101428
ErrnoDefs.LOG_STREAMBUF_XSPUTN_SLOT = 0x02DBCFD0
ErrnoDefs.LOG_STREAMBUF_OVERFLOW_SLOT = 0x02DBCFD8
-- Opt-in Session 60 cooperative JobBarn 1 MiB Android-default worker stacks (`0x7D000000..0x7D7FFFFF`, 8 x 1 MiB; strictly gated behind `enableS60JobBarnDrain == true`)
ErrnoDefs.S60_WORKER_STACK_BASE = 0x7D000000
ErrnoDefs.S60_WORKER_STACK_STRIDE = 0x00100000
ErrnoDefs.S60_WORKER_STACK_SLOTS = 8
ErrnoDefs.S60_WORKER_STACK_SPAN = 0x00800000
-- Opt-in Session 61 libc++ `std::basic_stringstream<char>` / `basic_stringbuf<char>` / `ctype<char>` ABI tables
-- placed inside unused L2 RW gap `0x7FFD0A80..0x7FFD0FDF` (`< JAVAVM_VTABLE_VA = 0x7FFD1000`), strictly gated behind `enableS61LibcxxStream == true`.
ErrnoDefs.S61_CTYPE_ID_VA = 0x7FFD0A80
ErrnoDefs.S61_SS_VTABLE_VA = 0x7FFD0AA0
ErrnoDefs.S61_SS_VTT_VA = 0x7FFD0B10
ErrnoDefs.S61_SB_VTABLE_VA = 0x7FFD0B50
ErrnoDefs.S61_CTYPE_TABLE_VA = 0x7FFD0BE0
ErrnoDefs.S61_TRAMP_SB_EOF = 0x7F10142C
ErrnoDefs.S61_TRAMP_RET0 = 0x7F101430
ErrnoDefs.GOT_LIBCXX_STRINGBUF_VTABLE = 0x02DEF478
ErrnoDefs.GOT_LIBCXX_STRINGSTREAM_VTABLE = 0x02DEF480
ErrnoDefs.GOT_LIBCXX_STRINGSTREAM_VTT = 0x02DEF4A8
ErrnoDefs.GOT_LIBCXX_CTYPE_ID = 0x02DEF4B0

-- Exact Android Bionic ARM64 `errno` constants (`asm-generic/errno-base.h` & `errno.h`)
ErrnoDefs.EPERM = 1
ErrnoDefs.ENOENT = 2
ErrnoDefs.ESRCH = 3
ErrnoDefs.EINTR = 4
ErrnoDefs.EIO = 5
ErrnoDefs.EBADF = 9
ErrnoDefs.EAGAIN = 11
ErrnoDefs.ENOMEM = 12
ErrnoDefs.EACCES = 13
ErrnoDefs.EFAULT = 14
ErrnoDefs.EBUSY = 16
ErrnoDefs.EEXIST = 17
ErrnoDefs.ENODEV = 19
ErrnoDefs.ENOTDIR = 20
ErrnoDefs.EISDIR = 21
ErrnoDefs.EINVAL = 22
ErrnoDefs.ENFILE = 23
ErrnoDefs.EMFILE = 24
ErrnoDefs.ENOSPC = 28
ErrnoDefs.ESPIPE = 29
ErrnoDefs.EROFS = 30
ErrnoDefs.EPIPE = 32
ErrnoDefs.ERANGE = 34
ErrnoDefs.EDEADLK = 35
ErrnoDefs.ENOSYS = 38
ErrnoDefs.ENOTSUP = 95
ErrnoDefs.ETIMEDOUT = 110
-- Layer-6 POSIX socket/network `errno` constants (Android Bionic `asm-generic/errno.h`)
ErrnoDefs.ENOTSOCK = 88
ErrnoDefs.EDESTADDRREQ = 89
ErrnoDefs.EMSGSIZE = 90
ErrnoDefs.EPROTOTYPE = 91
ErrnoDefs.ENOPROTOOPT = 92
ErrnoDefs.EPROTONOSUPPORT = 93
ErrnoDefs.EAFNOSUPPORT = 97
ErrnoDefs.EADDRINUSE = 98
ErrnoDefs.EADDRNOTAVAIL = 99
ErrnoDefs.ENETDOWN = 100
ErrnoDefs.ENETUNREACH = 101
ErrnoDefs.ECONNABORTED = 103
ErrnoDefs.ECONNRESET = 104
ErrnoDefs.ENOBUFS = 105
ErrnoDefs.EISCONN = 106
ErrnoDefs.ENOTCONN = 107
ErrnoDefs.ECONNREFUSED = 111
ErrnoDefs.EHOSTUNREACH = 113
ErrnoDefs.EALREADY = 114
ErrnoDefs.EINPROGRESS = 115

type ErrDesc = {
	code: number,
	text: string,
}

-- Canonical ascending table -> deterministic fixed offsets inside `0x7FFE8100..0x7FFE8FFF`
local ORDERED_ERR_DESCS: { ErrDesc } = {
	{ code = 0, text = "Success" },
	{ code = 1, text = "Operation not permitted" },
	{ code = 2, text = "No such file or directory" },
	{ code = 3, text = "No such process" },
	{ code = 4, text = "Interrupted system call" },
	{ code = 5, text = "I/O error" },
	{ code = 9, text = "Bad file descriptor" },
	{ code = 11, text = "Try again" },
	{ code = 12, text = "Out of memory" },
	{ code = 13, text = "Permission denied" },
	{ code = 14, text = "Bad address" },
	{ code = 16, text = "Device or resource busy" },
	{ code = 17, text = "File exists" },
	{ code = 19, text = "No such device" },
	{ code = 20, text = "Not a directory" },
	{ code = 21, text = "Is a directory" },
	{ code = 22, text = "Invalid argument" },
	{ code = 23, text = "File table overflow" },
	{ code = 24, text = "Too many open files" },
	{ code = 28, text = "No space left on device" },
	{ code = 29, text = "Illegal seek" },
	{ code = 30, text = "Read-only file system" },
	{ code = 34, text = "Math result not representable" },
	{ code = 35, text = "Resource deadlock would occur" },
	{ code = 38, text = "Function not implemented" },
	{ code = 95, text = "Operation not supported" },
	{ code = 110, text = "Connection timed out" },
	{ code = 32, text = "Broken pipe" },
}

local UNKNOWN_TEXT = "Unknown error"
local STRERROR_SLOT_STRIDE = 48

local CODE_TO_VA: { [number]: number } = {}
local CODE_TO_TEXT: { [number]: string } = {}
for i = 1, #ORDERED_ERR_DESCS do
	local item = ORDERED_ERR_DESCS[i]
	CODE_TO_VA[item.code] = ErrnoDefs.STRERROR_TABLE_BASE + (i - 1) * STRERROR_SLOT_STRIDE
	CODE_TO_TEXT[item.code] = item.text
end

local function writeCStr(cpu: CpuState, addr: number, text: string)
	local n = #text
	for i = 1, n do
		AArch64Cpu.storeU8(cpu, addr + i - 1, string.byte(text, i))
	end
	AArch64Cpu.storeU8(cpu, addr + n, 0)
end

function ErrnoDefs.initGuestPages(cpu: CpuState)
	AArch64Cpu.storeU32(cpu, ErrnoDefs.ERRNO_CELL_VA, 0)
	writeCStr(cpu, ErrnoDefs.STATIC_UTC_STR_VA, "UTC")
	for i = 1, #ORDERED_ERR_DESCS do
		local item = ORDERED_ERR_DESCS[i]
		writeCStr(cpu, CODE_TO_VA[item.code], item.text)
	end
	writeCStr(cpu, ErrnoDefs.STRERROR_UNKNOWN_VA, UNKNOWN_TEXT)
end

function ErrnoDefs.setErrno(cpu: CpuState, code: number)
	AArch64Cpu.storeU32(cpu, ErrnoDefs.ERRNO_CELL_VA, bit32.band(code, 0xFFFFFFFF))
end

function ErrnoDefs.getErrno(cpu: CpuState): number
	return AArch64Cpu.loadU32(cpu, ErrnoDefs.ERRNO_CELL_VA)
end

function ErrnoDefs.getStrerrorVa(code: number): number
	local signed = if code >= 0x80000000 then code - 4294967296 else code
	local va = CODE_TO_VA[signed]
	if va ~= nil then
		return va
	end
	return ErrnoDefs.STRERROR_UNKNOWN_VA
end

function ErrnoDefs.getStrerrorText(code: number): string
	local signed = if code >= 0x80000000 then code - 4294967296 else code
	local txt = CODE_TO_TEXT[signed]
	if txt ~= nil then
		return txt
	end
	return UNKNOWN_TEXT
end

function ErrnoDefs.readGuestCStr(cpu: CpuState, vaLo: number, vaHi: number, maxLen: number?): string?
	if vaLo == 0 and vaHi == 0 then
		return nil
	end
	if vaHi ~= 0 then
		error(string.format("FAIL_CLOSED_PLATFORM_INVALID_PTR: 0x%08X_%08X", vaHi, vaLo))
	end
	local limit = if maxLen ~= nil then maxLen else 65536
	local addr = bit32.band(vaLo, 0xFFFFFFFF)
	local chars: { string } = {}
	for i = 0, limit - 1 do
		local b = AArch64Cpu.loadU8(cpu, addr + i)
		if b == 0 then
			return table.concat(chars)
		end
		chars[i + 1] = string.char(b)
	end
	error(string.format("FAIL_CLOSED_PLATFORM_UNTERMINATED_CSTR: addr=0x%08X limit=%d", addr, limit))
end

function ErrnoDefs.handleErrnoPtr(cpu: CpuState)
	AArch64Cpu.setX(cpu, 0, ErrnoDefs.ERRNO_CELL_VA, 0)
end

function ErrnoDefs.handleStrerror(cpu: CpuState)
	local errnum = AArch64Cpu.getW(cpu, 0)
	local va = ErrnoDefs.getStrerrorVa(errnum)
	AArch64Cpu.setX(cpu, 0, va, 0)
end

function ErrnoDefs.handleStrerrorR(cpu: CpuState)
	local errnum = AArch64Cpu.getW(cpu, 0)
	local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
	local lenLo, lenHi = AArch64Cpu.getX(cpu, 2)
	local signed = if errnum >= 0x80000000 then errnum - 4294967296 else errnum
	local isKnown = CODE_TO_TEXT[signed] ~= nil
	local text = if isKnown then CODE_TO_TEXT[signed] else UNKNOWN_TEXT
	local n = #text
	if bufLo == 0 and bufHi == 0 then
		AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
		return
	end
	local cap = if lenHi > 0 then 0xFFFFFFFF else lenLo
	if cap == 0 then
		AArch64Cpu.setW(cpu, 0, ErrnoDefs.ERANGE)
		return
	end
	local copyN = if n < cap - 1 then n else cap - 1
	local dst = bit32.band(bufLo, 0xFFFFFFFF)
	for i = 1, copyN do
		AArch64Cpu.storeU8(cpu, dst + i - 1, string.byte(text, i))
	end
	AArch64Cpu.storeU8(cpu, dst + copyN, 0)
	if n >= cap then
		AArch64Cpu.setW(cpu, 0, ErrnoDefs.ERANGE)
	elseif not isKnown then
		AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
	else
		AArch64Cpu.setW(cpu, 0, 0)
	end
end

function ErrnoDefs.handleGnuStrerrorR(cpu: CpuState)
	local errnum = AArch64Cpu.getW(cpu, 0)
	local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
	local lenLo, lenHi = AArch64Cpu.getX(cpu, 2)
	local signed = if errnum >= 0x80000000 then errnum - 4294967296 else errnum
	local knownVa = CODE_TO_VA[signed]
	if knownVa ~= nil then
		AArch64Cpu.setX(cpu, 0, knownVa, 0)
		return
	end
	local cap = if lenHi > 0 then 0xFFFFFFFF else lenLo
	if (bufLo ~= 0 or bufHi ~= 0) and cap > 0 then
		local copyN = if #UNKNOWN_TEXT < cap - 1 then #UNKNOWN_TEXT else cap - 1
		local dst = bit32.band(bufLo, 0xFFFFFFFF)
		for i = 1, copyN do
			AArch64Cpu.storeU8(cpu, dst + i - 1, string.byte(UNKNOWN_TEXT, i))
		end
		AArch64Cpu.storeU8(cpu, dst + copyN, 0)
		AArch64Cpu.setX(cpu, 0, dst, 0)
		return
	end
	AArch64Cpu.setX(cpu, 0, ErrnoDefs.STRERROR_UNKNOWN_VA, 0)
end

-- Opt-in Layer-6 extended network `strerror` + `gai_strerror` tables (strictly isolated on `0x7F102000..0x7F102FFF`)
local L6_ORDERED_ERR_DESCS: { ErrDesc } = {
	{ code = 88, text = "Socket operation on non-socket" },
	{ code = 89, text = "Destination address required" },
	{ code = 90, text = "Message too long" },
	{ code = 91, text = "Protocol wrong type for socket" },
	{ code = 92, text = "Protocol not available" },
	{ code = 93, text = "Protocol not supported" },
	{ code = 97, text = "Address family not supported by protocol" },
	{ code = 98, text = "Address already in use" },
	{ code = 99, text = "Cannot assign requested address" },
	{ code = 100, text = "Network is down" },
	{ code = 101, text = "Network is unreachable" },
	{ code = 103, text = "Software caused connection abort" },
	{ code = 104, text = "Connection reset by peer" },
	{ code = 105, text = "No buffer space available" },
	{ code = 106, text = "Transport endpoint is already connected" },
	{ code = 107, text = "Transport endpoint is not connected" },
	{ code = 111, text = "Connection refused" },
	{ code = 113, text = "No route to host" },
	{ code = 114, text = "Operation already in progress" },
	{ code = 115, text = "Operation now in progress" },
}

local L6_CODE_TO_VA: { [number]: number } = {}
local L6_CODE_TO_TEXT: { [number]: string } = {}
for i = 1, #L6_ORDERED_ERR_DESCS do
	local item = L6_ORDERED_ERR_DESCS[i]
	L6_CODE_TO_VA[item.code] = ErrnoDefs.L6_STRERROR_TABLE_BASE + (i - 1) * STRERROR_SLOT_STRIDE
	L6_CODE_TO_TEXT[item.code] = item.text
end

-- Exact Android Bionic positive `EAI_*` codes (`1..14`, `netdb.h`)
local L6_GAI_DESCS: { ErrDesc } = {
	{ code = 1, text = "Address family for hostname not supported" },
	{ code = 2, text = "Temporary failure in name resolution" },
	{ code = 3, text = "Bad value for ai_flags" },
	{ code = 4, text = "Non-recoverable failure in name resolution" },
	{ code = 5, text = "ai_family not supported" },
	{ code = 6, text = "Memory allocation failure" },
	{ code = 7, text = "No address associated with hostname" },
	{ code = 8, text = "hostname nor servname provided, or not known" },
	{ code = 9, text = "Servname not supported for ai_socktype" },
	{ code = 10, text = "ai_socktype not supported" },
	{ code = 11, text = "System error" },
	{ code = 12, text = "Invalid value for hints" },
	{ code = 13, text = "Resolved protocol is unknown" },
	{ code = 14, text = "Argument buffer overflow" },
}

local L6_GAI_TO_VA: { [number]: number } = {}
for i = 1, #L6_GAI_DESCS do
	local item = L6_GAI_DESCS[i]
	L6_GAI_TO_VA[item.code] = ErrnoDefs.L6_GAI_STRERROR_BASE + (i - 1) * STRERROR_SLOT_STRIDE
end

function ErrnoDefs.initLayer6GuestPages(cpu: CpuState)
	for i = 1, #L6_ORDERED_ERR_DESCS do
		local item = L6_ORDERED_ERR_DESCS[i]
		writeCStr(cpu, L6_CODE_TO_VA[item.code], item.text)
	end
	for i = 1, #L6_GAI_DESCS do
		local item = L6_GAI_DESCS[i]
		writeCStr(cpu, L6_GAI_TO_VA[item.code], item.text)
	end
	writeCStr(cpu, ErrnoDefs.L6_GAI_UNKNOWN_VA, UNKNOWN_TEXT)
	AArch64Cpu.storeU64(cpu, ErrnoDefs.STDIO_STDIN_PTR_VA, ErrnoDefs.STDIO_STDIN_SENTINEL, 0)
	-- Opt-in Layer-6 `.got` `stdin` slot (`0x02DEF510` -> `0x7F102F00`) when `.got` page `0x02DEF000` is mounted
	-- (needed by Sky's PUC-Rio Lua `luaopen_io` @ `0x00D42A20`; Layer 1..5 leave `0x02DEF510` untouched).
	local gotPage = cpu.elfPages[0x02DEF000]
	if gotPage ~= nil then
		buffer.writeu32(gotPage, 0x510, ErrnoDefs.STDIO_STDIN_PTR_VA)
		buffer.writeu32(gotPage, 0x514, 0)
	end
end

function ErrnoDefs.getLayer6StrerrorVa(code: number): number
	local signed = if code >= 0x80000000 then code - 4294967296 else code
	local l6va = L6_CODE_TO_VA[signed]
	if l6va ~= nil then
		return l6va
	end
	return ErrnoDefs.getStrerrorVa(code)
end

function ErrnoDefs.getLayer6StrerrorText(code: number): string
	local signed = if code >= 0x80000000 then code - 4294967296 else code
	local l6txt = L6_CODE_TO_TEXT[signed]
	if l6txt ~= nil then
		return l6txt
	end
	return ErrnoDefs.getStrerrorText(code)
end

function ErrnoDefs.getGaiStrerrorVa(ecode: number): number
	local signed = if ecode >= 0x80000000 then ecode - 4294967296 else ecode
	local va = L6_GAI_TO_VA[signed]
	if va ~= nil then
		return va
	end
	return ErrnoDefs.L6_GAI_UNKNOWN_VA
end

function ErrnoDefs.registerLayer6StrerrorHandlers(regSym: (string, (CpuState) -> ()) -> ())
	regSym("strerror", function(cpu: CpuState)
		local errnum = AArch64Cpu.getW(cpu, 0)
		AArch64Cpu.setX(cpu, 0, ErrnoDefs.getLayer6StrerrorVa(errnum), 0)
	end)
	regSym("strerror_r", function(cpu: CpuState)
		local errnum = AArch64Cpu.getW(cpu, 0)
		local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
		local lenLo, lenHi = AArch64Cpu.getX(cpu, 2)
		local signed = if errnum >= 0x80000000 then errnum - 4294967296 else errnum
		local l6txt = L6_CODE_TO_TEXT[signed]
		if l6txt == nil then
			ErrnoDefs.handleStrerrorR(cpu)
			return
		end
		if bufLo == 0 and bufHi == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.EINVAL)
			return
		end
		local cap = if lenHi > 0 then 0xFFFFFFFF else lenLo
		if cap == 0 then
			AArch64Cpu.setW(cpu, 0, ErrnoDefs.ERANGE)
			return
		end
		local n = #l6txt
		local copyN = if n < cap - 1 then n else cap - 1
		local dst = bit32.band(bufLo, 0xFFFFFFFF)
		for i = 1, copyN do
			AArch64Cpu.storeU8(cpu, dst + i - 1, string.byte(l6txt, i))
		end
		AArch64Cpu.storeU8(cpu, dst + copyN, 0)
		AArch64Cpu.setW(cpu, 0, if n >= cap then ErrnoDefs.ERANGE else 0)
	end)
	regSym("__gnu_strerror_r", function(cpu: CpuState)
		local errnum = AArch64Cpu.getW(cpu, 0)
		local signed = if errnum >= 0x80000000 then errnum - 4294967296 else errnum
		local l6va = L6_CODE_TO_VA[signed]
		if l6va ~= nil then
			AArch64Cpu.setX(cpu, 0, l6va, 0)
			return
		end
		ErrnoDefs.handleGnuStrerrorR(cpu)
	end)
end

return ErrnoDefs
