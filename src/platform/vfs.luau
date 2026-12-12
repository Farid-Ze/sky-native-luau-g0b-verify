--!strict
--!native
--!optimize 2

--[[
	src/platform/vfs.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Deterministic `buffer`-backed Virtual Filesystem, POSIX FD table (`fd >= 3`), C `stdio`
	`FILE*` stream pool (`0x7FFEA000`), and Android NDK `AAssetManager` (`0x7FFEB000` singleton,
	`0x7FFEB100+` `AAsset*` handles with lazy guest materialization for `AAsset_getBuffer`).
	ZERO placeholder/synthetic files, ZERO host `io.*`/`os.*` calls. Every unmounted path
	returns real POSIX `-ENOENT` (`2`) / `NULL` (`0`).
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local ErrnoDefs = require("./errno_defs")
local PosixClockEnv = require("./posix_clock_env")

type CpuState = AArch64Cpu.CpuState

export type VfsFile = {
	path: string,
	data: buffer,
	size: number,
	readOnly: boolean,
	inode: number,
}

export type PipeRecord = {
	buf: buffer,
	cap: number,
	head: number,
	tail: number,
	count: number,
	readOpen: boolean,
	writeOpen: boolean,
}

export type OpenFd = {
	fd: number,
	file: VfsFile,
	pos: number,
	canRead: boolean,
	canWrite: boolean,
	append: boolean,
	flags: number,
	fdFlags: number,
	closed: boolean,
	pipe: PipeRecord?,
	pipeIsReadEnd: boolean?,
}

export type StdioStream = {
	slot: number,
	va: number,
	fd: number,
	eof: boolean,
	err: boolean,
	ungetByte: number, -- -1 if empty, else 0..255
	closed: boolean,
}

export type AssetHandle = {
	slot: number,
	va: number,
	file: VfsFile,
	pos: number,
	guestBufVa: number, -- 0 until lazily materialized by AAsset_getBuffer
	closed: boolean,
}

export type VfsState = {
	files: { [string]: VfsFile },
	writableDirs: { [string]: boolean },
	nextInode: number,
	fds: { [number]: OpenFd },
	nextFd: number,
	streams: { [number]: StdioStream },
	streamSlotsUsed: { [number]: boolean },
	assets: { [number]: AssetHandle },
	assetSlotsUsed: { [number]: boolean },
	externalFds: { [number]: boolean }?,
}

local O_ACCMODE = 0x3
local O_RDONLY = 0
local O_WRONLY = 1
local O_RDWR = 2
local O_CREAT = 0x40
local O_EXCL = 0x80
local O_TRUNC = 0x200
local O_APPEND = 0x400
local O_NONBLOCK = 0x800
local PIPE_BUF_CAP = 4096

local SEEK_SET = 0
local SEEK_CUR = 1
local SEEK_END = 2

local F_GETFD = 1
local F_SETFD = 2
local F_GETFL = 3
local F_SETFL = 4

local S_IFREG_RO = 0x8124 -- S_IFREG | 0444
local S_IFREG_RW = 0x81A4 -- S_IFREG | 0644
local S_IFDIR_RW = 0x41ED -- S_IFDIR | 0755

local MAX_STDIO_SLOTS = 64
local STDIO_SLOT_STRIDE = 64
local MAX_ASSET_SLOTS = 120
local ASSET_SLOT_STRIDE = 32
local MAX_FDS = 256

local Vfs = {}

function Vfs.normalizePath(rawPath: string): string?
	if #rawPath == 0 then
		return nil
	end
	local s = string.gsub(rawPath, "\\", "/")
	local isAbs = string.sub(s, 1, 1) == "/"
	local parts: { string } = {}
	local i = 1
	local n = #s
	while i <= n do
		local slash = string.find(s, "/", i, true)
		local seg = if slash ~= nil then string.sub(s, i, slash - 1) else string.sub(s, i, n)
		i = if slash ~= nil then slash + 1 else n + 1
		if seg == "" or seg == "." then
			-- skip empty / current-dir segments
		elseif seg == ".." then
			-- Reject directory traversal
			return nil
		else
			table.insert(parts, seg)
		end
	end
	if #parts == 0 then
		return if isAbs then "/" else nil
	end
	local joined = table.concat(parts, "/")
	return if isAbs then ("/" .. joined) else joined
end

function Vfs.new(): VfsState
	return {
		files = {},
		writableDirs = {},
		nextInode = 100,
		fds = {},
		nextFd = 3,
		streams = {},
		streamSlotsUsed = {},
		assets = {},
		assetSlotsUsed = {},
	}
end

function Vfs.mountReadOnlyFile(vfs: VfsState, rawPath: string, dataBuf: buffer)
	local norm = Vfs.normalizePath(rawPath)
	if norm == nil then
		error("FAIL_CLOSED_VFS_INVALID_PATH: " .. rawPath)
	end
	local sz = buffer.len(dataBuf)
	local copy = buffer.create(sz)
	if sz > 0 then
		buffer.copy(copy, 0, dataBuf, 0, sz)
	end
	local ino = vfs.nextInode
	vfs.nextInode += 1
	vfs.files[norm] = {
		path = norm,
		data = copy,
		size = sz,
		readOnly = true,
		inode = ino,
	}
end

function Vfs.mountReadOnlyString(vfs: VfsState, rawPath: string, content: string)
	local b = buffer.create(#content)
	if #content > 0 then
		buffer.writestring(b, 0, content, #content)
	end
	Vfs.mountReadOnlyFile(vfs, rawPath, b)
end

function Vfs.mountWritableDir(vfs: VfsState, rawPrefix: string)
	local norm = Vfs.normalizePath(rawPrefix)
	if norm == nil then
		error("FAIL_CLOSED_VFS_INVALID_DIR: " .. rawPrefix)
	end
	vfs.writableDirs[norm] = true
end

local function isInWritableDir(vfs: VfsState, normPath: string): boolean
	if vfs.writableDirs["/"] and string.sub(normPath, 1, 1) == "/" then
		return true
	end
	for dirPrefix in pairs(vfs.writableDirs) do
		if normPath == dirPrefix then
			return true
		end
		local plen = #dirPrefix
		if #normPath > plen and string.sub(normPath, 1, plen) == dirPrefix and string.sub(normPath, plen + 1, plen + 1) == "/" then
			return true
		end
	end
	return false
end

local function allocFd(vfs: VfsState, file: VfsFile, flags: number): number?
	local count = 0
	for _ in pairs(vfs.fds) do
		count += 1
	end
	local ext = vfs.externalFds
	if ext ~= nil then
		for _ in pairs(ext) do
			count += 1
		end
	end
	if count >= MAX_FDS then
		return nil
	end
	local fd = 3
	while vfs.fds[fd] ~= nil or (ext ~= nil and ext[fd] == true) do
		fd += 1
	end
	local acc = bit32.band(flags, O_ACCMODE)
	local canRead = (acc == O_RDONLY or acc == O_RDWR)
	local canWrite = (acc == O_WRONLY or acc == O_RDWR)
	local isAppend = bit32.band(flags, O_APPEND) ~= 0
	vfs.fds[fd] = {
		fd = fd,
		file = file,
		pos = if isAppend then file.size else 0,
		canRead = canRead,
		canWrite = canWrite,
		append = isAppend,
		flags = flags,
		fdFlags = 0,
		closed = false,
	}
	if fd >= vfs.nextFd then
		vfs.nextFd = fd + 1
	end
	return fd
end

local function writeStatStruct(cpu: CpuState, dstVa: number, size: number, mode: number, inode: number)
	local dst = bit32.band(dstVa, 0xFFFFFFFF)
	-- Exact 128-byte Android ARM64 `struct stat` (`asm-generic/stat.h`)
	for i = 0, 124, 4 do
		AArch64Cpu.storeU32(cpu, dst + i, 0)
	end
	AArch64Cpu.storeU64(cpu, dst + 0, 1, 0) -- st_dev = 1
	AArch64Cpu.storeU64(cpu, dst + 8, bit32.band(inode, 0xFFFFFFFF), 0) -- st_ino
	AArch64Cpu.storeU32(cpu, dst + 16, mode) -- st_mode
	AArch64Cpu.storeU32(cpu, dst + 20, 1) -- st_nlink
	local szHi = math.floor(size / 4294967296)
	local szLo = bit32.band(size - szHi * 4294967296, 0xFFFFFFFF)
	AArch64Cpu.storeU64(cpu, dst + 48, szLo, szHi) -- st_size (i64 @ +48)
	AArch64Cpu.storeU32(cpu, dst + 56, 4096) -- st_blksize (i32 @ +56)
	local blocks = math.floor((size + 511) / 512)
	local blkHi = math.floor(blocks / 4294967296)
	local blkLo = bit32.band(blocks - blkHi * 4294967296, 0xFFFFFFFF)
	AArch64Cpu.storeU64(cpu, dst + 64, blkLo, blkHi) -- st_blocks (i64 @ +64)
end

local function openInternal(cpu: CpuState, vfs: VfsState, rawPath: string, flags: number): number
	local norm = Vfs.normalizePath(rawPath)
	if norm == nil then
		ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOENT)
		return -1
	end
	local acc = bit32.band(flags, O_ACCMODE)
	if acc == 3 then
		ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
		return -1
	end
	local wantWrite = (acc == O_WRONLY or acc == O_RDWR)
	local wantCreat = bit32.band(flags, O_CREAT) ~= 0
	local wantExcl = bit32.band(flags, O_EXCL) ~= 0
	local wantTrunc = bit32.band(flags, O_TRUNC) ~= 0

	if vfs.writableDirs[norm] then
		ErrnoDefs.setErrno(cpu, ErrnoDefs.EISDIR)
		return -1
	end

	local file = vfs.files[norm]
	if file ~= nil then
		if wantCreat and wantExcl then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EEXIST)
			return -1
		end
		if (wantWrite or wantTrunc) and file.readOnly then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EROFS)
			return -1
		end
		if wantTrunc then
			file.size = 0
		end
	else
		if not wantCreat then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOENT)
			return -1
		end
		if not isInWritableDir(vfs, norm) then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EROFS)
			return -1
		end
		local ino = vfs.nextInode
		vfs.nextInode += 1
		file = {
			path = norm,
			data = buffer.create(64),
			size = 0,
			readOnly = false,
			inode = ino,
		}
		vfs.files[norm] = file
	end

	local fd = allocFd(vfs, file, flags)
	if fd == nil then
		ErrnoDefs.setErrno(cpu, ErrnoDefs.EMFILE)
		return -1
	end
	return fd
end

local function writeBytesToFile(file: VfsFile, pos: number, srcCpu: CpuState, srcVa: number, count: number): number
	local endPos = pos + count
	local curCap = buffer.len(file.data)
	if endPos > curCap then
		local newCap = if curCap < 64 then 64 else curCap
		while newCap < endPos do
			newCap *= 2
		end
		local grown = buffer.create(newCap)
		if file.size > 0 then
			buffer.copy(grown, 0, file.data, 0, file.size)
		end
		file.data = grown
	end
	local sAddr = bit32.band(srcVa, 0xFFFFFFFF)
	for i = 0, count - 1 do
		buffer.writeu8(file.data, pos + i, AArch64Cpu.loadU8(srcCpu, sAddr + i))
	end
	if endPos > file.size then
		file.size = endPos
	end
	return count
end

local function writeStringToFile(file: VfsFile, pos: number, str: string): number
	local count = #str
	if count == 0 then
		return 0
	end
	local endPos = pos + count
	local curCap = buffer.len(file.data)
	if endPos > curCap then
		local newCap = if curCap < 64 then 64 else curCap
		while newCap < endPos do
			newCap *= 2
		end
		local grown = buffer.create(newCap)
		if file.size > 0 then
			buffer.copy(grown, 0, file.data, 0, file.size)
		end
		file.data = grown
	end
	buffer.writestring(file.data, pos, str, count)
	if endPos > file.size then
		file.size = endPos
	end
	return count
end

local function lseekInternal(cpu: CpuState, entry: OpenFd, offSigned: number, whence: number): number
	local newPos = 0
	if whence == SEEK_SET then
		newPos = offSigned
	elseif whence == SEEK_CUR then
		newPos = entry.pos + offSigned
	elseif whence == SEEK_END then
		newPos = entry.file.size + offSigned
	else
		ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
		return -1
	end
	if newPos < 0 then
		ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
		return -1
	end
	entry.pos = newPos
	return newPos
end

local function decodeS64ToNumber(lo: number, hi: number): number
	if bit32.band(hi, 0x80000000) ~= 0 then
		return -((bit32.bnot(hi) * 4294967296) + bit32.bnot(lo) + 1)
	end
	return hi * 4294967296 + lo
end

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

local function parseFopenMode(mode: string): number?
	if #mode == 0 then
		return nil
	end
	local base = string.sub(mode, 1, 1)
	local hasPlus = string.find(mode, "+", 2, true) ~= nil
	if base == "r" then
		return if hasPlus then O_RDWR else O_RDONLY
	elseif base == "w" then
		return bit32.bor(if hasPlus then O_RDWR else O_WRONLY, O_CREAT, O_TRUNC)
	elseif base == "a" then
		return bit32.bor(if hasPlus then O_RDWR else O_WRONLY, O_CREAT, O_APPEND)
	end
	return nil
end

local function lookupStream(vfs: VfsState, fpLo: number, fpHi: number): StdioStream?
	if fpHi ~= 0 or fpLo == 0 then
		return nil
	end
	local s = vfs.streams[bit32.band(fpLo, 0xFFFFFFFF)]
	if s == nil or s.closed then
		return nil
	end
	return s
end

local function readOneByteFromStream(vfs: VfsState, stream: StdioStream): number?
	if stream.ungetByte >= 0 then
		local b = stream.ungetByte
		stream.ungetByte = -1
		return b
	end
	local entry = vfs.fds[stream.fd]
	if entry == nil or entry.closed or not entry.canRead then
		stream.err = true
		return nil
	end
	if entry.pos >= entry.file.size then
		stream.eof = true
		return nil
	end
	local b = buffer.readu8(entry.file.data, entry.pos)
	entry.pos += 1
	return b
end

function Vfs.getFileBytes(vfs: VfsState, rawPath: string): string?
	local norm = Vfs.normalizePath(rawPath)
	if norm == nil then
		return nil
	end
	local f = vfs.files[norm]
	if f == nil then
		return nil
	end
	if f.size == 0 then
		return ""
	end
	return buffer.readstring(f.data, 0, f.size)
end

-- Layer-6 opt-in unified FD reservation for POSIX sockets (`fd >= 3`, `< FD_SETSIZE = 1024`)
function Vfs.allocExternalFd(vfs: VfsState): number?
	local ext = vfs.externalFds
	if ext == nil then
		ext = {}
		vfs.externalFds = ext
	end
	local count = 0
	for _ in pairs(vfs.fds) do
		count += 1
	end
	for _ in pairs(ext :: { [number]: boolean }) do
		count += 1
	end
	if count >= MAX_FDS then
		return nil
	end
	local fd = 3
	while vfs.fds[fd] ~= nil or (ext :: { [number]: boolean })[fd] == true do
		fd += 1
	end
	(ext :: { [number]: boolean })[fd] = true
	if fd >= vfs.nextFd then
		vfs.nextFd = fd + 1
	end
	return fd
end

function Vfs.freeExternalFd(vfs: VfsState, fd: number)
	local ext = vfs.externalFds
	if ext ~= nil then
		ext[fd] = nil
	end
end

function Vfs.isOpenFileFd(vfs: VfsState, fd: number): boolean
	local entry = vfs.fds[fd]
	return entry ~= nil and not entry.closed
end

function Vfs.registerHandlers(
	vfs: VfsState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	-- POSIX FD API (`fd >= 3`)
	local function handleOpen(cpu: CpuState)
		local pathLo, pathHi = AArch64Cpu.getX(cpu, 0)
		local flags = AArch64Cpu.getW(cpu, 1)
		local rawPath = ErrnoDefs.readGuestCStr(cpu, pathLo, pathHi, 4096)
		if rawPath == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			setRetS64(cpu, -1)
			return
		end
		local fd = openInternal(cpu, vfs, rawPath, flags)
		setRetS64(cpu, fd)
	end
	regSym("open", handleOpen)
	regSym("open64", handleOpen)

	regSym("close", function(cpu: CpuState)
		local fd = AArch64Cpu.getW(cpu, 0)
		local entry = vfs.fds[fd]
		if entry == nil or entry.closed then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local p = entry.pipe
		if p ~= nil then
			if entry.pipeIsReadEnd then
				p.readOpen = false
			else
				p.writeOpen = false
			end
		end
		entry.closed = true
		vfs.fds[fd] = nil
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("read", function(cpu: CpuState)
		local fd = AArch64Cpu.getW(cpu, 0)
		local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
		local cntLo, cntHi = AArch64Cpu.getX(cpu, 2)
		local entry = vfs.fds[fd]
		if entry == nil or entry.closed or not entry.canRead then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local req = if cntHi > 0 then 0xFFFFFFFF else cntLo
		if req == 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		if bufLo == 0 and bufHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			setRetS64(cpu, -1)
			return
		end
		local p = entry.pipe
		if p ~= nil then
			if p.count == 0 then
				if not p.writeOpen then
					AArch64Cpu.setX(cpu, 0, 0, 0) -- EOF
					return
				end
				if bit32.band(entry.flags, O_NONBLOCK) ~= 0 then
					ErrnoDefs.setErrno(cpu, ErrnoDefs.EAGAIN)
					setRetS64(cpu, -1)
					return
				end
				error(string.format("FAIL_CLOSED_PIPE_READ_EMPTY_BLOCKING: fd=%d", fd))
			end
			local n = if req < p.count then req else p.count
			local dst = bit32.band(bufLo, 0xFFFFFFFF)
			for i = 0, n - 1 do
				local b = buffer.readu8(p.buf, p.head)
				p.head = (p.head + 1) % p.cap
				p.count -= 1
				AArch64Cpu.storeU8(cpu, dst + i, b)
			end
			setRetS64(cpu, n)
			return
		end
		local avail = entry.file.size - entry.pos
		if avail <= 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local n = if req < avail then req else avail
		local dst = bit32.band(bufLo, 0xFFFFFFFF)
		for i = 0, n - 1 do
			AArch64Cpu.storeU8(cpu, dst + i, buffer.readu8(entry.file.data, entry.pos + i))
		end
		entry.pos += n
		setRetS64(cpu, n)
	end)

	regSym("pread", function(cpu: CpuState)
		local fd = AArch64Cpu.getW(cpu, 0)
		local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
		local cntLo, cntHi = AArch64Cpu.getX(cpu, 2)
		local offLo, offHi = AArch64Cpu.getX(cpu, 3)
		local entry = vfs.fds[fd]
		if entry == nil or entry.closed or not entry.canRead then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local off = decodeS64ToNumber(offLo, offHi)
		if off < 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			setRetS64(cpu, -1)
			return
		end
		local req = if cntHi > 0 then 0xFFFFFFFF else cntLo
		if req == 0 or off >= entry.file.size then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		if bufLo == 0 and bufHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			setRetS64(cpu, -1)
			return
		end
		local avail = entry.file.size - off
		local n = if req < avail then req else avail
		local dst = bit32.band(bufLo, 0xFFFFFFFF)
		for i = 0, n - 1 do
			AArch64Cpu.storeU8(cpu, dst + i, buffer.readu8(entry.file.data, off + i))
		end
		setRetS64(cpu, n)
	end)

	regSym("write", function(cpu: CpuState)
		local fd = AArch64Cpu.getW(cpu, 0)
		local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
		local cntLo, cntHi = AArch64Cpu.getX(cpu, 2)
		local entry = vfs.fds[fd]
		if entry == nil or entry.closed then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local p = entry.pipe
		if p ~= nil then
			if not entry.canWrite then
				ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
				setRetS64(cpu, -1)
				return
			end
			if not p.readOpen then
				ErrnoDefs.setErrno(cpu, ErrnoDefs.EPIPE)
				setRetS64(cpu, -1)
				return
			end
			local req = if cntHi > 0 then 0xFFFFFFFF else cntLo
			if req == 0 then
				AArch64Cpu.setX(cpu, 0, 0, 0)
				return
			end
			if bufLo == 0 and bufHi == 0 then
				ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
				setRetS64(cpu, -1)
				return
			end
			local space = p.cap - p.count
			if space == 0 then
				ErrnoDefs.setErrno(cpu, ErrnoDefs.EAGAIN)
				setRetS64(cpu, -1)
				return
			end
			local n = if req < space then req else space
			local src = bit32.band(bufLo, 0xFFFFFFFF)
			for i = 0, n - 1 do
				buffer.writeu8(p.buf, p.tail, AArch64Cpu.loadU8(cpu, src + i))
				p.tail = (p.tail + 1) % p.cap
				p.count += 1
			end
			setRetS64(cpu, n)
			return
		end
		if entry.file.readOnly then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EROFS)
			setRetS64(cpu, -1)
			return
		end
		if not entry.canWrite then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local req = if cntHi > 0 then 0xFFFFFFFF else cntLo
		if req == 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		if bufLo == 0 and bufHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			setRetS64(cpu, -1)
			return
		end
		if entry.append then
			entry.pos = entry.file.size
		end
		local wrote = writeBytesToFile(entry.file, entry.pos, cpu, bufLo, req)
		entry.pos += wrote
		setRetS64(cpu, wrote)
	end)

	local function handleLseek(cpu: CpuState)
		local fd = AArch64Cpu.getW(cpu, 0)
		local offLo, offHi = AArch64Cpu.getX(cpu, 1)
		local whence = AArch64Cpu.getW(cpu, 2)
		local entry = vfs.fds[fd]
		if entry == nil or entry.closed then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		if entry.pipe ~= nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ESPIPE)
			setRetS64(cpu, -1)
			return
		end
		local res = lseekInternal(cpu, entry, decodeS64ToNumber(offLo, offHi), whence)
		setRetS64(cpu, res)
	end
	regSym("lseek", handleLseek)
	regSym("lseek64", handleLseek)

	regSym("stat", function(cpu: CpuState)
		local pathLo, pathHi = AArch64Cpu.getX(cpu, 0)
		local stLo, stHi = AArch64Cpu.getX(cpu, 1)
		local rawPath = ErrnoDefs.readGuestCStr(cpu, pathLo, pathHi, 4096)
		if rawPath == nil or (stLo == 0 and stHi == 0) then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			setRetS64(cpu, -1)
			return
		end
		local norm = Vfs.normalizePath(rawPath)
		if norm == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOENT)
			setRetS64(cpu, -1)
			return
		end
		if vfs.writableDirs[norm] then
			writeStatStruct(cpu, stLo, 0, S_IFDIR_RW, 2)
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local file = vfs.files[norm]
		if file == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOENT)
			setRetS64(cpu, -1)
			return
		end
		local mode = if file.readOnly then S_IFREG_RO else S_IFREG_RW
		writeStatStruct(cpu, stLo, file.size, mode, file.inode)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("fstat", function(cpu: CpuState)
		local fd = AArch64Cpu.getW(cpu, 0)
		local stLo, stHi = AArch64Cpu.getX(cpu, 1)
		local entry = vfs.fds[fd]
		if entry == nil or entry.closed then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		if stLo == 0 and stHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			setRetS64(cpu, -1)
			return
		end
		local mode = if entry.file.readOnly then S_IFREG_RO else S_IFREG_RW
		writeStatStruct(cpu, stLo, entry.file.size, mode, entry.file.inode)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("access", function(cpu: CpuState)
		local pathLo, pathHi = AArch64Cpu.getX(cpu, 0)
		local mode = AArch64Cpu.getW(cpu, 1)
		local rawPath = ErrnoDefs.readGuestCStr(cpu, pathLo, pathHi, 4096)
		if rawPath == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			setRetS64(cpu, -1)
			return
		end
		local norm = Vfs.normalizePath(rawPath)
		if norm == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOENT)
			setRetS64(cpu, -1)
			return
		end
		if vfs.writableDirs[norm] then
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local file = vfs.files[norm]
		if file == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOENT)
			setRetS64(cpu, -1)
			return
		end
		if bit32.band(mode, 2) ~= 0 and file.readOnly then
			-- W_OK = 2
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EROFS)
			setRetS64(cpu, -1)
			return
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	local function handleUnlink(cpu: CpuState)
		local pathLo, pathHi = AArch64Cpu.getX(cpu, 0)
		local rawPath = ErrnoDefs.readGuestCStr(cpu, pathLo, pathHi, 4096)
		if rawPath == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			setRetS64(cpu, -1)
			return
		end
		local norm = Vfs.normalizePath(rawPath)
		if norm == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOENT)
			setRetS64(cpu, -1)
			return
		end
		local file = vfs.files[norm]
		if file == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOENT)
			setRetS64(cpu, -1)
			return
		end
		if file.readOnly then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EROFS)
			setRetS64(cpu, -1)
			return
		end
		vfs.files[norm] = nil
		AArch64Cpu.setW(cpu, 0, 0)
	end
	regSym("unlink", handleUnlink)
	regSym("remove", handleUnlink)

	regSym("rename", function(cpu: CpuState)
		local oldLo, oldHi = AArch64Cpu.getX(cpu, 0)
		local newLo, newHi = AArch64Cpu.getX(cpu, 1)
		local oldRaw = ErrnoDefs.readGuestCStr(cpu, oldLo, oldHi, 4096)
		local newRaw = ErrnoDefs.readGuestCStr(cpu, newLo, newHi, 4096)
		if oldRaw == nil or newRaw == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			setRetS64(cpu, -1)
			return
		end
		local oldN = Vfs.normalizePath(oldRaw)
		local newN = Vfs.normalizePath(newRaw)
		if oldN == nil or newN == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOENT)
			setRetS64(cpu, -1)
			return
		end
		local file = vfs.files[oldN]
		if file == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOENT)
			setRetS64(cpu, -1)
			return
		end
		if file.readOnly or not isInWritableDir(vfs, newN) then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EROFS)
			setRetS64(cpu, -1)
			return
		end
		local existing = vfs.files[newN]
		if existing ~= nil and existing.readOnly then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EROFS)
			setRetS64(cpu, -1)
			return
		end
		vfs.files[oldN] = nil
		file.path = newN
		vfs.files[newN] = file
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("fcntl", function(cpu: CpuState)
		local fd = AArch64Cpu.getW(cpu, 0)
		local cmd = AArch64Cpu.getW(cpu, 1)
		local arg = AArch64Cpu.getW(cpu, 2)
		local entry = vfs.fds[fd]
		if entry == nil or entry.closed then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		if cmd == F_GETFD then
			AArch64Cpu.setW(cpu, 0, entry.fdFlags)
		elseif cmd == F_SETFD then
			entry.fdFlags = arg
			AArch64Cpu.setW(cpu, 0, 0)
		elseif cmd == F_GETFL then
			AArch64Cpu.setW(cpu, 0, entry.flags)
		elseif cmd == F_SETFL then
			local acc = bit32.band(entry.flags, O_ACCMODE)
			entry.flags = bit32.bor(acc, bit32.band(arg, bit32.bnot(O_ACCMODE)))
			entry.append = bit32.band(entry.flags, O_APPEND) ~= 0
			AArch64Cpu.setW(cpu, 0, 0)
		else
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			setRetS64(cpu, -1)
		end
	end)

	-- C `stdio` `FILE*` stream pool (`0x7FFEA000`)
	local function handleFopen(cpu: CpuState)
		local pathLo, pathHi = AArch64Cpu.getX(cpu, 0)
		local modeLo, modeHi = AArch64Cpu.getX(cpu, 1)
		local rawPath = ErrnoDefs.readGuestCStr(cpu, pathLo, pathHi, 4096)
		local modeStr = ErrnoDefs.readGuestCStr(cpu, modeLo, modeHi, 64)
		if rawPath == nil or modeStr == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local flags = parseFopenMode(modeStr)
		if flags == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local slot = -1
		for s = 0, MAX_STDIO_SLOTS - 1 do
			if not vfs.streamSlotsUsed[s] then
				slot = s
				break
			end
		end
		if slot < 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EMFILE)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local fd = openInternal(cpu, vfs, rawPath, flags)
		if fd < 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local va = ErrnoDefs.STDIO_POOL_BASE + slot * STDIO_SLOT_STRIDE
		vfs.streamSlotsUsed[slot] = true
		vfs.streams[va] = {
			slot = slot,
			va = va,
			fd = fd,
			eof = false,
			err = false,
			ungetByte = -1,
			closed = false,
		}
		AArch64Cpu.storeU32(cpu, va, fd)
		AArch64Cpu.setX(cpu, 0, va, 0)
	end
	regSym("fopen", handleFopen)
	regSym("fopen64", handleFopen)

	regSym("fclose", function(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local entry = vfs.fds[st.fd]
		if entry ~= nil then
			entry.closed = true
			vfs.fds[st.fd] = nil
		end
		st.closed = true
		vfs.streamSlotsUsed[st.slot] = nil
		vfs.streams[st.va] = nil
		AArch64Cpu.storeU32(cpu, st.va, 0)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("fread", function(cpu: CpuState)
		local ptrLo, ptrHi = AArch64Cpu.getX(cpu, 0)
		local szLo, szHi = AArch64Cpu.getX(cpu, 1)
		local cntLo, cntHi = AArch64Cpu.getX(cpu, 2)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 3)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local elemSz = if szHi > 0 then 0xFFFFFFFF else szLo
		local elemCnt = if cntHi > 0 then 0xFFFFFFFF else cntLo
		if elemSz == 0 or elemCnt == 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		if ptrLo == 0 and ptrHi == 0 then
			st.err = true
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local totalReq = elemSz * elemCnt
		local dst = bit32.band(ptrLo, 0xFFFFFFFF)
		local got = 0
		while got < totalReq do
			local b = readOneByteFromStream(vfs, st)
			if b == nil then
				break
			end
			AArch64Cpu.storeU8(cpu, dst + got, b)
			got += 1
		end
		setRetS64(cpu, math.floor(got / elemSz))
	end)

	regSym("fwrite", function(cpu: CpuState)
		local ptrLo, ptrHi = AArch64Cpu.getX(cpu, 0)
		local szLo, szHi = AArch64Cpu.getX(cpu, 1)
		local cntLo, cntHi = AArch64Cpu.getX(cpu, 2)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 3)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			error(string.format("FAIL_CLOSED_STDIO_UNMOUNTED_STREAM: fwrite fp=0x%08X", bit32.band(fpLo, 0xFFFFFFFF)))
		end
		local entry = vfs.fds[st.fd]
		if entry == nil or entry.closed or not entry.canWrite or entry.file.readOnly then
			st.err = true
			ErrnoDefs.setErrno(cpu, if entry ~= nil and entry.file.readOnly then ErrnoDefs.EROFS else ErrnoDefs.EBADF)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local elemSz = if szHi > 0 then 0xFFFFFFFF else szLo
		local elemCnt = if cntHi > 0 then 0xFFFFFFFF else cntLo
		if elemSz == 0 or elemCnt == 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		if ptrLo == 0 and ptrHi == 0 then
			st.err = true
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		st.ungetByte = -1
		if entry.append then
			entry.pos = entry.file.size
		end
		local wrote = writeBytesToFile(entry.file, entry.pos, cpu, ptrLo, elemSz * elemCnt)
		entry.pos += wrote
		setRetS64(cpu, math.floor(wrote / elemSz))
	end)

	local function handleFseek(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		local offLo, offHi = AArch64Cpu.getX(cpu, 1)
		local whence = AArch64Cpu.getW(cpu, 2)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local entry = vfs.fds[st.fd]
		if entry == nil or entry.closed then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local off = decodeS64ToNumber(offLo, offHi)
		if whence == SEEK_CUR and st.ungetByte >= 0 then
			off -= 1
		end
		local res = lseekInternal(cpu, entry, off, whence)
		if res < 0 then
			setRetS64(cpu, -1)
			return
		end
		st.ungetByte = -1
		st.eof = false
		AArch64Cpu.setW(cpu, 0, 0)
	end
	regSym("fseek", handleFseek)
	regSym("fseeko", handleFseek)

	local function handleFtell(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local entry = vfs.fds[st.fd]
		if entry == nil or entry.closed then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local pos = entry.pos
		if st.ungetByte >= 0 and pos > 0 then
			pos -= 1
		end
		setRetS64(cpu, pos)
	end
	regSym("ftell", handleFtell)
	regSym("ftello", handleFtell)

	regSym("rewind", function(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			return
		end
		local entry = vfs.fds[st.fd]
		if entry ~= nil then
			entry.pos = 0
		end
		st.ungetByte = -1
		st.eof = false
		st.err = false
	end)

	local function handleFgetc(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local b = readOneByteFromStream(vfs, st)
		if b == nil then
			setRetS64(cpu, -1)
		else
			AArch64Cpu.setW(cpu, 0, b)
		end
	end
	regSym("fgetc", handleFgetc)
	regSym("getc", handleFgetc)

	regSym("ungetc", function(cpu: CpuState)
		local ch = AArch64Cpu.getW(cpu, 0)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 1)
		if ch == 0xFFFFFFFF then
			setRetS64(cpu, -1)
			return
		end
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil or st.ungetByte >= 0 then
			setRetS64(cpu, -1)
			return
		end
		local b = bit32.band(ch, 0xFF)
		st.ungetByte = b
		st.eof = false
		AArch64Cpu.setW(cpu, 0, b)
	end)

	regSym("fgets", function(cpu: CpuState)
		local dstLo, dstHi = AArch64Cpu.getX(cpu, 0)
		local numW = AArch64Cpu.getW(cpu, 1)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 2)
		local num = if numW >= 0x80000000 then numW - 4294967296 else numW
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil or (dstLo == 0 and dstHi == 0) or num <= 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local dst = bit32.band(dstLo, 0xFFFFFFFF)
		if num == 1 then
			AArch64Cpu.storeU8(cpu, dst, 0)
			AArch64Cpu.setX(cpu, 0, dst, 0)
			return
		end
		local wrote = 0
		while wrote < num - 1 do
			local b = readOneByteFromStream(vfs, st)
			if b == nil then
				break
			end
			AArch64Cpu.storeU8(cpu, dst + wrote, b)
			wrote += 1
			if b == 10 then -- '\n'
				break
			end
		end
		if wrote == 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		AArch64Cpu.storeU8(cpu, dst + wrote, 0)
		AArch64Cpu.setX(cpu, 0, dst, 0)
	end)

	local function handleFputc(cpu: CpuState)
		local ch = bit32.band(AArch64Cpu.getW(cpu, 0), 0xFF)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 1)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			error(string.format("FAIL_CLOSED_STDIO_UNMOUNTED_STREAM: fputc fp=0x%08X", bit32.band(fpLo, 0xFFFFFFFF)))
		end
		local entry = vfs.fds[st.fd]
		if entry == nil or entry.closed or not entry.canWrite or entry.file.readOnly then
			st.err = true
			ErrnoDefs.setErrno(cpu, if entry ~= nil and entry.file.readOnly then ErrnoDefs.EROFS else ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		st.ungetByte = -1
		if entry.append then
			entry.pos = entry.file.size
		end
		writeStringToFile(entry.file, entry.pos, string.char(ch))
		entry.pos += 1
		AArch64Cpu.setW(cpu, 0, ch)
	end
	regSym("fputc", handleFputc)
	regSym("putc", handleFputc)

	regSym("fputs", function(cpu: CpuState)
		local sLo, sHi = AArch64Cpu.getX(cpu, 0)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 1)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			error(string.format("FAIL_CLOSED_STDIO_UNMOUNTED_STREAM: fputs fp=0x%08X", bit32.band(fpLo, 0xFFFFFFFF)))
		end
		local entry = vfs.fds[st.fd]
		if entry == nil or entry.closed or not entry.canWrite or entry.file.readOnly then
			st.err = true
			ErrnoDefs.setErrno(cpu, if entry ~= nil and entry.file.readOnly then ErrnoDefs.EROFS else ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local text = ErrnoDefs.readGuestCStr(cpu, sLo, sHi, 65536) or ""
		st.ungetByte = -1
		if entry.append then
			entry.pos = entry.file.size
		end
		local wrote = writeStringToFile(entry.file, entry.pos, text)
		entry.pos += wrote
		AArch64Cpu.setW(cpu, 0, wrote)
	end)

	regSym("fflush", function(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		if fpLo == 0 and fpHi == 0 then
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("feof", function(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		local st = lookupStream(vfs, fpLo, fpHi)
		AArch64Cpu.setW(cpu, 0, if st ~= nil and st.eof then 1 else 0)
	end)

	regSym("ferror", function(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		local st = lookupStream(vfs, fpLo, fpHi)
		AArch64Cpu.setW(cpu, 0, if st ~= nil and st.err then 1 else 0)
	end)

	regSym("clearerr", function(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st ~= nil then
			st.eof = false
			st.err = false
		end
	end)

	regSym("fileno", function(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		AArch64Cpu.setW(cpu, 0, st.fd)
	end)

	regSym("setvbuf", function(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		local mode = AArch64Cpu.getW(cpu, 2)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil or mode > 2 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			setRetS64(cpu, -1)
			return
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	regSym("fprintf", function(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		local fmtLo, fmtHi = AArch64Cpu.getX(cpu, 1)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			error(string.format("FAIL_CLOSED_STDIO_UNMOUNTED_STREAM: fprintf fp=0x%08X", bit32.band(fpLo, 0xFFFFFFFF)))
		end
		local entry = vfs.fds[st.fd]
		if entry == nil or entry.closed or not entry.canWrite or entry.file.readOnly then
			st.err = true
			ErrnoDefs.setErrno(cpu, if entry ~= nil and entry.file.readOnly then ErrnoDefs.EROFS else ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local text = PosixClockEnv.formatWithFmtParse(cpu, "sprintf", fmtLo, fmtHi, 0, 0)
		st.ungetByte = -1
		if entry.append then
			entry.pos = entry.file.size
		end
		local wrote = writeStringToFile(entry.file, entry.pos, text)
		entry.pos += wrote
		AArch64Cpu.setW(cpu, 0, wrote)
	end)

	regSym("vfprintf", function(cpu: CpuState)
		local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
		local fmtLo, fmtHi = AArch64Cpu.getX(cpu, 1)
		local vaLo, vaHi = AArch64Cpu.getX(cpu, 2)
		local st = lookupStream(vfs, fpLo, fpHi)
		if st == nil then
			error(string.format("FAIL_CLOSED_STDIO_UNMOUNTED_STREAM: vfprintf fp=0x%08X", bit32.band(fpLo, 0xFFFFFFFF)))
		end
		local entry = vfs.fds[st.fd]
		if entry == nil or entry.closed or not entry.canWrite or entry.file.readOnly then
			st.err = true
			ErrnoDefs.setErrno(cpu, if entry ~= nil and entry.file.readOnly then ErrnoDefs.EROFS else ErrnoDefs.EBADF)
			setRetS64(cpu, -1)
			return
		end
		local text = PosixClockEnv.formatWithFmtParse(cpu, "vsnprintf", fmtLo, fmtHi, vaLo, vaHi)
		st.ungetByte = -1
		if entry.append then
			entry.pos = entry.file.size
		end
		local wrote = writeStringToFile(entry.file, entry.pos, text)
		entry.pos += wrote
		AArch64Cpu.setW(cpu, 0, wrote)
	end)

	-- Android NDK `AAssetManager` (`0x7FFEB000` singleton, `0x7FFEB100+` `AAsset*`)
	regSym("AAssetManager_fromJava", function(cpu: CpuState)
		AArch64Cpu.setX(cpu, 0, ErrnoDefs.AASSET_MGR_HANDLE, 0)
	end)

	regSym("AAssetManager_open", function(cpu: CpuState)
		local mgrLo, mgrHi = AArch64Cpu.getX(cpu, 0)
		local nameLo, nameHi = AArch64Cpu.getX(cpu, 1)
		if mgrHi ~= 0 or bit32.band(mgrLo, 0xFFFFFFFF) ~= ErrnoDefs.AASSET_MGR_HANDLE then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local rawName = ErrnoDefs.readGuestCStr(cpu, nameLo, nameHi, 4096)
		if rawName == nil then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local norm = Vfs.normalizePath(rawName)
		if norm == nil then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local file = vfs.files[norm]
		if file == nil and string.sub(norm, 1, 7) == "assets/" then
			file = vfs.files[string.sub(norm, 8)]
		end
		if file == nil then
			-- NEVER fabricate missing asset files!
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local slot = -1
		for s = 0, MAX_ASSET_SLOTS - 1 do
			if not vfs.assetSlotsUsed[s] then
				slot = s
				break
			end
		end
		if slot < 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local va = ErrnoDefs.AASSET_POOL_BASE + slot * ASSET_SLOT_STRIDE
		vfs.assetSlotsUsed[slot] = true
		vfs.assets[va] = {
			slot = slot,
			va = va,
			file = file,
			pos = 0,
			guestBufVa = 0,
			closed = false,
		}
		AArch64Cpu.storeU32(cpu, va, file.size)
		AArch64Cpu.setX(cpu, 0, va, 0)
	end)

	local function lookupAsset(aLo: number, aHi: number): AssetHandle?
		if aHi ~= 0 or aLo == 0 then
			return nil
		end
		local h = vfs.assets[bit32.band(aLo, 0xFFFFFFFF)]
		if h == nil or h.closed then
			return nil
		end
		return h
	end

	regSym("AAsset_read", function(cpu: CpuState)
		local aLo, aHi = AArch64Cpu.getX(cpu, 0)
		local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
		local cntLo, cntHi = AArch64Cpu.getX(cpu, 2)
		local h = lookupAsset(aLo, aHi)
		if h == nil then
			setRetS64(cpu, -1)
			return
		end
		local req = if cntHi > 0 then 0xFFFFFFFF else cntLo
		if req == 0 or h.pos >= h.file.size then
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		if bufLo == 0 and bufHi == 0 then
			setRetS64(cpu, -1)
			return
		end
		local avail = h.file.size - h.pos
		local n = if req < avail then req else avail
		local dst = bit32.band(bufLo, 0xFFFFFFFF)
		for i = 0, n - 1 do
			AArch64Cpu.storeU8(cpu, dst + i, buffer.readu8(h.file.data, h.pos + i))
		end
		h.pos += n
		AArch64Cpu.setW(cpu, 0, n)
	end)

	regSym("AAsset_seek", function(cpu: CpuState)
		local aLo, aHi = AArch64Cpu.getX(cpu, 0)
		local offLo, offHi = AArch64Cpu.getX(cpu, 1)
		local whence = AArch64Cpu.getW(cpu, 2)
		local h = lookupAsset(aLo, aHi)
		if h == nil then
			setRetS64(cpu, -1)
			return
		end
		local off = decodeS64ToNumber(offLo, offHi)
		local np = 0
		if whence == SEEK_SET then
			np = off
		elseif whence == SEEK_CUR then
			np = h.pos + off
		elseif whence == SEEK_END then
			np = h.file.size + off
		else
			setRetS64(cpu, -1)
			return
		end
		if np < 0 or np > h.file.size then
			setRetS64(cpu, -1)
			return
		end
		h.pos = np
		setRetS64(cpu, np)
	end)

	regSym("AAsset_getLength", function(cpu: CpuState)
		local aLo, aHi = AArch64Cpu.getX(cpu, 0)
		local h = lookupAsset(aLo, aHi)
		if h == nil then
			setRetS64(cpu, 0)
			return
		end
		setRetS64(cpu, h.file.size)
	end)

	regSym("AAsset_getBuffer", function(cpu: CpuState)
		local aLo, aHi = AArch64Cpu.getX(cpu, 0)
		local h = lookupAsset(aLo, aHi)
		if h == nil then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		if h.guestBufVa == 0 then
			if cpu.heap == nil then
				error("FAIL_CLOSED_AASSET_GETBUFFER_NO_HEAP")
			end
			local allocSz = if h.file.size > 0 then h.file.size else 1
			local ptr = AArch64Cpu.heapAlloc(cpu, allocSz, 16, true)
			if ptr == 0 then
				AArch64Cpu.setX(cpu, 0, 0, 0)
				return
			end
			for i = 0, h.file.size - 1 do
				AArch64Cpu.storeU8(cpu, ptr + i, buffer.readu8(h.file.data, i))
			end
			h.guestBufVa = ptr
		end
		AArch64Cpu.setX(cpu, 0, h.guestBufVa, 0)
	end)

	regSym("AAsset_isAllocated", function(cpu: CpuState)
		local aLo, aHi = AArch64Cpu.getX(cpu, 0)
		local h = lookupAsset(aLo, aHi)
		AArch64Cpu.setW(cpu, 0, if h ~= nil and h.guestBufVa ~= 0 then 1 else 0)
	end)

	regSym("AAsset_close", function(cpu: CpuState)
		local aLo, aHi = AArch64Cpu.getX(cpu, 0)
		local h = lookupAsset(aLo, aHi)
		if h == nil then
			return
		end
		if h.guestBufVa ~= 0 and cpu.heap ~= nil then
			AArch64Cpu.heapFree(cpu, h.guestBufVa, 0)
			h.guestBufVa = 0
		end
		h.closed = true
		vfs.assetSlotsUsed[h.slot] = nil
		vfs.assets[h.va] = nil
		AArch64Cpu.storeU32(cpu, h.va, 0)
	end)
end

-- Layer-2 helper: query readable bytes queued on a pipe FD (or -1 if not a readable pipe)
function Vfs.pipeReadableBytes(vfs: VfsState, fd: number): number
	local entry = vfs.fds[fd]
	if entry == nil or entry.closed or entry.pipe == nil or not entry.canRead then
		return -1
	end
	return entry.pipe.count
end

function Vfs.pipeWriteRaw(vfs: VfsState, fd: number, payload: string): number
	local entry = vfs.fds[fd]
	if entry == nil or entry.closed or entry.pipe == nil or not entry.canWrite then
		return -1
	end
	local p = entry.pipe
	if not p.readOpen then
		return -1
	end
	local space = p.cap - p.count
	local n = if #payload < space then #payload else space
	for i = 1, n do
		buffer.writeu8(p.buf, p.tail, string.byte(payload, i))
		p.tail = (p.tail + 1) % p.cap
		p.count += 1
	end
	return n
end

function Vfs.registerLayer2Handlers(
	vfs: VfsState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	local function handlePipe(cpu: CpuState, extraFlags: number)
		local arrLo, arrHi = AArch64Cpu.getX(cpu, 0)
		if arrLo == 0 and arrHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			setRetS64(cpu, -1)
			return
		end
		local dummyFile: VfsFile = {
			path = "<pipe>",
			data = buffer.create(0),
			size = 0,
			readOnly = false,
			inode = vfs.nextInode,
		}
		vfs.nextInode += 1
		local rfd = allocFd(vfs, dummyFile, bit32.bor(O_RDONLY, extraFlags))
		if rfd == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EMFILE)
			setRetS64(cpu, -1)
			return
		end
		local wfd = allocFd(vfs, dummyFile, bit32.bor(O_WRONLY, extraFlags))
		if wfd == nil then
			vfs.fds[rfd] = nil
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EMFILE)
			setRetS64(cpu, -1)
			return
		end
		local pipeRec: PipeRecord = {
			buf = buffer.create(PIPE_BUF_CAP),
			cap = PIPE_BUF_CAP,
			head = 0,
			tail = 0,
			count = 0,
			readOpen = true,
			writeOpen = true,
		}
		vfs.fds[rfd].pipe = pipeRec
		vfs.fds[rfd].pipeIsReadEnd = true
		vfs.fds[wfd].pipe = pipeRec
		vfs.fds[wfd].pipeIsReadEnd = false
		local dst = bit32.band(arrLo, 0xFFFFFFFF)
		AArch64Cpu.storeU32(cpu, dst, rfd)
		AArch64Cpu.storeU32(cpu, dst + 4, wfd)
		AArch64Cpu.setW(cpu, 0, 0)
	end

	regSym("pipe", function(cpu: CpuState)
		handlePipe(cpu, 0)
	end)
	regSym("pipe2", function(cpu: CpuState)
		local fl = AArch64Cpu.getW(cpu, 1)
		handlePipe(cpu, bit32.band(fl, O_NONBLOCK))
	end)
end

-- Opt-in Post-Layer-6 OS Tail VFS handler (`enablePostL6Tail = true` only):
--   - `nftw(const char *dirpath [X0], fn [X1], nopenfd [W2], flags [W3]) -> W0` (`0x02C4B1A0`, `libc.so`)
--     Exact POSIX fail-closed contract: NULL dirpath -> `-1` (`EFAULT`), missing directory -> `-1` (`ENOENT`),
--     existing VFS path -> fail-closed trap (never silently pretends a recursive delete succeeded).
function Vfs.registerPostL6TailHandlers(
	vfs: VfsState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	regSym("nftw", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		local rawPath = ErrnoDefs.readGuestCStr(cpu, pLo, pHi, 4096)
		if rawPath == nil then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			setRetS64(cpu, -1)
			return
		end
		local norm = Vfs.normalizePath(rawPath)
		local exists = false
		if norm ~= nil then
			if vfs.files[norm] ~= nil or vfs.writableDirs[norm] == true then
				exists = true
			else
				local pref = if norm == "/" then "/" else (norm .. "/")
				for fp in pairs(vfs.files) do
					if string.sub(fp, 1, #pref) == pref then
						exists = true
						break
					end
				end
			end
		end
		if norm == nil or not exists then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.ENOENT)
			setRetS64(cpu, -1)
			return
		end
		error("FAIL_CLOSED_NFTW_LIVE_WALK_UNSUPPORTED: " .. norm)
	end)
end

return Vfs
