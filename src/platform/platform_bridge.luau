--!strict
--!native
--!optimize 2

--[[
	src/platform/platform_bridge.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Explicit opt-in Layer-1 OS/Sync/Clock/VFS/Log bridge attached via `PlatformBridge.attach(cpu, platform)`
	using frozen `AArch64Cpu`/`UopVm`'s existing `cpu.fnTable[targetRva]` priority seam (ZERO edits to `src/vm/**`).

	Guarantees:
	  - Mounts reserved platform RW scratch pages `0x7FFE8000..0x7FFEFFFF` (32 KiB).
	  - Binds EVERY implemented Layer-1 `.plt` stub RVA + approved `.got` function-pointer slots
	    (`_ZNSt6__ndk115recursive_mutexD1Ev`, `_ZNSt6__ndk15mutexD1Ev`, `strcmp`, `strcasecmp`)
	    + synthetic cooperative ARM64 outline-atomic helper RVAs (`0x7F100000..0x7F10003F`).
	  - Binds EVERY SINGLE remaining unimplemented `[TERBATAS]` `.plt` stub RVA from `plt_manifest.luau`
	    to a deterministic fail-closed trap:
	      `FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED: sym=%s lib=%s plt=0x%08X lr=0x%08X`
	  - ZERO silent no-op stubs, ZERO synthetic VFS files, ZERO placeholders.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local ErrnoDefs = require("./errno_defs")
local PosixClockEnv = require("./posix_clock_env")
local PosixSync = require("./posix_sync")
local Vfs = require("./vfs")
local AssetVfsLoader = require("./asset_vfs_loader")
local CoopLooper = require("./coop_looper")
local DlRegistry = require("./dl_registry")
local JniEnv = require("./jni_env")
local LibcxxIostream = require("./libcxx_iostream")
local AndroidWindow = require("./android_window")
local VulkanRecorder = require("./vulkan_recorder")
local RobloxRenderAdapter = require("./roblox_render_adapter")
local FmodRecorder = require("./fmod_recorder")
local AndroidInput = require("./android_input")
local RobloxAudioInputAdapter = require("./roblox_audio_input_adapter")
local PosixRng = require("./posix_rng")
local PosixNet = require("./posix_net")
local RobloxNetworkAdapter = require("./roblox_network_adapter")
local PosixQsort = require("./posix_qsort")
local OpenSslCryptoBridge = require("./openssl_crypto_bridge")
local OpenSslBignumBridge = require("./openssl_bignum_bridge")
local YogaSelfPltTable = require("./yoga_self_plt_table")
local PltManifest = require("./plt_manifest")

type CpuState = AArch64Cpu.CpuState
type UopVmState = PosixClockEnv.UopVmState
export type ClockEnvConfig = PosixClockEnv.ClockEnvConfig
export type ClockEnvState = PosixClockEnv.ClockEnvState
export type SyncState = PosixSync.SyncState
export type VfsState = Vfs.VfsState
export type PackEntryInput = AssetVfsLoader.PackEntryInput
export type PackMountSummary = AssetVfsLoader.PackMountSummary
export type AndroidConfigParams = CoopLooper.AndroidConfigParams
export type CoopLooperState = CoopLooper.CoopLooperState
export type DlState = DlRegistry.DlState
export type JniConfig = JniEnv.JniConfig
export type JniState = JniEnv.JniState
export type LibcxxIoState = LibcxxIostream.LibcxxIoState
export type AndroidWindowState = AndroidWindow.AndroidWindowState
export type VulkanState = VulkanRecorder.VulkanState
export type FmodState = FmodRecorder.FmodState
export type AndroidInputState = AndroidInput.AndroidInputState
export type RngConfig = PosixRng.RngConfig
export type RngState = PosixRng.RngState
export type NetConfig = PosixNet.NetConfig
export type NetState = PosixNet.NetState
export type QsortState = PosixQsort.QsortState
export type CryptoState = OpenSslCryptoBridge.CryptoState
export type BignumState = OpenSslBignumBridge.BignumState

export type PlatformConfig = {
	realtimeEpochSec: number?,
	monoNsLo: number?,
	monoNsHi: number?,
	stepNs: number?,
	sysProps: { [string]: string }?,
	env: { [string]: string }?,
	logRingCap: number?,
	enableLayer2: boolean?,
	enableLayer3: boolean?,
	enableLayer4: boolean?,
	enableLayer5: boolean?,
	enableLayer6: boolean?,
	enablePostL6Tail: boolean?,
	enableS47Unwind: boolean?,
	enableS51Jni: boolean?,
	enableS52Qsort: boolean?,
	enableS53Crypto: boolean?,
	enableS54Syscall: boolean?,
	enableS55Bignum: boolean?,
	enableS58YogaSelfPlt: boolean?,
	enableS60JobBarnDrain: boolean?,
	enableS61LibcxxStream: boolean?,
	androidConfig: AndroidConfigParams?,
	jniConfig: JniConfig?,
	dlLibraries: { [string]: { [string]: number } }?,
	rngConfig: RngConfig?,
	netConfig: NetConfig?,
}

export type PlatformState = {
	enableLayer2: boolean,
	enableLayer3: boolean,
	enableLayer4: boolean,
	enableLayer5: boolean,
	enableLayer6: boolean,
	enablePostL6Tail: boolean,
	enableS47Unwind: boolean,
	enableS51Jni: boolean,
	enableS52Qsort: boolean,
	enableS53Crypto: boolean,
	enableS54Syscall: boolean,
	enableS55Bignum: boolean,
	enableS58YogaSelfPlt: boolean,
	enableS60JobBarnDrain: boolean,
	enableS61LibcxxStream: boolean,
	clockEnv: ClockEnvState,
	sync: SyncState,
	vfs: VfsState,
	coopLooper: CoopLooperState?,
	dl: DlState?,
	jni: JniState?,
	libcxxIo: LibcxxIoState?,
	androidWindow: AndroidWindowState?,
	vulkan: VulkanState?,
	fmod: FmodState?,
	androidInput: AndroidInputState?,
	rng: RngState?,
	net: NetState?,
	qsort: QsortState?,
	crypto: CryptoState?,
	bignum: BignumState?,
	implementedPltBoundCount: number,
	failClosedPltBoundCount: number,
	syntheticHelperBoundCount: number,
	approvedGotBoundCount: number,
	totalBoundClosures: number,
	callCounts: { [string]: number },
	symHandlers: { [string]: (CpuState) -> () },
}

local PlatformBridge = {}

PlatformBridge.ErrnoDefs = ErrnoDefs
PlatformBridge.PosixClockEnv = PosixClockEnv
PlatformBridge.PosixSync = PosixSync
PlatformBridge.Vfs = Vfs
PlatformBridge.AssetVfsLoader = AssetVfsLoader
PlatformBridge.CoopLooper = CoopLooper
PlatformBridge.DlRegistry = DlRegistry
PlatformBridge.JniEnv = JniEnv
PlatformBridge.LibcxxIostream = LibcxxIostream
PlatformBridge.AndroidWindow = AndroidWindow
PlatformBridge.VulkanRecorder = VulkanRecorder
PlatformBridge.RobloxRenderAdapter = RobloxRenderAdapter
PlatformBridge.FmodRecorder = FmodRecorder
PlatformBridge.AndroidInput = AndroidInput
PlatformBridge.RobloxAudioInputAdapter = RobloxAudioInputAdapter
PlatformBridge.PosixRng = PosixRng
PlatformBridge.PosixNet = PosixNet
PlatformBridge.RobloxNetworkAdapter = RobloxNetworkAdapter
PlatformBridge.PosixQsort = PosixQsort
PlatformBridge.OpenSslCryptoBridge = OpenSslCryptoBridge
PlatformBridge.OpenSslBignumBridge = OpenSslBignumBridge
PlatformBridge.YogaSelfPltTable = YogaSelfPltTable
PlatformBridge.PltManifest = PltManifest

function PlatformBridge.new(config: PlatformConfig?): PlatformState
	local cfg = config or ({} :: PlatformConfig)
	local s61Stream = cfg.enableS61LibcxxStream == true
	local s60JobBarn = (cfg.enableS60JobBarnDrain == true) or s61Stream
	local s58Yoga = (cfg.enableS58YogaSelfPlt == true) or s60JobBarn
	local s55Bignum = (cfg.enableS55Bignum == true) or s58Yoga
	local s54Syscall = (cfg.enableS54Syscall == true) or s55Bignum
	local s53Crypto = (cfg.enableS53Crypto == true) or s54Syscall
	local s52Qsort = (cfg.enableS52Qsort == true) or s53Crypto
	local s51Jni = (cfg.enableS51Jni == true) or s52Qsort
	local s47Unwind = (cfg.enableS47Unwind == true) or s51Jni
	local postL6 = (cfg.enablePostL6Tail == true) or s47Unwind
	local l6 = (cfg.enableLayer6 == true) or postL6
	local l5 = (cfg.enableLayer5 == true) or l6
	local l4 = (cfg.enableLayer4 == true) or l5
	local l3 = (cfg.enableLayer3 == true) or l4
	local l2 = (cfg.enableLayer2 == true) or l3
	local clockCfg: ClockEnvConfig = {
		realtimeEpochSec = cfg.realtimeEpochSec,
		monoNsLo = cfg.monoNsLo,
		monoNsHi = cfg.monoNsHi,
		stepNs = cfg.stepNs,
		sysProps = cfg.sysProps,
		env = cfg.env,
		logRingCap = cfg.logRingCap,
	}
	local aw: AndroidWindowState? = if l4 then AndroidWindow.new() else nil
	local vk: VulkanState? = if aw ~= nil then VulkanRecorder.new(aw) else nil
	local fm: FmodState? = if l5 then FmodRecorder.new() else nil
	local ai: AndroidInputState? = if l5 then AndroidInput.new() else nil
	local rng: RngState? = if l6 then PosixRng.new(cfg.rngConfig) else nil
	local net: NetState? = if l6 then PosixNet.new(cfg.netConfig) else nil
	return {
		enableLayer2 = l2,
		enableLayer3 = l3,
		enableLayer4 = l4,
		enableLayer5 = l5,
		enableLayer6 = l6,
		enablePostL6Tail = postL6,
		enableS47Unwind = s47Unwind,
		enableS51Jni = s51Jni,
		enableS52Qsort = s52Qsort,
		enableS53Crypto = s53Crypto,
		enableS54Syscall = s54Syscall,
		enableS55Bignum = s55Bignum,
		enableS58YogaSelfPlt = s58Yoga,
		enableS60JobBarnDrain = s60JobBarn,
		enableS61LibcxxStream = s61Stream,
		clockEnv = PosixClockEnv.new(clockCfg),
		sync = PosixSync.new(),
		vfs = Vfs.new(),
		coopLooper = if l2 then CoopLooper.new(cfg.androidConfig, if postL6 then ErrnoDefs.POST_L6_MAX_COOP_STACKS else 2) else nil,
		dl = if l2 then DlRegistry.new(cfg.dlLibraries) else nil,
		jni = if l2 then JniEnv.new(cfg.jniConfig, l3, l4, l6, postL6, s51Jni) else nil,
		libcxxIo = if l2 then LibcxxIostream.new(postL6, s61Stream) else nil,
		androidWindow = aw,
		vulkan = vk,
		fmod = fm,
		androidInput = ai,
		rng = rng,
		net = net,
		qsort = if s52Qsort then PosixQsort.new() else nil,
		crypto = if s53Crypto then OpenSslCryptoBridge.new() else nil,
		bignum = if s55Bignum then OpenSslBignumBridge.new() else nil,
		implementedPltBoundCount = 0,
		failClosedPltBoundCount = 0,
		syntheticHelperBoundCount = 0,
		approvedGotBoundCount = 0,
		totalBoundClosures = 0,
		callCounts = {},
		symHandlers = {},
	}
end

function PlatformBridge.attach(cpu: CpuState, platform: PlatformState, vm: UopVmState?): PlatformState
	-- 1. Mount reserved platform RW scratch pages `0x7FFE8000..0x7FFEFFFF`
	AArch64Cpu.mountElfZeroSpan(cpu, ErrnoDefs.PLATFORM_PAGE_BASE, ErrnoDefs.PLATFORM_PAGE_SPAN, false)
	ErrnoDefs.initGuestPages(cpu)
	PosixClockEnv.materializeEnvStrings(cpu, platform.clockEnv)

	-- 2. Collect all real Layer-1 symbol handlers and synthetic helper RVAs
	local symHandlers: { [string]: (CpuState) -> () } = {}
	local synthHandlers: { [number]: (CpuState) -> () } = {}
	local callCounts = platform.callCounts

	local function regSym(sym: string, fn: (CpuState) -> ())
		symHandlers[sym] = function(c: CpuState)
			callCounts[sym] = (callCounts[sym] or 0) + 1
			fn(c)
		end
	end

	local function regRva(rva: number, fn: (CpuState) -> ())
		synthHandlers[rva] = fn
	end

	regSym("__errno", ErrnoDefs.handleErrnoPtr)
	regSym("strerror", ErrnoDefs.handleStrerror)
	regSym("strerror_r", ErrnoDefs.handleStrerrorR)
	regSym("__gnu_strerror_r", ErrnoDefs.handleGnuStrerrorR)

	PosixClockEnv.registerHandlers(platform.clockEnv, regSym)
	PosixSync.registerHandlers(platform.sync, regSym, regRva)
	Vfs.registerHandlers(platform.vfs, regSym)

	-- 2b. Optional Layer-2 cooperative lifecycle, dlopen/dlsym, JNI & Domain-11 libc++ registration
	if platform.enableLayer2 then
		AArch64Cpu.mountElfZeroSpan(cpu, ErrnoDefs.L2_PAGE_BASE, ErrnoDefs.L2_PAGE_SPAN, false)
		Vfs.registerLayer2Handlers(platform.vfs, regSym)
		if platform.coopLooper ~= nil then
			CoopLooper.registerLayer2Handlers(platform.coopLooper, platform.sync, platform.vfs, regSym)
		end
		if platform.dl ~= nil then
			DlRegistry.registerLayer2Handlers(platform.dl, regSym)
		end
		if platform.jni ~= nil then
			JniEnv.initGuestTables(cpu, platform.jni, regRva)
		end
		if platform.libcxxIo ~= nil then
			LibcxxIostream.initGuestCells(cpu)
			LibcxxIostream.registerLayer2Handlers(platform.libcxxIo, regSym)
		end
	end

	-- 2c. Optional Layer-3 `_setjmp` / `malloc_usable_size` extensions (opt-in only; Layer 1/2 unchanged)
	if platform.enableLayer3 then
		PosixClockEnv.registerLayer3Handlers(platform.clockEnv, regSym)
	end

	-- 2d. Optional Layer-4 ANativeWindow/AHardwareBuffer, libvulkan.so recorder & self-PLT `Entry` -> 0x016FA2C0
	if platform.enableLayer4 then
		if platform.androidWindow ~= nil then
			AndroidWindow.registerLayer4Handlers(platform.androidWindow, regSym)
		end
		if platform.vulkan ~= nil and platform.dl ~= nil then
			VulkanRecorder.registerLayer4Handlers(platform.vulkan, platform.dl, regRva)
		end
		regSym("Entry", function(c: CpuState)
			AArch64Cpu.tailCallIndirect(c, 0x016FA2C0, 0)
		end)
		-- Opt-in Layer-4 Android Bionic `_SC_PAGE_SIZE (40)` & `_SC_PHYS_PAGES (98)` extension
		-- (used by Sky's `dlmalloc` mspace init `0x0298FF84` & memory diagnostics `0x02A46E18`; Layer 1-3 untouched).
		local prevSysconf = symHandlers["sysconf"]
		regSym("sysconf", function(c: CpuState)
			local name = AArch64Cpu.getW(c, 0)
			if name == 40 then
				AArch64Cpu.setX(c, 0, 4096, 0)
			elseif name == 98 then
				AArch64Cpu.setX(c, 0, 1048576, 0)
			elseif prevSysconf ~= nil then
				-- Undo double-increment since prevSysconf wraps callCounts["sysconf"]
				callCounts["sysconf"] = (callCounts["sysconf"] or 1) - 1
				prevSysconf(c)
			end
		end)
		-- Opt-in Layer-4 C++11 §30.3.1.6 `std::thread::hardware_concurrency()` -> `0` (not computable /
		-- single-threaded Luau sandbox, letting Sky `0x02A4BF5C` take its built-in 1-core fallback without
		-- opening `/sys/devices/system/cpu` via unimplemented `libc++_shared.so` `std::ifstream`; Layer 2-3 untouched).
		regSym("_ZNSt6__ndk16thread20hardware_concurrencyEv", function(c: CpuState)
			AArch64Cpu.setW(c, 0, 0)
		end)
	end

	-- 2e. Optional Layer-5 FMOD/FMOD::Studio (127 PLTs), AInputQueue (6 PLTs -> 48/48 libandroid.so) & Bionic LP64 mallinfo
	if platform.enableLayer5 then
		PosixClockEnv.registerLayer5Handlers(platform.clockEnv, regSym)
		if platform.fmod ~= nil then
			FmodRecorder.registerLayer5Handlers(platform.fmod, regSym, regRva)
		end
		if platform.androidInput ~= nil then
			AndroidInput.registerLayer5Handlers(platform.androidInput, platform.coopLooper, regSym)
		end
	end

	-- 2f. Optional Layer-6 Deterministic RNG/Entropy (6 PLTs) & Domain-10 POSIX Socket/DNS (26 PLTs)
	-- Strictly opt-in (`enableLayer6 = true`) with dedicated guest pages `0x7F102000..0x7F103FFF` so L1..5 pages never shift.
	if platform.enableLayer6 then
		AArch64Cpu.mountElfZeroSpan(cpu, ErrnoDefs.L6_PAGE_BASE, ErrnoDefs.L6_PAGE_SPAN, false)
		ErrnoDefs.initLayer6GuestPages(cpu)
		ErrnoDefs.registerLayer6StrerrorHandlers(regSym)
		if platform.rng ~= nil then
			PosixRng.registerLayer6Handlers(platform.rng, regSym)
		end
		if platform.net ~= nil then
			PosixNet.registerLayer6Handlers(platform.net, platform.vfs, symHandlers, callCounts, regSym)
		end
	end

	-- 2g. Optional Post-Layer-6 OS Tail (`enablePostL6Tail = true`, default false so L6 387/386 stays unchanged)
	if platform.enablePostL6Tail then
		AArch64Cpu.mountElfZeroSpan(cpu, ErrnoDefs.POST_L6_COOP_STACK_BASE, ErrnoDefs.POST_L6_COOP_STACK_SPAN, false)
		PosixSync.registerPostL6TailHandlers(platform.sync, regSym)
		PosixClockEnv.registerPostL6TailHandlers(platform.clockEnv, regSym)
		Vfs.registerPostL6TailHandlers(platform.vfs, regSym)
		if platform.libcxxIo ~= nil then
			LibcxxIostream.initPostL6Relocations(cpu, platform.libcxxIo, regRva)
		end
	end

	-- 2h. Optional Session 47 Non-Local Jump Bridge (`enableS47Unwind = true`, default false so PostL6Tail 393/380 stays unchanged)
	if platform.enableS47Unwind then
		PosixClockEnv.registerS47UnwindHandlers(platform.clockEnv, cpu, vm, symHandlers, regSym)
	end

	-- 2i. Optional Session 52 Deterministic `PLT<qsort>` Bridge (`enableS52Qsort = true`, default false so S51 395/378 stays unchanged)
	if platform.enableS52Qsort and platform.qsort ~= nil then
		PosixQsort.registerS52Handlers(platform.qsort, regSym)
	end

	-- 2j. Optional Session 53 OpenSSL ARMv8 Crypto Bridge (`enableS53Crypto = true`, default false so S52 396/377 stays unchanged)
	if platform.enableS53Crypto and platform.crypto ~= nil then
		OpenSslCryptoBridge.registerHandlers(platform.crypto, regSym, regRva)
	end

	-- 2k. Optional Session 54 Deterministic `PLT<syscall>` (`__NR_getrandom=278`) Bridge (`enableS54Syscall = true`, default false so S53 404/369 stays unchanged)
	if platform.enableS54Syscall and platform.rng ~= nil then
		PosixRng.registerS54SyscallHandlers(platform.rng, regSym)
	end

	-- 2l. Optional Session 55 OpenSSL BIGNUM `PLT<bn_mul_mont>` (`0x02C4DA20`) Bridge (`enableS55Bignum = true`, default false so S54 405/368 stays unchanged)
	if platform.enableS55Bignum and platform.bignum ~= nil then
		OpenSslBignumBridge.registerHandlers(platform.bignum, regSym)
	end

	-- 2m. Optional Session 58 Meta Yoga `133/133` Self-PLT Forwarding (`enableS58YogaSelfPlt = true`, default false so S55..S57 406/367 stays unchanged)
	if platform.enableS58YogaSelfPlt then
		YogaSelfPltTable.registerS58YogaHandlers(regSym)
	end

	-- 2n. Optional Session 60 Cooperative JobBarn Worker Priming & CondVar Draining (`enableS60JobBarnDrain = true`, default false)
	if platform.enableS60JobBarnDrain and platform.coopLooper ~= nil then
		AArch64Cpu.mountElfZeroSpan(cpu, ErrnoDefs.S60_WORKER_STACK_BASE, ErrnoDefs.S60_WORKER_STACK_SPAN, false)
		CoopLooper.registerS60JobBarnHandlers(platform.coopLooper, platform.sync, symHandlers, regSym)
	end

	-- 2o. Optional Session 61 libc++ `basic_stringstream`/`basic_stringbuf`/`ctype<char>` ABI tables (`enableS61LibcxxStream = true`, default false)
	if platform.enableS61LibcxxStream and platform.libcxxIo ~= nil then
		LibcxxIostream.initS61LibcxxStreamRelocations(cpu, regRva)
	end

	platform.symHandlers = symHandlers

	-- 3. Bind ALL 773 [TERBATAS] `.plt` stub RVAs: either real Layer-1 handler or fail-closed trap
	local implCount = 0
	local trapCount = 0
	local entries = PltManifest.TERBATAS_PLT
	for i = 1, #entries do
		local entry = entries[i]
		local pltRva = entry.rva
		local sym = entry.sym
		local lib = entry.lib
		local handler = symHandlers[sym]
		if handler ~= nil then
			AArch64Cpu.registerFunction(cpu, pltRva, handler)
			implCount += 1
		else
			AArch64Cpu.registerFunction(cpu, pltRva, function(c: CpuState)
				local lrLo, _ = AArch64Cpu.getX(c, 30)
				error(
					string.format(
						"FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED: sym=%s lib=%s plt=0x%08X lr=0x%08X",
						sym,
						lib,
						pltRva,
						bit32.band(lrLo, 0xFFFFFFFF)
					)
				)
			end)
			trapCount += 1
		end
	end

	-- 4. Bind approved `.got` function-pointer targets (`strcmp`, `strcasecmp`, mutex/recursive_mutex dtors)
	local gotCount = 0
	local gotSlots = PltManifest.APPROVED_GOT_SLOTS
	for i = 1, #gotSlots do
		local g = gotSlots[i]
		local pltRva = g.pltRva
		local sym = g.sym
		if cpu.fnTable[pltRva] == nil then
			if sym == "strcmp" then
				AArch64Cpu.registerFunction(cpu, pltRva, function(c: CpuState)
					AArch64Cpu.callLibcPure(c, "strcmp")
				end)
			elseif sym == "strcasecmp" then
				AArch64Cpu.registerFunction(cpu, pltRva, function(c: CpuState)
					AArch64Cpu.callV8FmtHle(c, "strcasecmp")
				end)
			else
				local h = symHandlers[sym]
				if h == nil then
					error("FAIL_CLOSED_APPROVED_GOT_NO_HANDLER: " .. sym)
				end
				AArch64Cpu.registerFunction(cpu, pltRva, h)
			end
		end
		gotCount += 1
	end

	-- 5. Bind synthetic cooperative ARM64 outline-atomic helper RVAs (`0x7F100000..0x7F10003F`)
	local synthCount = 0
	for rva, fn in pairs(synthHandlers) do
		AArch64Cpu.registerFunction(cpu, rva, fn)
		synthCount += 1
	end

	platform.implementedPltBoundCount = implCount
	platform.failClosedPltBoundCount = trapCount
	platform.approvedGotBoundCount = gotCount
	platform.syntheticHelperBoundCount = synthCount
	platform.totalBoundClosures = implCount + trapCount + synthCount + 2

	return platform
end

function PlatformBridge.callSymbol(cpu: CpuState, platform: PlatformState, sym: string)
	local pltRva = PltManifest.BY_SYM[sym]
	if pltRva ~= nil then
		local fn = cpu.fnTable[pltRva]
		if fn ~= nil then
			fn(cpu)
			return
		end
	end
	local direct = platform.symHandlers[sym]
	if direct ~= nil then
		direct(cpu)
		return
	end
	error("FAIL_CLOSED_PLATFORM_UNKNOWN_SYMBOL: " .. sym)
end

return PlatformBridge
