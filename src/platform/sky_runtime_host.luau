--!strict
--!native
--!optimize 2

--[[
	src/platform/sky_runtime_host.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Unified Scenario B Layer-6 pure-Luau multi-frame runtime host orchestrating:
	  - `Memory` + `AArch64Cpu` + `UopVm` + `PlatformBridge` (`enableLayer6 = true`: `387/386` `.plt`,
	    `22/234` JNI, `95` Vulkan procs, `127/127` FMOD, `48/48` `libandroid.so`, `26/26` Domain-10
	    socket PLTs, `6/6` RNG/entropy PLTs).
	  - `AssetVfsLoader` (fail-closed `0`-archive default; accepts user-supplied `SKYVFS01` packs).
	  - Real-binary `GameApp::GameApp` (`0x00CF8F58`) -> `GameApp::Init` (`0x00CF8570`) ->
	    `GameApp::Run` (`0x00CF49AC`) multi-frame fixed-timestep `Update(dt)` orchestration:
	      * `WorkerMgr::Pump` (`0x00CF94EC`) + `AInputQueue` event draining (`0x00CE0E0C`),
	      * Frame-0 active startup (`SkyProgram` vtable `+0x10` `0x00CE2AB0`),
	      * Per-frame active fixed-timestep tick (`GameApp::Tick` `0x00CF6004` with `120/200/300/400 Hz`
	        subdivision -> `SkyProgram::Update` `0x00CE3564` -> `[SkyProgram + 0xBA0]` `Game` vtable `+0x30`),
	      * Backgrounded tick (`SkyProgram::BgTick` `0x00CE303C` -> `Game` vtable `+0x38`),
	      * Per-frame flushing of all 4 deterministic streams (`"SKYVK001"`, `"SKYAUD01"`, `"SKYINP01"`,
	        `"SKYNET01"`) into dependency-injected `RobloxRenderAdapter`, `RobloxAudioInputAdapter`, and
	        `RobloxNetworkAdapter` sinks.

	Permanent Scenario B Lock:
	  - ZERO direct Roblox globals (`game`, `workspace`, `Instance`, `CFrame`, `Vector3`, `Color3`,
	    `Enum`, `task`); live Studio wiring lives strictly under `studio/`.
	  - `custom_gpu_shaders_available = false` (`[TERBATAS]`) and `custom_fmod_dsp_available = false`
	    (`[TERBATAS]`); empty/offline streams emit `0` meshes, `0` images, `0` AudioPlayers, and `0`
	    outbound network requests.
]]

local Memory = require("../vm/memory")
local AArch64Cpu = require("../vm/aarch64_cpu")
local UopVm = require("../vm/aarch64_uop_vm")
local PlatformBridge = require("./platform_bridge")
local ErrnoDefs = require("./errno_defs")
local AssetVfsLoader = require("./asset_vfs_loader")
local JniEnv = require("./jni_env")
local VulkanRecorder = require("./vulkan_recorder")
local FmodRecorder = require("./fmod_recorder")
local AndroidInput = require("./android_input")
local PosixNet = require("./posix_net")
local RobloxRenderAdapter = require("./roblox_render_adapter")
local RobloxAudioInputAdapter = require("./roblox_audio_input_adapter")
local RobloxNetworkAdapter = require("./roblox_network_adapter")

type CpuState = AArch64Cpu.CpuState
type VmState = UopVm.UopVmState
type UopImage = UopVm.UopImage
type PlatformState = PlatformBridge.PlatformState
type PlatformConfig = PlatformBridge.PlatformConfig
type PackMountSummary = AssetVfsLoader.PackMountSummary
type RobloxRenderSink = RobloxRenderAdapter.RobloxRenderSink
type RobloxAudioInputSink = RobloxAudioInputAdapter.RobloxAudioInputSink
type NetworkTransportSink = RobloxNetworkAdapter.NetworkTransportSink
type HostInputDescriptor = RobloxAudioInputAdapter.HostInputDescriptor

export type HostConfig = {
	arenaBase: number?,
	arenaTotal: number?,
	spInit: number?,
	heapBase: number?,
	heapSize: number?,
	vmStepBudget: number?,
	platformConfig: PlatformConfig?,
	images: { UopImage }?,
	prepareCpu: ((CpuState) -> ())?,
	unprotectElfRwSpan: boolean?,
	skyVfsPack: buffer?,
	skyVfsPacks: { buffer }?,
	renderSink: RobloxRenderSink?,
	audioSink: RobloxAudioInputSink?,
	audioEventAssetMap: { [number]: string }?,
	networkSink: NetworkTransportSink?,
}

export type StreamFlushReport = {
	vkStreamBytes: number,
	audStreamBytes: number,
	inpStreamBytes: number,
	netStreamBytes: number,
	meshesCreated: number,
	imagesCreated: number,
	audioPlayersCreated: number,
	netOfflineRejected: number,
	netHttpEmitted: number,
	netRemoteEmitted: number,
	customGpuShadersAvailable: boolean,
	customFmodDspAvailable: boolean,
}

export type FrameStepReport = {
	frameIndex: number,
	dtSeconds: number,
	backgrounded: boolean,
	workerPumpExecuted: boolean,
	inputEventsDrained: number,
	tickExecuted: boolean,
	streams: StreamFlushReport,
}

export type HostState = {
	mem: Memory.LinearMemory,
	cpu: CpuState,
	vm: VmState,
	platform: PlatformState,
	arenaBase: number,
	spInit: number,
	stepBudget: number,
	packSummary: PackMountSummary?,
	appVa: number,
	gameAppVa: number,
	skyProgramVa: number,
	inputQueueVa: number,
	backgrounded: boolean,
	frameIndex: number,
	renderSink: RobloxRenderSink?,
	audioSink: RobloxAudioInputSink?,
	audioEventAssetMap: { [number]: string }?,
	networkSink: NetworkTransportSink?,
	customGpuShadersAvailable: boolean,
	customFmodDspAvailable: boolean,
}

local DEFAULT_ARENA_BASE = 0x60000000
local DEFAULT_ARENA_TOTAL = 0x00400000
local DEFAULT_SP_INIT = 0x603F8000
local DEFAULT_HEAP_BASE = 0x68000000
local DEFAULT_HEAP_SIZE = 0x02000000
local DEFAULT_STEP_BUDGET = 20000000
local SENTINEL_LR = 0x7FFF0000

local RVA_INIT_LOGGER = 0x00CE2604
local RVA_PROCESS_INPUT = 0x00CE0E0C
local RVA_SKYPROGRAM_V10 = 0x00CE2AB0
local RVA_SKYPROGRAM_BGTICK = 0x00CE303C
local RVA_SKYPROGRAM_UPDATE = 0x00CE3564
local RVA_GAMEAPP_RUN = 0x00CF49AC
local RVA_GAMEAPP_TICK = 0x00CF6004
local RVA_GAMEAPP_INIT = 0x00CF8570
local RVA_GAMEAPP_CTOR = 0x00CF8F58
local RVA_WORKER_PUMP = 0x00CF94EC

local SkyRuntimeHost = {}

SkyRuntimeHost.RVA_INIT_LOGGER = RVA_INIT_LOGGER
SkyRuntimeHost.RVA_PROCESS_INPUT = RVA_PROCESS_INPUT
SkyRuntimeHost.RVA_SKYPROGRAM_V10 = RVA_SKYPROGRAM_V10
SkyRuntimeHost.RVA_SKYPROGRAM_BGTICK = RVA_SKYPROGRAM_BGTICK
SkyRuntimeHost.RVA_SKYPROGRAM_UPDATE = RVA_SKYPROGRAM_UPDATE
SkyRuntimeHost.RVA_GAMEAPP_RUN = RVA_GAMEAPP_RUN
SkyRuntimeHost.RVA_GAMEAPP_TICK = RVA_GAMEAPP_TICK
SkyRuntimeHost.RVA_GAMEAPP_INIT = RVA_GAMEAPP_INIT
SkyRuntimeHost.RVA_GAMEAPP_CTOR = RVA_GAMEAPP_CTOR
SkyRuntimeHost.RVA_WORKER_PUMP = RVA_WORKER_PUMP

local function isFinitePositive(v: number): boolean
	return v == v and v ~= math.huge and v ~= -math.huge and v > 0
end

function SkyRuntimeHost.new(config: HostConfig?): HostState
	local cfg: HostConfig = config or {}
	local arenaBase = cfg.arenaBase or DEFAULT_ARENA_BASE
	local arenaTotal = cfg.arenaTotal or DEFAULT_ARENA_TOTAL
	local spInit = cfg.spInit or (arenaBase + (DEFAULT_SP_INIT - DEFAULT_ARENA_BASE))
	local heapBase = cfg.heapBase or DEFAULT_HEAP_BASE
	local heapSize = cfg.heapSize or DEFAULT_HEAP_SIZE
	local stepBudget = cfg.vmStepBudget or DEFAULT_STEP_BUDGET

	local mem = Memory.createLinear(arenaTotal, 0, spInit - arenaBase)
	local cpu = AArch64Cpu.create(mem, spInit, 0, arenaBase)
	AArch64Cpu.enableHeap(cpu, heapSize, heapBase)
	if cfg.prepareCpu ~= nil then
		cfg.prepareCpu(cpu)
	end
	local vm = UopVm.create(stepBudget)

	local imgs = cfg.images
	if imgs ~= nil and #imgs > 0 then
		UopVm.mountImagesBatch(vm, cpu, imgs, true)
		assert(vm.elfPageConflicts == 0, "FAIL_CLOSED_HOST_ELF_PAGE_CONFLICT")
	end
	if cfg.unprotectElfRwSpan == true then
		for pageRva = 0x02DFA000, 0x037C9000, 0x1000 do
			if cpu.elfPages[pageRva] ~= nil then
				cpu.elfReadOnlyPages[pageRva] = nil
			elseif pageRva >= 0x03087000 then
				AArch64Cpu.mountElfZeroSpan(cpu, pageRva, 0x1000, false)
			end
		end
	end
	UopVm.attachToCpu(vm, cpu)

	local pCfg: PlatformConfig = if cfg.platformConfig ~= nil
		then table.clone(cfg.platformConfig)
		else ({} :: PlatformConfig)
	pCfg.enableLayer6 = true
	local platform = PlatformBridge.new(pCfg)
	PlatformBridge.attach(cpu, platform, vm)
	if platform.jni ~= nil then
		JniEnv.initActivityStruct(cpu, platform.jni)
	end

	local packSummary: PackMountSummary? = nil
	if cfg.skyVfsPacks ~= nil and #cfg.skyVfsPacks > 0 then
		if cfg.skyVfsPack ~= nil then
			local allPacks = table.clone(cfg.skyVfsPacks)
			table.insert(allPacks, 1, cfg.skyVfsPack)
			packSummary = AssetVfsLoader.parseAndMountPacks(platform.vfs, allPacks)
		else
			packSummary = AssetVfsLoader.parseAndMountPacks(platform.vfs, cfg.skyVfsPacks)
		end
	elseif cfg.skyVfsPack ~= nil then
		packSummary = AssetVfsLoader.parseAndMountPack(platform.vfs, cfg.skyVfsPack)
	end

	return {
		mem = mem,
		cpu = cpu,
		vm = vm,
		platform = platform,
		arenaBase = arenaBase,
		spInit = spInit,
		stepBudget = stepBudget,
		packSummary = packSummary,
		appVa = 0,
		gameAppVa = 0,
		skyProgramVa = 0,
		inputQueueVa = 0,
		backgrounded = false,
		frameIndex = 0,
		renderSink = cfg.renderSink,
		audioSink = cfg.audioSink,
		audioEventAssetMap = cfg.audioEventAssetMap,
		networkSink = cfg.networkSink,
		customGpuShadersAvailable = false,
		customFmodDspAvailable = false,
	}
end

local function hasGuestFn(host: HostState, rva: number): boolean
	return host.cpu.fnTable[rva] ~= nil or UopVm.hasFunction(host.vm, rva)
end

function SkyRuntimeHost.execGuest(
	host: HostState,
	rva: number,
	a0: number?,
	a1: number?,
	a2: number?,
	a3: number?,
	maxSteps: number?
)
	local cpu = host.cpu
	AArch64Cpu.resetRegisters(cpu, host.spInit, 0)
	AArch64Cpu.setX(cpu, 30, SENTINEL_LR, 0)
	if a0 ~= nil then
		AArch64Cpu.setX(cpu, 0, bit32.band(a0, 0xFFFFFFFF), 0)
	end
	if a1 ~= nil then
		AArch64Cpu.setX(cpu, 1, bit32.band(a1, 0xFFFFFFFF), 0)
	end
	if a2 ~= nil then
		AArch64Cpu.setX(cpu, 2, bit32.band(a2, 0xFFFFFFFF), 0)
	end
	if a3 ~= nil then
		AArch64Cpu.setX(cpu, 3, bit32.band(a3, 0xFFFFFFFF), 0)
	end
	local fn = cpu.fnTable[rva]
	if fn ~= nil then
		fn(cpu)
	else
		UopVm.execute(host.vm, cpu, rva, maxSteps or host.stepBudget)
	end
end

function SkyRuntimeHost.bootstrapGameApp(
	host: HostState,
	appVa: number,
	gaVa: number,
	pipeVa: number
): number
	local cpu = host.cpu
	local plat = host.platform
	SkyRuntimeHost.execGuest(host, RVA_INIT_LOGGER)
	AArch64Cpu.storeU64(cpu, appVa + 0x18, ErrnoDefs.ANATIVE_ACTIVITY_VA, 0)

	AArch64Cpu.setX(cpu, 0, appVa + 0x68, 0)
	AArch64Cpu.setX(cpu, 1, 0, 0)
	PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_init")

	AArch64Cpu.setX(cpu, 0, appVa + 0x90, 0)
	AArch64Cpu.setX(cpu, 1, 0, 0)
	PlatformBridge.callSymbol(cpu, plat, "pthread_cond_init")

	AArch64Cpu.setX(cpu, 0, pipeVa, 0)
	PlatformBridge.callSymbol(cpu, plat, "pipe")
	local rfd = AArch64Cpu.loadU32(cpu, pipeVa)
	local wfd = AArch64Cpu.loadU32(cpu, pipeVa + 4)
	AArch64Cpu.storeU32(cpu, appVa + 0xC0, rfd)
	AArch64Cpu.storeU32(cpu, appVa + 0xC4, wfd)

	SkyRuntimeHost.execGuest(host, RVA_GAMEAPP_CTOR, gaVa)
	SkyRuntimeHost.execGuest(host, RVA_GAMEAPP_INIT, gaVa, appVa)

	local skyProgLo, _ = AArch64Cpu.loadU64(cpu, gaVa + 0x18)
	assert(skyProgLo ~= 0, "FAIL_CLOSED_HOST_SKYPROGRAM_NULL")
	host.appVa = appVa
	host.gameAppVa = gaVa
	host.skyProgramVa = skyProgLo
	return skyProgLo
end

function SkyRuntimeHost.attachInputQueue(host: HostState, onInputCallbackRva: number): number
	local ai = host.platform.androidInput
	if ai == nil then
		error("FAIL_CLOSED_HOST_NO_LAYER5_INPUT")
	end
	local qVa = AndroidInput.createQueue(ai)
	host.inputQueueVa = qVa
	if host.appVa ~= 0 then
		AArch64Cpu.storeU64(host.cpu, host.appVa + 0x40, qVa, 0)
		AArch64Cpu.storeU64(host.cpu, host.appVa + 0x10, onInputCallbackRva, 0)
	end
	return qVa
end

function SkyRuntimeHost.pushHostInput(host: HostState, desc: HostInputDescriptor): number
	local ai = host.platform.androidInput
	if ai == nil or host.inputQueueVa == 0 then
		return 0
	end
	local tr = RobloxAudioInputAdapter.translateHostInput(desc)
	local evType = if desc.inputType == "Keyboard" then AndroidInput.AINPUT_EVENT_TYPE_KEY else AndroidInput.AINPUT_EVENT_TYPE_MOTION
	local codeOrAction = tr.androidAction
	local keyOrPtr = tr.codeOrPointer
	return AndroidInput.enqueueEvent(
		ai,
		host.cpu,
		host.inputQueueVa,
		evType,
		codeOrAction,
		keyOrPtr,
		tr.xBits,
		tr.yBits,
		false
	)
end

function SkyRuntimeHost.flushAllStreams(host: HostState): StreamFlushReport
	local plat = host.platform
	local vkBytes = 0
	local meshesCreated = 0
	local imagesCreated = 0
	if plat.vulkan ~= nil then
		local vkBuf = VulkanRecorder.serializeStream(plat.vulkan)
		vkBytes = buffer.len(vkBuf)
		local frameInput = VulkanRecorder.extractFrameInput(plat.vulkan)
		if host.renderSink ~= nil then
			RobloxRenderAdapter.translateFrame(host.renderSink, frameInput)
			meshesCreated = #frameInput.meshes
			imagesCreated = #frameInput.images
		else
			local headless = RobloxRenderAdapter.newHeadlessSink()
			RobloxRenderAdapter.translateFrame(headless.sink, frameInput)
			meshesCreated = headless.meshCount
			imagesCreated = headless.imageCount
		end
	end

	local audBytes = 0
	local audioPlayersCreated = 0
	if plat.fmod ~= nil then
		local audBuf = FmodRecorder.serializeStream(plat.fmod)
		audBytes = buffer.len(audBuf)
		if host.audioSink ~= nil then
			local audSum = RobloxAudioInputAdapter.replayAudioStream(audBuf, host.audioSink, host.audioEventAssetMap)
			audioPlayersCreated = audSum.audioPlayerCount
		else
			local headlessAud = RobloxAudioInputAdapter.newHeadlessSink()
			local audSum = RobloxAudioInputAdapter.replayAudioStream(audBuf, headlessAud.sink, host.audioEventAssetMap)
			audioPlayersCreated = audSum.audioPlayerCount
		end
	end

	local inpBytes = 0
	if plat.androidInput ~= nil then
		local inpBuf = AndroidInput.serializeStream(plat.androidInput)
		inpBytes = buffer.len(inpBuf)
	end

	local netBytes = 0
	local netOfflineRejected = 0
	local netHttpEmitted = 0
	local netRemoteEmitted = 0
	if plat.net ~= nil then
		local netBuf = PosixNet.serializeStream(plat.net)
		netBytes = buffer.len(netBuf)
		local netSum = RobloxNetworkAdapter.applyStream(netBuf, host.networkSink)
		netOfflineRejected = netSum.offlineRejectedCount
		netHttpEmitted = netSum.httpRequestsEmitted
		netRemoteEmitted = netSum.remoteEventsEmitted
	end

	return {
		vkStreamBytes = vkBytes,
		audStreamBytes = audBytes,
		inpStreamBytes = inpBytes,
		netStreamBytes = netBytes,
		meshesCreated = meshesCreated,
		imagesCreated = imagesCreated,
		audioPlayersCreated = audioPlayersCreated,
		netOfflineRejected = netOfflineRejected,
		netHttpEmitted = netHttpEmitted,
		netRemoteEmitted = netRemoteEmitted,
		customGpuShadersAvailable = false,
		customFmodDspAvailable = false,
	}
end

function SkyRuntimeHost.stepFrame(host: HostState, dtSeconds: number): FrameStepReport
	if not isFinitePositive(dtSeconds) then
		error("FAIL_CLOSED_HOST_INVALID_DT")
	end
	-- Advance deterministic monotonic clock by exact nanosecond delta
	local deltaNs = math.floor(dtSeconds * 1000000000)
	local clk = host.platform.clockEnv
	local newLo = clk.monoNsLo + deltaNs
	local carry = math.floor(newLo / 4294967296)
	clk.monoNsLo = newLo - carry * 4294967296
	clk.monoNsHi = clk.monoNsHi + carry

	local workerRan = false
	local drained = 0
	local tickRan = false

	if host.gameAppVa ~= 0 then
		local workerMgrLo, _ = AArch64Cpu.loadU64(host.cpu, host.gameAppVa + 0x20)
		if workerMgrLo ~= 0 and hasGuestFn(host, RVA_WORKER_PUMP) then
			SkyRuntimeHost.execGuest(host, RVA_WORKER_PUMP, workerMgrLo, host.gameAppVa)
			workerRan = true
		end
	end

	if host.appVa ~= 0 and host.inputQueueVa ~= 0 and host.platform.androidInput ~= nil then
		local pending = AndroidInput.pendingCount(host.platform.androidInput, host.inputQueueVa)
		if pending > 0 and hasGuestFn(host, RVA_PROCESS_INPUT) then
			SkyRuntimeHost.execGuest(host, RVA_PROCESS_INPUT, host.appVa)
			drained = pending - AndroidInput.pendingCount(host.platform.androidInput, host.inputQueueVa)
		end
	end

	if host.backgrounded then
		if host.skyProgramVa ~= 0 and hasGuestFn(host, RVA_SKYPROGRAM_BGTICK) then
			SkyRuntimeHost.execGuest(host, RVA_SKYPROGRAM_BGTICK, host.skyProgramVa)
			tickRan = true
		end
	else
		if host.gameAppVa ~= 0 and hasGuestFn(host, RVA_GAMEAPP_TICK) then
			SkyRuntimeHost.execGuest(host, RVA_GAMEAPP_TICK, host.gameAppVa)
			tickRan = true
		end
	end

	host.frameIndex += 1
	local streams = SkyRuntimeHost.flushAllStreams(host)
	return {
		frameIndex = host.frameIndex,
		dtSeconds = dtSeconds,
		backgrounded = host.backgrounded,
		workerPumpExecuted = workerRan,
		inputEventsDrained = drained,
		tickExecuted = tickRan,
		streams = streams,
	}
end

function SkyRuntimeHost.runGameAppLoop(host: HostState, maxSteps: number?)
	assert(host.gameAppVa ~= 0, "FAIL_CLOSED_HOST_GAMEAPP_NOT_BOOTSTRAPPED")
	SkyRuntimeHost.execGuest(host, RVA_GAMEAPP_RUN, host.gameAppVa, nil, nil, nil, maxSteps)
end

function SkyRuntimeHost.mountAssetPack(host: HostState, packBuf: buffer): PackMountSummary
	local sum = AssetVfsLoader.parseAndMountPack(host.platform.vfs, packBuf)
	host.packSummary = sum
	return sum
end

function SkyRuntimeHost.materializeVfsKtx(
	host: HostState,
	rawPath: string,
	allowMipDownselect: boolean?
)
	local sink = host.renderSink
	if sink == nil then
		error("FAIL_CLOSED_HOST_NO_RENDER_SINK")
	end
	local rec = host.platform.vfs.files[rawPath]
	if rec == nil then
		error("FAIL_CLOSED_HOST_VFS_ASSET_NOT_FOUND: " .. rawPath)
	end
	return RobloxRenderAdapter.uploadKtxTexture(sink, rec.data, allowMipDownselect)
end

function SkyRuntimeHost.materializeVfsMesh(
	host: HostState,
	rawPath: string,
	appearance: RobloxRenderAdapter.SurfaceAppearanceDesc?
)
	local sink = host.renderSink
	if sink == nil then
		error("FAIL_CLOSED_HOST_NO_RENDER_SINK")
	end
	local rec = host.platform.vfs.files[rawPath]
	if rec == nil then
		error("FAIL_CLOSED_HOST_VFS_ASSET_NOT_FOUND: " .. rawPath)
	end
	return RobloxRenderAdapter.uploadSkyMesh(sink, rec.data, appearance)
end

return SkyRuntimeHost
