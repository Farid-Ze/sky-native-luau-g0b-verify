--!strict
--!native
--!optimize 2

--[[
	src/platform/vulkan_recorder.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	`custom_gpu_shaders_available = false`: Roblox Luau does NOT expose custom raw SPIR-V/GLSL/HLSL
	GPU shader stages; `vkCreateShaderModule`, `vkCreateGraphicsPipelines`, and `vkCreateComputePipelines`
	are explicitly recorded with `flags = 1` (`[TERBATAS]` custom-shader flag).

	Opt-in Layer-4 (`enableLayer4 = true`) deterministic Vulkan 1.1 proc dispatcher & binary command-stream
	recorder (`"SKYVK001"` + GFXReconstruct-style `META_FILL_MEMORY` `0x8001` host-visible memory capture):
	  - Strict Khronos `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr` scoping (unknown procs -> `NULL (0)`).
	  - Monotonic `HandleId`s (`1, 2, ...`) mapped to deterministic guest handles `0x7FE00000 + id * 16`.
	  - Fail-closed `FAIL_CLOSED_VK_INVALID_HANDLE` on NULL/unknown/destroyed handles.
	  - Zero fake geometry, zero synthetic assets, zero host OS/GPU calls.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")
local ErrnoDefs = require("./errno_defs")
local DlRegistry = require("./dl_registry")
local AndroidWindow = require("./android_window")
local RobloxRenderAdapter = require("./roblox_render_adapter")

type CpuState = AArch64Cpu.CpuState
type DlState = DlRegistry.DlState
type AndroidWindowState = AndroidWindow.AndroidWindowState
type FrameTranslationInput = RobloxRenderAdapter.FrameTranslationInput
type MeshUploadInput = RobloxRenderAdapter.MeshUploadInput
type ImageUploadInput = RobloxRenderAdapter.ImageUploadInput

export type VkProcEntry = {
	idx: number,
	name: string,
	scope: string, -- "global" | "instance" | "instance_and_device" | "device"
	rva: number,
}

type HandleMeta = {
	id: number,
	kind: string,
	alive: boolean,
}

type SurfaceMeta = {
	id: number,
	windowVa: number,
	width: number,
	height: number,
}

type MemoryMeta = {
	id: number,
	size: number,
	memTypeIndex: number,
	mappedVa: number,
	mappedOffset: number,
	mappedSize: number,
	isMapped: boolean,
	hostData: buffer,
}

type BufferMeta = {
	id: number,
	size: number,
	usage: number,
	boundMemId: number,
	boundOffset: number,
}

type ImageMeta = {
	id: number,
	width: number,
	height: number,
	format: number,
	usage: number,
	boundMemId: number,
	boundOffset: number,
}

type PipelineMeta = {
	id: number,
	shaderModuleId: number,
	isCompute: boolean,
}

type CmdBufMeta = {
	id: number,
	boundPipelineId: number,
	boundVertexBufId: number,
	boundVertexOffset: number,
	boundIndexBufId: number,
	boundIndexOffset: number,
	boundIndexType: number,
}

export type VulkanState = {
	androidWindow: AndroidWindowState,
	nextHandleId: number,
	handlesByVa: { [number]: HandleMeta },
	handlesById: { [number]: number },
	physDevByInstance: { [number]: number },
	surfaces: { [number]: SurfaceMeta },
	memories: { [number]: MemoryMeta },
	buffers: { [number]: BufferMeta },
	images: { [number]: ImageMeta },
	swapchainImages: { [number]: { number } },
	swapchainNextIdx: { [number]: number },
	pipelines: { [number]: PipelineMeta },
	fencesSignaled: { [number]: boolean },
	cmdBufs: { [number]: CmdBufMeta },
	nextMapArenaVa: number,
	records: { buffer },
	recordCount: number,
	rollingFnv1a: number,
	terbatasShaderCount: number,
	fillMemoryCount: number,
	drawCount: number,
	presentCount: number,
	capturedMeshes: { MeshUploadInput },
	capturedImages: { ImageUploadInput },
	lastViewportW: number?,
	lastViewportH: number?,
	lastMinDepth: number?,
	lastMaxDepth: number?,
	lastPushConstantMvp: buffer?,
	lastClearRBits: number?,
	lastClearGBits: number?,
	lastClearBBits: number?,
	lastClearABits: number?,
	lastClearDepthBits: number?,
}

local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193
local VK_API_VERSION_1_1 = 0x00401000
local VK_ERROR_INITIALIZATION_FAILED = 0xFFFFFFFD -- -3
local VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR = 1000008000
local SPIRV_MAGIC = 0x07230203
local META_FILL_MEMORY_OPCODE = 0x8001
local FLAG_TERBATAS_CUSTOM_SHADER = 1

local PROC_SPEC: { { string } } = {
	{ "vkGetInstanceProcAddr", "global" }, -- 0
	{ "vkEnumerateInstanceVersion", "global" }, -- 1
	{ "vkEnumerateInstanceExtensionProperties", "global" }, -- 2
	{ "vkEnumerateInstanceLayerProperties", "global" }, -- 3
	{ "vkCreateInstance", "global" }, -- 4
	{ "vkDestroyInstance", "instance" }, -- 5
	{ "vkEnumeratePhysicalDevices", "instance" }, -- 6
	{ "vkGetPhysicalDeviceProperties", "instance" }, -- 7
	{ "vkGetPhysicalDeviceFeatures", "instance" }, -- 8
	{ "vkGetPhysicalDeviceMemoryProperties", "instance" }, -- 9
	{ "vkGetPhysicalDeviceQueueFamilyProperties", "instance" }, -- 10
	{ "vkGetPhysicalDeviceFormatProperties", "instance" }, -- 11
	{ "vkEnumerateDeviceExtensionProperties", "instance" }, -- 12
	{ "vkCreateAndroidSurfaceKHR", "instance" }, -- 13
	{ "vkDestroySurfaceKHR", "instance" }, -- 14
	{ "vkGetPhysicalDeviceSurfaceCapabilitiesKHR", "instance" }, -- 15
	{ "vkGetPhysicalDeviceSurfaceFormatsKHR", "instance" }, -- 16
	{ "vkGetPhysicalDeviceSurfacePresentModesKHR", "instance" }, -- 17
	{ "vkGetPhysicalDeviceSurfaceSupportKHR", "instance" }, -- 18
	{ "vkCreateDevice", "instance" }, -- 19
	{ "vkGetDeviceProcAddr", "instance_and_device" }, -- 20
	{ "vkDestroyDevice", "device" }, -- 21
	{ "vkGetDeviceQueue", "device" }, -- 22
	{ "vkDeviceWaitIdle", "device" }, -- 23
	{ "vkQueueWaitIdle", "device" }, -- 24
	{ "vkCreateSwapchainKHR", "device" }, -- 25
	{ "vkDestroySwapchainKHR", "device" }, -- 26
	{ "vkGetSwapchainImagesKHR", "device" }, -- 27
	{ "vkAcquireNextImageKHR", "device" }, -- 28
	{ "vkQueuePresentKHR", "device" }, -- 29
	{ "vkAllocateMemory", "device" }, -- 30
	{ "vkFreeMemory", "device" }, -- 31
	{ "vkMapMemory", "device" }, -- 32
	{ "vkFlushMappedMemoryRanges", "device" }, -- 33
	{ "vkUnmapMemory", "device" }, -- 34
	{ "vkCreateBuffer", "device" }, -- 35
	{ "vkDestroyBuffer", "device" }, -- 36
	{ "vkGetBufferMemoryRequirements", "device" }, -- 37
	{ "vkBindBufferMemory", "device" }, -- 38
	{ "vkCreateImage", "device" }, -- 39
	{ "vkDestroyImage", "device" }, -- 40
	{ "vkGetImageMemoryRequirements", "device" }, -- 41
	{ "vkBindImageMemory", "device" }, -- 42
	{ "vkCreateImageView", "device" }, -- 43
	{ "vkDestroyImageView", "device" }, -- 44
	{ "vkCreateShaderModule", "device" }, -- 45
	{ "vkDestroyShaderModule", "device" }, -- 46
	{ "vkCreateRenderPass", "device" }, -- 47
	{ "vkDestroyRenderPass", "device" }, -- 48
	{ "vkCreateFramebuffer", "device" }, -- 49
	{ "vkDestroyFramebuffer", "device" }, -- 50
	{ "vkCreatePipelineLayout", "device" }, -- 51
	{ "vkDestroyPipelineLayout", "device" }, -- 52
	{ "vkCreateDescriptorSetLayout", "device" }, -- 53
	{ "vkDestroyDescriptorSetLayout", "device" }, -- 54
	{ "vkCreateDescriptorPool", "device" }, -- 55
	{ "vkDestroyDescriptorPool", "device" }, -- 56
	{ "vkAllocateDescriptorSets", "device" }, -- 57
	{ "vkUpdateDescriptorSets", "device" }, -- 58
	{ "vkCreateGraphicsPipelines", "device" }, -- 59
	{ "vkCreateComputePipelines", "device" }, -- 60
	{ "vkDestroyPipeline", "device" }, -- 61
	{ "vkCreateFence", "device" }, -- 62
	{ "vkDestroyFence", "device" }, -- 63
	{ "vkWaitForFences", "device" }, -- 64
	{ "vkResetFences", "device" }, -- 65
	{ "vkGetFenceStatus", "device" }, -- 66
	{ "vkCreateSemaphore", "device" }, -- 67
	{ "vkDestroySemaphore", "device" }, -- 68
	{ "vkCreateEvent", "device" }, -- 69
	{ "vkDestroyEvent", "device" }, -- 70
	{ "vkCmdSetEvent", "device" }, -- 71
	{ "vkCreateCommandPool", "device" }, -- 72
	{ "vkDestroyCommandPool", "device" }, -- 73
	{ "vkResetCommandPool", "device" }, -- 74
	{ "vkAllocateCommandBuffers", "device" }, -- 75
	{ "vkFreeCommandBuffers", "device" }, -- 76
	{ "vkBeginCommandBuffer", "device" }, -- 77
	{ "vkEndCommandBuffer", "device" }, -- 78
	{ "vkResetCommandBuffer", "device" }, -- 79
	{ "vkCmdBeginRenderPass", "device" }, -- 80
	{ "vkCmdEndRenderPass", "device" }, -- 81
	{ "vkCmdBindPipeline", "device" }, -- 82
	{ "vkCmdSetViewport", "device" }, -- 83
	{ "vkCmdSetScissor", "device" }, -- 84
	{ "vkCmdPushConstants", "device" }, -- 85
	{ "vkCmdBindVertexBuffers", "device" }, -- 86
	{ "vkCmdBindIndexBuffer", "device" }, -- 87
	{ "vkCmdBindDescriptorSets", "device" }, -- 88
	{ "vkCmdCopyBuffer", "device" }, -- 89
	{ "vkCmdCopyBufferToImage", "device" }, -- 90
	{ "vkCmdPipelineBarrier", "device" }, -- 91
	{ "vkCmdDraw", "device" }, -- 92
	{ "vkCmdDrawIndexed", "device" }, -- 93
	{ "vkQueueSubmit", "device" }, -- 94
}

local SUPPORTED_PROCS: { VkProcEntry } = {}
local PROC_BY_NAME: { [string]: VkProcEntry } = {}
for i = 1, #PROC_SPEC do
	local idx = i - 1
	local entry: VkProcEntry = {
		idx = idx,
		name = PROC_SPEC[i][1],
		scope = PROC_SPEC[i][2],
		rva = ErrnoDefs.VK_TRAMP_PAGE_BASE + idx * 4,
	}
	table.insert(SUPPORTED_PROCS, entry)
	PROC_BY_NAME[entry.name] = entry
end

local VulkanRecorder = {}

VulkanRecorder.CUSTOM_GPU_SHADERS_AVAILABLE = false
VulkanRecorder.SHADER_CLASSIFICATION = "[TERBATAS]"
VulkanRecorder.META_FILL_MEMORY_OPCODE = META_FILL_MEMORY_OPCODE
VulkanRecorder.SUPPORTED_PROCS = SUPPORTED_PROCS
VulkanRecorder.PROC_BY_NAME = PROC_BY_NAME
VulkanRecorder.SUPPORTED_PROC_COUNT = #SUPPORTED_PROCS

local function fnvByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
end

local function fnvBuf(h: number, b: buffer, len: number): number
	local c = h
	for i = 0, len - 1 do
		c = fnvByte(c, buffer.readu8(b, i))
	end
	return c
end

local function packU32s(vals: { number }): buffer
	local n = #vals
	local b = buffer.create(n * 4)
	for i = 1, n do
		buffer.writeu32(b, (i - 1) * 4, bit32.band(vals[i], 0xFFFFFFFF))
	end
	return b
end

local function appendRecord(st: VulkanState, opcode: number, flags: number, payload: buffer)
	local plen = buffer.len(payload)
	local rec = buffer.create(8 + plen)
	buffer.writeu32(rec, 0, 4 + plen)
	buffer.writeu16(rec, 4, bit32.band(opcode, 0xFFFF))
	buffer.writeu16(rec, 6, bit32.band(flags, 0xFFFF))
	if plen > 0 then
		buffer.copy(rec, 8, payload, 0, plen)
	end
	st.rollingFnv1a = fnvBuf(st.rollingFnv1a, rec, 8 + plen)
	st.recordCount += 1
	table.insert(st.records, rec)
end

local function allocHandle(st: VulkanState, kind: string): (number, number)
	local id = st.nextHandleId
	st.nextHandleId += 1
	local va = ErrnoDefs.VK_HANDLE_BASE + id * 16
	st.handlesByVa[va] = { id = id, kind = kind, alive = true }
	st.handlesById[id] = va
	return id, va
end

local function requireHandle(st: VulkanState, vaLo: number, vaHi: number, expectedKind: string): HandleMeta
	if vaHi ~= 0 or vaLo == 0 then
		error(
			string.format(
				"FAIL_CLOSED_VK_INVALID_HANDLE: expected=%s handle=0x%08X_%08X",
				expectedKind,
				vaHi,
				vaLo
			)
		)
	end
	local h = st.handlesByVa[bit32.band(vaLo, 0xFFFFFFFF)]
	if h == nil or not h.alive or h.kind ~= expectedKind then
		error(
			string.format(
				"FAIL_CLOSED_VK_INVALID_HANDLE: expected=%s handle=0x%08X_%08X",
				expectedKind,
				vaHi,
				vaLo
			)
		)
	end
	return h
end

local function destroyHandle(st: VulkanState, vaLo: number, vaHi: number, expectedKind: string): number
	if vaLo == 0 and vaHi == 0 then
		return 0
	end
	local h = requireHandle(st, vaLo, vaHi, expectedKind)
	h.alive = false
	return h.id
end

local function writeZeroBytes(cpu: CpuState, dst: number, count: number)
	for i = 0, count - 1 do
		AArch64Cpu.storeU8(cpu, dst + i, 0)
	end
end

local function writeFixedCStr(cpu: CpuState, dst: number, maxLen: number, text: string)
	local n = if #text < maxLen - 1 then #text else maxLen - 1
	for i = 1, n do
		AArch64Cpu.storeU8(cpu, dst + i - 1, string.byte(text, i))
	end
	for i = n, maxLen - 1 do
		AArch64Cpu.storeU8(cpu, dst + i, 0)
	end
end

local function captureMappedMemory(st: VulkanState, cpu: CpuState, mem: MemoryMeta, offset: number, reqSize: number)
	if not mem.isMapped then
		error("FAIL_CLOSED_VK_MEMORY_NOT_MAPPED: memId=" .. tostring(mem.id))
	end
	local actualSize = if reqSize == 0xFFFFFFFF then (mem.mappedSize - offset) else reqSize
	if offset < 0 or actualSize < 0 or offset + actualSize > mem.mappedSize then
		error(
			string.format(
				"FAIL_CLOSED_VK_MAP_RANGE_OOB: memId=%d off=%d size=%d mapped=%d",
				mem.id,
				offset,
				actualSize,
				mem.mappedSize
			)
		)
	end
	local raw = buffer.create(actualSize)
	local srcVa = mem.mappedVa + offset
	for i = 0, actualSize - 1 do
		local b = AArch64Cpu.loadU8(cpu, srcVa + i)
		buffer.writeu8(raw, i, b)
		buffer.writeu8(mem.hostData, mem.mappedOffset + offset + i, b)
	end
	local digest = fnvBuf(FNV1A_OFFSET, raw, actualSize)
	local payload = buffer.create(16 + actualSize)
	buffer.writeu32(payload, 0, mem.id)
	buffer.writeu32(payload, 4, mem.mappedOffset + offset)
	buffer.writeu32(payload, 8, actualSize)
	buffer.writeu32(payload, 12, digest)
	if actualSize > 0 then
		buffer.copy(payload, 16, raw, 0, actualSize)
	end
	appendRecord(st, META_FILL_MEMORY_OPCODE, 0, payload)
	st.fillMemoryCount += 1
end

function VulkanRecorder.new(androidWindow: AndroidWindowState): VulkanState
	return {
		androidWindow = androidWindow,
		nextHandleId = 1,
		handlesByVa = {},
		handlesById = {},
		physDevByInstance = {},
		surfaces = {},
		memories = {},
		buffers = {},
		images = {},
		swapchainImages = {},
		swapchainNextIdx = {},
		pipelines = {},
		fencesSignaled = {},
		cmdBufs = {},
		nextMapArenaVa = ErrnoDefs.VK_MAP_ARENA_BASE,
		records = {},
		recordCount = 0,
		rollingFnv1a = FNV1A_OFFSET,
		terbatasShaderCount = 0,
		fillMemoryCount = 0,
		drawCount = 0,
		presentCount = 0,
		capturedMeshes = {},
		capturedImages = {},
		lastViewportW = nil,
		lastViewportH = nil,
		lastMinDepth = nil,
		lastMaxDepth = nil,
		lastPushConstantMvp = nil,
		lastClearRBits = nil,
		lastClearGBits = nil,
		lastClearBBits = nil,
		lastClearABits = nil,
		lastClearDepthBits = nil,
	}
end

function VulkanRecorder.serializeStream(st: VulkanState): buffer
	local bodyBytes = 0
	for i = 1, #st.records do
		bodyBytes += buffer.len(st.records[i])
	end
	local out = buffer.create(16 + bodyBytes)
	-- "SKYVK001"
	buffer.writeu8(out, 0, 83)
	buffer.writeu8(out, 1, 75)
	buffer.writeu8(out, 2, 89)
	buffer.writeu8(out, 3, 86)
	buffer.writeu8(out, 4, 75)
	buffer.writeu8(out, 5, 48)
	buffer.writeu8(out, 6, 48)
	buffer.writeu8(out, 7, 49)
	buffer.writeu32(out, 8, st.recordCount)
	buffer.writeu32(out, 12, st.rollingFnv1a)
	local pos = 16
	for i = 1, #st.records do
		local r = st.records[i]
		local n = buffer.len(r)
		buffer.copy(out, pos, r, 0, n)
		pos += n
	end
	return out
end

function VulkanRecorder.extractFrameInput(st: VulkanState): FrameTranslationInput
	return {
		meshes = st.capturedMeshes,
		images = st.capturedImages,
		viewportW = st.lastViewportW,
		viewportH = st.lastViewportH,
		minDepth = st.lastMinDepth,
		maxDepth = st.lastMaxDepth,
		pushConstantMvp = st.lastPushConstantMvp,
		clearRBits = st.lastClearRBits,
		clearGBits = st.lastClearGBits,
		clearBBits = st.lastClearBBits,
		clearABits = st.lastClearABits,
		clearDepthBits = st.lastClearDepthBits,
	}
end

function VulkanRecorder.registerLayer4Handlers(
	st: VulkanState,
	dlState: DlState,
	regRva: (number, (CpuState) -> ()) -> ()
)
	-- Expose all 95 supported Vulkan 1.1 procs via `libvulkan.so` / `libvulkan.so.1` in DlRegistry
	-- (covers both `volkInitialize` -> `dlsym("vkGetInstanceProcAddr")` and `SwappyVk` direct `dlsym`).
	local vkSymMap: { [string]: number } = {}
	for i = 1, #SUPPORTED_PROCS do
		local p = SUPPORTED_PROCS[i]
		vkSymMap[p.name] = p.rva
	end
	DlRegistry.registerLibrary(dlState, "libvulkan.so", vkSymMap)
	DlRegistry.registerLibrary(dlState, "libvulkan.so.1", vkSymMap)

	local function bind(name: string, fn: (CpuState) -> ())
		local e = PROC_BY_NAME[name]
		if e == nil then
			error("FAIL_CLOSED_VK_UNKNOWN_BIND: " .. name)
		end
		regRva(e.rva, fn)
	end

	-- 0. vkGetInstanceProcAddr(VkInstance instance, const char* pName)
	bind("vkGetInstanceProcAddr", function(cpu: CpuState)
		local instLo, instHi = AArch64Cpu.getX(cpu, 0)
		local nameLo, nameHi = AArch64Cpu.getX(cpu, 1)
		local pName = ErrnoDefs.readGuestCStr(cpu, nameLo, nameHi, 256)
		if pName == nil then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local entry = PROC_BY_NAME[pName]
		if instLo == 0 and instHi == 0 then
			if entry ~= nil and entry.scope == "global" then
				AArch64Cpu.setX(cpu, 0, entry.rva, 0)
			else
				AArch64Cpu.setX(cpu, 0, 0, 0)
			end
			return
		end
		requireHandle(st, instLo, instHi, "VkInstance")
		if entry ~= nil then
			AArch64Cpu.setX(cpu, 0, entry.rva, 0)
		else
			AArch64Cpu.setX(cpu, 0, 0, 0)
		end
	end)

	-- 20. vkGetDeviceProcAddr(VkDevice device, const char* pName)
	bind("vkGetDeviceProcAddr", function(cpu: CpuState)
		local devLo, devHi = AArch64Cpu.getX(cpu, 0)
		local nameLo, nameHi = AArch64Cpu.getX(cpu, 1)
		requireHandle(st, devLo, devHi, "VkDevice")
		local pName = ErrnoDefs.readGuestCStr(cpu, nameLo, nameHi, 256)
		if pName == nil then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local entry = PROC_BY_NAME[pName]
		if entry ~= nil and (entry.scope == "device" or entry.scope == "instance_and_device") then
			AArch64Cpu.setX(cpu, 0, entry.rva, 0)
		else
			AArch64Cpu.setX(cpu, 0, 0, 0)
		end
	end)

	-- 1. vkEnumerateInstanceVersion(uint32_t* pApiVersion)
	bind("vkEnumerateInstanceVersion", function(cpu: CpuState)
		local pLo, _ = AArch64Cpu.getX(cpu, 0)
		if pLo ~= 0 then
			AArch64Cpu.storeU32(cpu, bit32.band(pLo, 0xFFFFFFFF), VK_API_VERSION_1_1)
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 2. vkEnumerateInstanceExtensionProperties
	bind("vkEnumerateInstanceExtensionProperties", function(cpu: CpuState)
		local cntLo, _ = AArch64Cpu.getX(cpu, 1)
		local propsLo, _ = AArch64Cpu.getX(cpu, 2)
		local cntVa = bit32.band(cntLo, 0xFFFFFFFF)
		local extNames: { string } = { "VK_KHR_surface", "VK_KHR_android_surface" }
		local extVers: { number } = { 25, 6 }
		if propsLo == 0 then
			AArch64Cpu.storeU32(cpu, cntVa, #extNames)
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local cap = AArch64Cpu.loadU32(cpu, cntVa)
		local n = if cap < #extNames then cap else #extNames
		local dst = bit32.band(propsLo, 0xFFFFFFFF)
		for i = 1, n do
			local base = dst + (i - 1) * 260
			writeFixedCStr(cpu, base, 256, extNames[i])
			AArch64Cpu.storeU32(cpu, base + 256, extVers[i])
		end
		AArch64Cpu.storeU32(cpu, cntVa, n)
		AArch64Cpu.setW(cpu, 0, if n < #extNames then 5 else 0) -- VK_INCOMPLETE = 5
	end)

	-- 3. vkEnumerateInstanceLayerProperties
	bind("vkEnumerateInstanceLayerProperties", function(cpu: CpuState)
		local cntLo, _ = AArch64Cpu.getX(cpu, 0)
		if cntLo ~= 0 then
			AArch64Cpu.storeU32(cpu, bit32.band(cntLo, 0xFFFFFFFF), 0)
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 4. vkCreateInstance(pCreateInfo, pAllocator, pInstance)
	bind("vkCreateInstance", function(cpu: CpuState)
		local outLo, _ = AArch64Cpu.getX(cpu, 2)
		local id, va = allocHandle(st, "VkInstance")
		AArch64Cpu.storeU64(cpu, bit32.band(outLo, 0xFFFFFFFF), va, 0)
		appendRecord(st, 4, 0, packU32s({ id, VK_API_VERSION_1_1 }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 5. vkDestroyInstance
	bind("vkDestroyInstance", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local id = destroyHandle(st, lo, hi, "VkInstance")
		appendRecord(st, 5, 0, packU32s({ id }))
	end)

	-- 6. vkEnumeratePhysicalDevices
	bind("vkEnumeratePhysicalDevices", function(cpu: CpuState)
		local instLo, instHi = AArch64Cpu.getX(cpu, 0)
		local inst = requireHandle(st, instLo, instHi, "VkInstance")
		local cntLo, _ = AArch64Cpu.getX(cpu, 1)
		local outLo, _ = AArch64Cpu.getX(cpu, 2)
		local cntVa = bit32.band(cntLo, 0xFFFFFFFF)
		if outLo == 0 then
			AArch64Cpu.storeU32(cpu, cntVa, 1)
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local physVa = st.physDevByInstance[inst.id]
		if physVa == nil then
			local _, pva = allocHandle(st, "VkPhysicalDevice")
			st.physDevByInstance[inst.id] = pva
			physVa = pva
		end
		local cap = AArch64Cpu.loadU32(cpu, cntVa)
		if cap >= 1 then
			AArch64Cpu.storeU64(cpu, bit32.band(outLo, 0xFFFFFFFF), physVa, 0)
			AArch64Cpu.storeU32(cpu, cntVa, 1)
			AArch64Cpu.setW(cpu, 0, 0)
		else
			AArch64Cpu.storeU32(cpu, cntVa, 0)
			AArch64Cpu.setW(cpu, 0, 5)
		end
	end)

	-- 7. vkGetPhysicalDeviceProperties
	bind("vkGetPhysicalDeviceProperties", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, pLo, pHi, "VkPhysicalDevice")
		local dst = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		writeZeroBytes(cpu, dst, 824)
		AArch64Cpu.storeU32(cpu, dst + 0x00, VK_API_VERSION_1_1)
		AArch64Cpu.storeU32(cpu, dst + 0x04, 1) -- driverVersion
		AArch64Cpu.storeU32(cpu, dst + 0x08, 0x5143) -- vendorID
		AArch64Cpu.storeU32(cpu, dst + 0x0C, 0x0730) -- deviceID
		AArch64Cpu.storeU32(cpu, dst + 0x10, 1) -- INTEGRATED_GPU
		writeFixedCStr(cpu, dst + 0x14, 256, "SkyVirtualVulkanGPU")
		AArch64Cpu.storeU32(cpu, dst + 0x124, 4096) -- limits.maxImageDimension2D
	end)

	-- 8. vkGetPhysicalDeviceFeatures
	bind("vkGetPhysicalDeviceFeatures", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, pLo, pHi, "VkPhysicalDevice")
		local dst = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		writeZeroBytes(cpu, dst, 220)
	end)

	-- 9. vkGetPhysicalDeviceMemoryProperties
	bind("vkGetPhysicalDeviceMemoryProperties", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, pLo, pHi, "VkPhysicalDevice")
		local dst = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		writeZeroBytes(cpu, dst, 520)
		AArch64Cpu.storeU32(cpu, dst + 0x00, 2) -- memoryTypeCount
		AArch64Cpu.storeU32(cpu, dst + 0x04, 1) -- type[0].propertyFlags = DEVICE_LOCAL
		AArch64Cpu.storeU32(cpu, dst + 0x08, 0) -- type[0].heapIndex = 0
		AArch64Cpu.storeU32(cpu, dst + 0x0C, 6) -- type[1].propertyFlags = HOST_VISIBLE|HOST_COHERENT
		AArch64Cpu.storeU32(cpu, dst + 0x10, 0) -- type[1].heapIndex = 0
		AArch64Cpu.storeU32(cpu, dst + 0x104, 1) -- memoryHeapCount
		AArch64Cpu.storeU64(cpu, dst + 0x108, 0x10000000, 0) -- 256 MiB
		AArch64Cpu.storeU32(cpu, dst + 0x110, 1) -- DEVICE_LOCAL
	end)

	-- 10. vkGetPhysicalDeviceQueueFamilyProperties
	bind("vkGetPhysicalDeviceQueueFamilyProperties", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, pLo, pHi, "VkPhysicalDevice")
		local cntVa = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		local outLo, _ = AArch64Cpu.getX(cpu, 2)
		if outLo == 0 then
			AArch64Cpu.storeU32(cpu, cntVa, 1)
			return
		end
		local dst = bit32.band(outLo, 0xFFFFFFFF)
		AArch64Cpu.storeU32(cpu, dst + 0x00, 7) -- GRAPHICS|COMPUTE|TRANSFER
		AArch64Cpu.storeU32(cpu, dst + 0x04, 1) -- queueCount
		AArch64Cpu.storeU32(cpu, dst + 0x08, 64) -- timestampValidBits
		AArch64Cpu.storeU32(cpu, dst + 0x0C, 1)
		AArch64Cpu.storeU32(cpu, dst + 0x10, 1)
		AArch64Cpu.storeU32(cpu, dst + 0x14, 1)
		AArch64Cpu.storeU32(cpu, cntVa, 1)
	end)

	-- 11. vkGetPhysicalDeviceFormatProperties
	bind("vkGetPhysicalDeviceFormatProperties", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, pLo, pHi, "VkPhysicalDevice")
		local dst = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		AArch64Cpu.storeU32(cpu, dst + 0x00, 0x1F)
		AArch64Cpu.storeU32(cpu, dst + 0x04, 0x1FFF)
		AArch64Cpu.storeU32(cpu, dst + 0x08, 0x1F)
	end)

	-- 12. vkEnumerateDeviceExtensionProperties
	bind("vkEnumerateDeviceExtensionProperties", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, pLo, pHi, "VkPhysicalDevice")
		local cntVa = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		local propsLo, _ = AArch64Cpu.getX(cpu, 3)
		if propsLo == 0 then
			AArch64Cpu.storeU32(cpu, cntVa, 1)
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local dst = bit32.band(propsLo, 0xFFFFFFFF)
		writeFixedCStr(cpu, dst, 256, "VK_KHR_swapchain")
		AArch64Cpu.storeU32(cpu, dst + 256, 70)
		AArch64Cpu.storeU32(cpu, cntVa, 1)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 13. vkCreateAndroidSurfaceKHR(inst, pCreateInfo, pAllocator, pSurface)
	-- Exact 32-byte LP64 struct: sType@+0x00 (1000008000), pNext@+0x08, flags@+0x10, window@+0x18.
	bind("vkCreateAndroidSurfaceKHR", function(cpu: CpuState)
		local instLo, instHi = AArch64Cpu.getX(cpu, 0)
		local inst = requireHandle(st, instLo, instHi, "VkInstance")
		local infoVa = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local sType = AArch64Cpu.loadU32(cpu, infoVa + 0x00)
		local winLo, winHi = AArch64Cpu.loadU64(cpu, infoVa + 0x18)
		local winRec = AndroidWindow.getLiveWindow(st.androidWindow, winLo, winHi)
		if sType ~= VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR or winRec == nil then
			AArch64Cpu.setW(cpu, 0, VK_ERROR_INITIALIZATION_FAILED)
			return
		end
		local surfId, surfVa = allocHandle(st, "VkSurfaceKHR")
		st.surfaces[surfId] = {
			id = surfId,
			windowVa = winRec.handleVa,
			width = winRec.width,
			height = winRec.height,
		}
		AArch64Cpu.storeU64(cpu, outVa, surfVa, 0)
		appendRecord(st, 13, 0, packU32s({ inst.id, surfId, winRec.width, winRec.height }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 14. vkDestroySurfaceKHR
	bind("vkDestroySurfaceKHR", function(cpu: CpuState)
		local instLo, instHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, instLo, instHi, "VkInstance")
		local sLo, sHi = AArch64Cpu.getX(cpu, 1)
		local id = destroyHandle(st, sLo, sHi, "VkSurfaceKHR")
		appendRecord(st, 14, 0, packU32s({ id }))
	end)

	-- 15. vkGetPhysicalDeviceSurfaceCapabilitiesKHR
	bind("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, pLo, pHi, "VkPhysicalDevice")
		local sLo, sHi = AArch64Cpu.getX(cpu, 1)
		local surfH = requireHandle(st, sLo, sHi, "VkSurfaceKHR")
		local sm = st.surfaces[surfH.id]
		local dst = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		AArch64Cpu.storeU32(cpu, dst + 0x00, 2) -- minImageCount
		AArch64Cpu.storeU32(cpu, dst + 0x04, 3) -- maxImageCount
		AArch64Cpu.storeU32(cpu, dst + 0x08, sm.width)
		AArch64Cpu.storeU32(cpu, dst + 0x0C, sm.height)
		AArch64Cpu.storeU32(cpu, dst + 0x10, sm.width)
		AArch64Cpu.storeU32(cpu, dst + 0x14, sm.height)
		AArch64Cpu.storeU32(cpu, dst + 0x18, sm.width)
		AArch64Cpu.storeU32(cpu, dst + 0x1C, sm.height)
		AArch64Cpu.storeU32(cpu, dst + 0x20, 1) -- maxImageArrayLayers
		AArch64Cpu.storeU32(cpu, dst + 0x24, 1) -- supportedTransforms
		AArch64Cpu.storeU32(cpu, dst + 0x28, 1) -- currentTransform
		AArch64Cpu.storeU32(cpu, dst + 0x2C, 1) -- supportedCompositeAlpha
		AArch64Cpu.storeU32(cpu, dst + 0x30, 0x10) -- COLOR_ATTACHMENT
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 16. vkGetPhysicalDeviceSurfaceFormatsKHR
	bind("vkGetPhysicalDeviceSurfaceFormatsKHR", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, pLo, pHi, "VkPhysicalDevice")
		local sLo, sHi = AArch64Cpu.getX(cpu, 1)
		requireHandle(st, sLo, sHi, "VkSurfaceKHR")
		local cntVa = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		local outLo, _ = AArch64Cpu.getX(cpu, 3)
		if outLo == 0 then
			AArch64Cpu.storeU32(cpu, cntVa, 1)
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local dst = bit32.band(outLo, 0xFFFFFFFF)
		AArch64Cpu.storeU32(cpu, dst + 0x00, 37) -- VK_FORMAT_R8G8B8A8_UNORM
		AArch64Cpu.storeU32(cpu, dst + 0x04, 0) -- VK_COLOR_SPACE_SRGB_NONLINEAR_KHR
		AArch64Cpu.storeU32(cpu, cntVa, 1)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 17. vkGetPhysicalDeviceSurfacePresentModesKHR
	bind("vkGetPhysicalDeviceSurfacePresentModesKHR", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, pLo, pHi, "VkPhysicalDevice")
		local sLo, sHi = AArch64Cpu.getX(cpu, 1)
		requireHandle(st, sLo, sHi, "VkSurfaceKHR")
		local cntVa = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		local outLo, _ = AArch64Cpu.getX(cpu, 3)
		if outLo == 0 then
			AArch64Cpu.storeU32(cpu, cntVa, 1)
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		AArch64Cpu.storeU32(cpu, bit32.band(outLo, 0xFFFFFFFF), 2) -- FIFO
		AArch64Cpu.storeU32(cpu, cntVa, 1)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 18. vkGetPhysicalDeviceSurfaceSupportKHR
	bind("vkGetPhysicalDeviceSurfaceSupportKHR", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, pLo, pHi, "VkPhysicalDevice")
		local sLo, sHi = AArch64Cpu.getX(cpu, 2)
		requireHandle(st, sLo, sHi, "VkSurfaceKHR")
		AArch64Cpu.storeU32(cpu, bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF), 1)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 19. vkCreateDevice
	bind("vkCreateDevice", function(cpu: CpuState)
		local pLo, pHi = AArch64Cpu.getX(cpu, 0)
		local phys = requireHandle(st, pLo, pHi, "VkPhysicalDevice")
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local devId, devVa = allocHandle(st, "VkDevice")
		AArch64Cpu.storeU64(cpu, outVa, devVa, 0)
		appendRecord(st, 19, 0, packU32s({ phys.id, devId }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 21. vkDestroyDevice
	bind("vkDestroyDevice", function(cpu: CpuState)
		local lo, hi = AArch64Cpu.getX(cpu, 0)
		local id = destroyHandle(st, lo, hi, "VkDevice")
		appendRecord(st, 21, 0, packU32s({ id }))
	end)

	-- 22. vkGetDeviceQueue
	bind("vkGetDeviceQueue", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local fam = AArch64Cpu.getW(cpu, 1)
		local qIdx = AArch64Cpu.getW(cpu, 2)
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local qId, qVa = allocHandle(st, "VkQueue")
		AArch64Cpu.storeU64(cpu, outVa, qVa, 0)
		appendRecord(st, 22, 0, packU32s({ dev.id, fam, qIdx, qId }))
	end)

	-- 23/24. vkDeviceWaitIdle / vkQueueWaitIdle
	bind("vkDeviceWaitIdle", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		appendRecord(st, 23, 0, packU32s({ dev.id }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkQueueWaitIdle", function(cpu: CpuState)
		local qLo, qHi = AArch64Cpu.getX(cpu, 0)
		local q = requireHandle(st, qLo, qHi, "VkQueue")
		appendRecord(st, 24, 0, packU32s({ q.id }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 25. vkCreateSwapchainKHR
	bind("vkCreateSwapchainKHR", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local infoVa = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local sLo, sHi = AArch64Cpu.loadU64(cpu, infoVa + 0x18)
		local surf = requireHandle(st, sLo, sHi, "VkSurfaceKHR")
		local minImg = AArch64Cpu.loadU32(cpu, infoVa + 0x20)
		local fmt = AArch64Cpu.loadU32(cpu, infoVa + 0x24)
		local w = AArch64Cpu.loadU32(cpu, infoVa + 0x2C)
		local h = AArch64Cpu.loadU32(cpu, infoVa + 0x30)
		local count = if minImg >= 2 then minImg else 2
		local scId, scVa = allocHandle(st, "VkSwapchainKHR")
		local imgs: { number } = {}
		for _ = 1, count do
			local imId, imVa = allocHandle(st, "VkImage")
			st.images[imId] = { id = imId, width = w, height = h, format = fmt, usage = 0x10, boundMemId = 0, boundOffset = 0 }
			table.insert(imgs, imVa)
		end
		st.swapchainImages[scId] = imgs
		st.swapchainNextIdx[scId] = 0
		AArch64Cpu.storeU64(cpu, outVa, scVa, 0)
		appendRecord(st, 25, 0, packU32s({ dev.id, surf.id, scId, count, fmt, w, h }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 26. vkDestroySwapchainKHR
	bind("vkDestroySwapchainKHR", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local scLo, scHi = AArch64Cpu.getX(cpu, 1)
		local id = destroyHandle(st, scLo, scHi, "VkSwapchainKHR")
		appendRecord(st, 26, 0, packU32s({ id }))
	end)

	-- 27. vkGetSwapchainImagesKHR
	bind("vkGetSwapchainImagesKHR", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local scLo, scHi = AArch64Cpu.getX(cpu, 1)
		local sc = requireHandle(st, scLo, scHi, "VkSwapchainKHR")
		local cntVa = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		local outLo, _ = AArch64Cpu.getX(cpu, 3)
		local imgs = st.swapchainImages[sc.id]
		if outLo == 0 then
			AArch64Cpu.storeU32(cpu, cntVa, #imgs)
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		local cap = AArch64Cpu.loadU32(cpu, cntVa)
		local n = if cap < #imgs then cap else #imgs
		local dst = bit32.band(outLo, 0xFFFFFFFF)
		for i = 1, n do
			AArch64Cpu.storeU64(cpu, dst + (i - 1) * 8, imgs[i], 0)
		end
		AArch64Cpu.storeU32(cpu, cntVa, n)
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 28. vkAcquireNextImageKHR
	bind("vkAcquireNextImageKHR", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local scLo, scHi = AArch64Cpu.getX(cpu, 1)
		local sc = requireHandle(st, scLo, scHi, "VkSwapchainKHR")
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 5), 0xFFFFFFFF)
		local imgs = st.swapchainImages[sc.id]
		local idx = st.swapchainNextIdx[sc.id] % #imgs
		st.swapchainNextIdx[sc.id] = (idx + 1) % #imgs
		AArch64Cpu.storeU32(cpu, outVa, idx)
		appendRecord(st, 28, 0, packU32s({ sc.id, idx }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 29. vkQueuePresentKHR
	bind("vkQueuePresentKHR", function(cpu: CpuState)
		local qLo, qHi = AArch64Cpu.getX(cpu, 0)
		local q = requireHandle(st, qLo, qHi, "VkQueue")
		local infoVa = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		local scCount = AArch64Cpu.loadU32(cpu, infoVa + 0x20)
		local pScsLo, _ = AArch64Cpu.loadU64(cpu, infoVa + 0x28)
		local pIdxLo, _ = AArch64Cpu.loadU64(cpu, infoVa + 0x30)
		local firstScId = 0
		local firstIdx = 0
		if scCount > 0 and pScsLo ~= 0 then
			local scLo, scHi = AArch64Cpu.loadU64(cpu, bit32.band(pScsLo, 0xFFFFFFFF))
			firstScId = requireHandle(st, scLo, scHi, "VkSwapchainKHR").id
			if pIdxLo ~= 0 then
				firstIdx = AArch64Cpu.loadU32(cpu, bit32.band(pIdxLo, 0xFFFFFFFF))
			end
		end
		st.presentCount += 1
		appendRecord(st, 29, 0, packU32s({ q.id, scCount, firstScId, firstIdx }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 30. vkAllocateMemory
	bind("vkAllocateMemory", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local infoVa = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local sizeLo, _ = AArch64Cpu.loadU64(cpu, infoVa + 0x10)
		local memType = AArch64Cpu.loadU32(cpu, infoVa + 0x18)
		local sz = bit32.band(sizeLo, 0xFFFFFFFF)
		local mId, mVa = allocHandle(st, "VkDeviceMemory")
		st.memories[mId] = {
			id = mId,
			size = sz,
			memTypeIndex = memType,
			mappedVa = 0,
			mappedOffset = 0,
			mappedSize = 0,
			isMapped = false,
			hostData = buffer.create(sz),
		}
		AArch64Cpu.storeU64(cpu, outVa, mVa, 0)
		appendRecord(st, 30, 0, packU32s({ dev.id, mId, sz, memType }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 31. vkFreeMemory
	bind("vkFreeMemory", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local mLo, mHi = AArch64Cpu.getX(cpu, 1)
		local id = destroyHandle(st, mLo, mHi, "VkDeviceMemory")
		appendRecord(st, 31, 0, packU32s({ id }))
	end)

	-- 32. vkMapMemory(device, memory, offset, size, flags, ppData)
	bind("vkMapMemory", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local mLo, mHi = AArch64Cpu.getX(cpu, 1)
		local mh = requireHandle(st, mLo, mHi, "VkDeviceMemory")
		local offLo, _ = AArch64Cpu.getX(cpu, 2)
		local szLo, szHi = AArch64Cpu.getX(cpu, 3)
		local ppDataVa = bit32.band(AArch64Cpu.getX(cpu, 5), 0xFFFFFFFF)
		local mem = st.memories[mh.id]
		local off = bit32.band(offLo, 0xFFFFFFFF)
		local reqSz = if szLo == 0xFFFFFFFF and szHi == 0xFFFFFFFF then (mem.size - off) else bit32.band(szLo, 0xFFFFFFFF)
		local alignedSz = ((reqSz + 15) // 16) * 16
		if st.nextMapArenaVa + alignedSz > ErrnoDefs.VK_MAP_ARENA_LIMIT then
			error("FAIL_CLOSED_VK_MAP_ARENA_EXHAUSTED")
		end
		local va = st.nextMapArenaVa
		st.nextMapArenaVa += alignedSz
		mem.mappedVa = va
		mem.mappedOffset = off
		mem.mappedSize = reqSz
		mem.isMapped = true
		for i = 0, reqSz - 1 do
			AArch64Cpu.storeU8(cpu, va + i, buffer.readu8(mem.hostData, off + i))
		end
		AArch64Cpu.storeU64(cpu, ppDataVa, va, 0)
		appendRecord(st, 32, 0, packU32s({ mh.id, off, reqSz, va }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 33. vkFlushMappedMemoryRanges(device, rangeCount, pMemoryRanges)
	bind("vkFlushMappedMemoryRanges", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local count = AArch64Cpu.getW(cpu, 1)
		local baseVa = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		for i = 0, count - 1 do
			local rv = baseVa + i * 40
			local mLo, mHi = AArch64Cpu.loadU64(cpu, rv + 0x10)
			local mh = requireHandle(st, mLo, mHi, "VkDeviceMemory")
			local offLo, _ = AArch64Cpu.loadU64(cpu, rv + 0x18)
			local szLo, szHi = AArch64Cpu.loadU64(cpu, rv + 0x20)
			local mem = st.memories[mh.id]
			local relOff = bit32.band(offLo, 0xFFFFFFFF) - mem.mappedOffset
			local sz = if szLo == 0xFFFFFFFF and szHi == 0xFFFFFFFF then 0xFFFFFFFF else bit32.band(szLo, 0xFFFFFFFF)
			captureMappedMemory(st, cpu, mem, relOff, sz)
		end
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 34. vkUnmapMemory(device, memory) -> emits META_FILL_MEMORY payload block
	bind("vkUnmapMemory", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local mLo, mHi = AArch64Cpu.getX(cpu, 1)
		local mh = requireHandle(st, mLo, mHi, "VkDeviceMemory")
		local mem = st.memories[mh.id]
		if mem.isMapped then
			captureMappedMemory(st, cpu, mem, 0, mem.mappedSize)
			mem.isMapped = false
		end
		appendRecord(st, 34, 0, packU32s({ mh.id }))
	end)

	-- 35..38. Buffer lifecycle
	bind("vkCreateBuffer", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local infoVa = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local szLo, _ = AArch64Cpu.loadU64(cpu, infoVa + 0x18)
		local usage = AArch64Cpu.loadU32(cpu, infoVa + 0x20)
		local sz = bit32.band(szLo, 0xFFFFFFFF)
		local bId, bVa = allocHandle(st, "VkBuffer")
		st.buffers[bId] = { id = bId, size = sz, usage = usage, boundMemId = 0, boundOffset = 0 }
		AArch64Cpu.storeU64(cpu, outVa, bVa, 0)
		appendRecord(st, 35, 0, packU32s({ dev.id, bId, sz, usage }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkDestroyBuffer", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local bLo, bHi = AArch64Cpu.getX(cpu, 1)
		local id = destroyHandle(st, bLo, bHi, "VkBuffer")
		appendRecord(st, 36, 0, packU32s({ id }))
	end)
	bind("vkGetBufferMemoryRequirements", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local bLo, bHi = AArch64Cpu.getX(cpu, 1)
		local bh = requireHandle(st, bLo, bHi, "VkBuffer")
		local bm = st.buffers[bh.id]
		local dst = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		local aligned = ((bm.size + 15) // 16) * 16
		AArch64Cpu.storeU64(cpu, dst + 0x00, aligned, 0)
		AArch64Cpu.storeU64(cpu, dst + 0x08, 16, 0)
		AArch64Cpu.storeU32(cpu, dst + 0x10, 3) -- types 0|1
	end)
	bind("vkBindBufferMemory", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local bLo, bHi = AArch64Cpu.getX(cpu, 1)
		local bh = requireHandle(st, bLo, bHi, "VkBuffer")
		local mLo, mHi = AArch64Cpu.getX(cpu, 2)
		local mh = requireHandle(st, mLo, mHi, "VkDeviceMemory")
		local off = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local bm = st.buffers[bh.id]
		bm.boundMemId = mh.id
		bm.boundOffset = off
		appendRecord(st, 38, 0, packU32s({ bh.id, mh.id, off }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 39..44. Image & ImageView lifecycle
	bind("vkCreateImage", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local infoVa = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local fmt = AArch64Cpu.loadU32(cpu, infoVa + 0x18)
		local w = AArch64Cpu.loadU32(cpu, infoVa + 0x1C)
		local h = AArch64Cpu.loadU32(cpu, infoVa + 0x20)
		local usage = AArch64Cpu.loadU32(cpu, infoVa + 0x38)
		local imId, imVa = allocHandle(st, "VkImage")
		st.images[imId] = { id = imId, width = w, height = h, format = fmt, usage = usage, boundMemId = 0, boundOffset = 0 }
		AArch64Cpu.storeU64(cpu, outVa, imVa, 0)
		appendRecord(st, 39, 0, packU32s({ dev.id, imId, fmt, w, h, usage }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkDestroyImage", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local imLo, imHi = AArch64Cpu.getX(cpu, 1)
		local id = destroyHandle(st, imLo, imHi, "VkImage")
		appendRecord(st, 40, 0, packU32s({ id }))
	end)
	bind("vkGetImageMemoryRequirements", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local imLo, imHi = AArch64Cpu.getX(cpu, 1)
		local imh = requireHandle(st, imLo, imHi, "VkImage")
		local im = st.images[imh.id]
		local dst = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		local sz = im.width * im.height * 4
		local aligned = ((sz + 15) // 16) * 16
		AArch64Cpu.storeU64(cpu, dst + 0x00, aligned, 0)
		AArch64Cpu.storeU64(cpu, dst + 0x08, 16, 0)
		AArch64Cpu.storeU32(cpu, dst + 0x10, 3)
	end)
	bind("vkBindImageMemory", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local imLo, imHi = AArch64Cpu.getX(cpu, 1)
		local imh = requireHandle(st, imLo, imHi, "VkImage")
		local mLo, mHi = AArch64Cpu.getX(cpu, 2)
		local mh = requireHandle(st, mLo, mHi, "VkDeviceMemory")
		local off = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local im = st.images[imh.id]
		im.boundMemId = mh.id
		im.boundOffset = off
		appendRecord(st, 42, 0, packU32s({ imh.id, mh.id, off }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkCreateImageView", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local id, va = allocHandle(st, "VkImageView")
		AArch64Cpu.storeU64(cpu, outVa, va, 0)
		appendRecord(st, 43, 0, packU32s({ dev.id, id }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkDestroyImageView", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local lo, hi = AArch64Cpu.getX(cpu, 1)
		appendRecord(st, 44, 0, packU32s({ destroyHandle(st, lo, hi, "VkImageView") }))
	end)

	-- 45..46. ShaderModule ([TERBATAS] custom SPIR-V shader!)
	bind("vkCreateShaderModule", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local infoVa = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local codeSizeLo, _ = AArch64Cpu.loadU64(cpu, infoVa + 0x18)
		local pCodeLo, pCodeHi = AArch64Cpu.loadU64(cpu, infoVa + 0x20)
		local codeSize = bit32.band(codeSizeLo, 0xFFFFFFFF)
		if pCodeHi ~= 0 or pCodeLo == 0 or codeSize < 4 or (codeSize % 4) ~= 0 then
			AArch64Cpu.setW(cpu, 0, VK_ERROR_INITIALIZATION_FAILED)
			return
		end
		local codeVa = bit32.band(pCodeLo, 0xFFFFFFFF)
		local magic = AArch64Cpu.loadU32(cpu, codeVa)
		if magic ~= SPIRV_MAGIC then
			AArch64Cpu.setW(cpu, 0, VK_ERROR_INITIALIZATION_FAILED)
			return
		end
		local h = FNV1A_OFFSET
		for i = 0, codeSize - 1 do
			h = fnvByte(h, AArch64Cpu.loadU8(cpu, codeVa + i))
		end
		local shId, shVa = allocHandle(st, "VkShaderModule")
		st.terbatasShaderCount += 1
		AArch64Cpu.storeU64(cpu, outVa, shVa, 0)
		appendRecord(st, 45, FLAG_TERBATAS_CUSTOM_SHADER, packU32s({ dev.id, shId, codeSize, magic, h }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkDestroyShaderModule", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local lo, hi = AArch64Cpu.getX(cpu, 1)
		appendRecord(st, 46, 0, packU32s({ destroyHandle(st, lo, hi, "VkShaderModule") }))
	end)

	-- 47..58. RenderPass, Framebuffer, PipelineLayout, Descriptors
	local function bindSimpleCreateDestroy(createName: string, createOp: number, destroyName: string, destroyOp: number, kind: string)
		bind(createName, function(cpu: CpuState)
			local dLo, dHi = AArch64Cpu.getX(cpu, 0)
			local dev = requireHandle(st, dLo, dHi, "VkDevice")
			local outVa = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
			local id, va = allocHandle(st, kind)
			AArch64Cpu.storeU64(cpu, outVa, va, 0)
			appendRecord(st, createOp, 0, packU32s({ dev.id, id }))
			AArch64Cpu.setW(cpu, 0, 0)
		end)
		bind(destroyName, function(cpu: CpuState)
			local dLo, dHi = AArch64Cpu.getX(cpu, 0)
			requireHandle(st, dLo, dHi, "VkDevice")
			local lo, hi = AArch64Cpu.getX(cpu, 1)
			appendRecord(st, destroyOp, 0, packU32s({ destroyHandle(st, lo, hi, kind) }))
		end)
	end
	bindSimpleCreateDestroy("vkCreateRenderPass", 47, "vkDestroyRenderPass", 48, "VkRenderPass")
	bindSimpleCreateDestroy("vkCreateFramebuffer", 49, "vkDestroyFramebuffer", 50, "VkFramebuffer")
	bindSimpleCreateDestroy("vkCreatePipelineLayout", 51, "vkDestroyPipelineLayout", 52, "VkPipelineLayout")
	bindSimpleCreateDestroy("vkCreateDescriptorSetLayout", 53, "vkDestroyDescriptorSetLayout", 54, "VkDescriptorSetLayout")
	bindSimpleCreateDestroy("vkCreateDescriptorPool", 55, "vkDestroyDescriptorPool", 56, "VkDescriptorPool")

	bind("vkAllocateDescriptorSets", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local infoVa = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		local cnt = AArch64Cpu.loadU32(cpu, infoVa + 0x18)
		local firstId = 0
		for i = 0, cnt - 1 do
			local id, va = allocHandle(st, "VkDescriptorSet")
			if i == 0 then
				firstId = id
			end
			AArch64Cpu.storeU64(cpu, outVa + i * 8, va, 0)
		end
		appendRecord(st, 57, 0, packU32s({ dev.id, cnt, firstId }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkUpdateDescriptorSets", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local writeCnt = AArch64Cpu.getW(cpu, 1)
		local copyCnt = AArch64Cpu.getW(cpu, 3)
		appendRecord(st, 58, 0, packU32s({ dev.id, writeCnt, copyCnt }))
	end)

	-- 59..61. Graphics & Compute Pipelines ([TERBATAS] custom shader stages!)
	bind("vkCreateGraphicsPipelines", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local count = AArch64Cpu.getW(cpu, 2)
		local infosVa = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 5), 0xFFFFFFFF)
		local firstPipeId = 0
		local firstShaderId = 0
		for i = 0, count - 1 do
			local ciVa = infosVa + i * 144
			local stageCnt = AArch64Cpu.loadU32(cpu, ciVa + 0x14)
			local pStagesLo, _ = AArch64Cpu.loadU64(cpu, ciVa + 0x18)
			local shId = 0
			if stageCnt > 0 and pStagesLo ~= 0 then
				local shLo, shHi = AArch64Cpu.loadU64(cpu, bit32.band(pStagesLo, 0xFFFFFFFF) + 0x18)
				if shLo ~= 0 or shHi ~= 0 then
					shId = requireHandle(st, shLo, shHi, "VkShaderModule").id
				end
			end
			local pId, pVa = allocHandle(st, "VkPipeline")
			st.pipelines[pId] = { id = pId, shaderModuleId = shId, isCompute = false }
			AArch64Cpu.storeU64(cpu, outVa + i * 8, pVa, 0)
			if i == 0 then
				firstPipeId = pId
				firstShaderId = shId
			end
		end
		appendRecord(st, 59, FLAG_TERBATAS_CUSTOM_SHADER, packU32s({ dev.id, count, firstPipeId, firstShaderId }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkCreateComputePipelines", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local count = AArch64Cpu.getW(cpu, 2)
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 5), 0xFFFFFFFF)
		local firstPipeId = 0
		for i = 0, count - 1 do
			local pId, pVa = allocHandle(st, "VkPipeline")
			st.pipelines[pId] = { id = pId, shaderModuleId = 0, isCompute = true }
			AArch64Cpu.storeU64(cpu, outVa + i * 8, pVa, 0)
			if i == 0 then
				firstPipeId = pId
			end
		end
		appendRecord(st, 60, FLAG_TERBATAS_CUSTOM_SHADER, packU32s({ dev.id, count, firstPipeId }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkDestroyPipeline", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local lo, hi = AArch64Cpu.getX(cpu, 1)
		appendRecord(st, 61, 0, packU32s({ destroyHandle(st, lo, hi, "VkPipeline") }))
	end)

	-- 62..71. Sync primitives (Fence, Semaphore, Event — required by SwappyVk)
	bind("vkCreateFence", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local infoVa = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		local flags = if infoVa ~= 0 then AArch64Cpu.loadU32(cpu, infoVa + 0x10) else 0
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local id, va = allocHandle(st, "VkFence")
		st.fencesSignaled[id] = bit32.band(flags, 1) ~= 0
		AArch64Cpu.storeU64(cpu, outVa, va, 0)
		appendRecord(st, 62, 0, packU32s({ dev.id, id, flags }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkDestroyFence", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local lo, hi = AArch64Cpu.getX(cpu, 1)
		appendRecord(st, 63, 0, packU32s({ destroyHandle(st, lo, hi, "VkFence") }))
	end)
	bind("vkWaitForFences", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local cnt = AArch64Cpu.getW(cpu, 1)
		appendRecord(st, 64, 0, packU32s({ dev.id, cnt }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkResetFences", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local cnt = AArch64Cpu.getW(cpu, 1)
		local pFences = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		for i = 0, cnt - 1 do
			local fLo, fHi = AArch64Cpu.loadU64(cpu, pFences + i * 8)
			local fh = requireHandle(st, fLo, fHi, "VkFence")
			st.fencesSignaled[fh.id] = false
		end
		appendRecord(st, 65, 0, packU32s({ dev.id, cnt }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkGetFenceStatus", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local fLo, fHi = AArch64Cpu.getX(cpu, 1)
		local fh = requireHandle(st, fLo, fHi, "VkFence")
		AArch64Cpu.setW(cpu, 0, if st.fencesSignaled[fh.id] then 0 else 1) -- VK_NOT_READY = 1
	end)
	bindSimpleCreateDestroy("vkCreateSemaphore", 67, "vkDestroySemaphore", 68, "VkSemaphore")
	bindSimpleCreateDestroy("vkCreateEvent", 69, "vkDestroyEvent", 70, "VkEvent")
	bind("vkCmdSetEvent", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local evLo, evHi = AArch64Cpu.getX(cpu, 1)
		local ev = requireHandle(st, evLo, evHi, "VkEvent")
		local stageMask = AArch64Cpu.getW(cpu, 2)
		appendRecord(st, 71, 0, packU32s({ cb.id, ev.id, stageMask }))
	end)

	-- 72..79. CommandPool & CommandBuffer lifecycle
	bindSimpleCreateDestroy("vkCreateCommandPool", 72, "vkDestroyCommandPool", 73, "VkCommandPool")
	bind("vkResetCommandPool", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local pLo, pHi = AArch64Cpu.getX(cpu, 1)
		local pool = requireHandle(st, pLo, pHi, "VkCommandPool")
		appendRecord(st, 74, 0, packU32s({ pool.id }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkAllocateCommandBuffers", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		local dev = requireHandle(st, dLo, dHi, "VkDevice")
		local infoVa = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		local outVa = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		local cnt = AArch64Cpu.loadU32(cpu, infoVa + 0x1C)
		local firstId = 0
		for i = 0, cnt - 1 do
			local id, va = allocHandle(st, "VkCommandBuffer")
			st.cmdBufs[id] = {
				id = id,
				boundPipelineId = 0,
				boundVertexBufId = 0,
				boundVertexOffset = 0,
				boundIndexBufId = 0,
				boundIndexOffset = 0,
				boundIndexType = 0,
			}
			AArch64Cpu.storeU64(cpu, outVa + i * 8, va, 0)
			if i == 0 then
				firstId = id
			end
		end
		appendRecord(st, 75, 0, packU32s({ dev.id, cnt, firstId }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkFreeCommandBuffers", function(cpu: CpuState)
		local dLo, dHi = AArch64Cpu.getX(cpu, 0)
		requireHandle(st, dLo, dHi, "VkDevice")
		local cnt = AArch64Cpu.getW(cpu, 2)
		local pCbs = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		for i = 0, cnt - 1 do
			local lo, hi = AArch64Cpu.loadU64(cpu, pCbs + i * 8)
			destroyHandle(st, lo, hi, "VkCommandBuffer")
		end
		appendRecord(st, 76, 0, packU32s({ cnt }))
	end)
	bind("vkBeginCommandBuffer", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		appendRecord(st, 77, 0, packU32s({ cb.id }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkEndCommandBuffer", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		appendRecord(st, 78, 0, packU32s({ cb.id }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
	bind("vkResetCommandBuffer", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		appendRecord(st, 79, 0, packU32s({ cb.id }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 80..94. RenderPass, Pipeline/Resource Binds, Copy, Draw & QueueSubmit
	bind("vkCmdBeginRenderPass", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local infoVa = bit32.band(AArch64Cpu.getX(cpu, 1), 0xFFFFFFFF)
		local rpLo, rpHi = AArch64Cpu.loadU64(cpu, infoVa + 0x10)
		local fbLo, fbHi = AArch64Cpu.loadU64(cpu, infoVa + 0x18)
		local rp = requireHandle(st, rpLo, rpHi, "VkRenderPass")
		local fb = requireHandle(st, fbLo, fbHi, "VkFramebuffer")
		local w = AArch64Cpu.loadU32(cpu, infoVa + 0x28)
		local h = AArch64Cpu.loadU32(cpu, infoVa + 0x2C)
		local clrCnt = AArch64Cpu.loadU32(cpu, infoVa + 0x30)
		local pClrLo, _ = AArch64Cpu.loadU64(cpu, infoVa + 0x38)
		local rB, gB, bB, aB, dB = 0, 0, 0, 0x3F800000, 0x3F800000
		if clrCnt >= 1 and pClrLo ~= 0 then
			local cv = bit32.band(pClrLo, 0xFFFFFFFF)
			rB = AArch64Cpu.loadU32(cpu, cv + 0)
			gB = AArch64Cpu.loadU32(cpu, cv + 4)
			bB = AArch64Cpu.loadU32(cpu, cv + 8)
			aB = AArch64Cpu.loadU32(cpu, cv + 12)
			if clrCnt >= 2 then
				dB = AArch64Cpu.loadU32(cpu, cv + 16)
			end
			st.lastClearRBits = rB
			st.lastClearGBits = gB
			st.lastClearBBits = bB
			st.lastClearABits = aB
			st.lastClearDepthBits = dB
		end
		appendRecord(st, 80, 0, packU32s({ cb.id, rp.id, fb.id, w, h, clrCnt, rB, gB, bB, aB, dB }))
	end)
	bind("vkCmdEndRenderPass", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		appendRecord(st, 81, 0, packU32s({ cb.id }))
	end)
	bind("vkCmdBindPipeline", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local bp = AArch64Cpu.getW(cpu, 1)
		local pLo, pHi = AArch64Cpu.getX(cpu, 2)
		local pipe = requireHandle(st, pLo, pHi, "VkPipeline")
		st.cmdBufs[cb.id].boundPipelineId = pipe.id
		appendRecord(st, 82, 0, packU32s({ cb.id, bp, pipe.id }))
	end)
	bind("vkCmdSetViewport", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local cnt = AArch64Cpu.getW(cpu, 2)
		local pVp = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local xB = AArch64Cpu.loadU32(cpu, pVp + 0)
		local yB = AArch64Cpu.loadU32(cpu, pVp + 4)
		local wB = AArch64Cpu.loadU32(cpu, pVp + 8)
		local hB = AArch64Cpu.loadU32(cpu, pVp + 12)
		local minDB = AArch64Cpu.loadU32(cpu, pVp + 16)
		local maxDB = AArch64Cpu.loadU32(cpu, pVp + 20)
		st.lastViewportW = Float754.f32FromBits(wB)
		st.lastViewportH = Float754.f32FromBits(hB)
		st.lastMinDepth = Float754.f32FromBits(minDB)
		st.lastMaxDepth = Float754.f32FromBits(maxDB)
		appendRecord(st, 83, 0, packU32s({ cb.id, cnt, xB, yB, wB, hB, minDB, maxDB }))
	end)
	bind("vkCmdSetScissor", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local cnt = AArch64Cpu.getW(cpu, 2)
		local pSc = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		appendRecord(
			st,
			84,
			0,
			packU32s({
				cb.id,
				cnt,
				AArch64Cpu.loadU32(cpu, pSc + 0),
				AArch64Cpu.loadU32(cpu, pSc + 4),
				AArch64Cpu.loadU32(cpu, pSc + 8),
				AArch64Cpu.loadU32(cpu, pSc + 12),
			})
		)
	end)
	bind("vkCmdPushConstants", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local stageFlags = AArch64Cpu.getW(cpu, 2)
		local off = AArch64Cpu.getW(cpu, 3)
		local sz = AArch64Cpu.getW(cpu, 4)
		local pVals = bit32.band(AArch64Cpu.getX(cpu, 5), 0xFFFFFFFF)
		local raw = buffer.create(sz)
		for i = 0, sz - 1 do
			buffer.writeu8(raw, i, AArch64Cpu.loadU8(cpu, pVals + i))
		end
		if sz >= 64 then
			st.lastPushConstantMvp = raw
		end
		local payload = buffer.create(16 + sz)
		buffer.writeu32(payload, 0, cb.id)
		buffer.writeu32(payload, 4, stageFlags)
		buffer.writeu32(payload, 8, off)
		buffer.writeu32(payload, 12, sz)
		if sz > 0 then
			buffer.copy(payload, 16, raw, 0, sz)
		end
		appendRecord(st, 85, 0, payload)
	end)
	bind("vkCmdBindVertexBuffers", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local firstBinding = AArch64Cpu.getW(cpu, 1)
		local bindingCnt = AArch64Cpu.getW(cpu, 2)
		local pBufs = bit32.band(AArch64Cpu.getX(cpu, 3), 0xFFFFFFFF)
		local pOffs = bit32.band(AArch64Cpu.getX(cpu, 4), 0xFFFFFFFF)
		local bLo, bHi = AArch64Cpu.loadU64(cpu, pBufs)
		local bh = requireHandle(st, bLo, bHi, "VkBuffer")
		local offLo, _ = AArch64Cpu.loadU64(cpu, pOffs)
		local off = bit32.band(offLo, 0xFFFFFFFF)
		local cbm = st.cmdBufs[cb.id]
		cbm.boundVertexBufId = bh.id
		cbm.boundVertexOffset = off
		appendRecord(st, 86, 0, packU32s({ cb.id, firstBinding, bindingCnt, bh.id, off }))
	end)
	bind("vkCmdBindIndexBuffer", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local bLo, bHi = AArch64Cpu.getX(cpu, 1)
		local bh = requireHandle(st, bLo, bHi, "VkBuffer")
		local off = bit32.band(AArch64Cpu.getX(cpu, 2), 0xFFFFFFFF)
		local idxType = AArch64Cpu.getW(cpu, 3)
		local cbm = st.cmdBufs[cb.id]
		cbm.boundIndexBufId = bh.id
		cbm.boundIndexOffset = off
		cbm.boundIndexType = idxType
		appendRecord(st, 87, 0, packU32s({ cb.id, bh.id, off, idxType }))
	end)
	bind("vkCmdBindDescriptorSets", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local firstSet = AArch64Cpu.getW(cpu, 3)
		local setCnt = AArch64Cpu.getW(cpu, 4)
		appendRecord(st, 88, 0, packU32s({ cb.id, firstSet, setCnt }))
	end)
	bind("vkCmdCopyBuffer", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local sLo, sHi = AArch64Cpu.getX(cpu, 1)
		local dLo, dHi = AArch64Cpu.getX(cpu, 2)
		local srcB = requireHandle(st, sLo, sHi, "VkBuffer")
		local dstB = requireHandle(st, dLo, dHi, "VkBuffer")
		local regCnt = AArch64Cpu.getW(cpu, 3)
		local pRegs = bit32.band(AArch64Cpu.getX(cpu, 4), 0xFFFFFFFF)
		local sOff = bit32.band(AArch64Cpu.loadU64(cpu, pRegs + 0), 0xFFFFFFFF)
		local dOff = bit32.band(AArch64Cpu.loadU64(cpu, pRegs + 8), 0xFFFFFFFF)
		local sz = bit32.band(AArch64Cpu.loadU64(cpu, pRegs + 16), 0xFFFFFFFF)
		local sb = st.buffers[srcB.id]
		local db = st.buffers[dstB.id]
		if sb.boundMemId ~= 0 and db.boundMemId ~= 0 then
			buffer.copy(
				st.memories[db.boundMemId].hostData,
				db.boundOffset + dOff,
				st.memories[sb.boundMemId].hostData,
				sb.boundOffset + sOff,
				sz
			)
		end
		appendRecord(st, 89, 0, packU32s({ cb.id, srcB.id, dstB.id, regCnt, sOff, dOff, sz }))
	end)
	bind("vkCmdCopyBufferToImage", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local bLo, bHi = AArch64Cpu.getX(cpu, 1)
		local imLo, imHi = AArch64Cpu.getX(cpu, 2)
		local bh = requireHandle(st, bLo, bHi, "VkBuffer")
		local imh = requireHandle(st, imLo, imHi, "VkImage")
		local regCnt = AArch64Cpu.getW(cpu, 4)
		local pRegs = bit32.band(AArch64Cpu.getX(cpu, 5), 0xFFFFFFFF)
		local bufOff = bit32.band(AArch64Cpu.loadU64(cpu, pRegs + 0), 0xFFFFFFFF)
		local w = AArch64Cpu.loadU32(cpu, pRegs + 0x2C)
		local h = AArch64Cpu.loadU32(cpu, pRegs + 0x30)
		local bm = st.buffers[bh.id]
		if bm.boundMemId ~= 0 and w > 0 and h > 0 then
			local byteLen = w * h * 4
			local mem = st.memories[bm.boundMemId]
			if bm.boundOffset + bufOff + byteLen <= buffer.len(mem.hostData) then
				local rgba = buffer.create(byteLen)
				buffer.copy(rgba, 0, mem.hostData, bm.boundOffset + bufOff, byteLen)
				table.insert(st.capturedImages, { width = w, height = h, rgba8Buffer = rgba })
			end
		end
		appendRecord(st, 90, 0, packU32s({ cb.id, bh.id, imh.id, regCnt, bufOff, w, h }))
	end)
	bind("vkCmdPipelineBarrier", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local srcStage = AArch64Cpu.getW(cpu, 1)
		local dstStage = AArch64Cpu.getW(cpu, 2)
		appendRecord(st, 91, 0, packU32s({ cb.id, srcStage, dstStage }))
	end)
	bind("vkCmdDraw", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local vCnt = AArch64Cpu.getW(cpu, 1)
		local iCnt = AArch64Cpu.getW(cpu, 2)
		local firstV = AArch64Cpu.getW(cpu, 3)
		local firstI = AArch64Cpu.getW(cpu, 4)
		st.drawCount += 1
		local cbm = st.cmdBufs[cb.id]
		if cbm.boundVertexBufId ~= 0 and vCnt >= 3 then
			local vb = st.buffers[cbm.boundVertexBufId]
			if vb.boundMemId ~= 0 then
				local vBytes = vCnt * 12
				local vSrc = vb.boundOffset + cbm.boundVertexOffset + firstV * 12
				local mem = st.memories[vb.boundMemId]
				if vSrc + vBytes <= buffer.len(mem.hostData) then
					local vCopy = buffer.create(vBytes)
					buffer.copy(vCopy, 0, mem.hostData, vSrc, vBytes)
					local pipe = st.pipelines[cbm.boundPipelineId]
					table.insert(st.capturedMeshes, {
						vertexBuffer = vCopy,
						vertexCount = vCnt,
						indexBuffer = nil,
						indexCount = 0,
						indexIsU32 = false,
						shaderModuleId = if pipe ~= nil then pipe.shaderModuleId else 0,
						pipelineId = cbm.boundPipelineId,
					})
				end
			end
		end
		appendRecord(st, 92, 0, packU32s({ cb.id, vCnt, iCnt, firstV, firstI }))
	end)
	bind("vkCmdDrawIndexed", function(cpu: CpuState)
		local cbLo, cbHi = AArch64Cpu.getX(cpu, 0)
		local cb = requireHandle(st, cbLo, cbHi, "VkCommandBuffer")
		local idxCnt = AArch64Cpu.getW(cpu, 1)
		local instCnt = AArch64Cpu.getW(cpu, 2)
		local firstIdx = AArch64Cpu.getW(cpu, 3)
		local vtxOff = AArch64Cpu.getW(cpu, 4)
		local firstInst = AArch64Cpu.getW(cpu, 5)
		st.drawCount += 1
		local cbm = st.cmdBufs[cb.id]
		if cbm.boundVertexBufId ~= 0 and cbm.boundIndexBufId ~= 0 and idxCnt >= 3 then
			local vb = st.buffers[cbm.boundVertexBufId]
			local ib = st.buffers[cbm.boundIndexBufId]
			if vb.boundMemId ~= 0 and ib.boundMemId ~= 0 then
				local isU32 = cbm.boundIndexType == 1
				local stride = if isU32 then 4 else 2
				local iBytes = idxCnt * stride
				local iSrc = ib.boundOffset + cbm.boundIndexOffset + firstIdx * stride
				local imem = st.memories[ib.boundMemId]
				local vmem = st.memories[vb.boundMemId]
				local vSrc = vb.boundOffset + cbm.boundVertexOffset
				local vBytes = vb.size - cbm.boundVertexOffset
				local vCnt = vBytes // 12
				if iSrc + iBytes <= buffer.len(imem.hostData) and vSrc + vCnt * 12 <= buffer.len(vmem.hostData) then
					local vCopy = buffer.create(vCnt * 12)
					buffer.copy(vCopy, 0, vmem.hostData, vSrc, vCnt * 12)
					local iCopy = buffer.create(iBytes)
					buffer.copy(iCopy, 0, imem.hostData, iSrc, iBytes)
					local pipe = st.pipelines[cbm.boundPipelineId]
					table.insert(st.capturedMeshes, {
						vertexBuffer = vCopy,
						vertexCount = vCnt,
						indexBuffer = iCopy,
						indexCount = idxCnt,
						indexIsU32 = isU32,
						shaderModuleId = if pipe ~= nil then pipe.shaderModuleId else 0,
						pipelineId = cbm.boundPipelineId,
					})
				end
			end
		end
		appendRecord(st, 93, 0, packU32s({ cb.id, idxCnt, instCnt, firstIdx, vtxOff, firstInst }))
	end)
	bind("vkQueueSubmit", function(cpu: CpuState)
		local qLo, qHi = AArch64Cpu.getX(cpu, 0)
		local q = requireHandle(st, qLo, qHi, "VkQueue")
		local subCnt = AArch64Cpu.getW(cpu, 1)
		local fLo, fHi = AArch64Cpu.getX(cpu, 3)
		local fenceId = 0
		if fLo ~= 0 or fHi ~= 0 then
			local fh = requireHandle(st, fLo, fHi, "VkFence")
			st.fencesSignaled[fh.id] = true
			fenceId = fh.id
		end
		appendRecord(st, 94, 0, packU32s({ q.id, subCnt, fenceId }))
		AArch64Cpu.setW(cpu, 0, 0)
	end)
end

return VulkanRecorder
