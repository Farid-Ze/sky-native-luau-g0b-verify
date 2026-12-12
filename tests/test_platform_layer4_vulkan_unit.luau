--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_layer4_vulkan_unit.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 42 Phase 2 (`G-3`, `G-4`): Deterministic Layer-4 Vulkan Command-Stream Recorder,
	`ANativeWindow_*` / `AHardwareBuffer_*` (`9` imports), opt-in `enableLayer4` isolation,
	headless `RobloxRenderAdapter` (`custom_gpu_shaders_available = false`), and fail-closed
	negative-proof differential suite (`9/9` live backends == Dual-ELF Unicorn ARM64).
]]

local Memory = require("../src/vm/memory")
local AArch64Cpu = require("../src/vm/aarch64_cpu")
local UopVm = require("../src/vm/aarch64_uop_vm")
local CanonicalRo = require("../src/core/sky_elf_canonical_ro/elf_ro_bundle")
local BringupImg = require("../src/platform/unlocked_layer2_app_bringup/uop_image")
local PlatformBridge = require("../src/platform/platform_bridge")

local ErrnoDefs = PlatformBridge.ErrnoDefs
local AndroidWindow = PlatformBridge.AndroidWindow
local VulkanRecorder = PlatformBridge.VulkanRecorder
local RobloxRenderAdapter = PlatformBridge.RobloxRenderAdapter

local ARENA_BASE = 0x60000000
local SP_INIT = ARENA_BASE + 0x0007F000
local RVA_VOLK_INIT = 0x00DC1710

local outChunks: { string } = {}

local function emitTag(t: string)
	table.insert(outChunks, t .. ":")
end

local function emitU32(v: number)
	local b = buffer.create(4)
	buffer.writeu32(b, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(outChunks, buffer.tostring(b))
end

local function emitBytes(raw: string)
	emitU32(#raw)
	table.insert(outChunks, raw)
end

local function emitBuf(b: buffer)
	emitBytes(buffer.tostring(b))
end

local function writeCStr(cpu: AArch64Cpu.CpuState, va: number, s: string)
	for i = 1, #s do
		AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(s, i))
	end
	AArch64Cpu.storeU8(cpu, va + #s, 0)
end

local function readCStr(cpu: AArch64Cpu.CpuState, va: number): string
	if va == 0 then
		return "<NULL>"
	end
	local chars: { string } = {}
	for i = 0, 511 do
		local b = AArch64Cpu.loadU8(cpu, va + i)
		if b == 0 then
			return table.concat(chars)
		end
		chars[i + 1] = string.char(b)
	end
	return "<UNTERM>"
end

local function makeVm(enableL4: boolean): (AArch64Cpu.CpuState, PlatformBridge.PlatformState, UopVm.UopVmState)
	local mem = Memory.createLinear(0x00080000, 0, SP_INIT - ARENA_BASE)
	local cpu = AArch64Cpu.create(mem, SP_INIT, 0, ARENA_BASE)
	AArch64Cpu.enableHeap(cpu, 0x00100000, 0x68000000)
	local vm = UopVm.create(1000000)
	local imgs: { UopVm.UopImage } = {
		CanonicalRo.SHARDS[1],
		CanonicalRo.SHARDS[2],
		CanonicalRo.SHARDS[3],
		BringupImg,
	}
	UopVm.mountImagesBatch(vm, cpu, imgs, true)
	UopVm.attachToCpu(vm, cpu)
	AArch64Cpu.mountElfZeroSpan(cpu, 0x0309D000, 0x2000, false)
	local plat = PlatformBridge.new({
		realtimeEpochSec = 1700000000,
		monoNsLo = 500000000,
		stepNs = 1000,
		enableLayer3 = true,
		enableLayer4 = enableL4,
	})
	PlatformBridge.attach(cpu, plat)
	AArch64Cpu.resetRegisters(cpu, SP_INIT, 0)
	return cpu, plat, vm
end

local function callTramp(cpu: AArch64Cpu.CpuState, rva: number, a0: number?, a1: number?, a2: number?, a3: number?, a4: number?, a5: number?)
	AArch64Cpu.setX(cpu, 0, a0 or 0, 0)
	AArch64Cpu.setX(cpu, 1, a1 or 0, 0)
	AArch64Cpu.setX(cpu, 2, a2 or 0, 0)
	AArch64Cpu.setX(cpu, 3, a3 or 0, 0)
	AArch64Cpu.setX(cpu, 4, a4 or 0, 0)
	AArch64Cpu.setX(cpu, 5, a5 or 0, 0)
	local fn = cpu.fnTable[rva]
	if fn == nil then
		error(string.format("FAIL_CLOSED_MISSING_TRAMP: 0x%08X", rva))
	end
	fn(cpu)
end

local function callSym(cpu: AArch64Cpu.CpuState, plat: PlatformBridge.PlatformState, sym: string, a0: number?, a1: number?)
	AArch64Cpu.setX(cpu, 0, a0 or 0, 0)
	AArch64Cpu.setX(cpu, 1, a1 or 0, 0)
	PlatformBridge.callSymbol(cpu, plat, sym)
end

-- ============================================================================
-- 1. Opt-In Isolation Proof: enableLayer4 = false vs enableLayer4 = true
-- ============================================================================
emitTag("ISO_L3_OFF")
do
	local cpu3, plat3, vm3 = makeVm(false)
	local jni3 = plat3.jni :: PlatformBridge.JniState
	emitU32(plat3.implementedPltBoundCount) -- 211
	emitU32(plat3.failClosedPltBoundCount) -- 562
	emitU32(jni3.implementedSlotsCount) -- 22
	emitU32(jni3.failClosedSlotsCount) -- 234
	AArch64Cpu.resetRegisters(cpu3, SP_INIT, 0)
	UopVm.execute(vm3, cpu3, RVA_VOLK_INIT)
	emitU32(AArch64Cpu.getW(cpu3, 0)) -- -3 (0xFFFFFFFD)
	callSym(cpu3, plat3, "dlerror")
	local errPtr, _ = AArch64Cpu.getX(cpu3, 0)
	emitBytes(readCStr(cpu3, errPtr))
end

emitTag("ISO_L4_VOLK")
local cpu, plat, vm = makeVm(true)
local jni = plat.jni :: PlatformBridge.JniState
local aw = plat.androidWindow :: PlatformBridge.AndroidWindowState
local vk = plat.vulkan :: PlatformBridge.VulkanState
emitU32(plat.implementedPltBoundCount) -- 221
emitU32(plat.failClosedPltBoundCount) -- 552
emitU32(jni.implementedSlotsCount) -- 22
emitU32(jni.failClosedSlotsCount) -- 234
emitU32(VulkanRecorder.SUPPORTED_PROC_COUNT) -- 95
emitU32(if VulkanRecorder.CUSTOM_GPU_SHADERS_AVAILABLE then 1 else 0) -- 0

AArch64Cpu.resetRegisters(cpu, SP_INIT, 0)
UopVm.execute(vm, cpu, RVA_VOLK_INIT)
emitU32(AArch64Cpu.getW(cpu, 0)) -- 0 (VK_SUCCESS)
local gGipa, _ = AArch64Cpu.loadU64(cpu, 0x0309DB38)
local gCreateInst, _ = AArch64Cpu.loadU64(cpu, 0x0309DB48)
local gEnumExt, _ = AArch64Cpu.loadU64(cpu, 0x0309DE50)
local gEnumLay, _ = AArch64Cpu.loadU64(cpu, 0x0309DE58)
local gEnumVer, _ = AArch64Cpu.loadU64(cpu, 0x0309DB40)
emitU32(gGipa)
emitU32(gCreateInst)
emitU32(gEnumExt)
emitU32(gEnumLay)
emitU32(gEnumVer)

-- ============================================================================
-- 2. All 9 ANativeWindow_* & AHardwareBuffer_* APIs + 40-byte Desc + Refcounts
-- ============================================================================
emitTag("WIN_HWBUF")
local JAVA_SURF_HANDLE = 0x7FFD3100
local JAVA_HWBUF_HANDLE = 0x7FFD3110
AndroidWindow.registerJavaSurface(aw, JAVA_SURF_HANDLE, 1920, 1080, 1)
AndroidWindow.registerJavaHardwareBuffer(aw, JAVA_HWBUF_HANDLE, 512, 256, 1, 1, 0x00000300, 0x00000100, 512, 1)

-- ANativeWindow_fromSurface -> refCount = 1
callSym(cpu, plat, "ANativeWindow_fromSurface", ErrnoDefs.JNIENV_OBJ_VA, JAVA_SURF_HANDLE)
local winH, _ = AArch64Cpu.getX(cpu, 0)
emitU32(winH)
callSym(cpu, plat, "ANativeWindow_getWidth", winH)
emitU32(AArch64Cpu.getW(cpu, 0))
callSym(cpu, plat, "ANativeWindow_getHeight", winH)
emitU32(AArch64Cpu.getW(cpu, 0))
callSym(cpu, plat, "ANativeWindow_acquire", winH)
callSym(cpu, plat, "ANativeWindow_release", winH)
callSym(cpu, plat, "ANativeWindow_getWidth", winH) -- still alive (refCount=1)
emitU32(AArch64Cpu.getW(cpu, 0))
callSym(cpu, plat, "ANativeWindow_release", winH) -- destroyed (refCount=0)
callSym(cpu, plat, "ANativeWindow_getWidth", winH) -- returns -EINVAL (-22)
emitU32(AArch64Cpu.getW(cpu, 0))
local okRelDead, errRelDead = pcall(function()
	callSym(cpu, plat, "ANativeWindow_release", winH)
end)
emitU32(if (not okRelDead and string.find(tostring(errRelDead), "FAIL_CLOSED_ANATIVEWINDOW_INVALID_HANDLE", 1, true) ~= nil) then 1 else 0)

-- AHardwareBuffer_fromHardwareBuffer -> does NOT increment refCount (remains 1)
callSym(cpu, plat, "AHardwareBuffer_fromHardwareBuffer", ErrnoDefs.JNIENV_OBJ_VA, JAVA_HWBUF_HANDLE)
local hwH, _ = AArch64Cpu.getX(cpu, 0)
emitU32(hwH)
emitU32(aw.buffersByHandle[hwH].refCount) -- 1 (not 2!)
callSym(cpu, plat, "AHardwareBuffer_acquire", hwH)
emitU32(aw.buffersByHandle[hwH].refCount) -- 2
local DESC_VA = ARENA_BASE + 0x1000
callSym(cpu, plat, "AHardwareBuffer_describe", hwH, DESC_VA)
local descBuf = buffer.create(40)
for i = 0, 39 do
	buffer.writeu8(descBuf, i, AArch64Cpu.loadU8(cpu, DESC_VA + i))
end
emitBuf(descBuf)
callSym(cpu, plat, "AHardwareBuffer_release", hwH)
callSym(cpu, plat, "AHardwareBuffer_release", hwH) -- destroyed
local okDescDead, errDescDead = pcall(function()
	callSym(cpu, plat, "AHardwareBuffer_describe", hwH, DESC_VA)
end)
emitU32(if (not okDescDead and string.find(tostring(errDescDead), "FAIL_CLOSED_AHARDWAREBUFFER_INVALID_HANDLE", 1, true) ~= nil) then 1 else 0)

-- ============================================================================
-- 3. Full Vulkan 1.1 Protocol Unit Vector -> SKYVK001 Stream + Roblox Adapter
-- ============================================================================
emitTag("VK_PIPELINE")
local SCR = ARENA_BASE + 0x2000
local STR_VA = ARENA_BASE + 0x4000
local liveWin = AndroidWindow.createWindow(aw, 1280, 720, 1)

local function resolveInstProc(instVa: number, name: string): number
	writeCStr(cpu, STR_VA, name)
	callTramp(cpu, gGipa, instVa, STR_VA)
	local lo, _ = AArch64Cpu.getX(cpu, 0)
	return bit32.band(lo, 0xFFFFFFFF)
end

-- Negative: global gipa rejects device proc
emitU32(resolveInstProc(0, "vkCreateDevice")) -- 0

-- Enumerate version / extensions / layers
callTramp(cpu, gEnumVer, SCR + 0x00)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x00)) -- 0x00401000
callTramp(cpu, gEnumExt, 0, SCR + 0x04, 0)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x04)) -- 2
callTramp(cpu, gEnumLay, SCR + 0x08, 0)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x08)) -- 0

-- vkCreateInstance
callTramp(cpu, gCreateInst, SCR + 0x100, 0, SCR + 0x10)
local instVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x10)
emitU32(instVa)

-- Negative: unknown proc on valid instance returns 0
emitU32(resolveInstProc(instVa, "vkNonExistentProc")) -- 0

-- Enumerate physical devices + properties
local pEnumPhys = resolveInstProc(instVa, "vkEnumeratePhysicalDevices")
local pGetProps = resolveInstProc(instVa, "vkGetPhysicalDeviceProperties")
local pCreateSurf = resolveInstProc(instVa, "vkCreateAndroidSurfaceKHR")
local pGetSurfCaps = resolveInstProc(instVa, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR")
local pCreateDev = resolveInstProc(instVa, "vkCreateDevice")
local pGdpa = resolveInstProc(instVa, "vkGetDeviceProcAddr")

AArch64Cpu.storeU32(cpu, SCR + 0x18, 1)
callTramp(cpu, pEnumPhys, instVa, SCR + 0x18, SCR + 0x20)
local physVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x20)
emitU32(physVa)
callTramp(cpu, pGetProps, physVa, SCR + 0x400)
emitBytes(readCStr(cpu, SCR + 0x400 + 0x14)) -- SkyVirtualVulkanGPU

-- Negative: vkCreateAndroidSurfaceKHR with destroyed window returns -3
AArch64Cpu.storeU32(cpu, SCR + 0x120 + 0x00, 1000008000)
AArch64Cpu.storeU64(cpu, SCR + 0x120 + 0x18, winH, 0) -- destroyed winH!
callTramp(cpu, pCreateSurf, instVa, SCR + 0x120, 0, SCR + 0x28)
emitU32(AArch64Cpu.getW(cpu, 0)) -- 0xFFFFFFFD (-3)

-- Valid vkCreateAndroidSurfaceKHR (32-byte LP64 struct)
AArch64Cpu.storeU32(cpu, SCR + 0x120 + 0x00, 1000008000)
AArch64Cpu.storeU64(cpu, SCR + 0x120 + 0x18, liveWin, 0)
callTramp(cpu, pCreateSurf, instVa, SCR + 0x120, 0, SCR + 0x28)
emitU32(AArch64Cpu.getW(cpu, 0)) -- 0
local surfVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x28)
callTramp(cpu, pGetSurfCaps, physVa, surfVa, SCR + 0x800)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x800 + 0x08)) -- 1280
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x800 + 0x0C)) -- 720

-- vkCreateDevice & vkGetDeviceProcAddr
callTramp(cpu, pCreateDev, physVa, SCR + 0x140, 0, SCR + 0x30)
local devVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x30)
local function resolveDevProc(name: string): number
	writeCStr(cpu, STR_VA, name)
	callTramp(cpu, pGdpa, devVa, STR_VA)
	local lo, _ = AArch64Cpu.getX(cpu, 0)
	return bit32.band(lo, 0xFFFFFFFF)
end
-- Negative: vkGetDeviceProcAddr rejects global/instance command
emitU32(resolveDevProc("vkCreateInstance")) -- 0

callTramp(cpu, resolveDevProc("vkGetDeviceQueue"), devVa, 0, 0, SCR + 0x38)
local qVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x38)

-- Swapchain
AArch64Cpu.storeU64(cpu, SCR + 0x160 + 0x18, surfVa, 0)
AArch64Cpu.storeU32(cpu, SCR + 0x160 + 0x20, 2)
AArch64Cpu.storeU32(cpu, SCR + 0x160 + 0x24, 37) -- VK_FORMAT_R8G8B8A8_UNORM
AArch64Cpu.storeU32(cpu, SCR + 0x160 + 0x2C, 1280)
AArch64Cpu.storeU32(cpu, SCR + 0x160 + 0x30, 720)
callTramp(cpu, resolveDevProc("vkCreateSwapchainKHR"), devVa, SCR + 0x160, 0, SCR + 0x40)
local scVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x40)
callTramp(cpu, resolveDevProc("vkGetSwapchainImagesKHR"), devVa, scVa, SCR + 0x48, 0)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x48)) -- 2
callTramp(cpu, resolveDevProc("vkAcquireNextImageKHR"), devVa, scVa, 0, 0, 0, SCR + 0x4C)
emitU32(AArch64Cpu.loadU32(cpu, SCR + 0x4C)) -- 0

-- Staging/Vertex/Index/Image buffers + vkAllocateMemory + vkMapMemory + vkUnmapMemory (META_FILL_MEMORY)
-- Layout inside 256-byte memory allocation:
--   0..35   (36 B): 3 vertices (f32 XYZ): (0,0,0), (1,0,0), (0,1,0)
--   48..53  (6 B):  3 u16 indices: 0, 1, 2
--   64..127 (64 B): 4x4 RGBA8 pixels
AArch64Cpu.storeU64(cpu, SCR + 0x1C0 + 0x18, 36, 0)
AArch64Cpu.storeU32(cpu, SCR + 0x1C0 + 0x20, 0x80) -- VERTEX_BUFFER
callTramp(cpu, resolveDevProc("vkCreateBuffer"), devVa, SCR + 0x1C0, 0, SCR + 0x50)
local vbVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x50)

AArch64Cpu.storeU64(cpu, SCR + 0x1C0 + 0x18, 16, 0)
AArch64Cpu.storeU32(cpu, SCR + 0x1C0 + 0x20, 0x40) -- INDEX_BUFFER
callTramp(cpu, resolveDevProc("vkCreateBuffer"), devVa, SCR + 0x1C0, 0, SCR + 0x58)
local ibVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x58)

AArch64Cpu.storeU64(cpu, SCR + 0x1C0 + 0x18, 64, 0)
AArch64Cpu.storeU32(cpu, SCR + 0x1C0 + 0x20, 0x01) -- TRANSFER_SRC
callTramp(cpu, resolveDevProc("vkCreateBuffer"), devVa, SCR + 0x1C0, 0, SCR + 0x60)
local imgBufVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x60)

AArch64Cpu.storeU64(cpu, SCR + 0x200 + 0x10, 256, 0)
AArch64Cpu.storeU32(cpu, SCR + 0x200 + 0x18, 1) -- HOST_VISIBLE
callTramp(cpu, resolveDevProc("vkAllocateMemory"), devVa, SCR + 0x200, 0, SCR + 0x68)
local memVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x68)

callTramp(cpu, resolveDevProc("vkBindBufferMemory"), devVa, vbVa, memVa, 0)
callTramp(cpu, resolveDevProc("vkBindBufferMemory"), devVa, ibVa, memVa, 48)
callTramp(cpu, resolveDevProc("vkBindBufferMemory"), devVa, imgBufVa, memVa, 64)

callTramp(cpu, resolveDevProc("vkMapMemory"), devVa, memVa, 0, 128, 0, SCR + 0x70)
local mappedVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x70)
-- 3 vertices: (0,0,0), (1,0,0), (0,1,0)
local vBits = { 0, 0, 0, 0x3F800000, 0, 0, 0, 0x3F800000, 0 }
for i = 1, #vBits do
	AArch64Cpu.storeU32(cpu, mappedVa + (i - 1) * 4, vBits[i])
end
-- 3 u16 indices: 0, 1, 2
AArch64Cpu.storeU16(cpu, mappedVa + 48, 0)
AArch64Cpu.storeU16(cpu, mappedVa + 50, 1)
AArch64Cpu.storeU16(cpu, mappedVa + 52, 2)
-- 4x4 RGBA8 deterministic gradient
for p = 0, 15 do
	AArch64Cpu.storeU8(cpu, mappedVa + 64 + p * 4 + 0, (p * 17) % 256)
	AArch64Cpu.storeU8(cpu, mappedVa + 64 + p * 4 + 1, (p * 31) % 256)
	AArch64Cpu.storeU8(cpu, mappedVa + 64 + p * 4 + 2, (p * 47) % 256)
	AArch64Cpu.storeU8(cpu, mappedVa + 64 + p * 4 + 3, 255)
end
callTramp(cpu, resolveDevProc("vkUnmapMemory"), devVa, memVa) -- emits META_FILL_MEMORY (0x8001)

-- Image 4x4 RGBA8 + ImageView
AArch64Cpu.storeU32(cpu, SCR + 0x240 + 0x18, 37)
AArch64Cpu.storeU32(cpu, SCR + 0x240 + 0x1C, 4)
AArch64Cpu.storeU32(cpu, SCR + 0x240 + 0x20, 4)
AArch64Cpu.storeU32(cpu, SCR + 0x240 + 0x38, 0x06) -- TRANSFER_DST|SAMPLED
callTramp(cpu, resolveDevProc("vkCreateImage"), devVa, SCR + 0x240, 0, SCR + 0x78)
local imgVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x78)
callTramp(cpu, resolveDevProc("vkCreateImageView"), devVa, SCR + 0x280, 0, SCR + 0x80)

-- SPIR-V ShaderModule ([TERBATAS])
local SPIRV_VA = SCR + 0x900
AArch64Cpu.storeU32(cpu, SPIRV_VA + 0, 0x07230203) -- SPIR-V magic
AArch64Cpu.storeU32(cpu, SPIRV_VA + 4, 0x00010000) -- v1.0
AArch64Cpu.storeU32(cpu, SPIRV_VA + 8, 0)
AArch64Cpu.storeU32(cpu, SPIRV_VA + 12, 1)
AArch64Cpu.storeU32(cpu, SPIRV_VA + 16, 0)
AArch64Cpu.storeU64(cpu, SCR + 0x2A0 + 0x18, 20, 0)
AArch64Cpu.storeU64(cpu, SCR + 0x2A0 + 0x20, SPIRV_VA, 0)
callTramp(cpu, resolveDevProc("vkCreateShaderModule"), devVa, SCR + 0x2A0, 0, SCR + 0x88)
local shVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x88)

-- RenderPass, Framebuffer, PipelineLayout, GraphicsPipeline ([TERBATAS])
callTramp(cpu, resolveDevProc("vkCreateRenderPass"), devVa, SCR + 0x2C0, 0, SCR + 0x90)
local rpVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x90)
callTramp(cpu, resolveDevProc("vkCreateFramebuffer"), devVa, SCR + 0x2C0, 0, SCR + 0x98)
local fbVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0x98)
callTramp(cpu, resolveDevProc("vkCreatePipelineLayout"), devVa, SCR + 0x2C0, 0, SCR + 0xA0)
local plVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0xA0)

-- PipelineShaderStageCreateInfo @ SCR+0x300, GraphicsPipelineCreateInfo @ SCR+0x340
AArch64Cpu.storeU64(cpu, SCR + 0x300 + 0x18, shVa, 0)
AArch64Cpu.storeU32(cpu, SCR + 0x340 + 0x14, 1)
AArch64Cpu.storeU64(cpu, SCR + 0x340 + 0x18, SCR + 0x300, 0)
callTramp(cpu, resolveDevProc("vkCreateGraphicsPipelines"), devVa, 0, 1, SCR + 0x340, 0, SCR + 0xA8)
local pipeVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0xA8)

-- Fence, Semaphore, Event, CommandPool, CommandBuffer
AArch64Cpu.storeU32(cpu, SCR + 0x3D0 + 0x10, 0) -- unsignaled
callTramp(cpu, resolveDevProc("vkCreateFence"), devVa, SCR + 0x3D0, 0, SCR + 0xB0)
local fenceVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0xB0)
callTramp(cpu, resolveDevProc("vkGetFenceStatus"), devVa, fenceVa)
emitU32(AArch64Cpu.getW(cpu, 0)) -- 1 (VK_NOT_READY)
callTramp(cpu, resolveDevProc("vkCreateSemaphore"), devVa, SCR + 0x3D0, 0, SCR + 0xB8)
callTramp(cpu, resolveDevProc("vkCreateEvent"), devVa, SCR + 0x3D0, 0, SCR + 0xC0)
local evVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0xC0)
callTramp(cpu, resolveDevProc("vkCreateCommandPool"), devVa, SCR + 0x3D0, 0, SCR + 0xC8)
AArch64Cpu.storeU32(cpu, SCR + 0x3E0 + 0x1C, 1)
callTramp(cpu, resolveDevProc("vkAllocateCommandBuffers"), devVa, SCR + 0x3E0, SCR + 0xD0)
local cbVa, _ = AArch64Cpu.loadU64(cpu, SCR + 0xD0)

-- Record draw + image copy + viewport + push constants + renderpass + submit + present
callTramp(cpu, resolveDevProc("vkBeginCommandBuffer"), cbVa, SCR + 0x3F0)
-- vkCmdCopyBufferToImage (4x4)
AArch64Cpu.storeU64(cpu, SCR + 0xA00 + 0x00, 0, 0)
AArch64Cpu.storeU32(cpu, SCR + 0xA00 + 0x2C, 4)
AArch64Cpu.storeU32(cpu, SCR + 0xA00 + 0x30, 4)
AArch64Cpu.storeU32(cpu, SCR + 0xA00 + 0x34, 1)
callTramp(cpu, resolveDevProc("vkCmdCopyBufferToImage"), cbVa, imgBufVa, imgVa, 7, 1, SCR + 0xA00)

-- vkCmdBeginRenderPass
local CLR_VA = SCR + 0xA80
AArch64Cpu.storeU32(cpu, CLR_VA + 0, 0x3E4CCCCD) -- 0.2f
AArch64Cpu.storeU32(cpu, CLR_VA + 4, 0x3ECCCCCD) -- 0.4f
AArch64Cpu.storeU32(cpu, CLR_VA + 8, 0x3F19999A) -- 0.6f
AArch64Cpu.storeU32(cpu, CLR_VA + 12, 0x3F800000) -- 1.0f
AArch64Cpu.storeU32(cpu, CLR_VA + 16, 0x3F800000) -- depth 1.0f
AArch64Cpu.storeU64(cpu, SCR + 0xAC0 + 0x10, rpVa, 0)
AArch64Cpu.storeU64(cpu, SCR + 0xAC0 + 0x18, fbVa, 0)
AArch64Cpu.storeU32(cpu, SCR + 0xAC0 + 0x28, 1280)
AArch64Cpu.storeU32(cpu, SCR + 0xAC0 + 0x2C, 720)
AArch64Cpu.storeU32(cpu, SCR + 0xAC0 + 0x30, 2)
AArch64Cpu.storeU64(cpu, SCR + 0xAC0 + 0x38, CLR_VA, 0)
callTramp(cpu, resolveDevProc("vkCmdBeginRenderPass"), cbVa, SCR + 0xAC0, 0)

callTramp(cpu, resolveDevProc("vkCmdBindPipeline"), cbVa, 0, pipeVa)
-- Viewport (1280 x 720) & Scissor
AArch64Cpu.storeU32(cpu, SCR + 0xB20 + 0, 0)
AArch64Cpu.storeU32(cpu, SCR + 0xB20 + 4, 0)
AArch64Cpu.storeU32(cpu, SCR + 0xB20 + 8, 0x44A00000) -- 1280.0f
AArch64Cpu.storeU32(cpu, SCR + 0xB20 + 12, 0x44340000) -- 720.0f
AArch64Cpu.storeU32(cpu, SCR + 0xB20 + 16, 0) -- 0.0f
AArch64Cpu.storeU32(cpu, SCR + 0xB20 + 20, 0x3F800000) -- 1.0f
callTramp(cpu, resolveDevProc("vkCmdSetViewport"), cbVa, 0, 1, SCR + 0xB20)
AArch64Cpu.storeU32(cpu, SCR + 0xB40 + 8, 1280)
AArch64Cpu.storeU32(cpu, SCR + 0xB40 + 12, 720)
callTramp(cpu, resolveDevProc("vkCmdSetScissor"), cbVa, 0, 1, SCR + 0xB40)

-- PushConstants: 64-byte identity + translation (1, 2, -5)
local MVP_VA = SCR + 0xB60
for i = 0, 15 do
	AArch64Cpu.storeU32(cpu, MVP_VA + i * 4, 0)
end
AArch64Cpu.storeU32(cpu, MVP_VA + 0 * 4, 0x3F800000)
AArch64Cpu.storeU32(cpu, MVP_VA + 5 * 4, 0x3F800000)
AArch64Cpu.storeU32(cpu, MVP_VA + 10 * 4, 0x3F800000)
AArch64Cpu.storeU32(cpu, MVP_VA + 15 * 4, 0x3F800000)
AArch64Cpu.storeU32(cpu, MVP_VA + 12 * 4, 0x3F800000) -- tx = 1.0
AArch64Cpu.storeU32(cpu, MVP_VA + 13 * 4, 0x40000000) -- ty = 2.0
AArch64Cpu.storeU32(cpu, MVP_VA + 14 * 4, 0xC0A00000) -- tz = -5.0
callTramp(cpu, resolveDevProc("vkCmdPushConstants"), cbVa, plVa, 1, 0, 64, MVP_VA)

-- Bind VB, IB & DrawIndexed
AArch64Cpu.storeU64(cpu, SCR + 0xBC0, vbVa, 0)
AArch64Cpu.storeU64(cpu, SCR + 0xBC8, 0, 0)
callTramp(cpu, resolveDevProc("vkCmdBindVertexBuffers"), cbVa, 0, 1, SCR + 0xBC0, SCR + 0xBC8)
callTramp(cpu, resolveDevProc("vkCmdBindIndexBuffer"), cbVa, ibVa, 0, 0) -- UINT16
callTramp(cpu, resolveDevProc("vkCmdDrawIndexed"), cbVa, 3, 1, 0, 0, 0)
callTramp(cpu, resolveDevProc("vkCmdSetEvent"), cbVa, evVa, 0x200)
callTramp(cpu, resolveDevProc("vkCmdEndRenderPass"), cbVa)
callTramp(cpu, resolveDevProc("vkEndCommandBuffer"), cbVa)
callTramp(cpu, resolveDevProc("vkQueueSubmit"), qVa, 1, SCR + 0xBE0, fenceVa)
callTramp(cpu, resolveDevProc("vkGetFenceStatus"), devVa, fenceVa)
emitU32(AArch64Cpu.getW(cpu, 0)) -- 0 (VK_SUCCESS, signaled!)

AArch64Cpu.storeU32(cpu, SCR + 0xC00 + 0x20, 1)
AArch64Cpu.storeU64(cpu, SCR + 0xC00 + 0x28, SCR + 0x40, 0) -- &scVa
AArch64Cpu.storeU64(cpu, SCR + 0xC00 + 0x30, SCR + 0x4C, 0) -- &imgIdx
callTramp(cpu, resolveDevProc("vkQueuePresentKHR"), qVa, SCR + 0xC00)

local vkStream = VulkanRecorder.serializeStream(vk)
emitU32(vk.recordCount)
emitU32(vk.rollingFnv1a)
emitU32(vk.terbatasShaderCount)
emitU32(vk.fillMemoryCount)
emitU32(vk.drawCount)
emitU32(vk.presentCount)
emitBuf(vkStream)

-- ============================================================================
-- 4. RobloxRenderAdapter Headless Translation & Fail-Closed Budget/Empty Proofs
-- ============================================================================
emitTag("ROBLOX_BRIDGE")
local hs = RobloxRenderAdapter.newHeadlessSink()
RobloxRenderAdapter.translateFrame(hs.sink, VulkanRecorder.extractFrameInput(vk))
emitU32(hs.meshCount) -- 1
emitU32(hs.totalVertices) -- 3
emitU32(hs.totalTriangles) -- 1
emitU32(hs.imageCount) -- 1
emitU32(hs.totalImageBytes) -- 64
emitU32(hs.outputDigestFnv1a)
emitBytes(hs.shaderClassifications[1] or "") -- "[TERBATAS]"

-- Negative: destroyed handle trap
callTramp(cpu, resolveDevProc("vkDestroyBuffer"), devVa, vbVa, 0)
local okBadHandle, errBadHandle = pcall(function()
	callTramp(cpu, resolveDevProc("vkDestroyBuffer"), devVa, vbVa, 0)
end)
emitU32(if (not okBadHandle and string.find(tostring(errBadHandle), "FAIL_CLOSED_VK_INVALID_HANDLE", 1, true) ~= nil) then 1 else 0)

-- Negative: EditableMesh > 60,000 vertex budget fail-closed
local okMeshCap, errMeshCap = pcall(function()
	local hsCap = RobloxRenderAdapter.newHeadlessSink()
	RobloxRenderAdapter.translateFrame(hsCap.sink, {
		meshes = {
			{
				vertexBuffer = buffer.create(12),
				vertexCount = 60001,
				indexBuffer = nil,
				indexCount = 0,
				indexIsU32 = false,
				shaderModuleId = 0,
				pipelineId = 0,
			},
		},
		images = {},
	})
end)
emitU32(if (not okMeshCap and string.find(tostring(errMeshCap), "FAIL_CLOSED_ROBLOX_EDITABLEMESH_BUDGET_EXCEEDED", 1, true) ~= nil) then 1 else 0)

-- Negative: EditableImage > 1024x1024 budget fail-closed
local okImgCap, errImgCap = pcall(function()
	local hsCap = RobloxRenderAdapter.newHeadlessSink()
	RobloxRenderAdapter.translateFrame(hsCap.sink, {
		meshes = {},
		images = { { width = 2048, height = 1024, rgba8Buffer = buffer.create(4) } },
	})
end)
emitU32(if (not okImgCap and string.find(tostring(errImgCap), "FAIL_CLOSED_ROBLOX_EDITABLEIMAGE_BUDGET_EXCEEDED", 1, true) ~= nil) then 1 else 0)

-- Zero-Dummy-Geometry Proof: empty recorder stream emits 0 meshes and 0 images
local emptyVk = VulkanRecorder.new(aw)
local emptyHs = RobloxRenderAdapter.newHeadlessSink()
RobloxRenderAdapter.translateFrame(emptyHs.sink, VulkanRecorder.extractFrameInput(emptyVk))
emitU32(emptyHs.meshCount) -- 0
emitU32(emptyHs.imageCount) -- 0
emitU32(emptyHs.drawBatchCount) -- 0
emitU32(emptyHs.outputDigestFnv1a)

local fullOut = table.concat(outChunks)
local outBuf = buffer.create(#fullOut)
buffer.writestring(outBuf, 0, fullOut, #fullOut)
return outBuf
