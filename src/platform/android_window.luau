--!strict
--!native
--!optimize 2

--[[
	src/platform/android_window.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Deterministic opt-in Layer-4 Android NDK `ANativeWindow_*` & `AHardwareBuffer_*` (`9` `libandroid.so`
	`.plt` imports) stateful handle pool.
	Guarantees:
	  - `ANativeWindow_fromSurface` returns a handle with `refCount = 1` (implicit NDK acquire).
	  - `AHardwareBuffer_fromHardwareBuffer` returns a handle WITHOUT incrementing `refCount`
	    (NDK `<android/hardware_buffer_jni.h>` contract; callers must invoke `AHardwareBuffer_acquire`).
	  - `AHardwareBuffer_describe` writes the exact 40-byte (`0x28 B`) AAPCS64 `AHardwareBuffer_Desc`
	    struct with zero padding holes.
	  - Invalid, NULL, or released handles fail closed cleanly; zero silent no-op stubs.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local ErrnoDefs = require("./errno_defs")

type CpuState = AArch64Cpu.CpuState

export type WindowRecord = {
	handleVa: number,
	width: number,
	height: number,
	format: number,
	refCount: number,
	destroyed: boolean,
}

export type HardwareBufferRecord = {
	handleVa: number,
	width: number,
	height: number,
	layers: number,
	format: number,
	usageLo: number,
	usageHi: number,
	stride: number,
	refCount: number,
	destroyed: boolean,
}

export type AndroidWindowState = {
	windowsByHandle: { [number]: WindowRecord },
	surfaceToWindow: { [number]: number },
	buffersByHandle: { [number]: HardwareBufferRecord },
	javaHwBufToNative: { [number]: number },
	nextWindowOffset: number,
	nextBufferOffset: number,
	acquireWindowCalls: number,
	releaseWindowCalls: number,
	getWidthCalls: number,
	getHeightCalls: number,
	acquireBufferCalls: number,
	releaseBufferCalls: number,
	describeCalls: number,
}

local HANDLE_STRIDE = 16

local AndroidWindow = {}

function AndroidWindow.new(): AndroidWindowState
	return {
		windowsByHandle = {},
		surfaceToWindow = {},
		buffersByHandle = {},
		javaHwBufToNative = {},
		nextWindowOffset = 0,
		nextBufferOffset = 0,
		acquireWindowCalls = 0,
		releaseWindowCalls = 0,
		getWidthCalls = 0,
		getHeightCalls = 0,
		acquireBufferCalls = 0,
		releaseBufferCalls = 0,
		describeCalls = 0,
	}
end

function AndroidWindow.createWindow(
	st: AndroidWindowState,
	width: number,
	height: number,
	format: number?
): number
	local handleVa = ErrnoDefs.ANATIVE_WINDOW_POOL_BASE + st.nextWindowOffset
	st.nextWindowOffset += HANDLE_STRIDE
	st.windowsByHandle[handleVa] = {
		handleVa = handleVa,
		width = bit32.band(width, 0xFFFFFFFF),
		height = bit32.band(height, 0xFFFFFFFF),
		format = if format ~= nil then bit32.band(format, 0xFFFFFFFF) else 1, -- WINDOW_FORMAT_RGBA_8888
		refCount = 1,
		destroyed = false,
	}
	return handleVa
end

function AndroidWindow.registerJavaSurface(
	st: AndroidWindowState,
	javaSurfaceHandle: number,
	width: number,
	height: number,
	format: number?
): number
	local handleVa = ErrnoDefs.ANATIVE_WINDOW_POOL_BASE + st.nextWindowOffset
	st.nextWindowOffset += HANDLE_STRIDE
	-- Registered Surface starts at refCount = 0; `ANativeWindow_fromSurface` acquires +1 per NDK spec.
	st.windowsByHandle[handleVa] = {
		handleVa = handleVa,
		width = bit32.band(width, 0xFFFFFFFF),
		height = bit32.band(height, 0xFFFFFFFF),
		format = if format ~= nil then bit32.band(format, 0xFFFFFFFF) else 1,
		refCount = 0,
		destroyed = false,
	}
	st.surfaceToWindow[bit32.band(javaSurfaceHandle, 0xFFFFFFFF)] = handleVa
	return handleVa
end

function AndroidWindow.registerJavaHardwareBuffer(
	st: AndroidWindowState,
	javaHwBufHandle: number,
	width: number,
	height: number,
	layers: number,
	format: number,
	usageLo: number,
	usageHi: number,
	stride: number,
	initialRefCount: number?
): number
	local handleVa = ErrnoDefs.AHARDWARE_BUFFER_POOL_BASE + st.nextBufferOffset
	st.nextBufferOffset += HANDLE_STRIDE
	st.buffersByHandle[handleVa] = {
		handleVa = handleVa,
		width = bit32.band(width, 0xFFFFFFFF),
		height = bit32.band(height, 0xFFFFFFFF),
		layers = bit32.band(layers, 0xFFFFFFFF),
		format = bit32.band(format, 0xFFFFFFFF),
		usageLo = bit32.band(usageLo, 0xFFFFFFFF),
		usageHi = bit32.band(usageHi, 0xFFFFFFFF),
		stride = bit32.band(stride, 0xFFFFFFFF),
		refCount = if initialRefCount ~= nil then initialRefCount else 1,
		destroyed = false,
	}
	st.javaHwBufToNative[bit32.band(javaHwBufHandle, 0xFFFFFFFF)] = handleVa
	return handleVa
end

function AndroidWindow.getLiveWindow(st: AndroidWindowState, handleLo: number, handleHi: number): WindowRecord?
	if handleHi ~= 0 or handleLo == 0 then
		return nil
	end
	local rec = st.windowsByHandle[bit32.band(handleLo, 0xFFFFFFFF)]
	if rec == nil or rec.destroyed or rec.refCount <= 0 then
		return nil
	end
	return rec
end

function AndroidWindow.registerLayer4Handlers(st: AndroidWindowState, regSym: (string, (CpuState) -> ()) -> ())
	-- 1. ANativeWindow_fromSurface(JNIEnv* env, jobject surface) -> ANativeWindow* (acquires refCount +1)
	regSym("ANativeWindow_fromSurface", function(cpu: CpuState)
		local envLo, envHi = AArch64Cpu.getX(cpu, 0)
		local surfLo, surfHi = AArch64Cpu.getX(cpu, 1)
		if (envLo == 0 and envHi == 0) or (surfLo == 0 and surfHi == 0) or surfHi ~= 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local winVa = st.surfaceToWindow[bit32.band(surfLo, 0xFFFFFFFF)]
		if winVa == nil then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local rec = st.windowsByHandle[winVa]
		if rec == nil or rec.destroyed then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		rec.refCount += 1
		AArch64Cpu.setX(cpu, 0, winVa, 0)
	end)

	-- 2. ANativeWindow_acquire(ANativeWindow* window)
	regSym("ANativeWindow_acquire", function(cpu: CpuState)
		st.acquireWindowCalls += 1
		local wLo, wHi = AArch64Cpu.getX(cpu, 0)
		local rec = AndroidWindow.getLiveWindow(st, wLo, wHi)
		if rec == nil then
			error(string.format("FAIL_CLOSED_ANATIVEWINDOW_INVALID_HANDLE: op=acquire handle=0x%08X_%08X", wHi, wLo))
		end
		rec.refCount += 1
	end)

	-- 3. ANativeWindow_release(ANativeWindow* window)
	regSym("ANativeWindow_release", function(cpu: CpuState)
		st.releaseWindowCalls += 1
		local wLo, wHi = AArch64Cpu.getX(cpu, 0)
		local rec = AndroidWindow.getLiveWindow(st, wLo, wHi)
		if rec == nil then
			error(string.format("FAIL_CLOSED_ANATIVEWINDOW_INVALID_HANDLE: op=release handle=0x%08X_%08X", wHi, wLo))
		end
		rec.refCount -= 1
		if rec.refCount == 0 then
			rec.destroyed = true
		end
	end)

	-- 4. ANativeWindow_getWidth(ANativeWindow* window) -> int32_t (negative -EINVAL on invalid handle)
	regSym("ANativeWindow_getWidth", function(cpu: CpuState)
		st.getWidthCalls += 1
		local wLo, wHi = AArch64Cpu.getX(cpu, 0)
		local rec = AndroidWindow.getLiveWindow(st, wLo, wHi)
		if rec == nil then
			AArch64Cpu.setW(cpu, 0, bit32.band(-ErrnoDefs.EINVAL, 0xFFFFFFFF))
			return
		end
		AArch64Cpu.setW(cpu, 0, rec.width)
	end)

	-- 5. ANativeWindow_getHeight(ANativeWindow* window) -> int32_t (negative -EINVAL on invalid handle)
	regSym("ANativeWindow_getHeight", function(cpu: CpuState)
		st.getHeightCalls += 1
		local wLo, wHi = AArch64Cpu.getX(cpu, 0)
		local rec = AndroidWindow.getLiveWindow(st, wLo, wHi)
		if rec == nil then
			AArch64Cpu.setW(cpu, 0, bit32.band(-ErrnoDefs.EINVAL, 0xFFFFFFFF))
			return
		end
		AArch64Cpu.setW(cpu, 0, rec.height)
	end)

	-- 6. AHardwareBuffer_fromHardwareBuffer(JNIEnv* env, jobject hardwareBufferObj) -> AHardwareBuffer*
	-- NDK contract: does NOT increment refCount; caller must explicitly call AHardwareBuffer_acquire().
	regSym("AHardwareBuffer_fromHardwareBuffer", function(cpu: CpuState)
		local envLo, envHi = AArch64Cpu.getX(cpu, 0)
		local objLo, objHi = AArch64Cpu.getX(cpu, 1)
		if (envLo == 0 and envHi == 0) or (objLo == 0 and objHi == 0) or objHi ~= 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local bufVa = st.javaHwBufToNative[bit32.band(objLo, 0xFFFFFFFF)]
		if bufVa == nil then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		local rec = st.buffersByHandle[bufVa]
		if rec == nil or rec.destroyed or rec.refCount <= 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		AArch64Cpu.setX(cpu, 0, bufVa, 0)
	end)

	-- 7. AHardwareBuffer_acquire(AHardwareBuffer* buffer)
	regSym("AHardwareBuffer_acquire", function(cpu: CpuState)
		st.acquireBufferCalls += 1
		local bLo, bHi = AArch64Cpu.getX(cpu, 0)
		if bHi ~= 0 or bLo == 0 then
			error(string.format("FAIL_CLOSED_AHARDWAREBUFFER_INVALID_HANDLE: op=acquire handle=0x%08X_%08X", bHi, bLo))
		end
		local rec = st.buffersByHandle[bit32.band(bLo, 0xFFFFFFFF)]
		if rec == nil or rec.destroyed or rec.refCount <= 0 then
			error(string.format("FAIL_CLOSED_AHARDWAREBUFFER_INVALID_HANDLE: op=acquire handle=0x%08X_%08X", bHi, bLo))
		end
		rec.refCount += 1
	end)

	-- 8. AHardwareBuffer_release(AHardwareBuffer* buffer)
	regSym("AHardwareBuffer_release", function(cpu: CpuState)
		st.releaseBufferCalls += 1
		local bLo, bHi = AArch64Cpu.getX(cpu, 0)
		if bHi ~= 0 or bLo == 0 then
			error(string.format("FAIL_CLOSED_AHARDWAREBUFFER_INVALID_HANDLE: op=release handle=0x%08X_%08X", bHi, bLo))
		end
		local rec = st.buffersByHandle[bit32.band(bLo, 0xFFFFFFFF)]
		if rec == nil or rec.destroyed or rec.refCount <= 0 then
			error(string.format("FAIL_CLOSED_AHARDWAREBUFFER_INVALID_HANDLE: op=release handle=0x%08X_%08X", bHi, bLo))
		end
		rec.refCount -= 1
		if rec.refCount == 0 then
			rec.destroyed = true
		end
	end)

	-- 9. AHardwareBuffer_describe(const AHardwareBuffer* buffer, AHardwareBuffer_Desc* outDesc)
	-- Exact 40-byte (0x28 B) AAPCS64 struct layout, zero padding holes.
	regSym("AHardwareBuffer_describe", function(cpu: CpuState)
		st.describeCalls += 1
		local bLo, bHi = AArch64Cpu.getX(cpu, 0)
		local outLo, outHi = AArch64Cpu.getX(cpu, 1)
		if bHi ~= 0 or bLo == 0 or outHi ~= 0 or outLo == 0 then
			error(
				string.format(
					"FAIL_CLOSED_AHARDWAREBUFFER_INVALID_DESCRIBE: buf=0x%08X_%08X out=0x%08X_%08X",
					bHi,
					bLo,
					outHi,
					outLo
				)
			)
		end
		local rec = st.buffersByHandle[bit32.band(bLo, 0xFFFFFFFF)]
		if rec == nil or rec.destroyed or rec.refCount <= 0 then
			error(string.format("FAIL_CLOSED_AHARDWAREBUFFER_INVALID_HANDLE: op=describe handle=0x%08X_%08X", bHi, bLo))
		end
		local dst = bit32.band(outLo, 0xFFFFFFFF)
		AArch64Cpu.storeU32(cpu, dst + 0x00, rec.width)
		AArch64Cpu.storeU32(cpu, dst + 0x04, rec.height)
		AArch64Cpu.storeU32(cpu, dst + 0x08, rec.layers)
		AArch64Cpu.storeU32(cpu, dst + 0x0C, rec.format)
		AArch64Cpu.storeU64(cpu, dst + 0x10, rec.usageLo, rec.usageHi)
		AArch64Cpu.storeU32(cpu, dst + 0x18, rec.stride)
		AArch64Cpu.storeU32(cpu, dst + 0x1C, 0) -- rfu0
		AArch64Cpu.storeU64(cpu, dst + 0x20, 0, 0) -- rfu1
	end)
end

return AndroidWindow
