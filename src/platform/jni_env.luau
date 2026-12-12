--!strict
--!native
--!optimize 2

--[[
	src/platform/jni_env.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Deterministic minimal Android `JavaVM` (`JNIInvokeInterface` @ `0x7FFD1000`) & `JNIEnv`
	(`JNINativeInterface` @ `0x7FFD2000`) function-table harness.
	- Every implemented JNI slot points to an aligned synthetic trampoline RVA (`0x7F100400 + idx*4`).
	- Every unimplemented `JavaVM` (`0..15`) and `JNIEnv` (`0..239`) slot points to a unique aligned
	  synthetic trap RVA (`0x7F100800..0x7F100BFC`) that fails closed with:
	    `FAIL_CLOSED_JNI_SLOT_UNIMPLEMENTED: table=%s slot_offset=0x%03X lr=0x%08X`
	- Parses exact ARM64 AAPCS64 `va_list` (`__stack`, `__gr_top`, `__vr_top`, `__gr_offs`, `__vr_offs`)
	  for `CallObjectMethodV`, `CallIntMethodV`, and `CallFloatMethodV`.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")
local ErrnoDefs = require("./errno_defs")

type CpuState = AArch64Cpu.CpuState

export type JniConfig = {
	buildConfig: { [string]: string }?,
	appVersion: string?,
	appBuildVersion: number?,
	platformName: string?,
	displayMaxRefreshRate: number?,
	displayXdpi: number?,
	displayYdpi: number?,
	displaySizeInInches: number?,
	displayDensity: number?,
	forceFindClassFallback: boolean?,
	logoSoundReleased: boolean?,
	destroyAfterJniCalls: number?,
	destroyFlagVa: number?,
	thermalStatus: number?,
}

export type JniState = {
	config: JniConfig,
	enableLayer3: boolean,
	enableLayer4: boolean,
	enableLayer6: boolean,
	enablePostL6Tail: boolean,
	enableS51Jni: boolean,
	logoSoundReleased: boolean,
	destroyAfterJniCalls: number,
	destroyFlagVa: number,
	layer3EventCount: number,
	jniEvents: { string },
	jniEventDigestFnv1a: number,
	activityObjVa: number,
	classLoaderObjVa: number,
	classByHandle: { [number]: string },
	classByName: { [string]: number },
	methodByHandle: { [number]: { cls: string, name: string, sig: string } },
	fieldByHandle: { [number]: { cls: string, name: string, sig: string } },
	stringByHandle: { [number]: string },
	utfPtrByHandle: { [number]: number },
	globalRefs: { [number]: number },
	nextHandleOffset: number,
	nextStrOffset: number,
	pendingException: boolean,
	callCount: number,
	implementedSlotsCount: number,
	failClosedSlotsCount: number,
}

local JNI_VM_SLOTS = 16
local JNI_ENV_SLOTS = 240 -- covers 0x000..0x778 (includes +0x720 ExceptionCheck)

local JNI_IMPL_BASE = 0x7F100400
local JNI_TRAP_VM_BASE = 0x7F100800
local JNI_TRAP_ENV_BASE = 0x7F100840

local JniEnv = {}

JniEnv.JNI_VM_SLOTS = JNI_VM_SLOTS
JniEnv.JNI_ENV_SLOTS = JNI_ENV_SLOTS
JniEnv.JNI_IMPL_BASE = JNI_IMPL_BASE
JniEnv.JNI_TRAP_VM_BASE = JNI_TRAP_VM_BASE
JniEnv.JNI_TRAP_ENV_BASE = JNI_TRAP_ENV_BASE

-- Fixed aligned synthetic trampoline RVAs (4-byte aligned for ARM64 PC compatibility in Unicorn)
local TRAMP_VM_ATTACH = JNI_IMPL_BASE + 0 * 4
local TRAMP_VM_DETACH = JNI_IMPL_BASE + 1 * 4
local TRAMP_VM_GETENV = JNI_IMPL_BASE + 2 * 4
local TRAMP_ENV_FIND_CLASS = JNI_IMPL_BASE + 4 * 4
local TRAMP_ENV_EXCEPTION_CLEAR = JNI_IMPL_BASE + 5 * 4
local TRAMP_ENV_NEW_GLOBAL_REF = JNI_IMPL_BASE + 6 * 4
local TRAMP_ENV_DEL_GLOBAL_REF = JNI_IMPL_BASE + 7 * 4
local TRAMP_ENV_DEL_LOCAL_REF = JNI_IMPL_BASE + 8 * 4
local TRAMP_ENV_GET_OBJECT_CLASS = JNI_IMPL_BASE + 9 * 4
local TRAMP_ENV_GET_METHOD_ID = JNI_IMPL_BASE + 10 * 4
local TRAMP_ENV_CALL_OBJ_V = JNI_IMPL_BASE + 11 * 4
local TRAMP_ENV_CALL_INT_V = JNI_IMPL_BASE + 12 * 4
local TRAMP_ENV_CALL_FLOAT_V = JNI_IMPL_BASE + 13 * 4
local TRAMP_ENV_GET_STATIC_FIELD_ID = JNI_IMPL_BASE + 14 * 4
local TRAMP_ENV_GET_STATIC_OBJ_FIELD = JNI_IMPL_BASE + 15 * 4
local TRAMP_ENV_NEW_STRING_UTF = JNI_IMPL_BASE + 16 * 4
local TRAMP_ENV_GET_STRING_UTF_CHARS = JNI_IMPL_BASE + 17 * 4
local TRAMP_ENV_REL_STRING_UTF_CHARS = JNI_IMPL_BASE + 18 * 4
local TRAMP_ENV_GET_JAVA_VM = JNI_IMPL_BASE + 19 * 4
local TRAMP_ENV_EXCEPTION_CHECK = JNI_IMPL_BASE + 20 * 4
local TRAMP_ENV_CALL_VOID_V = JNI_IMPL_BASE + 21 * 4
local TRAMP_ENV_CALL_BOOL_V = JNI_IMPL_BASE + 22 * 4

local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193

local function fnv1aUpdateByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
end

local function fnv1aUpdateU32(h: number, v: number): number
	local cur = fnv1aUpdateByte(h, v)
	cur = fnv1aUpdateByte(cur, bit32.rshift(v, 8))
	cur = fnv1aUpdateByte(cur, bit32.rshift(v, 16))
	return fnv1aUpdateByte(cur, bit32.rshift(v, 24))
end

local function recordLayer3Event(st: JniState, ev: string)
	table.insert(st.jniEvents, ev)
	local h = fnv1aUpdateU32(st.jniEventDigestFnv1a, #ev)
	for i = 1, #ev do
		h = fnv1aUpdateByte(h, string.byte(ev, i))
	end
	st.jniEventDigestFnv1a = h
	st.layer3EventCount += 1
end

local function allocHandle(st: JniState): number
	local va = ErrnoDefs.JNI_HANDLE_POOL_BASE + st.nextHandleOffset
	st.nextHandleOffset += 8
	return va
end

local function internClass(st: JniState, clsName: string): number
	local norm = string.gsub(clsName, "%.", "/")
	local existing = st.classByName[norm]
	if existing ~= nil then
		return existing
	end
	local h = allocHandle(st)
	st.classByName[norm] = h
	st.classByHandle[h] = norm
	return h
end

local function internStringObj(st: JniState, text: string): number
	local h = allocHandle(st)
	st.stringByHandle[h] = text
	return h
end

local function writeUtfPool(st: JniState, cpu: CpuState, text: string): number
	local n = #text
	local dst = ErrnoDefs.JNI_STR_POOL_BASE + st.nextStrOffset
	if dst + n + 1 > ErrnoDefs.JNI_STR_POOL_LIMIT then
		error("FAIL_CLOSED_JNI_STR_POOL_EXHAUSTED")
	end
	for i = 1, n do
		AArch64Cpu.storeU8(cpu, dst + i - 1, string.byte(text, i))
	end
	AArch64Cpu.storeU8(cpu, dst + n, 0)
	st.nextStrOffset += ((n + 1 + 7) // 8) * 8
	return dst
end

-- Reads one 64-bit GP argument from an ARM64 AAPCS64 `va_list` pointer at `vaPtr`.
local function readVaListPtrArg(cpu: CpuState, vaPtr: number): number
	local a = bit32.band(vaPtr, 0xFFFFFFFF)
	local grTopLo, _ = AArch64Cpu.loadU64(cpu, a + 8)
	local grOffsU32 = AArch64Cpu.loadU32(cpu, a + 24)
	local grOffs = if grOffsU32 >= 0x80000000 then grOffsU32 - 4294967296 else grOffsU32
	if grOffs < 0 then
		local argAddr = bit32.band(grTopLo + grOffs, 0xFFFFFFFF)
		AArch64Cpu.storeU32(cpu, a + 24, bit32.band(grOffs + 8, 0xFFFFFFFF))
		local vLo, _ = AArch64Cpu.loadU64(cpu, argAddr)
		return bit32.band(vLo, 0xFFFFFFFF)
	end
	local stackLo, _ = AArch64Cpu.loadU64(cpu, a + 0)
	local argAddr = bit32.band(stackLo, 0xFFFFFFFF)
	AArch64Cpu.storeU64(cpu, a + 0, bit32.band(stackLo + 8, 0xFFFFFFFF), 0)
	local vLo, _ = AArch64Cpu.loadU64(cpu, argAddr)
	return bit32.band(vLo, 0xFFFFFFFF)
end

function JniEnv.new(config: JniConfig?, enableLayer3: boolean?, enableLayer4: boolean?, enableLayer6: boolean?, enablePostL6Tail: boolean?, enableS51Jni: boolean?): JniState
	local cfg: JniConfig = config or {}
	local s51Jni = enableS51Jni == true
	local postL6 = (enablePostL6Tail == true) or s51Jni
	local l6 = (enableLayer6 == true) or postL6
	local l4 = (enableLayer4 == true) or l6
	local l3 = (enableLayer3 == true) or l4
	local logoRel = if cfg.logoSoundReleased ~= nil then cfg.logoSoundReleased else true
	local st: JniState = {
		config = cfg,
		enableLayer3 = l3,
		enableLayer4 = l4,
		enableLayer6 = l6,
		enablePostL6Tail = postL6,
		enableS51Jni = s51Jni,
		logoSoundReleased = logoRel,
		destroyAfterJniCalls = cfg.destroyAfterJniCalls or 0,
		destroyFlagVa = cfg.destroyFlagVa or 0,
		layer3EventCount = 0,
		jniEvents = {},
		jniEventDigestFnv1a = FNV1A_OFFSET,
		activityObjVa = 0,
		classLoaderObjVa = 0,
		classByHandle = {},
		classByName = {},
		methodByHandle = {},
		fieldByHandle = {},
		stringByHandle = {},
		utfPtrByHandle = {},
		globalRefs = {},
		nextHandleOffset = 0x10,
		nextStrOffset = 0,
		pendingException = false,
		callCount = 0,
		implementedSlotsCount = 0,
		failClosedSlotsCount = 0,
	}
	st.activityObjVa = allocHandle(st) -- 0x7FFD3010
	st.classLoaderObjVa = allocHandle(st) -- 0x7FFD3018
	internClass(st, "com/tgc/sky/GameActivity")
	internClass(st, "android/app/Activity")
	internClass(st, "java/lang/ClassLoader")
	internClass(st, "com/tgc/sky/BuildConfig")
	return st
end

function JniEnv.initGuestTables(cpu: CpuState, st: JniState, regRva: (number, (CpuState) -> ()) -> ())
	-- 1. Build JavaVM (JNIInvokeInterface) vtable @ 0x7FFD1000 & object @ 0x7FFD1200
	local vmImplBySlot: { [number]: number } = {
		[0x20 // 8] = TRAMP_VM_ATTACH,
		[0x28 // 8] = TRAMP_VM_DETACH,
		[0x30 // 8] = TRAMP_VM_GETENV,
	}
	local implCnt = 0
	local trapCnt = 0
	for slot = 0, JNI_VM_SLOTS - 1 do
		local off = slot * 8
		local implRva = vmImplBySlot[slot]
		if implRva ~= nil then
			AArch64Cpu.storeU64(cpu, ErrnoDefs.JAVAVM_VTABLE_VA + off, implRva, 0)
			implCnt += 1
		else
			local trapRva = JNI_TRAP_VM_BASE + slot * 4
			AArch64Cpu.storeU64(cpu, ErrnoDefs.JAVAVM_VTABLE_VA + off, trapRva, 0)
			regRva(trapRva, function(c: CpuState)
				local lrLo, _ = AArch64Cpu.getX(c, 30)
				error(
					string.format(
						"FAIL_CLOSED_JNI_SLOT_UNIMPLEMENTED: table=JNIInvokeInterface slot_offset=0x%03X lr=0x%08X",
						off,
						bit32.band(lrLo, 0xFFFFFFFF)
					)
				)
			end)
			trapCnt += 1
		end
	end
	AArch64Cpu.storeU64(cpu, ErrnoDefs.JAVAVM_OBJ_VA, ErrnoDefs.JAVAVM_VTABLE_VA, 0)

	-- 2. Build JNIEnv (JNINativeInterface) vtable @ 0x7FFD2000 & object @ 0x7FFD2C00
	local envImplBySlot: { [number]: number } = {
		[0x030 // 8] = TRAMP_ENV_FIND_CLASS,
		[0x088 // 8] = TRAMP_ENV_EXCEPTION_CLEAR,
		[0x0A8 // 8] = TRAMP_ENV_NEW_GLOBAL_REF,
		[0x0B0 // 8] = TRAMP_ENV_DEL_GLOBAL_REF,
		[0x0B8 // 8] = TRAMP_ENV_DEL_LOCAL_REF,
		[0x0F8 // 8] = TRAMP_ENV_GET_OBJECT_CLASS,
		[0x108 // 8] = TRAMP_ENV_GET_METHOD_ID,
		[0x118 // 8] = TRAMP_ENV_CALL_OBJ_V,
		[0x190 // 8] = TRAMP_ENV_CALL_INT_V,
		[0x1C0 // 8] = TRAMP_ENV_CALL_FLOAT_V,
		[0x480 // 8] = TRAMP_ENV_GET_STATIC_FIELD_ID,
		[0x488 // 8] = TRAMP_ENV_GET_STATIC_OBJ_FIELD,
		[0x538 // 8] = TRAMP_ENV_NEW_STRING_UTF,
		[0x548 // 8] = TRAMP_ENV_GET_STRING_UTF_CHARS,
		[0x550 // 8] = TRAMP_ENV_REL_STRING_UTF_CHARS,
		[0x6D8 // 8] = TRAMP_ENV_GET_JAVA_VM,
		[0x720 // 8] = TRAMP_ENV_EXCEPTION_CHECK,
	}
	if st.enableLayer3 then
		envImplBySlot[0x130 // 8] = TRAMP_ENV_CALL_BOOL_V
		envImplBySlot[0x1F0 // 8] = TRAMP_ENV_CALL_VOID_V
	end
	for slot = 0, JNI_ENV_SLOTS - 1 do
		local off = slot * 8
		local implRva = envImplBySlot[slot]
		if implRva ~= nil then
			AArch64Cpu.storeU64(cpu, ErrnoDefs.JNIENV_VTABLE_VA + off, implRva, 0)
			implCnt += 1
		else
			local trapRva = JNI_TRAP_ENV_BASE + slot * 4
			AArch64Cpu.storeU64(cpu, ErrnoDefs.JNIENV_VTABLE_VA + off, trapRva, 0)
			regRva(trapRva, function(c: CpuState)
				local lrLo, _ = AArch64Cpu.getX(c, 30)
				error(
					string.format(
						"FAIL_CLOSED_JNI_SLOT_UNIMPLEMENTED: table=JNINativeInterface slot_offset=0x%03X lr=0x%08X",
						off,
						bit32.band(lrLo, 0xFFFFFFFF)
					)
				)
			end)
			trapCnt += 1
		end
	end
	AArch64Cpu.storeU64(cpu, ErrnoDefs.JNIENV_OBJ_VA, ErrnoDefs.JNIENV_VTABLE_VA, 0)

	st.implementedSlotsCount = implCnt
	st.failClosedSlotsCount = trapCnt

	-- 3. Register implemented JavaVM handlers
	regRva(TRAMP_VM_ATTACH, function(c: CpuState)
		st.callCount += 1
		local pEnvLo, pEnvHi = AArch64Cpu.getX(c, 1)
		if pEnvLo == 0 and pEnvHi == 0 then
			AArch64Cpu.setW(c, 0, 0xFFFFFFFF)
			return
		end
		AArch64Cpu.storeU64(c, bit32.band(pEnvLo, 0xFFFFFFFF), ErrnoDefs.JNIENV_OBJ_VA, 0)
		AArch64Cpu.setW(c, 0, 0) -- JNI_OK
	end)

	regRva(TRAMP_VM_DETACH, function(c: CpuState)
		st.callCount += 1
		AArch64Cpu.setW(c, 0, 0) -- JNI_OK
	end)

	regRva(TRAMP_VM_GETENV, function(c: CpuState)
		st.callCount += 1
		local pEnvLo, pEnvHi = AArch64Cpu.getX(c, 1)
		if pEnvLo == 0 and pEnvHi == 0 then
			AArch64Cpu.setW(c, 0, 0xFFFFFFFF)
			return
		end
		AArch64Cpu.storeU64(c, bit32.band(pEnvLo, 0xFFFFFFFF), ErrnoDefs.JNIENV_OBJ_VA, 0)
		AArch64Cpu.setW(c, 0, 0) -- JNI_OK
	end)

	-- 4. Register implemented JNIEnv handlers
	regRva(TRAMP_ENV_FIND_CLASS, function(c: CpuState)
		st.callCount += 1
		local nameLo, nameHi = AArch64Cpu.getX(c, 1)
		local clsName = ErrnoDefs.readGuestCStr(c, nameLo, nameHi, 512)
		if clsName == nil then
			st.pendingException = true
			AArch64Cpu.setX(c, 0, 0, 0)
			return
		end
		local norm = string.gsub(clsName, "%.", "/")
		if st.config.forceFindClassFallback and norm == "com/tgc/sky/BuildConfig" then
			-- Exercises GameApp::Init's ClassLoader.loadClass fallback path deterministically
			st.pendingException = true
			AArch64Cpu.setX(c, 0, 0, 0)
			return
		end
		local h = st.classByName[norm]
		if h == nil and st.enableLayer6 and norm == "com/tgc/sky/SystemUI_android" then
			h = internClass(st, norm)
		end
		if h == nil and st.enableS51Jni and norm == "com/tgc/sky/SystemIO_android" then
			h = internClass(st, norm)
		end
		if h == nil then
			st.pendingException = true
			AArch64Cpu.setX(c, 0, 0, 0)
			return
		end
		AArch64Cpu.setX(c, 0, h, 0)
	end)

	regRva(TRAMP_ENV_EXCEPTION_CLEAR, function(c: CpuState)
		st.callCount += 1
		st.pendingException = false
	end)

	regRva(TRAMP_ENV_EXCEPTION_CHECK, function(c: CpuState)
		st.callCount += 1
		AArch64Cpu.setW(c, 0, if st.pendingException then 1 else 0)
	end)

	regRva(TRAMP_ENV_NEW_GLOBAL_REF, function(c: CpuState)
		st.callCount += 1
		local objLo, _ = AArch64Cpu.getX(c, 1)
		local h = bit32.band(objLo, 0xFFFFFFFF)
		if h == 0 then
			AArch64Cpu.setX(c, 0, 0, 0)
			return
		end
		st.globalRefs[h] = (st.globalRefs[h] or 0) + 1
		AArch64Cpu.setX(c, 0, h, 0)
	end)

	regRva(TRAMP_ENV_DEL_GLOBAL_REF, function(c: CpuState)
		st.callCount += 1
		local objLo, _ = AArch64Cpu.getX(c, 1)
		local h = bit32.band(objLo, 0xFFFFFFFF)
		local cur = st.globalRefs[h]
		if h ~= 0 and cur ~= nil then
			local rem = cur - 1
			if rem > 0 then
				st.globalRefs[h] = rem
			else
				st.globalRefs[h] = nil
			end
		end
	end)

	regRva(TRAMP_ENV_DEL_LOCAL_REF, function(_c: CpuState)
		st.callCount += 1
	end)

	regRva(TRAMP_ENV_GET_OBJECT_CLASS, function(c: CpuState)
		st.callCount += 1
		local objLo, _ = AArch64Cpu.getX(c, 1)
		local h = bit32.band(objLo, 0xFFFFFFFF)
		if h == st.activityObjVa then
			AArch64Cpu.setX(c, 0, internClass(st, "com/tgc/sky/GameActivity"), 0)
		elseif h == st.classLoaderObjVa then
			AArch64Cpu.setX(c, 0, internClass(st, "java/lang/ClassLoader"), 0)
		else
			st.pendingException = true
			AArch64Cpu.setX(c, 0, 0, 0)
		end
	end)

	regRva(TRAMP_ENV_GET_METHOD_ID, function(c: CpuState)
		st.callCount += 1
		local clsLo, _ = AArch64Cpu.getX(c, 1)
		local nameLo, nameHi = AArch64Cpu.getX(c, 2)
		local sigLo, sigHi = AArch64Cpu.getX(c, 3)
		local clsName = st.classByHandle[bit32.band(clsLo, 0xFFFFFFFF)]
		local mName = ErrnoDefs.readGuestCStr(c, nameLo, nameHi, 256)
		local mSig = ErrnoDefs.readGuestCStr(c, sigLo, sigHi, 256)
		if clsName == nil or mName == nil or mSig == nil then
			st.pendingException = true
			AArch64Cpu.setX(c, 0, 0, 0)
			return
		end
		local supported = (mName == "getClassLoader" and mSig == "()Ljava/lang/ClassLoader;")
			or (mName == "loadClass" and mSig == "(Ljava/lang/String;)Ljava/lang/Class;")
			or (mName == "getDisplayMaxRefreshRate" and mSig == "()F")
			or (mName == "getAppVersion" and mSig == "()Ljava/lang/String;")
			or (mName == "getAppBuildVersion" and mSig == "()I")
			or (mName == "getPlatformName" and mSig == "()Ljava/lang/String;")
		if not supported and st.enableLayer3 then
			supported = (mName == "playLogoSound" and mSig == "()V")
				or (mName == "tryReleaseLogoSound" and mSig == "()Z")
				or (mName == "fadeoutLogos" and mSig == "()V")
				or (mName == "setMotionEnabled" and mSig == "(Z)V")
				or (mName == "finishActivity" and mSig == "()V")
				or (mName == "setDisplayWidth" and mSig == "(I)V")
				or (mName == "setDisplayHeight" and mSig == "(I)V")
		end
		if not supported and st.enableLayer4 then
			supported = (mName == "getDisplayXdpi" and mSig == "()F")
				or (mName == "getDisplayYdpi" and mSig == "()F")
				or (mName == "getDisplaySizeInInches" and mSig == "()F")
				or (mName == "getDisplayDensity" and mSig == "()F")
		end
		if not supported and st.enableLayer6 then
			supported = (mName == "Update" and mSig == "()V")
		end
		if not supported and st.enablePostL6Tail then
			supported = (mName == "IsNetworkReachableByWifi" and mSig == "()Z")
				or (mName == "IsNetworkReachableByCellular" and mSig == "()Z")
				or (mName == "GetDeviceKey" and mSig == "()Ljava/lang/String;")
				or (mName == "GetUserPreferenceFloat" and mSig == "(I)Ljava/lang/String;")
				or (mName == "GetUserPreferenceString" and mSig == "(I)Ljava/lang/String;")
		end
		if not supported and st.enableS51Jni then
			supported = (mName == "GetCurrentThermalStatus" and mSig == "()I")
				or (mName == "GetUserPreferenceBool" and mSig == "(I)Ljava/lang/String;")
				or (mName == "GetUserPreferenceInt" and mSig == "(I)Ljava/lang/String;")
		end
		if not supported then
			st.pendingException = true
			AArch64Cpu.setX(c, 0, 0, 0)
			return
		end
		local mid = allocHandle(st)
		st.methodByHandle[mid] = { cls = clsName, name = mName, sig = mSig }
		AArch64Cpu.setX(c, 0, mid, 0)
	end)

	regRva(TRAMP_ENV_CALL_OBJ_V, function(c: CpuState)
		st.callCount += 1
		local midLo, _ = AArch64Cpu.getX(c, 2)
		local vaLo, _ = AArch64Cpu.getX(c, 3)
		local m = st.methodByHandle[bit32.band(midLo, 0xFFFFFFFF)]
		if m == nil then
			error("FAIL_CLOSED_JNI_UNKNOWN_METHOD_ID: " .. string.format("0x%08X", bit32.band(midLo, 0xFFFFFFFF)))
		end
		if m.name == "getClassLoader" then
			AArch64Cpu.setX(c, 0, st.classLoaderObjVa, 0)
		elseif m.name == "loadClass" then
			local jstrHandle = readVaListPtrArg(c, vaLo)
			local targetName = st.stringByHandle[jstrHandle]
			if targetName == nil then
				st.pendingException = true
				AArch64Cpu.setX(c, 0, 0, 0)
				return
			end
			local norm = string.gsub(targetName, "%.", "/")
			local clsH = st.classByName[norm]
			if clsH == nil and st.enableLayer6 and norm == "com/tgc/sky/SystemUI_android" then
				clsH = internClass(st, norm)
			end
			if clsH == nil and st.enableS51Jni and norm == "com/tgc/sky/SystemIO_android" then
				clsH = internClass(st, norm)
			end
			if clsH == nil then
				st.pendingException = true
				AArch64Cpu.setX(c, 0, 0, 0)
				return
			end
			AArch64Cpu.setX(c, 0, clsH, 0)
		elseif m.name == "getAppVersion" then
			local ver = st.config.appVersion or "0.35.2"
			AArch64Cpu.setX(c, 0, internStringObj(st, ver), 0)
		elseif m.name == "getPlatformName" then
			local platName = st.config.platformName or "Android"
			AArch64Cpu.setX(c, 0, internStringObj(st, platName), 0)
		elseif st.enablePostL6Tail and m.name == "GetDeviceKey" then
			AArch64Cpu.setX(c, 0, internStringObj(st, "SKY_LOCAL_DEVICE"), 0)
		elseif st.enablePostL6Tail and (m.name == "GetUserPreferenceFloat" or m.name == "GetUserPreferenceString") then
			AArch64Cpu.setX(c, 0, internStringObj(st, ""), 0)
		elseif st.enableS51Jni and (m.name == "GetUserPreferenceBool" or m.name == "GetUserPreferenceInt") then
			-- Honest fresh offline install: no persisted SharedPreferences entry (NULL -> use engine default)
			AArch64Cpu.setX(c, 0, 0, 0)
		else
			error("FAIL_CLOSED_JNI_CALL_OBJ_UNHANDLED: " .. m.name)
		end
	end)

	regRva(TRAMP_ENV_CALL_INT_V, function(c: CpuState)
		st.callCount += 1
		local midLo, _ = AArch64Cpu.getX(c, 2)
		local m = st.methodByHandle[bit32.band(midLo, 0xFFFFFFFF)]
		if m == nil then
			error("FAIL_CLOSED_JNI_UNKNOWN_METHOD_ID: " .. string.format("0x%08X", bit32.band(midLo, 0xFFFFFFFF)))
		end
		if m.name == "getAppBuildVersion" then
			local bv = if st.config.appBuildVersion ~= nil then st.config.appBuildVersion else 325918
			AArch64Cpu.setW(c, 0, bit32.band(bv, 0xFFFFFFFF))
		elseif st.enableS51Jni and m.name == "GetCurrentThermalStatus" then
			local ts = if st.config.thermalStatus ~= nil then st.config.thermalStatus else 0
			AArch64Cpu.setW(c, 0, bit32.band(ts, 0xFFFFFFFF))
		else
			error("FAIL_CLOSED_JNI_CALL_INT_UNHANDLED: " .. m.name)
		end
	end)

	regRva(TRAMP_ENV_CALL_FLOAT_V, function(c: CpuState)
		st.callCount += 1
		local midLo, _ = AArch64Cpu.getX(c, 2)
		local m = st.methodByHandle[bit32.band(midLo, 0xFFFFFFFF)]
		if m == nil then
			error("FAIL_CLOSED_JNI_UNKNOWN_METHOD_ID: " .. string.format("0x%08X", bit32.band(midLo, 0xFFFFFFFF)))
		end
		if m.name == "getDisplayMaxRefreshRate" then
			local hz = if st.config.displayMaxRefreshRate ~= nil then st.config.displayMaxRefreshRate else 60.0
			AArch64Cpu.setS(c, 0, Float754.f32ToBits(hz))
		elseif st.enableLayer4 and m.name == "getDisplayXdpi" then
			local v = if st.config.displayXdpi ~= nil then st.config.displayXdpi else 420.0
			AArch64Cpu.setS(c, 0, Float754.f32ToBits(v))
		elseif st.enableLayer4 and m.name == "getDisplayYdpi" then
			local v = if st.config.displayYdpi ~= nil then st.config.displayYdpi else 420.0
			AArch64Cpu.setS(c, 0, Float754.f32ToBits(v))
		elseif st.enableLayer4 and m.name == "getDisplaySizeInInches" then
			local v = if st.config.displaySizeInInches ~= nil then st.config.displaySizeInInches else 6.1
			AArch64Cpu.setS(c, 0, Float754.f32ToBits(v))
		elseif st.enableLayer4 and m.name == "getDisplayDensity" then
			local v = if st.config.displayDensity ~= nil then st.config.displayDensity else 2.625
			AArch64Cpu.setS(c, 0, Float754.f32ToBits(v))
		else
			error("FAIL_CLOSED_JNI_CALL_FLOAT_UNHANDLED: " .. m.name)
		end
	end)

	regRva(TRAMP_ENV_GET_STATIC_FIELD_ID, function(c: CpuState)
		st.callCount += 1
		local clsLo, _ = AArch64Cpu.getX(c, 1)
		local nameLo, nameHi = AArch64Cpu.getX(c, 2)
		local sigLo, sigHi = AArch64Cpu.getX(c, 3)
		local clsName = st.classByHandle[bit32.band(clsLo, 0xFFFFFFFF)]
		local fName = ErrnoDefs.readGuestCStr(c, nameLo, nameHi, 256)
		local fSig = ErrnoDefs.readGuestCStr(c, sigLo, sigHi, 256)
		if clsName == nil or fName == nil or fSig == nil then
			st.pendingException = true
			AArch64Cpu.setX(c, 0, 0, 0)
			return
		end
		local bc = st.config.buildConfig
		if clsName ~= "com/tgc/sky/BuildConfig" or bc == nil or bc[fName] == nil then
			st.pendingException = true
			AArch64Cpu.setX(c, 0, 0, 0)
			return
		end
		local fid = allocHandle(st)
		st.fieldByHandle[fid] = { cls = clsName, name = fName, sig = fSig }
		AArch64Cpu.setX(c, 0, fid, 0)
	end)

	regRva(TRAMP_ENV_GET_STATIC_OBJ_FIELD, function(c: CpuState)
		st.callCount += 1
		local fidLo, _ = AArch64Cpu.getX(c, 2)
		local f = st.fieldByHandle[bit32.band(fidLo, 0xFFFFFFFF)]
		if f == nil then
			st.pendingException = true
			AArch64Cpu.setX(c, 0, 0, 0)
			return
		end
		local bc = st.config.buildConfig
		local val = if bc ~= nil then bc[f.name] else nil
		if val == nil then
			st.pendingException = true
			AArch64Cpu.setX(c, 0, 0, 0)
			return
		end
		AArch64Cpu.setX(c, 0, internStringObj(st, val), 0)
	end)

	regRva(TRAMP_ENV_NEW_STRING_UTF, function(c: CpuState)
		st.callCount += 1
		local strLo, strHi = AArch64Cpu.getX(c, 1)
		local s = ErrnoDefs.readGuestCStr(c, strLo, strHi, 2048)
		if s == nil then
			AArch64Cpu.setX(c, 0, 0, 0)
			return
		end
		AArch64Cpu.setX(c, 0, internStringObj(st, s), 0)
	end)

	regRva(TRAMP_ENV_GET_STRING_UTF_CHARS, function(c: CpuState)
		st.callCount += 1
		local jstrLo, _ = AArch64Cpu.getX(c, 1)
		local isCopyLo, isCopyHi = AArch64Cpu.getX(c, 2)
		local h = bit32.band(jstrLo, 0xFFFFFFFF)
		local s = st.stringByHandle[h]
		if s == nil then
			AArch64Cpu.setX(c, 0, 0, 0)
			return
		end
		local ptr = st.utfPtrByHandle[h]
		if ptr == nil then
			ptr = writeUtfPool(st, c, s)
			st.utfPtrByHandle[h] = ptr
		end
		if isCopyLo ~= 0 or isCopyHi ~= 0 then
			AArch64Cpu.storeU8(c, bit32.band(isCopyLo, 0xFFFFFFFF), 0)
		end
		AArch64Cpu.setX(c, 0, ptr, 0)
	end)

	regRva(TRAMP_ENV_REL_STRING_UTF_CHARS, function(_c: CpuState)
		st.callCount += 1
	end)

	regRva(TRAMP_ENV_GET_JAVA_VM, function(c: CpuState)
		st.callCount += 1
		local pVmLo, pVmHi = AArch64Cpu.getX(c, 1)
		if pVmLo == 0 and pVmHi == 0 then
			AArch64Cpu.setW(c, 0, 0xFFFFFFFF)
			return
		end
		AArch64Cpu.storeU64(c, bit32.band(pVmLo, 0xFFFFFFFF), ErrnoDefs.JAVAVM_OBJ_VA, 0)
		AArch64Cpu.setW(c, 0, 0) -- JNI_OK
	end)

	if st.enableLayer3 then
		regRva(TRAMP_ENV_CALL_VOID_V, function(c: CpuState)
			st.callCount += 1
			local midLo, _ = AArch64Cpu.getX(c, 2)
			local vaLo, _ = AArch64Cpu.getX(c, 3)
			local m = st.methodByHandle[bit32.band(midLo, 0xFFFFFFFF)]
			if m == nil then
				error("FAIL_CLOSED_JNI_UNKNOWN_METHOD_ID: " .. string.format("0x%08X", bit32.band(midLo, 0xFFFFFFFF)))
			end
			if m.name == "setMotionEnabled" and m.sig == "(Z)V" then
				local rawArg = readVaListPtrArg(c, vaLo)
				local b = if bit32.band(rawArg, 0xFF) ~= 0 then 1 else 0
				recordLayer3Event(st, "setMotionEnabled:" .. tostring(b))
			elseif (m.name == "setDisplayWidth" or m.name == "setDisplayHeight") and m.sig == "(I)V" then
				local rawArg = readVaListPtrArg(c, vaLo)
				recordLayer3Event(st, m.name .. ":" .. tostring(rawArg))
			elseif m.name == "playLogoSound" or m.name == "fadeoutLogos" or m.name == "finishActivity" then
				recordLayer3Event(st, m.name .. m.sig)
			elseif st.enableLayer6 and m.name == "Update" and m.sig == "()V" then
				recordLayer3Event(st, "SystemUI_android.Update()")
			else
				error("FAIL_CLOSED_JNI_CALL_VOID_UNHANDLED: " .. m.name)
			end
			if st.destroyFlagVa ~= 0 and (m.name == "finishActivity" or (st.destroyAfterJniCalls > 0 and st.layer3EventCount >= st.destroyAfterJniCalls)) then
				AArch64Cpu.storeU32(c, bit32.band(st.destroyFlagVa, 0xFFFFFFFF), 1)
			end
		end)

		regRva(TRAMP_ENV_CALL_BOOL_V, function(c: CpuState)
			st.callCount += 1
			local midLo, _ = AArch64Cpu.getX(c, 2)
			local m = st.methodByHandle[bit32.band(midLo, 0xFFFFFFFF)]
			if m == nil then
				error("FAIL_CLOSED_JNI_UNKNOWN_METHOD_ID: " .. string.format("0x%08X", bit32.band(midLo, 0xFFFFFFFF)))
			end
			if m.name == "tryReleaseLogoSound" and m.sig == "()Z" then
				local res = if st.logoSoundReleased then 1 else 0
				recordLayer3Event(st, "tryReleaseLogoSound:" .. tostring(res))
				AArch64Cpu.setW(c, 0, res)
			elseif st.enablePostL6Tail and (m.name == "IsNetworkReachableByWifi" or m.name == "IsNetworkReachableByCellular") and m.sig == "()Z" then
				-- Honest offline sandbox: neither Wi-Fi nor cellular live network is reachable
				AArch64Cpu.setW(c, 0, 0)
			else
				error("FAIL_CLOSED_JNI_CALL_BOOL_UNHANDLED: " .. m.name)
			end
			if st.destroyFlagVa ~= 0 and st.destroyAfterJniCalls > 0 and st.layer3EventCount >= st.destroyAfterJniCalls then
				AArch64Cpu.storeU32(c, bit32.band(st.destroyFlagVa, 0xFFFFFFFF), 1)
			end
		end)
	end
end

function JniEnv.initActivityStruct(cpu: CpuState, st: JniState): number
	local act = ErrnoDefs.ANATIVE_ACTIVITY_VA
	AArch64Cpu.storeU64(cpu, act + 0x00, ErrnoDefs.ANATIVE_CALLBACKS_VA, 0) -- callbacks
	AArch64Cpu.storeU64(cpu, act + 0x08, ErrnoDefs.JAVAVM_OBJ_VA, 0) -- vm
	AArch64Cpu.storeU64(cpu, act + 0x10, ErrnoDefs.JNIENV_OBJ_VA, 0) -- env
	AArch64Cpu.storeU64(cpu, act + 0x18, st.activityObjVa, 0) -- clazz
	AArch64Cpu.storeU64(cpu, act + 0x38, 0, 0) -- instance
	AArch64Cpu.storeU64(cpu, act + 0x40, ErrnoDefs.AASSET_MGR_HANDLE, 0) -- assetManager
	return act
end

return JniEnv
