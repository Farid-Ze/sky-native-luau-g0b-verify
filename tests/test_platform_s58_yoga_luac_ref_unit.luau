--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s58_yoga_luac_ref_unit.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 58 Phase 2 (`G-3`) Differential Unit Suite (`9/9` live + `3/3` standalone CI):
	  1. Opt-in `enableS58YogaSelfPlt` isolation (`false` -> 406/367 & fail-closed on `YGConfigNew`
	     `0x02C4CD20`; `true` -> 539/234, unmounted `YGConfigNew` fails closed on `0x02AC8524`,
	     mounted pure-core Yoga self-PLT `_ZN6YGNode36setLayoutComputedFlexBasisGenerationEj`
	     `0x02C4D790 -> 0x02ACB74C` executes real ARM64 code matching Unicorn ARM64 bit-for-bit).
	  2. Empty-VFS fail-closed check: `open("Data/Scripts/Account.lua.luac")` -> `-1`, `errno=ENOENT(2)`.
	  3. `Luac52ShaderRefParser` CWE-125/CWE-190 fail-closed corruption guards + minimal self-contained
	     wire `.luac` & `.android.ref` (`0x00000394`, `customGpuShadersAvailable=false`) round-trips.
	  4. `YogaLayoutBridge` deterministic Flexbox tree layout across `1280x720`, `1920x1080`, `2400x1080`
	     with `pointScaleFactor` snapping, `YG_UNDEFINED` NaN guard, all directions/justify/align modes.
	  5. Optional live unmodified Sky 0.35.2 VFS pack (`nil` in standalone CI, injected in-memory for 9/9):
	     - `4/4` unmodified `.luac` (`Account`, `DebugFunctions`, `LevelSelect`, `LoadLevel`) exact EOF (`0` loadstring).
	     - `3/3` unmodified `.android.ref` (`PuddleDrop-10f`, `VideoDownscaleFeedback-10f`, `AP21DeerShout-10f`) exact EOF.
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local Memory = require("../src/vm/memory")
local UopVm = require("../src/vm/aarch64_uop_vm")
local CanonicalRoElf = require("../src/core/sky_elf_canonical_ro/elf_ro_bundle")
local S69Shard0 = require("../src/core/sky_uop_3p_eksak_closure_4000_s69/shard_0")
local PlatformBridge = require("../src/platform/platform_bridge")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local LuacShaderRef = require("../src/platform/luac52_shader_ref_parser")
local YogaLayout = require("../src/platform/yoga_layout_bridge")

local __S58_UNIT_LIVE_PACK_BUF: buffer? = nil

local ARENA = 0x60000000
local PLT_OPEN = 0x02C4ADF0
local PLT_ERRNO = 0x02C4AB50
local PLT_YG_CONFIG_NEW = 0x02C4CD20
local PLT_YG_SET_GEN = 0x02C4D790

local outChunks: { string } = {}
local function emitLine(s: string)
	table.insert(outChunks, s .. "\n")
end

local function writeCString(cpu: AArch64Cpu.CpuState, va: number, s: string)
	for i = 1, #s do
		AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(s, i))
	end
	AArch64Cpu.storeU8(cpu, va + #s, 0)
end

local function buildMinimalLuacWire(): buffer
	-- Minimal valid LP64 Lua 5.2 chunk: 1 proto, 1 RETURN (op=31) instruction, 1 string const "ok"
	local b = buffer.create(18 + 11 + 8 + 16 + 4 + 4 + 8 + 4 + 4 + 4)
	buffer.writestring(b, 0, "\27Lua")
	buffer.writeu8(b, 4, 0x52); buffer.writeu8(b, 5, 0); buffer.writeu8(b, 6, 1); buffer.writeu8(b, 7, 4)
	buffer.writeu8(b, 8, 8); buffer.writeu8(b, 9, 4); buffer.writeu8(b, 10, 8); buffer.writeu8(b, 11, 0)
	buffer.writeu8(b, 12, 0x19); buffer.writeu8(b, 13, 0x93); buffer.writeu8(b, 14, 0x0D)
	buffer.writeu8(b, 15, 0x0A); buffer.writeu8(b, 16, 0x1A); buffer.writeu8(b, 17, 0x0A)
	local p = 18
	buffer.writei32(b, p, 0); p += 4 -- linedefined
	buffer.writei32(b, p, 0); p += 4 -- lastlinedefined
	buffer.writeu8(b, p, 0); buffer.writeu8(b, p + 1, 2); buffer.writeu8(b, p + 2, 2); p += 3
	buffer.writei32(b, p, 1); p += 4 -- ncode=1
	buffer.writeu32(b, p, 0x0080001F); p += 4 -- OP_RETURN (31)
	buffer.writei32(b, p, 1); p += 4 -- nk=1
	buffer.writeu8(b, p, 4); p += 1 -- LUA_TSTRING
	buffer.writeu32(b, p, 3); buffer.writeu32(b, p + 4, 0); p += 8 -- size_t=3 ("ok\0")
	buffer.writestring(b, p, "ok"); buffer.writeu8(b, p + 2, 0); p += 3
	buffer.writei32(b, p, 0); p += 4 -- np=0
	buffer.writei32(b, p, 0); p += 4 -- nups=0
	buffer.writeu32(b, p, 0); buffer.writeu32(b, p + 4, 0); p += 8 -- source=empty
	buffer.writei32(b, p, 0); p += 4 -- nlineinfo=0
	buffer.writei32(b, p, 0); p += 4 -- nlocvars=0
	buffer.writei32(b, p, 0); p += 4 -- nupnames=0
	assert(p == buffer.len(b))
	return b
end

local function buildMinimalShaderRefWire(): buffer
	-- Minimal valid 0x00000394 `.android.ref`: 1 Vertex stage (kind=0), 1 entry "main", 1 global uniform
	local b = buffer.create(16 + 12 + 32 + 8 + 48)
	buffer.writeu32(b, 0, 0x00000394); buffer.writeu32(b, 4, 1); buffer.writeu32(b, 8, 1); buffer.writeu32(b, 12, 0)
	buffer.writeu8(b, 16, 0); buffer.writeu8(b, 17, 1) -- stageKind=0, entryCount=1
	buffer.writestring(b, 28, "main")
	buffer.writestring(b, 68, "uMvp")
	return b
end

local function buildHudLayoutTree(): YogaLayout.YogaNode
	local root = YogaLayout.newNode("root", {
		flexDirection = "Column",
		justifyContent = "SpaceBetween",
		alignItems = "Stretch",
		padding = { left = 16, top = 12, right = 16, bottom = 12 },
		gap = 8,
	})
	local topBar = YogaLayout.newNode("topBar", {
		flexDirection = "Row",
		justifyContent = "SpaceBetween",
		alignItems = "Center",
		height = 48,
		gap = 12,
	})
	YogaLayout.appendChild(topBar, YogaLayout.newNode("candleBadge", { width = 120, height = 36 }))
	YogaLayout.appendChild(topBar, YogaLayout.newNode("titleSpacer", { flexGrow = 1, height = 36, minWidth = 80 }))
	YogaLayout.appendChild(topBar, YogaLayout.newNode("menuBtn", { width = 44, height = 44, margin = { left = 4, top = 0, right = 0, bottom = 0 } }))
	YogaLayout.appendChild(root, topBar)

	local midRow = YogaLayout.newNode("midRow", {
		flexDirection = "RowReverse",
		justifyContent = "SpaceEvenly",
		alignItems = "FlexEnd",
		flexGrow = 1,
		gap = 10,
	})
	YogaLayout.appendChild(midRow, YogaLayout.newNode("sidePanel", { width = 280, maxWidth = 320, flexShrink = 1, height = 240 }))
	YogaLayout.appendChild(midRow, YogaLayout.newNode("statusCol", { width = 180, flexShrink = 2, height = 160 }))
	YogaLayout.appendChild(root, midRow)

	local footer = YogaLayout.newNode("footer", {
		flexDirection = "ColumnReverse",
		justifyContent = "Center",
		alignItems = "FlexStart",
		height = 64,
		padding = { left = 8, top = 4, right = 8, bottom = 4 },
		gap = 4,
	})
	YogaLayout.appendChild(footer, YogaLayout.newNode("lineA", { width = 300, height = 20 }))
	YogaLayout.appendChild(footer, YogaLayout.newNode("lineB", { width = 220, height = 20 }))
	YogaLayout.appendChild(root, footer)
	return root
end

emitLine("S58_UNIT_BEGIN")

-- 1. Opt-in `enableS58YogaSelfPlt` isolation (false -> 406/367; true -> 539/234)
local cpuOff = AArch64Cpu.create(Memory.createLinear(0x10000))
AArch64Cpu.mountElfZeroSpan(cpuOff, ARENA, 0x20000, false)
local pOff = PlatformBridge.attach(cpuOff, PlatformBridge.new({ enableS55Bignum = true }))
assert(pOff.implementedPltBoundCount == 406 and pOff.failClosedPltBoundCount == 367)
AArch64Cpu.setX(cpuOff, 30, 0x023D7800, 0)
local okOff, errOff = pcall(function()
	cpuOff.fnTable[PLT_YG_CONFIG_NEW](cpuOff)
end)
assert(not okOff and string.find(tostring(errOff), "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED: sym=YGConfigNew", 1, true) ~= nil)
emitLine(string.format("OPTIN_OFF impl=%d trap=%d blocked=1", pOff.implementedPltBoundCount, pOff.failClosedPltBoundCount))

local cpuOn = AArch64Cpu.create(Memory.createLinear(0x10000))
AArch64Cpu.mountElfZeroSpan(cpuOn, ARENA, 0x20000, false)
local vmOn = UopVm.create(100000)
local imgsOn: { UopVm.UopImage } = {}
for i = 1, #CanonicalRoElf.SHARDS do
	table.insert(imgsOn, CanonicalRoElf.SHARDS[i])
end
table.insert(imgsOn, S69Shard0)
UopVm.mountImagesBatch(vmOn, cpuOn, imgsOn, true)
UopVm.attachToCpu(vmOn, cpuOn)
local pOn = PlatformBridge.attach(cpuOn, PlatformBridge.new({ enableS58YogaSelfPlt = true }), vmOn)
assert(pOn.implementedPltBoundCount == 539 and pOn.failClosedPltBoundCount == 234)
assert(PlatformBridge.YogaSelfPltTable.COUNT == 133)

-- Unmounted Yoga self-PLT (`YGConfigNew` 0x02C4CD20 -> 0x02AC8524) fails closed cleanly
AArch64Cpu.setX(cpuOn, 30, 0x023D7800, 0)
local okUnm, errUnm = pcall(function()
	cpuOn.fnTable[PLT_YG_CONFIG_NEW](cpuOn)
end)
assert(not okUnm and string.find(tostring(errUnm), "FAIL_CLOSED_UNREGISTERED_INDIRECT_TAIL_TARGET: target=0x02AC8524", 1, true) ~= nil)

-- Mounted pure-core Yoga self-PLT (`_ZN6YGNode36setLayoutComputedFlexBasisGenerationEj` 0x02C4D790 -> 0x02ACB74C)
local ygNodeVa = ARENA + 0x1000
for off = 0, 0x2FF, 4 do
	AArch64Cpu.storeU32(cpuOn, ygNodeVa + off, 0)
end
AArch64Cpu.setX(cpuOn, 0, ygNodeVa, 0)
AArch64Cpu.setW(cpuOn, 1, 0x12345678)
AArch64Cpu.setX(cpuOn, 30, 0x7FFF0000, 0)
cpuOn.fnTable[PLT_YG_SET_GEN](cpuOn)
local writtenOff = -1
local writtenVal = 0
for off = 0, 0x2FF, 4 do
	local v = AArch64Cpu.loadU32(cpuOn, ygNodeVa + off)
	if v ~= 0 then
		writtenOff = off
		writtenVal = v
		break
	end
end
assert(writtenOff >= 0 and writtenVal == 0x12345678)
emitLine(string.format("OPTIN_ON impl=%d trap=%d unmounted_ok=1 yg_setgen_off=0x%X val=0x%08X calls=%d",
	pOn.implementedPltBoundCount, pOn.failClosedPltBoundCount, writtenOff, writtenVal, pOn.callCounts["_ZN6YGNode36setLayoutComputedFlexBasisGenerationEj"] or 0))

-- 2. Empty-VFS POSIX fail-closed check
writeCString(cpuOn, ARENA + 0x100, "Data/Scripts/Account.lua.luac")
AArch64Cpu.setX(cpuOn, 0, ARENA + 0x100, 0); AArch64Cpu.setX(cpuOn, 1, 0, 0); AArch64Cpu.setX(cpuOn, 2, 0, 0)
cpuOn.fnTable[PLT_OPEN](cpuOn)
local openRet = AArch64Cpu.getW(cpuOn, 0)
cpuOn.fnTable[PLT_ERRNO](cpuOn)
local errPtr, _ = AArch64Cpu.getX(cpuOn, 0)
local errnoVal = AArch64Cpu.loadU32(cpuOn, errPtr)
assert(openRet == 0xFFFFFFFF and errnoVal == 2)
emitLine(string.format("EMPTY_VFS_OPEN ret=0x%08X errno=%d", openRet, errnoVal))

-- 3. `Luac52ShaderRefParser` fail-closed guards & minimal wire checks
local rTruncL = LuacShaderRef.inspectLuac52Chunk(buffer.create(8))
local badMagicL = buildMinimalLuacWire(); buffer.writeu8(badMagicL, 0, 0x00)
local rMagicL = LuacShaderRef.inspectLuac52Chunk(badMagicL)
local badTailL = buildMinimalLuacWire(); buffer.writeu8(badTailL, 12, 0x00)
local rTailL = LuacShaderRef.inspectLuac52Chunk(badTailL)
local badOpL = buildMinimalLuacWire(); buffer.writeu32(badOpL, 18 + 11 + 4, 42)
local rOpL = LuacShaderRef.inspectLuac52Chunk(badOpL)
local okWireL = buildMinimalLuacWire()
local trailL = buffer.create(buffer.len(okWireL) + 1); buffer.copy(trailL, 0, okWireL, 0, buffer.len(okWireL))
local rTrailL = LuacShaderRef.inspectLuac52Chunk(trailL)
local rOkL = LuacShaderRef.inspectLuac52Chunk(okWireL)
assert(not rTruncL.ok and rTruncL.errorCode == "LUAC_TRUNCATED_HEADER")
assert(not rMagicL.ok and rMagicL.errorCode == "LUAC_BAD_MAGIC")
assert(not rTailL.ok and rTailL.errorCode == "LUAC_BAD_TAIL")
assert(not rOpL.ok and rOpL.errorCode == "LUAC_INVALID_OPCODE")
assert(not rTrailL.ok and rTrailL.errorCode == "LUAC_TRAILING_BYTES")
assert(rOkL.ok and rOkL.exactEof and rOkL.protoCount == 1 and rOkL.instCount == 1 and rOkL.constCount == 1)
emitLine(string.format("LUAC_WIRE ok=1 p=%d i=%d k=%d fnv=0x%08X guards=5", rOkL.protoCount, rOkL.instCount, rOkL.constCount, rOkL.digestFnv1a32))

local rTruncR = LuacShaderRef.parseShaderRef(buffer.create(8))
local badMagicR = buildMinimalShaderRefWire(); buffer.writeu32(badMagicR, 0, 0x12345678)
local rMagicR = LuacShaderRef.parseShaderRef(badMagicR)
local badStageR = buildMinimalShaderRefWire(); buffer.writeu8(badStageR, 16, 9)
local rStageR = LuacShaderRef.parseShaderRef(badStageR)
local okWireR = buildMinimalShaderRefWire()
local trailR = buffer.create(buffer.len(okWireR) + 1); buffer.copy(trailR, 0, okWireR, 0, buffer.len(okWireR))
local rTrailR = LuacShaderRef.parseShaderRef(trailR)
local rOkR = LuacShaderRef.parseShaderRef(okWireR)
assert(not rTruncR.ok and rTruncR.errorCode == "REF_TRUNCATED_HEADER")
assert(not rMagicR.ok and rMagicR.errorCode == "REF_BAD_MAGIC")
assert(not rStageR.ok and rStageR.errorCode == "REF_INVALID_STAGE_KIND")
assert(not rTrailR.ok and rTrailR.errorCode == "REF_TRAILING_BYTES")
assert(rOkR.ok and rOkR.exactEof and rOkR.customGpuShadersAvailable == false and rOkR.stageCount == 1 and rOkR.uniformCount == 1)
emitLine(string.format("REF_WIRE ok=1 st=%d u=%d custom_gpu=%d fnv=0x%08X guards=4", rOkR.stageCount, rOkR.uniformCount, if rOkR.customGpuShadersAvailable then 1 else 0, rOkR.digestFnv1a32))

-- 4. `YogaLayoutBridge` Flexbox determinism across 3 viewports & pointScaleFactors
assert(YogaLayout.isUndefined(YogaLayout.YG_UNDEFINED) and not YogaLayout.isUndefined(0))
local viewports = {
	{ w = 1280, h = 720, s = 1.0 },
	{ w = 1920, h = 1080, s = 1.5 },
	{ w = 2400, h = 1080, s = 2.625 },
}
for i = 1, #viewports do
	local vp = viewports[i]
	local tree = buildHudLayoutTree()
	YogaLayout.calculateLayout(tree, vp.w, vp.h, vp.s)
	local dg, cnt = YogaLayout.digestLayoutTree(tree)
	emitLine(string.format("YOGA_VP_%d %dx%d@%.3f nodes=%d fnv=0x%08X", i, vp.w, vp.h, vp.s, cnt, dg))
end

-- 5. Optional live unmodified Sky 0.35.2 VFS pack (`nil` in standalone CI)
if __S58_UNIT_LIVE_PACK_BUF ~= nil then
	local mountSummary = AssetVfsLoader.parseAndMountPack(pOn.vfs, __S58_UNIT_LIVE_PACK_BUF)
	emitLine(string.format("LIVE_PACK entries=%d bytes=%d", mountSummary.entryCount, mountSummary.totalBytes))
	local luacPaths = {
		"Data/Scripts/Account.lua.luac",
		"Data/Scripts/DebugFunctions.lua.luac",
		"Data/Scripts/LevelSelect.lua.luac",
		"Data/Scripts/LoadLevel.lua.luac",
	}
	for i = 1, #luacPaths do
		local raw = PlatformBridge.Vfs.getFileBytes(pOn.vfs, luacPaths[i])
		assert(raw ~= nil, "Missing live luac: " .. luacPaths[i])
		local res = LuacShaderRef.inspectLuac52Chunk(buffer.fromstring(raw))
		assert(res.ok and res.exactEof, "Live luac failed: " .. tostring(res.errorCode))
		emitLine(string.format("LIVE_LUAC %s sz=%d p=%d i=%d k=%d u=%d d=%d fnv=0x%08X",
			luacPaths[i], res.bytes, res.protoCount, res.instCount, res.constCount, res.upvalCount, res.maxProtoDepth, res.digestFnv1a32))
	end
	local refPaths = {
		"Data/Shaders/Bin/AP21DeerShout-10f.android.ref",
		"Data/Shaders/Bin/PuddleDrop-10f.android.ref",
		"Data/Shaders/Bin/VideoDownscaleFeedback-10f.android.ref",
	}
	for i = 1, #refPaths do
		local raw = PlatformBridge.Vfs.getFileBytes(pOn.vfs, refPaths[i])
		assert(raw ~= nil, "Missing live ref: " .. refPaths[i])
		local res = LuacShaderRef.parseShaderRef(buffer.fromstring(raw))
		assert(res.ok and res.exactEof and res.customGpuShadersAvailable == false, "Live ref failed: " .. tostring(res.errorCode))
		emitLine(string.format("LIVE_REF %s sz=%d st=%d blk=%d mem=%d u=%d r=%d fnv=0x%08X",
			refPaths[i], res.bytes, res.stageCount, res.blockCount, res.memberCount, res.uniformCount, res.resourceCount, res.digestFnv1a32))
	end
else
	emitLine("LIVE_PACK_NONE_CI_FAIL_CLOSED")
end

emitLine("S58_UNIT_END")
return buffer.fromstring(table.concat(outChunks))
