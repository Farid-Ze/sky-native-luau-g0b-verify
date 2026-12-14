--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s47_level_parsers_unit.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 47 Phase 2 (`G-3`): Differential Unit Suite for:
	  1. Opt-in `enableS47Unwind = true` (`395/378` `.plt`, default `false` preserves `393/380`),
	     `_setjmp`/`_longjmp` (`val=0->1`, `val=42->42`, nested 2-level unwind, full `X19..X29` /
	     `SP` / `D8..D15` callee-saved restore), `sigsetjmp`/`siglongjmp` signal-mask restore,
	     and fail-closed `FAIL_CLOSED_INVALID_JMP_BUF` proofs.
	  2. Pure-Luau `LevelTgclParser` (`TGCL` v1), `LevelLvl0Parser` (`LVL0` `GEO0` `meshopt` v0 +
	     `uint8` meshlet-local indices + `<= 60,000`-vert / `<= 20,000`-tri chunking + raw LZ4
	     `LOD0` + `METR`), and `RobloxLevelSpawner` (empty-VFS `0`-dummy-geometry fail-closed proof
	     + structural/negative proofs in Part A; unmodified `CandleSpace` & `Dawn` `Objects.level.bin`
	     & `BstBaked.meshes` in Part B when staged by `tools/verify_platform_s47_level_parsers_unit.py`).
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local Float754 = require("../src/vm/float754")
local Memory = require("../src/vm/memory")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local LevelLvl0Parser = require("../src/platform/level_lvl0_parser")
local LevelTgclParser = require("../src/platform/level_tgcl_parser")
local PlatformBridge = require("../src/platform/platform_bridge")
local PosixClockEnv = require("../src/platform/posix_clock_env")
local RobloxLevelSpawner = require("../src/platform/roblox_level_spawner")
local RobloxRenderAdapter = require("../src/platform/roblox_render_adapter")
local Vfs = require("../src/platform/vfs")

local outParts: { string } = {}
local s8 = buffer.create(8)

local function emitTag(t: string)
	table.insert(outParts, t .. ":")
end

local function emitU32(v: number)
	buffer.writeu32(s8, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(outParts, buffer.readstring(s8, 0, 4))
end

local function emitU64(lo: number, hi: number)
	buffer.writeu32(s8, 0, bit32.band(lo, 0xFFFFFFFF))
	buffer.writeu32(s8, 4, bit32.band(hi, 0xFFFFFFFF))
	table.insert(outParts, buffer.readstring(s8, 0, 8))
end

local function emitStr(s: string)
	emitU32(#s)
	table.insert(outParts, s)
end

local function hasSub(hay: string, needle: string): boolean
	return string.find(hay, needle, 1, true) ~= nil
end

local function emitSavedCalleeRegs(cpu: AArch64Cpu.CpuState)
	for r = 19, 29 do
		emitU64(cpu.xLo[r + 1], cpu.xHi[r + 1])
	end
	emitU64(cpu.spLo, cpu.spHi)
	for q = 8, 15 do
		emitU64(cpu.q0[q + 1], cpu.q1[q + 1])
	end
end

local function seedCalleeRegs(cpu: AArch64Cpu.CpuState, tag: number)
	for r = 19, 29 do
		cpu.xLo[r + 1] = bit32.bor(0x19000000, tag * 0x10000 + r * 0x111)
		cpu.xHi[r + 1] = 0x00000001 + tag
	end
	cpu.spLo = 0x6001E000 - tag * 0x100
	cpu.spHi = 0
	for q = 8, 15 do
		cpu.q0[q + 1] = bit32.bor(0x40200000, tag * 0x1000 + q * 0x37)
		cpu.q1[q + 1] = bit32.bor(0x40090000, tag * 0x100 + q)
	end
end

local function clobberCalleeRegs(cpu: AArch64Cpu.CpuState)
	for r = 19, 28 do
		cpu.xLo[r + 1] = 0xDEADBEEF
		cpu.xHi[r + 1] = 0xCAFEBABE
	end
	cpu.spLo = 0x6001C120
	cpu.spHi = 0
	for q = 8, 15 do
		cpu.q0[q + 1] = 0x11111111
		cpu.q1[q + 1] = 0x22222222
	end
end

-- =========================================================================
-- PART A.1: Opt-In Layer Isolation (`enableS47Unwind = false` vs `true`)
-- =========================================================================
local ARENA_BASE = 0x60000000
local ARENA_SIZE = 0x00080000
local SP_INIT = ARENA_BASE + 0x0001F000

emitTag("S47_LAYER_ISOLATION")
do
	local mem0 = Memory.createLinear(ARENA_SIZE, 0, SP_INIT - ARENA_BASE)
	local cpu0 = AArch64Cpu.create(mem0, SP_INIT, 0, ARENA_BASE)
	local plat0 = PlatformBridge.new({ enablePostL6Tail = true })
	local att0 = PlatformBridge.attach(cpu0, plat0)
	emitU32(att0.implementedPltBoundCount)
	emitU32(att0.failClosedPltBoundCount)
	assert(att0.implementedPltBoundCount == 393 and att0.failClosedPltBoundCount == 380, "PostL6Tail default isolation broken")

	-- Confirm `_longjmp` (0x02C4B4B0) remains fail-closed when enableS47Unwind is omitted
	local okTrap, errTrap = pcall(function()
		cpu0.fnTable[0x02C4B4B0](cpu0)
	end)
	assert(not okTrap and hasSub(tostring(errTrap), "FAIL_CLOSED_TERBATAS_PLT"), "Expected _longjmp fail-closed")
	emitU32(1)
end

-- =========================================================================
-- PART A.2: `_setjmp`/`_longjmp` & `sigsetjmp`/`siglongjmp` Callee-Saved Parity
-- =========================================================================
emitTag("S47_SETJMP_LONGJMP")
do
	local mem = Memory.createLinear(ARENA_SIZE, 0, SP_INIT - ARENA_BASE)
	local cpu = AArch64Cpu.create(mem, SP_INIT, 0, ARENA_BASE)
	local vmStub = { retSp = 0 }
	local plat = PlatformBridge.new({ enableS47Unwind = true })
	local att = PlatformBridge.attach(cpu, plat, vmStub)
	emitU32(att.implementedPltBoundCount)
	emitU32(att.failClosedPltBoundCount)
	assert(att.implementedPltBoundCount == 395 and att.failClosedPltBoundCount == 378, "Expected 395/378 PLT under enableS47Unwind")

	local ENV1 = 0x60010000
	local ENV2 = 0x60010200
	local ENV3 = 0x60010400
	local ENV_BAD = 0x60010800
	local longjmpFn = cpu.fnTable[0x02C4B4B0]
	local siglongjmpFn = cpu.fnTable[0x02C4D120]

	-- Case 1: `_longjmp(env, 0)` -> returns `W0 = 1`, restores all X19..X29, SP, D8..D15, vm.retSp
	seedCalleeRegs(cpu, 1)
	vmStub.retSp = 5
	local rc1 = PosixClockEnv.runProtectedSetjmpRegion(cpu, plat.clockEnv, vmStub, ENV1, false, 0x00D3AF88, function()
		vmStub.retSp = 19
		clobberCalleeRegs(cpu)
		cpu.xLo[1] = ENV1
		cpu.xHi[1] = 0
		cpu.xLo[2] = 0
		cpu.xHi[2] = 0
		longjmpFn(cpu)
	end)
	assert(rc1 == 1 and vmStub.retSp == 5, "Case 1 val=0->1 or retSp failed")
	emitU32(rc1)
	emitU32(vmStub.retSp)
	emitSavedCalleeRegs(cpu)

	-- Case 2: `_longjmp(env, 42)` -> returns `W0 = 42`, restores all registers
	seedCalleeRegs(cpu, 2)
	vmStub.retSp = 7
	local rc2 = PosixClockEnv.runProtectedSetjmpRegion(cpu, plat.clockEnv, vmStub, ENV1, false, 0x00D3AF88, function()
		vmStub.retSp = 23
		clobberCalleeRegs(cpu)
		cpu.xLo[1] = ENV1
		cpu.xHi[1] = 0
		cpu.xLo[2] = 42
		cpu.xHi[2] = 0
		longjmpFn(cpu)
	end)
	assert(rc2 == 42 and vmStub.retSp == 7, "Case 2 val=42 failed")
	emitU32(rc2)
	emitU32(vmStub.retSp)
	emitSavedCalleeRegs(cpu)

	-- Case 3a: Nested 2-level — inner jumps to inner (`val = 7`), outer finishes cleanly (`0`)
	seedCalleeRegs(cpu, 3)
	vmStub.retSp = 3
	local innerRcA = -1
	local outerRcA = PosixClockEnv.runProtectedSetjmpRegion(cpu, plat.clockEnv, vmStub, ENV1, false, 0x00D3AF88, function()
		seedCalleeRegs(cpu, 4)
		vmStub.retSp = 11
		innerRcA = PosixClockEnv.runProtectedSetjmpRegion(cpu, plat.clockEnv, vmStub, ENV2, false, 0x00D3AF88, function()
			vmStub.retSp = 29
			clobberCalleeRegs(cpu)
			cpu.xLo[1] = ENV2
			cpu.xHi[1] = 0
			cpu.xLo[2] = 7
			cpu.xHi[2] = 0
			longjmpFn(cpu)
		end)
		assert(innerRcA == 7 and vmStub.retSp == 11, "Case 3a inner catch failed")
		emitU32(innerRcA)
		emitSavedCalleeRegs(cpu)
	end)
	assert(outerRcA == 0, "Case 3a outer should return 0")
	emitU32(outerRcA)

	-- Case 3b: Nested 2-level — inner jumps to OUTER (`val = 99`), inner re-throws and outer catches!
	seedCalleeRegs(cpu, 5)
	vmStub.retSp = 4
	local innerContinued = 0
	local outerRcB = PosixClockEnv.runProtectedSetjmpRegion(cpu, plat.clockEnv, vmStub, ENV1, false, 0x00D3AF88, function()
		seedCalleeRegs(cpu, 6)
		vmStub.retSp = 14
		PosixClockEnv.runProtectedSetjmpRegion(cpu, plat.clockEnv, vmStub, ENV2, false, 0x00D3AF88, function()
			vmStub.retSp = 31
			clobberCalleeRegs(cpu)
			cpu.xLo[1] = ENV1
			cpu.xHi[1] = 0
			cpu.xLo[2] = 99
			cpu.xHi[2] = 0
			longjmpFn(cpu)
		end)
		innerContinued = 1
	end)
	assert(outerRcB == 99 and innerContinued == 0 and vmStub.retSp == 4, "Case 3b nested outer jump failed")
	emitU32(outerRcB)
	emitU32(innerContinued)
	emitU32(vmStub.retSp)
	emitSavedCalleeRegs(cpu)

	-- Case 4: `sigsetjmp(env, savemask=1)` / `siglongjmp(env, 13)` restores sigMask!
	seedCalleeRegs(cpu, 7)
	plat.clockEnv.sigMaskLo = 0x12345678
	plat.clockEnv.sigMaskHi = 0x9ABCDEF0
	local rc4 = PosixClockEnv.runProtectedSetjmpRegion(cpu, plat.clockEnv, vmStub, ENV3, true, 0x02BABB5C, function()
		plat.clockEnv.sigMaskLo = 0xFFFFFFFF
		plat.clockEnv.sigMaskHi = 0x00000001
		clobberCalleeRegs(cpu)
		cpu.xLo[1] = ENV3
		cpu.xHi[1] = 0
		cpu.xLo[2] = 13
		cpu.xHi[2] = 0
		siglongjmpFn(cpu)
	end)
	assert(rc4 == 13 and plat.clockEnv.sigMaskLo == 0x12345678 and plat.clockEnv.sigMaskHi == 0x9ABCDEF0, "Case 4 sigMask failed")
	emitU32(rc4)
	emitU64(plat.clockEnv.sigMaskLo, plat.clockEnv.sigMaskHi)
	emitSavedCalleeRegs(cpu)
	emitU32(plat.clockEnv.longjmpCount)

	-- Case 5: Fail-closed `FAIL_CLOSED_INVALID_JMP_BUF` negative proofs (NULL, zeroed, corrupted checksum)
	local negPassed = 0
	-- 5a: NULL env
	local okN1, errN1 = pcall(function()
		cpu.xLo[1] = 0
		cpu.xHi[1] = 0
		cpu.xLo[2] = 1
		cpu.xHi[2] = 0
		longjmpFn(cpu)
	end)
	if not okN1 and hasSub(tostring(errN1), "FAIL_CLOSED_INVALID_JMP_BUF") then
		negPassed += 1
	end
	-- 5b: Zeroed buffer
	for off = 0, 188, 4 do
		AArch64Cpu.storeU32(cpu, ENV_BAD + off, 0)
	end
	local okN2, errN2 = pcall(function()
		cpu.xLo[1] = ENV_BAD
		cpu.xHi[1] = 0
		cpu.xLo[2] = 1
		cpu.xHi[2] = 0
		longjmpFn(cpu)
	end)
	if not okN2 and hasSub(tostring(errN2), "FAIL_CLOSED_INVALID_JMP_BUF") then
		negPassed += 1
	end
	-- 5c: Valid jmp_buf corrupted by 1 bit
	AArch64Cpu.storeU32(cpu, ENV1 + 0x20, bit32.bxor(AArch64Cpu.loadU32(cpu, ENV1 + 0x20), 1))
	local okN3, errN3 = pcall(function()
		cpu.xLo[1] = ENV1
		cpu.xHi[1] = 0
		cpu.xLo[2] = 1
		cpu.xHi[2] = 0
		longjmpFn(cpu)
	end)
	if not okN3 and hasSub(tostring(errN3), "FAIL_CLOSED_INVALID_JMP_BUF") then
		negPassed += 1
	end
	assert(negPassed == 3, "Expected 3/3 FAIL_CLOSED_INVALID_JMP_BUF proofs")
	emitU32(negPassed)
end

-- =========================================================================
-- PART A.3: Structural & Fail-Closed Negative Proofs for TGCL / LVL0 / Spawner
-- =========================================================================
emitTag("S47_PARSER_NEGATIVES")
do
	local negOk = 0
	-- 1. Truncated TGCL header
	local ok1, e1 = pcall(LevelTgclParser.parse, buffer.create(12))
	if not ok1 and hasSub(tostring(e1), "FAIL_CLOSED_TGCL_TRUNCATED_HEADER") then
		negOk += 1
	end
	-- 2. Bad TGCL magic
	local badTgcl = buffer.create(44)
	buffer.writeu32(badTgcl, 0, 0xDEADBEEF)
	local ok2, e2 = pcall(LevelTgclParser.parse, badTgcl)
	if not ok2 and hasSub(tostring(e2), "FAIL_CLOSED_TGCL_BAD_MAGIC") then
		negOk += 1
	end
	-- 3. Non-finite NaN transform in minimal structural TGCL v1 unit fixture
	local nanTgcl = buffer.create(44 + 12 + 16 + 20 + (4 + 4 + 64))
	local strOff = 44 + 12 + 16
	local blobOff = strOff + 20
	buffer.writeu32(nanTgcl, 0, 0x4C434754)
	buffer.writeu32(nanTgcl, 4, 1)
	buffer.writeu32(nanTgcl, 8, 1) -- 1 type
	buffer.writeu32(nanTgcl, 12, 1) -- 1 field
	buffer.writeu32(nanTgcl, 16, 1) -- 1 obj
	buffer.writeu32(nanTgcl, 20, 0) -- 0 refs
	buffer.writeu32(nanTgcl, 24, 44)
	buffer.writeu32(nanTgcl, 28, 56)
	buffer.writeu32(nanTgcl, 32, strOff)
	buffer.writeu32(nanTgcl, 36, blobOff)
	buffer.writeu32(nanTgcl, 40, buffer.len(nanTgcl))
	-- TypeDef[0]: "LevelMesh" (off 0), fStart=0, fCnt=1
	buffer.writeu32(nanTgcl, 44, 0)
	buffer.writeu32(nanTgcl, 48, 0)
	buffer.writeu32(nanTgcl, 52, 1)
	-- FieldDef[0]: kind=0, "transform" (off 10), size=64, sub=0
	buffer.writeu32(nanTgcl, 56, 0)
	buffer.writeu32(nanTgcl, 60, 10)
	buffer.writeu32(nanTgcl, 64, 64)
	buffer.writeu32(nanTgcl, 68, 0)
	buffer.writestring(nanTgcl, strOff, "LevelMesh\0transform\0", 20)
	-- Obj 0: typeIdx=0, name="Box\0", 64 B transform with NaN at +48
	buffer.writeu32(nanTgcl, blobOff, 0)
	buffer.writestring(nanTgcl, blobOff + 4, "Box\0", 4)
	buffer.writeu32(nanTgcl, blobOff + 8 + 48, 0x7FC00000) -- qNaN
	local ok3, e3 = pcall(LevelTgclParser.parse, nanTgcl)
	if not ok3 and hasSub(tostring(e3), "FAIL_CLOSED_TGCL_NONFINITE_FLOAT") then
		negOk += 1
	end
	-- Valid finite variant of same minimal structural fixture must parse cleanly
	buffer.writeu32(nanTgcl, blobOff + 8 + 48, Float754.f32ToBits(1.5))
	buffer.writeu32(nanTgcl, blobOff + 8 + 60, Float754.f32ToBits(1.0))
	local parsedSmall = LevelTgclParser.parse(nanTgcl)
	assert(parsedSmall.exactEof and #parsedSmall.levelMeshes == 1 and parsedSmall.levelMeshes[1].tx == 1.5, "Valid small TGCL failed")

	-- 4. Truncated LVL0 header
	local ok4, e4 = pcall(LevelLvl0Parser.parse, buffer.create(16))
	if not ok4 and hasSub(tostring(e4), "FAIL_CLOSED_LVL0_TRUNCATED_HEADER") then
		negOk += 1
	end
	-- 5. Bad LVL0 magic
	local badLvl = buffer.create(136)
	buffer.writeu32(badLvl, 0, 0x12345678)
	local ok5, e5 = pcall(LevelLvl0Parser.parse, badLvl)
	if not ok5 and hasSub(tostring(e5), "FAIL_CLOSED_LVL0_BAD_MAGIC") then
		negOk += 1
	end
	-- 6. Bad meshopt header
	local badMeshopt = buffer.create(40)
	buffer.writeu8(badMeshopt, 0, 0xA1)
	local ok6, e6 = pcall(LevelLvl0Parser.decodeMeshoptVertexBufferV0, badMeshopt, 0, 40, 1, 36)
	if not ok6 and hasSub(tostring(e6), "FAIL_CLOSED_LVL0_MESHOPT_BAD_HEADER") then
		negOk += 1
	end
	-- 7. Bad LZ4 offset
	local badLz4 = buffer.create(4)
	buffer.writeu8(badLz4, 0, 0x10) -- 1 literal, matchlen=4
	buffer.writeu8(badLz4, 1, 0x41) -- 'A'
	buffer.writeu16(badLz4, 2, 99) -- OOB offset
	local ok7, e7 = pcall(function()
		LevelLvl0Parser.decompressLz4BlockDynamic(badLz4, 0, 4, 1024)
	end)
	if not ok7 and hasSub(tostring(e7), "FAIL_CLOSED_LVL0_LZ4_BAD_OFFSET") then
		negOk += 1
	end
	assert(negOk == 7, string.format("Expected 7/7 parser negatives, got %d", negOk))
	emitU32(negOk)
	emitU32(parsedSmall.digestFnv1a)

	-- 8. Empty-VFS fail-closed zero-dummy-geometry proof in RobloxLevelSpawner
	local emptySink = RobloxRenderAdapter.newHeadlessSink()
	local emptyVfs: RobloxLevelSpawner.VfsProvider = {
		readFile = function(_p: string): buffer?
			return nil
		end,
		hasFile = function(_p: string): boolean
			return false
		end,
	}
	local emptyRep = RobloxLevelSpawner.spawnLevel("Dawn", emptyVfs, emptySink.sink)
	assert(
		emptyRep.status == "EMPTY_VFS_FAIL_CLOSED"
			and emptyRep.totalMeshParts == 0
			and emptyRep.textureCount == 0
			and emptyRep.dummyGeometryCount == 0
			and not emptyRep.customGpuShadersAvailable
			and emptySink.meshCount == 0
			and emptySink.imageCount == 0,
		"Empty VFS must emit 0 meshes and 0 images"
	)
	emitStr(emptyRep.status)
	emitU32(emptyRep.totalMeshParts)
	emitU32(emptyRep.textureCount)
	emitU32(emptyRep.dummyGeometryCount)
end

-- =========================================================================
-- PART B: Live Unmodified CandleSpace & Dawn Objects.level.bin + BstBaked.meshes
-- (Staged by tools/verify_platform_s47_level_parsers_unit.py into temporary
--  git-ignored driver deleted in finally:; nil in standalone CI mode.)
-- =========================================================================
local __S47_LEVEL_PARSERS_LIVE_PACK_BUF: buffer? = nil

if __S47_LEVEL_PARSERS_LIVE_PACK_BUF ~= nil then
	emitTag("PARTB_REAL_LEVELS")
	local vfsSt = Vfs.new()
	local mount = AssetVfsLoader.parseAndMountPack(vfsSt, __S47_LEVEL_PARSERS_LIVE_PACK_BUF)
	emitU32(mount.entryCount)
	emitU32(mount.manifestDigestFnv1a)

	local realms = {
		{ name = "CandleSpace", expTypes = 198, expFdefs = 2419, expObjs = 10094, expRefs = 34922, expLms = 696, expVerts = 30838, expTris = 48766 },
		{ name = "Dawn", expTypes = 244, expFdefs = 2999, expObjs = 14385, expRefs = 41980, expLms = 794, expVerts = 109930, expTris = 168345 },
	}

	for _, r in ipairs(realms) do
		emitTag("REALM_" .. r.name)
		local objNorm = Vfs.normalizePath("Data/Levels/" .. r.name .. "/Objects.level.bin")
		local bakedNorm = Vfs.normalizePath("Data/Levels/" .. r.name .. "/BstBaked.meshes")
		assert(objNorm ~= nil and bakedNorm ~= nil, "Failed normalizing realm paths")
		local objRec = vfsSt.files[objNorm]
		local bakedRec = vfsSt.files[bakedNorm]
		assert(objRec ~= nil and bakedRec ~= nil, "Missing staged real level files for " .. r.name)

		local tgcl = LevelTgclParser.parse(objRec.data)
		assert(
			tgcl.typeCount == r.expTypes
				and tgcl.fieldDefCount == r.expFdefs
				and tgcl.objectCount == r.expObjs
				and tgcl.refCount == r.expRefs
				and #tgcl.levelMeshes == r.expLms
				and tgcl.exactEof,
			"TGCL count mismatch on " .. r.name
		)
		emitU32(tgcl.typeCount)
		emitU32(tgcl.fieldDefCount)
		emitU32(tgcl.objectCount)
		emitU32(tgcl.refCount)
		emitU32(#tgcl.levelMeshes)
		emitU32(#tgcl.envNodes)
		emitU32(#tgcl.cameraKeyFrames)
		emitU32(tgcl.pointLightCount)
		emitU32(#tgcl.textureRefs)
		emitU32(tgcl.digestFnv1a)

		local lvl0 = LevelLvl0Parser.parse(bakedRec.data, {
			maxVerticesPerChunk = 60000,
			maxTrianglesPerChunk = 20000,
			decodeLod0 = true,
		})
		assert(lvl0.geoVertexCount == r.expVerts and lvl0.geoTriangleCount == r.expTris, "LVL0 count mismatch on " .. r.name)
		local sumTris = 0
		local sumVerts = 0
		for _, ch in ipairs(lvl0.chunks) do
			assert(ch.vertexCount <= 60000 and ch.triangleCount <= 20000, "EditableMesh chunk cap exceeded")
			sumTris += ch.triangleCount
			sumVerts += ch.vertexCount
		end
		assert(sumTris == r.expTris, "Partitioned triangle sum mismatch on " .. r.name)
		emitU32(lvl0.version)
		emitU32(lvl0.geoVertexCount)
		emitU32(lvl0.geoTriangleCount)
		emitU32(lvl0.opaqueDrawCount)
		emitU32(lvl0.alphaDrawCount)
		emitU32(lvl0.vertexBufferDigestFnv1a)
		emitU32(#lvl0.chunks)
		emitU32(sumVerts)
		emitU32(sumTris)
		assert(lvl0.lod0 ~= nil, "Missing LOD0 summary")
		emitU32(lvl0.lod0.uncompressedBytes)
		emitU32(lvl0.lod0.entryCount)
		emitStr(lvl0.lod0.firstEntryName)
		emitU32(lvl0.lod0.digestFnv1a)
		emitU32(lvl0.digestFnv1a)
	end
else
	emitTag("PARTB_STANDALONE_CI_SKIP")
	emitU32(0)
end

emitTag("S47_UNIT_DONE")
return buffer.fromstring(table.concat(outParts))
