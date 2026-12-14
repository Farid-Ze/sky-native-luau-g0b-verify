--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s54_syscall_placeable_unit.luau
	Session 54 Phase 2 (`G-3`): Deterministic Unit & Differential Verification Suite for:
	  1. Opt-in `enableS54Syscall = true` (`405/368` `.plt`, default `false` -> `404/369` fail-closed),
	     verifying libc `PLT<syscall>` (`0x02C4D1A0`) `__NR_getrandom` (`278`) draws (`32` B, `48` B,
	     non-multiple-of-4 `7` B & `19` B, zero-len `0`, `GRND_NONBLOCK`/`GRND_INSECURE`, invalid flags
	     `0x8`/`0x6` -> `-1` + `EINVAL=22`, `NULL` buf -> `-1` + `EFAULT=14`, unhandled `284`/`135` traps)
	     against LIVE Unicorn ARM64 (`PlatformOracleTwin`).
	  2. Pure-Luau `src/platform/shared_space_map_runtime.luau` integrating frozen pure `[EKSAK 1:1]`
	     `SLICE_10`, `SLICE_11`, `SLICE_12`, `SLICE_13` over unmodified Sky `0.35.2`
	     `PlaceableDefs.json` (`458` props) & `MapDefs.json` (`19` layers / `10` realms / `70` landmarks).

	Supports standalone empty-VFS CI mode (`__S54_LIVE_PACK_BUF == nil`, `3/3` on physical ARM64 silicon)
	and full `9/9` live differential verification against Unicorn ARM64.
]]

local Memory = require("../src/vm/memory")
local AArch64Cpu = require("../src/vm/aarch64_cpu")
local _UopVm = require("../src/vm/aarch64_uop_vm")
local PlatformBridge = require("../src/platform/platform_bridge")
local Vfs = require("../src/platform/vfs")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local SharedSpaceMapRuntime = require("../src/platform/shared_space_map_runtime")

local __S54_LIVE_PACK_BUF: buffer? = nil

local chunks: { string } = {}
local scratch4 = buffer.create(4)
local function emitU32(v: number)
	buffer.writeu32(scratch4, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(chunks, buffer.readstring(scratch4, 0, 4))
end
local function emitTag(tag: string)
	table.insert(chunks, tag)
end

local FNV_OFFSET, FNV_PRIME = 0x811C9DC5, 0x01000193
local function fnvByte(h: number, b: number): number
	local x = bit32.bxor(h, bit32.band(b, 0xFF))
	return bit32.band(bit32.band(x, 0xFFFF) * FNV_PRIME + bit32.lshift(bit32.band(bit32.rshift(x, 16) * FNV_PRIME, 0xFFFF), 16), 0xFFFFFFFF)
end
local function hashGuestMem(cpu: AArch64Cpu.CpuState, va: number, len: number): number
	local h = FNV_OFFSET
	for i = 0, len - 1 do h = fnvByte(h, AArch64Cpu.loadU8(cpu, va + i)) end
	return h
end
local function fillGuest(cpu: AArch64Cpu.CpuState, va: number, len: number, byteVal: number)
	for i = 0, len - 1 do AArch64Cpu.storeU8(cpu, va + i, byteVal) end
end
local function callPlt(cpu: AArch64Cpu.CpuState, pltRva: number, fakeLr: number)
	AArch64Cpu.setX(cpu, 30, fakeLr, 0)
	local fn = cpu.fnTable[pltRva]
	assert(fn ~= nil, string.format("Missing fnTable handler at 0x%08X", pltRva))
	fn(cpu)
end

-- ============================================================================
-- Section 1 (`SYSC`): Opt-In `enableS54Syscall` & `PLT<syscall>` (`0x02C4D1A0`)
-- ============================================================================
emitTag("SYSC")
do
	-- 1a. Default S53 config (`enableS54Syscall` omitted/false) MUST stay 404/369 and trap `PLT<syscall>`
	local mem0 = Memory.createLinear(0x20000, 0x1E000, 0x20000)
	local cpu0 = AArch64Cpu.create(mem0, 0x1E000)
	local p53 = PlatformBridge.new({ enableS53Crypto = true })
	PlatformBridge.attach(cpu0, p53)
	assert(p53.implementedPltBoundCount == 404 and p53.failClosedPltBoundCount == 369)
	AArch64Cpu.setX(cpu0, 0, 278, 0)
	local okOff, errOff = pcall(function() callPlt(cpu0, 0x02C4D1A0, 0x02BF8BB8) end)
	assert(not okOff and string.find(tostring(errOff), "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED", 1, true) ~= nil)
	assert(string.find(tostring(errOff), "sym=syscall", 1, true) ~= nil)

	-- 1b. Opt-in `enableS54Syscall = true` -> 405/368 `.plt`, cascades S53 & all prior layers
	local mem = Memory.createLinear(0x20000, 0x1E000, 0x20000)
	local cpu = AArch64Cpu.create(mem, 0x1E000)
	local plat = PlatformBridge.new({ enableS54Syscall = true })
	PlatformBridge.attach(cpu, plat)
	assert(plat.implementedPltBoundCount == 405 and plat.failClosedPltBoundCount == 368)
	assert(plat.enableS54Syscall and plat.enableS53Crypto and plat.enableLayer6)
	local rng = plat.rng :: PlatformBridge.RngState
	emitU32(p53.implementedPltBoundCount); emitU32(p53.failClosedPltBoundCount)
	emitU32(plat.implementedPltBoundCount); emitU32(plat.failClosedPltBoundCount)

	-- Empty VFS fail-closed check via `open` (`0x02C4ADF0`) -> -1 + ENOENT (2)
	local ARENA = 0x70000000
	AArch64Cpu.mountElfZeroSpan(cpu, ARENA, 0x4000, false)
	local pathStr = "Data/Resources/PlaceableDefs.json"
	for i = 1, #pathStr do AArch64Cpu.storeU8(cpu, ARENA + 0x100 + i - 1, string.byte(pathStr, i)) end
	AArch64Cpu.storeU8(cpu, ARENA + 0x100 + #pathStr, 0)
	AArch64Cpu.setX(cpu, 0, ARENA + 0x100, 0); AArch64Cpu.setW(cpu, 1, 0)
	callPlt(cpu, 0x02C4ADF0, 0x017BE800)
	local fdLo, fdHi = AArch64Cpu.getX(cpu, 0)
	local eno = AArch64Cpu.loadU32(cpu, PlatformBridge.ErrnoDefs.ERRNO_CELL_VA)
	assert(fdLo == 0xFFFFFFFF and fdHi == 0xFFFFFFFF and eno == 2)
	emitU32(eno)

	-- Unhandled syscalls (`284` = __NR_mlock2, `135` = __NR_rt_sigprocmask) fail closed w/ 0 PRNG steps
	local cnt0 = rng.entropyCounter
	for _, nr in ipairs({ 284, 135 }) do
		AArch64Cpu.setX(cpu, 0, nr, 0)
		local okU, errU = pcall(function() callPlt(cpu, 0x02C4D1A0, 0x02BDCB0C) end)
		assert(not okU and string.find(tostring(errU), "FAIL_CLOSED_SYSCALL_UNHANDLED: nr=" .. tostring(nr), 1, true) ~= nil)
	end
	assert(rng.entropyCounter == cnt0)
	emitU32(2)

	-- (a) 32-byte & 48-byte OpenSSL DRBG draws (`flags = 0`)
	local BUF = ARENA + 0x400
	for _, drawLen in ipairs({ 32, 48 }) do
		fillGuest(cpu, BUF, drawLen + 8, 0xA5)
		AArch64Cpu.setX(cpu, 0, 278, 0); AArch64Cpu.setX(cpu, 1, BUF, 0)
		AArch64Cpu.setX(cpu, 2, drawLen, 0); AArch64Cpu.setW(cpu, 3, 0)
		callPlt(cpu, 0x02C4D1A0, 0x02BF8BB8)
		local rLo, rHi = AArch64Cpu.getX(cpu, 0)
		assert(rLo == drawLen and rHi == 0)
		assert(AArch64Cpu.loadU8(cpu, BUF + drawLen) == 0xA5)
		emitU32(rLo); emitU32(hashGuestMem(cpu, BUF, drawLen + 4))
	end

	-- (b) Non-multiple-of-4 draws (`7` B, `19` B) verifying exact trailing canary untouched
	for _, drawLen in ipairs({ 7, 19 }) do
		fillGuest(cpu, BUF, drawLen + 8, 0x5C)
		AArch64Cpu.setX(cpu, 0, 278, 0); AArch64Cpu.setX(cpu, 1, BUF, 0)
		AArch64Cpu.setX(cpu, 2, drawLen, 0); AArch64Cpu.setW(cpu, 3, 0)
		callPlt(cpu, 0x02C4D1A0, 0x02BF8BB8)
		local rLo, rHi = AArch64Cpu.getX(cpu, 0)
		assert(rLo == drawLen and rHi == 0)
		assert(AArch64Cpu.loadU8(cpu, BUF + drawLen) == 0x5C)
		emitU32(rLo); emitU32(hashGuestMem(cpu, BUF, drawLen + 4))
	end

	-- (c) Zero-length draw -> X0 = 0, errno untouched (`77`), 0 PRNG steps consumed
	local cntPre0 = rng.entropyCounter
	AArch64Cpu.storeU32(cpu, PlatformBridge.ErrnoDefs.ERRNO_CELL_VA, 77)
	AArch64Cpu.setX(cpu, 0, 278, 0); AArch64Cpu.setX(cpu, 1, BUF, 0)
	AArch64Cpu.setX(cpu, 2, 0, 0); AArch64Cpu.setW(cpu, 3, 0)
	callPlt(cpu, 0x02C4D1A0, 0x02BF8BB8)
	local zLo, zHi = AArch64Cpu.getX(cpu, 0)
	assert(zLo == 0 and zHi == 0 and AArch64Cpu.loadU32(cpu, PlatformBridge.ErrnoDefs.ERRNO_CELL_VA) == 77 and rng.entropyCounter == cntPre0)
	emitU32(zLo); emitU32(77)

	-- (d) Invalid flags `0x8` & `0x6` (`GRND_INSECURE | GRND_RANDOM`) -> -1 + EINVAL (22), 0 PRNG steps
	for _, badFlags in ipairs({ 0x8, 0x6 }) do
		AArch64Cpu.storeU32(cpu, PlatformBridge.ErrnoDefs.ERRNO_CELL_VA, 0)
		AArch64Cpu.setX(cpu, 0, 278, 0); AArch64Cpu.setX(cpu, 1, BUF, 0)
		AArch64Cpu.setX(cpu, 2, 16, 0); AArch64Cpu.setW(cpu, 3, badFlags)
		callPlt(cpu, 0x02C4D1A0, 0x02BF8BB8)
		local eLo, eHi = AArch64Cpu.getX(cpu, 0)
		local ec = AArch64Cpu.loadU32(cpu, PlatformBridge.ErrnoDefs.ERRNO_CELL_VA)
		assert(eLo == 0xFFFFFFFF and eHi == 0xFFFFFFFF and ec == 22 and rng.entropyCounter == cntPre0)
		emitU32(eLo); emitU32(eHi); emitU32(ec)
	end

	-- (e) NULL buffer with len=16 -> -1 + EFAULT (14), 0 PRNG steps
	AArch64Cpu.storeU32(cpu, PlatformBridge.ErrnoDefs.ERRNO_CELL_VA, 0)
	AArch64Cpu.setX(cpu, 0, 278, 0); AArch64Cpu.setX(cpu, 1, 0, 0)
	AArch64Cpu.setX(cpu, 2, 16, 0); AArch64Cpu.setW(cpu, 3, 0)
	callPlt(cpu, 0x02C4D1A0, 0x02BF8BB8)
	local nLo, nHi = AArch64Cpu.getX(cpu, 0)
	local nec = AArch64Cpu.loadU32(cpu, PlatformBridge.ErrnoDefs.ERRNO_CELL_VA)
	assert(nLo == 0xFFFFFFFF and nHi == 0xFFFFFFFF and nec == 14 and rng.entropyCounter == cntPre0)
	emitU32(nLo); emitU32(nHi); emitU32(nec)

	-- (f) Valid flags `GRND_NONBLOCK (0x1)` & `GRND_INSECURE (0x4)` (`16` B each)
	for _, okFlags in ipairs({ 0x1, 0x4 }) do
		fillGuest(cpu, BUF, 20, 0x33)
		AArch64Cpu.setX(cpu, 0, 278, 0); AArch64Cpu.setX(cpu, 1, BUF, 0)
		AArch64Cpu.setX(cpu, 2, 16, 0); AArch64Cpu.setW(cpu, 3, okFlags)
		callPlt(cpu, 0x02C4D1A0, 0x02BF8BB8)
		local rLo, rHi = AArch64Cpu.getX(cpu, 0)
		assert(rLo == 16 and rHi == 0)
		emitU32(rLo); emitU32(hashGuestMem(cpu, BUF, 20))
	end
	emitU32(rng.entropyCounter); emitU32(rng.syscallGetrandomCalls); emitU32(rng.syscallGetrandomBytes)
end

-- ============================================================================
-- Section 2 (`MNEG`): Empty-VFS Fail-Closed & Self-Contained `SLICE_10..13` Math Parity
-- ============================================================================
emitTag("MNEG")
do
	local okE, catE, errE = SharedSpaceMapRuntime.parseCatalog({})
	assert(not okE and catE == nil and errE == "FAIL_CLOSED_EMPTY_SHARED_SPACE_VFS")
	-- Self-contained synthetic JSON vector exercising SLICE_10/11/12/13 + connections graph on CI/silicon
	local okM, catM, errM = SharedSpaceMapRuntime.parseCatalog({
		placeableDefs = buffer.fromstring(
			'[{"name":"UnitPropRoll","category":"Light","mesh":"M1","diffuse1Tex":"T1","scale":[0.25],"volume":12,"volume_type":"M","shared_space_default_count":1,"shared_space_placement_count":2,"max_place_distance":10.0,"allow_roll":true,"yOffset":0.25,"surface_offset":0.1},'
			.. '{"name":"UnitPropUpright","category":"Music","mesh":"M2","diffuse1Tex":"T2","scale":[1.0,1.5,2.0],"volume":20,"volume_type":"L","shared_space_default_count":1,"shared_space_placement_count":1,"max_place_distance":8.0,"allow_roll":false,"yOffset":0.0,"surface_offset":0.0}]'
		),
		mapDefs = buffer.fromstring(
			'[{"name":"Realms","data":[{"name":"UnitRealm","posX":10,"posY":20,"sizePct":50,"landmarks":[{"name":"LmA","levelName":"LevA","locName":"locA","icon":"IcA","isFirstOfRealm":true,"isGoldenPath":true,"isKeyLandmark":true,"isTemple":false,"connections":["LmB"],"clouds":[{"icon":"c1"},{"icon":"c2"}]},{"name":"LmB","levelName":"LevB","locName":"locB","icon":"IcB","isFirstOfRealm":false,"isGoldenPath":true,"isKeyLandmark":false,"isTemple":true,"connections":["LmA"],"clouds":[{"icon":"c3"}]}]}]}]'
		),
	})
	assert(okM and catM ~= nil, "Self-contained parseCatalog failed: " .. tostring(errM))
	local st = SharedSpaceMapRuntime.createState(catM :: SharedSpaceMapRuntime.SharedSpaceMapCatalog, 35)
	local okR1, msgR1, inst1 = SharedSpaceMapRuntime.placeProp(st, "UnitPropRoll", 0, 1, 0, 3, 2, -4, 0.6, 0.8, 0.0, 0, 0, -1)
	assert(okR1 and msgR1 == "OK" and inst1 ~= nil)
	local okBadSlope, msgSlope = SharedSpaceMapRuntime.placeProp(st, "UnitPropUpright", 0, 1, 0, 2, 1, -2, 0.8, 0.6, 0.0, 1, 0, 0)
	assert(not okBadSlope and msgSlope == "REJECTED_STEEP_SURFACE_NO_ROLL")
	local okBadDist, msgDist = SharedSpaceMapRuntime.placeProp(st, "UnitPropUpright", 0, 1, 0, 12, 1, 0, 0, 1, 0, 1, 0, 0)
	assert(not okBadDist and msgDist == "REJECTED_OUT_OF_RANGE")
	local okU2, msgU2, inst2 = SharedSpaceMapRuntime.placeProp(st, "UnitPropUpright", 0, 1, 0, 2, 1, -3, 0, 1, 0, 0.6, 0, -0.8)
	assert(okU2 and msgU2 == "OK" and inst2 ~= nil and st.usedVolume == 32)
	local okVol, msgVol = SharedSpaceMapRuntime.placeProp(st, "UnitPropRoll", 0, 1, 0, 1, 1, -1, 0, 1, 0, 0, 0, -1)
	assert(not okVol and msgVol == "REJECTED_VOLUME_BUDGET_EXCEEDED")
	local okSh, _ = SharedSpaceMapRuntime.discoverLandmarkShrine(st, "LmA")
	assert(okSh and st.discoveredShrineCount == 1 and st.clearedCloudsCount == 2)
	local okC, conns, _ = SharedSpaceMapRuntime.getConnectedLandmarks(st, "LmA")
	assert(okC and #conns == 1 and conns[1] == "LmB")
	emitU32(st.usedVolume); emitU32(st.clearedCloudsCount)
	emitU32(SharedSpaceMapRuntime.computeStateDigestFnv1a(st))
end

-- ============================================================================
-- Section 3 (`SHSP` / `CION`): Live Unmodified Sky 0.35.2 `PlaceableDefs.json` & `MapDefs.json`
-- ============================================================================
if __S54_LIVE_PACK_BUF == nil then
	emitTag("CION")
	emitU32(0)
else
	emitTag("SHSP")
	local vfs = Vfs.new()
	AssetVfsLoader.parseAndMountPack(vfs, __S54_LIVE_PACK_BUF)
	local pRaw = Vfs.getFileBytes(vfs, "Data/Resources/PlaceableDefs.json")
	local mRaw = Vfs.getFileBytes(vfs, "Data/Resources/MapDefs.json")
	assert(pRaw ~= nil and mRaw ~= nil, "Missing PlaceableDefs.json or MapDefs.json")
	local okCat, cat, errCat = SharedSpaceMapRuntime.parseCatalog({
		placeableDefs = buffer.fromstring(pRaw),
		mapDefs = buffer.fromstring(mRaw),
	})
	assert(okCat and cat ~= nil, "Live parseCatalog failed: " .. tostring(errCat))
	local c = cat :: SharedSpaceMapRuntime.SharedSpaceMapCatalog
	assert(c.propCount == 458 and c.mapLayerCount == 19 and c.realmCount == 10 and c.landmarkCount == 70 and c.decorativeSpriteCount == 769)
	local dawn = c.realmsByName["Dawn"]
	assert(dawn ~= nil and #dawn.landmarks == 13)
	emitU32(c.propCount); emitU32(c.mapLayerCount); emitU32(c.realmCount); emitU32(c.landmarkCount); emitU32(c.decorativeSpriteCount)
	emitU32(c.catalogDigestFnv1a)

	local st = SharedSpaceMapRuntime.createState(c, 100)
	-- 1. AP04Bonfire (scale=[0.1], vol=30, cap=2, maxDist=15)
	local ok1, _, i1 = SharedSpaceMapRuntime.placeProp(st, "AP04Bonfire", 0, 1, 0, 4, 0, -5, 0, 1, 0, 0, 0, -1)
	assert(ok1 and i1 ~= nil and st.usedVolume == 30)
	-- 2. AP05Brazier_01 (vol=7, cap=4, allowRoll=true on sloped wall normal (0.6, 0.8, 0))
	local ok2, _, i2 = SharedSpaceMapRuntime.placeProp(st, "AP05Brazier_01", 0, 1, 0, 3, 2, -4, 0.6, 0.8, 0, 0.8, 0, -0.6)
	assert(ok2 and i2 ~= nil and st.usedVolume == 37)
	-- 3. Table (scale=[0.1,0.075,0.05], vol=30, cap=2)
	local ok3, _, i3 = SharedSpaceMapRuntime.placeProp(st, "Table", 0, 1, 0, -2, 0, -6, 0, 1, 0, 1, 0, 0)
	assert(ok3 and i3 ~= nil and st.usedVolume == 67)
	-- 4. AP23PlaceablePianoBasic (allowRoll=false, vol=20, cap=1): reject steep slope, reject >15m, then accept upright
	local okSt, errSt = SharedSpaceMapRuntime.placeProp(st, "AP23PlaceablePianoBasic", 0, 1, 0, 2, 1, -2, 0.9, 0.4358899, 0, 0, 0, -1)
	assert(not okSt and errSt == "REJECTED_STEEP_SURFACE_NO_ROLL")
	local okFar, errFar = SharedSpaceMapRuntime.placeProp(st, "AP23PlaceablePianoBasic", 0, 1, 0, 20, 0, 0, 0, 1, 0, 0, 0, -1)
	assert(not okFar and errFar == "REJECTED_OUT_OF_RANGE")
	local ok4, _, i4 = SharedSpaceMapRuntime.placeProp(st, "AP23PlaceablePianoBasic", 0, 1, 0, 5, 0, -3, 0, 1, 0, 0, 0, -1)
	assert(ok4 and i4 ~= nil and st.usedVolume == 87)
	-- Per-prop cap rejection (cap=1 on AP23PlaceablePianoBasic)
	local okCap, errCap = SharedSpaceMapRuntime.placeProp(st, "AP23PlaceablePianoBasic", 0, 1, 0, 6, 0, -3, 0, 1, 0, 0, 0, -1)
	assert(not okCap and errCap == "REJECTED_PROP_COUNT_LIMIT")
	-- Volume budget rejection (87 + 30 = 117 > 100)
	local okVb, errVb = SharedSpaceMapRuntime.placeProp(st, "Table", 0, 1, 0, -3, 0, -5, 0, 1, 0, 0, 0, -1)
	assert(not okVb and errVb == "REJECTED_VOLUME_BUDGET_EXCEEDED")
	-- Remove Table (instanceId = i3.instanceId) -> usedVolume = 57 -> place Table again -> 87!
	local okRm, _ = SharedSpaceMapRuntime.removeProp(st, (i3 :: SharedSpaceMapRuntime.PlacedPropInstance).instanceId)
	assert(okRm and st.usedVolume == 57)
	local ok3b, _, i3b = SharedSpaceMapRuntime.placeProp(st, "Table", 0, 1, 0, -3, 0, -5, 0, 1, 0, 0, 0, -1)
	assert(ok3b and i3b ~= nil and st.usedVolume == 87)

	-- Map Shrine discovery across real Dawn landmarks
	for _, lm in ipairs({ "DawnCave", "Dawn_Shrine", "Dawn_Plateau" }) do
		local okD, _ = SharedSpaceMapRuntime.discoverLandmarkShrine(st, lm)
		assert(okD)
	end
	local okDup, errDup = SharedSpaceMapRuntime.discoverLandmarkShrine(st, "Dawn_Shrine")
	assert(not okDup and errDup == "ERR_SHRINE_ALREADY_DISCOVERED")
	local okConn, conns, _ = SharedSpaceMapRuntime.getConnectedLandmarks(st, "Dawn_Shrine")
	assert(okConn and #conns == 0)

	emitU32(st.usedVolume); emitU32(#st.orderedInstanceIds)
	emitU32(st.discoveredShrineCount); emitU32(st.clearedCloudsCount)
	emitU32(SharedSpaceMapRuntime.computeStateDigestFnv1a(st))
end

return buffer.fromstring(table.concat(chunks))
