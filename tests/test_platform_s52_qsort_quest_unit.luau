--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s52_qsort_quest_unit.luau
	Session 52 Phase 2 (`G-2` & `G-3`): Deterministic Unit & Differential Verification Suite for:
	  1. Opt-in `PLT<qsort>` (`0x02C4D2F0`, `enableS52Qsort = true`, default `false` fail-closed isolation),
	     index-permuted bottom-up iterative stable merge sort, `AAPCS64` `SP`/`X19..X29`/`Q8..Q15` preservation,
	     equal-key 80-byte struct stability, and real binary `0x02AD97A0` (all 3 calls incl. tail-call `0x02AD9800`)
	     + `0x02AD9804` comparator parity against Unicorn ARM64.
	  2. `src/platform/quest_spirit_progression.luau` over unmodified Sky `0.35.2` Quest/Season/Spirit JSONs
	     + frozen `[EKSAK 1:1]` `SLICE_05`, `SLICE_09`, and `SLICE_17`.

	Supports standalone CI empty-VFS mode (`__S52_LIVE_PACK_BUF == nil`, `3/3` on physical ARM64 silicon)
	and full `9/9` live differential verification against Unicorn ARM64.
]]

local Memory = require("../src/vm/memory")
local AArch64Cpu = require("../src/vm/aarch64_cpu")
local UopVm = require("../src/vm/aarch64_uop_vm")
local PlatformBridge = require("../src/platform/platform_bridge")
local Vfs = require("../src/platform/vfs")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local QuestSpirit = require("../src/platform/quest_spirit_progression")

local __S52_LIVE_PACK_BUF: buffer? = nil
local __S52_LIVE_QSORT_UOP_IMAGE: UopVm.UopImage? = nil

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
local function hashGuestMem(cpu: AArch64Cpu.CpuState, baseVa: number, byteLen: number): number
	local h = FNV_OFFSET
	for i = 0, byteLen - 1 do
		h = fnvByte(h, AArch64Cpu.loadU8(cpu, baseVa + i))
	end
	return h
end

local function fillAdversarialStructArray(cpu: AArch64Cpu.CpuState, baseVa: number, count: number, seed: number)
	-- Deterministic 80-byte (0x50) structs with adversarial equal/edge uint32 keys at +0x18 and unique payloads
	local keys = { 0xFFFFFFFF, 0x00000005, 0x80000000, 0x00000005, 0x00000000, 0x7FFFFFFF, 0x80000000, 0x00000005 }
	for r = 0, count - 1 do
		local elemVa = baseVa + r * 0x50
		for w = 0, 19 do
			local v = bit32.band((seed * 2654435761 + r * 0x9E3779B1 + w * 0x01000193), 0xFFFFFFFF)
			AArch64Cpu.storeU32(cpu, elemVa + w * 4, v)
		end
		local k = keys[(r % #keys) + 1]
		if r >= 8 and (r % 3 == 0) then
			k = bit32.band(0x80000000 + ((count - r) // 4), 0xFFFFFFFF)
		end
		AArch64Cpu.storeU32(cpu, elemVa + 0x18, k)
		AArch64Cpu.storeU32(cpu, elemVa + 0x00, r) -- original ordinal to prove stability!
	end
end

-- ============================================================================
-- Section 1 (`QSRT`): Opt-In Isolation, Guards, Stable Merge Sort & Empty-VFS
-- (Runs identically in BOTH standalone CI 3/3 and live 9/9)
-- ============================================================================
emitTag("QSRT")

-- 1a. Verify default `enableS52Qsort = false` leaves `PLT<qsort>` fail-closed (`395` PLTs)
do
	local memOff = Memory.createLinear(0x4000, 256)
	local cpuOff = AArch64Cpu.create(memOff, 0x3F00, 0, 0x10000000)
	local platOff = PlatformBridge.new({ enableS51Jni = true })
	PlatformBridge.attach(cpuOff, platOff)
	assert(platOff.enableS52Qsort == false and platOff.implementedPltBoundCount == 395, "Default S51 PLT count drifted")
	local okOff, errOff = pcall(function()
		PlatformBridge.callSymbol(cpuOff, platOff, "qsort")
	end)
	assert(not okOff and string.find(tostring(errOff), "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED: sym=qsort", 1, true) ~= nil, "qsort must fail closed by default")
	emitU32(platOff.implementedPltBoundCount)
	emitU32(platOff.failClosedPltBoundCount)
end

-- 1b. Verify `enableS52Qsort = true` (`396` PLTs), fast-paths, fail-closed guards & equal-key 80B stable sort
do
	local mem = Memory.createLinear(0x8000, 256)
	local cpu = AArch64Cpu.create(mem, 0x10007F00, 0, 0x10000000)
	local plat = PlatformBridge.new({ enableS52Qsort = true })
	PlatformBridge.attach(cpu, plat)
	assert(plat.enableS52Qsort == true and plat.implementedPltBoundCount == 396, "S52 qsort PLT count mismatch")
	emitU32(plat.implementedPltBoundCount)

	-- Register clean Luau comparator matching 0x02AD9804 semantics at synthetic test VA 0x02AD9804
	local SYNTH_CMP_VA = 0x02AD9804
	AArch64Cpu.registerFunction(cpu, SYNTH_CMP_VA, function(c: AArch64Cpu.CpuState)
		local pA, _ = AArch64Cpu.getX(c, 0)
		local pB, _ = AArch64Cpu.getX(c, 1)
		local kA = AArch64Cpu.loadU32(c, pA + 0x18)
		local kB = AArch64Cpu.loadU32(c, pB + 0x18)
		if kA < kB then
			AArch64Cpu.setW(c, 0, 0xFFFFFFFF)
		elseif kA > kB then
			AArch64Cpu.setW(c, 0, 1)
		else
			AArch64Cpu.setW(c, 0, 0)
		end
	end)

	-- Fast-paths (`nmemb = 0`, `size = 0`, `nmemb = 1`) must invoke 0 comparisons
	AArch64Cpu.mountElfZeroSpan(cpu, 0x03080000, 0x2000, false)
	fillAdversarialStructArray(cpu, 0x03080000, 12, 7)
	local hBefore = hashGuestMem(cpu, 0x03080000, 12 * 0x50)
	local qState = plat.qsort :: PlatformBridge.QsortState
	AArch64Cpu.setX(cpu, 0, 0x03080000, 0); AArch64Cpu.setX(cpu, 1, 0, 0); AArch64Cpu.setX(cpu, 2, 0x50, 0); AArch64Cpu.setX(cpu, 3, SYNTH_CMP_VA, 0)
	PlatformBridge.callSymbol(cpu, plat, "qsort")
	AArch64Cpu.setX(cpu, 0, 0x03080000, 0); AArch64Cpu.setX(cpu, 1, 12, 0); AArch64Cpu.setX(cpu, 2, 0, 0); AArch64Cpu.setX(cpu, 3, SYNTH_CMP_VA, 0)
	PlatformBridge.callSymbol(cpu, plat, "qsort")
	AArch64Cpu.setX(cpu, 0, 0x03080000, 0); AArch64Cpu.setX(cpu, 1, 1, 0); AArch64Cpu.setX(cpu, 2, 0x50, 0); AArch64Cpu.setX(cpu, 3, SYNTH_CMP_VA, 0)
	PlatformBridge.callSymbol(cpu, plat, "qsort")
	assert(qState.totalComparatorInvocations == 0 and hashGuestMem(cpu, 0x03080000, 12 * 0x50) == hBefore, "Fast-path mutated state")

	-- Fail-closed guard checks (`INVALID_PTR`, `OVERFLOW`, `UNALIGNED_SP`, `MAX_DEPTH`)
	local guardPass = 0
	local function expectTrap(pat: string, setupFn: () -> ())
		setupFn()
		local okG, errG = pcall(function() PlatformBridge.callSymbol(cpu, plat, "qsort") end)
		if not okG and string.find(tostring(errG), pat, 1, true) ~= nil then guardPass += 1 end
	end
	expectTrap("FAIL_CLOSED_QSORT_INVALID_PTR", function()
		AArch64Cpu.setX(cpu, 0, 0, 0); AArch64Cpu.setX(cpu, 1, 2, 0); AArch64Cpu.setX(cpu, 2, 8, 0); AArch64Cpu.setX(cpu, 3, SYNTH_CMP_VA, 0)
	end)
	expectTrap("FAIL_CLOSED_QSORT_INVALID_PTR", function()
		AArch64Cpu.setX(cpu, 0, 0x03080000, 0); AArch64Cpu.setX(cpu, 1, 2, 0); AArch64Cpu.setX(cpu, 2, 8, 0); AArch64Cpu.setX(cpu, 3, SYNTH_CMP_VA + 2, 0)
	end)
	expectTrap("FAIL_CLOSED_QSORT_OVERFLOW", function()
		AArch64Cpu.setX(cpu, 0, 0x03080000, 0); AArch64Cpu.setX(cpu, 1, 70000, 0); AArch64Cpu.setX(cpu, 2, 80, 0); AArch64Cpu.setX(cpu, 3, SYNTH_CMP_VA, 0)
	end)
	expectTrap("FAIL_CLOSED_QSORT_UNALIGNED_SP", function()
		cpu.spLo = 0x10007F08
		AArch64Cpu.setX(cpu, 0, 0x03080000, 0); AArch64Cpu.setX(cpu, 1, 2, 0); AArch64Cpu.setX(cpu, 2, 80, 0); AArch64Cpu.setX(cpu, 3, SYNTH_CMP_VA, 0)
	end)
	cpu.spLo = 0x10007F00
	qState.qsortDepth = 8
	expectTrap("FAIL_CLOSED_QSORT_MAX_DEPTH", function()
		AArch64Cpu.setX(cpu, 0, 0x03080000, 0); AArch64Cpu.setX(cpu, 1, 2, 0); AArch64Cpu.setX(cpu, 2, 80, 0); AArch64Cpu.setX(cpu, 3, SYNTH_CMP_VA, 0)
	end)
	qState.qsortDepth = 0
	assert(guardPass == 5, "Expected 5 qsort guard traps")
	emitU32(guardPass)

	-- Set callee-saved sentinels (`X19..X29`, 128-bit `Q8..Q15`, `X30`) and sort 12 adversarial 80-byte structs
	for r = 19, 29 do AArch64Cpu.setX(cpu, r, 0x11000000 + r, 0x22000000 + r) end
	for q = 8, 15 do
		local slot = q + 1
		cpu.q0[slot] = 0xA0000000 + q; cpu.q1[slot] = 0xB0000000 + q
		cpu.q2[slot] = 0xC0000000 + q; cpu.q3[slot] = 0xD0000000 + q
	end
	AArch64Cpu.setX(cpu, 30, 0x02AD97D0, 0)
	AArch64Cpu.setX(cpu, 0, 0x03080000, 0); AArch64Cpu.setX(cpu, 1, 12, 0); AArch64Cpu.setX(cpu, 2, 0x50, 0); AArch64Cpu.setX(cpu, 3, SYNTH_CMP_VA, 0)
	PlatformBridge.callSymbol(cpu, plat, "qsort")

	-- Assert sorted + stable tie-break (strictly increasing original ordinal for equal +0x18 keys!)
	for r = 0, 10 do
		local k0 = AArch64Cpu.loadU32(cpu, 0x03080000 + r * 0x50 + 0x18)
		local k1 = AArch64Cpu.loadU32(cpu, 0x03080000 + (r + 1) * 0x50 + 0x18)
		local o0 = AArch64Cpu.loadU32(cpu, 0x03080000 + r * 0x50)
		local o1 = AArch64Cpu.loadU32(cpu, 0x03080000 + (r + 1) * 0x50)
		assert(k0 < k1 or (k0 == k1 and o0 < o1), "Stable merge sort invariant violated!")
	end
	for r = 19, 29 do
		local lo, hi = AArch64Cpu.getX(cpu, r)
		assert(lo == 0x11000000 + r and hi == 0x22000000 + r, "X callee-saved register clobbered")
	end
	for q = 8, 15 do
		local slot = q + 1
		assert(cpu.q0[slot] == 0xA0000000 + q and cpu.q3[slot] == 0xD0000000 + q, "Q8..Q15 clobbered")
	end
	local lrLo, _ = AArch64Cpu.getX(cpu, 30)
	assert(lrLo == 0x02AD97D0 and cpu.spLo == 0x10007F00, "LR/SP clobbered")
	emitU32(qState.totalComparatorInvocations)
	emitU32(hashGuestMem(cpu, 0x03080000, 12 * 0x50))
end

-- 1c. Empty-VFS Fail-Closed + DAG Cycle Guard + Frozen SLICE_05/09/17 Self-Check
emitTag("QNEG")
do
	local okEmpty, catEmpty, errEmpty = QuestSpirit.parseQuestAndSpiritCatalog({})
	assert(not okEmpty and catEmpty == nil and errEmpty == "FAIL_CLOSED_EMPTY_QUEST_SPIRIT_VFS", "Empty VFS must fail closed")
	local okCyc, errCyc = pcall(function()
		QuestSpirit.parseQuestAndSpiritCatalog({
			dailyQuestDefs = buffer.fromstring("[]"),
			prereqEdges = { a = { "b" }, b = { "c" }, c = { "a" } },
		})
	end)
	assert(not okCyc and string.find(tostring(errCyc), "FAIL_CLOSED_QUEST_DAG_CYCLE", 1, true) ~= nil, "DAG cycle must fail closed")
	emitU32(2)
end

-- ============================================================================
-- Section 2 (`ELFQ`) & Section 3 (`QSM9`): Live Binary 0x02AD97A0 + Real JSONs
-- ============================================================================
if __S52_LIVE_PACK_BUF == nil or __S52_LIVE_QSORT_UOP_IMAGE == nil then
	emitTag("CION")
	emitU32(0)
else
	-- Section 2: Real ELF 0x02AD97A0 (3 qsort calls incl. tail-call 0x02AD9800) + 0x02AD9804 comparator
	emitTag("ELFQ")
	local mem2 = Memory.createLinear(0x8000, 256)
	local cpu2 = AArch64Cpu.create(mem2, 0x60007F00, 0, 0x60000000)
	local vm2 = UopVm.create(2000000)
	UopVm.mountImage(vm2, cpu2, __S52_LIVE_QSORT_UOP_IMAGE)
	UopVm.attachToCpu(vm2, cpu2)
	local plat2 = PlatformBridge.new({ enableS52Qsort = true })
	PlatformBridge.attach(cpu2, plat2, vm2)

	-- Mount 5 RW pages covering 0x0307FF88 (164*80B), 0x030832C8 (2*80B), 0x03083368 (5*80B)
	AArch64Cpu.mountElfZeroSpan(cpu2, 0x0307F000, 0x5000, false)
	fillAdversarialStructArray(cpu2, 0x03083368, 5, 11)
	fillAdversarialStructArray(cpu2, 0x0307FF88, 164, 23)
	fillAdversarialStructArray(cpu2, 0x030832C8, 2, 37)

	for r = 19, 29 do AArch64Cpu.setX(cpu2, r, 0x33000000 + r, 0x44000000 + r) end
	for q = 8, 15 do
		local slot = q + 1
		cpu2.q0[slot] = 0x55000000 + q; cpu2.q1[slot] = 0x66000000 + q
		cpu2.q2[slot] = 0x77000000 + q; cpu2.q3[slot] = 0x88000000 + q
	end
	AArch64Cpu.setX(cpu2, 30, 0x7FFF0000, 0)
	UopVm.execute(vm2, cpu2, 0x02AD97A0, 2000000)

	local qs2 = plat2.qsort :: PlatformBridge.QsortState
	assert(qs2.totalCalls == 3, "0x02AD97A0 must invoke qsort 3 times")
	emitU32(qs2.totalCalls)
	emitU32(qs2.totalComparatorInvocations)
	emitU32(cpu2.spLo)
	for r = 19, 29 do
		local lo, hi = AArch64Cpu.getX(cpu2, r)
		emitU32(lo); emitU32(hi)
	end
	for q = 8, 15 do
		local slot = q + 1
		emitU32(cpu2.q0[slot]); emitU32(cpu2.q1[slot]); emitU32(cpu2.q2[slot]); emitU32(cpu2.q3[slot])
	end
	emitU32(hashGuestMem(cpu2, 0x03083368, 5 * 0x50))
	emitU32(hashGuestMem(cpu2, 0x0307FF88, 164 * 0x50))
	emitU32(hashGuestMem(cpu2, 0x030832C8, 2 * 0x50))

	-- Section 3: Live Unmodified Sky 0.35.2 Quest, Season & Spirit Progression FSM (`SLICE_05/09/17`)
	emitTag("QSM9")
	local vfs = Vfs.new()
	AssetVfsLoader.parseAndMountPack(vfs, __S52_LIVE_PACK_BUF)
	local function getBuf(vp: string): buffer
		local s = Vfs.getFileBytes(vfs, vp)
		assert(s ~= nil, "Missing VFS entry: " .. vp)
		return buffer.fromstring(s)
	end
	local okCat, cat, errCat = QuestSpirit.parseQuestAndSpiritCatalog({
		dailyQuestDefs = getBuf("Data/Resources/DailyQuestDefs.json"),
		worldQuestDefs = getBuf("Data/Resources/WorldQuestDefs.json"),
		cameraQuestDefs = getBuf("Data/Resources/CameraQuestDefs.json"),
		questConfig = getBuf("Data/Resources/QuestConfig.json"),
		questGroups = getBuf("Data/Resources/QuestGroups.json"),
		seasonTemplate = getBuf("Data/Resources/SeasonTemplate.json"),
		creatureQuestDefs = getBuf("Data/Resources/CreatureQuestDefs.json"),
		creatureQuestWaveDefs = getBuf("Data/Resources/CreatureQuestWaveDefs.json"),
		npcDefs = getBuf("Data/Resources/NpcDefs.json"),
	})
	assert(okCat and cat ~= nil, "Catalog parse failed: " .. tostring(errCat))
	local c = cat :: QuestSpirit.QuestAndSpiritCatalog
	assert(c.dailyCount == 404 and c.worldCount == 366 and c.cameraCount == 15 and c.configCount == 27 and c.groupCount == 2 and c.seasonEntriesCount == 74 and c.spiritCount == 493 and c.relationshipMenuCount == 429)
	emitU32(c.dailyCount); emitU32(c.worldCount); emitU32(c.cameraCount); emitU32(c.configCount)
	emitU32(c.groupCount); emitU32(c.seasonEntriesCount); emitU32(c.spiritCount); emitU32(c.relationshipMenuCount)
	emitU32(c.catalogDigestFnv1a)

	local ps = QuestSpirit.createPlayerState(c)
	-- 3a. QuestGroups `only_one_active` + `auto_collect_subsequent`
	local okA1, _ = QuestSpirit.activateQuest(ps, "ap31_fetch_01"); assert(okA1)
	local okA2, errA2 = QuestSpirit.activateQuest(ps, "ap31_fetch_02")
	assert(not okA2 and string.find(errA2, "ERR_GROUP_ONLY_ONE_ACTIVE:ap31_fetch_01", 1, true) ~= nil)
	local okP1, stP1 = QuestSpirit.advanceQuestProgress(ps, "ap31_fetch_01", 1000); assert(okP1 and stP1 == "COMPLETED")
	local okC1, _ = QuestSpirit.claimQuestReward(ps, "ap31_fetch_01"); assert(okC1)
	local okA1b, _ = QuestSpirit.activateQuest(ps, "ap31_fetch_01"); assert(okA1b)
	local okP1b, stP1b = QuestSpirit.advanceQuestProgress(ps, "ap31_fetch_01", 1000); assert(okP1b and stP1b == "AUTO_CLAIMED")
	local okA2b, _ = QuestSpirit.activateQuest(ps, "ap31_fetch_02"); assert(okA2b)

	-- 3b. WorldQuest `once_lifetime` idempotency
	local okW1, _ = QuestSpirit.activateQuest(ps, "ap09_fetch_01"); assert(okW1)
	local okWp, _ = QuestSpirit.advanceQuestProgress(ps, "ap09_fetch_01", 1000); assert(okWp)
	local okWc, _ = QuestSpirit.claimQuestReward(ps, "ap09_fetch_01"); assert(okWc)
	local okWc2, errWc2 = QuestSpirit.claimQuestReward(ps, "ap09_fetch_01"); assert(not okWc2 and errWc2 == "ERR_ALREADY_CLAIMED")
	local okWr, errWr = QuestSpirit.activateQuest(ps, "ap09_fetch_01"); assert(not okWr and errWr == "ERR_ONCE_LIFETIME_COMPLETED")

	-- 3c. CameraQuest `subject_mesh_names` match
	local okCam, _ = QuestSpirit.activateQuest(ps, "dosunlight_bonus_1_2026"); assert(okCam)
	local matched = QuestSpirit.recordCameraSubjectMatch(ps, "CharCrabBAnim")
	assert(#matched == 1 and matched[1] == "dosunlight_bonus_1_2026")
	local okCamClaim, _ = QuestSpirit.claimQuestReward(ps, "dosunlight_bonus_1_2026"); assert(okCamClaim)

	-- 3d. Spirit Constellation Wing Buff unlocks (`SLICE_05` + `SLICE_09`)
	local sp1, sp2 = c.orderedSpiritNames[1], c.orderedSpiritNames[2]
	local okSkip, errSkip = QuestSpirit.unlockSpiritNode(ps, sp1, 1); assert(not okSkip and errSkip == "ERR_PREREQ_NODE_LOCKED")
	for _, spName in ipairs({ sp1, sp2 }) do
		for tier = 0, 2 do
			local okU, _ = QuestSpirit.unlockSpiritNode(ps, spName, tier); assert(okU)
		end
	end
	assert(ps.wallet.winged_light == 2 and ps.wingLevel == 2 and ps.nextWingThreshold == 10)

	-- 3e. `SLICE_17` shop/location gate checks
	local g1 = QuestSpirit.checkShopQuestGate(ps, "ap09_fetch_01", "CandleSpace")
	local g2 = QuestSpirit.checkShopQuestGate(ps, "ap09_fetch_01", "Dawn")
	local g3 = QuestSpirit.checkShopQuestGate(ps, "questap15", "CandleSpace")
	assert(g1 == 1 and g2 == 0 and g3 == 0, "SLICE_17 shop gate mismatch")

	emitU32(ps.wallet.regular_candles); emitU32(ps.wallet.season_candles); emitU32(ps.wallet.hearts)
	emitU32(ps.wallet.ascended_candles); emitU32(ps.wallet.winged_light)
	emitU32(ps.wingLevel); emitU32(ps.nextWingThreshold); emitU32(ps.constellationCurveBits)
	emitU32(g1); emitU32(g2); emitU32(g3)
	emitU32(QuestSpirit.computeProgressionDigestFnv1a(ps))
end

return buffer.fromstring(table.concat(chunks))
