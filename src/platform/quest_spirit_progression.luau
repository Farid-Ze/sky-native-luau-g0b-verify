--!strict
--!native
--!optimize 2
--[[
	src/platform/quest_spirit_progression.luau | Classification: [TERBATAS_PLATFORM_BRIDGE]
	Pure-Luau Quest & Spirit Progression FSM over unmodified Sky JSON assets (`0` Roblox globals,
	`0` HttpService, `0` loadstring, `0` math.lerp/host trig, `0` dummy quests/spirits).
	Integrates frozen [EKSAK 1:1] SLICE_05, SLICE_09, and SLICE_17.
]]
local JsonParser = require("./json_rfc8259_parser")
local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local SkyWingedLight = require("../core/sky_winged_light_progression")
local SkySlice09 = require("../core/sky_audio_vca_and_constellation")
local SkyMultiLibc = require("../core/sky_multi_libc_pure_quest_and_platform")

type LinearMemory = Memory.LinearMemory
export type WalletState = { regular_candles: number, season_candles: number, hearts: number, ascended_candles: number, winged_light: number }
export type QuestDef = {
	id: string, kind: string, group: string, targetMilli: number, onceLifetime: boolean,
	autoCollectFirst: boolean, autoCollectSubsequent: boolean, levelName: string, npc: string,
	rewardCurrency1: string, rewardAmount1: number, rewardCurrency2: string, rewardAmount2: number,
	subjectMeshes: { [string]: boolean }?,
}
export type SpiritDef = { name: string, hasRelationshipMenu: boolean, capeLevel: number }
export type QuestBundleBuffers = {
	dailyQuestDefs: buffer?, worldQuestDefs: buffer?, cameraQuestDefs: buffer?,
	questConfig: buffer?, questGroups: buffer?, seasonTemplate: buffer?,
	creatureQuestDefs: buffer?, creatureQuestWaveDefs: buffer?, npcDefs: buffer?,
	prereqEdges: { [string]: { string } }?,
}
export type QuestAndSpiritCatalog = {
	questsById: { [string]: QuestDef }, orderedQuestIds: { string }, groupRules: { [string]: string },
	seasonEntriesCount: number, creatureQuestCount: number, creatureWaveCount: number,
	spiritsByName: { [string]: SpiritDef }, orderedSpiritNames: { string },
	dailyCount: number, worldCount: number, cameraCount: number, configCount: number, groupCount: number,
	npcTotalCount: number, spiritCount: number, relationshipMenuCount: number, totalSpiritNodes: number,
	catalogDigestFnv1a: number,
}
export type PlayerProgressionState = {
	catalog: QuestAndSpiritCatalog, wallet: WalletState, questStatus: { [string]: number },
	progressMilli: { [string]: number }, completionCount: { [string]: number },
	unlockedSpiritNodes: { [string]: boolean }, unlockedSpiritNodeCount: number,
	wingLevel: number, nextWingThreshold: number, constellationCurveBits: number,
	mem: LinearMemory, s5TableAddr: number,
	s9Globals: SkySlice09.Slice09GlobalsLayout, s17Rodata: SkyMultiLibc.RodataLayout,
}

local QuestSpirit = { STATUS_LOCKED = 0, STATUS_AVAILABLE = 1, STATUS_ACTIVE = 2, STATUS_COMPLETED = 3, STATUS_REWARD_CLAIMED = 4 }
local FNV_OFFSET, FNV_PRIME = 0x811C9DC5, 0x01000193

local function fnvByte(h: number, b: number): number
	local x = bit32.bxor(h, bit32.band(b, 0xFF))
	return bit32.band(bit32.band(x, 0xFFFF) * FNV_PRIME + bit32.lshift(bit32.band(bit32.rshift(x, 16) * FNV_PRIME, 0xFFFF), 16), 0xFFFFFFFF)
end
local function fnvStr(h: number, s: string): number
	for i = 1, #s do h = fnvByte(h, string.byte(s, i)) end
	return fnvByte(h, 0xFF)
end
local function fnvU32(h: number, v: number): number
	local u = bit32.band(v, 0xFFFFFFFF)
	return fnvByte(fnvByte(fnvByte(fnvByte(h, u), bit32.rshift(u, 8)), bit32.rshift(u, 16)), bit32.rshift(u, 24))
end
local function strOr(v: any): string return if type(v) == "string" then v else "" end
local function intOr(v: any): number return if type(v) == "number" and v == v then math.floor(v) else 0 end
local function parseJsonArr(buf: buffer?, label: string): { any }
	if buf == nil or buffer.len(buf) == 0 then return {} end
	local doc = JsonParser.parseBuffer(buf)
	if type(doc) ~= "table" then error("FAIL_CLOSED_QUEST_JSON_NOT_ARRAY: " .. label) end
	return doc :: { any }
end
local function validatePrereqDag(edges: { [string]: { string } })
	local nodes: { string } = {}
	for k in pairs(edges) do table.insert(nodes, k) end
	table.sort(nodes)
	local color: { [string]: number } = {}
	local function dfs(u: string)
		color[u] = 1
		local deps = edges[u]
		if deps ~= nil then
			for i = 1, #deps do
				local v = deps[i]
				local cv = color[v] or 0
				if cv == 1 then error("FAIL_CLOSED_QUEST_DAG_CYCLE: " .. u .. "->" .. v)
				elseif cv == 0 then dfs(v) end
			end
		end
		color[u] = 2
	end
	for i = 1, #nodes do if (color[nodes[i]] or 0) == 0 then dfs(nodes[i]) end end
end

type CfgRec = { group: string, autoFirst: boolean, autoSub: boolean }
local function makeQuest(qid: string, kind: string, cfg: CfgRec?, targetMilli: number, onceLife: boolean, lvl: string, npc: string, rc1: string, ra1: number, rc2: string, ra2: number, subj: { [string]: boolean }?): QuestDef
	return {
		id = qid, kind = kind, group = if cfg ~= nil then cfg.group else "", targetMilli = targetMilli,
		onceLifetime = onceLife, autoCollectFirst = cfg ~= nil and cfg.autoFirst,
		autoCollectSubsequent = cfg ~= nil and cfg.autoSub, levelName = lvl, npc = npc,
		rewardCurrency1 = rc1, rewardAmount1 = ra1, rewardCurrency2 = rc2, rewardAmount2 = ra2, subjectMeshes = subj,
	}
end

function QuestSpirit.parseQuestAndSpiritCatalog(bundles: QuestBundleBuffers): (boolean, QuestAndSpiritCatalog?, string?)
	if bundles.dailyQuestDefs == nil and bundles.worldQuestDefs == nil and bundles.npcDefs == nil then
		return false, nil, "FAIL_CLOSED_EMPTY_QUEST_SPIRIT_VFS"
	end
	local dailyArr, worldArr = parseJsonArr(bundles.dailyQuestDefs, "Daily"), parseJsonArr(bundles.worldQuestDefs, "World")
	local camArr, cfgArr = parseJsonArr(bundles.cameraQuestDefs, "Camera"), parseJsonArr(bundles.questConfig, "Config")
	local grpArr, seaArr = parseJsonArr(bundles.questGroups, "Groups"), parseJsonArr(bundles.seasonTemplate, "Season")
	local creArr, wavArr = parseJsonArr(bundles.creatureQuestDefs, "Creature"), parseJsonArr(bundles.creatureQuestWaveDefs, "Waves")
	local npcArr = parseJsonArr(bundles.npcDefs, "Npc")
	local groupRules: { [string]: string } = {}
	for i = 1, #grpArr do local g = grpArr[i] :: { [string]: any }; local gid = strOr(g["group_id"]); if gid ~= "" then groupRules[gid] = strOr(g["exclusion_rule"]) end end
	local cfgById: { [string]: CfgRec } = {}
	for i = 1, #cfgArr do
		local c = cfgArr[i] :: { [string]: any }; local cid = strOr(c["id"])
		if cid ~= "" then cfgById[cid] = { group = strOr(c["group"]), autoFirst = c["auto_collect_first"] == true, autoSub = c["auto_collect_subsequent"] == true } end
	end
	local questsById: { [string]: QuestDef } = {}
	for i = 1, #dailyArr do
		local d = dailyArr[i] :: { [string]: any }; local qid = strOr(d["id"])
		if qid ~= "" then
			local delta = if type(d["stat_delta"]) == "number" then d["stat_delta"] :: number else 1
			questsById[qid] = makeQuest(qid, "daily", cfgById[qid], math.max(1, math.floor(delta * 1000 + 0.5)), false, strOr(d["landmark"]), strOr(d["npc"]), "candles", 1, "", 0, nil)
		end
	end
	for i = 1, #worldArr do
		local w = worldArr[i] :: { [string]: any }; local qid = strOr(w["id"])
		if qid ~= "" then questsById[qid] = makeQuest(qid, "world", cfgById[qid], 1000, w["once_lifetime"] == true, strOr(w["level_name"]), "", strOr(w["reward_currency_type_1"]), intOr(w["reward_amount_1"]), strOr(w["reward_currency_type_2"]), intOr(w["reward_amount_2"]), nil) end
	end
	for i = 1, #camArr do
		local cm = camArr[i] :: { [string]: any }; local qid = strOr(cm["quest_id"])
		if qid ~= "" then
			local subj: { [string]: boolean } = {}
			local rawSubj = cm["subject_mesh_names"]
			if type(rawSubj) == "table" then for j = 1, #(rawSubj :: { any }) do local nm = (rawSubj :: { any })[j]; if type(nm) == "string" then subj[nm] = true end end end
			if questsById[qid] ~= nil then questsById[qid].subjectMeshes = subj
			else questsById[qid] = makeQuest(qid, "camera", cfgById[qid], 1000, false, "", "", "candles", 1, "", 0, subj) end
		end
	end
	for cid, cfg in pairs(cfgById) do if questsById[cid] == nil then questsById[cid] = makeQuest(cid, "world", cfg, 1000, false, "", "", "candles", 1, "", 0, nil) end end
	local orderedQuestIds: { string } = {}
	for qid in pairs(questsById) do table.insert(orderedQuestIds, qid) end
	table.sort(orderedQuestIds)
	local spiritsByName: { [string]: SpiritDef }, orderedSpiritNames: { string }, relMenuCount, dagEdges: { [string]: { string } } = {}, {}, 0, {}
	for i = 1, #npcArr do
		local n = npcArr[i] :: { [string]: any }
		if n["hasRelationshipMenu"] == true then relMenuCount += 1 end
		if n["spirit"] == true then
			local nm = strOr(n["name"])
			if nm ~= "" and spiritsByName[nm] == nil then
				spiritsByName[nm] = { name = nm, hasRelationshipMenu = n["hasRelationshipMenu"] == true, capeLevel = intOr(n["capeLevel"]) }
				table.insert(orderedSpiritNames, nm)
				dagEdges[nm .. ":tier1"] = { nm .. ":tier0" }; dagEdges[nm .. ":tier2"] = { nm .. ":tier1" }
			end
		end
	end
	table.sort(orderedSpiritNames)
	if bundles.prereqEdges ~= nil then for k, v in pairs(bundles.prereqEdges) do dagEdges[k] = v end end
	validatePrereqDag(dagEdges)

	local h = fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(FNV_OFFSET, #dailyArr), #worldArr), #camArr), #cfgArr), #grpArr), #seaArr), #orderedSpiritNames)
	for i = 1, #orderedQuestIds do
		local q = questsById[orderedQuestIds[i]]
		h = fnvU32(fnvStr(fnvStr(h, q.id), q.group), q.targetMilli)
	end
	for i = 1, #orderedSpiritNames do h = fnvStr(h, orderedSpiritNames[i]) end

	return true, {
		questsById = questsById, orderedQuestIds = orderedQuestIds, groupRules = groupRules,
		seasonEntriesCount = #seaArr, creatureQuestCount = #creArr, creatureWaveCount = #wavArr,
		spiritsByName = spiritsByName, orderedSpiritNames = orderedSpiritNames,
		dailyCount = #dailyArr, worldCount = #worldArr, cameraCount = #camArr, configCount = #cfgArr,
		groupCount = #grpArr, npcTotalCount = #npcArr, spiritCount = #orderedSpiritNames,
		relationshipMenuCount = relMenuCount, totalSpiritNodes = #orderedSpiritNames * 3, catalogDigestFnv1a = h,
	}, nil
end

local function refreshFrozenSliceMetrics(state: PlayerProgressionState)
	local buf, playerPtr = state.mem.buf, 0x0200
	buffer.writeu8(buf, playerPtr + 0x16DAA, 0)
	buffer.writeu16(buf, playerPtr + 0x16DA4, state.wallet.winged_light)
	buffer.writeu16(buf, playerPtr + 0x16DA6, 0)
	buffer.writeu16(buf, playerPtr + 0x16DA8, 0)
	local wLvl = SkyWingedLight.getPlayerWingLevel_01188440(state.mem, state.s5TableAddr, playerPtr)
	state.wingLevel = wLvl
	state.nextWingThreshold = SkyWingedLight.getWingedLightRequiredForLevel_01188EF4(state.mem, state.s5TableAddr, wLvl + 1)

	local menuPtr, clockCtxPtr, timeSrcPtr = 0x17200, 0x17400, 0x17600
	local dLo, dHi = Float754.f64ToBits(state.unlockedSpiritNodeCount / math.max(1, state.catalog.totalSpiritNodes))
	Memory.writeu64(buf, clockCtxPtr + 0x1B0, timeSrcPtr, 0)
	Memory.writeu64(buf, timeSrcPtr + 0xD8, dLo, dHi)
	buffer.writeu32(buf, menuPtr + 0x54, 1); buffer.writeu32(buf, menuPtr + 0x104, 0)
	buffer.writeu32(buf, menuPtr + 0x108, 0); buffer.writeu32(buf, menuPtr + 0x138, 0x3F800000)
	state.constellationCurveBits = SkySlice09.evalConstellationMenuCurve_025CFB84(state.mem, state.s9Globals, menuPtr, clockCtxPtr, 1)
end

function QuestSpirit.createPlayerState(catalog: QuestAndSpiritCatalog): PlayerProgressionState
	local mem = Memory.createLinear(0x1C000, 0x1B000, 0x1C000)
	SkyWingedLight.mountRodataThresholds(mem, 0x0040)
	local questStatus: { [string]: number } = {}
	for i = 1, #catalog.orderedQuestIds do questStatus[catalog.orderedQuestIds[i]] = QuestSpirit.STATUS_AVAILABLE end
	local state: PlayerProgressionState = {
		catalog = catalog,
		wallet = { regular_candles = 0, season_candles = 0, hearts = 0, ascended_candles = 0, winged_light = 0 },
		questStatus = questStatus, progressMilli = {}, completionCount = {},
		unlockedSpiritNodes = {}, unlockedSpiritNodeCount = 0, wingLevel = 0, nextWingThreshold = 1,
		constellationCurveBits = 0, mem = mem, s5TableAddr = 0x0040,
		s9Globals = SkySlice09.mountInitialGlobals(mem, 0x0100),
		s17Rodata = SkyMultiLibc.mountRodata(mem, 0x17800),
	}
	refreshFrozenSliceMetrics(state)
	return state
end

local function creditCurrency(w: WalletState, cType: string, amt: number)
	if amt <= 0 then return end
	if cType == "candles" or cType == "wax" or cType == "regular_candles" then w.regular_candles += amt
	elseif cType == "season_candle" or cType == "season_candles" then w.season_candles += amt
	elseif cType == "prestige_wax" or cType == "ascended_candles" then w.ascended_candles += amt
	elseif cType == "hearts" then w.hearts += amt
	elseif cType == "winged_light" then w.winged_light += amt end
end

function QuestSpirit.claimQuestReward(state: PlayerProgressionState, questId: string): (boolean, string)
	local def = state.catalog.questsById[questId]
	if def == nil then return false, "ERR_UNKNOWN_QUEST" end
	local st = state.questStatus[questId] or 0
	if st == QuestSpirit.STATUS_REWARD_CLAIMED then return false, "ERR_ALREADY_CLAIMED" end
	if st ~= QuestSpirit.STATUS_COMPLETED then return false, "ERR_NOT_COMPLETED" end
	creditCurrency(state.wallet, def.rewardCurrency1, def.rewardAmount1)
	creditCurrency(state.wallet, def.rewardCurrency2, def.rewardAmount2)
	state.questStatus[questId] = QuestSpirit.STATUS_REWARD_CLAIMED
	refreshFrozenSliceMetrics(state)
	return true, "OK"
end

function QuestSpirit.activateQuest(state: PlayerProgressionState, questId: string): (boolean, string)
	local def = state.catalog.questsById[questId]
	if def == nil then return false, "ERR_UNKNOWN_QUEST" end
	if def.onceLifetime and (state.completionCount[questId] or 0) > 0 then return false, "ERR_ONCE_LIFETIME_COMPLETED" end
	if state.questStatus[questId] == QuestSpirit.STATUS_ACTIVE then return false, "ERR_ALREADY_ACTIVE" end
	if def.group ~= "" and state.catalog.groupRules[def.group] == "only_one_active" then
		for i = 1, #state.catalog.orderedQuestIds do
			local otherId = state.catalog.orderedQuestIds[i]
			if otherId ~= questId and state.questStatus[otherId] == QuestSpirit.STATUS_ACTIVE then
				local od = state.catalog.questsById[otherId]
				if od ~= nil and od.group == def.group then return false, "ERR_GROUP_ONLY_ONE_ACTIVE:" .. otherId end
			end
		end
	end
	state.questStatus[questId] = QuestSpirit.STATUS_ACTIVE
	state.progressMilli[questId] = 0
	return true, "OK"
end

function QuestSpirit.advanceQuestProgress(state: PlayerProgressionState, questId: string, deltaMilli: number): (boolean, string)
	local def = state.catalog.questsById[questId]
	if def == nil then return false, "ERR_UNKNOWN_QUEST" end
	if state.questStatus[questId] ~= QuestSpirit.STATUS_ACTIVE then return false, "ERR_QUEST_NOT_ACTIVE" end
	local step = math.floor(deltaMilli)
	if step <= 0 then return false, "ERR_INVALID_DELTA" end
	local nextVal = (state.progressMilli[questId] or 0) + step
	if nextVal >= def.targetMilli then
		state.progressMilli[questId] = def.targetMilli
		state.questStatus[questId] = QuestSpirit.STATUS_COMPLETED
		local cnt = (state.completionCount[questId] or 0) + 1
		state.completionCount[questId] = cnt
		if (cnt == 1 and def.autoCollectFirst) or (cnt >= 2 and def.autoCollectSubsequent) then
			QuestSpirit.claimQuestReward(state, questId); return true, "AUTO_CLAIMED"
		end
		return true, "COMPLETED"
	end
	state.progressMilli[questId] = nextVal
	return true, "IN_PROGRESS"
end

function QuestSpirit.recordCameraSubjectMatch(state: PlayerProgressionState, meshName: string): { string }
	local matched: { string } = {}
	for i = 1, #state.catalog.orderedQuestIds do
		local qid = state.catalog.orderedQuestIds[i]
		if state.questStatus[qid] == QuestSpirit.STATUS_ACTIVE then
			local def = state.catalog.questsById[qid]
			if def ~= nil and def.subjectMeshes ~= nil and def.subjectMeshes[meshName] == true then
				QuestSpirit.advanceQuestProgress(state, qid, def.targetMilli); table.insert(matched, qid)
			end
		end
	end
	return matched
end

function QuestSpirit.unlockSpiritNode(state: PlayerProgressionState, spiritName: string, tier: number): (boolean, string)
	if state.catalog.spiritsByName[spiritName] == nil then return false, "ERR_UNKNOWN_SPIRIT" end
	if tier < 0 or tier > 2 or math.floor(tier) ~= tier then return false, "ERR_INVALID_TIER" end
	if tier > 0 and state.unlockedSpiritNodes[spiritName .. ":tier" .. tostring(tier - 1)] ~= true then return false, "ERR_PREREQ_NODE_LOCKED" end
	local key = spiritName .. ":tier" .. tostring(tier)
	if state.unlockedSpiritNodes[key] == true then return false, "ERR_NODE_ALREADY_UNLOCKED" end
	state.unlockedSpiritNodes[key] = true; state.unlockedSpiritNodeCount += 1
	if tier == 2 then state.wallet.winged_light += 1 end
	refreshFrozenSliceMetrics(state)
	return true, "OK"
end

function QuestSpirit.checkShopQuestGate(state: PlayerProgressionState, questId: string, levelName: string): number
	local buf = state.mem.buf
	local worldCtx, subPtr, mgrPtr, questObj, levelStr, heapStr = 0x17C00, 0x18600, 0x19000, 0x19800, 0x19900, 0x19A00
	Memory.writeu64(buf, worldCtx + 0x1D8, subPtr, 0); Memory.writeu64(buf, subPtr + 0x760, mgrPtr, 0)
	buffer.writeu32(buf, mgrPtr + 0x184, 1); buffer.writeu32(buf, questObj + 0x50, 0x51525354)
	local entryPtr = mgrPtr + 0x188
	buffer.writeu32(buf, entryPtr + 0x18, 0x51525354)
	local qLen = #questId
	if qLen <= 22 then
		buffer.writeu8(buf, entryPtr, qLen * 2)
		for i = 1, qLen do buffer.writeu8(buf, entryPtr + i, string.byte(questId, i)) end
		buffer.writeu8(buf, entryPtr + qLen + 1, 0)
	else
		buffer.writeu8(buf, entryPtr, 1); Memory.writeu64(buf, entryPtr + 8, qLen, 0); Memory.writeu64(buf, entryPtr + 16, heapStr, 0)
		for i = 1, qLen do buffer.writeu8(buf, heapStr + i - 1, string.byte(questId, i)) end
		buffer.writeu8(buf, heapStr + qLen, 0)
	end
	Memory.writeu64(buf, worldCtx + 0x960, levelStr, 0)
	for i = 1, #levelName do buffer.writeu8(buf, levelStr + i - 1, string.byte(levelName, i)) end
	buffer.writeu8(buf, levelStr + #levelName, 0)
	return SkyMultiLibc.checkShopQuestLocationGate_0203ABAC(state.mem, state.s17Rodata, questObj, worldCtx)
end

function QuestSpirit.computeProgressionDigestFnv1a(state: PlayerProgressionState): number
	local w = state.wallet
	local h = fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(FNV_OFFSET, state.catalog.catalogDigestFnv1a), w.regular_candles), w.season_candles), w.hearts), w.ascended_candles), w.winged_light), state.wingLevel), state.nextWingThreshold), state.constellationCurveBits)
	for i = 1, #state.catalog.orderedQuestIds do
		local qid = state.catalog.orderedQuestIds[i]
		local st = state.questStatus[qid] or 0
		if st ~= QuestSpirit.STATUS_AVAILABLE or (state.completionCount[qid] or 0) > 0 then
			h = fnvU32(fnvU32(fnvU32(fnvStr(h, qid), st), state.progressMilli[qid] or 0), state.completionCount[qid] or 0)
		end
	end
	local nodeKeys: { string } = {}
	for k, v in pairs(state.unlockedSpiritNodes) do if v then table.insert(nodeKeys, k) end end
	table.sort(nodeKeys)
	for i = 1, #nodeKeys do h = fnvStr(h, nodeKeys[i]) end
	return h
end

return QuestSpirit
