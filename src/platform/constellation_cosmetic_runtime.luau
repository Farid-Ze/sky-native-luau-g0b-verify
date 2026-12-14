--!strict
--!native
--!optimize 2
--[[
	src/platform/constellation_cosmetic_runtime.luau | Classification: [TERBATAS_PLATFORM_BRIDGE]
	Pure-Luau Constellation & Cosmetic/Wardrobe Unlock Runtime over unmodified Sky 0.35.2 JSON assets
	(`Constellations.json` 449, `OutfitDefs.json` 1,649, `CollectibleDefs.json` 240,
	`DyeColorDefs.json` 73, `NpcDefs.json` 493 spirits).
	`0` Roblox globals, `0` HttpService, `0` loadstring, `0` math.lerp/host trig, `0` dummies.
	Integrates frozen pure [EKSAK 1:1] SLICE_05, SLICE_09, and SLICE_17.
]]
local JsonParser = require("./json_rfc8259_parser")
local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local SkyWingedLight = require("../core/sky_winged_light_progression")
local SkySlice09 = require("../core/sky_audio_vca_and_constellation")
local SkyMultiLibc = require("../core/sky_multi_libc_pure_quest_and_platform")

type LinearMemory = Memory.LinearMemory
export type WalletState = { regular_candles: number, season_candles: number, hearts: number, ascended_candles: number, winged_light: number }
export type ConstellationNode = {
	constellation: string, seq: number, unlockid: number, dependency: number,
	itemName: string, itemType: string, season: string, x: number, y: number, costCurrency: string, costAmount: number,
}
export type OutfitDef = {
	name: string, slotType: string, mesh: string, inCloset: boolean, isDefault: boolean, isOnesie: boolean,
	dyeablePrimary: boolean, dyeableSecondary: boolean, firstRegionCost: number, secondRegionCost: number, upgradeBase: string,
}
export type CollectibleDef = { name: string, colType: string, isDefault: boolean, emoteCategory: string, maxLevel: number }
export type DyeColorDef = { id: number, name: string, h: number, s: number, v: number, primaryDye: string, secondaryDye: string }
export type ConstellationBundleBuffers = {
	constellations: buffer?, outfitDefs: buffer?, collectibleDefs: buffer?, dyeColorDefs: buffer?, npcDefs: buffer?,
	prereqEdges: { [string]: { string } }?,
}
export type ConstellationWardrobeCatalog = {
	nodesByUnlockId: { [number]: ConstellationNode }, constellationNodes: { [string]: { ConstellationNode } },
	orderedConstellations: { string }, outfitsByName: { [string]: OutfitDef }, orderedOutfitNames: { string },
	collectiblesByName: { [string]: CollectibleDef }, orderedCollectibleNames: { string },
	dyesById: { [number]: DyeColorDef }, orderedDyeIds: { number },
	constellationNodeCount: number, spacerDummyNodeCount: number, outfitCount: number, collectibleCount: number,
	dyeCount: number, npcTotalCount: number, spiritCount: number, relationshipMenuCount: number, catalogDigestFnv1a: number,
}
export type WardrobePlayerState = {
	catalog: ConstellationWardrobeCatalog, wallet: WalletState,
	unlockedNodes: { [number]: boolean }, unlockedNodeCount: number,
	unlockedOutfits: { [string]: boolean }, unlockedOutfitCount: number,
	unlockedCollectibles: { [string]: boolean }, unlockedCollectibleCount: number,
	equippedOutfits: { [string]: string }, equippedDyes: { [string]: { primary: number?, secondary: number? } },
	equippedVoice: string, equippedAttitude: string, equippedEmote: string, selectedConstellation: string,
	wingLevel: number, nextWingThreshold: number, constellationCurveBits: number,
	mem: LinearMemory, s5TableAddr: number, s9Globals: SkySlice09.Slice09GlobalsLayout, s17Rodata: SkyMultiLibc.RodataLayout,
}

local ConstellationRuntime = {}
local FNV_OFFSET, FNV_PRIME = 0x811C9DC5, 0x01000193
local ORDERED_SLOTS = { "body", "face", "feet", "hair", "hat", "horn", "mask", "neck", "prop", "wing" }
local VALID_SLOTS: { [string]: boolean } = { body = true, face = true, feet = true, hair = true, hat = true, horn = true, mask = true, neck = true, prop = true, wing = true }

local function fnvByte(h: number, b: number): number
	local x = bit32.bxor(h, bit32.band(b, 0xFF))
	return bit32.band(bit32.band(x, 0xFFFF) * FNV_PRIME + bit32.lshift(bit32.band(bit32.rshift(x, 16) * FNV_PRIME, 0xFFFF), 16), 0xFFFFFFFF)
end
local function fnvU32(h: number, v: number): number
	local u = bit32.band(v, 0xFFFFFFFF)
	return fnvByte(fnvByte(fnvByte(fnvByte(h, u), bit32.rshift(u, 8)), bit32.rshift(u, 16)), bit32.rshift(u, 24))
end
local function fnvStr(h: number, s: string): number
	for i = 1, #s do h = fnvByte(h, string.byte(s, i)) end
	return fnvByte(h, 0xFF)
end
local function strOr(v: any): string return if type(v) == "string" then v else "" end
local function intOr(v: any): number
	return if type(v) == "number" and v == v and v ~= math.huge and v ~= -math.huge then (if v >= 0 then math.floor(v) else math.ceil(v)) else 0
end
local function parseJsonArr(buf: buffer?, label: string): { any }
	if buf == nil or buffer.len(buf) == 0 then return {} end
	local v = JsonParser.parseBuffer(buf)
	if type(v) ~= "table" then error("FAIL_CLOSED_CONSTELLATION_JSON_NOT_ARRAY: " .. label) end
	return v :: { any }
end
local function nodeDefaultCost(itemType: string): (string, number)
	if itemType == "dummy" or itemType == "" then return "regular_candles", 0 end
	if itemType == "orbit" then return "ascended_candles", 2 end
	if itemType == "finale" then return "hearts", 5 end
	return "regular_candles", 3
end
local function verifyPrereqDag(edges: { [string]: { string } })
	local nodes: { string }, st: { [string]: number } = {}, {}
	for k in pairs(edges) do table.insert(nodes, k) end
	table.sort(nodes)
	local function dfs(u: string)
		st[u] = 1
		local deps = edges[u]
		if deps ~= nil then for i = 1, #deps do local v = deps[i]; local c = st[v] or 0; if c == 1 then error("FAIL_CLOSED_CONSTELLATION_DAG_CYCLE: " .. u .. "->" .. v) elseif c == 0 then dfs(v) end end end
		st[u] = 2
	end
	for i = 1, #nodes do if (st[nodes[i]] or 0) == 0 then dfs(nodes[i]) end end
end
local function verifyOutfitUpgradeDag(outfitsByName: { [string]: OutfitDef }, ordered: { string })
	local st: { [string]: number } = {}
	local function dfs(nm: string)
		local c = st[nm]; if c == 1 then error("FAIL_CLOSED_OUTFIT_DAG_CYCLE: " .. nm) elseif c == 2 then return end
		st[nm] = 1; local d = outfitsByName[nm]; if d ~= nil and d.upgradeBase ~= "" and outfitsByName[d.upgradeBase] ~= nil then dfs(d.upgradeBase) end; st[nm] = 2
	end
	for i = 1, #ordered do if st[ordered[i]] == nil then dfs(ordered[i]) end end
end

function ConstellationRuntime.parseCatalog(b: ConstellationBundleBuffers): (boolean, ConstellationWardrobeCatalog?, string?)
	if b.constellations == nil and b.outfitDefs == nil and b.collectibleDefs == nil and b.dyeColorDefs == nil then
		return false, nil, "FAIL_CLOSED_EMPTY_CONSTELLATION_VFS"
	end
	local nodesByUnlockId: { [number]: ConstellationNode }, constellationNodes: { [string]: { ConstellationNode } } = {}, {}
	local orderedConstellations: { string }, nodeCount, spacerDummyCount = {}, 0, 0
	for _, raw in ipairs(parseJsonArr(b.constellations, "Constellations")) do
		local m = raw :: { [string]: any }; local cname, uid = strOr(m["name"]), intOr(m["unlockid"])
		if cname ~= "" and uid ~= 0 then
			local itype = strOr(m["item_type"]); if itype == "dummy" then spacerDummyCount += 1 end
			local cur, amt = nodeDefaultCost(itype)
			local rec: ConstellationNode = {
				constellation = cname, seq = intOr(m["seq"]), unlockid = uid, dependency = intOr(m["dependency"]),
				itemName = strOr(m["item_name"]), itemType = itype, season = strOr(m["season"]),
				x = intOr(m["x"]), y = intOr(m["y"]), costCurrency = cur, costAmount = amt,
			}
			nodesByUnlockId[uid] = rec
			local list = constellationNodes[cname]
			if list == nil then list = {}; constellationNodes[cname] = list; table.insert(orderedConstellations, cname) end
			table.insert(list, rec); nodeCount += 1
		end
	end
	table.sort(orderedConstellations)
	local dagEdges: { [string]: { string } } = {}
	for _, cname in ipairs(orderedConstellations) do
		local list = constellationNodes[cname]
		table.sort(list, function(a: ConstellationNode, c: ConstellationNode): boolean
			return if a.seq ~= c.seq then a.seq < c.seq else a.unlockid < c.unlockid
		end)
		for i = 1, #list do
			local nd = list[i]; local dep = nodesByUnlockId[nd.dependency]
			if nd.dependency == nd.unlockid then error(string.format("FAIL_CLOSED_CONSTELLATION_DAG_CYCLE: self=%d", nd.unlockid)) end
			if dep ~= nil and dep.seq < nd.seq then dagEdges[tostring(nd.unlockid)] = { tostring(nd.dependency) } end
		end
	end
	if b.prereqEdges ~= nil then for k, v in pairs(b.prereqEdges) do dagEdges[k] = v end end
	verifyPrereqDag(dagEdges)

	local outfitsByName: { [string]: OutfitDef }, orderedOutfitNames: { string } = {}, {}
	for _, raw in ipairs(parseJsonArr(b.outfitDefs, "OutfitDefs")) do
		local m = raw :: { [string]: any }; local nm = strOr(m["name"])
		if nm ~= "" then
			if outfitsByName[nm] == nil then table.insert(orderedOutfitNames, nm) end
			outfitsByName[nm] = {
				name = nm, slotType = strOr(m["type"]), mesh = strOr(m["mesh"]),
				inCloset = m["inCloset"] == true, isDefault = m["isDefault"] == true, isOnesie = m["isOnesie"] == true,
				dyeablePrimary = m["dyeable_primary"] == true, dyeableSecondary = m["dyeable_secondary"] == true,
				firstRegionCost = intOr(m["first_region_cost"]), secondRegionCost = intOr(m["second_region_cost"]),
				upgradeBase = strOr(m["upgrade_base"]),
			}
		end
	end
	table.sort(orderedOutfitNames); verifyOutfitUpgradeDag(outfitsByName, orderedOutfitNames)

	local collectiblesByName: { [string]: CollectibleDef }, orderedCollectibleNames: { string } = {}, {}
	for _, raw in ipairs(parseJsonArr(b.collectibleDefs, "CollectibleDefs")) do
		local m = raw :: { [string]: any }; local nm = strOr(m["name"])
		if nm ~= "" then
			if collectiblesByName[nm] == nil then table.insert(orderedCollectibleNames, nm) end
			collectiblesByName[nm] = { name = nm, colType = strOr(m["type"]), isDefault = m["default"] == true, emoteCategory = strOr(m["emote_category"]), maxLevel = intOr(m["max_level"]) }
		end
	end
	table.sort(orderedCollectibleNames)

	local dyesById: { [number]: DyeColorDef }, orderedDyeIds: { number } = {}, {}
	for _, raw in ipairs(parseJsonArr(b.dyeColorDefs, "DyeColorDefs")) do
		local m = raw :: { [string]: any }; local id, nm = intOr(m["id"]), strOr(m["name"])
		if nm ~= "" then
			local hsv = m["hsv"]; local hh, ss, vv = 0, 0, 0
			if type(hsv) == "table" then local a = hsv :: { any }; hh, ss, vv = intOr(a[1]), intOr(a[2]), intOr(a[3]) end
			if dyesById[id] == nil then table.insert(orderedDyeIds, id) end
			dyesById[id] = { id = id, name = nm, h = hh, s = ss, v = vv, primaryDye = strOr(m["primary_dye"]), secondaryDye = strOr(m["secondary_dye"]) }
		end
	end
	table.sort(orderedDyeIds)

	local npcTotal, spiritCount, relMenuCount = 0, 0, 0
	for _, raw in ipairs(parseJsonArr(b.npcDefs, "NpcDefs")) do
		local m = raw :: { [string]: any }
		if strOr(m["name"]) ~= "" then npcTotal += 1; if m["spirit"] == true then spiritCount += 1 end; if m["hasRelationshipMenu"] == true then relMenuCount += 1 end end
	end

	local dig = fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(FNV_OFFSET, nodeCount), #orderedOutfitNames), #orderedCollectibleNames), #orderedDyeIds), spiritCount), relMenuCount)
	for _, cname in ipairs(orderedConstellations) do
		dig = fnvStr(dig, cname)
		for _, nd in ipairs(constellationNodes[cname]) do dig = fnvStr(fnvU32(fnvU32(dig, nd.unlockid), nd.dependency), nd.itemName) end
	end
	for _, nm in ipairs(orderedOutfitNames) do local o = outfitsByName[nm]; dig = fnvStr(fnvStr(fnvStr(dig, nm), o.slotType), o.mesh) end
	for _, nm in ipairs(orderedCollectibleNames) do dig = fnvStr(fnvStr(dig, nm), collectiblesByName[nm].colType) end
	for _, id in ipairs(orderedDyeIds) do dig = fnvStr(fnvU32(dig, id), dyesById[id].name) end
	return true, {
		nodesByUnlockId = nodesByUnlockId, constellationNodes = constellationNodes, orderedConstellations = orderedConstellations,
		outfitsByName = outfitsByName, orderedOutfitNames = orderedOutfitNames, collectiblesByName = collectiblesByName,
		orderedCollectibleNames = orderedCollectibleNames, dyesById = dyesById, orderedDyeIds = orderedDyeIds,
		constellationNodeCount = nodeCount, spacerDummyNodeCount = spacerDummyCount, outfitCount = #orderedOutfitNames,
		collectibleCount = #orderedCollectibleNames, dyeCount = #orderedDyeIds, npcTotalCount = npcTotal,
		spiritCount = spiritCount, relationshipMenuCount = relMenuCount, catalogDigestFnv1a = dig,
	}, nil
end

local function refreshPureCoreMetrics(st: WardrobePlayerState)
	local buf, playerPtr = st.mem.buf, 0x0200
	buffer.writeu8(buf, playerPtr + 0x16DAA, 0); buffer.writeu16(buf, playerPtr + 0x16DA4, st.wallet.winged_light)
	buffer.writeu16(buf, playerPtr + 0x16DA6, 0); buffer.writeu16(buf, playerPtr + 0x16DA8, 0)
	local wLvl = SkyWingedLight.getPlayerWingLevel_01188440(st.mem, st.s5TableAddr, playerPtr)
	st.wingLevel = wLvl; st.nextWingThreshold = SkyWingedLight.getWingedLightRequiredForLevel_01188EF4(st.mem, st.s5TableAddr, wLvl + 1)
	local unlockedInSel, totalInSel = 0, 0
	local selList = st.catalog.constellationNodes[st.selectedConstellation]
	if selList ~= nil then
		totalInSel = #selList; for i = 1, totalInSel do if st.unlockedNodes[selList[i].unlockid] then unlockedInSel += 1 end end
	end
	local menuPtr, clockCtxPtr, timeSrcPtr = 0x17200, 0x17400, 0x17600
	local dLo, dHi = Float754.f64ToBits(if totalInSel > 0 then unlockedInSel / totalInSel else 0.0)
	Memory.writeu64(buf, clockCtxPtr + 0x1B0, timeSrcPtr, 0); Memory.writeu64(buf, timeSrcPtr + 0xD8, dLo, dHi)
	buffer.writeu32(buf, menuPtr + 0x54, 1); buffer.writeu32(buf, menuPtr + 0x104, 0)
	buffer.writeu32(buf, menuPtr + 0x108, 0); buffer.writeu32(buf, menuPtr + 0x138, 0x3F800000)
	st.constellationCurveBits = SkySlice09.evalConstellationMenuCurve_025CFB84(st.mem, st.s9Globals, menuPtr, clockCtxPtr, 1)
end

function ConstellationRuntime.createPlayerState(catalog: ConstellationWardrobeCatalog, walletOpt: WalletState?): WardrobePlayerState
	local mem = Memory.createLinear(0x1C000, 0x1B000, 0x1C000)
	SkyWingedLight.mountRodataThresholds(mem, 0x0040)
	local w: WalletState = if walletOpt ~= nil then {
		regular_candles = walletOpt.regular_candles, season_candles = walletOpt.season_candles,
		hearts = walletOpt.hearts, ascended_candles = walletOpt.ascended_candles, winged_light = walletOpt.winged_light,
	} else { regular_candles = 0, season_candles = 0, hearts = 0, ascended_candles = 0, winged_light = 0 }
	local unlockedOutfits: { [string]: boolean }, equippedOutfits: { [string]: string }, uoCnt = {}, {}, 0
	for _, nm in ipairs(catalog.orderedOutfitNames) do
		local o = catalog.outfitsByName[nm]
		if o.isDefault then unlockedOutfits[nm] = true; uoCnt += 1; if VALID_SLOTS[o.slotType] and equippedOutfits[o.slotType] == nil then equippedOutfits[o.slotType] = nm end end
	end
	local unlockedCol: { [string]: boolean }, ucCnt, voice, att, emote = {}, 0, "", "", ""
	for _, nm in ipairs(catalog.orderedCollectibleNames) do
		local c = catalog.collectiblesByName[nm]
		if c.isDefault then
			unlockedCol[nm] = true; ucCnt += 1
			if c.colType == "voice" and voice == "" then voice = nm elseif c.colType == "attitude" and att == "" then att = nm elseif c.colType == "emote" and emote == "" then emote = nm end
		end
	end
	local st: WardrobePlayerState = {
		catalog = catalog, wallet = w, unlockedNodes = {}, unlockedNodeCount = 0,
		unlockedOutfits = unlockedOutfits, unlockedOutfitCount = uoCnt, unlockedCollectibles = unlockedCol, unlockedCollectibleCount = ucCnt,
		equippedOutfits = equippedOutfits, equippedDyes = {}, equippedVoice = voice, equippedAttitude = att, equippedEmote = emote,
		selectedConstellation = if catalog.constellationNodes["name_dawn"] ~= nil then "name_dawn" else (catalog.orderedConstellations[1] or ""),
		wingLevel = 0, nextWingThreshold = 1, constellationCurveBits = 0,
		mem = mem, s5TableAddr = 0x0040, s9Globals = SkySlice09.mountInitialGlobals(mem, 0x0100), s17Rodata = SkyMultiLibc.mountRodata(mem, 0x17800),
	}
	refreshPureCoreMetrics(st); return st
end

local function deductCurrencyAtomic(w: WalletState, cur: string, amt: number): boolean
	if amt < 0 or math.floor(amt) ~= amt then return false end
	if amt == 0 then return true end
	if cur == "regular_candles" then if w.regular_candles < amt then return false end; w.regular_candles -= amt; return true
	elseif cur == "hearts" then if w.hearts < amt then return false end; w.hearts -= amt; return true
	elseif cur == "ascended_candles" then if w.ascended_candles < amt then return false end; w.ascended_candles -= amt; return true
	elseif cur == "season_candles" then if w.season_candles < amt then return false end; w.season_candles -= amt; return true end
	return false
end

function ConstellationRuntime.selectConstellation(st: WardrobePlayerState, cname: string): (boolean, string)
	if st.catalog.constellationNodes[cname] == nil then return false, "ERR_UNKNOWN_CONSTELLATION" end
	st.selectedConstellation = cname; refreshPureCoreMetrics(st); return true, "OK"
end
function ConstellationRuntime.unlockStarNode(st: WardrobePlayerState, unlockid: number): (boolean, string)
	local node = st.catalog.nodesByUnlockId[unlockid]
	if node == nil then return false, "ERR_UNKNOWN_STAR_NODE" end
	if st.unlockedNodes[unlockid] then return false, "ERR_ALREADY_UNLOCKED" end
	local depNode = if node.dependency ~= 0 then st.catalog.nodesByUnlockId[node.dependency] else nil
	if depNode ~= nil and depNode.seq < node.seq and not st.unlockedNodes[node.dependency] then return false, "ERR_PREREQ_LOCKED" end
	if not deductCurrencyAtomic(st.wallet, node.costCurrency, node.costAmount) then return false, "ERR_INSUFFICIENT_CURRENCY" end
	st.unlockedNodes[unlockid] = true; st.unlockedNodeCount += 1; if node.itemType == "orbit" then st.wallet.winged_light += 1 end
	if st.catalog.collectiblesByName[node.itemName] ~= nil and not st.unlockedCollectibles[node.itemName] then st.unlockedCollectibles[node.itemName] = true; st.unlockedCollectibleCount += 1 end
	if st.catalog.outfitsByName[node.itemName] ~= nil and not st.unlockedOutfits[node.itemName] then st.unlockedOutfits[node.itemName] = true; st.unlockedOutfitCount += 1 end
	st.selectedConstellation = node.constellation; refreshPureCoreMetrics(st); return true, "OK"
end
function ConstellationRuntime.unlockOutfit(st: WardrobePlayerState, outfitName: string, costCandles: number): (boolean, string)
	local def = st.catalog.outfitsByName[outfitName]
	if def == nil then return false, "ERR_UNKNOWN_OUTFIT" end
	if st.unlockedOutfits[outfitName] then return false, "ERR_ALREADY_UNLOCKED" end
	if def.upgradeBase ~= "" and not st.unlockedOutfits[def.upgradeBase] then return false, "ERR_PREREQ_LOCKED" end
	if not deductCurrencyAtomic(st.wallet, "regular_candles", costCandles) then return false, "ERR_INSUFFICIENT_CURRENCY" end
	st.unlockedOutfits[outfitName] = true; st.unlockedOutfitCount += 1; return true, "OK"
end
function ConstellationRuntime.equipOutfit(st: WardrobePlayerState, outfitName: string): (boolean, string)
	local def = st.catalog.outfitsByName[outfitName]
	if def == nil then return false, "ERR_UNKNOWN_OUTFIT" end
	if not VALID_SLOTS[def.slotType] then return false, "ERR_INVALID_SLOT" end
	if not st.unlockedOutfits[outfitName] then return false, "ERR_OUTFIT_LOCKED" end
	st.equippedOutfits[def.slotType] = outfitName; if def.isOnesie then st.equippedOutfits["feet"] = "" end; return true, "OK"
end
function ConstellationRuntime.applyDye(st: WardrobePlayerState, outfitName: string, region: number, dyeId: number): (boolean, string)
	local def = st.catalog.outfitsByName[outfitName]
	if def == nil then return false, "ERR_UNKNOWN_OUTFIT" end
	if not st.unlockedOutfits[outfitName] then return false, "ERR_OUTFIT_LOCKED" end
	if st.catalog.dyesById[dyeId] == nil then return false, "ERR_UNKNOWN_DYE" end
	local r: { primary: number?, secondary: number? } = st.equippedDyes[outfitName] or {}
	if region == 1 then if not def.dyeablePrimary then return false, "ERR_NOT_DYEABLE_PRIMARY" end; r.primary = dyeId; st.equippedDyes[outfitName] = r; return true, "OK"
	elseif region == 2 then if not def.dyeableSecondary then return false, "ERR_NOT_DYEABLE_SECONDARY" end; r.secondary = dyeId; st.equippedDyes[outfitName] = r; return true, "OK" end
	return false, "ERR_INVALID_DYE_REGION"
end
function ConstellationRuntime.equipCollectible(st: WardrobePlayerState, colName: string): (boolean, string)
	local def = st.catalog.collectiblesByName[colName]
	if def == nil then return false, "ERR_UNKNOWN_COLLECTIBLE" end
	if not st.unlockedCollectibles[colName] then return false, "ERR_COLLECTIBLE_LOCKED" end
	if def.colType == "voice" then st.equippedVoice = colName elseif def.colType == "attitude" then st.equippedAttitude = colName
	elseif def.colType == "emote" then st.equippedEmote = colName else return false, "ERR_COLLECTIBLE_NOT_EQUIPPABLE" end
	return true, "OK"
end

function ConstellationRuntime.checkShopQuestGate(st: WardrobePlayerState, questId: string, levelName: string): number
	local buf, worldCtx, subPtr, mgrPtr, questObj, levelStr, heapStr = st.mem.buf, 0x17C00, 0x18600, 0x19000, 0x19800, 0x19900, 0x19A00
	Memory.writeu64(buf, worldCtx + 0x1D8, subPtr, 0); Memory.writeu64(buf, subPtr + 0x760, mgrPtr, 0)
	buffer.writeu32(buf, mgrPtr + 0x184, 1); buffer.writeu32(buf, questObj + 0x50, 0x51525354)
	local entryPtr, qLen = mgrPtr + 0x188, #questId; buffer.writeu32(buf, entryPtr + 0x18, 0x51525354)
	if qLen <= 22 then
		buffer.writeu8(buf, entryPtr, qLen * 2); for i = 1, qLen do buffer.writeu8(buf, entryPtr + i, string.byte(questId, i)) end; buffer.writeu8(buf, entryPtr + qLen + 1, 0)
	else
		buffer.writeu8(buf, entryPtr, 1); Memory.writeu64(buf, entryPtr + 8, qLen, 0); Memory.writeu64(buf, entryPtr + 16, heapStr, 0)
		for i = 1, qLen do buffer.writeu8(buf, heapStr + i - 1, string.byte(questId, i)) end; buffer.writeu8(buf, heapStr + qLen, 0)
	end
	Memory.writeu64(buf, worldCtx + 0x960, levelStr, 0); for i = 1, #levelName do buffer.writeu8(buf, levelStr + i - 1, string.byte(levelName, i)) end
	buffer.writeu8(buf, levelStr + #levelName, 0)
	return SkyMultiLibc.checkShopQuestLocationGate_0203ABAC(st.mem, st.s17Rodata, questObj, worldCtx)
end

function ConstellationRuntime.computeStateDigestFnv1a(st: WardrobePlayerState): number
	local w = st.wallet
	local h = fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(
		FNV_OFFSET, st.catalog.catalogDigestFnv1a), w.regular_candles), w.season_candles), w.hearts),
		w.ascended_candles), w.winged_light), st.unlockedNodeCount), st.unlockedOutfitCount),
		st.unlockedCollectibleCount), st.wingLevel), st.nextWingThreshold), st.constellationCurveBits)
	h = fnvStr(fnvStr(fnvStr(fnvStr(h, st.selectedConstellation), st.equippedVoice), st.equippedAttitude), st.equippedEmote)
	for _, slot in ipairs(ORDERED_SLOTS) do
		local eq = st.equippedOutfits[slot] or ""; local dy = st.equippedDyes[eq]
		h = fnvU32(fnvU32(fnvStr(fnvStr(h, slot), eq), if dy ~= nil and dy.primary ~= nil then dy.primary else 0), if dy ~= nil and dy.secondary ~= nil then dy.secondary else 0)
	end
	return h
end

return ConstellationRuntime
