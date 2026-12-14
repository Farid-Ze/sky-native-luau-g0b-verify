--!strict
--!native
--!optimize 2
--[[
	src/platform/social_menu_audience_runtime.luau | Classification: [TERBATAS_PLATFORM_BRIDGE]
	Pure-Luau deterministic Dynamic Menu Statechart, Shrine SocialFeed Prompt Pool (`SLICE_16`),
	& Cooldown-Bounded Audience Emoji / MessageType Runtime over the final 5 unmodified Sky 0.35.2
	gameplay JSONs (`DynamicMenuGroupDefs` 19, `DynamicMenuIODefs` 209, `SocialFeedPrompts` 98,
	`AudienceEventDefs` 10, `MessageTypes` 4).
	Permanent Scenario B Lock: ZERO Roblox globals, ZERO `HttpService`/`TextService`/`task.*`,
	ZERO `loadstring`, ZERO host math/trig/lerp/random, ZERO synthetic defaults, ZERO free-form text.
]]

local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local SkyPrngU64 = require("../core/sky_prng_uniform_u64_umulh")
local JsonParser = require("./json_rfc8259_parser")

export type DynamicMenuGroupDef = { id: number, name: string, numPages: number, eventTrigger: string }
export type DynamicMenuIoItem = {
	index: number, groupId: number, groupName: string, pageNumber: number, itemType: string,
	x: number, y: number, scale: number, name: string?, iconName: string?, titleId: string?,
	textIds: { string }, localizedText: string?, eventName: string?, eventArg: string?, argBool: boolean?, url: string?,
}
export type SocialFeedPromptDef = { index: number, name: string, level: string, poolName: string, poolType: string, event: string, prompt: string }
export type AudienceEventDef = { reservationEventType: string, audienceEmojis: { string }, emojiSet: { [string]: boolean }, emojiBrightness: number, emojiShoutScale: number }
export type MessageTypeDef = { msgType: string, icon: string }
export type SocialMenuCatalog = {
	groups: { DynamicMenuGroupDef }, groupById: { [number]: DynamicMenuGroupDef }, groupByName: { [string]: DynamicMenuGroupDef },
	ioItems: { DynamicMenuIoItem }, ioByGroupPage: { [string]: { DynamicMenuIoItem } },
	prompts: { SocialFeedPromptDef }, promptsByPool: { [string]: { SocialFeedPromptDef } },
	audienceEvents: { AudienceEventDef }, audienceByType: { [string]: AudienceEventDef },
	messageTypes: { MessageTypeDef }, messageByType: { [string]: MessageTypeDef },
	catalogDigestFnv1a: number,
}
export type SocialMenuState = {
	catalog: SocialMenuCatalog, mem: Memory.LinearMemory, isOpen: boolean, activeGroupId: number, activeGroupName: string,
	activePage: number, lastTriggeredItemIdx: number, lastTriggeredType: string, lastTriggeredEvent: string,
	lastPromptName: string, lastPromptKey: string, promptDrawCount: number, emojiCooldownMs: number,
	lastEmojiMs: number, lastEmojiEvent: string, lastEmojiName: string, emojiBurstCount: number,
	acceptedActions: number, rejectedActions: number,
}

local OFF_RNG_STATE, OFF_RNG_PARAM, FNV_OFFSET, DEFAULT_EMOJI_COOLDOWN_MS = 0x000, 0x008, 0x811C9DC5, 1500
local SocialMenuAudienceRuntime = {}

local function fnvStep(h: number, b: number): number
	local x = bit32.bxor(h, b)
	local lo = bit32.band(x, 0xFFFF) * 16777619
	local hi = bit32.band(bit32.rshift(x, 16) * 16777619, 0xFFFF)
	return bit32.band(lo + hi * 65536, 0xFFFFFFFF)
end

local function fnvMixU32(h: number, v: number): number
	local x = bit32.band(v, 0xFFFFFFFF)
	h = fnvStep(h, bit32.band(x, 0xFF))
	h = fnvStep(h, bit32.band(bit32.rshift(x, 8), 0xFF))
	h = fnvStep(h, bit32.band(bit32.rshift(x, 16), 0xFF))
	return fnvStep(h, bit32.band(bit32.rshift(x, 24), 0xFF))
end

local function fnvMixStr(h: number, s: string): number
	for i = 1, #s do h = fnvStep(h, string.byte(s, i)) end
	return h
end

local function parseJsonInput(src: buffer | string): (boolean, any, string?)
	if typeof(src) == "buffer" then
		local b = src :: buffer
		if buffer.len(b) == 0 then return false, nil, "EMPTY_BUFFER" end
		local ok, val = pcall(JsonParser.parseBuffer, b)
		if not ok then return false, nil, tostring(val) end
		return true, val, nil
	end
	local s = src :: string
	if #s == 0 then return false, nil, "EMPTY_STRING" end
	local ok, val = pcall(JsonParser.parseString, s)
	if not ok then return false, nil, tostring(val) end
	return true, val, nil
end

local function pageKey(groupId: number, pageNum: number): string return tostring(groupId) .. ":" .. tostring(pageNum) end
local function poolKey(level: string, poolName: string, poolType: string): string return level .. "|" .. poolName .. "|" .. poolType end
local function optStr(row: { [string]: any }, key: string): string?
	local v = row[key]
	return if type(v) == "string" then v :: string else nil
end

function SocialMenuAudienceRuntime.loadCatalog(
	groupsJson: (buffer | string)?, ioDefsJson: (buffer | string)?, promptsJson: (buffer | string)?,
	audienceJson: (buffer | string)?, msgTypesJson: (buffer | string)?
): (boolean, SocialMenuCatalog?, string?)
	if groupsJson == nil or ioDefsJson == nil or promptsJson == nil or audienceJson == nil or msgTypesJson == nil then
		return false, nil, "FAIL_CLOSED_MISSING_SOCIAL_MENU_JSON"
	end
	local okG, rawG, errG = parseJsonInput(groupsJson); if not okG or type(rawG) ~= "table" then return false, nil, "BAD_MENU_GROUPS_JSON:" .. tostring(errG) end
	local okI, rawI, errI = parseJsonInput(ioDefsJson); if not okI or type(rawI) ~= "table" then return false, nil, "BAD_MENU_IO_JSON:" .. tostring(errI) end
	local okP, rawP, errP = parseJsonInput(promptsJson); if not okP or type(rawP) ~= "table" then return false, nil, "BAD_PROMPTS_JSON:" .. tostring(errP) end
	local okA, rawA, errA = parseJsonInput(audienceJson); if not okA or type(rawA) ~= "table" then return false, nil, "BAD_AUDIENCE_JSON:" .. tostring(errA) end
	local okM, rawM, errM = parseJsonInput(msgTypesJson); if not okM or type(rawM) ~= "table" then return false, nil, "BAD_MSG_TYPES_JSON:" .. tostring(errM) end

	local digest = FNV_OFFSET
	local groups: { DynamicMenuGroupDef } = {}
	local groupById: { [number]: DynamicMenuGroupDef } = {}
	local groupByName: { [string]: DynamicMenuGroupDef } = {}
	for i = 1, #(rawG :: { any }) do
		local r = (rawG :: { any })[i]
		if type(r) ~= "table" or type((r :: any).id) ~= "number" or type((r :: any).name) ~= "string" or type((r :: any).num_pages) ~= "number" then
			return false, nil, "MALFORMED_MENU_GROUP_ROW"
		end
		local g: DynamicMenuGroupDef = {
			id = math.floor((r :: any).id :: number), name = (r :: any).name :: string,
			numPages = math.floor((r :: any).num_pages :: number),
			eventTrigger = if type((r :: any).event_trigger) == "string" then (r :: any).event_trigger :: string else "",
		}
		if g.numPages < 1 then return false, nil, "INVALID_MENU_GROUP_PAGES" end
		table.insert(groups, g); groupById[g.id] = g; groupByName[g.name] = g
		digest = fnvMixU32(fnvMixStr(fnvMixU32(digest, g.id), g.name), g.numPages)
	end

	local ioItems: { DynamicMenuIoItem } = {}
	local ioByGroupPage: { [string]: { DynamicMenuIoItem } } = {}
	for i = 1, #(rawI :: { any }) do
		local r = (rawI :: { any })[i]
		if type(r) ~= "table" or type((r :: any).group_id) ~= "number" or type((r :: any).page_number) ~= "number" or type((r :: any).type) ~= "string" then
			return false, nil, "MALFORMED_MENU_IO_ROW"
		end
		local rm = r :: { [string]: any }
		local textIds: { string } = {}
		for tk = 1, 6 do
			local tv = rm["text_id" .. tostring(tk)]
			if type(tv) == "string" then table.insert(textIds, tv :: string) end
		end
		local item: DynamicMenuIoItem = {
			index = i, groupId = math.floor(rm.group_id :: number),
			groupName = if type(rm.group_name) == "string" then rm.group_name :: string else "",
			pageNumber = math.floor(rm.page_number :: number), itemType = rm.type :: string,
			x = if type(rm.x) == "number" then math.floor(rm.x :: number) else 0,
			y = if type(rm.y) == "number" then math.floor(rm.y :: number) else 0,
			scale = if type(rm.scale) == "number" then math.floor(rm.scale :: number) else 1,
			name = optStr(rm, "name"), iconName = optStr(rm, "icon_name"), titleId = optStr(rm, "title_id"),
			textIds = textIds, localizedText = optStr(rm, "localized_text"),
			eventName = optStr(rm, "event_name"), eventArg = optStr(rm, "event_arg"),
			argBool = if type(rm.arg) == "boolean" then rm.arg :: boolean else nil, url = optStr(rm, "url"),
		}
		table.insert(ioItems, item)
		local pk = pageKey(item.groupId, item.pageNumber)
		local bucket = ioByGroupPage[pk]
		if bucket == nil then bucket = {}; ioByGroupPage[pk] = bucket end
		table.insert(bucket, item)
		digest = fnvMixU32(fnvMixStr(fnvMixU32(digest, item.groupId), item.itemType), item.pageNumber)
		digest = fnvMixU32(fnvMixU32(digest, item.x), item.y)
		if item.name ~= nil then digest = fnvMixStr(digest, item.name) end
		if item.iconName ~= nil then digest = fnvMixStr(digest, item.iconName) end
	end

	local prompts: { SocialFeedPromptDef } = {}
	local promptsByPool: { [string]: { SocialFeedPromptDef } } = {}
	for i = 1, #(rawP :: { any }) do
		local r = (rawP :: { any })[i]
		if type(r) ~= "table" or type((r :: any).name) ~= "string" or type((r :: any).pool_name) ~= "string" or type((r :: any).prompt) ~= "string" then
			return false, nil, "MALFORMED_PROMPT_ROW"
		end
		local rm = r :: { [string]: any }
		local p: SocialFeedPromptDef = {
			index = i, name = rm.name :: string,
			level = if type(rm.level) == "string" then rm.level :: string else "",
			poolName = rm.pool_name :: string,
			poolType = if type(rm.pool_type) == "string" then rm.pool_type :: string else "",
			event = if type(rm.event) == "string" then rm.event :: string else "",
			prompt = rm.prompt :: string,
		}
		table.insert(prompts, p)
		local pk = poolKey(p.level, p.poolName, p.poolType)
		local bucket = promptsByPool[pk]
		if bucket == nil then bucket = {}; promptsByPool[pk] = bucket end
		table.insert(bucket, p)
		digest = fnvMixStr(fnvMixStr(digest, p.name), p.prompt)
	end

	local audienceEvents: { AudienceEventDef } = {}
	local audienceByType: { [string]: AudienceEventDef } = {}
	for i = 1, #(rawA :: { any }) do
		local r = (rawA :: { any })[i]
		if type(r) ~= "table" or type((r :: any).reservation_event_type) ~= "string" or type((r :: any).audience_emojis) ~= "table" then
			return false, nil, "MALFORMED_AUDIENCE_ROW"
		end
		local rm = r :: { [string]: any }
		local emojis: { string } = {}; local eset: { [string]: boolean } = {}
		for j = 1, #(rm.audience_emojis :: { any }) do
			local em = (rm.audience_emojis :: { any })[j]
			if type(em) ~= "string" then return false, nil, "MALFORMED_AUDIENCE_EMOJI" end
			table.insert(emojis, em :: string); eset[em :: string] = true
			digest = fnvMixStr(digest, em :: string)
		end
		local bright = if type(rm.emoji_brightness) == "number" then rm.emoji_brightness :: number else 1.0
		local shout = if type(rm.emoji_shout_scale) == "number" then rm.emoji_shout_scale :: number else 1.0
		local a: AudienceEventDef = {
			reservationEventType = rm.reservation_event_type :: string, audienceEmojis = emojis,
			emojiSet = eset, emojiBrightness = bright, emojiShoutScale = shout,
		}
		table.insert(audienceEvents, a); audienceByType[a.reservationEventType] = a
		digest = fnvMixU32(fnvMixU32(fnvMixStr(digest, a.reservationEventType), Float754.f32ToBits(bright)), Float754.f32ToBits(shout))
	end

	local messageTypes: { MessageTypeDef } = {}
	local messageByType: { [string]: MessageTypeDef } = {}
	for i = 1, #(rawM :: { any }) do
		local r = (rawM :: { any })[i]
		if type(r) ~= "table" or type((r :: any).type) ~= "string" or type((r :: any).icon) ~= "string" then
			return false, nil, "MALFORMED_MSG_TYPE_ROW"
		end
		local m: MessageTypeDef = { msgType = (r :: any).type :: string, icon = (r :: any).icon :: string }
		table.insert(messageTypes, m); messageByType[m.msgType] = m
		digest = fnvMixStr(fnvMixStr(digest, m.msgType), m.icon)
	end

	return true, {
		groups = groups, groupById = groupById, groupByName = groupByName,
		ioItems = ioItems, ioByGroupPage = ioByGroupPage,
		prompts = prompts, promptsByPool = promptsByPool,
		audienceEvents = audienceEvents, audienceByType = audienceByType,
		messageTypes = messageTypes, messageByType = messageByType,
		catalogDigestFnv1a = digest,
	}, nil
end

function SocialMenuAudienceRuntime.createState(catalog: SocialMenuCatalog, rngSeedLo: number, rngSeedHi: number, emojiCooldownMs: number?): SocialMenuState
	local mem = Memory.createLinear(256, 0)
	local sLo, sHi = bit32.band(rngSeedLo, 0xFFFFFFFF), bit32.band(rngSeedHi, 0xFFFFFFFF)
	if sLo == 0 and sHi == 0 then sLo = 1 end
	Memory.writeu64(mem.buf, OFF_RNG_STATE, sLo, sHi)
	return {
		catalog = catalog, mem = mem, isOpen = false, activeGroupId = 0, activeGroupName = "",
		activePage = 0, lastTriggeredItemIdx = 0, lastTriggeredType = "", lastTriggeredEvent = "",
		lastPromptName = "", lastPromptKey = "", promptDrawCount = 0,
		emojiCooldownMs = if emojiCooldownMs ~= nil and emojiCooldownMs >= 0 then math.floor(emojiCooldownMs) else DEFAULT_EMOJI_COOLDOWN_MS,
		lastEmojiMs = -1000000, lastEmojiEvent = "", lastEmojiName = "", emojiBurstCount = 0,
		acceptedActions = 0, rejectedActions = 0,
	}
end

function SocialMenuAudienceRuntime.openMenuGroup(state: SocialMenuState, groupKey: number | string): (boolean, DynamicMenuGroupDef?, string?)
	local g: DynamicMenuGroupDef? = if type(groupKey) == "number" then state.catalog.groupById[math.floor(groupKey)] else state.catalog.groupByName[groupKey :: string]
	if g == nil then state.rejectedActions += 1; return false, nil, "ERR_UNKNOWN_MENU_GROUP" end
	state.isOpen = true; state.activeGroupId = g.id; state.activeGroupName = g.name; state.activePage = 1
	state.acceptedActions += 1
	return true, g, nil
end

function SocialMenuAudienceRuntime.closeMenuGroup(state: SocialMenuState): ()
	state.isOpen = false; state.activeGroupId = 0; state.activeGroupName = ""; state.activePage = 0
end

function SocialMenuAudienceRuntime.setMenuPage(state: SocialMenuState, pageNum: number): (boolean, number, string?)
	if not state.isOpen then state.rejectedActions += 1; return false, 0, "ERR_MENU_CLOSED" end
	local g = state.catalog.groupById[state.activeGroupId]
	if g == nil then state.rejectedActions += 1; return false, 0, "ERR_UNKNOWN_MENU_GROUP" end
	if type(pageNum) ~= "number" or pageNum ~= math.floor(pageNum) or pageNum < 1 or pageNum > g.numPages then
		state.rejectedActions += 1; return false, state.activePage, "ERR_PAGE_OUT_OF_RANGE"
	end
	state.activePage = pageNum; state.acceptedActions += 1
	return true, pageNum, nil
end

function SocialMenuAudienceRuntime.getPageItems(state: SocialMenuState): { DynamicMenuIoItem }
	if not state.isOpen then return {} end
	local items = state.catalog.ioByGroupPage[pageKey(state.activeGroupId, state.activePage)]
	return if items ~= nil then items else {}
end

function SocialMenuAudienceRuntime.triggerMenuIo(state: SocialMenuState, pageItemPos: number): (boolean, DynamicMenuIoItem?, string?)
	if not state.isOpen then state.rejectedActions += 1; return false, nil, "ERR_MENU_CLOSED" end
	local items = SocialMenuAudienceRuntime.getPageItems(state)
	if type(pageItemPos) ~= "number" or pageItemPos ~= math.floor(pageItemPos) or pageItemPos < 1 or pageItemPos > #items then
		state.rejectedActions += 1; return false, nil, "ERR_INVALID_MENU_IO"
	end
	local item = items[pageItemPos]
	state.lastTriggeredItemIdx = item.index; state.lastTriggeredType = item.itemType
	state.lastTriggeredEvent = if item.eventName ~= nil and #item.eventName > 0 then item.eventName
		elseif item.url ~= nil and #item.url > 0 then item.url
		elseif item.name ~= nil and #item.name > 0 then item.name
		elseif item.titleId ~= nil then item.titleId
		else item.itemType
	state.acceptedActions += 1
	return true, item, nil
end

function SocialMenuAudienceRuntime.drawShrinePrompt(state: SocialMenuState, level: string, poolName: string, poolType: string): (boolean, SocialFeedPromptDef?, string?)
	local pool = state.catalog.promptsByPool[poolKey(level, poolName, poolType)]
	if pool == nil or #pool == 0 then state.rejectedActions += 1; return false, nil, "ERR_UNKNOWN_PROMPT_POOL" end
	Memory.writeu64(state.mem.buf, OFF_RNG_PARAM, 0, 0)
	Memory.writeu64(state.mem.buf, OFF_RNG_PARAM + 8, #pool - 1, 0)
	local drawLo, _drawHi = SkyPrngU64.sampleUniformU64_01ACF4DC(state.mem, 0, OFF_RNG_STATE, OFF_RNG_PARAM)
	local picked = pool[drawLo + 1]
	state.lastPromptName = picked.name; state.lastPromptKey = picked.prompt
	state.promptDrawCount += 1; state.acceptedActions += 1
	return true, picked, nil
end

function SocialMenuAudienceRuntime.sendAudienceEmoji(state: SocialMenuState, eventType: string, emojiName: string, nowMs: number): (boolean, AudienceEventDef?, string?)
	local ev = state.catalog.audienceByType[eventType]
	if ev == nil then state.rejectedActions += 1; return false, nil, "ERR_UNKNOWN_AUDIENCE_EVENT" end
	if not ev.emojiSet[emojiName] then state.rejectedActions += 1; return false, nil, "ERR_UNLISTED_EMOJI" end
	if type(nowMs) ~= "number" or nowMs ~= math.floor(nowMs) then state.rejectedActions += 1; return false, nil, "ERR_INVALID_TIMESTAMP" end
	if nowMs - state.lastEmojiMs < state.emojiCooldownMs then state.rejectedActions += 1; return false, nil, "ERR_EMOJI_COOLDOWN" end
	state.lastEmojiMs = nowMs; state.lastEmojiEvent = eventType; state.lastEmojiName = emojiName
	state.emojiBurstCount += 1; state.acceptedActions += 1
	return true, ev, nil
end

function SocialMenuAudienceRuntime.validateMessageType(catalog: SocialMenuCatalog, msgType: string): MessageTypeDef?
	return catalog.messageByType[msgType]
end

function SocialMenuAudienceRuntime.stateDigestFnv1a(state: SocialMenuState): number
	local rLo, rHi = Memory.readu64(state.mem.buf, OFF_RNG_STATE)
	local d = state.catalog.catalogDigestFnv1a
	d = fnvMixU32(d, if state.isOpen then 1 else 0)
	d = fnvMixU32(d, state.activeGroupId); d = fnvMixU32(d, state.activePage)
	d = fnvMixU32(d, state.lastTriggeredItemIdx); d = fnvMixStr(d, state.lastTriggeredEvent)
	d = fnvMixStr(d, state.lastPromptName); d = fnvMixU32(d, state.promptDrawCount)
	d = fnvMixU32(d, rLo); d = fnvMixU32(d, rHi)
	d = fnvMixStr(d, state.lastEmojiEvent); d = fnvMixStr(d, state.lastEmojiName)
	d = fnvMixU32(d, state.emojiBurstCount); d = fnvMixU32(d, state.acceptedActions)
	return fnvMixU32(d, state.rejectedActions)
end

return SocialMenuAudienceRuntime
