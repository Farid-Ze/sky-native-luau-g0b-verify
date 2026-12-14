--!strict
--!native
--!optimize 2
--[[
	src/platform/world_hazard_env_runtime.luau | Classification: [TERBATAS_PLATFORM_BRIDGE]
	Pure-Luau deterministic Darkness/Storm Wave, Radiance Dye/Wax Distribution, Cloud Sparse-Grid,
	& TGCL EnvNode Atmosphere Runtime over unmodified Sky 0.35.2 JSONs (`DarknessSpawnWaveDefs` 54,
	`RadianceSpawnDefs` 47, `StormSpawnerDefs` 23), wiring frozen pure `[EKSAK 1:1]` `SLICE_14..16`.
	Permanent Scenario B Lock: ZERO Roblox globals, ZERO host math/trig/lerp/random, ZERO dummies.
]]

local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local SkyEnvVarsLerp = require("../core/sky_envvars_polymorphic_lerp")
local SkyCloudAndMC = require("../core/sky_cloud_voxel_and_marching_cubes")
local SkyPrngU64 = require("../core/sky_prng_uniform_u64_umulh")
local JsonParser = require("./json_rfc8259_parser")
local LevelTgclParser = require("./level_tgcl_parser")
local RobloxLevelSpawner = require("./roblox_level_spawner")

export type ParsedEnvNode = LevelTgclParser.ParsedEnvNode
export type AtmosphereDesc = RobloxLevelSpawner.AtmosphereDesc
export type DarknessWaveDef = { name: string, buckets: { [string]: { number } } }
export type RadianceDistWeight = { kind: string, pct: number }
export type RadianceSpawnDef = { id: number, level: string, event: string, replace: boolean, smallPerDay: number, mediumPerDay: number, largePerDay: number, distWeights: { RadianceDistWeight } }
export type StormSpawnerDef = { name: string, bstSpawnerName: string, creatureQuestDef: string, intensity: { number }, waves: { string } }
export type WorldHazardCatalog = { darknessWaves: { [string]: DarknessWaveDef }, darknessWaveCount: number, radianceByLevel: { [string]: RadianceSpawnDef }, radianceList: { RadianceSpawnDef }, stormSpawners: { [string]: StormSpawnerDef }, stormSpawnerCount: number }
export type ActiveHazardInstance = { hazardId: number, kind: string, waxReward: number, posX: number, posY: number, posZ: number, burned: boolean }
export type DailyRadianceUsage = { small: number, medium: number, large: number }
export type WorldHazardEnvState = {
	catalog: WorldHazardCatalog, mem: Memory.LinearMemory, activeLevel: string, activeSpawner: string, activeWaveName: string,
	waveIndex: number, waveElapsedSec: number, nextHazardId: number, hazards: { ActiveHazardInstance }, waxCollected: number,
	dyeCounts: { [string]: number }, dailyUsage: { [string]: DailyRadianceUsage }, cloudCellX: number, cloudCellY: number,
	cloudCellZ: number, cloudCellFlatIdx: number, currentAtmo: AtmosphereDesc?, tickCount: number, acceptedActions: number, rejectedActions: number,
}

local WorldHazardEnvRuntime = {}

local OFF_RNG_STATE, OFF_RNG_PARAM = 0x000, 0x008
local OFF_CLOUD_CELL, OFF_CLOUD_DIMS, OFF_CLOUD_SUB = 0x020, 0x030, 0x040
local OFF_ENV_DESC, OFF_ENV_A, OFF_ENV_B, OFF_ENV_OUT = 0x060, 0x080, 0x0C0, 0x100

local WAVE_BUCKETS: { { key: string, wax: number } } = {
	{ key = "crab_dark", wax = 2 }, { key = "crab_infested", wax = 3 },
	{ key = "darkshroom_cabbages_large", wax = 6 }, { key = "darkshroom_cabbages_small", wax = 3 },
	{ key = "darkshroom_floaty_large", wax = 5 }, { key = "darkshroom_floaty_small", wax = 2 },
	{ key = "darkshroom_spores_large", wax = 4 }, { key = "darkshroom_spores_small", wax = 2 },
	{ key = "shards_draining", wax = 4 }, { key = "shards_falling_landmine", wax = 3 },
	{ key = "tornado_shards", wax = 5 },
}
local DYE_KINDS: { string } = { "black", "blue", "cyan", "green", "magenta", "red", "white", "yellow" }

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

local function readNumArray(v: any): { number }
	local out: { number } = {}
	if type(v) == "table" then
		for i = 1, #(v :: { any }) do
			local x = (v :: { any })[i]
			if type(x) == "number" then table.insert(out, math.floor(x)) end
		end
	end
	return out
end

function WorldHazardEnvRuntime.loadCatalog(darknessJson: (buffer | string)?, radianceJson: (buffer | string)?, stormJson: (buffer | string)?): (boolean, WorldHazardCatalog?, string?)
	if darknessJson == nil or radianceJson == nil or stormJson == nil then return false, nil, "FAIL_CLOSED_MISSING_WORLD_HAZARD_JSON" end
	local okD, rawD, errD = parseJsonInput(darknessJson); if not okD or type(rawD) ~= "table" then return false, nil, "BAD_DARKNESS_JSON:" .. tostring(errD) end
	local okR, rawR, errR = parseJsonInput(radianceJson); if not okR or type(rawR) ~= "table" then return false, nil, "BAD_RADIANCE_JSON:" .. tostring(errR) end
	local okS, rawS, errS = parseJsonInput(stormJson); if not okS or type(rawS) ~= "table" then return false, nil, "BAD_STORM_JSON:" .. tostring(errS) end

	local darknessWaves: { [string]: DarknessWaveDef } = {}; local darknessCount = 0
	for i = 1, #(rawD :: { any }) do
		local row = (rawD :: { any })[i]
		if type(row) ~= "table" or type((row :: any).name) ~= "string" then return false, nil, "MALFORMED_DARKNESS_ROW" end
		local nm = (row :: any).name :: string; local buckets: { [string]: { number } } = {}
		for b = 1, #WAVE_BUCKETS do local bk = WAVE_BUCKETS[b].key; buckets[bk] = readNumArray((row :: any)[bk]) end
		darknessWaves[nm] = { name = nm, buckets = buckets }; darknessCount += 1
	end

	local radianceList: { RadianceSpawnDef } = {}; local radianceByLevel: { [string]: RadianceSpawnDef } = {}
	for i = 1, #(rawR :: { any }) do
		local row = (rawR :: { any })[i]
		if type(row) ~= "table" or type((row :: any).level) ~= "string" or type((row :: any).distribution) ~= "table" then return false, nil, "MALFORMED_RADIANCE_ROW" end
		local weights: { RadianceDistWeight } = {}; local pctSum = 0
		for j = 1, #((row :: any).distribution :: { any }) do
			local tok = tostring(((row :: any).distribution :: { any })[j])
			local kindStr, pctStr = string.match(tok, "^([A-Za-z0-9_]+)_(%d+)%%$")
			local pctVal = if pctStr ~= nil then tonumber(pctStr) else nil
			if kindStr == nil or pctVal == nil then return false, nil, "MALFORMED_DIST_TOKEN:" .. tok end
			pctSum += pctVal; table.insert(weights, { kind = kindStr, pct = pctVal })
		end
		if pctSum ~= 100 then return false, nil, "RADIANCE_DIST_SUM_NOT_100" end
		local def: RadianceSpawnDef = {
			id = math.floor(tonumber((row :: any).id) or 0), level = (row :: any).level :: string,
			event = tostring((row :: any).event or ""), replace = (row :: any).replace == true,
			smallPerDay = math.floor(tonumber((row :: any).small_per_day) or 0),
			mediumPerDay = math.floor(tonumber((row :: any).medium_per_day) or 0),
			largePerDay = math.floor(tonumber((row :: any).large_per_day) or 0), distWeights = weights,
		}
		table.insert(radianceList, def)
		if radianceByLevel[def.level] == nil or def.replace then radianceByLevel[def.level] = def end
	end

	local stormSpawners: { [string]: StormSpawnerDef } = {}; local stormCount = 0
	for i = 1, #(rawS :: { any }) do
		local row = (rawS :: { any })[i]
		if type(row) ~= "table" or type((row :: any).name) ~= "string" then return false, nil, "MALFORMED_STORM_ROW" end
		local waves: { string } = {}
		for w = 1, 5 do
			local wn = tostring((row :: any)["wave0" .. tostring(w)] or "")
			if #wn > 0 then
				if darknessWaves[wn] == nil then return false, nil, "UNKNOWN_STORM_WAVE:" .. wn end
				table.insert(waves, wn)
			end
		end
		local nm = (row :: any).name :: string
		stormSpawners[nm] = { name = nm, bstSpawnerName = tostring((row :: any).bst_spawner_name or ""), creatureQuestDef = tostring((row :: any).creature_quest_def or ""), intensity = readNumArray((row :: any).intensity), waves = waves }
		stormCount += 1
	end
	return true, { darknessWaves = darknessWaves, darknessWaveCount = darknessCount, radianceByLevel = radianceByLevel, radianceList = radianceList, stormSpawners = stormSpawners, stormSpawnerCount = stormCount }, nil
end

local function sampleRangeU32(mem: Memory.LinearMemory, loBound: number, hiBound: number): number
	Memory.writeu64(mem.buf, OFF_RNG_PARAM, bit32.band(loBound, 0xFFFFFFFF), 0)
	Memory.writeu64(mem.buf, OFF_RNG_PARAM + 8, bit32.band(hiBound, 0xFFFFFFFF), 0)
	local drawLo, _ = SkyPrngU64.sampleUniformU64_01ACF4DC(mem, 0, OFF_RNG_STATE, OFF_RNG_PARAM)
	return drawLo
end

function WorldHazardEnvRuntime.newState(catalog: WorldHazardCatalog, seedLo: number, seedHi: number, activeLevel: string): WorldHazardEnvState
	local mem = Memory.createLinear(512)
	local sLo, sHi = bit32.band(seedLo, 0xFFFFFFFF), bit32.band(seedHi, 0xFFFFFFFF)
	if sLo == 0 and sHi == 0 then sLo = 1 end
	Memory.writeu64(mem.buf, OFF_RNG_STATE, sLo, sHi)
	buffer.writeu32(mem.buf, OFF_CLOUD_DIMS, 32); buffer.writeu32(mem.buf, OFF_CLOUD_DIMS + 4, 16); buffer.writeu32(mem.buf, OFF_CLOUD_DIMS + 8, 32)
	local dyes: { [string]: number } = {}
	for i = 1, #DYE_KINDS do dyes[DYE_KINDS[i]] = 0 end
	return {
		catalog = catalog, mem = mem, activeLevel = activeLevel, activeSpawner = "", activeWaveName = "",
		waveIndex = 0, waveElapsedSec = 0, nextHazardId = 1, hazards = {}, waxCollected = 0,
		dyeCounts = dyes, dailyUsage = {}, cloudCellX = 0, cloudCellY = 0, cloudCellZ = 0, cloudCellFlatIdx = 0,
		currentAtmo = nil, tickCount = 0, acceptedActions = 0, rejectedActions = 0,
	}
end

function WorldHazardEnvRuntime.startStormWave(
	st: WorldHazardEnvState, spawnerName: string, waveIdx: number, anchorX: number, anchorY: number, anchorZ: number
): (boolean, number, string?)
	local sp = st.catalog.stormSpawners[spawnerName]
	if sp == nil then st.rejectedActions += 1; return false, 0, "UNKNOWN_STORM_SPAWNER" end
	if waveIdx < 1 or waveIdx > #sp.waves then st.rejectedActions += 1; return false, 0, "INVALID_WAVE_INDEX" end
	local wName = sp.waves[waveIdx]
	local wDef = st.catalog.darknessWaves[wName]
	if wDef == nil then st.rejectedActions += 1; return false, 0, "UNKNOWN_DARKNESS_WAVE" end

	table.clear(st.hazards)
	st.activeSpawner, st.activeWaveName, st.waveIndex, st.waveElapsedSec = spawnerName, wName, waveIdx, 0
	local spawned = 0
	for b = 1, #WAVE_BUCKETS do
		local spec = WAVE_BUCKETS[b]
		local arr = wDef.buckets[spec.key]
		if arr ~= nil and #arr > 0 then
			local cnt = arr[if #arr == 1 then 1 else sampleRangeU32(st.mem, 1, #arr)]
			for _ = 1, cnt do
				local dx, dz = sampleRangeU32(st.mem, 0, 16) - 8, sampleRangeU32(st.mem, 0, 16) - 8
				local hid = st.nextHazardId; st.nextHazardId += 1
				table.insert(st.hazards, {
					hazardId = hid, kind = spec.key, waxReward = spec.wax,
					posX = anchorX + dx, posY = anchorY, posZ = anchorZ + dz, burned = false,
				})
				spawned += 1
			end
		end
	end
	st.acceptedActions += 1
	return true, spawned, nil
end

local function writeEnvPack(buf: buffer, base: number, n: ParsedEnvNode)
	buffer.writeu32(buf, base + 0x00, Float754.f32ToBits(n.tintBotR)); buffer.writeu32(buf, base + 0x04, Float754.f32ToBits(n.tintBotG))
	buffer.writeu32(buf, base + 0x08, Float754.f32ToBits(n.tintBotB)); buffer.writeu32(buf, base + 0x0C, 0x3F800000)
	buffer.writeu32(buf, base + 0x10, Float754.f32ToBits(n.fogTopR)); buffer.writeu32(buf, base + 0x14, Float754.f32ToBits(n.fogTopG))
	buffer.writeu32(buf, base + 0x18, Float754.f32ToBits(n.fogTopB)); buffer.writeu32(buf, base + 0x1C, 0x3F800000)
	buffer.writeu32(buf, base + 0x20, Float754.f32ToBits(n.fogMidR)); buffer.writeu32(buf, base + 0x24, Float754.f32ToBits(n.fogMidG))
	buffer.writeu32(buf, base + 0x28, Float754.f32ToBits(n.fogMidB)); buffer.writeu32(buf, base + 0x2C, 0x3F800000)
	buffer.writeu32(buf, base + 0x30, Float754.f32ToBits(n.sunAngleY)); buffer.writeu32(buf, base + 0x34, Float754.f32ToBits(n.sunInt))
	buffer.writeu32(buf, base + 0x38, Float754.f32ToBits(n.exposure)); buffer.writeu32(buf, base + 0x3C, Float754.f32ToBits(n.cheapFogFar))
end

local function clamp01(v: number): number
	return if v < 0 then 0 elseif v > 1 then 1 else v
end

function WorldHazardEnvRuntime.interpolateEnvNodes(st: WorldHazardEnvState, levelName: string, envA: ParsedEnvNode, envB: ParsedEnvNode, t: number): AtmosphereDesc
	local buf = st.mem.buf
	local tBits = Float754.f32ToBits(clamp01(t))
	writeEnvPack(buf, OFF_ENV_A, envA); writeEnvPack(buf, OFF_ENV_B, envB)
	for _, off in { 0x00, 0x10, 0x20 } do
		buffer.writeu32(buf, OFF_ENV_DESC, 10); buffer.writeu32(buf, OFF_ENV_DESC + 4, off)
		SkyEnvVarsLerp.envVarLerp_0170946C(st.mem, OFF_ENV_DESC, OFF_ENV_A, OFF_ENV_B, OFF_ENV_OUT, tBits)
	end
	for _, off in { 0x30, 0x34, 0x38, 0x3C } do
		buffer.writeu32(buf, OFF_ENV_DESC, 6); buffer.writeu32(buf, OFF_ENV_DESC + 4, off)
		SkyEnvVarsLerp.envVarLerp_0170946C(st.mem, OFF_ENV_DESC, OFF_ENV_A, OFF_ENV_B, OFF_ENV_OUT, tBits)
	end
	local tr, tg, tb = Float754.f32FromBits(buffer.readu32(buf, OFF_ENV_OUT + 0x00)), Float754.f32FromBits(buffer.readu32(buf, OFF_ENV_OUT + 0x04)), Float754.f32FromBits(buffer.readu32(buf, OFF_ENV_OUT + 0x08))
	local fr, fg, fb = Float754.f32FromBits(buffer.readu32(buf, OFF_ENV_OUT + 0x10)), Float754.f32FromBits(buffer.readu32(buf, OFF_ENV_OUT + 0x14)), Float754.f32FromBits(buffer.readu32(buf, OFF_ENV_OUT + 0x18))
	local mr, mg, mb = Float754.f32FromBits(buffer.readu32(buf, OFF_ENV_OUT + 0x20)), Float754.f32FromBits(buffer.readu32(buf, OFF_ENV_OUT + 0x24)), Float754.f32FromBits(buffer.readu32(buf, OFF_ENV_OUT + 0x28))
	local sunY, sunInt, fogFar = Float754.f32FromBits(buffer.readu32(buf, OFF_ENV_OUT + 0x30)), Float754.f32FromBits(buffer.readu32(buf, OFF_ENV_OUT + 0x34)), Float754.f32FromBits(buffer.readu32(buf, OFF_ENV_OUT + 0x3C))
	local dens = if fogFar > 1 then clamp01(120 / fogFar) else 0.35
	local atmo: AtmosphereDesc = {
		levelName = levelName, ambientR = tr, ambientG = tg, ambientB = tb,
		outdoorAmbientR = mr, outdoorAmbientG = mg, outdoorAmbientB = mb,
		colorShiftTopR = fr, colorShiftTopG = fg, colorShiftTopB = fb,
		fogColorR = fr, fogColorG = fg, fogColorB = fb, fogDecayR = mr, fogDecayG = mg, fogDecayB = mb,
		density = dens, haze = clamp01(dens * 2.5), glare = clamp01(sunInt * 0.25),
		clockTime = 6 + clamp01((sunY + 1) * 0.5) * 12,
	}
	st.currentAtmo = atmo
	return atmo
end

function WorldHazardEnvRuntime.stepFixed(
	st: WorldHazardEnvState, dtSec: number, envA: ParsedEnvNode?, envB: ParsedEnvNode?,
	blendT: number, subDx: number, subDy: number, subDz: number, gridStride: number
)
	st.waveElapsedSec += dtSec; st.tickCount += 1
	local buf = st.mem.buf
	buffer.writeu32(buf, OFF_CLOUD_CELL, bit32.band(st.cloudCellX, 0xFFFFFFFF))
	buffer.writeu32(buf, OFF_CLOUD_CELL + 4, bit32.band(st.cloudCellY, 0xFFFFFFFF))
	buffer.writeu32(buf, OFF_CLOUD_CELL + 8, bit32.band(st.cloudCellZ, 0xFFFFFFFF))
	buffer.writeu32(buf, OFF_CLOUD_SUB, bit32.band(subDx, 0xFFFFFFFF))
	buffer.writeu32(buf, OFF_CLOUD_SUB + 4, bit32.band(subDy, 0xFFFFFFFF))
	buffer.writeu32(buf, OFF_CLOUD_SUB + 8, bit32.band(subDz, 0xFFFFFFFF))
	st.cloudCellFlatIdx = SkyCloudAndMC.cloudSparseGridStep_014A8F10(st.mem, OFF_CLOUD_CELL, OFF_CLOUD_DIMS, OFF_CLOUD_SUB, if gridStride > 0 then gridStride else 8)
	st.cloudCellX, st.cloudCellY, st.cloudCellZ = buffer.readi32(buf, OFF_CLOUD_CELL), buffer.readi32(buf, OFF_CLOUD_CELL + 4), buffer.readi32(buf, OFF_CLOUD_CELL + 8)
	if envA ~= nil and envB ~= nil then WorldHazardEnvRuntime.interpolateEnvNodes(st, st.activeLevel, envA, envB, blendT) end
end

function WorldHazardEnvRuntime.burnDarknessPlant(st: WorldHazardEnvState, hazardId: number, px: number, py: number, pz: number, maxDist: number): (boolean, number, string?)
	local maxSq = maxDist * maxDist
	for i = 1, #st.hazards do
		local h = st.hazards[i]
		if h.hazardId == hazardId then
			if h.burned then st.rejectedActions += 1; return false, 0, "ALREADY_BURNED" end
			local dx, dy, dz = h.posX - px, h.posY - py, h.posZ - pz
			if dx * dx + dy * dy + dz * dz > maxSq then st.rejectedActions += 1; return false, 0, "OUT_OF_RANGE" end
			h.burned = true; st.waxCollected += h.waxReward; st.acceptedActions += 1
			return true, h.waxReward, nil
		end
	end
	st.rejectedActions += 1; return false, 0, "UNKNOWN_HAZARD_ID"
end

function WorldHazardEnvRuntime.harvestRadianceNode(st: WorldHazardEnvState, levelName: string, sizeTier: string): (boolean, string?, string?)
	local def = st.catalog.radianceByLevel[levelName]
	if def == nil then st.rejectedActions += 1; return false, nil, "UNKNOWN_RADIANCE_LEVEL" end
	local usage = st.dailyUsage[levelName]
	if usage == nil then usage = { small = 0, medium = 0, large = 0 }; st.dailyUsage[levelName] = usage end
	if sizeTier == "small" then
		if usage.small >= def.smallPerDay then st.rejectedActions += 1; return false, nil, "DAILY_CAP_SMALL" end
		usage.small += 1
	elseif sizeTier == "medium" then
		if usage.medium >= def.mediumPerDay then st.rejectedActions += 1; return false, nil, "DAILY_CAP_MEDIUM" end
		usage.medium += 1
	elseif sizeTier == "large" then
		if usage.large >= def.largePerDay then st.rejectedActions += 1; return false, nil, "DAILY_CAP_LARGE" end
		usage.large += 1
	else
		st.rejectedActions += 1; return false, nil, "INVALID_SIZE_TIER"
	end
	local roll = sampleRangeU32(st.mem, 0, 99)
	local acc = 0
	local picked = def.distWeights[#def.distWeights].kind
	for i = 1, #def.distWeights do
		acc += def.distWeights[i].pct
		if roll < acc then picked = def.distWeights[i].kind; break end
	end
	if picked == "wax" then st.waxCollected += 5 else st.dyeCounts[picked] = (st.dyeCounts[picked] or 0) + 1 end
	st.acceptedActions += 1
	return true, picked, nil
end

function WorldHazardEnvRuntime.stateDigestFnv1a(st: WorldHazardEnvState): number
	local h = 0x811C9DC5
	h = fnvMixStr(h, st.activeLevel); h = fnvMixStr(h, st.activeSpawner); h = fnvMixStr(h, st.activeWaveName)
	h = fnvMixU32(h, st.waveIndex); h = fnvMixU32(h, st.tickCount); h = fnvMixU32(h, st.waxCollected)
	h = fnvMixU32(h, st.acceptedActions); h = fnvMixU32(h, st.rejectedActions)
	h = fnvMixU32(h, st.cloudCellX); h = fnvMixU32(h, st.cloudCellY); h = fnvMixU32(h, st.cloudCellZ); h = fnvMixU32(h, st.cloudCellFlatIdx)
	for i = 1, #DYE_KINDS do h = fnvMixU32(h, st.dyeCounts[DYE_KINDS[i]] or 0) end
	h = fnvMixU32(h, #st.hazards)
	for i = 1, #st.hazards do
		local hz = st.hazards[i]
		h = fnvMixU32(h, hz.hazardId); h = fnvMixStr(h, hz.kind); h = fnvMixU32(h, if hz.burned then 1 else 0)
	end
	local atmo = st.currentAtmo
	if atmo ~= nil then
		h = fnvMixU32(h, Float754.f32ToBits(atmo.ambientR)); h = fnvMixU32(h, Float754.f32ToBits(atmo.fogColorB))
		h = fnvMixU32(h, Float754.f32ToBits(atmo.density)); h = fnvMixU32(h, Float754.f32ToBits(atmo.clockTime))
	end
	return h
end

return WorldHazardEnvRuntime
