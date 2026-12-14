--!strict
--!native
--!optimize 2
--[[
	src/platform/shared_space_map_runtime.luau | Classification: [TERBATAS_PLATFORM_BRIDGE]
	Pure-Luau Shared-Space Placement & Map-Shrine Runtime over unmodified Sky 0.35.2 JSON assets
	(`PlaceableDefs.json` 458 props, `MapDefs.json` 19 layers / 10 realms / 70 landmarks).
	`0` Roblox globals, `0` HttpService, `0` loadstring, `0` math.lerp/vector.lerp/host trig, `0` dummies.
	Integrates frozen pure [EKSAK 1:1] SLICE_10, SLICE_11, SLICE_12, SLICE_13, and Float754.
]]
local JsonParser = require("./json_rfc8259_parser")
local Memory = require("../vm/memory")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")
local SkyGateBasis = require("../core/sky_gate_orthonormal_basis")
local SkyMat3ToQuat = require("../core/sky_mat3_to_quat_frecpe")
local SkyMat3NormDisp = require("../core/sky_mat3_normalize_and_disp_frsqrte")
local SkyPoseDelta = require("../core/sky_relative_pose_delta_solver")

type LinearMemory = Memory.LinearMemory
type Q128 = Neon128.Q128

export type PlaceableDef = {
	name: string, category: string, mesh: string, diffuse1Tex: string,
	scaleX: number, scaleY: number, scaleZ: number, volume: number, volumeType: string,
	sharedSpaceDefaultCount: number, sharedSpacePlacementCount: number, maxPlaceDistance: number, allowRoll: boolean, yOffset: number, surfaceOffset: number,
}
export type MapLandmarkDef = {
	name: string, realmName: string, levelName: string, locName: string, icon: string,
	isFirstOfRealm: boolean, isGoldenPath: boolean, isKeyLandmark: boolean, isTemple: boolean,
	connections: { string }, cloudCount: number, posX: number, posY: number, beaconPosX: number, beaconPosY: number, spiritPosX: number, spiritPosY: number,
}
export type MapRealmDef = { name: string, posX: number, posY: number, sizePct: number, landmarks: { MapLandmarkDef } }
export type SharedSpaceMapBundle = { placeableDefs: buffer?, mapDefs: buffer? }
export type SharedSpaceMapCatalog = {
	propsByName: { [string]: PlaceableDef }, orderedPropNames: { string }, propCount: number,
	realmsByName: { [string]: MapRealmDef }, orderedRealmNames: { string }, realmCount: number,
	landmarksByName: { [string]: MapLandmarkDef }, orderedLandmarkNames: { string }, landmarkCount: number,
	mapLayerCount: number, decorativeSpriteCount: number, catalogDigestFnv1a: number,
}
export type PlacedPropInstance = {
	instanceId: number, propName: string, mesh: string, diffuse1Tex: string, volume: number,
	posX: number, posY: number, posZ: number, scaleX: number, scaleY: number, scaleZ: number,
	col0: Q128, col1: Q128, col2: Q128, quat: Q128, hasPoseDelta: number, poseDeltaDigest: number,
}
export type SharedSpaceMapState = {
	catalog: SharedSpaceMapCatalog, maxTotalVolume: number, usedVolume: number,
	nextInstanceId: number, placedProps: { [number]: PlacedPropInstance }, orderedInstanceIds: { number },
	countsByProp: { [string]: number },
	discoveredShrines: { [string]: boolean }, discoveredShrineCount: number, clearedCloudsCount: number,
	mem: LinearMemory, s10Rodata: SkyGateBasis.Slice10RodataLayout, s13Rodata: SkyPoseDelta.RodataLayout,
}

local SharedSpaceMapRuntime = {}
local FNV_OFFSET, FNV_PRIME = 0x811C9DC5, 0x01000193
local F32_ZERO, F32_ONE, F32_EPS, F32_INV_SQRT2 = 0x00000000, 0x3F800000, 0x3727C5AC, 0x3F3504F3

local function fnvByte(h: number, b: number): number
	local x = bit32.bxor(h, bit32.band(b, 0xFF))
	return bit32.band(bit32.band(x, 0xFFFF) * FNV_PRIME + bit32.lshift(bit32.band(bit32.rshift(x, 16) * FNV_PRIME, 0xFFFF), 16), 0xFFFFFFFF)
end
local function fnvU32(h: number, v: number): number
	local u = bit32.band(v, 0xFFFFFFFF)
	return fnvByte(fnvByte(fnvByte(fnvByte(h, u), bit32.rshift(u, 8)), bit32.rshift(u, 16)), bit32.rshift(u, 24))
end
local function fnvStr(h: number, s: string): number
	h = fnvU32(h, #s); for i = 1, #s do h = fnvByte(h, string.byte(s, i)) end; return h
end
local function isFinite(v: any): boolean return type(v) == "number" and v == v and v ~= math.huge and v ~= -math.huge end
local function asStr(v: any): string return if type(v) == "string" then v else "" end
local function asBool(v: any): boolean return v == true end
local function asNum(v: any, def: number): number return if isFinite(v) then v :: number else def end
local function asInt(v: any, def: number): number
	if isFinite(v) then local n = v :: number; return if n >= 0 then math.floor(n) else math.ceil(n) end; return def
end
local function parseScaleTuple(raw: any): (number, number, number)
	if isFinite(raw) then local s = raw :: number; return s, s, s end
	if type(raw) == "table" then
		local t = raw :: { any }
		if #t == 1 and isFinite(t[1]) then local s = t[1] :: number; return s, s, s end
		if #t >= 3 and isFinite(t[1]) and isFinite(t[2]) and isFinite(t[3]) then return t[1] :: number, t[2] :: number, t[3] :: number end
	end; return 1.0, 1.0, 1.0
end
local function crossF32(ax: number, ay: number, az: number, bx: number, by: number, bz: number): (number, number, number)
	return Float754.subF32Bits(Float754.mulF32Bits(ay, bz), Float754.mulF32Bits(az, by)), Float754.subF32Bits(Float754.mulF32Bits(az, bx), Float754.mulF32Bits(ax, bz)), Float754.subF32Bits(Float754.mulF32Bits(ax, by), Float754.mulF32Bits(ay, bx))
end
local function vecLenF32(x: number, y: number, z: number): number return Float754.sqrtF32Bits(Float754.addF32Bits(Float754.addF32Bits(Float754.mulF32Bits(x, x), Float754.mulF32Bits(y, y)), Float754.mulF32Bits(z, z))) end
local function hashQ128(h: number, q: Q128): number return fnvU32(fnvU32(fnvU32(fnvU32(h, q.s0), q.s1), q.s2), q.s3) end

local function parseRealmsLayer(
	ldata: { any }, realmsByName: { [string]: MapRealmDef }, orderedRealmNames: { string },
	landmarksByName: { [string]: MapLandmarkDef }, orderedLandmarkNames: { string }
)
	for _, rObj in ipairs(ldata) do
		if type(rObj) ~= "table" then continue end
		local ro = rObj :: { [string]: any }
		local rname = asStr(ro["name"])
		if rname == "" or realmsByName[rname] ~= nil then continue end
		local lms: { MapLandmarkDef } = {}
		if type(ro["landmarks"]) == "table" then
			for _, lmObj in ipairs(ro["landmarks"] :: { any }) do
				if type(lmObj) ~= "table" then continue end
				local lm = lmObj :: { [string]: any }
				local lmName = asStr(lm["name"])
				if lmName == "" or landmarksByName[lmName] ~= nil then continue end
				local conns: { string } = {}
				if type(lm["connections"]) == "table" then
					for _, cn in ipairs(lm["connections"] :: { any }) do
						if type(cn) == "string" and cn ~= "" then table.insert(conns, cn) end
					end
					table.sort(conns)
				end
				local rec: MapLandmarkDef = {
					name = lmName, realmName = rname, levelName = asStr(lm["levelName"]),
					locName = asStr(lm["locName"]), icon = asStr(lm["icon"]),
					isFirstOfRealm = asBool(lm["isFirstOfRealm"]), isGoldenPath = asBool(lm["isGoldenPath"]),
					isKeyLandmark = asBool(lm["isKeyLandmark"]), isTemple = asBool(lm["isTemple"]),
					connections = conns, cloudCount = if type(lm["clouds"]) == "table" then #(lm["clouds"] :: { any }) else 0,
					posX = asNum(lm["posX"], 0), posY = asNum(lm["posY"], 0),
					beaconPosX = asNum(lm["beaconPosX"], 0), beaconPosY = asNum(lm["beaconPosY"], 0),
					spiritPosX = asNum(lm["spiritPosX"], 0), spiritPosY = asNum(lm["spiritPosY"], 0),
				}
				table.insert(lms, rec); landmarksByName[lmName] = rec; table.insert(orderedLandmarkNames, lmName)
			end
		end
		realmsByName[rname] = { name = rname, posX = asNum(ro["posX"], 0), posY = asNum(ro["posY"], 0), sizePct = asNum(ro["sizePct"], 0), landmarks = lms }
		table.insert(orderedRealmNames, rname)
	end
end

function SharedSpaceMapRuntime.parseCatalog(bundle: SharedSpaceMapBundle): (boolean, SharedSpaceMapCatalog?, string)
	local hasP = bundle.placeableDefs ~= nil and buffer.len(bundle.placeableDefs) > 0
	local hasM = bundle.mapDefs ~= nil and buffer.len(bundle.mapDefs) > 0
	if not hasP and not hasM then return false, nil, "FAIL_CLOSED_EMPTY_SHARED_SPACE_VFS" end

	local propsByName: { [string]: PlaceableDef } = {}
	local orderedPropNames: { string } = {}
	if hasP then
		local rawP = JsonParser.parseBuffer(bundle.placeableDefs :: buffer)
		if type(rawP) ~= "table" then return false, nil, "FAIL_CLOSED_PLACEABLE_DEFS_NOT_ARRAY" end
		for _, item in ipairs(rawP :: { any }) do
			if type(item) ~= "table" then continue end
			local it = item :: { [string]: any }
			local nm = asStr(it["name"])
			if nm == "" or propsByName[nm] ~= nil then continue end
			local sx, sy, sz = parseScaleTuple(it["scale"])
			propsByName[nm] = {
				name = nm, category = asStr(it["category"]), mesh = asStr(it["mesh"]), diffuse1Tex = asStr(it["diffuse1Tex"]),
				scaleX = sx, scaleY = sy, scaleZ = sz, volume = asInt(it["volume"], 0), volumeType = asStr(it["volume_type"]),
				sharedSpaceDefaultCount = asInt(it["shared_space_default_count"], 0),
				sharedSpacePlacementCount = asInt(it["shared_space_placement_count"], 0),
				maxPlaceDistance = asNum(it["max_place_distance"], 15.0), allowRoll = asBool(it["allow_roll"]),
				yOffset = asNum(it["yOffset"], 0.0), surfaceOffset = asNum(it["surface_offset"], 0.0),
			}
			table.insert(orderedPropNames, nm)
		end
	end
	table.sort(orderedPropNames)

	local realmsByName: { [string]: MapRealmDef } = {}
	local orderedRealmNames: { string } = {}
	local landmarksByName: { [string]: MapLandmarkDef } = {}
	local orderedLandmarkNames: { string } = {}
	local mapLayerCount, decoSpriteCount, h = 0, 0, FNV_OFFSET
	if hasM then
		local rawM = JsonParser.parseBuffer(bundle.mapDefs :: buffer)
		if type(rawM) ~= "table" then return false, nil, "FAIL_CLOSED_MAP_DEFS_NOT_ARRAY" end
		local layers = rawM :: { any }
		mapLayerCount = #layers
		for idx, layerObj in ipairs(layers) do
			if type(layerObj) ~= "table" then continue end
			local lo = layerObj :: { [string]: any }
			local lname, ldata = asStr(lo["name"]), lo["data"]
			h = fnvStr(h, lname)
			if idx == 1 and lname == "Realms" and type(ldata) == "table" then
				parseRealmsLayer(ldata :: { any }, realmsByName, orderedRealmNames, landmarksByName, orderedLandmarkNames)
			elseif type(ldata) == "table" then
				local items = ldata :: { any }
				decoSpriteCount += #items; h = fnvU32(h, #items)
				for _, sp in ipairs(items) do
					if type(sp) == "table" then h = fnvStr(h, asStr((sp :: { [string]: any })["icon"])) end
				end
			end
		end
	end
	table.sort(orderedRealmNames); table.sort(orderedLandmarkNames)

	h = fnvU32(fnvU32(fnvU32(fnvU32(h, #orderedPropNames), #orderedRealmNames), #orderedLandmarkNames), decoSpriteCount)
	for _, nm in ipairs(orderedPropNames) do
		local p = propsByName[nm]
		h = fnvU32(fnvU32(fnvStr(fnvStr(fnvStr(h, p.name), p.mesh), p.volumeType), p.volume), p.sharedSpacePlacementCount)
	end
	for _, nm in ipairs(orderedLandmarkNames) do
		local lm = landmarksByName[nm]
		h = fnvU32(fnvStr(fnvStr(fnvStr(h, lm.name), lm.realmName), lm.icon), lm.cloudCount)
	end

	return true, {
		propsByName = propsByName, orderedPropNames = orderedPropNames, propCount = #orderedPropNames,
		realmsByName = realmsByName, orderedRealmNames = orderedRealmNames, realmCount = #orderedRealmNames,
		landmarksByName = landmarksByName, orderedLandmarkNames = orderedLandmarkNames, landmarkCount = #orderedLandmarkNames,
		mapLayerCount = mapLayerCount, decorativeSpriteCount = decoSpriteCount, catalogDigestFnv1a = h,
	}, "OK"
end

function SharedSpaceMapRuntime.createState(catalog: SharedSpaceMapCatalog, maxTotalVolumeOpt: number?): SharedSpaceMapState
	local mem = Memory.createLinear(0x4000, 0x3000, 0x4000)
	local s10Rodata = SkyGateBasis.mountRodata(mem, 0x0400)
	local s13Rodata = SkyPoseDelta.mountRodata(mem, 0x0500)
	buffer.writeu32(mem.buf, 0x0600 + 0x3C, F32_ONE); buffer.writeu32(mem.buf, 0x0600 + 0x44, F32_ZERO)
	Memory.writeu64(mem.buf, 0x0600 + 0x60, 0x0700, 0)
	Neon128.storeQ128(mem, 0x0700, Neon128.zero())
	local maxVol = if maxTotalVolumeOpt ~= nil and isFinite(maxTotalVolumeOpt) then math.max(1, math.floor(maxTotalVolumeOpt)) else 100
	return {
		catalog = catalog, maxTotalVolume = maxVol, usedVolume = 0, nextInstanceId = 1,
		placedProps = {}, orderedInstanceIds = {}, countsByProp = {},
		discoveredShrines = {}, discoveredShrineCount = 0, clearedCloudsCount = 0,
		mem = mem, s10Rodata = s10Rodata, s13Rodata = s13Rodata,
	}
end

function SharedSpaceMapRuntime.placeProp(
	st: SharedSpaceMapState, propName: string,
	px: number, py: number, pz: number, hx: number, hy: number, hz: number,
	nx: number, ny: number, nz: number, fx: number, fy: number, fz: number
): (boolean, string, PlacedPropInstance?)
	if not (isFinite(px) and isFinite(py) and isFinite(pz) and isFinite(hx) and isFinite(hy) and isFinite(hz)
		and isFinite(nx) and isFinite(ny) and isFinite(nz) and isFinite(fx) and isFinite(fy) and isFinite(fz)) then
		return false, "REJECTED_NONFINITE_INPUT", nil
	end
	local def = st.catalog.propsByName[propName]
	if def == nil then return false, "REJECTED_UNKNOWN_PROP", nil end

	local nxB, nyB, nzB = Float754.f32ToBits(nx), Float754.f32ToBits(ny), Float754.f32ToBits(nz)
	local nLen = vecLenF32(nxB, nyB, nzB)
	if Float754.aarch64FcmpLeF32(nLen, F32_EPS) then return false, "REJECTED_ZERO_NORMAL", nil end
	nxB = Float754.divF32Bits(nxB, nLen); nyB = Float754.divF32Bits(nyB, nLen); nzB = Float754.divF32Bits(nzB, nLen)
	if not def.allowRoll and Float754.aarch64FcmpLtF32(nyB, F32_INV_SQRT2) then
		return false, "REJECTED_STEEP_SURFACE_NO_ROLL", nil
	end

	local dxB = Float754.subF32Bits(Float754.f32ToBits(hx), Float754.f32ToBits(px))
	local dyB = Float754.subF32Bits(Float754.f32ToBits(hy), Float754.f32ToBits(py))
	local dzB = Float754.subF32Bits(Float754.f32ToBits(hz), Float754.f32ToBits(pz))
	local distSq = Float754.addF32Bits(Float754.addF32Bits(Float754.mulF32Bits(dxB, dxB), Float754.mulF32Bits(dyB, dyB)), Float754.mulF32Bits(dzB, dzB))
	local maxDB = Float754.f32ToBits(def.maxPlaceDistance)
	buffer.writeu32(st.mem.buf, 0x0600 + 0x40, maxDB)
	local _clamped = SkyMat3NormDisp.clampDisplacement3D_010F1AA4(st.mem, 0x0600, 0, Neon128.fromU32Lanes(dxB, dyB, dzB, F32_ZERO))
	if Float754.aarch64FcmpGtF32(distSq, Float754.mulF32Bits(maxDB, maxDB)) then return false, "REJECTED_OUT_OF_RANGE", nil end

	local curCnt = st.countsByProp[propName] or 0
	if def.sharedSpacePlacementCount <= 0 or curCnt >= def.sharedSpacePlacementCount then return false, "REJECTED_PROP_COUNT_LIMIT", nil end
	if st.usedVolume + def.volume > st.maxTotalVolume then return false, "REJECTED_VOLUME_BUDGET_EXCEEDED", nil end

	local fxB, fyB, fzB = Float754.f32ToBits(fx), Float754.f32ToBits(fy), Float754.f32ToBits(fz)
	if Float754.aarch64FcmpLeF32(vecLenF32(fxB, fyB, fzB), F32_EPS) then fxB, fyB, fzB = F32_ZERO, F32_ZERO, 0xBF800000 end
	Neon128.storeQ128(st.mem, 0x0800, Neon128.fromU32Lanes(fxB, fyB, fzB, F32_ZERO))
	local r0, u0, b0 = SkyGateBasis.buildGateOrthonormalBasis_01291298(st.mem, st.s10Rodata, 0x0800)
	local col0, col1, col2 = r0, u0, b0
	if def.allowRoll then
		local rxB, ryB, rzB = crossF32(nxB, nyB, nzB, b0.s0, b0.s1, b0.s2)
		if Float754.aarch64FcmpLeF32(vecLenF32(rxB, ryB, rzB), F32_EPS) then rxB, ryB, rzB = crossF32(nxB, nyB, nzB, r0.s0, r0.s1, r0.s2) end
		local bxB, byB, bzB = crossF32(rxB, ryB, rzB, nxB, nyB, nzB)
		col0 = Neon128.fromU32Lanes(rxB, ryB, rzB, F32_ZERO)
		col1 = Neon128.fromU32Lanes(nxB, nyB, nzB, F32_ZERO)
		col2 = Neon128.fromU32Lanes(bxB, byB, bzB, F32_ZERO)
	end
	col0, col1, col2 = SkyMat3NormDisp.normalizeMat3Columns_012702FC(col0, col1, col2)
	local quat = SkyMat3ToQuat.mat3ToQuat_00DEF8A0(st.mem, 0x0840, col0, col1, col2)

	local sOffB, yOffB = Float754.f32ToBits(def.surfaceOffset), Float754.f32ToBits(def.yOffset)
	local wxB = Float754.addF32Bits(Float754.f32ToBits(hx), Float754.mulF32Bits(nxB, sOffB))
	local wyB = Float754.addF32Bits(Float754.addF32Bits(Float754.f32ToBits(hy), yOffB), Float754.mulF32Bits(nyB, sOffB))
	local wzB = Float754.addF32Bits(Float754.f32ToBits(hz), Float754.mulF32Bits(nzB, sOffB))

	Neon128.storeQ128(st.mem, 0x0880, Neon128.fromU32Lanes(F32_ONE, F32_ZERO, F32_ZERO, F32_ZERO))
	Neon128.storeQ128(st.mem, 0x0890, Neon128.fromU32Lanes(F32_ZERO, F32_ONE, F32_ZERO, F32_ZERO))
	Neon128.storeQ128(st.mem, 0x08A0, Neon128.fromU32Lanes(F32_ZERO, F32_ZERO, F32_ONE, F32_ZERO))
	Neon128.storeQ128(st.mem, 0x08B0, Neon128.fromU32Lanes(Float754.f32ToBits(px), Float754.f32ToBits(py), Float754.f32ToBits(pz), F32_ONE))
	Neon128.storeQ128(st.mem, 0x08C0, col0); Neon128.storeQ128(st.mem, 0x08D0, col1); Neon128.storeQ128(st.mem, 0x08E0, col2)
	Neon128.storeQ128(st.mem, 0x08F0, Neon128.fromU32Lanes(wxB, wyB, wzB, F32_ONE))
	local d0, d1, d2, d3 = SkyPoseDelta.computeRelativePoseDelta_022B5A1C(st.mem, st.s13Rodata, 0x0880, 0x08C0, 0x0900)
	local hasDelta = buffer.readu8(st.mem.buf, 0x0900)
	local pDig = hashQ128(hashQ128(hashQ128(hashQ128(fnvU32(FNV_OFFSET, hasDelta), d0), d1), d2), d3)

	local id = st.nextInstanceId; st.nextInstanceId += 1
	local inst: PlacedPropInstance = {
		instanceId = id, propName = propName, mesh = def.mesh, diffuse1Tex = def.diffuse1Tex, volume = def.volume,
		posX = Float754.f32FromBits(wxB), posY = Float754.f32FromBits(wyB), posZ = Float754.f32FromBits(wzB),
		scaleX = def.scaleX, scaleY = def.scaleY, scaleZ = def.scaleZ,
		col0 = col0, col1 = col1, col2 = col2, quat = quat, hasPoseDelta = hasDelta, poseDeltaDigest = pDig,
	}
	st.placedProps[id] = inst; table.insert(st.orderedInstanceIds, id)
	st.countsByProp[propName] = curCnt + 1; st.usedVolume += def.volume
	return true, "OK", inst
end

function SharedSpaceMapRuntime.removeProp(st: SharedSpaceMapState, instanceId: number): (boolean, string)
	local inst = st.placedProps[instanceId]; if inst == nil then return false, "REJECTED_UNKNOWN_INSTANCE" end
	st.placedProps[instanceId] = nil; st.usedVolume = math.max(0, st.usedVolume - inst.volume)
	local c = st.countsByProp[inst.propName] or 1; st.countsByProp[inst.propName] = if c > 1 then c - 1 else 0
	for i = 1, #st.orderedInstanceIds do if st.orderedInstanceIds[i] == instanceId then table.remove(st.orderedInstanceIds, i); break end end
	return true, "OK"
end
function SharedSpaceMapRuntime.resetSpace(st: SharedSpaceMapState) st.placedProps = {}; st.orderedInstanceIds = {}; st.countsByProp = {}; st.usedVolume = 0 end
function SharedSpaceMapRuntime.discoverLandmarkShrine(st: SharedSpaceMapState, landmarkName: string): (boolean, string)
	local lm = st.catalog.landmarksByName[landmarkName]; if lm == nil then return false, "REJECTED_UNKNOWN_LANDMARK" end
	if st.discoveredShrines[landmarkName] then return false, "ERR_SHRINE_ALREADY_DISCOVERED" end
	st.discoveredShrines[landmarkName] = true; st.discoveredShrineCount += 1; st.clearedCloudsCount += lm.cloudCount; return true, "OK"
end
function SharedSpaceMapRuntime.getConnectedLandmarks(st: SharedSpaceMapState, landmarkName: string): (boolean, { string }, string)
	local lm = st.catalog.landmarksByName[landmarkName]; if lm == nil then return false, {}, "REJECTED_UNKNOWN_LANDMARK" end
	local out: { string } = {}; for _, cn in ipairs(lm.connections) do table.insert(out, cn) end; return true, out, "OK"
end

function SharedSpaceMapRuntime.computeStateDigestFnv1a(st: SharedSpaceMapState): number
	local h = fnvU32(fnvU32(fnvU32(fnvU32(fnvU32(FNV_OFFSET, st.catalog.catalogDigestFnv1a), st.maxTotalVolume), st.usedVolume), st.discoveredShrineCount), st.clearedCloudsCount)
	h = fnvU32(h, #st.orderedInstanceIds)
	for _, id in ipairs(st.orderedInstanceIds) do
		local p = st.placedProps[id]
		if p ~= nil then
			h = fnvU32(fnvStr(fnvU32(h, p.instanceId), p.propName), p.volume)
			h = fnvU32(fnvU32(fnvU32(h, Float754.f32ToBits(p.posX)), Float754.f32ToBits(p.posY)), Float754.f32ToBits(p.posZ))
			h = fnvU32(hashQ128(hashQ128(hashQ128(hashQ128(h, p.col0), p.col1), p.col2), p.quat), p.poseDeltaDigest)
		end
	end
	for _, lmName in ipairs(st.catalog.orderedLandmarkNames) do
		if st.discoveredShrines[lmName] then h = fnvStr(h, lmName) end
	end
	return h
end

return SharedSpaceMapRuntime
