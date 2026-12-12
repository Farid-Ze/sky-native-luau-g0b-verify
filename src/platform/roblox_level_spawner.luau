--!strict
--!native
--!optimize 2

--[[
	src/platform/roblox_level_spawner.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (segregated from pure [EKSAK 1:1] core).
	Pure-Luau multi-realm world assembler & portal switch controller (`TGCL` v1, `LVL0` `GEO0`,
	`.mesh` v32 LZ4, `.ktx` ETC2/EAC, `Resources.lua`, `CameraSplineLocomotion`, `FmodBankParser`).
	ZERO Roblox globals, ZERO `task.*`, ZERO host transcendentals, ZERO dummy geometry.
]]

local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")
local CameraSplineLocomotion = require("./camera_spline_locomotion")
local FmodBankParser = require("./fmod_bank_parser")
local LevelLvl0Parser = require("./level_lvl0_parser")
local LevelTgclParser = require("./level_tgcl_parser")
local MeshDecoder = require("./mesh_decoder")
local RobloxRenderAdapter = require("./roblox_render_adapter")

export type VfsProvider = { readFile: (vfsPath: string) -> buffer?, hasFile: (vfsPath: string) -> boolean }
export type AtmosphereDesc = {
	levelName: string, ambientR: number, ambientG: number, ambientB: number,
	outdoorAmbientR: number, outdoorAmbientG: number, outdoorAmbientB: number,
	colorShiftTopR: number, colorShiftTopG: number, colorShiftTopB: number,
	fogColorR: number, fogColorG: number, fogColorB: number,
	fogDecayR: number, fogDecayG: number, fogDecayB: number,
	density: number, haze: number, glare: number, clockTime: number,
}
export type LevelPlacementSink = {
	applyPartTransform: ((partId: number, name: string, tx: number, ty: number, tz: number, m00: number, m01: number, m02: number, m10: number, m11: number, m12: number, m20: number, m21: number, m22: number, isBaked: boolean) -> ())?,
	bindTextureToPart: ((partId: number, imageHandle: RobloxRenderAdapter.EditableImageHandle, textureName: string) -> ())?,
	applyAtmosphere: ((atmo: AtmosphereDesc) -> ())?,
	clearActiveRealm: (() -> ())?,
}
export type LevelSpawnOptions = {
	maxBakedChunks: number?, maxPropInstances: number?, maxTextures: number?,
	includeAlphaDraws: boolean?, decodeLod0: boolean?, onBatchYield: (() -> ())?,
}
export type SwitchRealmOptions = LevelSpawnOptions & {
	stringsBank: FmodBankParser.ParsedStringsBank?, soundDefsText: string?,
	verifiedAudioAssets: { [string]: string }?, allowUnlistedRealm: boolean?,
}
export type LevelSpawnReport = {
	status: string, levelName: string, resourcesDeclaredMeshes: number,
	tgclObjectCount: number, tgclLevelMeshCount: number, tgclEnvNodeCount: number,
	tgclCameraKeyFrameCount: number, tgclPointLightCount: number,
	bakedChunkCount: number, bakedVertexCount: number, bakedTriangleCount: number,
	propMeshPartCount: number, propUniqueResourcesDecoded: number, propVertexCount: number, propTriangleCount: number,
	textureCount: number, texturePixelBytes: number, totalMeshParts: number, totalVertices: number, totalTriangles: number,
	dummyGeometryCount: number, customGpuShadersAvailable: boolean, shaderClassification: string,
	lightingApplied: boolean, cameraApplied: boolean, worldDigestFnv1a: number,
}
export type RealmSwitchResult = {
	ok: boolean, status: string, requestedRealm: string, canonicalRealm: string, packFile: string,
	teardownExecuted: boolean, report: LevelSpawnReport,
	cameraTrack: CameraSplineLocomotion.CameraTrack?, audioManifest: FmodBankParser.RealmAudioManifest?,
	portalCount: number, cameraGuideCount: number, dummyGeometryCount: number, unbackedAudioPlayerCount: number,
}

local FNV1A_OFFSET, FNV1A_PRIME = 0x811C9DC5, 0x01000193
local RobloxLevelSpawner = {}
RobloxLevelSpawner.CUSTOM_GPU_SHADERS_AVAILABLE = false
RobloxLevelSpawner.SHADER_CLASSIFICATION = "[TERBATAS]"
RobloxLevelSpawner.CANONICAL_REALM_PACKS = table.freeze({
	CandleSpace = "initial_part04.skyvfs", Dawn = "dawn_part00.skyvfs",
	Prairie_ButterflyFields = "prairie_part00.skyvfs", Rain = "rain_part00.skyvfs",
	Sunset = "sunset_part00.skyvfs", Dusk = "dusk_part00.skyvfs",
	Night = "night_part00.skyvfs", Storm = "storm_part00.skyvfs",
})
RobloxLevelSpawner.PORTAL_ALIAS_MAP = table.freeze({
	Prairie = "Prairie_ButterflyFields", Home = "CandleSpace", Aviary = "MainStreet",
	Valley = "Sunset", Wasteland = "Dusk", Vault = "Night", Eden = "Storm",
})

local function fnvByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
end
local function fnvU32(h: number, v: number): number
	return fnvByte(fnvByte(fnvByte(fnvByte(h, v), bit32.rshift(v, 8)), bit32.rshift(v, 16)), bit32.rshift(v, 24))
end
local function fnvStr(h: number, s: string): number
	local c = fnvU32(h, #s)
	for i = 1, #s do c = fnvByte(c, string.byte(s, i)) end
	return c
end
local function clamp01(v: number): number
	return if v < 0 then 0 elseif v > 1 then 1 else v
end
local function emptyReport(levelName: string, status: string): LevelSpawnReport
	return {
		status = status, levelName = levelName, resourcesDeclaredMeshes = 0, tgclObjectCount = 0, tgclLevelMeshCount = 0,
		tgclEnvNodeCount = 0, tgclCameraKeyFrameCount = 0, tgclPointLightCount = 0, bakedChunkCount = 0,
		bakedVertexCount = 0, bakedTriangleCount = 0, propMeshPartCount = 0, propUniqueResourcesDecoded = 0,
		propVertexCount = 0, propTriangleCount = 0, textureCount = 0, texturePixelBytes = 0, totalMeshParts = 0,
		totalVertices = 0, totalTriangles = 0, dummyGeometryCount = 0, customGpuShadersAvailable = false,
		shaderClassification = "[TERBATAS]", lightingApplied = false, cameraApplied = false, worldDigestFnv1a = FNV1A_OFFSET,
	}
end

function RobloxLevelSpawner.resolvePortalTargetRealm(requestedName: string): (string?, string?)
	if #requestedName == 0 then return nil, nil end
	local canon = RobloxLevelSpawner.PORTAL_ALIAS_MAP[requestedName] or requestedName
	local pack = RobloxLevelSpawner.CANONICAL_REALM_PACKS[canon]
	if pack == nil then return nil, nil end
	return canon, pack
end

function RobloxLevelSpawner.unloadActiveRealm(renderSink: RobloxRenderAdapter.RobloxRenderSink, placementSink: LevelPlacementSink?): boolean
	if placementSink ~= nil and placementSink.clearActiveRealm ~= nil then placementSink.clearActiveRealm() end
	if renderSink.reset ~= nil then renderSink.reset() end
	return true
end

function RobloxLevelSpawner.parseResourcesLuaMeshNames(resBuf: buffer): { string }
	local txt, names, seen, pos, len = buffer.tostring(resBuf), {} :: { string }, {} :: { [string]: boolean }, 1, buffer.len(resBuf)
	while pos <= len do
		local found = string.find(txt, 'resource "Mesh" "', pos, true)
		if found == nil then break end
		local nameEnd = string.find(txt, '"', found + 17, true)
		if nameEnd == nil then break end
		local name = string.sub(txt, found + 17, nameEnd - 1)
		if #name > 0 and not seen[name] then seen[name] = true; table.insert(names, name) end
		pos = nameEnd + 1
	end
	return names
end

local function uploadGeometry(
	renderSink: RobloxRenderAdapter.RobloxRenderSink, posBuf: buffer, normBuf: buffer, uvBuf: buffer, idxBuf: buffer,
	vCount: number, triCount: number, idxU32: boolean, pipeId: number, alphaMode: string
): number
	local em, vIds: { number } = renderSink.createEditableMesh(), table.create(vCount)
	for v = 0, vCount - 1 do
		local pOff, uOff = v * 12, v * 8
		vIds[v + 1] = renderSink.addVertex(em, buffer.readf32(posBuf, pOff), buffer.readf32(posBuf, pOff + 4), buffer.readf32(posBuf, pOff + 8))
		renderSink.addNormal(em, buffer.readf32(normBuf, pOff), buffer.readf32(normBuf, pOff + 4), buffer.readf32(normBuf, pOff + 8))
		renderSink.addUV(em, buffer.readf32(uvBuf, uOff), buffer.readf32(uvBuf, uOff + 4))
	end
	for t = 0, triCount - 1 do
		local i0: number, i1: number, i2: number
		if idxU32 then
			local b = t * 12
			i0, i1, i2 = buffer.readu32(idxBuf, b), buffer.readu32(idxBuf, b + 4), buffer.readu32(idxBuf, b + 8)
		else
			local b = t * 6
			i0, i1, i2 = buffer.readu16(idxBuf, b), buffer.readu16(idxBuf, b + 2), buffer.readu16(idxBuf, b + 4)
		end
		renderSink.addTriangle(em, vIds[i0 + 1], vIds[i1 + 1], vIds[i2 + 1])
	end
	local pid = renderSink.finalizeMeshPart(em, {
		shaderModuleId = 0, pipelineId = pipeId, normalMapConvention = "OpenGL_+Y", alphaMode = alphaMode,
		colorTintR = 1.0, colorTintG = 1.0, colorTintB = 1.0, customGpuShadersAvailable = false, shaderClassification = "[TERBATAS]",
	})
	renderSink.destroyEditableMesh(em)
	return pid
end

local function spawnLevelInternal(
	levelName: string, vfs: VfsProvider, renderSink: RobloxRenderAdapter.RobloxRenderSink,
	placementSink: LevelPlacementSink?, options: LevelSpawnOptions?
): (LevelSpawnReport, LevelTgclParser.DecodedTgclLevel?)
	local objBuf = vfs.readFile("Data/Levels/" .. levelName .. "/Objects.level.bin")
	local bakedBuf = vfs.readFile("Data/Levels/" .. levelName .. "/BstBaked.meshes")
	local resBuf = vfs.readFile("Data/Levels/" .. levelName .. "/Resources.lua")
	if objBuf == nil and bakedBuf == nil then return emptyReport(levelName, "EMPTY_VFS_FAIL_CLOSED"), nil end

	local maxBaked = if options ~= nil and options.maxBakedChunks ~= nil then options.maxBakedChunks else 256
	local maxProps = if options ~= nil and options.maxPropInstances ~= nil then options.maxPropInstances else 64
	local maxTex = if options ~= nil and options.maxTextures ~= nil then options.maxTextures else 16
	local incAlpha = if options ~= nil and options.includeAlphaDraws ~= nil then options.includeAlphaDraws else true
	local decLod0 = if options ~= nil and options.decodeLod0 ~= nil then options.decodeLod0 else true
	local onYield = if options ~= nil then options.onBatchYield else nil
	local resMeshes = if resBuf ~= nil then #RobloxLevelSpawner.parseResourcesLuaMeshNames(resBuf) else 0
	local h = fnvU32(fnvStr(FNV1A_OFFSET, levelName), resMeshes)
	local tgcl: LevelTgclParser.DecodedTgclLevel?, lvl0: LevelLvl0Parser.DecodedLvl0Level? = nil, nil
	if objBuf ~= nil then local p = LevelTgclParser.parse(objBuf); tgcl, h = p, fnvU32(h, p.digestFnv1a) end
	if bakedBuf ~= nil then
		local p = LevelLvl0Parser.parse(bakedBuf, { maxVerticesPerChunk = RobloxRenderAdapter.MAX_EDITABLE_MESH_VERTICES, maxTrianglesPerChunk = RobloxRenderAdapter.MAX_EDITABLE_MESH_TRIANGLES, decodeLod0 = decLod0 })
		lvl0, h = p, fnvU32(h, p.digestFnv1a)
	end

	local firstPartId, bakedChunks, bakedVerts, bakedTris = 0, 0, 0, 0
	if lvl0 ~= nil then
		for i = 1, #lvl0.chunks do
			if bakedChunks >= maxBaked then break end
			local ch = lvl0.chunks[i]
			if incAlpha or not ch.isAlpha then
				local pid = uploadGeometry(renderSink, ch.positionsBuffer, ch.normalsBuffer, ch.uvsBuffer, ch.indicesBuffer, ch.vertexCount, ch.triangleCount, false, if ch.isAlpha then 2 else 1, if ch.isAlpha then "Transparency" else "Overlay")
				if firstPartId == 0 then firstPartId = pid end
				if placementSink ~= nil and placementSink.applyPartTransform ~= nil then
					placementSink.applyPartTransform(pid, string.format("%s_BakedGeo_%02d", levelName, ch.chunkIndex), 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, true)
				end
				bakedChunks, bakedVerts, bakedTris, h = bakedChunks + 1, bakedVerts + ch.vertexCount, bakedTris + ch.triangleCount, fnvU32(h, ch.digestFnv1a)
				if onYield ~= nil then onYield() end
			end
		end
	end

	local propParts, propUnique, propVerts, propTris = 0, 0, 0, 0
	local meshCache: { [string]: MeshDecoder.DecodedSkyMesh? }, missCache: { [string]: boolean } = {}, {}
	if tgcl ~= nil and maxProps > 0 then
		for i = 1, #tgcl.levelMeshes do
			if propParts >= maxProps then break end
			local lm = tgcl.levelMeshes[i]
			if lm.render and not lm.isInvisibleColliderOnly and #lm.resourceName > 0 then
				local rn = lm.resourceName
				local cached = meshCache[rn]
				if cached == nil and not missCache[rn] then
					local mbuf = vfs.readFile("Data/Meshes/Bin/" .. rn .. ".mesh")
					if mbuf ~= nil then
						local ok, dec = pcall(MeshDecoder.decodeSkyMeshV32, mbuf, RobloxRenderAdapter.MAX_EDITABLE_MESH_VERTICES, RobloxRenderAdapter.MAX_EDITABLE_MESH_TRIANGLES)
						if ok and dec ~= nil then cached, meshCache[rn], propUnique = dec, dec, propUnique + 1 else missCache[rn] = true end
					else missCache[rn] = true end
				end
				if cached ~= nil then
					local pid = uploadGeometry(renderSink, cached.positionsBuffer, cached.normalsBuffer, cached.uvsBuffer, cached.indicesBuffer, cached.vertexCount, cached.triangleCount, cached.indexIsU32, 3, "Overlay")
					if firstPartId == 0 then firstPartId = pid end
					if placementSink ~= nil and placementSink.applyPartTransform ~= nil then
						placementSink.applyPartTransform(pid, lm.name .. "_" .. rn, lm.tx, lm.ty, lm.tz, lm.m00, lm.m01, lm.m02, lm.m10, lm.m11, lm.m12, lm.m20, lm.m21, lm.m22, false)
					end
					propParts, propVerts, propTris = propParts + 1, propVerts + cached.vertexCount, propTris + cached.triangleCount
					h = fnvU32(fnvU32(fnvU32(fnvU32(h, cached.geometryDigestFnv1a), Float754.f32ToBits(lm.tx)), Float754.f32ToBits(lm.ty)), Float754.f32ToBits(lm.tz))
					if onYield ~= nil then onYield() end
				end
			end
		end
	end

	local texCount, texBytes, candTex: { { name: string, path: string } }, seenTex: { [string]: boolean } = 0, 0, {}, {}
	if tgcl ~= nil then
		for i = 1, #tgcl.textureRefs do
			local tn, kp = tgcl.textureRefs[i], "Data/Images/Bin/ETC2/" .. tgcl.textureRefs[i] .. ".ktx"
			if not seenTex[kp] and vfs.hasFile(kp) then seenTex[kp] = true; table.insert(candTex, { name = tn, path = kp }) end
		end
	end
	if #candTex == 0 and vfs.hasFile("Data/Images/Bin/ETC2/StarBlue75.ktx") then table.insert(candTex, { name = "StarBlue75", path = "Data/Images/Bin/ETC2/StarBlue75.ktx" }) end
	for i = 1, #candTex do
		if texCount >= maxTex then break end
		local item = candTex[i]
		local kbuf = vfs.readFile(item.path)
		if kbuf ~= nil then
			local ok, ei, dec = pcall(RobloxRenderAdapter.uploadKtxTexture, renderSink, kbuf, true)
			if ok and ei ~= nil and dec ~= nil then
				if placementSink ~= nil and placementSink.bindTextureToPart ~= nil and firstPartId > 0 then placementSink.bindTextureToPart(firstPartId, ei, item.name) end
				renderSink.destroyEditableImage(ei)
				texCount, texBytes, h = texCount + 1, texBytes + dec.width * dec.height * 4, fnvU32(fnvStr(h, item.name), dec.pixelDigestFnv1a)
			end
		end
	end

	local lightingApplied, cameraApplied = false, false
	if tgcl ~= nil and #tgcl.envNodes > 0 then
		local env = tgcl.envNodes[1]
		for i = 1, #tgcl.envNodes do if tgcl.envNodes[i].enabled then env = tgcl.envNodes[i]; break end end
		local r, g, b = clamp01(env.fogTopR), clamp01(env.fogTopG), clamp01(env.fogTopB)
		renderSink.applyLighting({ clearColorR = r, clearColorG = g, clearColorB = b, clearColorA = 1.0, clearDepth = 1.0 })
		if placementSink ~= nil and placementSink.applyAtmosphere ~= nil then
			placementSink.applyAtmosphere({
				levelName = levelName, ambientR = clamp01(env.tintBotR), ambientG = clamp01(env.tintBotG), ambientB = clamp01(env.tintBotB),
				outdoorAmbientR = clamp01(env.fogMidR), outdoorAmbientG = clamp01(env.fogMidG), outdoorAmbientB = clamp01(env.fogMidB),
				colorShiftTopR = r, colorShiftTopG = g, colorShiftTopB = b, fogColorR = clamp01(env.fogMidR), fogColorG = clamp01(env.fogMidG), fogColorB = clamp01(env.fogMidB),
				fogDecayR = clamp01(env.tintBotR), fogDecayG = clamp01(env.tintBotG), fogDecayB = clamp01(env.tintBotB),
				density = 0.25, haze = 1.25, glare = 0.2, clockTime = 6.5 + clamp01(env.sunAngleY / 90.0) * 6.0,
			})
		end
		lightingApplied, h = true, fnvU32(fnvU32(fnvU32(h, Float754.f32ToBits(r)), Float754.f32ToBits(g)), Float754.f32ToBits(b))
	end
	if tgcl ~= nil and #tgcl.cameraKeyFrames > 0 then
		local cam = tgcl.cameraKeyFrames[1]
		renderSink.applyCamera({ viewportWidth = 1280, viewportHeight = 720, minDepth = 0.0, maxDepth = 1.0, cframeComponents = { cam.tx, cam.ty, cam.tz, cam.m00, cam.m01, cam.m02, cam.m10, cam.m11, cam.m12, cam.m20, cam.m21, cam.m22 }, fieldOfViewDeg = if cam.fov > 10 and cam.fov < 120 then cam.fov else 65.0 })
		cameraApplied, h = true, fnvU32(fnvU32(fnvU32(h, Float754.f32ToBits(cam.tx)), Float754.f32ToBits(cam.ty)), Float754.f32ToBits(cam.tz))
	elseif lvl0 ~= nil then
		renderSink.applyCamera({ viewportWidth = 1280, viewportHeight = 720, minDepth = 0.0, maxDepth = 1.0, cframeComponents = { (lvl0.worldMinX + lvl0.worldMaxX) * 0.5, (lvl0.worldMinY + lvl0.worldMaxY) * 0.5, (lvl0.worldMinZ + lvl0.worldMaxZ) * 0.5, 1, 0, 0, 0, 1, 0, 0, 0, 1 }, fieldOfViewDeg = 70.0 })
		cameraApplied = true
	end

	return {
		status = "OK", levelName = levelName, resourcesDeclaredMeshes = resMeshes,
		tgclObjectCount = if tgcl ~= nil then tgcl.objectCount else 0, tgclLevelMeshCount = if tgcl ~= nil then #tgcl.levelMeshes else 0,
		tgclEnvNodeCount = if tgcl ~= nil then #tgcl.envNodes else 0, tgclCameraKeyFrameCount = if tgcl ~= nil then #tgcl.cameraKeyFrames else 0,
		tgclPointLightCount = if tgcl ~= nil then tgcl.pointLightCount else 0,
		bakedChunkCount = bakedChunks, bakedVertexCount = bakedVerts, bakedTriangleCount = bakedTris,
		propMeshPartCount = propParts, propUniqueResourcesDecoded = propUnique, propVertexCount = propVerts, propTriangleCount = propTris,
		textureCount = texCount, texturePixelBytes = texBytes, totalMeshParts = bakedChunks + propParts,
		totalVertices = bakedVerts + propVerts, totalTriangles = bakedTris + propTris,
		dummyGeometryCount = 0, customGpuShadersAvailable = false, shaderClassification = "[TERBATAS]",
		lightingApplied = lightingApplied, cameraApplied = cameraApplied, worldDigestFnv1a = h,
	}, tgcl
end

function RobloxLevelSpawner.spawnLevel(levelName: string, vfs: VfsProvider, renderSink: RobloxRenderAdapter.RobloxRenderSink, placementSink: LevelPlacementSink?, options: LevelSpawnOptions?): LevelSpawnReport
	local rep = spawnLevelInternal(levelName, vfs, renderSink, placementSink, options)
	return rep
end
RobloxLevelSpawner.spawnLevelFromVfs = RobloxLevelSpawner.spawnLevel

function RobloxLevelSpawner.switchRealm(
	targetRealm: string, vfs: VfsProvider, renderSink: RobloxRenderAdapter.RobloxRenderSink,
	placementSink: LevelPlacementSink?, options: SwitchRealmOptions?
): RealmSwitchResult
	local resolvedCanon, resolvedPack = RobloxLevelSpawner.resolvePortalTargetRealm(targetRealm)
	local canonName: string, packName: string
	if resolvedCanon ~= nil and resolvedPack ~= nil then
		canonName, packName = resolvedCanon, resolvedPack
	elseif options ~= nil and options.allowUnlistedRealm == true and #targetRealm > 0 then
		canonName, packName = targetRealm, ""
	else
		return {
			ok = false, status = "ERR_REALM_NOT_ALLOWLISTED", requestedRealm = targetRealm, canonicalRealm = "", packFile = "",
			teardownExecuted = false, report = emptyReport(targetRealm, "ERR_REALM_NOT_ALLOWLISTED"),
			cameraTrack = nil, audioManifest = nil, portalCount = 0, cameraGuideCount = 0, dummyGeometryCount = 0, unbackedAudioPlayerCount = 0,
		}
	end
	local teardownOk = RobloxLevelSpawner.unloadActiveRealm(renderSink, placementSink)
	local rep, tgcl = spawnLevelInternal(canonName, vfs, renderSink, placementSink, options)
	local track: CameraSplineLocomotion.CameraTrack?, audioMan: FmodBankParser.RealmAudioManifest? = nil, nil
	if tgcl ~= nil then
		if #tgcl.cameraKeyFrames > 0 or #tgcl.cameraGuides > 0 then
			track = CameraSplineLocomotion.buildTrackFromTgcl(tgcl)
			if not rep.cameraApplied and track ~= nil then
				local p0 = CameraSplineLocomotion.evaluateCameraSpline(track, 0.0)
				renderSink.applyCamera({ viewportWidth = 1280, viewportHeight = 720, minDepth = 0.0, maxDepth = 1.0, cframeComponents = p0.cframeComponents, fieldOfViewDeg = p0.fieldOfViewDeg })
				rep.cameraApplied = true
			end
		end
		local sBank = if options ~= nil then options.stringsBank else nil
		if sBank == nil then
			local sbBuf = vfs.readFile("Data/Audio/Fmod/fmodandroid/MasterBankGold.strings.bank")
			if sbBuf ~= nil then local okSb, parsedSb = pcall(FmodBankParser.parseStringsBankText, sbBuf); if okSb then sBank = parsedSb end end
		end
		local sDefs = if options ~= nil then options.soundDefsText else nil
		if sDefs == nil then
			local sdBuf = vfs.readFile("Data/Resources/SoundDefs.lua")
			if sdBuf ~= nil then sDefs = buffer.tostring(sdBuf) end
		end
		audioMan = FmodBankParser.resolveRealmAudioManifest(tgcl.soundDescriptors, sBank, sDefs, if options ~= nil then options.verifiedAudioAssets else nil)
	end
	return {
		ok = rep.status == "OK", status = rep.status, requestedRealm = targetRealm, canonicalRealm = canonName, packFile = packName,
		teardownExecuted = teardownOk, report = rep, cameraTrack = track, audioManifest = audioMan,
		portalCount = if tgcl ~= nil then #tgcl.portals else 0, cameraGuideCount = if tgcl ~= nil then #tgcl.cameraGuides else 0,
		dummyGeometryCount = 0, unbackedAudioPlayerCount = 0,
	}
end

return RobloxLevelSpawner
