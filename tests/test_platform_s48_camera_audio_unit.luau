--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s48_camera_audio_unit.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 48 Phase 2 (`G-3`): Differential Unit Suite for:
	  1. `CameraSplineLocomotion` (`SLICE_07` smoothDamp3D, `SLICE_10` gate orthonormal basis,
	     `SLICE_11` mat3->quat, `SLICE_12` mat3 normalize, `SLICE_13` relative pose delta,
	     `SLICE_38` 0-ULP Bionic libm trig, Catmull-Rom + SLERP spline, free-fly locomotion).
	  2. `FmodBankParser` (`MasterBankGold.strings.bank`, binary `RIFF`/`FEV ` `.bank`, `FSB5` v1,
	     `resolveRealmAudioManifest` with `customFmodDspAvailable = false`, `0` unbacked `AudioPlayer`s).
	  3. Extended `LevelTgclParser` (`portals`, `cameraGuides`, `soundDescriptors`, `extendedDigestFnv1a`)
	     & `RobloxLevelSpawner` (`CANONICAL_REALM_PACKS`, `resolvePortalTargetRealm`, `unloadActiveRealm`,
	     `switchRealm` zero-leak teardown & fail-closed negative proofs).
]]

local Float754 = require("../src/vm/float754")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local CameraSplineLocomotion = require("../src/platform/camera_spline_locomotion")
local FmodBankParser = require("../src/platform/fmod_bank_parser")
local LevelTgclParser = require("../src/platform/level_tgcl_parser")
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

local function emitF32(v: number)
	emitU32(Float754.f32ToBits(v))
end

local function emitStr(s: string)
	emitU32(#s)
	table.insert(outParts, s)
end

local function emitQ128(q: { s0: number, s1: number, s2: number, s3: number })
	emitU32(q.s0)
	emitU32(q.s1)
	emitU32(q.s2)
	emitU32(q.s3)
end

local function emitPose(p: CameraSplineLocomotion.CameraPoseEval)
	for i = 1, 12 do
		emitF32(p.cframeComponents[i])
	end
	emitF32(p.focusX)
	emitF32(p.focusY)
	emitF32(p.focusZ)
	emitF32(p.fieldOfViewDeg)
	emitU32(p.segmentIndex)
end

local function hasSub(hay: string, needle: string): boolean
	return string.find(hay, needle, 1, true) ~= nil
end

-- =========================================================================
-- PART A: Pure-Core Kernel Cross-Check, Routing, Teardown & Negative Proofs
-- =========================================================================
emitTag("PARTA_ROUTING")
do
	local aliases = { "CandleSpace", "Home", "Dawn", "Prairie", "Prairie_ButterflyFields", "Rain", "Sunset", "Dusk", "Night", "Storm", "UnknownRealmXYZ" }
	for _, a in ipairs(aliases) do
		local c, pk = RobloxLevelSpawner.resolvePortalTargetRealm(a)
		emitStr(c or "<NIL>")
		emitStr(pk or "<NIL>")
	end
end

emitTag("PARTA_CORE_KERNELS")
do
	-- 1. SLICE_10 (`0x01291298`) gate orthonormal basis
	local b0, b1, b2 = CameraSplineLocomotion.buildForwardBasis(0.6, 0.2, -0.7745967)
	emitQ128(b0)
	emitQ128(b1)
	emitQ128(b2)

	-- 2. SLICE_07 (`0x0298454C`) + SLICE_38 (`sincosf`) free-fly locomotion (5 deterministic steps)
	local ff = CameraSplineLocomotion.createFreeFlyState(10.0, 25.0, -40.0, 0.35, -0.12, 68.0)
	local inputs: { CameraSplineLocomotion.FreeFlyInput } = {
		{ moveForward = 1.0, moveRight = 0.0, moveUp = 0.25, lookDeltaYaw = 0.05, lookDeltaPitch = -0.02, speedScale = 1.0 },
		{ moveForward = 1.0, moveRight = 0.5, moveUp = 0.0, lookDeltaYaw = 0.04, lookDeltaPitch = 0.01, speedScale = 1.25 },
		{ moveForward = 0.0, moveRight = -1.0, moveUp = 0.5, lookDeltaYaw = -0.08, lookDeltaPitch = 0.03, speedScale = 1.0 },
		{ moveForward = -0.5, moveRight = 0.25, moveUp = -0.25, lookDeltaYaw = 0.02, lookDeltaPitch = -0.01, speedScale = 0.75 },
		{ moveForward = 0.0, moveRight = 0.0, moveUp = 0.0, lookDeltaYaw = 0.0, lookDeltaPitch = 0.0, speedScale = 1.0 },
	}
	for _, inp in ipairs(inputs) do
		local pose = CameraSplineLocomotion.stepFreeFlyLocomotion(ff, inp, 1.0 / 60.0)
		emitPose(pose)
		emitF32(ff.vx)
		emitF32(ff.vy)
		emitF32(ff.vz)
	end

	-- 3. SLICE_12 (`0x012702FC`) + SLICE_11 (`0x00DEF8A0`) + SLICE_13 (`0x022B5A1C`) + Catmull-Rom/SLERP
	local synTgcl: LevelTgclParser.DecodedTgclLevel = {
		magic = "TGCL", version = 1, typeCount = 0, fieldDefCount = 0, objectCount = 3, refCount = 0,
		totalFileBytes = 0, exactEof = true, levelMeshes = {}, envNodes = {}, pointLightCount = 0, textureRefs = {},
		portals = {}, cameraGuides = {}, soundDescriptors = {}, digestFnv1a = 0, extendedDigestFnv1a = 0,
		cameraKeyFrames = {
			{ objectIndex = 0, name = "KF0", tx = 0.0, ty = 10.0, tz = 0.0, m00 = 1, m01 = 0, m02 = 0, m10 = 0, m11 = 1, m12 = 0, m20 = 0, m21 = 0, m22 = 1, fov = 60.0, panSpeed = 1.0, rollSpeed = 0.0, movingShakeForce = 0.0, idleShakeForce = 0.0, shakeSpeedMult = 1.0 },
			{ objectIndex = 1, name = "KF1", tx = 20.0, ty = 18.0, tz = -15.0, m00 = 0.8660254, m01 = 0, m02 = 0.5, m10 = 0, m11 = 1, m12 = 0, m20 = -0.5, m21 = 0, m22 = 0.8660254, fov = 72.0, panSpeed = 1.0, rollSpeed = 0.0, movingShakeForce = 0.0, idleShakeForce = 0.0, shakeSpeedMult = 1.0 },
			{ objectIndex = 2, name = "KF2", tx = 45.0, ty = 12.0, tz = -5.0, m00 = 0.5, m01 = 0, m02 = 0.8660254, m10 = 0, m11 = 1, m12 = 0, m20 = -0.8660254, m21 = 0, m22 = 0.5, fov = 64.0, panSpeed = 1.0, rollSpeed = 0.0, movingShakeForce = 0.0, idleShakeForce = 0.0, shakeSpeedMult = 1.0 },
		},
	}
	local trk = CameraSplineLocomotion.buildTrackFromTgcl(synTgcl)
	emitStr(trk.sourceKind)
	emitU32(#trk.nodes)
	emitU32(trk.digestFnv1a)
	for _, ts in ipairs({ 0.0, 1.5, 4.0, 6.25 }) do
		emitPose(CameraSplineLocomotion.evaluateCameraSpline(trk, ts, 4.0, 16.0))
	end
	local hasD, d0, d1, d2, d3 = CameraSplineLocomotion.computePoseDelta(trk.nodes[1], trk.nodes[2])
	emitU32(if hasD then 1 else 0)
	emitQ128(d0)
	emitQ128(d1)
	emitQ128(d2)
	emitQ128(d3)
end

emitTag("PARTA_NEGATIVES_AND_TEARDOWN")
do
	-- Empty spline guard
	local okEmptyTrk, errEmptyTrk = pcall(CameraSplineLocomotion.evaluateCameraSpline, { sourceKind = "None", nodes = {}, digestFnv1a = 0 }, 0.0)
	assert((not okEmptyTrk) and hasSub(tostring(errEmptyTrk), "ERR_EMPTY_CAMERA_TRACK"), "Expected empty track error")
	emitU32(1)

	-- Non-finite spline time & locomotion dt guards
	local dummyTrack: CameraSplineLocomotion.CameraTrack = {
		sourceKind = "CameraGuide", digestFnv1a = 0,
		nodes = { { name = "N0", px = 0, py = 0, pz = 0, qx = 0, qy = 0, qz = 0, qw = 1, fov = 65, panSpeed = 0, rollSpeed = 0 } },
	}
	local okNanT, errNanT = pcall(CameraSplineLocomotion.evaluateCameraSpline, dummyTrack, 0 / 0)
	assert((not okNanT) and hasSub(tostring(errNanT), "FAIL_CLOSED_CAMERA_NONFINITE_TIME"), "Expected nonfinite time trap")
	local ff0 = CameraSplineLocomotion.createFreeFlyState(0, 0, 0, 0, 0, 65)
	local okNanDt, errNanDt = pcall(CameraSplineLocomotion.stepFreeFlyLocomotion, ff0, { moveForward = 0, moveRight = 0, moveUp = 0, lookDeltaYaw = 0, lookDeltaPitch = 0 }, math.huge)
	assert((not okNanDt) and hasSub(tostring(errNanDt), "FAIL_CLOSED_LOCOMOTION_NONFINITE_DT"), "Expected nonfinite dt trap")
	emitU32(1)

	-- Corrupt RIFF / truncated FMT / invalid strings.bank
	local okBadRiff, errBadRiff = pcall(FmodBankParser.parseRiffFevBank, buffer.fromstring("NOT_A_RIFF_BANK"))
	assert((not okBadRiff) and hasSub(tostring(errBadRiff), "ERR_NOT_RIFF_FEV_BANK"), "Expected ERR_NOT_RIFF_FEV_BANK")
	local truncBuf = buffer.create(20)
	buffer.writestring(truncBuf, 0, "RIFF")
	buffer.writeu32(truncBuf, 4, 64)
	buffer.writestring(truncBuf, 8, "FEV ")
	buffer.writestring(truncBuf, 12, "FMT ")
	buffer.writeu32(truncBuf, 16, 16)
	local okTrunc, errTrunc = pcall(FmodBankParser.parseRiffFevBank, truncBuf)
	assert((not okTrunc) and hasSub(tostring(errTrunc), "ERR_TRUNCATED_CHUNK"), "Expected ERR_TRUNCATED_CHUNK")
	local okBadStr, errBadStr = pcall(FmodBankParser.parseStringsBankText, buffer.fromstring("garbage line without uuid\n"))
	assert((not okBadStr) and hasSub(tostring(errBadStr), "ERR_INVALID_STRINGS_BANK"), "Expected ERR_INVALID_STRINGS_BANK")
	emitU32(1)

	-- Fail-closed unknown realm & empty VFS switchRealm + zero-leak unloadActiveRealm
	local hs = RobloxRenderAdapter.newHeadlessSink()
	local emptyVfs: RobloxLevelSpawner.VfsProvider = {
		readFile = function(_p: string): buffer? return nil end,
		hasFile = function(_p: string): boolean return false end,
	}
	local badSw = RobloxLevelSpawner.switchRealm("InvalidRealm404", emptyVfs, hs.sink, nil, nil)
	assert((not badSw.ok) and badSw.status == "ERR_REALM_NOT_ALLOWLISTED" and badSw.dummyGeometryCount == 0 and badSw.unbackedAudioPlayerCount == 0)
	emitStr(badSw.status)

	local emptySw = RobloxLevelSpawner.switchRealm("CandleSpace", emptyVfs, hs.sink, nil, nil)
	assert((not emptySw.ok) and emptySw.status == "EMPTY_VFS_FAIL_CLOSED" and emptySw.report.totalMeshParts == 0 and hs.meshCount == 0 and hs.imageCount == 0)
	emitStr(emptySw.status)

	-- Zero-leak teardown proof
	local trackedParts = 0
	local clearCalls = 0
	local em = hs.sink.createEditableMesh()
	local v1 = hs.sink.addVertex(em, 0, 0, 0)
	local v2 = hs.sink.addVertex(em, 1, 0, 0)
	local v3 = hs.sink.addVertex(em, 0, 1, 0)
	hs.sink.addTriangle(em, v1, v2, v3)
	hs.sink.finalizeMeshPart(em, { shaderModuleId = 0, pipelineId = 1, normalMapConvention = "OpenGL_+Y", alphaMode = "Overlay", colorTintR = 1, colorTintG = 1, colorTintB = 1, customGpuShadersAvailable = false, shaderClassification = "[TERBATAS]" })
	hs.sink.destroyEditableMesh(em)
	trackedParts = 1
	assert(hs.meshCount == 1 and hs.drawBatchCount == 1)
	local okUnload = RobloxLevelSpawner.unloadActiveRealm(hs.sink, {
		clearActiveRealm = function()
			trackedParts = 0
			clearCalls += 1
		end,
	})
	assert(okUnload and clearCalls == 1 and trackedParts == 0 and hs.meshCount == 0 and hs.imageCount == 0 and hs.drawBatchCount == 0 and hs.totalVertices == 0 and hs.totalTriangles == 0)
	emitU32(clearCalls)
	emitU32(hs.meshCount)
	emitU32(hs.imageCount)
end

-- =========================================================================
-- PART B: Live Unmodified Sky 0.35.2 Audio Banks & CandleSpace/Dawn Payloads
-- (Injected transiently by tools/verify_platform_s48_camera_audio_unit.py;
--  nil in standalone CI mode.)
-- =========================================================================
local __S48_CAMERA_AUDIO_LIVE_PACK_BUF: buffer? = nil

if __S48_CAMERA_AUDIO_LIVE_PACK_BUF ~= nil then
	emitTag("PARTB_REAL_ASSETS")
	local vfsSt = Vfs.new()
	local mount = AssetVfsLoader.parseAndMountPack(vfsSt, __S48_CAMERA_AUDIO_LIVE_PACK_BUF)
	emitU32(mount.entryCount)
	emitU32(mount.manifestDigestFnv1a)

	local function getFile(path: string): buffer
		local norm = Vfs.normalizePath(path)
		assert(norm ~= nil, "Bad VFS path: " .. path)
		local rec = vfsSt.files[norm]
		assert(rec ~= nil, "Missing staged real asset: " .. path)
		return rec.data
	end

	-- 1. Real MasterBankGold.strings.bank (498,545 B -> 5,898 entries)
	emitTag("FMOD_STRINGS")
	local sb = FmodBankParser.parseStringsBankText(getFile("Data/Audio/Fmod/fmodandroid/MasterBankGold.strings.bank"))
	assert(sb.entryCount == 5898, "Expected 5898 strings.bank entries")
	emitU32(sb.entryCount)
	emitU32(sb.eventCount)
	emitU32(sb.busCount)
	emitU32(sb.vcaCount)
	emitU32(sb.snapshotCount)
	emitU32(sb.digestFnv1a)

	-- 2. Real binary RIFF/FEV .bank containers + FSB5 header slice
	emitTag("FMOD_RIFF_BANKS")
	for _, bpath in ipairs({
		"Data/Audio/Fmod/fmodandroid/MasterBank.bank",
		"Data/Audio/Fmod/fmodandroid/Music_Dawn.bank",
		"Data/Audio/Fmod/fmodandroid/Music_Dawn.streams.bank",
	}) do
		local b = FmodBankParser.parseRiffFevBank(getFile(bpath))
		assert(b.fileVersion == 142 and b.compatVersion == 140 and b.hasProjList and b.hasBnki)
		emitU32(b.riffSize)
		emitU32(b.fileVersion)
		emitU32(b.compatVersion)
		emitStr(b.bankGuidHex)
		if b.fsb5 ~= nil then
			emitU32(1)
			emitU32(b.fsb5.version)
			emitU32(b.fsb5.numSamples)
			emitU32(b.fsb5.mode)
			emitStr(b.fsb5.modeName)
		else
			emitU32(0)
		end
		emitU32(b.digestFnv1a)
	end

	-- 3. Real CandleSpace & Dawn TGCL extended descriptors + CameraSpline + AudioManifest + switchRealm teardown
	local soundDefsTxt = buffer.tostring(getFile("Data/Resources/SoundDefs.lua"))
	local vfsProv: RobloxLevelSpawner.VfsProvider = {
		readFile = function(p: string): buffer?
			local norm = Vfs.normalizePath(p)
			if norm == nil then return nil end
			local rec = vfsSt.files[norm]
			return if rec ~= nil then rec.data else nil
		end,
		hasFile = function(p: string): boolean
			local norm = Vfs.normalizePath(p)
			return norm ~= nil and vfsSt.files[norm] ~= nil
		end,
	}

	local hsLive = RobloxRenderAdapter.newHeadlessSink()
	local liveClearCount = 0
	local placeSink: RobloxLevelSpawner.LevelPlacementSink = {
		clearActiveRealm = function()
			liveClearCount += 1
		end,
	}

	for _, rname in ipairs({ "CandleSpace", "Dawn" }) do
		emitTag("REALM_" .. rname)
		local tgcl = LevelTgclParser.parse(getFile("Data/Levels/" .. rname .. "/Objects.level.bin"))
		emitU32(tgcl.objectCount)
		emitU32(#tgcl.cameraKeyFrames)
		emitU32(#tgcl.cameraGuides)
		emitU32(#tgcl.portals)
		emitU32(#tgcl.soundDescriptors)
		emitU32(tgcl.digestFnv1a)
		emitU32(tgcl.extendedDigestFnv1a)

		local sw = RobloxLevelSpawner.switchRealm(rname, vfsProv, hsLive.sink, placeSink, {
			maxBakedChunks = 0,
			maxPropInstances = 0,
			maxTextures = 2,
			stringsBank = sb,
			soundDefsText = soundDefsTxt,
		})
		assert(sw.ok and sw.teardownExecuted and sw.dummyGeometryCount == 0 and sw.unbackedAudioPlayerCount == 0)
		assert(sw.cameraTrack ~= nil and sw.audioManifest ~= nil)
		assert(not sw.audioManifest.customFmodDspAvailable and sw.audioManifest.playableRobloxAssetCount == 0 and sw.audioManifest.unbackedAudioPlayerCount == 0)
		emitU32(liveClearCount)
		emitU32(sw.cameraTrack.digestFnv1a)
		for _, ts in ipairs({ 0.0, 2.0, 7.5, 19.25 }) do
			emitPose(CameraSplineLocomotion.evaluateCameraSpline(sw.cameraTrack, ts, 4.0, 16.0))
		end
		emitU32(sw.audioManifest.descriptorCount)
		emitU32(sw.audioManifest.resolvedGuidCount)
		emitU32(#sw.audioManifest.declaredBankFiles)
		emitU32(sw.audioManifest.playableRobloxAssetCount)
		emitU32(sw.audioManifest.unbackedAudioPlayerCount)
		emitU32(sw.audioManifest.digestFnv1a)
	end
else
	emitTag("PARTB_STANDALONE_CI_SKIP")
	emitU32(0)
end

emitTag("S48_CAM_AUD_UNIT_DONE")
return buffer.fromstring(table.concat(outParts))
