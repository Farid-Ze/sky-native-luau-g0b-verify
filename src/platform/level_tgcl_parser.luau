--!strict
--!native
--!optimize 2

--[[
	src/platform/level_tgcl_parser.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Deterministic pure-Luau parser for unmodified *Sky* `0.35.2` `TGCL` v1 (`Objects.level.bin`)
	binary level graphs, matching `libBootloader.so` `0x018EDD20` / `0x018F1C5C` / `0x018ED178` /
	`0x018F0D54` exactly:
	  - `44 B` header (`<11I`): `magic=0x4C434754` ("TGCL"), `version=1`, `typeCount`,
	    `fieldDefCount`, `objectCount`, `refCount`, `typeOff=0x2C`, `fieldDefOff`, `strOff`,
	    `blobOff`, `totalFileBytes == buffer.len(buf)`.
	  - `TypeDef` (`12 B` `<3I`): `(classNameStrOff, fieldStart, fieldCount)`.
	  - `FieldDef` (`16 B` `<4I`): `(kind, fieldNameStrOff, byteSize, subtypeIdx)`.
	    - `kind == 0`: raw POD (`byteSize` bytes; `transform` is 64-byte col-major 4x4 `f32`).
	    - `kind == 1`: inline NUL-terminated UTF-8 string (`resourceName`, `shaderName`, `texValue`).
	    - `kind == 2`: 4-byte `i32` object reference (`-1` = null; increments `refsSeen`).
	    - `kind == 3`: `u32 count` + `count` items (`subtypeIdx == 0xFFFFFFFF` => `i32` object refs,
	      else recursive `TypeDef[subtypeIdx]` structs).
	  - Exact EOF (`cur == totalFileBytes`) and exact ref-count (`refsSeen == refCount`) fail-closed
	    invariants plus IEEE-754 finite-float validation on every `transform` / `EnvNode` / `CameraKeyFrame`.

	Permanent Scenario B Lock:
	  - ZERO placeholder/synthetic objects, ZERO Roblox globals, ZERO `task.*`, ZERO host `math.*`.
]]

local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")

export type PlacedLevelMesh = {
	objectIndex: number,
	name: string,
	resourceName: string,
	shaderName: string,
	baked: boolean,
	render: boolean,
	enabled: boolean,
	isInvisibleColliderOnly: boolean,
	tx: number,
	ty: number,
	tz: number,
	m00: number,
	m01: number,
	m02: number,
	m10: number,
	m11: number,
	m12: number,
	m20: number,
	m21: number,
	m22: number,
}

export type ParsedEnvNode = {
	objectIndex: number,
	name: string,
	enabled: boolean,
	tintBotR: number,
	tintBotG: number,
	tintBotB: number,
	fogTopR: number,
	fogTopG: number,
	fogTopB: number,
	fogMidR: number,
	fogMidG: number,
	fogMidB: number,
	sunAngleXZ: number,
	sunAngleY: number,
	sunInt: number,
	exposure: number,
	cheapFogNear: number,
	cheapFogFar: number,
}

export type ParsedCameraKeyFrame = {
	objectIndex: number,
	name: string,
	tx: number,
	ty: number,
	tz: number,
	m00: number,
	m01: number,
	m02: number,
	m10: number,
	m11: number,
	m12: number,
	m20: number,
	m21: number,
	m22: number,
	fov: number,
	panSpeed: number,
	rollSpeed: number,
	movingShakeForce: number,
	idleShakeForce: number,
	shakeSpeedMult: number,
}

export type ParsedPortal = {
	objectIndex: number,
	kind: string,
	name: string,
	targetLevelName: string,
	resourceBundle: string,
	enabled: boolean,
	visualOnly: boolean,
	tx: number,
	ty: number,
	tz: number,
	m00: number,
	m01: number,
	m02: number,
	m10: number,
	m11: number,
	m12: number,
	m20: number,
	m21: number,
	m22: number,
}

export type ParsedCameraGuide = {
	objectIndex: number,
	name: string,
	enabled: boolean,
	posX: number,
	posY: number,
	posZ: number,
	quatX: number,
	quatY: number,
	quatZ: number,
	quatW: number,
	fov: number,
	snappiness: number,
	range: number,
}

export type ParsedSoundDescriptor = {
	objectIndex: number,
	kind: string,
	name: string,
	soundPath: string,
	volume: number,
	pitch: number,
	minDist: number,
	maxDist: number,
	is3d: boolean,
	autoPlay: boolean,
	tx: number,
	ty: number,
	tz: number,
}

export type DecodedTgclLevel = {
	magic: string,
	version: number,
	typeCount: number,
	fieldDefCount: number,
	objectCount: number,
	refCount: number,
	totalFileBytes: number,
	exactEof: boolean,
	levelMeshes: { PlacedLevelMesh },
	envNodes: { ParsedEnvNode },
	cameraKeyFrames: { ParsedCameraKeyFrame },
	portals: { ParsedPortal },
	cameraGuides: { ParsedCameraGuide },
	soundDescriptors: { ParsedSoundDescriptor },
	pointLightCount: number,
	textureRefs: { string },
	digestFnv1a: number,
	extendedDigestFnv1a: number,
}

local TGCL_MAGIC_LE = 0x4C434754 -- "TGCL"
local TGCL_HEADER_BYTES = 44
local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193
local MAX_RECURSION_DEPTH = 32

-- Precomputed field action tags to avoid string comparisons in hot blob traversal
local TAG_NONE = 0
local TAG_TRANSFORM = 1
local TAG_RESOURCE_NAME = 2
local TAG_SHADER_NAME = 3
local TAG_BAKED = 4
local TAG_RENDER = 5
local TAG_ENABLED = 6
local TAG_COLLIDER_ONLY = 7
local TAG_TEX_VALUE = 8
local TAG_ENV_TINT_BOT = 9
local TAG_ENV_FOG_TOP = 10
local TAG_ENV_FOG_MID = 11
local TAG_ENV_SUN_XZ = 12
local TAG_ENV_SUN_Y = 13
local TAG_ENV_SUN_INT = 14
local TAG_ENV_EXPOSURE = 15
local TAG_ENV_FOG_NEAR = 16
local TAG_ENV_FOG_FAR = 17
local TAG_CAM_FOV = 18
local TAG_CAM_PAN_SPEED = 19
local TAG_CAM_ROLL_SPEED = 20
local TAG_CAM_MOV_SHAKE = 21
local TAG_CAM_IDLE_SHAKE = 22
local TAG_CAM_SHAKE_MULT = 23
local TAG_PORTAL_TARGET = 24
local TAG_PORTAL_BUNDLE = 25
local TAG_PORTAL_VIS_ONLY = 26
local TAG_GUIDE_POS = 27
local TAG_GUIDE_QUAT = 28
local TAG_GUIDE_SNAP = 29
local TAG_GUIDE_RANGE = 30
local TAG_SND_PATH = 31
local TAG_SND_VOL = 32
local TAG_SND_PITCH = 33
local TAG_SND_MIN_DIST = 34
local TAG_SND_MAX_DIST = 35
local TAG_SND_IS3D = 36
local TAG_SND_AUTOPLAY = 37

local CLASS_NONE = 0
local CLASS_LEVEL_MESH = 1
local CLASS_ENV_NODE = 2
local CLASS_CAMERA_KF = 3
local CLASS_POINT_LIGHT = 4
local CLASS_SHADER_PARAM = 5
local CLASS_PORTAL = 6
local CLASS_LEVEL_LINK = 7
local CLASS_CHANGE_LEVEL = 8
local CLASS_CAMERA_GUIDE = 9
local CLASS_SOUND_EMITTER = 10
local CLASS_PLAY_MUSIC = 11
local CLASS_PLAY_SND_2D = 12
local CLASS_PLAY_SND_3D = 13

local LevelTgclParser = {}
LevelTgclParser.TGCL_MAGIC_LE = TGCL_MAGIC_LE
LevelTgclParser.TGCL_HEADER_BYTES = TGCL_HEADER_BYTES

local function fnvByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
end

local function fnvU32(h: number, v: number): number
	local c = fnvByte(h, v)
	c = fnvByte(c, bit32.rshift(v, 8))
	c = fnvByte(c, bit32.rshift(v, 16))
	return fnvByte(c, bit32.rshift(v, 24))
end

local function fnvStr(h: number, s: string): number
	local c = fnvU32(h, #s)
	for i = 1, #s do
		c = fnvByte(c, string.byte(s, i))
	end
	return c
end

local function isFiniteF32Bits(bits: number): boolean
	return bit32.band(bits, 0x7F800000) ~= 0x7F800000
end

local function readFiniteF32(b: buffer, off: number, label: string): number
	local bits = buffer.readu32(b, off)
	if not isFiniteF32Bits(bits) then
		error(string.format("FAIL_CLOSED_TGCL_NONFINITE_FLOAT_%s: off=0x%X bits=0x%08X", label, off, bits))
	end
	return Float754.f32FromBits(bits)
end

local function readNulStringBounded(b: buffer, startOff: number, limitOff: number, label: string): (string, number)
	if startOff < 0 or startOff >= limitOff then
		error(string.format("FAIL_CLOSED_TGCL_STR_OOB_%s: off=0x%X limit=0x%X", label, startOff, limitOff))
	end
	local cur = startOff
	while cur < limitOff do
		if buffer.readu8(b, cur) == 0 then
			return buffer.readstring(b, startOff, cur - startOff), cur + 1
		end
		cur += 1
	end
	error(string.format("FAIL_CLOSED_TGCL_STR_UNTERMINATED_%s: off=0x%X", label, startOff))
end

local function classifyFieldTag(classTag: number, fieldName: string, kind: number, byteSize: number): number
	if fieldName == "transform" and kind == 0 and byteSize == 64 then
		return TAG_TRANSFORM
	end
	if classTag == CLASS_LEVEL_MESH then
		if fieldName == "resourceName" and kind == 1 then
			return TAG_RESOURCE_NAME
		elseif fieldName == "shaderName" and kind == 1 then
			return TAG_SHADER_NAME
		elseif fieldName == "baked" and kind == 0 and byteSize == 1 then
			return TAG_BAKED
		elseif fieldName == "render" and kind == 0 and byteSize == 1 then
			return TAG_RENDER
		elseif fieldName == "enabled" and kind == 0 and byteSize == 1 then
			return TAG_ENABLED
		elseif fieldName == "isInvisibleColliderOnly" and kind == 0 and byteSize == 1 then
			return TAG_COLLIDER_ONLY
		end
	elseif classTag == CLASS_ENV_NODE then
		if fieldName == "enabled" and kind == 0 and byteSize == 1 then
			return TAG_ENABLED
		elseif fieldName == "tintBot" and kind == 0 and byteSize == 16 then
			return TAG_ENV_TINT_BOT
		elseif fieldName == "cheapFogTintMidTop" and kind == 0 and byteSize == 16 then
			return TAG_ENV_FOG_TOP
		elseif fieldName == "cheapFogTintMidMid" and kind == 0 and byteSize == 16 then
			return TAG_ENV_FOG_MID
		elseif fieldName == "sunAngleXZ" and kind == 0 and byteSize == 4 then
			return TAG_ENV_SUN_XZ
		elseif fieldName == "sunAngleY" and kind == 0 and byteSize == 4 then
			return TAG_ENV_SUN_Y
		elseif fieldName == "sunInt" and kind == 0 and byteSize == 4 then
			return TAG_ENV_SUN_INT
		elseif fieldName == "exposure" and kind == 0 and byteSize == 4 then
			return TAG_ENV_EXPOSURE
		elseif fieldName == "cheapFogNear" and kind == 0 and byteSize == 4 then
			return TAG_ENV_FOG_NEAR
		elseif fieldName == "cheapFogFar" and kind == 0 and byteSize == 4 then
			return TAG_ENV_FOG_FAR
		end
	elseif classTag == CLASS_CAMERA_KF then
		if fieldName == "fov" and kind == 0 and byteSize == 4 then
			return TAG_CAM_FOV
		elseif fieldName == "panSpeed" and kind == 0 and byteSize == 4 then
			return TAG_CAM_PAN_SPEED
		elseif fieldName == "rollSpeed" and kind == 0 and byteSize == 4 then
			return TAG_CAM_ROLL_SPEED
		elseif fieldName == "movingShakeForce" and kind == 0 and byteSize == 4 then
			return TAG_CAM_MOV_SHAKE
		elseif fieldName == "idleShakeForce" and kind == 0 and byteSize == 4 then
			return TAG_CAM_IDLE_SHAKE
		elseif fieldName == "shakeSpeedMult" and kind == 0 and byteSize == 4 then
			return TAG_CAM_SHAKE_MULT
		end
	elseif classTag == CLASS_PORTAL or classTag == CLASS_LEVEL_LINK or classTag == CLASS_CHANGE_LEVEL then
		if (fieldName == "customLevelName" or fieldName == "levelName") and kind == 1 then
			return TAG_PORTAL_TARGET
		elseif fieldName == "resourceBundle" and kind == 1 then
			return TAG_PORTAL_BUNDLE
		elseif fieldName == "enabled" and kind == 0 and byteSize == 1 then
			return TAG_ENABLED
		elseif fieldName == "visualOnly" and kind == 0 and byteSize == 1 then
			return TAG_PORTAL_VIS_ONLY
		end
	elseif classTag == CLASS_CAMERA_GUIDE then
		if fieldName == "enabled" and kind == 0 and byteSize == 1 then
			return TAG_ENABLED
		elseif fieldName == "pos" and kind == 0 and byteSize == 16 then
			return TAG_GUIDE_POS
		elseif fieldName == "quat" and kind == 0 and byteSize == 16 then
			return TAG_GUIDE_QUAT
		elseif fieldName == "fov" and kind == 0 and byteSize == 4 then
			return TAG_CAM_FOV
		elseif fieldName == "snappiness" and kind == 0 and byteSize == 4 then
			return TAG_GUIDE_SNAP
		elseif fieldName == "range" and kind == 0 and byteSize == 4 then
			return TAG_GUIDE_RANGE
		end
	elseif classTag == CLASS_SOUND_EMITTER or classTag == CLASS_PLAY_MUSIC or classTag == CLASS_PLAY_SND_2D or classTag == CLASS_PLAY_SND_3D then
		if (fieldName == "soundName" or fieldName == "music" or fieldName == "sound") and kind == 1 then
			return TAG_SND_PATH
		elseif fieldName == "volume" and kind == 0 and byteSize == 4 then
			return TAG_SND_VOL
		elseif fieldName == "pitch" and kind == 0 and byteSize == 4 then
			return TAG_SND_PITCH
		elseif fieldName == "minDist" and kind == 0 and byteSize == 4 then
			return TAG_SND_MIN_DIST
		elseif fieldName == "maxDist" and kind == 0 and byteSize == 4 then
			return TAG_SND_MAX_DIST
		elseif fieldName == "is3d" and kind == 0 and byteSize == 1 then
			return TAG_SND_IS3D
		elseif (fieldName == "autoPlay" or fieldName == "autoStart") and kind == 0 and byteSize == 1 then
			return TAG_SND_AUTOPLAY
		end
	elseif classTag == CLASS_SHADER_PARAM then
		if fieldName == "texValue" and kind == 1 then
			return TAG_TEX_VALUE
		end
	end
	return TAG_NONE
end

function LevelTgclParser.parse(buf: buffer): DecodedTgclLevel
	local bufLen = buffer.len(buf)
	if bufLen < TGCL_HEADER_BYTES then
		error(string.format("FAIL_CLOSED_TGCL_TRUNCATED_HEADER: len=%d", bufLen))
	end
	local magicLe = buffer.readu32(buf, 0)
	if magicLe ~= TGCL_MAGIC_LE then
		error(string.format("FAIL_CLOSED_TGCL_BAD_MAGIC: 0x%08X", magicLe))
	end
	local version = buffer.readu32(buf, 4)
	if version ~= 1 then
		error(string.format("FAIL_CLOSED_TGCL_UNSUPPORTED_VERSION: %d", version))
	end

	local typeCount = buffer.readu32(buf, 8)
	local fieldDefCount = buffer.readu32(buf, 12)
	local objectCount = buffer.readu32(buf, 16)
	local refCount = buffer.readu32(buf, 20)
	local typeOff = buffer.readu32(buf, 24)
	local fdefOff = buffer.readu32(buf, 28)
	local strOff = buffer.readu32(buf, 32)
	local blobOff = buffer.readu32(buf, 36)
	local totalFileBytes = buffer.readu32(buf, 40)

	if totalFileBytes ~= bufLen then
		error(string.format("FAIL_CLOSED_TGCL_SIZE_MISMATCH: hdr=%d actual=%d", totalFileBytes, bufLen))
	end
	if typeOff < TGCL_HEADER_BYTES or typeOff + typeCount * 12 > fdefOff then
		error("FAIL_CLOSED_TGCL_BAD_TYPE_TABLE")
	end
	if fdefOff + fieldDefCount * 16 > strOff then
		error("FAIL_CLOSED_TGCL_BAD_FIELD_TABLE")
	end
	if strOff > blobOff or blobOff > totalFileBytes then
		error("FAIL_CLOSED_TGCL_BAD_SECTION_OFFSETS")
	end

	-- Flat parallel arrays for TypeDef & FieldDef (minimal table overhead, strict NCG)
	local typeClassTag: { number } = table.create(typeCount)
	local typeFieldStart: { number } = table.create(typeCount)
	local typeFieldCount: { number } = table.create(typeCount)
	local typeNames: { string } = table.create(typeCount)

	for i = 0, typeCount - 1 do
		local base = typeOff + i * 12
		local nameStrOff = buffer.readu32(buf, base)
		local fStart = buffer.readu32(buf, base + 4)
		local fCnt = buffer.readu32(buf, base + 8)
		if fStart + fCnt > fieldDefCount then
			error(string.format("FAIL_CLOSED_TGCL_TYPE_FIELD_OOB: type=%d", i))
		end
		local cname, _ = readNulStringBounded(buf, strOff + nameStrOff, blobOff, "TYPE_NAME")
		local ctag = CLASS_NONE
		if cname == "LevelMesh" then
			ctag = CLASS_LEVEL_MESH
		elseif cname == "EnvNode" then
			ctag = CLASS_ENV_NODE
		elseif cname == "CameraKeyFrame" then
			ctag = CLASS_CAMERA_KF
		elseif cname == "PointLight" then
			ctag = CLASS_POINT_LIGHT
		elseif cname == "LevelMeshShaderParam" then
			ctag = CLASS_SHADER_PARAM
		elseif cname == "Portal" then
			ctag = CLASS_PORTAL
		elseif cname == "LevelLink" then
			ctag = CLASS_LEVEL_LINK
		elseif cname == "ChangeLevelWithFade" then
			ctag = CLASS_CHANGE_LEVEL
		elseif cname == "CameraGuide" then
			ctag = CLASS_CAMERA_GUIDE
		elseif cname == "SoundEmitter" then
			ctag = CLASS_SOUND_EMITTER
		elseif cname == "PlayMusic" then
			ctag = CLASS_PLAY_MUSIC
		elseif cname == "PlaySound2D" then
			ctag = CLASS_PLAY_SND_2D
		elseif cname == "PlaySound3D" then
			ctag = CLASS_PLAY_SND_3D
		end
		typeClassTag[i + 1] = ctag
		typeFieldStart[i + 1] = fStart
		typeFieldCount[i + 1] = fCnt
		typeNames[i + 1] = cname
	end

	local fdefKind: { number } = table.create(fieldDefCount)
	local fdefByteSize: { number } = table.create(fieldDefCount)
	local fdefSubtype: { number } = table.create(fieldDefCount)
	local fdefTag: { number } = table.create(fieldDefCount)

	for i = 0, fieldDefCount - 1 do
		local base = fdefOff + i * 16
		local kind = buffer.readu32(buf, base)
		local nameStrOff = buffer.readu32(buf, base + 4)
		local byteSize = buffer.readu32(buf, base + 8)
		local subtypeIdx = buffer.readu32(buf, base + 12)
		if kind > 3 then
			error(string.format("FAIL_CLOSED_TGCL_BAD_FIELD_KIND: fdef=%d kind=%d", i, kind))
		end
		if kind == 3 and subtypeIdx ~= 0xFFFFFFFF and subtypeIdx >= typeCount then
			error(string.format("FAIL_CLOSED_TGCL_BAD_SUBTYPE: fdef=%d sub=%d", i, subtypeIdx))
		end
		-- Validate string offset even for non-extracted fields
		local _fname, _ = readNulStringBounded(buf, strOff + nameStrOff, blobOff, "FIELD_NAME")
		fdefKind[i + 1] = kind
		fdefByteSize[i + 1] = byteSize
		fdefSubtype[i + 1] = subtypeIdx
		fdefTag[i + 1] = TAG_NONE
	end

	-- Annotate field extraction tags per owning type
	for i = 0, typeCount - 1 do
		local ctag = typeClassTag[i + 1]
		if ctag ~= CLASS_NONE then
			local fs = typeFieldStart[i + 1]
			local fc = typeFieldCount[i + 1]
			for j = 0, fc - 1 do
				local fi = fs + j
				local base = fdefOff + fi * 16
				local nameStrOff = buffer.readu32(buf, base + 4)
				local fname, _ = readNulStringBounded(buf, strOff + nameStrOff, blobOff, "FIELD_TAG")
				fdefTag[fi + 1] = classifyFieldTag(ctag, fname, fdefKind[fi + 1], fdefByteSize[fi + 1])
			end
		end
	end

	local levelMeshes: { PlacedLevelMesh } = {}
	local envNodes: { ParsedEnvNode } = {}
	local cameraKeyFrames: { ParsedCameraKeyFrame } = {}
	local portals: { ParsedPortal } = {}
	local cameraGuides: { ParsedCameraGuide } = {}
	local soundDescriptors: { ParsedSoundDescriptor } = {}
	local textureRefSet: { [string]: boolean } = {}
	local pointLightCount = 0

	local cur = blobOff
	local refsSeen = 0

	-- Scratch extraction slots for active object
	local curMesh: PlacedLevelMesh? = nil
	local curEnv: ParsedEnvNode? = nil
	local curCam: ParsedCameraKeyFrame? = nil
	local curPortal: ParsedPortal? = nil
	local curGuide: ParsedCameraGuide? = nil
	local curSound: ParsedSoundDescriptor? = nil

	local function skipOrExtractStruct(tIdx: number, depth: number, capture: boolean)
		if depth > MAX_RECURSION_DEPTH then
			error("FAIL_CLOSED_TGCL_RECURSION_DEPTH")
		end
		local fs = typeFieldStart[tIdx + 1]
		local fc = typeFieldCount[tIdx + 1]
		local ctag = typeClassTag[tIdx + 1]
		local wantTexParam = ctag == CLASS_SHADER_PARAM
		for j = 0, fc - 1 do
			local fi = fs + j + 1
			local kind = fdefKind[fi]
			if kind == 0 then
				local bsz = fdefByteSize[fi]
				if cur + bsz > totalFileBytes then
					error(string.format("FAIL_CLOSED_TGCL_TRUNCATED_POD: off=0x%X need=%d", cur, bsz))
				end
				if capture then
					local tag = fdefTag[fi]
					if tag == TAG_TRANSFORM then
						-- 64-byte column-major 4x4 float32 matrix:
						-- col0 = +0x00 (m00,m10,m20,m30), col1 = +0x10 (m01,m11,m21,m31),
						-- col2 = +0x20 (m02,m12,m22,m32), col3 = +0x30 (tx,ty,tz,tw)
						local m00 = readFiniteF32(buf, cur + 0, "M00")
						local m10 = readFiniteF32(buf, cur + 4, "M10")
						local m20 = readFiniteF32(buf, cur + 8, "M20")
						local _m30 = readFiniteF32(buf, cur + 12, "M30")
						local m01 = readFiniteF32(buf, cur + 16, "M01")
						local m11 = readFiniteF32(buf, cur + 20, "M11")
						local m21 = readFiniteF32(buf, cur + 24, "M21")
						local _m31 = readFiniteF32(buf, cur + 28, "M31")
						local m02 = readFiniteF32(buf, cur + 32, "M02")
						local m12 = readFiniteF32(buf, cur + 36, "M12")
						local m22 = readFiniteF32(buf, cur + 40, "M22")
						local _m32 = readFiniteF32(buf, cur + 44, "M32")
						local tx = readFiniteF32(buf, cur + 48, "TX")
						local ty = readFiniteF32(buf, cur + 52, "TY")
						local tz = readFiniteF32(buf, cur + 56, "TZ")
						local _tw = readFiniteF32(buf, cur + 60, "TW")
						if curMesh ~= nil then
							curMesh.tx = tx
							curMesh.ty = ty
							curMesh.tz = tz
							curMesh.m00 = m00
							curMesh.m01 = m01
							curMesh.m02 = m02
							curMesh.m10 = m10
							curMesh.m11 = m11
							curMesh.m12 = m12
							curMesh.m20 = m20
							curMesh.m21 = m21
							curMesh.m22 = m22
						elseif curCam ~= nil then
							curCam.tx = tx
							curCam.ty = ty
							curCam.tz = tz
							curCam.m00 = m00
							curCam.m01 = m01
							curCam.m02 = m02
							curCam.m10 = m10
							curCam.m11 = m11
							curCam.m12 = m12
							curCam.m20 = m20
							curCam.m21 = m21
							curCam.m22 = m22
						elseif curPortal ~= nil then
							curPortal.tx = tx
							curPortal.ty = ty
							curPortal.tz = tz
							curPortal.m00 = m00
							curPortal.m01 = m01
							curPortal.m02 = m02
							curPortal.m10 = m10
							curPortal.m11 = m11
							curPortal.m12 = m12
							curPortal.m20 = m20
							curPortal.m21 = m21
							curPortal.m22 = m22
						elseif curSound ~= nil then
							curSound.tx = tx
							curSound.ty = ty
							curSound.tz = tz
						end
					elseif tag == TAG_BAKED and curMesh ~= nil then
						curMesh.baked = buffer.readu8(buf, cur) ~= 0
					elseif tag == TAG_RENDER and curMesh ~= nil then
						curMesh.render = buffer.readu8(buf, cur) ~= 0
					elseif tag == TAG_ENABLED then
						local flag = buffer.readu8(buf, cur) ~= 0
						if curMesh ~= nil then
							curMesh.enabled = flag
						elseif curEnv ~= nil then
							curEnv.enabled = flag
						elseif curPortal ~= nil then
							curPortal.enabled = flag
						elseif curGuide ~= nil then
							curGuide.enabled = flag
						end
					elseif tag == TAG_COLLIDER_ONLY and curMesh ~= nil then
						curMesh.isInvisibleColliderOnly = buffer.readu8(buf, cur) ~= 0
					elseif tag == TAG_ENV_TINT_BOT and curEnv ~= nil then
						curEnv.tintBotR = readFiniteF32(buf, cur + 0, "ENV_TB_R")
						curEnv.tintBotG = readFiniteF32(buf, cur + 4, "ENV_TB_G")
						curEnv.tintBotB = readFiniteF32(buf, cur + 8, "ENV_TB_B")
					elseif tag == TAG_ENV_FOG_TOP and curEnv ~= nil then
						curEnv.fogTopR = readFiniteF32(buf, cur + 0, "ENV_FT_R")
						curEnv.fogTopG = readFiniteF32(buf, cur + 4, "ENV_FT_G")
						curEnv.fogTopB = readFiniteF32(buf, cur + 8, "ENV_FT_B")
					elseif tag == TAG_ENV_FOG_MID and curEnv ~= nil then
						curEnv.fogMidR = readFiniteF32(buf, cur + 0, "ENV_FM_R")
						curEnv.fogMidG = readFiniteF32(buf, cur + 4, "ENV_FM_G")
						curEnv.fogMidB = readFiniteF32(buf, cur + 8, "ENV_FM_B")
					elseif tag == TAG_ENV_SUN_XZ and curEnv ~= nil then
						curEnv.sunAngleXZ = readFiniteF32(buf, cur, "ENV_SXZ")
					elseif tag == TAG_ENV_SUN_Y and curEnv ~= nil then
						curEnv.sunAngleY = readFiniteF32(buf, cur, "ENV_SY")
					elseif tag == TAG_ENV_SUN_INT and curEnv ~= nil then
						curEnv.sunInt = readFiniteF32(buf, cur, "ENV_SI")
					elseif tag == TAG_ENV_EXPOSURE and curEnv ~= nil then
						curEnv.exposure = readFiniteF32(buf, cur, "ENV_EXP")
					elseif tag == TAG_ENV_FOG_NEAR and curEnv ~= nil then
						curEnv.cheapFogNear = readFiniteF32(buf, cur, "ENV_FN")
					elseif tag == TAG_ENV_FOG_FAR and curEnv ~= nil then
						curEnv.cheapFogFar = readFiniteF32(buf, cur, "ENV_FF")
					elseif tag == TAG_CAM_FOV then
						local fv = readFiniteF32(buf, cur, "CAM_FOV")
						if curCam ~= nil then
							curCam.fov = fv
						elseif curGuide ~= nil then
							curGuide.fov = fv
						end
					elseif tag == TAG_CAM_PAN_SPEED and curCam ~= nil then
						curCam.panSpeed = readFiniteF32(buf, cur, "CAM_PAN")
					elseif tag == TAG_CAM_ROLL_SPEED and curCam ~= nil then
						curCam.rollSpeed = readFiniteF32(buf, cur, "CAM_ROLL")
					elseif tag == TAG_CAM_MOV_SHAKE and curCam ~= nil then
						curCam.movingShakeForce = readFiniteF32(buf, cur, "CAM_MSHK")
					elseif tag == TAG_CAM_IDLE_SHAKE and curCam ~= nil then
						curCam.idleShakeForce = readFiniteF32(buf, cur, "CAM_ISHK")
					elseif tag == TAG_CAM_SHAKE_MULT and curCam ~= nil then
						curCam.shakeSpeedMult = readFiniteF32(buf, cur, "CAM_SMUL")
					elseif tag == TAG_PORTAL_VIS_ONLY and curPortal ~= nil then
						curPortal.visualOnly = buffer.readu8(buf, cur) ~= 0
					elseif tag == TAG_GUIDE_POS and curGuide ~= nil then
						curGuide.posX = readFiniteF32(buf, cur + 0, "GPOS_X")
						curGuide.posY = readFiniteF32(buf, cur + 4, "GPOS_Y")
						curGuide.posZ = readFiniteF32(buf, cur + 8, "GPOS_Z")
					elseif tag == TAG_GUIDE_QUAT and curGuide ~= nil then
						curGuide.quatX = readFiniteF32(buf, cur + 0, "GQUAT_X")
						curGuide.quatY = readFiniteF32(buf, cur + 4, "GQUAT_Y")
						curGuide.quatZ = readFiniteF32(buf, cur + 8, "GQUAT_Z")
						curGuide.quatW = readFiniteF32(buf, cur + 12, "GQUAT_W")
					elseif tag == TAG_GUIDE_SNAP and curGuide ~= nil then
						curGuide.snappiness = readFiniteF32(buf, cur, "GSNAP")
					elseif tag == TAG_GUIDE_RANGE and curGuide ~= nil then
						curGuide.range = readFiniteF32(buf, cur, "GRNG")
					elseif tag == TAG_SND_VOL and curSound ~= nil then
						curSound.volume = readFiniteF32(buf, cur, "SND_VOL")
					elseif tag == TAG_SND_PITCH and curSound ~= nil then
						curSound.pitch = readFiniteF32(buf, cur, "SND_PIT")
					elseif tag == TAG_SND_MIN_DIST and curSound ~= nil then
						curSound.minDist = readFiniteF32(buf, cur, "SND_MIN")
					elseif tag == TAG_SND_MAX_DIST and curSound ~= nil then
						curSound.maxDist = readFiniteF32(buf, cur, "SND_MAX")
					elseif tag == TAG_SND_IS3D and curSound ~= nil then
						curSound.is3d = buffer.readu8(buf, cur) ~= 0
					elseif tag == TAG_SND_AUTOPLAY and curSound ~= nil then
						curSound.autoPlay = buffer.readu8(buf, cur) ~= 0
					end
				end
				cur += bsz
			elseif kind == 1 then
				local tag = fdefTag[fi]
				local needStr = (capture and (tag == TAG_RESOURCE_NAME or tag == TAG_SHADER_NAME or tag == TAG_PORTAL_TARGET or tag == TAG_PORTAL_BUNDLE or tag == TAG_SND_PATH))
					or (wantTexParam and tag == TAG_TEX_VALUE)
				if needStr then
					local s, nextCur = readNulStringBounded(buf, cur, totalFileBytes, "FIELD_STR")
					cur = nextCur
					if tag == TAG_RESOURCE_NAME and curMesh ~= nil then
						curMesh.resourceName = s
					elseif tag == TAG_SHADER_NAME and curMesh ~= nil then
						curMesh.shaderName = s
					elseif tag == TAG_PORTAL_TARGET and curPortal ~= nil then
						curPortal.targetLevelName = s
					elseif tag == TAG_PORTAL_BUNDLE and curPortal ~= nil then
						curPortal.resourceBundle = s
					elseif tag == TAG_SND_PATH and curSound ~= nil then
						curSound.soundPath = s
					elseif tag == TAG_TEX_VALUE and #s > 0 then
						textureRefSet[s] = true
					end
				else
					-- Fast NUL scan without allocating unused strings
					local p = cur
					while p < totalFileBytes do
						if buffer.readu8(buf, p) == 0 then
							break
						end
						p += 1
					end
					if p >= totalFileBytes then
						error(string.format("FAIL_CLOSED_TGCL_STR_UNTERMINATED_BLOB: off=0x%X", cur))
					end
					cur = p + 1
				end
			elseif kind == 2 then
				if cur + 4 > totalFileBytes then
					error("FAIL_CLOSED_TGCL_TRUNCATED_REF")
				end
				cur += 4
				refsSeen += 1
			else
				-- kind == 3: dynamic array
				if cur + 4 > totalFileBytes then
					error("FAIL_CLOSED_TGCL_TRUNCATED_ARR_COUNT")
				end
				local cnt = buffer.readu32(buf, cur)
				cur += 4
				local sub = fdefSubtype[fi]
				if sub == 0xFFFFFFFF then
					local bytesNeeded = cnt * 4
					if cur + bytesNeeded > totalFileBytes then
						error("FAIL_CLOSED_TGCL_TRUNCATED_REF_ARRAY")
					end
					cur += bytesNeeded
					refsSeen += cnt
				else
					for _ = 1, cnt do
						skipOrExtractStruct(sub, depth + 1, false)
					end
				end
			end
		end
	end

	for objIdx = 0, objectCount - 1 do
		if cur + 4 > totalFileBytes then
			error(string.format("FAIL_CLOSED_TGCL_TRUNCATED_OBJ_TYPE: obj=%d", objIdx))
		end
		local tIdx = buffer.readu32(buf, cur)
		cur += 4
		if tIdx >= typeCount then
			error(string.format("FAIL_CLOSED_TGCL_BAD_OBJ_TYPE: obj=%d type=%d", objIdx, tIdx))
		end
		local ctag = typeClassTag[tIdx + 1]
		local objName = ""
		if ctag ~= CLASS_NONE and ctag ~= CLASS_POINT_LIGHT and ctag ~= CLASS_SHADER_PARAM then
			local s, nextCur = readNulStringBounded(buf, cur, totalFileBytes, "OBJ_NAME")
			objName = s
			cur = nextCur
		else
			local p = cur
			while p < totalFileBytes do
				if buffer.readu8(buf, p) == 0 then
					break
				end
				p += 1
			end
			if p >= totalFileBytes then
				error(string.format("FAIL_CLOSED_TGCL_UNTERMINATED_OBJ_NAME: obj=%d", objIdx))
			end
			cur = p + 1
		end

		curMesh = nil
		curEnv = nil
		curCam = nil
		curPortal = nil
		curGuide = nil
		curSound = nil
		local capture = false
		if ctag == CLASS_LEVEL_MESH then
			curMesh = {
				objectIndex = objIdx,
				name = objName,
				resourceName = "",
				shaderName = "",
				baked = false,
				render = true,
				enabled = true,
				isInvisibleColliderOnly = false,
				tx = 0,
				ty = 0,
				tz = 0,
				m00 = 1,
				m01 = 0,
				m02 = 0,
				m10 = 0,
				m11 = 1,
				m12 = 0,
				m20 = 0,
				m21 = 0,
				m22 = 1,
			}
			capture = true
		elseif ctag == CLASS_ENV_NODE then
			curEnv = {
				objectIndex = objIdx,
				name = objName,
				enabled = false,
				tintBotR = 0.5,
				tintBotG = 0.5,
				tintBotB = 0.5,
				fogTopR = 0.5,
				fogTopG = 0.6,
				fogTopB = 0.7,
				fogMidR = 0.6,
				fogMidG = 0.65,
				fogMidB = 0.7,
				sunAngleXZ = 0,
				sunAngleY = 45,
				sunInt = 1,
				exposure = 1,
				cheapFogNear = 10,
				cheapFogFar = 1000,
			}
			capture = true
		elseif ctag == CLASS_CAMERA_KF then
			curCam = {
				objectIndex = objIdx,
				name = objName,
				tx = 0,
				ty = 0,
				tz = 0,
				m00 = 1,
				m01 = 0,
				m02 = 0,
				m10 = 0,
				m11 = 1,
				m12 = 0,
				m20 = 0,
				m21 = 0,
				m22 = 1,
				fov = 60,
				panSpeed = 0,
				rollSpeed = 0,
				movingShakeForce = 0,
				idleShakeForce = 0,
				shakeSpeedMult = 1,
			}
			capture = true
		elseif ctag == CLASS_PORTAL or ctag == CLASS_LEVEL_LINK or ctag == CLASS_CHANGE_LEVEL then
			curPortal = {
				objectIndex = objIdx,
				kind = typeNames[tIdx + 1],
				name = objName,
				targetLevelName = "",
				resourceBundle = "",
				enabled = true,
				visualOnly = false,
				tx = 0,
				ty = 0,
				tz = 0,
				m00 = 1,
				m01 = 0,
				m02 = 0,
				m10 = 0,
				m11 = 1,
				m12 = 0,
				m20 = 0,
				m21 = 0,
				m22 = 1,
			}
			capture = true
		elseif ctag == CLASS_CAMERA_GUIDE then
			curGuide = {
				objectIndex = objIdx,
				name = objName,
				enabled = true,
				posX = 0,
				posY = 0,
				posZ = 0,
				quatX = 0,
				quatY = 0,
				quatZ = 0,
				quatW = 1,
				fov = 60,
				snappiness = 1,
				range = 0,
			}
			capture = true
		elseif ctag == CLASS_SOUND_EMITTER or ctag == CLASS_PLAY_MUSIC or ctag == CLASS_PLAY_SND_2D or ctag == CLASS_PLAY_SND_3D then
			curSound = {
				objectIndex = objIdx,
				kind = typeNames[tIdx + 1],
				name = objName,
				soundPath = "",
				volume = 1,
				pitch = 1,
				minDist = 1,
				maxDist = 50,
				is3d = ctag == CLASS_SOUND_EMITTER or ctag == CLASS_PLAY_SND_3D,
				autoPlay = false,
				tx = 0,
				ty = 0,
				tz = 0,
			}
			capture = true
		elseif ctag == CLASS_POINT_LIGHT then
			pointLightCount += 1
		end

		skipOrExtractStruct(tIdx, 0, capture)

		if curMesh ~= nil then
			table.insert(levelMeshes, curMesh)
		elseif curEnv ~= nil then
			table.insert(envNodes, curEnv)
		elseif curCam ~= nil then
			table.insert(cameraKeyFrames, curCam)
		elseif curPortal ~= nil then
			table.insert(portals, curPortal)
		elseif curGuide ~= nil then
			table.insert(cameraGuides, curGuide)
		elseif curSound ~= nil then
			table.insert(soundDescriptors, curSound)
		end
	end

	if cur ~= totalFileBytes then
		error(string.format("FAIL_CLOSED_TGCL_EOF_MISMATCH: cur=%d total=%d", cur, totalFileBytes))
	end
	if refsSeen ~= refCount then
		error(string.format("FAIL_CLOSED_TGCL_REFCOUNT_MISMATCH: seen=%d hdr=%d", refsSeen, refCount))
	end

	local textureRefs: { string } = {}
	for texName, _ in pairs(textureRefSet) do
		table.insert(textureRefs, texName)
	end
	table.sort(textureRefs)

	-- Deterministic FNV-1a digest over parsed graph structure & finite LevelMesh transforms
	local h = FNV1A_OFFSET
	h = fnvU32(h, typeCount)
	h = fnvU32(h, fieldDefCount)
	h = fnvU32(h, objectCount)
	h = fnvU32(h, refCount)
	h = fnvU32(h, #levelMeshes)
	h = fnvU32(h, #envNodes)
	h = fnvU32(h, #cameraKeyFrames)
	h = fnvU32(h, pointLightCount)
	h = fnvU32(h, #textureRefs)
	for i = 1, #levelMeshes do
		local m = levelMeshes[i]
		h = fnvU32(h, m.objectIndex)
		h = fnvStr(h, m.name)
		h = fnvStr(h, m.resourceName)
		h = fnvU32(h, Float754.f32ToBits(m.tx))
		h = fnvU32(h, Float754.f32ToBits(m.ty))
		h = fnvU32(h, Float754.f32ToBits(m.tz))
		h = fnvByte(h, if m.baked then 1 else 0)
		h = fnvByte(h, if m.render then 1 else 0)
	end
	for i = 1, #envNodes do
		local e = envNodes[i]
		h = fnvStr(h, e.name)
		h = fnvU32(h, Float754.f32ToBits(e.tintBotR))
		h = fnvU32(h, Float754.f32ToBits(e.fogTopR))
		h = fnvU32(h, Float754.f32ToBits(e.sunInt))
	end
	for i = 1, #textureRefs do
		h = fnvStr(h, textureRefs[i])
	end

	local eh = fnvU32(fnvU32(fnvU32(h, #portals), #cameraGuides), #soundDescriptors)
	for i = 1, #portals do
		local pt = portals[i]
		eh = fnvStr(fnvStr(fnvU32(eh, pt.objectIndex), pt.kind), pt.targetLevelName)
		eh = fnvU32(eh, Float754.f32ToBits(pt.tx))
	end
	for i = 1, #cameraGuides do
		local cg = cameraGuides[i]
		eh = fnvStr(fnvU32(eh, cg.objectIndex), cg.name)
		eh = fnvU32(eh, Float754.f32ToBits(cg.posX))
	end
	for i = 1, #soundDescriptors do
		local sd = soundDescriptors[i]
		eh = fnvStr(fnvStr(fnvU32(eh, sd.objectIndex), sd.kind), sd.soundPath)
	end

	return {
		magic = "TGCL",
		version = version,
		typeCount = typeCount,
		fieldDefCount = fieldDefCount,
		objectCount = objectCount,
		refCount = refCount,
		totalFileBytes = totalFileBytes,
		exactEof = true,
		levelMeshes = levelMeshes,
		envNodes = envNodes,
		cameraKeyFrames = cameraKeyFrames,
		portals = portals,
		cameraGuides = cameraGuides,
		soundDescriptors = soundDescriptors,
		pointLightCount = pointLightCount,
		textureRefs = textureRefs,
		digestFnv1a = h,
		extendedDigestFnv1a = eh,
	}
end

return LevelTgclParser
