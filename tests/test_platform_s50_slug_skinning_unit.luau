--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s50_slug_skinning_unit.luau
	Session 50 Phase 2 (`G-3`): Deterministic Unit Verification Suite for:
	  1. `src/platform/slug_font_rasterizer.luau` (`.slug` v7.0 Lengyel JCGT 2017 quadratic Bezier
	     winding-number rasterizer + `FontDefs.lua` parser; `custom_gpu_shaders_available = false`).
	  2. `src/platform/mesh_skinning_solver.luau` (Skinned `Char*.mesh` v32 + embedded `.animpack`
	     v11 4-weight LBS solver backed by frozen `SLICE_06`/`07`/`11`/`12`/`13` + `LibmBionic`).

	Supports both standalone CI fail-closed mode (`__S50_SLUG_SKIN_LIVE_PACK_BUF == nil`) and
	full 9/9 live verification over unmodified Sky `0.35.2` assets.
	Outputs deterministic binary stream as uppercase hex lines (`64` hex chars/line).
]]

local Float754 = require("../src/vm/float754")
local Vfs = require("../src/platform/vfs")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local MeshSkinning = require("../src/platform/mesh_skinning_solver")
local SlugFont = require("../src/platform/slug_font_rasterizer")

local __S50_SLUG_SKIN_LIVE_PACK_BUF: buffer? = nil

local chunks: { string } = {}
local scratch4 = buffer.create(4)
local function emitU32(v: number)
	buffer.writeu32(scratch4, 0, v)
	table.insert(chunks, buffer.readstring(scratch4, 0, 4))
end
local function emitF32(v: number)
	emitU32(Float754.f32ToBits(v))
end
local function emitTag(tag: string)
	table.insert(chunks, tag)
end

-- Section 1: NEG1 (Always runs in standalone CI 3/3 and live 9/9)
emitTag("NEG1")
assert(SlugFont.CUSTOM_GPU_SHADERS_AVAILABLE == false, "custom_gpu_shaders_available must be false")

local negPass = 0
local ok1, err1 = pcall(function() SlugFont.parseSlugFont(buffer.create(0)) end)
if not ok1 and string.find(tostring(err1), "ERR_SLUG_TRUNCATED", 1, true) ~= nil then negPass += 1 end

local badSlug = buffer.create(128)
buffer.writeu32(badSlug, 0, 0xDEADBEEF)
local ok2, err2 = pcall(function() SlugFont.parseSlugFont(badSlug) end)
if not ok2 and string.find(tostring(err2), "ERR_SLUG_BAD_MAGIC", 1, true) ~= nil then negPass += 1 end

local ok3, err3 = pcall(function() SlugFont.parseFontDefsLua("") end)
if not ok3 and string.find(tostring(err3), "ERR_FONTDEFS_EMPTY", 1, true) ~= nil then negPass += 1 end

local ok4, err4 = pcall(function() MeshSkinning.decodeSkinnedMeshV32(buffer.create(0)) end)
if not ok4 and string.find(tostring(err4), "FAIL_CLOSED_TERBATAS_MESH", 1, true) ~= nil then negPass += 1 end

local ok5, err5 = pcall(function()
	local dummy: any = nil
	MeshSkinning.deformMeshLbsAtTime(dummy, nil, 0 / 0)
end)
if not ok5 and string.find(tostring(err5), "ERR_SKIN_NONFINITE_TIME", 1, true) ~= nil then negPass += 1 end

assert(negPass == 5, "NEG1 fail-closed checks failed: " .. tostring(negPass))
emitU32(negPass)
emitU32(0) -- custom_gpu_shaders_available == false

local miniFontDefs = SlugFont.parseFontDefsLua(
	'resource "SlugFont" "Special" { source = "Special.ttf", type = "symbol", outline = true }\n'
		.. 'resource "SlugFont" "Thai" { source = "NotoSansThai.ttf", type = "ui", locale = "th" }\n'
)
assert(#miniFontDefs.entries == 2)
assert(miniFontDefs.byName["Special"].slugVfsPath == "Data/Fonts/Bin/Special.slug")
emitU32(#miniFontDefs.entries)
emitU32(miniFontDefs.digestFnv1a)

-- Section 2: LIVE unmodified Sky 0.35.2 .slug + skinned Char*.mesh v32 verification
if __S50_SLUG_SKIN_LIVE_PACK_BUF == nil then
	emitTag("CION")
	emitU32(0)
else
	emitTag("LIVE")
	local vfs = Vfs.new()
	local summary = AssetVfsLoader.parseAndMountPack(vfs, __S50_SLUG_SKIN_LIVE_PACK_BUF)
	emitU32(summary.entryCount)

	local function getEntryBuf(vfsPath: string): buffer
		local rec = vfs.files[vfsPath]
		assert(rec ~= nil, "Missing live pack entry: " .. vfsPath)
		return rec.data
	end

	-- 2A. Full FontDefs.lua parse
	local fdBuf = getEntryBuf("Data/Resources/FontDefs.lua")
	local fdStr = buffer.readstring(fdBuf, 0, buffer.len(fdBuf))
	local fdParsed = SlugFont.parseFontDefsLua(fdStr)
	emitU32(#fdParsed.entries)
	emitU32(fdParsed.digestFnv1a)

	-- 2B. Special.slug (U+2726 star + U+0020 space) + negative size/codepoint checks
	local spFont = SlugFont.parseSlugFont(getEntryBuf("Data/Fonts/Bin/Special.slug"), "Special")
	emitU32(spFont.glyphCount)
	emitU32(spFont.fontDigestFnv1a)

	local spNeg = 0
	local okS1, errS1 = pcall(function() SlugFont.rasterizeGlyphToRgba8(spFont, 0x2726, -4) end)
	if not okS1 and string.find(tostring(errS1), "ERR_SLUG_INVALID_SIZE", 1, true) ~= nil then spNeg += 1 end
	local okS2, errS2 = pcall(function() SlugFont.rasterizeGlyphToRgba8(spFont, 0x1FFFF, 24) end)
	if not okS2 and string.find(tostring(errS2), "ERR_SLUG_MISSING_CODEPOINT", 1, true) ~= nil then spNeg += 1 end
	assert(spNeg == 2)
	emitU32(spNeg)

	local starG = SlugFont.rasterizeGlyphToRgba8(spFont, 0x2726, 24)
	assert(starG.width > 0 and starG.height > 0 and starG.litPixelCount > 40)
	emitU32(starG.width)
	emitU32(starG.height)
	emitU32(starG.litPixelCount)
	emitU32(starG.advancePx)
	emitU32(starG.pixelDigestFnv1a)

	local spAtlas = SlugFont.rasterizeGlyphAtlas(spFont, { 0x2726, 0x0020 }, 24)
	assert(spAtlas.custom_gpu_shaders_available == false and spAtlas.glyphCount == 2)
	emitU32(spAtlas.width)
	emitU32(spAtlas.height)
	emitU32(spAtlas.glyphCount)
	emitU32(spAtlas.atlasDigestFnv1a)

	-- 2C. Thai.slug (ASCII 'S','k','y','5','0' + Thai U+0E01)
	local thFont = SlugFont.parseSlugFont(getEntryBuf("Data/Fonts/Bin/Thai.slug"), "Thai")
	emitU32(thFont.glyphCount)
	emitU32(thFont.fontDigestFnv1a)

	local thAtlas = SlugFont.rasterizeGlyphAtlas(thFont, { 0x53, 0x6B, 0x79, 0x35, 0x30, 0x0E01 }, 20)
	assert(thAtlas.glyphCount == 6 and thAtlas.width <= 1024 and thAtlas.height <= 1024)
	emitU32(thAtlas.width)
	emitU32(thAtlas.height)
	emitU32(thAtlas.glyphCount)
	emitU32(thAtlas.atlasDigestFnv1a)

	-- 2D. Skinned CharBirdAnim.mesh & CharBirdDawnAnim.mesh multi-frame LBS + ERR_SKIN_JOINT_OOB
	local meshPaths = {
		"Data/Meshes/Bin/CharBirdAnim.mesh",
		"Data/Meshes/Bin/CharBirdDawnAnim.mesh",
	}
	for idx, mp in ipairs(meshPaths) do
		local mBuf = getEntryBuf(mp)
		local skinned = MeshSkinning.decodeSkinnedMeshV32(mBuf)
		assert(skinned.boneCount == 14 and skinned.hasEmbeddedAnimClip)
		emitU32(skinned.vertexCount)
		emitU32(skinned.boneCount)
		emitU32(skinned.maxActiveJointIndex)
		emitU32(skinned.skinDigestFnv1a)

		if idx == 1 then
			-- Negative ERR_SKIN_JOINT_OOB using a 2-bone bind skeleton against 14-bone CharBirdAnim
			local tinySkel = buffer.create(85 + 2 * 132)
			buffer.writeu32(tinySkel, 0, 11)
			buffer.writei32(tinySkel, 68, 2)
			buffer.writei32(tinySkel, 72, 0)
			buffer.writei32(tinySkel, 76, 30)
			buffer.writeu8(tinySkel, 80, 2)
			buffer.writeu32(tinySkel, 81, 4)
			local okJ, errJ = pcall(function() MeshSkinning.decodeSkinnedMeshV32(mBuf, tinySkel) end)
			assert(not okJ and string.find(tostring(errJ), "ERR_SKIN_JOINT_OOB", 1, true) ~= nil, tostring(errJ))
			emitU32(1)
		end

		local d0 = MeshSkinning.deformMeshLbsAtTime(skinned, nil, 0.0, nil, nil)
		local d1 = MeshSkinning.deformMeshLbsAtTime(skinned, nil, 0.25, d0.poseEval, 1.0 / 60.0)
		local d2 = MeshSkinning.deformMeshLbsAtTime(skinned, nil, 0.75, d1.poseEval, 1.0 / 60.0)
		for _, df in ipairs({ d0, d1, d2 }) do
			emitU32(#df.boneLocalTransforms)
			emitF32(df.bboxMinX)
			emitF32(df.bboxMaxX)
			emitF32(df.bboxMinY)
			emitF32(df.bboxMaxY)
			emitU32(df.skinningDigestFnv1a)
		end
	end
end

return buffer.fromstring(table.concat(chunks))
