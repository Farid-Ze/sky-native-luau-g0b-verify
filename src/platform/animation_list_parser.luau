--!strict
--!native
--!optimize 2
--[[
	src/platform/animation_list_parser.luau | Classification: [TERBATAS_PLATFORM_BRIDGE]
	Pure-Luau `AnimationList.dat` v5..v8 exact-EOF binary parser matching `bin/libBootloader.so`
	`0x00FF00F0 -> 0x00FF0590 -> 0x00FEDC78..0x00FEE84C` (`929,859` B, `467` packs, `8,993` clips,
	`5,512` Type-A event sub-records, `1,367` Type-B sync sub-records, exact EOF `cursor == len`).
	Permanent Scenario B Lock: ZERO Roblox globals, ZERO `loadstring`, ZERO host math/lerp/trig,
	ZERO dummy skeletons/clips, strict subtraction-form CWE-125/CWE-190 bounds & NaN/Inf guards.
]]

local Float754 = require("../vm/float754")
local AnimPackV11 = require("./animpack_v11_parser")

export type ParsedAnimPack = AnimPackV11.ParsedAnimPack
export type AnimListSubA = {
	u04: number, nameA: string, paramA: string, f38: number, f3c: number, u40: number, f44: number,
	b48: number, b49: number, b50: number, b51: number, u54: number, u58: number, b5c: number, f4c: number,
}
export type AnimListSubB = {
	u04: number, u08: number, nameB: string, targetB: string, f40: number, f44: number, f48: number,
	b4c: number, u50: number, f54: number, b4d: number,
}
export type AnimListClip = {
	clipName: string, startFrame: number, endFrame: number, modeFlags: number, speed: number, flag40: number,
	blendArg: number, blendFrames: number, flag41: number, flag42: number, subCountA: number, subCountB: number,
	subA: { AnimListSubA }, subB: { AnimListSubB },
}
export type AnimListPack = {
	packName: string, clipCount: number, maxEndFrame: number, subACount: number, subBCount: number,
	clips: { AnimListClip }, clipByName: { [string]: AnimListClip },
}
export type ParsedAnimationList = {
	version: number, byteSize: number, packCount: number, clipCount: number, subACount: number, subBCount: number,
	maxEndFrame: number, exactEof: boolean, digestFnv1a: number,
	packs: { AnimListPack }, packByName: { [string]: AnimListPack },
}
export type AnimPackCrossValidation = {
	ok: boolean, packFound: boolean, packName: string, clipCount: number, maxEndFrame: number,
	animPackFrames: number, animPackBones: number, inBoundsClips: number, outOfBoundsClips: number, digestFnv1a: number,
}

local MAX_PACKS, MAX_TOTAL_CLIPS, FNV_OFFSET = 512, 10240, 0x811C9DC5
local AnimationListParser = {}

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

function AnimationListParser.parseBuffer(buf: buffer): (boolean, ParsedAnimationList?, string?)
	local len = buffer.len(buf)
	if len < 8 then return false, nil, "ERR_ANIMLIST_TOO_SHORT" end
	local ver, packCount, cur = buffer.readu32(buf, 0), buffer.readu32(buf, 4), 8
	if ver < 5 or ver > 8 then return false, nil, "ERR_ANIMLIST_BAD_VERSION" end
	if packCount >= MAX_PACKS then return false, nil, "ERR_ANIMLIST_PACK_CAP" end

	local packs: { AnimListPack } = table.create(packCount)
	local packByName: { [string]: AnimListPack } = {}
	local totalClips, totalSubA, totalSubB, globalMaxEnd = 0, 0, 0, 0
	local digest = fnvMixU32(fnvMixU32(FNV_OFFSET, ver), packCount)

	for pi = 1, packCount do
		if len - cur < 4 then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
		local pNameLen = buffer.readu32(buf, cur); cur += 4
		if len - cur < pNameLen then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
		local packName = buffer.readstring(buf, cur, pNameLen); cur += pNameLen
		if len - cur < 4 then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
		local clipCount = buffer.readu32(buf, cur); cur += 4
		if clipCount > MAX_TOTAL_CLIPS or totalClips + clipCount >= MAX_TOTAL_CLIPS then
			return false, nil, "ERR_ANIMLIST_CLIP_CAP"
		end
		totalClips += clipCount
		digest = fnvMixU32(fnvMixStr(digest, packName), clipCount)

		local clips: { AnimListClip } = table.create(clipCount)
		local clipByName: { [string]: AnimListClip } = {}
		local pMaxEnd, pSubA, pSubB = 0, 0, 0

		for ci = 1, clipCount do
			if len - cur < 4 then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
			local cNameLen = buffer.readu32(buf, cur); cur += 4
			if len - cur < cNameLen then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
			local clipName = buffer.readstring(buf, cur, cNameLen); cur += cNameLen

			if len - cur < 35 then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
			local startFrame = buffer.readu32(buf, cur); cur += 4
			local endFrame = buffer.readu32(buf, cur); cur += 4
			local modeFlags = buffer.readu32(buf, cur); cur += 4
			local spdBits = buffer.readu32(buf, cur); cur += 4
			if bit32.band(spdBits, 0x7F800000) == 0x7F800000 then return false, nil, "ERR_ANIMLIST_NONFINITE_F32" end
			local speed = Float754.f32FromBits(spdBits)
			local flag40 = buffer.readu8(buf, cur); cur += 1
			local blendArg = buffer.readu32(buf, cur); cur += 4
			local bfBits = buffer.readu32(buf, cur); cur += 4
			if bit32.band(bfBits, 0x7F800000) == 0x7F800000 then return false, nil, "ERR_ANIMLIST_NONFINITE_F32" end
			local blendFrames = Float754.f32FromBits(bfBits)
			local flag41 = buffer.readu8(buf, cur); cur += 1
			local flag42 = buffer.readu8(buf, cur); cur += 1
			local subCountA = buffer.readu32(buf, cur); cur += 4
			local subCountB = buffer.readu32(buf, cur); cur += 4

			if endFrame > globalMaxEnd then globalMaxEnd = endFrame end
			if endFrame > pMaxEnd then pMaxEnd = endFrame end
			totalSubA += subCountA; totalSubB += subCountB; pSubA += subCountA; pSubB += subCountB

			digest = fnvMixU32(fnvMixU32(fnvMixU32(fnvMixStr(digest, clipName), startFrame), endFrame), modeFlags)
			digest = fnvMixU32(fnvMixU32(digest, spdBits), bit32.bor(flag40, bit32.lshift(flag41, 8), bit32.lshift(flag42, 16)))
			digest = fnvMixU32(fnvMixU32(fnvMixU32(fnvMixU32(digest, blendArg), bfBits), subCountA), subCountB)

			local subA: { AnimListSubA } = table.create(subCountA)
			for ai = 1, subCountA do
				if len - cur < 8 then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
				local u04 = buffer.readu32(buf, cur); cur += 4
				local naLen = buffer.readu32(buf, cur); cur += 4
				if len - cur < naLen then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
				local nameA = buffer.readstring(buf, cur, naLen); cur += naLen
				if len - cur < 4 then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
				local paLen = buffer.readu32(buf, cur); cur += 4
				if len - cur < paLen then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
				local paramA = buffer.readstring(buf, cur, paLen); cur += paLen

				local tailNeed = 28 + (if ver >= 6 then 1 else 0) + (if ver >= 8 then 4 else 0)
				if len - cur < tailNeed then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
				local f38b = buffer.readu32(buf, cur); cur += 4
				local f3cb = buffer.readu32(buf, cur); cur += 4
				local u40 = buffer.readu32(buf, cur); cur += 4
				local f44b = buffer.readu32(buf, cur); cur += 4
				local b48 = buffer.readu8(buf, cur); cur += 1
				local b49 = buffer.readu8(buf, cur); cur += 1
				local b50 = buffer.readu8(buf, cur); cur += 1
				local b51 = buffer.readu8(buf, cur); cur += 1
				local u54 = buffer.readu32(buf, cur); cur += 4
				local u58 = buffer.readu32(buf, cur); cur += 4
				local b5c = 0
				if ver >= 6 then b5c = buffer.readu8(buf, cur); cur += 1 end
				local f4cb = 0
				if ver >= 8 then f4cb = buffer.readu32(buf, cur); cur += 4 end
				if bit32.band(f38b, 0x7F800000) == 0x7F800000 or bit32.band(f3cb, 0x7F800000) == 0x7F800000
					or bit32.band(f44b, 0x7F800000) == 0x7F800000 or bit32.band(f4cb, 0x7F800000) == 0x7F800000 then
					return false, nil, "ERR_ANIMLIST_NONFINITE_F32"
				end
				digest = fnvMixStr(fnvMixStr(fnvMixU32(digest, u04), nameA), paramA)
				digest = fnvMixU32(fnvMixU32(digest, bit32.bxor(f38b, f3cb, f44b, f4cb)), bit32.bxor(u40, u54, u58))
				digest = fnvMixU32(fnvMixU32(digest, bit32.bor(b48, bit32.lshift(b49, 8), bit32.lshift(b50, 16), bit32.lshift(b51, 24))), b5c)
				subA[ai] = {
					u04 = u04, nameA = nameA, paramA = paramA, f38 = Float754.f32FromBits(f38b), f3c = Float754.f32FromBits(f3cb),
					u40 = u40, f44 = Float754.f32FromBits(f44b), b48 = b48, b49 = b49, b50 = b50, b51 = b51,
					u54 = u54, u58 = u58, b5c = b5c, f4c = Float754.f32FromBits(f4cb),
				}
			end

			local subB: { AnimListSubB } = table.create(subCountB)
			for bi = 1, subCountB do
				if len - cur < 12 then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
				local u04 = buffer.readu32(buf, cur); cur += 4
				local u08 = buffer.readu32(buf, cur); cur += 4
				local nbLen = buffer.readu32(buf, cur); cur += 4
				if len - cur < nbLen then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
				local nameB = buffer.readstring(buf, cur, nbLen); cur += nbLen
				if len - cur < 4 then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
				local tbLen = buffer.readu32(buf, cur); cur += 4
				if len - cur < tbLen then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
				local targetB = buffer.readstring(buf, cur, tbLen); cur += tbLen

				local tailNeedB = 21 + (if ver >= 7 then 1 else 0)
				if len - cur < tailNeedB then return false, nil, "ERR_ANIMLIST_TRUNCATED" end
				local f40b = buffer.readu32(buf, cur); cur += 4
				local f44b = buffer.readu32(buf, cur); cur += 4
				local f48b = buffer.readu32(buf, cur); cur += 4
				local b4c = buffer.readu8(buf, cur); cur += 1
				local u50 = buffer.readu32(buf, cur); cur += 4
				local f54b = buffer.readu32(buf, cur); cur += 4
				local b4d = 0
				if ver >= 7 then b4d = buffer.readu8(buf, cur); cur += 1 end
				if bit32.band(f40b, 0x7F800000) == 0x7F800000 or bit32.band(f44b, 0x7F800000) == 0x7F800000
					or bit32.band(f48b, 0x7F800000) == 0x7F800000 or bit32.band(f54b, 0x7F800000) == 0x7F800000 then
					return false, nil, "ERR_ANIMLIST_NONFINITE_F32"
				end
				digest = fnvMixStr(fnvMixStr(fnvMixU32(digest, bit32.bxor(u04, u08, u50)), nameB), targetB)
				digest = fnvMixU32(fnvMixU32(digest, bit32.bxor(f40b, f44b, f48b, f54b)), bit32.bor(b4c, bit32.lshift(b4d, 8)))
				subB[bi] = {
					u04 = u04, u08 = u08, nameB = nameB, targetB = targetB,
					f40 = Float754.f32FromBits(f40b), f44 = Float754.f32FromBits(f44b), f48 = Float754.f32FromBits(f48b),
					b4c = b4c, u50 = u50, f54 = Float754.f32FromBits(f54b), b4d = b4d,
				}
			end

			local clip: AnimListClip = {
				clipName = clipName, startFrame = startFrame, endFrame = endFrame, modeFlags = modeFlags,
				speed = speed, flag40 = flag40, blendArg = blendArg, blendFrames = blendFrames,
				flag41 = flag41, flag42 = flag42, subCountA = subCountA, subCountB = subCountB, subA = subA, subB = subB,
			}
			clips[ci] = clip
			if clipByName[clipName] == nil then clipByName[clipName] = clip end
		end

		local pack: AnimListPack = {
			packName = packName, clipCount = clipCount, maxEndFrame = pMaxEnd,
			subACount = pSubA, subBCount = pSubB, clips = clips, clipByName = clipByName,
		}
		packs[pi] = pack
		packByName[packName] = pack
	end

	if cur ~= len then return false, nil, "ERR_ANIMLIST_TRAILING_BYTES" end
	return true, {
		version = ver, byteSize = len, packCount = packCount, clipCount = totalClips,
		subACount = totalSubA, subBCount = totalSubB, maxEndFrame = globalMaxEnd,
		exactEof = true, digestFnv1a = digest, packs = packs, packByName = packByName,
	}, nil
end

function AnimationListParser.findPack(list: ParsedAnimationList, packName: string): AnimListPack?
	return list.packByName[packName]
end

function AnimationListParser.findClip(list: ParsedAnimationList, packName: string, clipName: string): AnimListClip?
	local pack = list.packByName[packName]
	return if pack ~= nil then pack.clipByName[clipName] else nil
end

function AnimationListParser.validateAgainstAnimPack(list: ParsedAnimationList, packName: string, parsedAnimPack: ParsedAnimPack): AnimPackCrossValidation
	local pack = list.packByName[packName]
	if pack == nil then
		return {
			ok = false, packFound = false, packName = packName, clipCount = 0, maxEndFrame = 0,
			animPackFrames = parsedAnimPack.frameCount, animPackBones = parsedAnimPack.boneCount,
			inBoundsClips = 0, outOfBoundsClips = 0, digestFnv1a = fnvMixStr(FNV_OFFSET, packName),
		}
	end
	local inB, outB = 0, 0
	for i = 1, #pack.clips do
		local c = pack.clips[i]
		if c.startFrame <= c.endFrame and c.endFrame <= parsedAnimPack.frameCount then inB += 1 else outB += 1 end
	end
	local d = fnvMixU32(fnvMixU32(fnvMixU32(fnvMixU32(fnvMixU32(fnvMixStr(FNV_OFFSET, packName), pack.clipCount), parsedAnimPack.frameCount), parsedAnimPack.boneCount), inB), outB)
	return {
		ok = (outB == 0 and pack.clipCount > 0), packFound = true, packName = packName,
		clipCount = pack.clipCount, maxEndFrame = pack.maxEndFrame,
		animPackFrames = parsedAnimPack.frameCount, animPackBones = parsedAnimPack.boneCount,
		inBoundsClips = inB, outOfBoundsClips = outB, digestFnv1a = d,
	}
end

return AnimationListParser
