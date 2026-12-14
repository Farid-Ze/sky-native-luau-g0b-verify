--!strict
--!native
--!optimize 2

--[[
	src/platform/mesh_skinning_solver.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (segregated from pure [EKSAK 1:1] core).
	Deterministic pure-Luau skinned `.mesh` v32 extractor & 4-weight Linear Blend Skinning (LBS)
	solver for unmodified *Sky* `0.35.2` `Char*.mesh` + embedded `.animpack` v11 tails.
	Backed read-only by `MeshDecoder`, `AnimPackV11` (`SLICE_06`/`07`/`11`/`12`/`13` + `LibmBionic`),
	and `Float754.sqrtF64Bits`. Zero Roblox globals, zero `lerp`, zero host math, zero dummy rigs.
]]

local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")
local AnimPackV11 = require("./animpack_v11_parser")
local MeshDecoder = require("./mesh_decoder")

export type SkinnedBoneBind = { index: number, name: string, parentIndex: number, invBindColMajor: { number } }
export type DecodedSkinnedMesh = {
	baseMesh: MeshDecoder.DecodedSkyMesh, vertexCount: number, boneCount: number, bones: { SkinnedBoneBind },
	jointIndicesBuffer: buffer, jointWeightsBuffer: buffer, embeddedAnimPack: AnimPackV11.ParsedAnimPack?,
	hasEmbeddedAnimClip: boolean, maxActiveJointIndex: number, skinDigestFnv1a: number,
}
export type DeformedSkinnedMesh = {
	meshName: string, packId: string, timeSec: number, frameFloat: number, vertexCount: number, boneCount: number,
	deformedPositionsBuffer: buffer, deformedNormalsBuffer: buffer, boneLocalTransforms: { { number } },
	poseEval: AnimPackV11.RigPoseEval, bboxMinX: number, bboxMinY: number, bboxMinZ: number,
	bboxMaxX: number, bboxMaxY: number, bboxMaxZ: number, skinningDigestFnv1a: number,
}

local FNV1A_PRIME = 0x01000193
local MESH_V32_HEADER_BYTES, LOD_HEADER_BYTES, MAX_BONES = 0x5A, 0xB3, 2048

local MeshSkinningSolver = {}

local function fnvByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
end
local function fnvU32(h: number, v: number): number
	return fnvByte(fnvByte(fnvByte(fnvByte(h, v), bit32.rshift(v, 8)), bit32.rshift(v, 16)), bit32.rshift(v, 24))
end
local function fnvBuf(h: number, b: buffer, len: number): number
	local c = h
	for i = 0, len - 1 do c = fnvByte(c, buffer.readu8(b, i)) end
	return c
end
local function readF32Strict(b: buffer, off: number, code: string): number
	local bits = buffer.readu32(b, off)
	if bit32.band(bits, 0x7F800000) == 0x7F800000 then error(string.format("%s: non-finite f32 at 0x%X", code, off)) end
	return Float754.f32FromBits(bits)
end
local function readCStringFixed(b: buffer, off: number, maxLen: number): string
	for i = 0, maxLen - 1 do
		if buffer.readu8(b, off + i) == 0 then return buffer.readstring(b, off, i) end
	end
	return buffer.readstring(b, off, maxLen)
end
local function sqrtF64Exact(x: number): number
	if x <= 0 then return 0 end
	local lo, hi = Float754.f64ToBits(x)
	local rLo, rHi = Float754.sqrtF64Bits(lo, hi)
	return Float754.f64FromBits(rLo, rHi)
end

local function parseBoneBindsFromAnimBuf(animBuf: buffer): (number, number, { SkinnedBoneBind })
	local len = buffer.len(animBuf)
	if len < 85 then error("ERR_SKIN_TRUNCATED_SKELETON: animpack header < 85 B") end
	local ver = buffer.readu32(animBuf, 0)
	if ver < 7 or ver > 11 then error(string.format("ERR_SKIN_UNSUPPORTED_SKELETON_VERSION: %d", ver)) end
	local boneCount, frameCount = buffer.readi32(animBuf, 68), buffer.readi32(animBuf, 72)
	local pos = if ver >= 10 then 85 else 81
	if boneCount <= 0 or boneCount > MAX_BONES or pos + boneCount * 132 > len then
		error(string.format("ERR_SKIN_CORRUPT_SKELETON: bones=%d len=%d", boneCount, len))
	end
	local bones = table.create(boneCount) :: { SkinnedBoneBind }
	for bi = 1, boneCount do
		local bname = readCStringFixed(animBuf, pos, 64); pos += 64
		local invM = table.create(16) :: { number }
		for k = 0, 15 do invM[k + 1] = readF32Strict(animBuf, pos + k * 4, "ERR_SKIN_CORRUPT_INVBIND") end
		pos += 64
		local parentIdx = buffer.readi32(animBuf, pos); pos += 4
		if parentIdx < 0 or parentIdx > boneCount then error("ERR_SKIN_CORRUPT_SKELETON: parent OOB") end
		bones[bi] = { index = bi, name = bname, parentIndex = parentIdx, invBindColMajor = invM }
	end
	return boneCount, frameCount, bones
end

function MeshSkinningSolver.decodeSkinnedMeshV32(meshBuf: buffer, extAnimBufOpt: buffer?): DecodedSkinnedMesh
	local totalLen = buffer.len(meshBuf)
	local baseMesh = MeshDecoder.decodeSkyMeshV32(meshBuf)
	if not baseMesh.isSkinned then error("ERR_SKIN_NOT_SKINNED: mesh has zero skinning influences") end

	local isLz4 = buffer.readu32(meshBuf, 0x4E) ~= 0
	local compBytes, uncompBytes = buffer.readu32(meshBuf, 0x52), buffer.readu32(meshBuf, 0x56)
	local payload: buffer
	local tailOff: number
	if isLz4 then
		payload = MeshDecoder.decompressLz4Block(meshBuf, MESH_V32_HEADER_BYTES, compBytes, uncompBytes)
		tailOff = MESH_V32_HEADER_BYTES + compBytes
	else
		local rawLen = totalLen - MESH_V32_HEADER_BYTES
		payload = buffer.create(rawLen)
		buffer.copy(payload, 0, meshBuf, MESH_V32_HEADER_BYTES, rawLen)
		tailOff = totalLen
	end

	local animSrcBuf: buffer? = extAnimBufOpt
	if animSrcBuf == nil and totalLen - tailOff >= 85 then
		local tLen = totalLen - tailOff
		local tailCopy = buffer.create(tLen)
		buffer.copy(tailCopy, 0, meshBuf, tailOff, tLen)
		animSrcBuf = tailCopy
	end
	if animSrcBuf == nil then error("ERR_SKIN_NO_SKELETON: no embedded or external .animpack v11") end

	local boneCount, frameCount, bones = parseBoneBindsFromAnimBuf(animSrcBuf)
	local embeddedClip: AnimPackV11.ParsedAnimPack? = if frameCount >= 1 then AnimPackV11.parse(animSrcBuf) else nil

	local vCount = baseMesh.vertexCount
	local skinOff = LOD_HEADER_BYTES + vCount * 36
	if skinOff + vCount * 8 > buffer.len(payload) then error("ERR_SKIN_TRUNCATED_STREAM") end

	local jIdxBuf, jWgtBuf, maxJoint = buffer.create(vCount * 4), buffer.create(vCount * 16), 0
	for v = 0, vCount - 1 do
		local s = skinOff + v * 8
		local j0, j1, j2, j3 = buffer.readu8(payload, s), buffer.readu8(payload, s + 1), buffer.readu8(payload, s + 2), buffer.readu8(payload, s + 3)
		local w0, w1, w2, w3 = buffer.readu8(payload, s + 4), buffer.readu8(payload, s + 5), buffer.readu8(payload, s + 6), buffer.readu8(payload, s + 7)
		local wSum = w0 + w1 + w2 + w3
		if wSum < 254 or wSum > 256 then error(string.format("ERR_SKIN_BAD_WEIGHTS: v=%d sum=%d", v, wSum)) end
		if (w0 > 0 and (j0 == 0 or j0 > boneCount)) or (w1 > 0 and (j1 == 0 or j1 > boneCount))
			or (w2 > 0 and (j2 == 0 or j2 > boneCount)) or (w3 > 0 and (j3 == 0 or j3 > boneCount)) then
			error(string.format("ERR_SKIN_JOINT_OOB: v=%d boneCount=%d", v, boneCount))
		end
		if w0 > 0 and j0 > maxJoint then maxJoint = j0 end
		if w1 > 0 and j1 > maxJoint then maxJoint = j1 end
		if w2 > 0 and j2 > maxJoint then maxJoint = j2 end
		if w3 > 0 and j3 > maxJoint then maxJoint = j3 end

		local invSum, jDst, wDst = 1.0 / wSum, v * 4, v * 16
		buffer.writeu8(jIdxBuf, jDst, j0); buffer.writeu8(jIdxBuf, jDst + 1, j1)
		buffer.writeu8(jIdxBuf, jDst + 2, j2); buffer.writeu8(jIdxBuf, jDst + 3, j3)
		buffer.writef32(jWgtBuf, wDst, w0 * invSum); buffer.writef32(jWgtBuf, wDst + 4, w1 * invSum)
		buffer.writef32(jWgtBuf, wDst + 8, w2 * invSum); buffer.writef32(jWgtBuf, wDst + 12, w3 * invSum)
	end

	local h = fnvBuf(fnvBuf(fnvU32(fnvU32(baseMesh.geometryDigestFnv1a, boneCount), maxJoint), jIdxBuf, vCount * 4), jWgtBuf, vCount * 16)
	return {
		baseMesh = baseMesh, vertexCount = vCount, boneCount = boneCount, bones = bones,
		jointIndicesBuffer = jIdxBuf, jointWeightsBuffer = jWgtBuf, embeddedAnimPack = embeddedClip,
		hasEmbeddedAnimClip = embeddedClip ~= nil, maxActiveJointIndex = maxJoint, skinDigestFnv1a = h,
	}
end

function MeshSkinningSolver.deformMeshLbsAtTime(
	skinned: DecodedSkinnedMesh, animPackOpt: AnimPackV11.ParsedAnimPack?, timeSec: number,
	prevPoseOpt: AnimPackV11.RigPoseEval?, dtSecOpt: number?
): DeformedSkinnedMesh
	if timeSec ~= timeSec or math.abs(timeSec) == math.huge then error("ERR_SKIN_NONFINITE_TIME") end
	local pack = if animPackOpt ~= nil then animPackOpt else skinned.embeddedAnimPack
	if pack == nil then error("ERR_SKIN_NO_ANIMPACK") end
	local bc = skinned.boneCount
	if pack.boneCount ~= bc then error(string.format("ERR_SKIN_BONE_COUNT_MISMATCH: %d vs %d", bc, pack.boneCount)) end

	local pose = AnimPackV11.evaluateRigPoseAtTime(pack, timeSec, prevPoseOpt, dtSecOpt)
	local s00, s01, s02, s03 = table.create(bc, 0.0), table.create(bc, 0.0), table.create(bc, 0.0), table.create(bc, 0.0)
	local s10, s11, s12, s13 = table.create(bc, 0.0), table.create(bc, 0.0), table.create(bc, 0.0), table.create(bc, 0.0)
	local s20, s21, s22, s23 = table.create(bc, 0.0), table.create(bc, 0.0), table.create(bc, 0.0), table.create(bc, 0.0)
	local boneLocals = table.create(bc) :: { { number } }

	for j = 1, bc do
		local wcf, im = pose.joints[j].worldCFrame, skinned.bones[j].invBindColMajor
		boneLocals[j] = pose.joints[j].localCFrame
		local tx, ty, tz, r00, r01, r02, r10, r11, r12, r20, r21, r22 = wcf[1], wcf[2], wcf[3], wcf[4], wcf[5], wcf[6], wcf[7], wcf[8], wcf[9], wcf[10], wcf[11], wcf[12]
		local c0x, c0y, c0z, c1x, c1y, c1z = im[1], im[2], im[3], im[5], im[6], im[7]
		local c2x, c2y, c2z, c3x, c3y, c3z = im[9], im[10], im[11], im[13], im[14], im[15]
		s00[j], s01[j], s02[j], s03[j] = r00 * c0x + r01 * c0y + r02 * c0z, r00 * c1x + r01 * c1y + r02 * c1z, r00 * c2x + r01 * c2y + r02 * c2z, r00 * c3x + r01 * c3y + r02 * c3z + tx
		s10[j], s11[j], s12[j], s13[j] = r10 * c0x + r11 * c0y + r12 * c0z, r10 * c1x + r11 * c1y + r12 * c1z, r10 * c2x + r11 * c2y + r12 * c2z, r10 * c3x + r11 * c3y + r12 * c3z + ty
		s20[j], s21[j], s22[j], s23[j] = r20 * c0x + r21 * c0y + r22 * c0z, r20 * c1x + r21 * c1y + r22 * c1z, r20 * c2x + r21 * c2y + r22 * c2z, r20 * c3x + r21 * c3y + r22 * c3z + tz
	end

	local vCount = skinned.vertexCount
	local posIn, nrmIn, jIdxBuf, jWgtBuf = skinned.baseMesh.positionsBuffer, skinned.baseMesh.normalsBuffer, skinned.jointIndicesBuffer, skinned.jointWeightsBuffer
	local posOut, nrmOut = buffer.create(vCount * 12), buffer.create(vCount * 12)
	local minX, minY, minZ, maxX, maxY, maxZ = 1e30, 1e30, 1e30, -1e30, -1e30, -1e30

	for v = 0, vCount - 1 do
		local pOff, jOff, wOff = v * 12, v * 4, v * 16
		local px, py, pz = buffer.readf32(posIn, pOff), buffer.readf32(posIn, pOff + 4), buffer.readf32(posIn, pOff + 8)
		local nx, ny, nz = buffer.readf32(nrmIn, pOff), buffer.readf32(nrmIn, pOff + 4), buffer.readf32(nrmIn, pOff + 8)
		local ox, oy, oz, onx, ony, onz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
		for k = 0, 3 do
			local w = buffer.readf32(jWgtBuf, wOff + k * 4)
			if w > 0.0 then
				local j = buffer.readu8(jIdxBuf, jOff + k)
				ox += w * (s00[j] * px + s01[j] * py + s02[j] * pz + s03[j])
				oy += w * (s10[j] * px + s11[j] * py + s12[j] * pz + s13[j])
				oz += w * (s20[j] * px + s21[j] * py + s22[j] * pz + s23[j])
				onx += w * (s00[j] * nx + s01[j] * ny + s02[j] * nz)
				ony += w * (s10[j] * nx + s11[j] * ny + s12[j] * nz)
				onz += w * (s20[j] * nx + s21[j] * ny + s22[j] * nz)
			end
		end
		local nLen = sqrtF64Exact(onx * onx + ony * ony + onz * onz)
		if nLen > 1e-8 then local invN = 1.0 / nLen; onx, ony, onz = onx * invN, ony * invN, onz * invN else onx, ony, onz = 0.0, 1.0, 0.0 end
		buffer.writef32(posOut, pOff, ox); buffer.writef32(posOut, pOff + 4, oy); buffer.writef32(posOut, pOff + 8, oz)
		buffer.writef32(nrmOut, pOff, onx); buffer.writef32(nrmOut, pOff + 4, ony); buffer.writef32(nrmOut, pOff + 8, onz)
		if ox < minX then minX = ox end; if oy < minY then minY = oy end; if oz < minZ then minZ = oz end
		if ox > maxX then maxX = ox end; if oy > maxY then maxY = oy end; if oz > maxZ then maxZ = oz end
	end

	return {
		meshName = skinned.baseMesh.name, packId = pack.packId, timeSec = timeSec, frameFloat = pose.frameFloat,
		vertexCount = vCount, boneCount = bc, deformedPositionsBuffer = posOut, deformedNormalsBuffer = nrmOut,
		boneLocalTransforms = boneLocals, poseEval = pose,
		bboxMinX = minX, bboxMinY = minY, bboxMinZ = minZ, bboxMaxX = maxX, bboxMaxY = maxY, bboxMaxZ = maxZ,
		skinningDigestFnv1a = fnvBuf(fnvBuf(pose.poseDigestFnv1a, posOut, vCount * 12), nrmOut, vCount * 12),
	}
end

return MeshSkinningSolver
