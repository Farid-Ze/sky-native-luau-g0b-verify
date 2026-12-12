--!strict
--!native
--!optimize 2

--[[
	src/platform/animpack_v11_parser.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (segregated from pure [EKSAK 1:1] core).
	Deterministic pure-Luau parser & skeletal pose evaluator for unmodified *Sky* `0.35.2`
	`.animpack` v11 binary containers (layout proven from `bin/libBootloader.so` `0x010E7670`).
	Backed read-only by frozen `[EKSAK 1:1]` `SLICE_06`, `SLICE_07`, `SLICE_11`, `SLICE_12`,
	`SLICE_13`, `Float754`, `Neon128`, and 0-ULP `LibmBionic`.
	Scenario B Lock: ZERO Roblox globals, ZERO `lerp`, ZERO host trig, fail-closed.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")
local LibmBionic = require("../vm/libm_bionic")
local Memory = require("../vm/memory")
local Neon128 = require("../vm/neon128")
local Slice06 = require("../core/sky_cape_integrity_and_flap")
local Slice07 = require("../core/sky_smoothdamp_3d_spring")
local Slice11 = require("../core/sky_mat3_to_quat_frecpe")
local Slice12 = require("../core/sky_mat3_normalize_and_disp_frsqrte")
local Slice13 = require("../core/sky_relative_pose_delta_solver")
local MeshDecoder = require("./mesh_decoder")

type LinearMemory = Memory.LinearMemory

export type AnimBone = {
	index: number, name: string, parentIndex: number,
	restSx: number, restSy: number, restSz: number,
	restQx: number, restQy: number, restQz: number, restQw: number,
	restTx: number, restTy: number, restTz: number,
}
export type AnimChannelBlock = {
	startFrame: number, endFrame: number, flags: number, quantizedTrans: boolean,
	transMinX: number, transMinY: number, transMinZ: number, transRngX: number, transRngY: number, transRngZ: number,
	constScaleOff: number, constScaleBones: { number }, constRotOff: number, constRotBones: { number },
	constTransOff: number, constTransBones: { number }, animScaleBones: { number }, animRotBones: { number }, animTransBones: { number },
	framesOff: number, frameStrideBytes: number,
}
export type ParsedAnimPack = {
	version: number, packId: string, boneCount: number, frameCount: number, fps: number, compressionType: number,
	boneNamePoolBytes: number, compressedSize: number, uncompressedSize: number, exactEof: boolean,
	bones: { AnimBone }, blocks: { AnimChannelBlock }, decompressedBuf: buffer, packDigestFnv1a: number,
}
export type JointPose = { boneIndex: number, name: string, parentIndex: number, localCFrame: { number }, worldCFrame: { number } }
export type RigPoseEval = {
	packId: string, timeSec: number, frameFloat: number, blockIndex: number, boneCount: number, capeWeight: number, hasRootHipDelta: boolean,
	rootX: number, rootY: number, rootZ: number, rootVx: number, rootVy: number, rootVz: number, joints: { JointPose }, poseDigestFnv1a: number,
}

local FNV1A_OFFSET, FNV1A_PRIME = 0x811C9DC5, 0x01000193
local INV_32767, INV_65535, MAX_BONES = 1.0 / 32767.0, 1.0 / 65535.0, 2048
local SCRATCH_BASE = 0x60000000
local scratchMem: LinearMemory = Memory.createLinear(16384, 4096)
local scratchCpu: AArch64Cpu.CpuState = AArch64Cpu.create(scratchMem, SCRATCH_BASE + 12288, 0, SCRATCH_BASE)
local ro13 = Slice13.mountRodata(scratchMem, 0x0400)
local OFF_CAPE, OFF_QUAT, OFF_CUR, OFF_TGT, OFF_VEL = 0x0020, 0x0060, 0x0080, 0x0090, 0x00A0
local OFF_MATA, OFF_MATB, OFF_HASD = 0x0100, 0x0140, 0x0180

local AnimPackV11 = {}

local function fnvU32(h: number, v: number): number
	local c = Int64.mul32(bit32.bxor(h, bit32.band(v, 0xFF)), FNV1A_PRIME)
	c = Int64.mul32(bit32.bxor(c, bit32.band(bit32.rshift(v, 8), 0xFF)), FNV1A_PRIME)
	c = Int64.mul32(bit32.bxor(c, bit32.band(bit32.rshift(v, 16), 0xFF)), FNV1A_PRIME)
	return Int64.mul32(bit32.bxor(c, bit32.band(bit32.rshift(v, 24), 0xFF)), FNV1A_PRIME)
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

local function bionicTrigF32(sym: string, x: number): number
	AArch64Cpu.resetRegisters(scratchCpu)
	scratchCpu.q0[1] = Float754.f32ToBits(x)
	LibmBionic.call(scratchCpu, sym)
	return Float754.f32FromBits(scratchCpu.q0[1])
end

local function normalizeQuat(x: number, y: number, z: number, w: number): (number, number, number, number)
	local m = sqrtF64Exact(x * x + y * y + z * z + w * w)
	if m <= 1e-8 or m ~= m then return 0, 0, 0, 1 end
	local inv = 1.0 / m
	return x * inv, y * inv, z * inv, w * inv
end

local function slerpQuat(ax: number, ay: number, az: number, aw: number, bx: number, by: number, bz: number, bw: number, u: number): (number, number, number, number)
	local dot = ax * bx + ay * by + az * bz + aw * bw
	if dot < 0 then bx, by, bz, bw, dot = -bx, -by, -bz, -bw, -dot end
	if dot > 0.9995 then return normalizeQuat(ax + (bx - ax) * u, ay + (by - ay) * u, az + (bz - az) * u, aw + (bw - aw) * u) end
	local theta = bionicTrigF32("acosf", math.min(dot, 1.0))
	local sinT = bionicTrigF32("sinf", theta)
	if math.abs(sinT) < 1e-6 then return normalizeQuat(ax + (bx - ax) * u, ay + (by - ay) * u, az + (bz - az) * u, aw + (bw - aw) * u) end
	local w0, w1 = bionicTrigF32("sinf", (1.0 - u) * theta) / sinT, bionicTrigF32("sinf", u * theta) / sinT
	return normalizeQuat(ax * w0 + bx * w1, ay * w0 + by * w1, az * w0 + bz * w1, aw * w0 + bw * w1)
end

local function quatToOrthonormalMat3(x: number, y: number, z: number, w: number): (number, number, number, number, number, number, number, number, number)
	local xx, yy, zz, xy, xz, yz, wx, wy, wz = x * x, y * y, z * z, x * y, x * z, y * z, w * x, w * y, w * z
	local c0 = Neon128.fromU32Lanes(Float754.f32ToBits(1 - 2 * (yy + zz)), Float754.f32ToBits(2 * (xy + wz)), Float754.f32ToBits(2 * (xz - wy)), 0)
	local c1 = Neon128.fromU32Lanes(Float754.f32ToBits(2 * (xy - wz)), Float754.f32ToBits(1 - 2 * (xx + zz)), Float754.f32ToBits(2 * (yz + wx)), 0)
	local c2 = Neon128.fromU32Lanes(Float754.f32ToBits(2 * (xz + wy)), Float754.f32ToBits(2 * (yz - wx)), Float754.f32ToBits(1 - 2 * (xx + yy)), 0)
	local n0, n1, n2 = Slice12.normalizeMat3Columns_012702FC(c0, c1, c2)
	return Float754.f32FromBits(n0.s0), Float754.f32FromBits(n1.s0), Float754.f32FromBits(n2.s0),
		Float754.f32FromBits(n0.s1), Float754.f32FromBits(n1.s1), Float754.f32FromBits(n2.s1),
		Float754.f32FromBits(n0.s2), Float754.f32FromBits(n1.s2), Float754.f32FromBits(n2.s2)
end

local function mulCFrame(a: { number }, b: { number }): { number }
	local ax, ay, az, a00, a01, a02, a10, a11, a12, a20, a21, a22 = a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12]
	local bx, by, bz, b00, b01, b02, b10, b11, b12, b20, b21, b22 = b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12]
	return {
		ax + a00 * bx + a01 * by + a02 * bz, ay + a10 * bx + a11 * by + a12 * bz, az + a20 * bx + a21 * by + a22 * bz,
		a00 * b00 + a01 * b10 + a02 * b20, a00 * b01 + a01 * b11 + a02 * b21, a00 * b02 + a01 * b12 + a02 * b22,
		a10 * b00 + a11 * b10 + a12 * b20, a10 * b01 + a11 * b11 + a12 * b21, a10 * b02 + a11 * b12 + a12 * b22,
		a20 * b00 + a21 * b10 + a22 * b20, a20 * b01 + a21 * b11 + a22 * b21, a20 * b02 + a21 * b12 + a22 * b22,
	}
end

function AnimPackV11.parse(raw: buffer): ParsedAnimPack
	local totalLen = buffer.len(raw)
	if totalLen < 85 then error("ERR_ANIMPACK_TRUNCATED: header < 85 B") end
	local version = buffer.readu32(raw, 0)
	if version < 7 or version > 11 then error(string.format("ERR_ANIMPACK_UNSUPPORTED_VERSION: %d", version)) end
	local packId = readCStringFixed(raw, 4, 64)
	local boneCount, frameCount, fps, ctype = buffer.readi32(raw, 68), buffer.readi32(raw, 72), buffer.readi32(raw, 76), buffer.readu8(raw, 80)
	local pos = 81
	local boneNamePool = boneCount * 64
	if version >= 10 then boneNamePool = buffer.readu32(raw, pos); pos += 4 end
	if boneCount <= 0 or boneCount > MAX_BONES or boneNamePool > boneCount * 64 then
		error(string.format("ERR_ANIMPACK_CORRUPT_SKELETON: bones=%d pool=%d", boneCount, boneNamePool))
	end
	if pos + boneCount * (if frameCount >= 1 then 132 else 68) > totalLen then error("ERR_ANIMPACK_TRUNCATED: bone table") end

	local bones = table.create(boneCount) :: { AnimBone }
	for bi = 1, boneCount do
		local bname = readCStringFixed(raw, pos, 64); pos += 64
		if frameCount >= 1 then
			for k = 0, 15 do readF32Strict(raw, pos + k * 4, "ERR_ANIMPACK_CORRUPT_SKELETON") end
			pos += 64
		end
		local parentIdx = buffer.readi32(raw, pos); pos += 4
		if parentIdx < 0 or parentIdx > boneCount then error("ERR_ANIMPACK_CORRUPT_SKELETON: parent OOB") end
		bones[bi] = { index = bi, name = bname, parentIndex = parentIdx, restSx = 1, restSy = 1, restSz = 1, restQx = 0, restQy = 0, restQz = 0, restQw = 1, restTx = 0, restTy = 0, restTz = 0 }
	end

	if frameCount >= 1 and fps >= 1 then
		if pos + boneCount * 40 > totalLen then error("ERR_ANIMPACK_TRUNCATED: rest pose") end
		for bi = 1, boneCount do
			local b = bones[bi]
			b.restSx, b.restSy, b.restSz = readF32Strict(raw, pos, "ERR_ANIMPACK_CORRUPT_SKELETON"), readF32Strict(raw, pos + 4, "ERR_ANIMPACK_CORRUPT_SKELETON"), readF32Strict(raw, pos + 8, "ERR_ANIMPACK_CORRUPT_SKELETON")
			b.restQx, b.restQy, b.restQz, b.restQw = readF32Strict(raw, pos + 12, "ERR_ANIMPACK_CORRUPT_SKELETON"), readF32Strict(raw, pos + 16, "ERR_ANIMPACK_CORRUPT_SKELETON"), readF32Strict(raw, pos + 20, "ERR_ANIMPACK_CORRUPT_SKELETON"), readF32Strict(raw, pos + 24, "ERR_ANIMPACK_CORRUPT_SKELETON")
			b.restTx, b.restTy, b.restTz = readF32Strict(raw, pos + 28, "ERR_ANIMPACK_CORRUPT_SKELETON"), readF32Strict(raw, pos + 32, "ERR_ANIMPACK_CORRUPT_SKELETON"), readF32Strict(raw, pos + 36, "ERR_ANIMPACK_CORRUPT_SKELETON")
			pos += 40
		end
	end

	local compSize: number
	local uncompSize: number
	local dec: buffer
	if ctype == 1 or ctype == 2 then
		if pos + (if version >= 9 then 8 else 4) > totalLen then error("ERR_ANIMPACK_TRUNCATED: lz4 header") end
		compSize = buffer.readu32(raw, pos); pos += 4
		uncompSize = if version >= 9 then buffer.readu32(raw, pos) else 0x300000
		if version >= 9 then pos += 4 end
		if pos + compSize > totalLen then error("ERR_ANIMPACK_TRUNCATED: lz4 body") end
		dec = MeshDecoder.decompressLz4Block(raw, pos, compSize, uncompSize); pos += compSize
	else
		compSize, uncompSize = totalLen - pos, totalLen - pos
		dec = buffer.create(uncompSize); buffer.copy(dec, 0, raw, pos, uncompSize); pos = totalLen
	end

	local dlen, headerNeed = buffer.len(dec), if version >= 10 then 24 else 20
	if headerNeed + boneCount * 40 > dlen then error("ERR_ANIMPACK_TRUNCATED: payload header") end
	local blockCount, dpos, rotBytes = buffer.readu32(dec, 0), headerNeed + boneCount * 40, if ctype == 2 then 8 else 16
	local blocks = table.create(blockCount) :: { AnimChannelBlock }
	for blkIdx = 1, blockCount do
		if dpos + 12 + (if version >= 9 then 24 else 0) + (if version >= 11 then 24 else 0) + boneCount > dlen then error("ERR_ANIMPACK_TRUNCATED: block header") end
		local sf: number, ef: number, bflags: number = buffer.readi32(dec, dpos), buffer.readi32(dec, dpos + 4), buffer.readu32(dec, dpos + 8)
		dpos += 12 + (if version >= 9 then 24 else 0)
		local tMinX, tMinY, tMinZ, tRngX, tRngY, tRngZ = -20.0, -20.0, -20.0, 40.0, 40.0, 40.0
		if version >= 11 then
			tMinX, tMinY, tMinZ = readF32Strict(dec, dpos, "ERR_ANIMPACK_CORRUPT_SKELETON"), readF32Strict(dec, dpos + 4, "ERR_ANIMPACK_CORRUPT_SKELETON"), readF32Strict(dec, dpos + 8, "ERR_ANIMPACK_CORRUPT_SKELETON")
			tRngX, tRngY, tRngZ = readF32Strict(dec, dpos + 12, "ERR_ANIMPACK_CORRUPT_SKELETON"), readF32Strict(dec, dpos + 16, "ERR_ANIMPACK_CORRUPT_SKELETON"), readF32Strict(dec, dpos + 20, "ERR_ANIMPACK_CORRUPT_SKELETON")
			dpos += 24
		end
		local masksOff = dpos; dpos += boneCount
		local cScl, aScl, cRot, aRot, cTrn, aTrn = {}, {}, {}, {}, {}, {}
		for bi = 1, boneCount do
			local m = buffer.readu8(dec, masksOff + bi - 1)
			if bit32.band(m, 0x08) ~= 0 then table.insert(cScl, bi) end
			if bit32.band(m, 0x01) ~= 0 then table.insert(aScl, bi) end
			if bit32.band(m, 0x10) ~= 0 then table.insert(cRot, bi) end
			if bit32.band(m, 0x02) ~= 0 then table.insert(aRot, bi) end
			if bit32.band(m, 0x20) ~= 0 then table.insert(cTrn, bi) end
			if bit32.band(m, 0x04) ~= 0 then table.insert(aTrn, bi) end
		end
		local qTrans = (ctype == 2) and (bit32.band(bflags, 1) ~= 0)
		local trnBytes = if qTrans then 6 else 12
		local cSclOff = dpos; dpos += #cScl * 12
		local cRotOff = dpos; dpos += #cRot * rotBytes
		local cTrnOff = dpos; dpos += #cTrn * trnBytes
		local framesOff, frameStride = dpos, #aScl * 12 + #aRot * rotBytes + #aTrn * trnBytes
		dpos += (if ef >= sf then (ef - sf + 1) else 0) * frameStride
		if dpos > dlen then error("ERR_ANIMPACK_TRUNCATED: block samples") end
		blocks[blkIdx] = {
			startFrame = sf, endFrame = ef, flags = bflags, quantizedTrans = qTrans,
			transMinX = tMinX, transMinY = tMinY, transMinZ = tMinZ, transRngX = tRngX, transRngY = tRngY, transRngZ = tRngZ,
			constScaleOff = cSclOff, constScaleBones = cScl, constRotOff = cRotOff, constRotBones = cRot,
			constTransOff = cTrnOff, constTransBones = cTrn, animScaleBones = aScl, animRotBones = aRot, animTransBones = aTrn,
			framesOff = framesOff, frameStrideBytes = frameStride,
		}
	end

	local h = fnvU32(fnvU32(fnvU32(fnvU32(FNV1A_OFFSET, version), boneCount), frameCount), blockCount)
	for bi = 1, boneCount do h = fnvU32(h, bones[bi].parentIndex) end
	return {
		version = version, packId = packId, boneCount = boneCount, frameCount = frameCount, fps = fps,
		compressionType = ctype, boneNamePoolBytes = boneNamePool, compressedSize = compSize, uncompressedSize = uncompSize,
		exactEof = (pos == totalLen) and (dpos == dlen), bones = bones, blocks = blocks, decompressedBuf = dec, packDigestFnv1a = h,
	}
end

local function sampleRot(dec: buffer, off: number, ctype: number): (number, number, number, number)
	if ctype == 2 then
		return normalizeQuat(buffer.readi16(dec, off) * INV_32767, buffer.readi16(dec, off + 2) * INV_32767, buffer.readi16(dec, off + 4) * INV_32767, buffer.readi16(dec, off + 6) * INV_32767)
	end
	return normalizeQuat(buffer.readf32(dec, off), buffer.readf32(dec, off + 4), buffer.readf32(dec, off + 8), buffer.readf32(dec, off + 12))
end
local function sampleTrans(dec: buffer, off: number, blk: AnimChannelBlock): (number, number, number)
	if blk.quantizedTrans then
		return blk.transMinX + buffer.readu16(dec, off) * INV_65535 * blk.transRngX, blk.transMinY + buffer.readu16(dec, off + 2) * INV_65535 * blk.transRngY, blk.transMinZ + buffer.readu16(dec, off + 4) * INV_65535 * blk.transRngZ
	end
	return buffer.readf32(dec, off), buffer.readf32(dec, off + 4), buffer.readf32(dec, off + 8)
end

local function sampleFrame(pack: ParsedAnimPack, blk: AnimChannelBlock?, frameIdx: number): ({ number }, { number }, { number }, { number }, { number }, { number }, { number })
	local bc = pack.boneCount
	local qx, qy, qz, qw = table.create(bc), table.create(bc), table.create(bc), table.create(bc)
	local tx, ty, tz = table.create(bc), table.create(bc), table.create(bc)
	for bi = 1, bc do
		local b = pack.bones[bi]
		qx[bi], qy[bi], qz[bi], qw[bi], tx[bi], ty[bi], tz[bi] = b.restQx, b.restQy, b.restQz, b.restQw, b.restTx, b.restTy, b.restTz
	end
	if blk == nil then return qx, qy, qz, qw, tx, ty, tz end
	local dec, rotBytes, trnBytes = pack.decompressedBuf, if pack.compressionType == 2 then 8 else 16, if blk.quantizedTrans then 6 else 12
	for i, bi in ipairs(blk.constRotBones) do qx[bi], qy[bi], qz[bi], qw[bi] = sampleRot(dec, blk.constRotOff + (i - 1) * rotBytes, pack.compressionType) end
	for i, bi in ipairs(blk.constTransBones) do tx[bi], ty[bi], tz[bi] = sampleTrans(dec, blk.constTransOff + (i - 1) * trnBytes, blk) end
	if blk.endFrame >= blk.startFrame then
		local fOff = blk.framesOff + math.clamp(frameIdx - blk.startFrame, 0, blk.endFrame - blk.startFrame) * blk.frameStrideBytes + #blk.animScaleBones * 12
		for i, bi in ipairs(blk.animRotBones) do qx[bi], qy[bi], qz[bi], qw[bi] = sampleRot(dec, fOff + (i - 1) * rotBytes, pack.compressionType) end
		local tOff = fOff + #blk.animRotBones * rotBytes
		for i, bi in ipairs(blk.animTransBones) do tx[bi], ty[bi], tz[bi] = sampleTrans(dec, tOff + (i - 1) * trnBytes, blk) end
	end
	return qx, qy, qz, qw, tx, ty, tz
end

function AnimPackV11.evaluateRigPoseAtTime(pack: ParsedAnimPack, timeSec: number, prevPose: RigPoseEval?, dtSec: number?): RigPoseEval
	local fps, maxF = if pack.fps > 0 then pack.fps else 30, if pack.frameCount > 0 then pack.frameCount - 1 else 0
	local fFloat = math.clamp(if timeSec == timeSec then timeSec * fps else 0, 0, maxF)
	local f0, f1 = math.floor(fFloat), math.min(math.floor(fFloat) + 1, maxF)
	local u, chosenIdx = fFloat - f0, 0
	for idx, blk in ipairs(pack.blocks) do
		if f0 >= blk.startFrame and f0 <= blk.endFrame then chosenIdx = idx; break end
	end
	if chosenIdx == 0 and #pack.blocks > 0 then chosenIdx = 1 end

	buffer.writeu32(scratchMem.buf, OFF_CAPE + Slice06.CAPE_FADE_OUT_TIMER_OFF, Float754.f32ToBits(u + 0.5))
	buffer.writeu32(scratchMem.buf, OFF_CAPE + Slice06.CAPE_FADE_IN_TIMER_OFF, 0)
	local capeWeight = Float754.f32FromBits(Slice06.evalCapeIntegrityCurve_01827824(scratchMem, OFF_CAPE))

	local activeBlk: AnimChannelBlock? = if chosenIdx > 0 then pack.blocks[chosenIdx] else nil
	local qx0, qy0, qz0, qw0, tx0, ty0, tz0 = sampleFrame(pack, activeBlk, f0)
	local qx1, qy1, qz1, qw1, tx1, ty1, tz1 = sampleFrame(pack, activeBlk, f1)

	local rootX, rootY, rootZ = tx0[1] + (tx1[1] - tx0[1]) * u, ty0[1] + (ty1[1] - ty0[1]) * u, tz0[1] + (tz1[1] - tz0[1]) * u
	local rootVx, rootVy, rootVz = 0.0, 0.0, 0.0
	if prevPose ~= nil and dtSec ~= nil and dtSec > 0 then
		Neon128.storeQ128(scratchMem, OFF_CUR, Neon128.fromU32Lanes(Float754.f32ToBits(prevPose.rootX), Float754.f32ToBits(prevPose.rootY), Float754.f32ToBits(prevPose.rootZ), 0))
		Neon128.storeQ128(scratchMem, OFF_TGT, Neon128.fromU32Lanes(Float754.f32ToBits(rootX), Float754.f32ToBits(rootY), Float754.f32ToBits(rootZ), 0))
		Neon128.storeQ128(scratchMem, OFF_VEL, Neon128.fromU32Lanes(Float754.f32ToBits(prevPose.rootVx), Float754.f32ToBits(prevPose.rootVy), Float754.f32ToBits(prevPose.rootVz), 0))
		local sm = Slice07.smoothDamp3D_0298454C(scratchMem, OFF_CUR, OFF_TGT, OFF_VEL, Float754.f32ToBits(0.08), Float754.f32ToBits(50.0), Float754.f32ToBits(math.clamp(dtSec, 1.0 / 240.0, 0.1)))
		local nv = Neon128.loadQ128(scratchMem, OFF_VEL)
		rootX, rootY, rootZ = Float754.f32FromBits(sm.s0), Float754.f32FromBits(sm.s1), Float754.f32FromBits(sm.s2)
		rootVx, rootVy, rootVz = Float754.f32FromBits(nv.s0), Float754.f32FromBits(nv.s1), Float754.f32FromBits(nv.s2)
	end

	local bc = pack.boneCount
	local joints = table.create(bc) :: { JointPose }
	local h = fnvU32(fnvU32(FNV1A_OFFSET, bc), Float754.f32ToBits(capeWeight))
	for bi = 1, bc do
		local b = pack.bones[bi]
		local rx, ry, rz, rw = slerpQuat(qx0[bi], qy0[bi], qz0[bi], qw0[bi], qx1[bi], qy1[bi], qz1[bi], qw1[bi], u)
		local r00, r01, r02, r10, r11, r12, r20, r21, r22 = quatToOrthonormalMat3(rx, ry, rz, rw)
		local px = if bi == 1 then rootX else (tx0[bi] + (tx1[bi] - tx0[bi]) * u)
		local py = if bi == 1 then rootY else (ty0[bi] + (ty1[bi] - ty0[bi]) * u)
		local pz = if bi == 1 then rootZ else (tz0[bi] + (tz1[bi] - tz0[bi]) * u)
		local loc = { px, py, pz, r00, r01, r02, r10, r11, r12, r20, r21, r22 }
		local wrd = if b.parentIndex >= 1 and b.parentIndex < bi then mulCFrame(joints[b.parentIndex].worldCFrame, loc) else loc
		joints[bi] = { boneIndex = bi, name = b.name, parentIndex = b.parentIndex, localCFrame = loc, worldCFrame = wrd }
		h = fnvU32(fnvU32(fnvU32(h, Float754.f32ToBits(wrd[1])), Float754.f32ToBits(wrd[2])), Float754.f32ToBits(wrd[3]))
	end

	local wRoot, wChild = joints[1].worldCFrame, if bc >= 3 then joints[3].worldCFrame else joints[1].worldCFrame
	Slice11.mat3ToQuat_00DEF8A0(scratchMem, OFF_QUAT,
		Neon128.fromU32Lanes(Float754.f32ToBits(wRoot[4]), Float754.f32ToBits(wRoot[7]), Float754.f32ToBits(wRoot[10]), 0),
		Neon128.fromU32Lanes(Float754.f32ToBits(wRoot[5]), Float754.f32ToBits(wRoot[8]), Float754.f32ToBits(wRoot[11]), 0),
		Neon128.fromU32Lanes(Float754.f32ToBits(wRoot[6]), Float754.f32ToBits(wRoot[9]), Float754.f32ToBits(wRoot[12]), 0))
	h = fnvU32(h, buffer.readu32(scratchMem.buf, OFF_QUAT + 12))

	local function writeMat(off: number, cf: { number })
		Neon128.storeQ128(scratchMem, off, Neon128.fromU32Lanes(Float754.f32ToBits(cf[4]), Float754.f32ToBits(cf[7]), Float754.f32ToBits(cf[10]), 0))
		Neon128.storeQ128(scratchMem, off + 16, Neon128.fromU32Lanes(Float754.f32ToBits(cf[5]), Float754.f32ToBits(cf[8]), Float754.f32ToBits(cf[11]), 0))
		Neon128.storeQ128(scratchMem, off + 32, Neon128.fromU32Lanes(Float754.f32ToBits(cf[6]), Float754.f32ToBits(cf[9]), Float754.f32ToBits(cf[12]), 0))
		Neon128.storeQ128(scratchMem, off + 48, Neon128.fromU32Lanes(Float754.f32ToBits(cf[1]), Float754.f32ToBits(cf[2]), Float754.f32ToBits(cf[3]), 0x3F800000))
	end
	writeMat(OFF_MATA, wRoot)
	writeMat(OFF_MATB, wChild)
	buffer.writeu8(scratchMem.buf, OFF_HASD, 0)
	local d0 = Slice13.computeRelativePoseDelta_022B5A1C(scratchMem, ro13, OFF_MATA, OFF_MATB, OFF_HASD)
	return {
		packId = pack.packId, timeSec = timeSec, frameFloat = fFloat, blockIndex = chosenIdx, boneCount = bc,
		capeWeight = capeWeight, hasRootHipDelta = buffer.readu8(scratchMem.buf, OFF_HASD) ~= 0,
		rootX = rootX, rootY = rootY, rootZ = rootZ, rootVx = rootVx, rootVy = rootVy, rootVz = rootVz,
		joints = joints, poseDigestFnv1a = fnvU32(h, d0.s0),
	}
end

return AnimPackV11
