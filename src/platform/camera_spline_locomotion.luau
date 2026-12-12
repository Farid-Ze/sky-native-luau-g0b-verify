--!strict
--!native
--!optimize 2

--[[
	src/platform/camera_spline_locomotion.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (segregated from pure [EKSAK 1:1] core).
	Pure-Luau deterministic camera spline & free-fly locomotion driver backed strictly by frozen
	pure `[EKSAK 1:1]` Sky 0.35.2 kernels (`SLICE_07` smoothDamp3D_0298454C, `SLICE_10`
	buildGateOrthonormalBasis_01291298, `SLICE_11` mat3ToQuat_00DEF8A0, `SLICE_12`
	normalizeMat3Columns_012702FC, `SLICE_13` computeRelativePoseDelta_022B5A1C, `SLICE_38`
	0-ULP Bionic `libm` trig) and `Float754.sqrtF64Bits`.
	ZERO Roblox globals, ZERO `task.*`, ZERO `math.lerp`/`vector.lerp`, ZERO host transcendentals.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")
local LibmBionic = require("../vm/libm_bionic")
local Memory = require("../vm/memory")
local Neon128 = require("../vm/neon128")
local Slice07 = require("../core/sky_smoothdamp_3d_spring")
local Slice10 = require("../core/sky_gate_orthonormal_basis")
local Slice11 = require("../core/sky_mat3_to_quat_frecpe")
local Slice12 = require("../core/sky_mat3_normalize_and_disp_frsqrte")
local Slice13 = require("../core/sky_relative_pose_delta_solver")
local LevelTgclParser = require("./level_tgcl_parser")

type LinearMemory = Memory.LinearMemory
type Q128 = Neon128.Q128

export type CameraTrackNode = {
	name: string,
	px: number, py: number, pz: number,
	qx: number, qy: number, qz: number, qw: number,
	fov: number, panSpeed: number, rollSpeed: number,
}
export type CameraTrack = { sourceKind: string, nodes: { CameraTrackNode }, digestFnv1a: number }
export type CameraPoseEval = {
	px: number, py: number, pz: number,
	cframeComponents: { number },
	focusX: number, focusY: number, focusZ: number,
	fieldOfViewDeg: number, segmentIndex: number, segmentT: number,
}
export type FreeFlyState = {
	px: number, py: number, pz: number,
	vx: number, vy: number, vz: number,
	yawRad: number, pitchRad: number,
	fovDeg: number, smoothTimeSec: number, maxSpeed: number,
}
export type FreeFlyInput = {
	moveForward: number, moveRight: number, moveUp: number,
	lookDeltaYaw: number, lookDeltaPitch: number, speedScale: number?,
}

local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193
local DT_MIN = 1.0 / 240.0
local DT_MAX = 0.1
local PITCH_LIMIT = 1.48

local SCRATCH_BASE = 0x60000000
local scratchMem: LinearMemory = Memory.createLinear(16384, 4096)
local scratchCpu: AArch64Cpu.CpuState = AArch64Cpu.create(scratchMem, SCRATCH_BASE + 12288, 0, SCRATCH_BASE)
local ro10 = Slice10.mountRodata(scratchMem, 0x0200)
local ro13 = Slice13.mountRodata(scratchMem, 0x0400)
local OFF_QUAT, OFF_CUR, OFF_TGT, OFF_VEL, OFF_DIR = 0x0040, 0x0080, 0x0090, 0x00A0, 0x00C0
local OFF_MATA, OFF_MATB, OFF_HASD, OFF_SINP, OFF_COSP = 0x0100, 0x0140, 0x0180, 0x01A0, 0x01A4

local CameraSplineLocomotion = {}

local function fnvByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
end

local function fnvU32(h: number, v: number): number
	local c = fnvByte(h, v)
	c = fnvByte(c, bit32.rshift(v, 8))
	c = fnvByte(c, bit32.rshift(v, 16))
	return fnvByte(c, bit32.rshift(v, 24))
end

local function isFinite(x: number): boolean
	return x == x and math.abs(x) < math.huge
end

local function sqrtF64Exact(x: number): number
	if x <= 0 then
		return 0
	end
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

local function bionicSinCosF32(rad: number): (number, number)
	AArch64Cpu.resetRegisters(scratchCpu)
	scratchCpu.q0[1] = Float754.f32ToBits(rad)
	scratchCpu.xLo[1] = SCRATCH_BASE + OFF_SINP
	scratchCpu.xLo[2] = SCRATCH_BASE + OFF_COSP
	LibmBionic.call(scratchCpu, "sincosf")
	return Float754.f32FromBits(buffer.readu32(scratchMem.buf, OFF_SINP)),
		Float754.f32FromBits(buffer.readu32(scratchMem.buf, OFF_COSP))
end

local function clampFov(fov: number): number
	return if isFinite(fov) and fov > 10.0 and fov < 120.0 then fov else 65.0
end

local function normalizeQuat(x: number, y: number, z: number, w: number): (number, number, number, number)
	local mag = sqrtF64Exact(x * x + y * y + z * z + w * w)
	if not isFinite(mag) or mag <= 1e-8 then
		return 0, 0, 0, 1
	end
	local inv = 1.0 / mag
	return x * inv, y * inv, z * inv, w * inv
end

local function quatToMat3(x: number, y: number, z: number, w: number): (number, number, number, number, number, number, number, number, number)
	local xx, yy, zz = x * x, y * y, z * z
	local xy, xz, yz = x * y, x * z, y * z
	local wx, wy, wz = w * x, w * y, w * z
	return 1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
		2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
		2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)
end

local function slerpQuat(
	ax: number, ay: number, az: number, aw: number,
	bx: number, by: number, bz: number, bw: number,
	u: number
): (number, number, number, number)
	local dot = ax * bx + ay * by + az * bz + aw * bw
	if dot < 0 then
		bx, by, bz, bw = -bx, -by, -bz, -bw
		dot = -dot
	end
	if dot > 0.9995 then
		return normalizeQuat(ax + (bx - ax) * u, ay + (by - ay) * u, az + (bz - az) * u, aw + (bw - aw) * u)
	end
	if dot > 1.0 then
		dot = 1.0
	end
	local theta = bionicTrigF32("acosf", dot)
	local sinT = bionicTrigF32("sinf", theta)
	if math.abs(sinT) < 1e-6 then
		return normalizeQuat(ax + (bx - ax) * u, ay + (by - ay) * u, az + (bz - az) * u, aw + (bw - aw) * u)
	end
	local w0 = bionicTrigF32("sinf", (1.0 - u) * theta) / sinT
	local w1 = bionicTrigF32("sinf", u * theta) / sinT
	return normalizeQuat(ax * w0 + bx * w1, ay * w0 + by * w1, az * w0 + bz * w1, aw * w0 + bw * w1)
end

local function catmullRom1D(p0: number, p1: number, p2: number, p3: number, u: number): number
	local u2 = u * u
	local u3 = u2 * u
	return 0.5 * ((2.0 * p1) + (-p0 + p2) * u + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)
end

local function mat3ColsToUnitQuat(
	m00: number, m10: number, m20: number,
	m01: number, m11: number, m21: number,
	m02: number, m12: number, m22: number
): (number, number, number, number)
	local c0 = Neon128.fromU32Lanes(Float754.f32ToBits(m00), Float754.f32ToBits(m10), Float754.f32ToBits(m20), 0)
	local c1 = Neon128.fromU32Lanes(Float754.f32ToBits(m01), Float754.f32ToBits(m11), Float754.f32ToBits(m21), 0)
	local c2 = Neon128.fromU32Lanes(Float754.f32ToBits(m02), Float754.f32ToBits(m12), Float754.f32ToBits(m22), 0)
	local n0, n1, n2 = Slice12.normalizeMat3Columns_012702FC(c0, c1, c2)
	local q: Q128 = Slice11.mat3ToQuat_00DEF8A0(scratchMem, OFF_QUAT, n0, n1, n2)
	return normalizeQuat(Float754.f32FromBits(q.s0), Float754.f32FromBits(q.s1), Float754.f32FromBits(q.s2), Float754.f32FromBits(q.s3))
end

function CameraSplineLocomotion.buildTrackFromTgcl(tgcl: LevelTgclParser.DecodedTgclLevel): CameraTrack
	local nodes: { CameraTrackNode } = {}
	local sourceKind = "CameraKeyFrame"
	if #tgcl.cameraKeyFrames > 0 then
		for i = 1, #tgcl.cameraKeyFrames do
			local kf = tgcl.cameraKeyFrames[i]
			local qx, qy, qz, qw = mat3ColsToUnitQuat(kf.m00, kf.m10, kf.m20, kf.m01, kf.m11, kf.m21, kf.m02, kf.m12, kf.m22)
			table.insert(nodes, {
				name = kf.name, px = kf.tx, py = kf.ty, pz = kf.tz,
				qx = qx, qy = qy, qz = qz, qw = qw,
				fov = clampFov(kf.fov), panSpeed = kf.panSpeed, rollSpeed = kf.rollSpeed,
			})
		end
	elseif #tgcl.cameraGuides > 0 then
		sourceKind = "CameraGuide"
		for i = 1, #tgcl.cameraGuides do
			local cg = tgcl.cameraGuides[i]
			local qx, qy, qz, qw = normalizeQuat(cg.quatX, cg.quatY, cg.quatZ, cg.quatW)
			table.insert(nodes, {
				name = cg.name, px = cg.posX, py = cg.posY, pz = cg.posZ,
				qx = qx, qy = qy, qz = qz, qw = qw,
				fov = clampFov(cg.fov), panSpeed = 0, rollSpeed = 0,
			})
		end
	else
		error("ERR_EMPTY_CAMERA_TRACK")
	end

	local h = fnvU32(FNV1A_OFFSET, #nodes)
	for i = 1, #nodes do
		local nd = nodes[i]
		h = fnvU32(fnvU32(fnvU32(h, Float754.f32ToBits(nd.px)), Float754.f32ToBits(nd.py)), Float754.f32ToBits(nd.pz))
		h = fnvU32(fnvU32(h, Float754.f32ToBits(nd.qx)), Float754.f32ToBits(nd.qw))
	end
	return { sourceKind = sourceKind, nodes = nodes, digestFnv1a = h }
end

function CameraSplineLocomotion.evaluateCameraSpline(
	track: CameraTrack,
	tSeconds: number,
	segmentDurationSec: number?,
	focusDistOpt: number?
): CameraPoseEval
	local n = #track.nodes
	if n == 0 then
		error("ERR_EMPTY_CAMERA_TRACK")
	end
	if not isFinite(tSeconds) then
		error("FAIL_CLOSED_CAMERA_NONFINITE_TIME")
	end
	local segDur = if segmentDurationSec ~= nil and isFinite(segmentDurationSec) and segmentDurationSec > 1e-4 then segmentDurationSec else 4.0
	local focusDist = if focusDistOpt ~= nil and isFinite(focusDistOpt) and focusDistOpt > 0.1 then focusDistOpt else 16.0
	local totalT = if tSeconds < 0 then 0 else tSeconds
	local segIdx, u = 1, 0.0
	if n > 1 then
		local totalSpan = (n - 1) * segDur
		local wrapped = totalT - math.floor(totalT / totalSpan) * totalSpan
		local fSeg = wrapped / segDur
		segIdx = math.floor(fSeg) + 1
		if segIdx >= n then
			segIdx, u = n - 1, 1.0
		else
			u = fSeg - math.floor(fSeg)
		end
	end

	local n0 = track.nodes[if segIdx > 1 then segIdx - 1 else 1]
	local n1 = track.nodes[segIdx]
	local n2 = track.nodes[if segIdx < n then segIdx + 1 else n]
	local n3 = track.nodes[if segIdx + 2 <= n then segIdx + 2 else n]
	local px = catmullRom1D(n0.px, n1.px, n2.px, n3.px, u)
	local py = catmullRom1D(n0.py, n1.py, n2.py, n3.py, u)
	local pz = catmullRom1D(n0.pz, n1.pz, n2.pz, n3.pz, u)
	local qx, qy, qz, qw = slerpQuat(n1.qx, n1.qy, n1.qz, n1.qw, n2.qx, n2.qy, n2.qz, n2.qw, u)
	local r00, r01, r02, r10, r11, r12, r20, r21, r22 = quatToMat3(qx, qy, qz, qw)
	return {
		px = px, py = py, pz = pz,
		cframeComponents = { px, py, pz, r00, r01, r02, r10, r11, r12, r20, r21, r22 },
		focusX = px - r02 * focusDist, focusY = py - r12 * focusDist, focusZ = pz - r22 * focusDist,
		fieldOfViewDeg = n1.fov + (n2.fov - n1.fov) * u,
		segmentIndex = segIdx, segmentT = u,
	}
end

function CameraSplineLocomotion.createFreeFlyState(px: number, py: number, pz: number, yawRad: number, pitchRad: number, fovDeg: number?): FreeFlyState
	return {
		px = px, py = py, pz = pz, vx = 0, vy = 0, vz = 0,
		yawRad = yawRad, pitchRad = pitchRad,
		fovDeg = clampFov(fovDeg or 65.0), smoothTimeSec = 0.14, maxSpeed = 96.0,
	}
end

function CameraSplineLocomotion.stepFreeFlyLocomotion(state: FreeFlyState, input: FreeFlyInput, dt: number): CameraPoseEval
	if not isFinite(dt) then
		error("FAIL_CLOSED_LOCOMOTION_NONFINITE_DT")
	end
	local cdt = if dt < DT_MIN then DT_MIN elseif dt > DT_MAX then DT_MAX else dt
	state.yawRad += if isFinite(input.lookDeltaYaw) then input.lookDeltaYaw else 0
	local nextPitch = state.pitchRad + (if isFinite(input.lookDeltaPitch) then input.lookDeltaPitch else 0)
	state.pitchRad = if nextPitch < -PITCH_LIMIT then -PITCH_LIMIT elseif nextPitch > PITCH_LIMIT then PITCH_LIMIT else nextPitch

	local sy, cy = bionicSinCosF32(state.yawRad)
	local sp, cp = bionicSinCosF32(state.pitchRad)
	local bx, by, bz = sy * cp, -sp, cy * cp
	local rx, ry, rz = cy, 0.0, -sy
	local ux, uy, uz = sy * sp, cp, cy * sp

	local spd = (if input.speedScale ~= nil and isFinite(input.speedScale) then input.speedScale else 1.0) * 32.0
	local mf = if isFinite(input.moveForward) then input.moveForward else 0
	local mr = if isFinite(input.moveRight) then input.moveRight else 0
	local mu = if isFinite(input.moveUp) then input.moveUp else 0
	local tx = state.px + ((-bx) * mf + rx * mr + ux * mu) * spd * cdt
	local ty = state.py + ((-by) * mf + ry * mr + uy * mu) * spd * cdt
	local tz = state.pz + ((-bz) * mf + rz * mr + uz * mu) * spd * cdt

	Neon128.storeQ128(scratchMem, OFF_CUR, Neon128.fromU32Lanes(Float754.f32ToBits(state.px), Float754.f32ToBits(state.py), Float754.f32ToBits(state.pz), 0))
	Neon128.storeQ128(scratchMem, OFF_TGT, Neon128.fromU32Lanes(Float754.f32ToBits(tx), Float754.f32ToBits(ty), Float754.f32ToBits(tz), 0))
	Neon128.storeQ128(scratchMem, OFF_VEL, Neon128.fromU32Lanes(Float754.f32ToBits(state.vx), Float754.f32ToBits(state.vy), Float754.f32ToBits(state.vz), 0))
	local outPos = Slice07.smoothDamp3D_0298454C(
		scratchMem, OFF_CUR, OFF_TGT, OFF_VEL,
		Float754.f32ToBits(state.smoothTimeSec), Float754.f32ToBits(state.maxSpeed), Float754.f32ToBits(cdt)
	)
	local outVel = Neon128.loadQ128(scratchMem, OFF_VEL)
	state.px, state.py, state.pz = Float754.f32FromBits(outPos.s0), Float754.f32FromBits(outPos.s1), Float754.f32FromBits(outPos.s2)
	state.vx, state.vy, state.vz = Float754.f32FromBits(outVel.s0), Float754.f32FromBits(outVel.s1), Float754.f32FromBits(outVel.s2)
	local focusDist = 16.0
	return {
		px = state.px, py = state.py, pz = state.pz,
		cframeComponents = { state.px, state.py, state.pz, rx, ux, bx, ry, uy, by, rz, uz, bz },
		focusX = state.px - bx * focusDist, focusY = state.py - by * focusDist, focusZ = state.pz - bz * focusDist,
		fieldOfViewDeg = state.fovDeg, segmentIndex = 0, segmentT = 0,
	}
end

function CameraSplineLocomotion.buildForwardBasis(dx: number, dy: number, dz: number): (Q128, Q128, Q128)
	Neon128.storeQ128(scratchMem, OFF_DIR, Neon128.fromU32Lanes(Float754.f32ToBits(dx), Float754.f32ToBits(dy), Float754.f32ToBits(dz), 0))
	return Slice10.buildGateOrthonormalBasis_01291298(scratchMem, ro10, OFF_DIR)
end

function CameraSplineLocomotion.computePoseDelta(nodeA: CameraTrackNode, nodeB: CameraTrackNode): (boolean, Q128, Q128, Q128, Q128)
	local function writeMat4(off: number, nd: CameraTrackNode)
		local r00, r01, r02, r10, r11, r12, r20, r21, r22 = quatToMat3(nd.qx, nd.qy, nd.qz, nd.qw)
		Neon128.storeQ128(scratchMem, off + 0, Neon128.fromU32Lanes(Float754.f32ToBits(r00), Float754.f32ToBits(r10), Float754.f32ToBits(r20), 0))
		Neon128.storeQ128(scratchMem, off + 16, Neon128.fromU32Lanes(Float754.f32ToBits(r01), Float754.f32ToBits(r11), Float754.f32ToBits(r21), 0))
		Neon128.storeQ128(scratchMem, off + 32, Neon128.fromU32Lanes(Float754.f32ToBits(r02), Float754.f32ToBits(r12), Float754.f32ToBits(r22), 0))
		Neon128.storeQ128(scratchMem, off + 48, Neon128.fromU32Lanes(Float754.f32ToBits(nd.px), Float754.f32ToBits(nd.py), Float754.f32ToBits(nd.pz), 0x3F800000))
	end
	writeMat4(OFF_MATA, nodeA)
	writeMat4(OFF_MATB, nodeB)
	local d0, d1, d2, d3 = Slice13.computeRelativePoseDelta_022B5A1C(scratchMem, ro13, OFF_MATA, OFF_MATB, OFF_HASD)
	return buffer.readu8(scratchMem.buf, OFF_HASD) ~= 0, d0, d1, d2, d3
end

return CameraSplineLocomotion
