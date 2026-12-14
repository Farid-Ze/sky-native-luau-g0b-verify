--!strict
--!native
--!optimize 2
--[[
	src/platform/vol3d_cloud_parser.luau [TERBATAS_PLATFORM_BRIDGE]
	Pure-Luau `VOLU` v4 3D volumetric texture parser (`0x01AA0278` -> `0x01AA2490`), exact
	`0x01AA25DC` `[-1,+1]` float32 voxel normalization, unfused trilinear sampler, and frozen
	`SLICE_15`-backed 256-case Lorensen-Cline/Bourke Marching Cubes (`<=60k` verts / `<=20k` tris).
	ZERO Roblox globals, ZERO `loadstring`, ZERO `math.lerp`/`vector.lerp`/host trig.
]]

local Memory = require("../vm/memory")
local Int64 = require("../vm/int64")
local Float754 = require("../vm/float754")
local Neon128 = require("../vm/neon128")
local SkyCloudAndMC = require("../core/sky_cloud_voxel_and_marching_cubes")

export type ParsedVol3d = {
	magic: number, version: number, internalName: string, cubicDim: number,
	field0x110: number, field0x114: number, headerBytes: number, voxelCount: number,
	byteSize: number, voxelMin: number, voxelMax: number, voxelSum: number,
	diagNormF32Fnv1a: number, rawBuf: buffer,
}
export type CloudMeshChunk = {
	internalName: string, cubicDim: number, stride: number, isoLevel: number,
	gridDimsX: number, gridDimsY: number, gridDimsZ: number, gridDescFnv1a: number,
	sparseCellsStepped: number, vertexCount: number, triangleCount: number, capped: boolean,
	positionsBuf: buffer, indicesBuf: buffer, meshFnv1a32: number,
	customGpuShadersAvailable: boolean, shaderClassification: string,
}

local VOLU_MAGIC_U32, VOLU_VERSION, VOLU_HEADER_BYTES = 0x554C4F56, 4, 0x1000
local MAX_CUBIC_DIM, MAX_CLOUD_VERTICES, MAX_CLOUD_TRIANGLES = 512, 60000, 20000
local F32_255, FNV_OFFSET, FNV_PRIME = 0x437F0000, 0x811C9DC5, 0x01000193

local EDGE_HEX =
	"00010920330A40650F60570C80C905A0FB06C0AD03E09F0019009939329A59649F79569C99C895B9FA96D9AC93F99E9023033903313A63673F43553CA3CB3583F936E3AF33C39D303A02A91A30AA7A66AF5A54ACBACAA59AF8A6FAAEA3DA9CA0"
	.. "46056966376A06616F26536CC6CD65E6FF6686A963A69B605F04F97F36FA1F60FF3F52FCDFCCF5FFFEF69FA8F3BF9AF065075945355A25635F05515CE5CF55C5FD56A5AB538599507C06C95C34CA3C62CF1C50CCFCCEC5DCFCC6BCAAC39C98C0"
	.. "8C09C9AC3BCACC6DCFEC5FCC0CC1C52CF3C64CA5C36C97C0950859B53A5AD56C5FF55E5C15C05535F25655A453759650AF0BF98F39FAEF6FFFCF5DFC2FC3F50FF1F66FA7F34F95F0B60A6996386AF66E6FD65C6C36C26516F06676A663569460"
	.. "CA0DA9EA3FAA8A69AFAA5BAC4AC5A56AF7A60AA1A32A93A0D30C39F33E3A93683FB35A3C53C43573F63613A033339230E90F99C93D9AA96B9F89599C69C79549F59629A393099190F00E09D03C0AB06A0F90580C70C60550F40630A203109000"

local TRI_HEX =
	"F083F019F183981F2A1F08312AF290A92F38939A3A2F23BF0B28B0F3B2019F2B8289291FA3B13AF1AB1B8180F09A0AB0B3F8BA8A9F478F430734F478901F913937974F478A21F3470431A2F92A029874F2A9294247273F8473B2F74070272BF0"
	.. "1923B478F19414717B1B2F3A1BA3748F01A0AB0B7074FAB79A7497830FAB79A7497F495F830495F054150F451413438F549A12F0834952A1FA20A04A45F2A5325835485F23B945F0B28B0459F0541502B3F12B1B8184145FA3B13A945F1AB1B8"
	.. "180459FBA53B5035405FB84AB45A4F978579F037075059F875851810F731715F978579A21F75A37A23A190F5A2752872082F75A37A23AF79589732BF95797B9B2920F8758518102B3F512752B72F381189B75AB5F7B55BA901FA5BB57308F7B5"
	.. "5BAF65AF08356AF9015A6F18398156AF612516F165261380F562520509F956896386236F23BA65FB0820BA56F23B01965AF895B856B5A12FB31B15B56F510650B608B0F659B693B9039F895B856B5F78465AF4307346A5F47865A019F9139379"
	.. "746A5F612516487F430734621615F208628768495F327726495F65A47823BF74070272BA56F380A21954B76F7B61A2594FB31B15B56487F1055046B7F5943807B6F7B6945F4A69A4F4A69A4038F10414616AF31A83A48A64AF946962921F6234"
	.. "63843019F640260F623463843FA4964AB32F48668B902A92F46B04B30B2A1F48668BA12F194314B346B4FB68864019F46B04B30BF48668BF6A9698687F90393797696AF01A80A78A67AF376136A16F891781671261F672273190F208628768F6"
	.. "72273F983A932A3B76F09229AB76F1A27B6380F67B1A2F91881376BF7B6901F80367BF7B6F6B7F308B76F6B7109F819318B67FB762A1F2A16B7083F290A9267BF38939A3A267BF276372F802826867F276372091F198187176162F67363161AF"
	.. "A10A08A87A76F309739679A69F9A6896786F684B86FB64B40B03F86B468910F49141343B4B6F684B8621AFB64B40B031A2F684B8620929AF94AA4623BF326364348F046062F326364348910F649269129FA13A38A84A46F401641A61F6A44A98"
	.. "30F6A44A9F6B7549F4950836B7F5014057B6F13B51B65B784F6B72A1495F08312A45967BF047207B2765AFA56874B32F723627594F802826867594F034437126516F216615784F3197394795A6F874A56910F0344375A6F487A56F59858B5B6F"
	.. "95696B9B3930F01505606B0B8F13B51B65BF59858B5B621AFB32910A56F80BB0265AFB3256AF659698683632F265025905F561162083F216615F381189A65F1096A5F380A65FA56F5B7AB5FB5A75B803F5B7AB5109F18398157B5BAF21525727"
	.. "BF5781580183B2F759B792B9029F597798B23FA57A73A32F2A5257278280FA57A73A32091F87997512AF137517F578158018F730570950F879975F48B4BA4A5F5AB5B3530504FBA18B1081954FB3AA31549FB218B1481541F4500513B2F2B00B"
	.. "8954FB32549F5A2523538584F02A40A54AF3805941A2F94521AF154314834F450051F038594F594F7BA7A9794F7BA7A9794038FA10BA07B0470F1A33AB847F491741B712B1F910B32874F047207B27F7482B3F9A2492742372FA29920478F743"
	.. "3402A1F87412AF319739479F874109F034437F874FAB89A8FA90BA03B0FBA18B1081FB3AA31F8B2982192F2B3910F2B00B8FB32F983A932A3F09229AF380A21F1A2F381189F910F380FF"

local EDGE_V0: { number } = { 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3 }
local EDGE_V1: { number } = { 1, 2, 3, 0, 5, 6, 7, 4, 4, 5, 6, 7 }
local CX_OFF: { number } = { 0, 1, 1, 0, 0, 1, 1, 0 }
local CY_OFF: { number } = { 0, 0, 1, 1, 0, 0, 1, 1 }
local CZ_OFF: { number } = { 0, 0, 0, 0, 1, 1, 1, 1 }
local EDGE_TABLE: { number } = table.create(256, 0)
local TRI_TABLE: { { number } } = table.create(256)

local function hexVal(b: number): number
	if b >= 48 and b <= 57 then return b - 48 end
	return if b >= 65 and b <= 70 then b - 55 else b - 87
end

do
	for m = 0, 255 do
		local p = m * 3 + 1
		EDGE_TABLE[m + 1] = hexVal(string.byte(EDGE_HEX, p)) * 256
			+ hexVal(string.byte(EDGE_HEX, p + 1)) * 16 + hexVal(string.byte(EDGE_HEX, p + 2))
	end
	local cur, tLen = 1, #TRI_HEX
	for m = 0, 255 do
		local arr: { number } = {}
		while cur <= tLen do
			local v = hexVal(string.byte(TRI_HEX, cur))
			cur += 1
			if v == 15 then break end
			table.insert(arr, v)
		end
		TRI_TABLE[m + 1] = arr
	end
end

local Vol3dCloudParser = {}
Vol3dCloudParser.VOLU_MAGIC_U32 = VOLU_MAGIC_U32
Vol3dCloudParser.VOLU_VERSION = VOLU_VERSION
Vol3dCloudParser.VOLU_HEADER_BYTES = VOLU_HEADER_BYTES
Vol3dCloudParser.MAX_CLOUD_VERTICES = MAX_CLOUD_VERTICES
Vol3dCloudParser.MAX_CLOUD_TRIANGLES = MAX_CLOUD_TRIANGLES
Vol3dCloudParser.CUSTOM_GPU_SHADERS_AVAILABLE = false
Vol3dCloudParser.SHADER_CLASSIFICATION = "[TERBATAS]"

local function fnvByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV_PRIME)
end

local function fnvU32(h: number, v: number): number
	return fnvByte(fnvByte(fnvByte(fnvByte(h, v), bit32.rshift(v, 8)), bit32.rshift(v, 16)), bit32.rshift(v, 24))
end

function Vol3dCloudParser.normalizeVoxelU8ToF32Bits(b: number): number
	local qBits = Float754.divF32Bits(Float754.ucvtfF32FromU32Bits(bit32.band(b, 0xFF)), F32_255)
	return Float754.f32ToBits(Float754.f32FromBits(qBits) * 2.0 + (-1.0))
end

function Vol3dCloudParser.parseVol3d(buf: buffer): ParsedVol3d
	local n = buffer.len(buf)
	if n < VOLU_HEADER_BYTES then error("ERR_VOLU_TRUNCATED_HEADER") end
	local magic, ver = buffer.readu32(buf, 0), buffer.readu32(buf, 4)
	if magic ~= VOLU_MAGIC_U32 then error("ERR_VOLU_BAD_MAGIC") end
	if ver ~= VOLU_VERSION then error("ERR_VOLU_BAD_VERSION") end
	local dim, f1, f2 = buffer.readu32(buf, 0x010C), buffer.readu32(buf, 0x0110), buffer.readu32(buf, 0x0114)
	if dim < 1 or dim > MAX_CUBIC_DIM or f1 ~= 1 or f2 ~= 1 then error("ERR_VOLU_BAD_DIMENSIONS") end
	local voxCount = dim * dim * dim
	if VOLU_HEADER_BYTES + voxCount ~= n then error("ERR_VOLU_SIZE_MISMATCH") end
	local nameEnd = 8
	while nameEnd < 0x108 and buffer.readu8(buf, nameEnd) ~= 0 do nameEnd += 1 end
	local internalName = buffer.readstring(buf, 8, nameEnd - 8)
	local vMin, vMax, vSum = 255, 0, 0
	for i = 0, voxCount - 1 do
		local v = buffer.readu8(buf, VOLU_HEADER_BYTES + i)
		if v < vMin then vMin = v end
		if v > vMax then vMax = v end
		vSum += v
	end
	local diagH, step, k = FNV_OFFSET, if dim >= 16 then math.floor(dim / 16) else 1, 0
	while k < dim do
		local b = buffer.readu8(buf, VOLU_HEADER_BYTES + (k * dim + k) * dim + k)
		diagH = fnvU32(diagH, Vol3dCloudParser.normalizeVoxelU8ToF32Bits(b))
		k += step
	end
	return {
		magic = magic, version = ver, internalName = internalName, cubicDim = dim,
		field0x110 = f1, field0x114 = f2, headerBytes = VOLU_HEADER_BYTES, voxelCount = voxCount,
		byteSize = n, voxelMin = vMin, voxelMax = vMax, voxelSum = vSum,
		diagNormF32Fnv1a = diagH, rawBuf = buf,
	}
end

local function readVoxelNormF64(vol: ParsedVol3d, x: number, y: number, z: number): number
	local d = vol.cubicDim
	return Float754.f32FromBits(Vol3dCloudParser.normalizeVoxelU8ToF32Bits(buffer.readu8(vol.rawBuf, VOLU_HEADER_BYTES + (z * d + y) * d + x)))
end

local function wrapOrClamp(idx: number, dim: number, periodic: boolean): number
	if periodic then
		local r = idx % dim
		return if r < 0 then r + dim else r
	end
	return if idx < 0 then 0 elseif idx >= dim then dim - 1 else idx
end

function Vol3dCloudParser.sampleTrilinearF32(vol: ParsedVol3d, x: number, y: number, z: number, periodic: boolean): number
	local d = vol.cubicDim
	local ix0, iy0, iz0 = math.floor(x), math.floor(y), math.floor(z)
	local fx, fy, fz = x - ix0, y - iy0, z - iz0
	local x0, x1 = wrapOrClamp(ix0, d, periodic), wrapOrClamp(ix0 + 1, d, periodic)
	local y0, y1 = wrapOrClamp(iy0, d, periodic), wrapOrClamp(iy0 + 1, d, periodic)
	local z0, z1 = wrapOrClamp(iz0, d, periodic), wrapOrClamp(iz0 + 1, d, periodic)
	local c00 = Float754.lerpUnfusedF64(readVoxelNormF64(vol, x0, y0, z0), readVoxelNormF64(vol, x1, y0, z0), fx)
	local c10 = Float754.lerpUnfusedF64(readVoxelNormF64(vol, x0, y1, z0), readVoxelNormF64(vol, x1, y1, z0), fx)
	local c01 = Float754.lerpUnfusedF64(readVoxelNormF64(vol, x0, y0, z1), readVoxelNormF64(vol, x1, y0, z1), fx)
	local c11 = Float754.lerpUnfusedF64(readVoxelNormF64(vol, x0, y1, z1), readVoxelNormF64(vol, x1, y1, z1), fx)
	return Float754.f32Round(Float754.lerpUnfusedF64(Float754.lerpUnfusedF64(c00, c10, fy), Float754.lerpUnfusedF64(c01, c11, fy), fz))
end

function Vol3dCloudParser.extractCloudSurface(
	vol: ParsedVol3d, isoLevel: number, strideOpt: number?, maxVertsOpt: number?, maxTrisOpt: number?
): CloudMeshChunk
	local stride = math.max(1, math.floor(strideOpt or 1))
	local capVerts = math.min(maxVertsOpt or MAX_CLOUD_VERTICES, MAX_CLOUD_VERTICES)
	local capTris = math.min(maxTrisOpt or MAX_CLOUD_TRIANGLES, MAX_CLOUD_TRIANGLES)
	local dim = vol.cubicDim
	local cellsPerAxis = math.floor((dim - 1) / stride)

	local mem = Memory.createLinear(512)
	local rodata = SkyCloudAndMC.mountRodata(mem, 0)
	local maxAxisBits = Float754.f32ToBits(cellsPerAxis)
	local cellBits = Float754.f32ToBits(1.0)
	SkyCloudAndMC.marchingCubesBuildGrid_01953BBC(
		mem, rodata, 0x40, Neon128.fromU32Lanes(0, 0, 0, 0),
		Neon128.fromU32Lanes(maxAxisBits, maxAxisBits, maxAxisBits, 0), cellBits, cellBits
	)
	local gridH = FNV_OFFSET
	for off = 0, SkyCloudAndMC.GRID_DESC_SIZE_BYTES - 4, 4 do
		gridH = fnvU32(gridH, buffer.readu32(mem.buf, 0x40 + off))
	end
	local gridDimsX, gridDimsY, gridDimsZ = buffer.readu32(mem.buf, 0x60), buffer.readu32(mem.buf, 0x68), buffer.readu32(mem.buf, 0x70)
	buffer.writeu32(mem.buf, 0x100, cellsPerAxis); buffer.writeu32(mem.buf, 0x104, cellsPerAxis); buffer.writeu32(mem.buf, 0x108, cellsPerAxis)

	local verts: { number }, indices: { number } = {}, {}
	local vCount, tCount, stepped, capped = 0, 0, 0, false
	local invDim = 1.0 / (dim - 1)
	local vals: { number }, eVert: { number } = table.create(8, 0), table.create(12, -1)

	for cz = 0, cellsPerAxis - 1 do
		if capped then break end
		local vz = cz * stride
		for cy = 0, cellsPerAxis - 1 do
			if capped then break end
			local vy = cy * stride
			for cx = 0, cellsPerAxis - 1 do
				buffer.writeu32(mem.buf, 0x110, cx); buffer.writeu32(mem.buf, 0x114, cy); buffer.writeu32(mem.buf, 0x118, cz)
				buffer.writeu32(mem.buf, 0x120, 0); buffer.writeu32(mem.buf, 0x124, 0); buffer.writeu32(mem.buf, 0x128, 0)
				if SkyCloudAndMC.cloudSparseGridStep_014A8F10(mem, 0x110, 0x100, 0x120, 1) == 1 then
					stepped += 1
					local vx, mask = cx * stride, 0
					for ci = 0, 7 do
						local dVal = readVoxelNormF64(vol, vx + CX_OFF[ci + 1] * stride, vy + CY_OFF[ci + 1] * stride, vz + CZ_OFF[ci + 1] * stride)
						vals[ci + 1] = dVal
						if dVal < isoLevel then mask = bit32.bor(mask, bit32.lshift(1, ci)) end
					end
					local eMask = EDGE_TABLE[mask + 1]
					if eMask ~= 0 then
						local triList = TRI_TABLE[mask + 1]
						local addTris, needVerts = math.floor(#triList / 3), 0
						for ei = 0, 11 do if bit32.btest(eMask, bit32.lshift(1, ei)) then needVerts += 1 end end
						if vCount + needVerts > capVerts or tCount + addTris > capTris then capped = true; break end
						for ei = 0, 11 do
							if bit32.btest(eMask, bit32.lshift(1, ei)) then
								local a, b = EDGE_V0[ei + 1], EDGE_V1[ei + 1]
								local va, vb = vals[a + 1], vals[b + 1]
								local denom = vb - va
								local t = if denom ~= 0 then (isoLevel - va) / denom else 0.5
								eVert[ei + 1] = vCount; vCount += 1
								table.insert(verts, Float754.f32Round((vx + Float754.lerpUnfusedF64(CX_OFF[a + 1], CX_OFF[b + 1], t) * stride) * invDim))
								table.insert(verts, Float754.f32Round((vy + Float754.lerpUnfusedF64(CY_OFF[a + 1], CY_OFF[b + 1], t) * stride) * invDim))
								table.insert(verts, Float754.f32Round((vz + Float754.lerpUnfusedF64(CZ_OFF[a + 1], CZ_OFF[b + 1], t) * stride) * invDim))
							end
						end
						for ti = 1, #triList, 3 do
							table.insert(indices, eVert[triList[ti] + 1])
							table.insert(indices, eVert[triList[ti + 1] + 1])
							table.insert(indices, eVert[triList[ti + 2] + 1])
							tCount += 1
						end
					end
				end
			end
		end
	end

	local posBuf, idxBuf = buffer.create(vCount * 12), buffer.create(tCount * 12)
	local mh = fnvU32(fnvU32(gridH, vCount), tCount)
	for i = 0, vCount * 3 - 1 do
		local bits = Float754.f32ToBits(verts[i + 1])
		buffer.writeu32(posBuf, i * 4, bits); mh = fnvU32(mh, bits)
	end
	for i = 0, tCount * 3 - 1 do
		local iv = indices[i + 1]
		buffer.writeu32(idxBuf, i * 4, iv); mh = fnvU32(mh, iv)
	end
	return {
		internalName = vol.internalName, cubicDim = dim, stride = stride, isoLevel = isoLevel,
		gridDimsX = gridDimsX, gridDimsY = gridDimsY, gridDimsZ = gridDimsZ, gridDescFnv1a = gridH,
		sparseCellsStepped = stepped, vertexCount = vCount, triangleCount = tCount, capped = capped,
		positionsBuf = posBuf, indicesBuf = idxBuf, meshFnv1a32 = mh,
		customGpuShadersAvailable = false, shaderClassification = "[TERBATAS]",
	}
end

return Vol3dCloudParser
