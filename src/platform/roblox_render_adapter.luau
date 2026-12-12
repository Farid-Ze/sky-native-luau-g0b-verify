--!strict
--!native
--!optimize 2

--[[
	src/platform/roblox_render_adapter.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	`custom_gpu_shaders_available = false`: Roblox Luau does NOT expose custom raw SPIR-V/GLSL/HLSL
	GPU shader stages; all shader modules and graphics/compute pipelines are explicitly classified as
	`[TERBATAS]` PBR/SurfaceAppearance approximations.

	Zero Roblox globals inside `src/platform/`: accepts a typed dependency-injected `RobloxRenderSink`
	mirroring the verified Roblox Creator Docs API:
	  - `AssetService:CreateEditableMesh()` -> `AddVertex` / `AddNormal` / `AddUV` / `AddTriangle`
	    -> `Content.fromObject` / `CreateMeshPartAsync` -> `:Destroy()`
	    (enforcing hard `<= 60,000` vertices and `<= 20,000` triangles fail-closed caps).
	  - `AssetService:CreateEditableImage({ Size = (w, h) })` -> `WritePixelsBuffer(0, 0, w, h, rgba8Buf)`
	    (enforcing `RGBA8` `w * h * 4` bytes and hard `<= 1024x1024` fail-closed cap).
	  - `SurfaceAppearance` PBR descriptor (`normalMapConvention = "OpenGL_+Y"`, `customGpuShadersAvailable = false`).
	  - Camera / Lighting descriptor (converting Vulkan `+Y`-down `[0, 1]` depth to Roblox `+Y`-up right-handed space).
	  - Zero-Dummy-Geometry invariant: empty Vulkan command streams emit `0` meshes and `0` images.
]]

local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")
local KtxDecoder = require("./ktx_decoder")
local MeshDecoder = require("./mesh_decoder")

export type EditableMeshHandle = {
	id: number,
	vertexCount: number,
	normalCount: number,
	uvCount: number,
	triangleCount: number,
	digestFnv1a: number,
	destroyed: boolean,
}

export type EditableImageHandle = {
	id: number,
	width: number,
	height: number,
	pixelBytesWritten: number,
	pixelDigestFnv1a: number,
	destroyed: boolean,
}

export type SurfaceAppearanceDesc = {
	shaderModuleId: number,
	pipelineId: number,
	normalMapConvention: string,
	alphaMode: string,
	colorTintR: number,
	colorTintG: number,
	colorTintB: number,
	customGpuShadersAvailable: boolean,
	shaderClassification: string,
}

export type CameraDesc = {
	viewportWidth: number,
	viewportHeight: number,
	minDepth: number,
	maxDepth: number,
	cframeComponents: { number }, -- 12-component right-handed +Y-up CFrame (x,y,z, r00..r22)
	fieldOfViewDeg: number,
}

export type LightingDesc = {
	clearColorR: number,
	clearColorG: number,
	clearColorB: number,
	clearColorA: number,
	clearDepth: number,
}

export type RobloxRenderSink = {
	createEditableMesh: () -> EditableMeshHandle,
	addVertex: (mesh: EditableMeshHandle, x: number, y: number, z: number) -> number,
	addNormal: (mesh: EditableMeshHandle, nx: number, ny: number, nz: number) -> number,
	addUV: (mesh: EditableMeshHandle, u: number, v: number) -> number,
	addTriangle: (mesh: EditableMeshHandle, v0: number, v1: number, v2: number) -> number,
	finalizeMeshPart: (mesh: EditableMeshHandle, appearance: SurfaceAppearanceDesc) -> number,
	destroyEditableMesh: (mesh: EditableMeshHandle) -> (),
	createEditableImage: (width: number, height: number) -> EditableImageHandle,
	writePixelsBuffer: (img: EditableImageHandle, x: number, y: number, w: number, h: number, rgba8: buffer) -> (),
	destroyEditableImage: (img: EditableImageHandle) -> (),
	applyCamera: (cam: CameraDesc) -> (),
	applyLighting: (lighting: LightingDesc) -> (),
	reset: (() -> ())?,
}

export type MeshUploadInput = {
	vertexBuffer: buffer, -- tightly packed f32 XYZ positions (12 B/vert)
	vertexCount: number,
	indexBuffer: buffer?, -- tightly packed u16 or u32 indices
	indexCount: number,
	indexIsU32: boolean,
	shaderModuleId: number,
	pipelineId: number,
}

export type ImageUploadInput = {
	width: number,
	height: number,
	rgba8Buffer: buffer,
}

export type FrameTranslationInput = {
	meshes: { MeshUploadInput },
	images: { ImageUploadInput },
	viewportW: number?,
	viewportH: number?,
	minDepth: number?,
	maxDepth: number?,
	pushConstantMvp: buffer?, -- optional 64-byte column-major 4x4 float matrix
	clearRBits: number?,
	clearGBits: number?,
	clearBBits: number?,
	clearABits: number?,
	clearDepthBits: number?,
}

export type HeadlessSinkState = {
	sink: RobloxRenderSink,
	meshCount: number,
	imageCount: number,
	drawBatchCount: number,
	totalVertices: number,
	totalTriangles: number,
	totalImageBytes: number,
	shaderClassifications: { string },
	lastCamera: CameraDesc?,
	lastLighting: LightingDesc?,
	outputDigestFnv1a: number,
}

local MAX_EDITABLE_MESH_VERTICES = 60000
local MAX_EDITABLE_MESH_TRIANGLES = 20000
local MAX_EDITABLE_IMAGE_DIM = 1024

local FNV1A_OFFSET = 0x811C9DC5
local FNV1A_PRIME = 0x01000193

local RobloxRenderAdapter = {}

RobloxRenderAdapter.CUSTOM_GPU_SHADERS_AVAILABLE = false
RobloxRenderAdapter.SHADER_CLASSIFICATION = "[TERBATAS]"
RobloxRenderAdapter.MAX_EDITABLE_MESH_VERTICES = MAX_EDITABLE_MESH_VERTICES
RobloxRenderAdapter.MAX_EDITABLE_MESH_TRIANGLES = MAX_EDITABLE_MESH_TRIANGLES
RobloxRenderAdapter.MAX_EDITABLE_IMAGE_DIM = MAX_EDITABLE_IMAGE_DIM

local function fnvByte(h: number, b: number): number
	return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME)
end

local function fnvU32(h: number, v: number): number
	local c = fnvByte(h, v)
	c = fnvByte(c, bit32.rshift(v, 8))
	c = fnvByte(c, bit32.rshift(v, 16))
	return fnvByte(c, bit32.rshift(v, 24))
end

local function fnvBuf(h: number, b: buffer, len: number): number
	local c = h
	for i = 0, len - 1 do
		c = fnvByte(c, buffer.readu8(b, i))
	end
	return c
end

local function f32Bits(v: number): number
	return Float754.f32ToBits(v)
end

local function safeFiniteF32(bits: number): number
	local f = Float754.f32FromBits(bits)
	if f ~= f or f == math.huge or f == -math.huge then
		return 0
	end
	return f
end

function RobloxRenderAdapter.newHeadlessSink(): HeadlessSinkState
	local nextMeshId = 1
	local nextImgId = 1
	local nextPartId = 1
	local state: HeadlessSinkState

	local sink: RobloxRenderSink = {
		createEditableMesh = function(): EditableMeshHandle
			local id = nextMeshId
			nextMeshId += 1
			return {
				id = id,
				vertexCount = 0,
				normalCount = 0,
				uvCount = 0,
				triangleCount = 0,
				digestFnv1a = FNV1A_OFFSET,
				destroyed = false,
			}
		end,
		addVertex = function(mesh: EditableMeshHandle, x: number, y: number, z: number): number
			if mesh.destroyed then
				error("FAIL_CLOSED_ROBLOX_EDITABLEMESH_DESTROYED")
			end
			if mesh.vertexCount >= MAX_EDITABLE_MESH_VERTICES then
				error(
					string.format(
						"FAIL_CLOSED_ROBLOX_EDITABLEMESH_BUDGET_EXCEEDED: vertices=%d max=%d",
						mesh.vertexCount + 1,
						MAX_EDITABLE_MESH_VERTICES
					)
				)
			end
			mesh.vertexCount += 1
			local h = fnvU32(mesh.digestFnv1a, f32Bits(x))
			h = fnvU32(h, f32Bits(y))
			mesh.digestFnv1a = fnvU32(h, f32Bits(z))
			return mesh.vertexCount
		end,
		addNormal = function(mesh: EditableMeshHandle, nx: number, ny: number, nz: number): number
			if mesh.destroyed then
				error("FAIL_CLOSED_ROBLOX_EDITABLEMESH_DESTROYED")
			end
			mesh.normalCount += 1
			local h = fnvU32(mesh.digestFnv1a, f32Bits(nx))
			h = fnvU32(h, f32Bits(ny))
			mesh.digestFnv1a = fnvU32(h, f32Bits(nz))
			return mesh.normalCount
		end,
		addUV = function(mesh: EditableMeshHandle, u: number, v: number): number
			if mesh.destroyed then
				error("FAIL_CLOSED_ROBLOX_EDITABLEMESH_DESTROYED")
			end
			mesh.uvCount += 1
			local h = fnvU32(mesh.digestFnv1a, f32Bits(u))
			mesh.digestFnv1a = fnvU32(h, f32Bits(v))
			return mesh.uvCount
		end,
		addTriangle = function(mesh: EditableMeshHandle, v0: number, v1: number, v2: number): number
			if mesh.destroyed then
				error("FAIL_CLOSED_ROBLOX_EDITABLEMESH_DESTROYED")
			end
			if mesh.triangleCount >= MAX_EDITABLE_MESH_TRIANGLES then
				error(
					string.format(
						"FAIL_CLOSED_ROBLOX_EDITABLEMESH_BUDGET_EXCEEDED: triangles=%d max=%d",
						mesh.triangleCount + 1,
						MAX_EDITABLE_MESH_TRIANGLES
					)
				)
			end
			mesh.triangleCount += 1
			local h = fnvU32(mesh.digestFnv1a, v0)
			h = fnvU32(h, v1)
			mesh.digestFnv1a = fnvU32(h, v2)
			return mesh.triangleCount
		end,
		finalizeMeshPart = function(mesh: EditableMeshHandle, appearance: SurfaceAppearanceDesc): number
			if mesh.destroyed then
				error("FAIL_CLOSED_ROBLOX_EDITABLEMESH_DESTROYED")
			end
			local pid = nextPartId
			nextPartId += 1
			state.meshCount += 1
			state.drawBatchCount += 1
			state.totalVertices += mesh.vertexCount
			state.totalTriangles += mesh.triangleCount
			table.insert(state.shaderClassifications, appearance.shaderClassification)
			local h = fnvU32(state.outputDigestFnv1a, pid)
			h = fnvU32(h, mesh.vertexCount)
			h = fnvU32(h, mesh.triangleCount)
			h = fnvU32(h, mesh.digestFnv1a)
			h = fnvU32(h, appearance.shaderModuleId)
			h = fnvU32(h, appearance.pipelineId)
			state.outputDigestFnv1a = h
			return pid
		end,
		destroyEditableMesh = function(mesh: EditableMeshHandle)
			mesh.destroyed = true
		end,
		createEditableImage = function(width: number, height: number): EditableImageHandle
			if width <= 0 or height <= 0 or width > MAX_EDITABLE_IMAGE_DIM or height > MAX_EDITABLE_IMAGE_DIM then
				error(
					string.format(
						"FAIL_CLOSED_ROBLOX_EDITABLEIMAGE_BUDGET_EXCEEDED: size=%dx%d max=%dx%d",
						width,
						height,
						MAX_EDITABLE_IMAGE_DIM,
						MAX_EDITABLE_IMAGE_DIM
					)
				)
			end
			local id = nextImgId
			nextImgId += 1
			return {
				id = id,
				width = width,
				height = height,
				pixelBytesWritten = 0,
				pixelDigestFnv1a = FNV1A_OFFSET,
				destroyed = false,
			}
		end,
		writePixelsBuffer = function(
			img: EditableImageHandle,
			x: number,
			y: number,
			w: number,
			h: number,
			rgba8: buffer
		)
			if img.destroyed then
				error("FAIL_CLOSED_ROBLOX_EDITABLEIMAGE_DESTROYED")
			end
			if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > img.width or y + h > img.height then
				error(
					string.format(
						"FAIL_CLOSED_ROBLOX_EDITABLEIMAGE_RECT_OOB: rect=(%d,%d,%d,%d) img=%dx%d",
						x,
						y,
						w,
						h,
						img.width,
						img.height
					)
				)
			end
			local expectedBytes = w * h * 4
			if buffer.len(rgba8) < expectedBytes then
				error(
					string.format(
						"FAIL_CLOSED_ROBLOX_EDITABLEIMAGE_RGBA8_UNDERFLOW: need=%d got=%d",
						expectedBytes,
						buffer.len(rgba8)
					)
				)
			end
			img.pixelBytesWritten += expectedBytes
			img.pixelDigestFnv1a = fnvBuf(img.pixelDigestFnv1a, rgba8, expectedBytes)
			state.imageCount += 1
			state.totalImageBytes += expectedBytes
			local oh = fnvU32(state.outputDigestFnv1a, img.id)
			oh = fnvU32(oh, img.width)
			oh = fnvU32(oh, img.height)
			state.outputDigestFnv1a = fnvU32(oh, img.pixelDigestFnv1a)
		end,
		destroyEditableImage = function(img: EditableImageHandle)
			img.destroyed = true
		end,
		applyCamera = function(cam: CameraDesc)
			state.lastCamera = cam
			local h = fnvU32(state.outputDigestFnv1a, f32Bits(cam.viewportWidth))
			h = fnvU32(h, f32Bits(cam.viewportHeight))
			h = fnvU32(h, f32Bits(cam.fieldOfViewDeg))
			for i = 1, #cam.cframeComponents do
				h = fnvU32(h, f32Bits(cam.cframeComponents[i]))
			end
			state.outputDigestFnv1a = h
		end,
		applyLighting = function(lighting: LightingDesc)
			state.lastLighting = lighting
			local h = fnvU32(state.outputDigestFnv1a, f32Bits(lighting.clearColorR))
			h = fnvU32(h, f32Bits(lighting.clearColorG))
			h = fnvU32(h, f32Bits(lighting.clearColorB))
			h = fnvU32(h, f32Bits(lighting.clearColorA))
			state.outputDigestFnv1a = fnvU32(h, f32Bits(lighting.clearDepth))
		end,
		reset = function()
			nextMeshId = 1
			nextImgId = 1
			nextPartId = 1
			state.meshCount = 0
			state.imageCount = 0
			state.drawBatchCount = 0
			state.totalVertices = 0
			state.totalTriangles = 0
			state.totalImageBytes = 0
			table.clear(state.shaderClassifications)
			state.lastCamera = nil
			state.lastLighting = nil
			state.outputDigestFnv1a = FNV1A_OFFSET
		end,
	}

	state = {
		sink = sink,
		meshCount = 0,
		imageCount = 0,
		drawBatchCount = 0,
		totalVertices = 0,
		totalTriangles = 0,
		totalImageBytes = 0,
		shaderClassifications = {},
		lastCamera = nil,
		lastLighting = nil,
		outputDigestFnv1a = FNV1A_OFFSET,
	}
	return state
end

function RobloxRenderAdapter.resetHeadlessSink(state: HeadlessSinkState)
	if state.sink.reset ~= nil then
		state.sink.reset()
	end
end

-- Translates recorded Vulkan frame uploads into Roblox EditableMesh / EditableImage / Camera / Lighting calls.
-- Zero-Dummy-Geometry invariant: when `meshes` and `images` are empty, emits 0 meshes and 0 images.
function RobloxRenderAdapter.translateFrame(sink: RobloxRenderSink, input: FrameTranslationInput)
	-- 1. Geometry uploads -> EditableMesh (enforcing hard 60,000 vert / 20,000 tri caps)
	for i = 1, #input.meshes do
		local m = input.meshes[i]
		if m.vertexCount > MAX_EDITABLE_MESH_VERTICES then
			error(
				string.format(
					"FAIL_CLOSED_ROBLOX_EDITABLEMESH_BUDGET_EXCEEDED: vertices=%d max=%d",
					m.vertexCount,
					MAX_EDITABLE_MESH_VERTICES
				)
			)
		end
		local triCount = if m.indexBuffer ~= nil then (m.indexCount // 3) else (m.vertexCount // 3)
		if triCount > MAX_EDITABLE_MESH_TRIANGLES then
			error(
				string.format(
					"FAIL_CLOSED_ROBLOX_EDITABLEMESH_BUDGET_EXCEEDED: triangles=%d max=%d",
					triCount,
					MAX_EDITABLE_MESH_TRIANGLES
				)
			)
		end
		if m.vertexCount > 0 and triCount > 0 then
			local em = sink.createEditableMesh()
			local vIds: { number } = table.create(m.vertexCount)
			for v = 0, m.vertexCount - 1 do
				local base = v * 12
				local x = safeFiniteF32(buffer.readu32(m.vertexBuffer, base + 0))
				local y = safeFiniteF32(buffer.readu32(m.vertexBuffer, base + 4))
				local z = safeFiniteF32(buffer.readu32(m.vertexBuffer, base + 8))
				vIds[v + 1] = sink.addVertex(em, x, y, z)
			end
			if m.indexBuffer ~= nil then
				local ib = m.indexBuffer
				local stride = if m.indexIsU32 then 4 else 2
				for t = 0, triCount - 1 do
					local i0 = if m.indexIsU32
						then buffer.readu32(ib, (t * 3 + 0) * stride)
						else buffer.readu16(ib, (t * 3 + 0) * stride)
					local i1 = if m.indexIsU32
						then buffer.readu32(ib, (t * 3 + 1) * stride)
						else buffer.readu16(ib, (t * 3 + 1) * stride)
					local i2 = if m.indexIsU32
						then buffer.readu32(ib, (t * 3 + 2) * stride)
						else buffer.readu16(ib, (t * 3 + 2) * stride)
					if i0 >= m.vertexCount or i1 >= m.vertexCount or i2 >= m.vertexCount then
						error("FAIL_CLOSED_ROBLOX_EDITABLEMESH_INDEX_OOB")
					end
					sink.addTriangle(em, vIds[i0 + 1], vIds[i1 + 1], vIds[i2 + 1])
				end
			else
				for t = 0, triCount - 1 do
					sink.addTriangle(em, vIds[t * 3 + 1], vIds[t * 3 + 2], vIds[t * 3 + 3])
				end
			end
			local app: SurfaceAppearanceDesc = {
				shaderModuleId = m.shaderModuleId,
				pipelineId = m.pipelineId,
				normalMapConvention = "OpenGL_+Y",
				alphaMode = "Overlay",
				colorTintR = 1.0,
				colorTintG = 1.0,
				colorTintB = 1.0,
				customGpuShadersAvailable = false,
				shaderClassification = "[TERBATAS]",
			}
			sink.finalizeMeshPart(em, app)
			sink.destroyEditableMesh(em)
		end
	end

	-- 2. Image uploads -> EditableImage:WritePixelsBuffer (RGBA8, hard <= 1024x1024 cap)
	for i = 1, #input.images do
		local imgIn = input.images[i]
		local ei = sink.createEditableImage(imgIn.width, imgIn.height)
		sink.writePixelsBuffer(ei, 0, 0, imgIn.width, imgIn.height, imgIn.rgba8Buffer)
		sink.destroyEditableImage(ei)
	end

	-- 3. Camera descriptor (Vulkan +Y-down -> Roblox +Y-up right-handed CFrame)
	if input.viewportW ~= nil and input.viewportH ~= nil then
		local cf: { number } = { 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1 }
		if input.pushConstantMvp ~= nil and buffer.len(input.pushConstantMvp) >= 64 then
			local m = input.pushConstantMvp
			-- Column-major 4x4: col 3 = translation (x, -y flip for Vulkan +Y-down -> Roblox +Y-up, z)
			local tx = safeFiniteF32(buffer.readu32(m, 48))
			local ty = -safeFiniteF32(buffer.readu32(m, 52))
			local tz = safeFiniteF32(buffer.readu32(m, 56))
			local r00 = safeFiniteF32(buffer.readu32(m, 0))
			local r10 = -safeFiniteF32(buffer.readu32(m, 4))
			local r20 = safeFiniteF32(buffer.readu32(m, 8))
			local r01 = safeFiniteF32(buffer.readu32(m, 16))
			local r11 = -safeFiniteF32(buffer.readu32(m, 20))
			local r21 = safeFiniteF32(buffer.readu32(m, 24))
			local r02 = safeFiniteF32(buffer.readu32(m, 32))
			local r12 = -safeFiniteF32(buffer.readu32(m, 36))
			local r22 = safeFiniteF32(buffer.readu32(m, 40))
			cf = { tx, ty, tz, r00, r01, r02, r10, r11, r12, r20, r21, r22 }
		end
		sink.applyCamera({
			viewportWidth = input.viewportW,
			viewportHeight = input.viewportH,
			minDepth = if input.minDepth ~= nil then input.minDepth else 0.0,
			maxDepth = if input.maxDepth ~= nil then input.maxDepth else 1.0,
			cframeComponents = cf,
			fieldOfViewDeg = 70.0,
		})
	end

	-- 4. Lighting descriptor from render-pass clear color bits
	if input.clearRBits ~= nil then
		sink.applyLighting({
			clearColorR = safeFiniteF32(input.clearRBits),
			clearColorG = safeFiniteF32(if input.clearGBits ~= nil then input.clearGBits else 0),
			clearColorB = safeFiniteF32(if input.clearBBits ~= nil then input.clearBBits else 0),
			clearColorA = safeFiniteF32(if input.clearABits ~= nil then input.clearABits else 0x3F800000),
			clearDepth = safeFiniteF32(if input.clearDepthBits ~= nil then input.clearDepthBits else 0x3F800000),
		})
	end
end

-- Decodes an unmodified Khronos `KTX 11` texture buffer (ETC2/EAC/RGBA8) and materializes
-- it directly into a Roblox `EditableImage` via `WritePixelsBuffer` (`<= 1024x1024` cap).
function RobloxRenderAdapter.uploadKtxTexture(
	sink: RobloxRenderSink,
	ktxBuf: buffer,
	allowMipDownselect: boolean?
): (EditableImageHandle, KtxDecoder.DecodedKtxImage)
	local decoded = KtxDecoder.decode(ktxBuf, allowMipDownselect, MAX_EDITABLE_IMAGE_DIM)
	local ei = sink.createEditableImage(decoded.width, decoded.height)
	sink.writePixelsBuffer(ei, 0, 0, decoded.width, decoded.height, decoded.rgba8Buffer)
	return ei, decoded
end

-- Decodes an unmodified *Sky* `.mesh` v32 LZ4 asset buffer and materializes its LOD0 positions,
-- normals, UVs, and triangle indices into a Roblox `EditableMesh` + finalized `MeshPart`
-- (`customGpuShadersAvailable = false`, `[TERBATAS]` PBR SurfaceAppearance).
function RobloxRenderAdapter.uploadSkyMesh(
	sink: RobloxRenderSink,
	meshBuf: buffer,
	appearanceOpt: SurfaceAppearanceDesc?
): (EditableMeshHandle, number, MeshDecoder.DecodedSkyMesh)
	local decoded = MeshDecoder.decodeSkyMeshV32(meshBuf, MAX_EDITABLE_MESH_VERTICES, MAX_EDITABLE_MESH_TRIANGLES)
	local em = sink.createEditableMesh()
	local vIds: { number } = table.create(decoded.vertexCount)
	for v = 0, decoded.vertexCount - 1 do
		local pOff = v * 12
		vIds[v + 1] = sink.addVertex(
			em,
			buffer.readf32(decoded.positionsBuffer, pOff + 0),
			buffer.readf32(decoded.positionsBuffer, pOff + 4),
			buffer.readf32(decoded.positionsBuffer, pOff + 8)
		)
		sink.addNormal(
			em,
			buffer.readf32(decoded.normalsBuffer, pOff + 0),
			buffer.readf32(decoded.normalsBuffer, pOff + 4),
			buffer.readf32(decoded.normalsBuffer, pOff + 8)
		)
		local uOff = v * 8
		sink.addUV(
			em,
			buffer.readf32(decoded.uvsBuffer, uOff + 0),
			buffer.readf32(decoded.uvsBuffer, uOff + 4)
		)
	end
	for t = 0, decoded.triangleCount - 1 do
		local i0: number
		local i1: number
		local i2: number
		if decoded.indexIsU32 then
			local base = t * 12
			i0 = buffer.readu32(decoded.indicesBuffer, base + 0)
			i1 = buffer.readu32(decoded.indicesBuffer, base + 4)
			i2 = buffer.readu32(decoded.indicesBuffer, base + 8)
		else
			local base = t * 6
			i0 = buffer.readu16(decoded.indicesBuffer, base + 0)
			i1 = buffer.readu16(decoded.indicesBuffer, base + 2)
			i2 = buffer.readu16(decoded.indicesBuffer, base + 4)
		end
		sink.addTriangle(em, vIds[i0 + 1], vIds[i1 + 1], vIds[i2 + 1])
	end
	local app: SurfaceAppearanceDesc = if appearanceOpt ~= nil
		then appearanceOpt
		else {
			shaderModuleId = 0,
			pipelineId = 0,
			normalMapConvention = "OpenGL_+Y",
			alphaMode = "Overlay",
			colorTintR = 1.0,
			colorTintG = 1.0,
			colorTintB = 1.0,
			customGpuShadersAvailable = false,
			shaderClassification = "[TERBATAS]",
		}
	local partId = sink.finalizeMeshPart(em, app)
	return em, partId, decoded
end

return RobloxRenderAdapter
