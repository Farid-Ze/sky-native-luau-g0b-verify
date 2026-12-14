--!strict
--!native
--!optimize 2
--[[
	tests/test_platform_s57_vol_wav_music_unit.luau
	Session 57 Phase 2 (`G-3`) Differential Unit Suite (`9/9` live + `3/3` standalone CI):
	  1. Empty-VFS fail-closed check (POSIX `open("Data/Tex3D/PerlinNoise.vol")` -> `-1`, `errno=ENOENT(2)`).
	  2. `Vol3dCloudParser` & `WavFntMusicRuntime` CWE-125/CWE-190 fail-closed guards + self-contained
	     wire tests + frozen `SLICE_15` (`0x01953BBC` & `0x014A8F10`) parity against Unicorn ARM64.
	  3. Optional live-pack section (injected in-memory during `9/9` verification, `nil` in CI):
	     - ALL `3/3` unmodified `.vol` (`PerlinNoise.vol` 32^3 + MC, `CloudFluffy.vol` 64^3 + MC,
	       `CloudNoise.vol` 128^3 exact EOF + trilinear sampling).
	     - ALL `7/7` unmodified `.wav` IMA-ADPCM `0x0011` stereo decode (`silence.wav` == 0 max_abs).
	     - ALL `2/2` unmodified `.fnt` (`Arial32.fnt` 95 chars + 91 kernings, `Consolas32.fnt` 95 chars).
	     - Unmodified `MasterBankGold.strings.bank` (`92` `event:/music/sheets/*`) + `Music_Sheets.bank`
	       + bounded `FSB5` prefixes (`Music_Sheets.assets`, `SFX_Instrument.assets` 533, `SFX_Instrument.streams` 35)
	       driving the 15-key instrument & sheet state machine (`customFmodDspAvailable=false`, `unbacked=0`).
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local UopVm = require("../src/vm/aarch64_uop_vm")
local Memory = require("../src/vm/memory")
local Float754 = require("../src/vm/float754")
local Neon128 = require("../src/vm/neon128")
local SkyCloudAndMC = require("../src/core/sky_cloud_voxel_and_marching_cubes")
local PlatformBridge = require("../src/platform/platform_bridge")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local FmodBankParser = require("../src/platform/fmod_bank_parser")
local Vol3dCloudParser = require("../src/platform/vol3d_cloud_parser")
local WavFntMusicRuntime = require("../src/platform/wav_fnt_music_runtime")
local _ = UopVm

local __S57_UNIT_LIVE_PACK_BUF: buffer? = nil

local ARENA = 0x60000000
local PLT_OPEN = 0x02C4ADF0
local PLT_ERRNO = 0x02C4AB50

local outChunks: { string } = {}
local function emitLine(s: string) table.insert(outChunks, s .. "\n") end

local function writeCString(cpu: AArch64Cpu.CpuState, va: number, s: string)
	for i = 1, #s do AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(s, i)) end
	AArch64Cpu.storeU8(cpu, va + #s, 0)
end

local function buildSyntheticVol2x2x2(): buffer
	local b = buffer.create(0x1000 + 8)
	buffer.writeu32(b, 0, 0x554C4F56)
	buffer.writeu32(b, 4, 4)
	buffer.writestring(b, 8, "Unit2x2x2.vol")
	buffer.writeu32(b, 0x010C, 2)
	buffer.writeu32(b, 0x0110, 1)
	buffer.writeu32(b, 0x0114, 1)
	local vals = { 0, 32, 64, 96, 128, 160, 224, 255 }
	for i = 1, 8 do buffer.writeu8(b, 0x1000 + i - 1, vals[i]) end
	return b
end

local function buildSyntheticImaWav1Blk(): buffer
	-- Minimal valid 1-channel, 1-block (8-byte block = 4B hdr + 1x4B word = 9 samples) IMA-ADPCM WAV
	local blkAlign = 8
	local total = 12 + (8 + 20) + (8 + 4) + (8 + blkAlign)
	local b = buffer.create(total)
	buffer.writestring(b, 0, "RIFF"); buffer.writeu32(b, 4, total - 8); buffer.writestring(b, 8, "WAVE")
	buffer.writestring(b, 12, "fmt "); buffer.writeu32(b, 16, 20)
	buffer.writeu16(b, 20, 0x0011); buffer.writeu16(b, 22, 1); buffer.writeu32(b, 24, 24000)
	buffer.writeu32(b, 28, 12000); buffer.writeu16(b, 32, blkAlign); buffer.writeu16(b, 34, 4)
	buffer.writeu16(b, 36, 2); buffer.writeu16(b, 38, 9)
	buffer.writestring(b, 40, "fact"); buffer.writeu32(b, 44, 4); buffer.writeu32(b, 48, 9)
	buffer.writestring(b, 52, "data"); buffer.writeu32(b, 56, blkAlign)
	buffer.writei16(b, 60, 100); buffer.writeu8(b, 62, 10); buffer.writeu8(b, 63, 0)
	buffer.writeu32(b, 64, 0x76543210)
	return b
end

emitLine("S57_UNIT_BEGIN")

-- 1. Empty-VFS POSIX fail-closed check
local cpu = AArch64Cpu.create(Memory.createLinear(0x10000))
AArch64Cpu.mountElfZeroSpan(cpu, ARENA, 0x20000, false)
local p57 = PlatformBridge.attach(cpu, PlatformBridge.new({ enableS55Bignum = true }))
assert(p57.implementedPltBoundCount == 406 and p57.failClosedPltBoundCount == 367)
writeCString(cpu, ARENA + 0x100, "Data/Tex3D/PerlinNoise.vol")
AArch64Cpu.setX(cpu, 0, ARENA + 0x100, 0); AArch64Cpu.setX(cpu, 1, 0, 0); AArch64Cpu.setX(cpu, 2, 0, 0)
cpu.fnTable[PLT_OPEN](cpu)
local fdLo, fdHi = AArch64Cpu.getX(cpu, 0)
assert(fdLo == 0xFFFFFFFF and fdHi == 0xFFFFFFFF)
cpu.fnTable[PLT_ERRNO](cpu)
local epLo, _ = AArch64Cpu.getX(cpu, 0)
local errNo = AArch64Cpu.loadU32(cpu, epLo)
assert(errNo == 2)
assert(not Vol3dCloudParser.CUSTOM_GPU_SHADERS_AVAILABLE and Vol3dCloudParser.SHADER_CLASSIFICATION == "[TERBATAS]")
assert(not WavFntMusicRuntime.CUSTOM_FMOD_DSP_AVAILABLE and WavFntMusicRuntime.UNBACKED_AUDIO_PLAYER_COUNT == 0)
emitLine(string.format("EMPTY_VFS_FAIL_CLOSED=OK fd=-1 errno=%d gpu_shaders=false fmod_dsp=false unbacked_audio=0", errNo))

-- 2. Negative CWE-125/CWE-190 fail-closed guards
local negPass = 0
local function expectFail(fn: () -> ())
	local ok = pcall(fn)
	assert(not ok, "expected fail-closed error")
	negPass += 1
end
expectFail(function() Vol3dCloudParser.parseVol3d(buffer.create(100)) end)
do
	local b = buildSyntheticVol2x2x2(); buffer.writeu32(b, 0, 0x12345678)
	expectFail(function() Vol3dCloudParser.parseVol3d(b) end)
end
do
	local b = buildSyntheticVol2x2x2(); buffer.writeu32(b, 4, 3)
	expectFail(function() Vol3dCloudParser.parseVol3d(b) end)
end
do
	local b = buildSyntheticVol2x2x2(); buffer.writeu32(b, 0x010C, 513)
	expectFail(function() Vol3dCloudParser.parseVol3d(b) end)
end
do
	local b = buffer.create(0x1000 + 7); buffer.writeu32(b, 0, 0x554C4F56); buffer.writeu32(b, 4, 4)
	buffer.writeu32(b, 0x010C, 2); buffer.writeu32(b, 0x0110, 1); buffer.writeu32(b, 0x0114, 1)
	expectFail(function() Vol3dCloudParser.parseVol3d(b) end)
end
expectFail(function() WavFntMusicRuntime.decodeWavImaAdpcm(buffer.fromstring("BAD!")) end)
do
	local b = buildSyntheticImaWav1Blk(); buffer.writeu16(b, 20, 1)
	expectFail(function() WavFntMusicRuntime.decodeWavImaAdpcm(b) end)
end
do
	local b = buildSyntheticImaWav1Blk(); buffer.writeu8(b, 62, 89)
	expectFail(function() WavFntMusicRuntime.decodeWavImaAdpcm(b) end)
end
expectFail(function() WavFntMusicRuntime.parseBmFont(buffer.create(0)) end)
expectFail(function() WavFntMusicRuntime.parseBmFont(buffer.fromstring("info face=\"X\" size=12\nchars count=2\nchar id=65 x=0 y=0 width=8 height=8 xoffset=0 yoffset=0 xadvance=8 page=0\n")) end)
expectFail(function() WavFntMusicRuntime.parseFsb5SubsoundNames(buffer.fromstring("RIFF\x10\x00\x00\x00FEV FMT \x00\x00\x00\x00")) end)
emitLine(string.format("NEG_GUARDS_PASS=%d/11", negPass))

-- 3. Self-contained wire tests + SLICE_15 direct parity
local synVol = Vol3dCloudParser.parseVol3d(buildSyntheticVol2x2x2())
local synSampleBits = Float754.f32ToBits(Vol3dCloudParser.sampleTrilinearF32(synVol, 0.5, 0.5, 0.5, false))
local synMc = Vol3dCloudParser.extractCloudSurface(synVol, 0.0, 1, 60000, 20000)
local synWav = WavFntMusicRuntime.decodeWavImaAdpcm(buildSyntheticImaWav1Blk())
local synFnt = WavFntMusicRuntime.parseBmFont(buffer.fromstring(
	'info face="Unit" size=16\ncommon lineHeight=16 base=13 scaleW=64 scaleH=64 pages=1\npage id=0 file="Unit.png"\n'
	.. 'chars count=2\nchar id=65 x=0 y=0 width=8 height=12 xoffset=0 yoffset=1 xadvance=10 page=0\n'
	.. 'char id=86 x=8 y=0 width=8 height=12 xoffset=0 yoffset=1 xadvance=9 page=0\n'
	.. 'kernings count=1\nkerning first=65 second=86 amount=-2\n'
))
local synW = WavFntMusicRuntime.measureTextWidth(synFnt, "AV")
assert(synW == 17, "kerning width must be 10 + 9 - 2 = 17")

-- Direct SLICE_15 probe matching Unicorn ARM64 0x01953BBC & 0x014A8F10
local mcMem = Memory.createLinear(512)
local mcRo = SkyCloudAndMC.mountRodata(mcMem, 0)
local minQ = Neon128.fromU32Lanes(Float754.f32ToBits(-2.5), Float754.f32ToBits(1.25), Float754.f32ToBits(-0.5), 0)
local maxQ = Neon128.fromU32Lanes(Float754.f32ToBits(14.5), Float754.f32ToBits(17.25), Float754.f32ToBits(15.5), 0)
SkyCloudAndMC.marchingCubesBuildGrid_01953BBC(mcMem, mcRo, 0x40, minQ, maxQ, Float754.f32ToBits(1.5), Float754.f32ToBits(2.0))
local gInvStep = buffer.readu32(mcMem.buf, 0x40)
local gDimX, gDimY, gDimZ = buffer.readu32(mcMem.buf, 0x60), buffer.readu32(mcMem.buf, 0x68), buffer.readu32(mcMem.buf, 0x70)
local gMaxV, gMaxT = buffer.readu32(mcMem.buf, 0x78), buffer.readu32(mcMem.buf, 0x7C)
buffer.writeu32(mcMem.buf, 0x100, 1); buffer.writeu32(mcMem.buf, 0x104, 2); buffer.writeu32(mcMem.buf, 0x108, 3)
buffer.writeu32(mcMem.buf, 0x110, 8); buffer.writeu32(mcMem.buf, 0x114, 8); buffer.writeu32(mcMem.buf, 0x118, 8)
buffer.writeu32(mcMem.buf, 0x120, 5); buffer.writeu32(mcMem.buf, 0x124, 0xFFFFFFFD); buffer.writeu32(mcMem.buf, 0x128, 9)
local stepOk = SkyCloudAndMC.cloudSparseGridStep_014A8F10(mcMem, 0x100, 0x110, 0x120, 4)
local sc0, sc1, sc2 = buffer.readu32(mcMem.buf, 0x100), buffer.readu32(mcMem.buf, 0x104), buffer.readu32(mcMem.buf, 0x108)
emitLine(string.format(
	"UNIT_SYN_PARITY=OK vol_diag=0x%08X tri=0x%08X mc_v=%d mc_t=%d mc_h=0x%08X wav_h=0x%08X fnt_h=0x%08X w=%d s15_inv=0x%08X dims=%dx%dx%d cap=%d/%d step=%d:%d,%d,%d",
	synVol.diagNormF32Fnv1a, synSampleBits, synMc.vertexCount, synMc.triangleCount, synMc.meshFnv1a32,
	synWav.pcmFnv1a32, synFnt.digestFnv1a32, synW, gInvStep, gDimX, gDimY, gDimZ, gMaxV, gMaxT, stepOk, sc0, sc1, sc2
))

-- === SECTION B: Live Real Unmodified Sky 0.35.2 Asset Pack (Injected Only During 9/9) ===
if __S57_UNIT_LIVE_PACK_BUF ~= nil then
	local vfs = p57.vfs
	local mountSummary = AssetVfsLoader.parseAndMountPack(vfs, __S57_UNIT_LIVE_PACK_BUF)
	assert(mountSummary.entryCount >= 16, "expected live S57 unit pack entries")
	local function getEntry(path: string): buffer
		local e = vfs.files[path]
		assert(e ~= nil, "missing VFS entry: " .. path)
		return e.data
	end

	-- 1. ALL 3/3 .vol exact-EOF parse + trilinear + SLICE_15 Marching Cubes on PerlinNoise & CloudFluffy
	local vPerlin = Vol3dCloudParser.parseVol3d(getEntry("Data/Tex3D/PerlinNoise.vol"))
	local vFluffy = Vol3dCloudParser.parseVol3d(getEntry("Data/Tex3D/CloudFluffy.vol"))
	local vNoise = Vol3dCloudParser.parseVol3d(getEntry("Data/Tex3D/CloudNoise.vol"))
	assert(vPerlin.cubicDim == 32 and vFluffy.cubicDim == 64 and vNoise.cubicDim == 128)
	local tPerlin = Float754.f32ToBits(Vol3dCloudParser.sampleTrilinearF32(vPerlin, 15.25, 16.5, 17.75, true))
	local tFluffy = Float754.f32ToBits(Vol3dCloudParser.sampleTrilinearF32(vFluffy, 31.25, 32.5, 33.75, true))
	local tNoise = Float754.f32ToBits(Vol3dCloudParser.sampleTrilinearF32(vNoise, 63.25, 64.5, 65.75, true))
	local mcPerlin = Vol3dCloudParser.extractCloudSurface(vPerlin, 0.15, 2, 60000, 20000)
	local mcFluffy = Vol3dCloudParser.extractCloudSurface(vFluffy, 0.0, 4, 60000, 20000)
	assert(mcPerlin.vertexCount > 0 and mcPerlin.vertexCount <= 60000 and mcPerlin.triangleCount <= 20000)
	assert(mcFluffy.vertexCount > 0 and mcFluffy.vertexCount <= 60000 and mcFluffy.triangleCount <= 20000)
	emitLine(string.format(
		"LIVE_VOL_3OF3=OK perlin=%d:0x%08X:t=0x%08X:mc=%d/%d:0x%08X fluffy=%d:0x%08X:t=0x%08X:mc=%d/%d:0x%08X noise=%d:0x%08X:t=0x%08X",
		vPerlin.cubicDim, vPerlin.diagNormF32Fnv1a, tPerlin, mcPerlin.vertexCount, mcPerlin.triangleCount, mcPerlin.meshFnv1a32,
		vFluffy.cubicDim, vFluffy.diagNormF32Fnv1a, tFluffy, mcFluffy.vertexCount, mcFluffy.triangleCount, mcFluffy.meshFnv1a32,
		vNoise.cubicDim, vNoise.diagNormF32Fnv1a, tNoise
	))

	-- 2. ALL 7/7 .wav IMA-ADPCM 0x0011 stereo decode
	local wavPaths = {
		"fabric_rub_small_1.wav", "fabric_rub_small_2.wav", "fabric_rub_small_3.wav",
		"fabric_rub_smaller_1.wav", "fabric_rub_smaller_2.wav", "fabric_rub_smaller_3.wav", "silence.wav",
	}
	local wavParts: { string } = {}
	for i = 1, #wavPaths do
		local w = WavFntMusicRuntime.decodeWavImaAdpcm(getEntry(wavPaths[i]))
		if wavPaths[i] == "silence.wav" then
			assert(w.pcmMaxAbs == 0 and w.nonzeroSamples == 0 and w.decodedFrames == 8000)
		end
		table.insert(wavParts, string.format("%d:0x%08X", w.decodedFrames, w.pcmFnv1a32))
	end
	emitLine("LIVE_WAV_7OF7=OK " .. table.concat(wavParts, ","))

	-- 3. ALL 2/2 .fnt BMFont parse + kerning layout
	local fArial = WavFntMusicRuntime.parseBmFont(getEntry("Data/Fonts/Bin/Arial32.fnt"))
	local fConsolas = WavFntMusicRuntime.parseBmFont(getEntry("Data/Fonts/Bin/Consolas32.fnt"))
	assert(fArial.charCount == 95 and fArial.kerningCount == 91 and fConsolas.charCount == 95 and fConsolas.kerningCount == 0)
	local wArial = WavFntMusicRuntime.measureTextWidth(fArial, "AVATAR Sky 0.35.2")
	local wConsolas = WavFntMusicRuntime.measureTextWidth(fConsolas, "AVATAR Sky 0.35.2")
	emitLine(string.format(
		"LIVE_FNT_2OF2=OK arial=%d/%d:0x%08X:w=%d consolas=%d/%d:0x%08X:w=%d",
		fArial.charCount, fArial.kerningCount, fArial.digestFnv1a32, wArial,
		fConsolas.charCount, fConsolas.kerningCount, fConsolas.digestFnv1a32, wConsolas
	))

	-- 4. FMOD Music_Sheets & SFX_Instrument bounded prefix + MasterBankGold.strings.bank 15-key catalog
	local sb = FmodBankParser.parseStringsBankText(getEntry("Data/Audio/Fmod/fmodandroid/MasterBankGold.strings.bank"))
	local msMeta = FmodBankParser.parseRiffFevBank(getEntry("Data/Audio/Fmod/fmodandroid/Music_Sheets.bank"))
	local msAssets = WavFntMusicRuntime.parseFsb5SubsoundNames(getEntry("Data/Audio/Fmod/fmodandroid/Music_Sheets.assets.bank"))
	local instAssets = WavFntMusicRuntime.parseFsb5SubsoundNames(getEntry("Data/Audio/Fmod/fmodandroid/SFX_Instrument.assets.bank.prefix"))
	local instStreams = WavFntMusicRuntime.parseFsb5SubsoundNames(getEntry("Data/Audio/Fmod/fmodandroid/SFX_Instrument.streams.bank.prefix"))
	assert(msAssets.numSamples == 1 and instAssets.numSamples == 533 and instStreams.numSamples == 35)
	local st = WavFntMusicRuntime.createMusicInstrumentState(sb, { instAssets, instStreams, msAssets })
	assert(#st.sheetIds == 92)
	assert(WavFntMusicRuntime.selectInstrument(st, "Harp"))
	assert(WavFntMusicRuntime.selectMusicSheet(st, "AP14QuestSheet"))
	local okBad1 = WavFntMusicRuntime.playInstrumentNote(st, 0)
	local okBad2 = WavFntMusicRuntime.playInstrumentNote(st, 16)
	assert(not okBad1 and not okBad2)
	for note = 1, 15 do
		local okN = WavFntMusicRuntime.playInstrumentNote(st, note)
		assert(okN)
	end
	assert(WavFntMusicRuntime.selectInstrument(st, "Piano"))
	local okP, smpP = WavFntMusicRuntime.playInstrumentNote(st, 8)
	assert(okP)
	emitLine(string.format(
		"LIVE_MUSIC_15KEY=OK ms_meta=0x%08X ms_a=%d:0x%08X inst_a=%d:0x%08X inst_s=%d:0x%08X insts=%d sheets=%d played=%d last=%s:%s st=0x%08X",
		msMeta.digestFnv1a, msAssets.numSamples, msAssets.allNamesFnv1a32, instAssets.numSamples, instAssets.allNamesFnv1a32,
		instStreams.numSamples, instStreams.allNamesFnv1a32, #st.instrumentIds, #st.sheetIds, st.notesPlayed, st.lastNoteLabel, smpP,
		WavFntMusicRuntime.snapshotDigest(st)
	))
end

emitLine("S57_UNIT_DONE")
return buffer.fromstring(table.concat(outChunks))
