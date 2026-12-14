--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_layer3_decoders.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 41 Phase 1 & Phase 2 (`G-2` & `G-3`) 9/9 live differential test suite covering:
	  - Block 1 (`G-2`): Empty-inventory & corrupt `SKYVFS01` fail-closed proofs + real `libBootloader.so`
	    `AAssetStream` (`0x00D05064`), `FileStream` (`0x00D0BA8C`), Lua `FILE*` reader (`0x00D38390`),
	    `SystemIO::GetAssetSize` (`0x02A64E48`), `SystemIO::ReadAssetBuffer` (`0x02A64C9C`), and
	    `SystemIO::ReadAssetSized` (`0x02A68078`) missing-asset `-ENOENT`/`NULL` proofs + valid `SKYVFS01`
	    `tests/unit_fixtures/*` round-trip.
	  - Block 2 (Family A): Real `0x02A04FA4` (`stbi_zlib_compress`) + `0x02A0C8A0` RFC 1950/1951 DEFLATE + Adler-32.
	  - Block 3 (Family B): Read-only pure `[EKSAK 1:1]` `SLICE_46` MeshOptimizer (`0x02AB8EC8`/`0x02AB7A80`/`0x02AB85F8`),
	    `SLICE_52` RichText (`0x02A85D70`), `SLICE_01` CRC32BE (`0x02A7BDA8`), `SLICE_54` OpenSSL BLAKE2s-256 & MD5.
	  - Block 4 (Family C): Real `0x029A5A40` (`json_parse_ex` / `jsmn`) valid nested JSON DOM + invalid syntax `NULL`.
	  - Block 5 (Family D): Real PUC-Rio Lua 5.2.0 VM (`0x00D37A80` -> `0x00D3F4C4` -> `0x00D36FE0` -> `0x00D381EC` ->
	    `0x00D330B4` -> `0x00D34EAC` -> `0x00D4FC3C`) live compilation & execution (`"Lua 5.2:42"`, `"fact5=120"`).
	  - Block 6 (Family E & F): Real *Sky* `AllLevelList.lua` (`0x00F96684`), `resource.manifest` (`0x029F4918`/`0x029F5094`),
	    `.mesh` (`0x019BC408`), and `.slug` (`0x01E82278`) resolvers.
	Returns a single deterministic `buffer` hashed with `0`-byte drift across all `9/9` live backends.
]]

local Memory = require("../src/vm/memory")
local AArch64Cpu = require("../src/vm/aarch64_cpu")
local UopVm = require("../src/vm/aarch64_uop_vm")
local Int64 = require("../src/vm/int64")
local LibmBionic = require("../src/vm/libm_bionic")

-- Read-only frozen pure `[EKSAK 1:1]` modules (ZERO edits to `src/core/`)
local CanonicalRoElf = require("../src/core/sky_elf_canonical_ro/elf_ro_bundle")
local S01Crc32 = require("../src/core/scatter_gather_crc32be")
local S46MeshOpt = require("../src/core/sky_v13_meshopt_codec/bundle")
local S52RichText = require("../src/core/sky_v16_richtext_markup/bundle")
local S54OpenSsl = require("../src/core/sky_v17_openssl_crypto_hashes/bundle")
local LiftedV10Yoga = require("../src/core/sky_autolifted_v10_a53_veneers_nothrow_jt_yoga")
local LiftedV10Libcxx = require("../src/core/sky_autolifted_v10_libcxx_string_ldexp_lldiv")
local UopS68Shard1 = require("../src/core/sky_uop_1p_eksak_closure_2500_s68/shard_1")
local UopS67Shard8 = require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/shard_8")
local UopS69Shard0 = require("../src/core/sky_uop_3p_eksak_closure_4000_s69/shard_0")
local UopBatch12kShard0 = require("../src/core/sky_uop_batch_12000/shard_0")
local UopS64Shard2 = require("../src/core/sky_uop_batch_5500_s64/shard_2")
local UopBatch6kShard0 = require("../src/core/sky_uop_batch_6000/shard_0")
local UopMetaShard0 = require("../src/core/sky_uop_metasystem_and_vtables_24500/shard_0")
local UopS66Shard0 = require("../src/core/sky_uop_tier_a_ge48_4000_s66/shard_0")

-- Segregated `[TERBATAS_PLATFORM_BRIDGE]` modules
local PlatformBridge = require("../src/platform/platform_bridge")
local UnlockedBatch01 = require("../src/platform/unlocked_layer1_boot_and_vfs/uop_image")
local UnlockedBatch02 = require("../src/platform/unlocked_layer2_1p_sky_sweep/bundle")
local UnlockedLayer3Decoders = require("../src/platform/unlocked_layer3_asset_decoders/uop_image")

local ErrnoDefs = PlatformBridge.ErrnoDefs
local Vfs = PlatformBridge.Vfs
local AssetVfsLoader = PlatformBridge.AssetVfsLoader

local ARENA_BASE = 0x60000000
local ARENA_TOTAL = 0x00400000 -- 4 MiB
local SP_INIT = 0x603F0000
local HEAP_BASE = 0x68000000
local HEAP_SIZE = 0x00400000 -- 4 MiB
local SENTINEL_LR = 0x7FFF0000

local outParts: { string } = {}
local s8 = buffer.create(8)

local function emitTag(t: string)
	table.insert(outParts, t .. ":")
end

local function emitU32(v: number)
	buffer.writeu32(s8, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(outParts, buffer.readstring(s8, 0, 4))
end

local function emitBytes(s: string)
	emitU32(#s)
	table.insert(outParts, s)
end

local function strToBuf(s: string): buffer
	local b = buffer.create(#s)
	if #s > 0 then
		buffer.writestring(b, 0, s, #s)
	end
	return b
end

local function writeCStr(cpu: AArch64Cpu.CpuState, addr: number, s: string)
	for i = 1, #s do
		AArch64Cpu.storeU8(cpu, addr + i - 1, string.byte(s, i))
	end
	AArch64Cpu.storeU8(cpu, addr + #s, 0)
end

local function writeBytes(cpu: AArch64Cpu.CpuState, addr: number, s: string)
	for i = 1, #s do
		AArch64Cpu.storeU8(cpu, addr + i - 1, string.byte(s, i))
	end
end

local function readBytes(cpu: AArch64Cpu.CpuState, addr: number, n: number): string
	if n <= 0 then
		return ""
	end
	local b = buffer.create(n)
	for i = 0, n - 1 do
		buffer.writeu8(b, i, AArch64Cpu.loadU8(cpu, addr + i))
	end
	return buffer.readstring(b, 0, n)
end

local function readCStr(cpu: AArch64Cpu.CpuState, addr: number): string
	if addr == 0 then
		return "<NULL>"
	end
	return ErrnoDefs.readGuestCStr(cpu, addr, 0, 4096) or "<NULL>"
end

local function zeroSpan(cpu: AArch64Cpu.CpuState, addr: number, n: number)
	for i = 0, n - 1 do
		AArch64Cpu.storeU8(cpu, addr + i, 0)
	end
end

local function writeLibcxxSso(cpu: AArch64Cpu.CpuState, va: number, s: string)
	zeroSpan(cpu, va, 24)
	AArch64Cpu.storeU8(cpu, va, bit32.lshift(#s, 1))
	writeBytes(cpu, va + 1, s)
end

local function fnv1aSpan(cpu: AArch64Cpu.CpuState, va: number, n: number): number
	local h = 0x811C9DC5
	for i = 0, n - 1 do
		h = Int64.mul32(bit32.bxor(h, AArch64Cpu.loadU8(cpu, va + i)), 0x01000193)
	end
	return h
end

local function containsSub(hay: string, needle: string): boolean
	return string.find(hay, needle, 1, true) ~= nil
end

-- Create main Layer-3 CPU & mount all read-only frozen shards + segregated platform bundles
local mem = Memory.createLinear(ARENA_TOTAL, 0, SP_INIT - ARENA_BASE)
local cpu = AArch64Cpu.create(mem, SP_INIT, 0, ARENA_BASE)
AArch64Cpu.enableHeap(cpu, HEAP_SIZE, HEAP_BASE)
LibmBionic.ensureMounted(cpu)

local vm = UopVm.create(5000000)
local allImgs: { UopVm.UopImage } = {
	CanonicalRoElf.SHARDS[1],
	CanonicalRoElf.SHARDS[2],
	CanonicalRoElf.SHARDS[3],
	UopS68Shard1,
	UopS67Shard8,
	UopS69Shard0,
	UopBatch12kShard0,
	UopS64Shard2,
	UopBatch6kShard0,
	UopMetaShard0,
	UopS66Shard0,
	UnlockedBatch01,
	UnlockedBatch02.SHARDS[1],
	UnlockedBatch02.SHARDS[2],
	UnlockedLayer3Decoders,
}
UopVm.mountImagesBatch(vm, cpu, allImgs, false)
-- Mount the 2 lifted pure `[EKSAK 1:1]` callees (`0x02A397B4` TGC assert helper & `0x00D44D80` Lua hex float helper)
LiftedV10Yoga.registerFunctions(cpu)
LiftedV10Libcxx.registerFunctions(cpu)
-- Bridge lifted `0x02A397B4`'s indirect BLR to uOp-mounted `0x0297DB0C`
AArch64Cpu.registerFunction(cpu, 0x0297DB0C, function(c: AArch64Cpu.CpuState)
	UopVm.execute(vm, c, 0x0297DB0C, 5000000)
end)

local platform = PlatformBridge.new({
	realtimeEpochSec = 1700000000,
	monoNsLo = 1000,
	monoNsHi = 0,
	stepNs = 100,
	enableLayer3 = true,
})
PlatformBridge.attach(cpu, platform)

local function runGuest(rva: number, a0: number?, a1: number?, a2: number?, a3: number?, a4: number?, a5: number?)
	AArch64Cpu.resetRegisters(cpu, SP_INIT, 0)
	AArch64Cpu.setX(cpu, 30, SENTINEL_LR, 0)
	AArch64Cpu.setX(cpu, 0, bit32.band(a0 or 0, 0xFFFFFFFF), 0)
	AArch64Cpu.setX(cpu, 1, bit32.band(a1 or 0, 0xFFFFFFFF), 0)
	AArch64Cpu.setX(cpu, 2, bit32.band(a2 or 0, 0xFFFFFFFF), 0)
	AArch64Cpu.setX(cpu, 3, bit32.band(a3 or 0, 0xFFFFFFFF), 0)
	AArch64Cpu.setX(cpu, 4, bit32.band(a4 or 0, 0xFFFFFFFF), 0)
	AArch64Cpu.setX(cpu, 5, bit32.band(a5 or 0, 0xFFFFFFFF), 0)
	UopVm.execute(vm, cpu, rva, 5000000)
end

-- Zero global log callback cell `[0x0300CC08]` so error paths don't invoke uninit mutex
AArch64Cpu.storeU64(cpu, 0x0300CC08, 0, 0)

-- Construct real `SystemIO` -> `CompositeFS` (`0x02DBF880`) -> `PosixDirFS` (`0x02DBF9E0`, base="")
local SYSIO_VA = ARENA_BASE + 0x10000
local CFS_VA = ARENA_BASE + 0x10200
local PFS_VA = ARENA_BASE + 0x10400
zeroSpan(cpu, SYSIO_VA, 0x600)
AArch64Cpu.storeU64(cpu, SYSIO_VA + 0x10, CFS_VA, 0)
AArch64Cpu.storeU64(cpu, CFS_VA + 0x00, 0x02DBF880, 0)
AArch64Cpu.storeU64(cpu, CFS_VA + 0x10, PFS_VA, 0)
AArch64Cpu.storeU32(cpu, CFS_VA + 0x30, 1)
AArch64Cpu.storeU64(cpu, PFS_VA + 0x00, 0x02DBF9E0, 0)

-- ============================================================================
-- BLOCK 1 (`G-2`): SKYVFS01 Pack Loader & Missing-Asset Fail-Closed Proof
-- ============================================================================
emitTag("BLK1_VFS_L3")
emitU32(platform.implementedPltBoundCount)
emitU32(platform.failClosedPltBoundCount)
local jniSt = platform.jni
assert(jniSt ~= nil)
emitU32(jniSt.implementedSlotsCount)
emitU32(jniSt.failClosedSlotsCount)

-- 1a. Empty SKYVFS01 pack mounts 0 files
local emptyPack = AssetVfsLoader.encodePack({})
local emptySummary = AssetVfsLoader.parseAndMountPack(platform.vfs, emptyPack)
emitU32(emptySummary.entryCount)
emitU32(emptySummary.totalBytes)
emitU32(emptySummary.manifestDigestFnv1a)

-- 1b. 8 fail-closed corrupt/traversal SKYVFS01 negative proofs
local function checkBadPack(buf: buffer, expectedToken: string)
	local ok, err = pcall(function()
		AssetVfsLoader.parseAndMountPack(platform.vfs, buf)
	end)
	emitU32(if (not ok) and containsSub(tostring(err), expectedToken) then 1 else 0)
end

-- (1) Truncated header
checkBadPack(strToBuf("SKYV"), "FAIL_CLOSED_SKYVFS_TRUNCATED_HEADER")
-- (2) Bad magic
checkBadPack(strToBuf("BADMAGIC\001\000\000\000\000\000\000\000"), "FAIL_CLOSED_SKYVFS_BAD_MAGIC")
-- (3) Unsupported version (v=2)
local badVer = buffer.create(16)
buffer.writestring(badVer, 0, "SKYVFS01", 8)
buffer.writeu32(badVer, 8, 2)
buffer.writeu32(badVer, 12, 0)
checkBadPack(badVer, "FAIL_CLOSED_SKYVFS_UNSUPPORTED_VERSION")
-- (4) Unsupported flags (flags=1)
local validOne = AssetVfsLoader.encodePack({
	{ path = "tests/unit_fixtures/tmp.bin", data = strToBuf("ABCD") },
})
local badFlags = buffer.create(buffer.len(validOne))
buffer.copy(badFlags, 0, validOne, 0, buffer.len(validOne))
buffer.writeu16(badFlags, 18, 1)
checkBadPack(badFlags, "FAIL_CLOSED_SKYVFS_UNSUPPORTED_FLAGS")
-- (5) Traversal path (`../escape.txt`)
local travPath = "../escape.txt"
local badTrav = buffer.create(16 + 16 + #travPath + 4)
buffer.writestring(badTrav, 0, "SKYVFS01", 8)
buffer.writeu32(badTrav, 8, 1)
buffer.writeu32(badTrav, 12, 1)
buffer.writeu16(badTrav, 16, #travPath)
buffer.writeu16(badTrav, 18, 0)
buffer.writeu32(badTrav, 20, 32 + #travPath)
buffer.writeu32(badTrav, 24, 4)
buffer.writeu32(badTrav, 28, AssetVfsLoader.fnv1a32String("ABCD"))
buffer.writestring(badTrav, 32, travPath, #travPath)
buffer.writestring(badTrav, 32 + #travPath, "ABCD", 4)
checkBadPack(badTrav, "FAIL_CLOSED_SKYVFS_INVALID_PATH")
-- (6) Duplicate normalized path
local dupPath = "tests/unit_fixtures/dup.txt"
local recSz = 16 + #dupPath
local badDup = buffer.create(16 + recSz * 2 + 4)
buffer.writestring(badDup, 0, "SKYVFS01", 8)
buffer.writeu32(badDup, 8, 1)
buffer.writeu32(badDup, 12, 2)
local payOffDup = 16 + recSz * 2
local csumAbcd = AssetVfsLoader.fnv1a32String("ABCD")
for r = 0, 1 do
	local base = 16 + r * recSz
	buffer.writeu16(badDup, base + 0, #dupPath)
	buffer.writeu16(badDup, base + 2, 0)
	buffer.writeu32(badDup, base + 4, payOffDup)
	buffer.writeu32(badDup, base + 8, 4)
	buffer.writeu32(badDup, base + 12, csumAbcd)
	buffer.writestring(badDup, base + 16, dupPath, #dupPath)
end
buffer.writestring(badDup, payOffDup, "ABCD", 4)
checkBadPack(badDup, "FAIL_CLOSED_SKYVFS_DUPLICATE_PATH")
-- (7) Truncated payload
local badTrunc = buffer.create(buffer.len(validOne) - 2)
buffer.copy(badTrunc, 0, validOne, 0, buffer.len(validOne) - 2)
checkBadPack(badTrunc, "FAIL_CLOSED_SKYVFS_TRUNCATED_PAYLOAD")
-- (8) Checksum mismatch (flip last byte)
local badCsum = buffer.create(buffer.len(validOne))
buffer.copy(badCsum, 0, validOne, 0, buffer.len(validOne))
buffer.writeu8(badCsum, buffer.len(badCsum) - 1, bit32.bxor(buffer.readu8(badCsum, buffer.len(badCsum) - 1), 0xFF))
checkBadPack(badCsum, "FAIL_CLOSED_SKYVFS_CHECKSUM_MISMATCH")
-- Atomic check: rejected packs mounted 0 files
emitU32(if Vfs.getFileBytes(platform.vfs, "tests/unit_fixtures/tmp.bin") == nil then 1 else 0)

-- 1c. Missing original Sky assets MUST fail closed with NULL (0) / 0 / ENOENT (2) across real libBootloader.so functions!
local PATH_VA = ARENA_BASE + 0x11000
local STREAM_VA = ARENA_BASE + 0x11400
local OUTSZ_VA = ARENA_BASE + 0x11800
local OUTBUF_VA = ARENA_BASE + 0x12000
local MODE_RB_VA = ARENA_BASE + 0x11200
writeCStr(cpu, MODE_RB_VA, "rb")

local SKY_MISSING_PATHS: { string } = {
	"Data/Scripts/Bin/AllLevelList.lua",
	"Data/Manifests/android/resource.manifest",
	"Data/Meshes/Bin/Test.mesh",
	"Data/Fonts/Bin/Default.slug",
	"Data/Resources/QuestConfig.json",
	"strings.bank",
}
for i = 1, #SKY_MISSING_PATHS do
	local sp = SKY_MISSING_PATHS[i]
	writeCStr(cpu, PATH_VA, sp)
	-- Real 0x00D05064 (`AAssetStream` ctor) -> [stream+8] == 0
	ErrnoDefs.setErrno(cpu, 0)
	zeroSpan(cpu, STREAM_VA, 64)
	runGuest(0x00D05064, STREAM_VA, ErrnoDefs.AASSET_MGR_HANDLE, PATH_VA)
	local aaLo, aaHi = AArch64Cpu.loadU64(cpu, STREAM_VA + 8)
	emitU32(if aaLo == 0 and aaHi == 0 then 1 else 0)
	-- Real 0x00D0BA8C (`FileStream` ctor) -> [stream+8] == 0, errno == ENOENT (2)
	ErrnoDefs.setErrno(cpu, 0)
	zeroSpan(cpu, STREAM_VA, 64)
	runGuest(0x00D0BA8C, STREAM_VA, PATH_VA, 0)
	local fsLo, fsHi = AArch64Cpu.loadU64(cpu, STREAM_VA + 8)
	emitU32(if fsLo == 0 and fsHi == 0 then 1 else 0)
	emitU32(ErrnoDefs.getErrno(cpu))
	-- Real 0x02A64E48 (`SystemIO::GetAssetSize`) -> W0 == 0, errno == ENOENT (2)
	ErrnoDefs.setErrno(cpu, 0)
	AArch64Cpu.storeU64(cpu, OUTSZ_VA, 0xDEADBEEF, 0)
	runGuest(0x02A64E48, SYSIO_VA, PATH_VA, OUTSZ_VA)
	emitU32(AArch64Cpu.getW(cpu, 0))
	emitU32(ErrnoDefs.getErrno(cpu))
end

-- Real `fopen` on missing Sky asset -> NULL (0) + ENOENT (2)
ErrnoDefs.setErrno(cpu, 0)
writeCStr(cpu, PATH_VA, "Data/Scripts/Bin/AllLevelList.lua")
AArch64Cpu.resetRegisters(cpu, SP_INIT, 0)
AArch64Cpu.setX(cpu, 0, PATH_VA, 0)
AArch64Cpu.setX(cpu, 1, MODE_RB_VA, 0)
PlatformBridge.callSymbol(cpu, platform, "fopen")
local fMissLo, fMissHi = AArch64Cpu.getX(cpu, 0)
emitU32(if fMissLo == 0 and fMissHi == 0 then 1 else 0)
emitU32(ErrnoDefs.getErrno(cpu))

-- Real 0x02A64C9C (`SystemIO::ReadAssetBuffer`) on missing Sky path -> ENOENT (2) + TGC fail-closed assert
ErrnoDefs.setErrno(cpu, 0)
local okMissRead, errMissRead = pcall(function()
	runGuest(0x02A64C9C, SYSIO_VA, PATH_VA, OUTBUF_VA, 256)
end)
emitU32(if (not okMissRead) and containsSub(tostring(errMissRead), "FAIL_CLOSED_GUEST_PTHREAD_KILL_TRAP") then 1 else 0)
emitU32(ErrnoDefs.getErrno(cpu))

-- 1d. Valid `SKYVFS01` pack mount (`tests/unit_fixtures/*`) round-tripped through AAsset, FileStream, Lua FILE* & SystemIO!
local FIX_HELLO = "SKYVFS01_HELLO_ROUNDTRIP_99"
local FIX_JSON = '{"ver":35,"ok":true,"arr":[1,2,3],"tag":"sky"}'
local FIX_LUA = "return 40 + 2"
local unitPack = AssetVfsLoader.encodePack({
	{ path = "tests/unit_fixtures/hello.txt", data = strToBuf(FIX_HELLO) },
	{ path = "tests/unit_fixtures/sample.json", data = strToBuf(FIX_JSON) },
	{ path = "tests/unit_fixtures/sample.lua", data = strToBuf(FIX_LUA) },
})
local unitSummary = AssetVfsLoader.parseAndMountPack(platform.vfs, unitPack)
emitU32(unitSummary.entryCount)
emitU32(unitSummary.totalBytes)
emitU32(unitSummary.manifestDigestFnv1a)

writeCStr(cpu, PATH_VA, "tests/unit_fixtures/hello.txt")
-- Real `0x00D05064` (`AAssetStream`) + `0x00D0982C` (`AAssetStream::Read`)
zeroSpan(cpu, STREAM_VA, 64)
runGuest(0x00D05064, STREAM_VA, ErrnoDefs.AASSET_MGR_HANDLE, PATH_VA)
zeroSpan(cpu, OUTBUF_VA, 64)
runGuest(0x00D0982C, STREAM_VA, OUTBUF_VA, 64)
local aaReadN = AArch64Cpu.getW(cpu, 0)
emitU32(aaReadN)
emitBytes(readBytes(cpu, OUTBUF_VA, aaReadN))
-- Real `AAssetManager_open` + `AAsset_getLength` + `AAsset_getBuffer` + `AAsset_close`
AArch64Cpu.resetRegisters(cpu, SP_INIT, 0)
AArch64Cpu.setX(cpu, 0, ErrnoDefs.AASSET_MGR_HANDLE, 0)
AArch64Cpu.setX(cpu, 1, PATH_VA, 0)
AArch64Cpu.setW(cpu, 2, 1)
PlatformBridge.callSymbol(cpu, platform, "AAssetManager_open")
local aaHLo, aaHHi = AArch64Cpu.getX(cpu, 0)
AArch64Cpu.setX(cpu, 0, aaHLo, aaHHi)
PlatformBridge.callSymbol(cpu, platform, "AAsset_getLength")
local aaLen = AArch64Cpu.getW(cpu, 0)
AArch64Cpu.setX(cpu, 0, aaHLo, aaHHi)
PlatformBridge.callSymbol(cpu, platform, "AAsset_getBuffer")
local aaBufLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(aaLen)
emitBytes(readBytes(cpu, aaBufLo, aaLen))
AArch64Cpu.setX(cpu, 0, aaHLo, aaHHi)
PlatformBridge.callSymbol(cpu, platform, "AAsset_close")

-- Real `0x00D0BA8C` (`FileStream`) + `0x00D0C818` (`FileStream::Read`)
zeroSpan(cpu, STREAM_VA, 64)
runGuest(0x00D0BA8C, STREAM_VA, PATH_VA, 0)
zeroSpan(cpu, OUTBUF_VA, 64)
runGuest(0x00D0C818, STREAM_VA, OUTBUF_VA, 64)
local fsReadN = AArch64Cpu.getW(cpu, 0)
emitU32(fsReadN)
emitBytes(readBytes(cpu, OUTBUF_VA, fsReadN))

-- Real `fopen` + `0x00D38390` (Lua `FILE*` reader) + `fclose`
AArch64Cpu.resetRegisters(cpu, SP_INIT, 0)
AArch64Cpu.setX(cpu, 0, PATH_VA, 0)
AArch64Cpu.setX(cpu, 1, MODE_RB_VA, 0)
PlatformBridge.callSymbol(cpu, platform, "fopen")
local fpLo, fpHi = AArch64Cpu.getX(cpu, 0)
local LOADF_VA = ARENA_BASE + 0x13000
local LOADSZ_VA = ARENA_BASE + 0x13800
zeroSpan(cpu, LOADF_VA, 0x420)
AArch64Cpu.storeU64(cpu, LOADF_VA + 8, fpLo, fpHi)
runGuest(0x00D38390, 0, LOADF_VA, LOADSZ_VA)
local luaPtrLo, _ = AArch64Cpu.getX(cpu, 0)
local luaRdSz, _ = AArch64Cpu.loadU64(cpu, LOADSZ_VA)
emitU32(luaRdSz)
emitBytes(readBytes(cpu, luaPtrLo, luaRdSz))
runGuest(0x00D38390, 0, LOADF_VA, LOADSZ_VA)
local luaEofLo, luaEofHi = AArch64Cpu.getX(cpu, 0)
emitU32(if luaEofLo == 0 and luaEofHi == 0 then 1 else 0)
AArch64Cpu.resetRegisters(cpu, SP_INIT, 0)
AArch64Cpu.setX(cpu, 0, fpLo, fpHi)
PlatformBridge.callSymbol(cpu, platform, "fclose")

-- Real `0x02A64E48` (`SystemIO::GetAssetSize`), `0x02A64C9C` (`ReadAssetBuffer`), `0x02A68078` (`ReadAssetSized`)
AArch64Cpu.storeU64(cpu, OUTSZ_VA, 0, 0)
runGuest(0x02A64E48, SYSIO_VA, PATH_VA, OUTSZ_VA)
emitU32(AArch64Cpu.getW(cpu, 0))
local sysSzLo, _ = AArch64Cpu.loadU64(cpu, OUTSZ_VA)
emitU32(sysSzLo)
zeroSpan(cpu, OUTBUF_VA, 64)
runGuest(0x02A64C9C, SYSIO_VA, PATH_VA, OUTBUF_VA, 64)
local sysRd1 = AArch64Cpu.getW(cpu, 0)
emitU32(sysRd1)
emitBytes(readBytes(cpu, OUTBUF_VA, sysRd1))
zeroSpan(cpu, OUTBUF_VA, 64)
AArch64Cpu.storeU32(cpu, OUTSZ_VA, 0)
runGuest(0x02A68078, SYSIO_VA, PATH_VA, OUTBUF_VA, 64, OUTSZ_VA)
local sysRd2 = AArch64Cpu.loadU32(cpu, OUTSZ_VA)
emitU32(sysRd2)
emitBytes(readBytes(cpu, OUTBUF_VA, sysRd2))

-- ============================================================================
-- BLOCK 2 (Family A): RFC 1950/1951 Zlib / DEFLATE + Adler-32 (`0x02A04FA4`)
-- ============================================================================
emitTag("BLK2_ZLIB")
local ZIN_VA = ARENA_BASE + 0x1000
local ZLEN_VA = ARENA_BASE + 0x2000
local zFixture1 = string.rep("SKY_LAYER3_RFC1950_DEFLATE_ROUNDTRIP_0123456789_", 6)
writeBytes(cpu, ZIN_VA, zFixture1)
AArch64Cpu.storeU32(cpu, ZLEN_VA, 0)
runGuest(0x02A04FA4, ZIN_VA, #zFixture1, ZLEN_VA, 8)
local zPtr1Lo, _ = AArch64Cpu.getX(cpu, 0)
local zLen1 = AArch64Cpu.loadU32(cpu, ZLEN_VA)
emitBytes(readBytes(cpu, zPtr1Lo, zLen1))

local zFix2Buf = buffer.create(128)
for i = 0, 127 do
	buffer.writeu8(zFix2Buf, i, bit32.band(i * 13 + 7, 0xFF))
end
local zFixture2 = buffer.readstring(zFix2Buf, 0, 128)
writeBytes(cpu, ZIN_VA, zFixture2)
AArch64Cpu.storeU32(cpu, ZLEN_VA, 0)
runGuest(0x02A04FA4, ZIN_VA, #zFixture2, ZLEN_VA, 8)
local zPtr2Lo, _ = AArch64Cpu.getX(cpu, 0)
local zLen2 = AArch64Cpu.loadU32(cpu, ZLEN_VA)
emitBytes(readBytes(cpu, zPtr2Lo, zLen2))

-- ============================================================================
-- BLOCK 3 (Family B): Read-Only Pure `[EKSAK 1:1]` Codecs (0 edits to `src/core/`)
-- ============================================================================
emitTag("BLK3_PURE_CODECS")

-- 3a. SLICE_46 MeshOptimizer (`0x02AB8EC8` init + `0x02AB7A80` encode -> `0x02AB85F8` decode lossless round-trip)
do
	local mMem = Memory.createLinear(0x00100000, 0x00080000, 0x000FF000)
	local mCpu = AArch64Cpu.create(mMem, 0x600FF000, 0, ARENA_BASE)
	S46MeshOpt.mountElfPages(mCpu)
	S46MeshOpt.registerAll(mCpu)
	local SRC_VA = ARENA_BASE + 0x1000
	local ENC_VA = ARENA_BASE + 0x2000
	local DEC_VA = ARENA_BASE + 0x4000
	for v = 0, 31 do
		for b = 0, 15 do
			local val = if (v % 8) == 0 then bit32.band(0xA5 + b * 7, 0xFF) else bit32.band(0x40 + b + v, 0xFF)
			AArch64Cpu.storeU8(mCpu, SRC_VA + v * 16 + b, val)
		end
	end
	AArch64Cpu.resetRegisters(mCpu, 0x600FF000, 0)
	S46MeshOpt.meshopt_init_array_798_decode_tables(mCpu)
	AArch64Cpu.resetRegisters(mCpu, 0x600FF000, 0)
	AArch64Cpu.setX(mCpu, 0, ENC_VA, 0)
	AArch64Cpu.setX(mCpu, 1, 4096, 0)
	AArch64Cpu.setX(mCpu, 2, SRC_VA, 0)
	AArch64Cpu.setX(mCpu, 3, 32, 0)
	AArch64Cpu.setX(mCpu, 4, 16, 0)
	S46MeshOpt.meshopt_encodeVertexBuffer(mCpu)
	local encLen = AArch64Cpu.getW(mCpu, 0)
	AArch64Cpu.resetRegisters(mCpu, 0x600FF000, 0)
	AArch64Cpu.setX(mCpu, 0, DEC_VA, 0)
	AArch64Cpu.setX(mCpu, 1, 32, 0)
	AArch64Cpu.setX(mCpu, 2, 16, 0)
	AArch64Cpu.setX(mCpu, 3, ENC_VA, 0)
	AArch64Cpu.setX(mCpu, 4, encLen, 0)
	S46MeshOpt.meshopt_decodeVertexBuffer(mCpu)
	local decRc = AArch64Cpu.getW(mCpu, 0)
	local eq = 1
	for i = 0, 511 do
		if AArch64Cpu.loadU8(mCpu, SRC_VA + i) ~= AArch64Cpu.loadU8(mCpu, DEC_VA + i) then
			eq = 0
			break
		end
	end
	emitU32(encLen)
	emitU32(decRc)
	emitU32(eq)
	emitBytes(readBytes(mCpu, ENC_VA, encLen))
end

-- 3b. SLICE_52 RichText Markup (`0x02A85D70` `sky_richtext_parse_tags`)
do
	local rMem = Memory.createLinear(0x00020000, 0x0001E000)
	local rCpu = AArch64Cpu.create(rMem, ARENA_BASE + 0x0001E000, 0, ARENA_BASE)
	S52RichText.mountElfPages(rCpu)
	S52RichText.registerAll(rCpu)
	local ENG_VA = ARENA_BASE + 0x1000
	local DEF_VA = ARENA_BASE + 0x1200
	local ST_VA = ARENA_BASE + 0x1400
	local FLG_VA = ARENA_BASE + 0x1600
	local TAG_VA = ARENA_BASE + 0x2000
	zeroSpan(rCpu, ENG_VA, 0x800)
	local f32b = buffer.create(4)
	buffer.writef32(f32b, 0, 16.0)
	AArch64Cpu.storeU32(rCpu, DEF_VA + 0x00, 1)
	AArch64Cpu.storeU32(rCpu, DEF_VA + 0x04, buffer.readu32(f32b, 0))
	AArch64Cpu.storeU32(rCpu, DEF_VA + 0x64, 0xFFFFFFFF)
	AArch64Cpu.storeU64(rCpu, ENG_VA + 0xF0, DEF_VA, 0)
	buffer.writef32(f32b, 0, 12.0)
	AArch64Cpu.storeU32(rCpu, ST_VA + 0x04, buffer.readu32(f32b, 0))
	AArch64Cpu.storeU32(rCpu, ST_VA + 0x58, 1)
	AArch64Cpu.storeU32(rCpu, ST_VA + 0x64, 0xFFFFFFFF)
	AArch64Cpu.storeU32(rCpu, FLG_VA, 0)
	writeCStr(rCpu, TAG_VA, "{#color(255, 220, 120); size(28.5); center()}")
	AArch64Cpu.resetRegisters(rCpu, ARENA_BASE + 0x0001E000, 0)
	AArch64Cpu.setX(rCpu, 0, ENG_VA, 0)
	AArch64Cpu.setX(rCpu, 1, TAG_VA, 0)
	AArch64Cpu.setX(rCpu, 2, ST_VA, 0)
	AArch64Cpu.setX(rCpu, 3, FLG_VA, 0)
	S52RichText.sky_richtext_parse_tags(rCpu)
	local rtPtrLo, _ = AArch64Cpu.getX(rCpu, 0)
	emitU32(rtPtrLo - TAG_VA)
	emitU32(AArch64Cpu.loadU32(rCpu, FLG_VA))
	emitU32(fnv1aSpan(rCpu, ST_VA, 0xF8))
end

-- 3c. SLICE_01 Scatter-Gather CRC32BE (`0x02A7BDA8`)
do
	local cMem = Memory.createLinear(4096)
	local p1 = "SKY_L3_"
	local p3 = "CRC32BE_OK"
	buffer.writestring(cMem.buf, 0x100, p1, #p1)
	buffer.writestring(cMem.buf, 0x200, p3, #p3)
	-- Slice 0: offset 0x100, len 7
	Memory.writeu64(cMem.buf, 0x00, 0x100, 0)
	Memory.writeu64(cMem.buf, 0x08, #p1, 0)
	-- Slice 1: NULL ptr, len -5 (must be skipped safely!)
	Memory.writeu64(cMem.buf, 0x10, 0, 0)
	Memory.writeu64(cMem.buf, 0x18, 0xFFFFFFFB, 0xFFFFFFFF)
	-- Slice 2: offset 0x200, len 10
	Memory.writeu64(cMem.buf, 0x20, 0x200, 0)
	Memory.writeu64(cMem.buf, 0x28, #p3, 0)
	local crc = S01Crc32.scatterGatherCrc32Be(cMem, 0, 3, 0)
	emitU32(crc)
end

-- 3d. SLICE_54 OpenSSL BLAKE2s-256 & MD5 (`src/core/sky_v17_openssl_crypto_hashes/bundle.luau`)
do
	local hMem = Memory.createLinear(0x00020000, 0x00010000, 0x0001F000)
	local hCpu = AArch64Cpu.create(hMem, ARENA_BASE + 0x0001F000, 0, ARENA_BASE)
	S54OpenSsl.mountElfPages(hCpu)
	S54OpenSsl.registerAll(hCpu)
	local CTX_VA = ARENA_BASE + 0x1000
	local IN_VA = ARENA_BASE + 0x2000
	local OUT_VA = ARENA_BASE + 0x3000
	local msg = "SKY_LAYER3_CRYPTO_HASH_TEST"
	writeBytes(hCpu, IN_VA, msg)

	-- BLAKE2s-256
	zeroSpan(hCpu, CTX_VA, 0x100)
	zeroSpan(hCpu, OUT_VA, 64)
	AArch64Cpu.resetRegisters(hCpu, ARENA_BASE + 0x0001F000, 0)
	AArch64Cpu.setX(hCpu, 0, CTX_VA, 0)
	S54OpenSsl.BLAKE2s_Init(hCpu)
	AArch64Cpu.resetRegisters(hCpu, ARENA_BASE + 0x0001F000, 0)
	AArch64Cpu.setX(hCpu, 0, CTX_VA, 0)
	AArch64Cpu.setX(hCpu, 1, IN_VA, 0)
	AArch64Cpu.setX(hCpu, 2, #msg, 0)
	S54OpenSsl.BLAKE2s_Update(hCpu)
	AArch64Cpu.resetRegisters(hCpu, ARENA_BASE + 0x0001F000, 0)
	AArch64Cpu.setX(hCpu, 0, OUT_VA, 0)
	AArch64Cpu.setX(hCpu, 1, CTX_VA, 0)
	S54OpenSsl.BLAKE2s_Final(hCpu)
	emitBytes(readBytes(hCpu, OUT_VA, 32))

	-- MD5
	zeroSpan(hCpu, CTX_VA, 0x100)
	zeroSpan(hCpu, OUT_VA, 64)
	AArch64Cpu.resetRegisters(hCpu, ARENA_BASE + 0x0001F000, 0)
	AArch64Cpu.setX(hCpu, 0, CTX_VA, 0)
	S54OpenSsl.MD5_Init(hCpu)
	AArch64Cpu.resetRegisters(hCpu, ARENA_BASE + 0x0001F000, 0)
	AArch64Cpu.setX(hCpu, 0, CTX_VA, 0)
	AArch64Cpu.setX(hCpu, 1, IN_VA, 0)
	AArch64Cpu.setX(hCpu, 2, #msg, 0)
	S54OpenSsl.MD5_Update(hCpu)
	AArch64Cpu.resetRegisters(hCpu, ARENA_BASE + 0x0001F000, 0)
	AArch64Cpu.setX(hCpu, 0, OUT_VA, 0)
	AArch64Cpu.setX(hCpu, 1, CTX_VA, 0)
	S54OpenSsl.MD5_Final(hCpu)
	emitBytes(readBytes(hCpu, OUT_VA, 16))
end

-- ============================================================================
-- BLOCK 4 (Family C): JSON Parser (`0x029A5A40` `json_parse_ex` / `jsmn`)
-- ============================================================================
emitTag("BLK4_JSON")
local JSTR_VA = ARENA_BASE + 0x3000
local JBUF_VA = ARENA_BASE + 0x4000
local jsonFromVfs = Vfs.getFileBytes(platform.vfs, "tests/unit_fixtures/sample.json")
assert(jsonFromVfs ~= nil)
writeCStr(cpu, JSTR_VA, jsonFromVfs)
zeroSpan(cpu, JBUF_VA, 0x4000)
runGuest(0x029A5A40, JSTR_VA, JBUF_VA, 0x4000, 0)
local jRootLo, _ = AArch64Cpu.getX(cpu, 0)
emitU32(if jRootLo ~= 0 then 1 else 0)
emitU32(jRootLo - JBUF_VA)
emitU32(fnv1aSpan(cpu, jRootLo, 64))

-- Malformed JSON MUST return NULL (0) cleanly
writeCStr(cpu, JSTR_VA, '{"bad": [1, 2,')
zeroSpan(cpu, JBUF_VA, 0x4000)
runGuest(0x029A5A40, JSTR_VA, JBUF_VA, 0x4000, 0)
local jBadLo, jBadHi = AArch64Cpu.getX(cpu, 0)
emitU32(if jBadLo == 0 and jBadHi == 0 then 1 else 0)

-- ============================================================================
-- BLOCK 5 (Family D): PUC-Rio Lua 5.2.0 VM & Chunk Compiler (`0x00D37A80..0x00D4FC3C`)
-- ============================================================================
emitTag("BLK5_LUA52")
runGuest(0x00D37A80) -- luaL_newstate
local luaStateLo, luaStateHi = AArch64Cpu.getX(cpu, 0)
emitU32(if luaStateLo ~= 0 and luaStateHi == 0 then 1 else 0)
runGuest(0x00D3F4C4, luaStateLo) -- luaopen_base
emitU32(AArch64Cpu.getW(cpu, 0))
runGuest(0x00D32248, luaStateLo) -- lua_gettop
emitU32(AArch64Cpu.getW(cpu, 0))
runGuest(0x00D32CF4, luaStateLo, 0) -- lua_settop(L, 0)

local LSRC1_VA = ARENA_BASE + 0x20000
local LNAME_VA = ARENA_BASE + 0x20400
local LSLEN_VA = ARENA_BASE + 0x20500
local LSRC2_VA = ARENA_BASE + 0x20800
local luaSrc1 = "local t = {10, 20, 12}; local s = 0; for i=1,#t do s = s + t[i] end; return _VERSION .. ':' .. tostring(s)"
writeCStr(cpu, LSRC1_VA, luaSrc1)
writeCStr(cpu, LNAME_VA, "=l3_unit")
runGuest(0x00D36FE0, luaStateLo, LSRC1_VA, #luaSrc1, LNAME_VA, 0) -- luaL_loadbufferx
emitU32(AArch64Cpu.getW(cpu, 0))
runGuest(0x00D330B4, luaStateLo, 0, 1, 0, 0, 0) -- lua_pcallk
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.storeU64(cpu, LSLEN_VA, 0, 0)
runGuest(0x00D34EAC, luaStateLo, 0xFFFFFFFF, LSLEN_VA) -- lua_tolstring(L, -1, &len)
local res1PtrLo, _ = AArch64Cpu.getX(cpu, 0)
local res1Len, _ = AArch64Cpu.loadU64(cpu, LSLEN_VA)
emitBytes(readBytes(cpu, res1PtrLo, res1Len))

local luaSrc2 = "local function f(n) if n<=1 then return 1 end return n*f(n-1) end return 'fact5=' .. tostring(f(5))"
writeCStr(cpu, LSRC2_VA, luaSrc2)
runGuest(0x00D381EC, luaStateLo, LSRC2_VA) -- luaL_loadstring
emitU32(AArch64Cpu.getW(cpu, 0))
runGuest(0x00D330B4, luaStateLo, 0, 1, 0, 0, 0) -- lua_pcallk
emitU32(AArch64Cpu.getW(cpu, 0))
AArch64Cpu.storeU64(cpu, LSLEN_VA, 0, 0)
runGuest(0x00D34EAC, luaStateLo, 0xFFFFFFFF, LSLEN_VA) -- lua_tolstring(L, -1, &len)
local res2PtrLo, _ = AArch64Cpu.getX(cpu, 0)
local res2Len, _ = AArch64Cpu.loadU64(cpu, LSLEN_VA)
emitBytes(readBytes(cpu, res2PtrLo, res2Len))

runGuest(0x00D4FC3C, luaStateLo) -- lua_close
emitU32(1)

-- ============================================================================
-- BLOCK 6 (Family E & F): Sky AllLevelList, resource.manifest, .mesh, .slug
-- ============================================================================
emitTag("BLK6_SKY_EF")

-- 6a. `0x00F96684` (`AllLevelList.lua` loader -> ArenaAlloc `0x029F8FFC` + `malloc_usable_size` + missing fail-closed)
local APPCTX_VA = ARENA_BASE + 0x14000
local OUTLVL_VA = ARENA_BASE + 0x15000
zeroSpan(cpu, APPCTX_VA, 0x200)
zeroSpan(cpu, OUTLVL_VA, 0x200)
AArch64Cpu.storeU64(cpu, APPCTX_VA + 0x18, SYSIO_VA, 0)
ErrnoDefs.setErrno(cpu, 0)
local okLvl, errLvl = pcall(function()
	runGuest(0x00F96684, OUTLVL_VA, APPCTX_VA)
end)
emitU32(if (not okLvl) and containsSub(tostring(errLvl), "FAIL_CLOSED_GUEST_PTHREAD_KILL_TRAP") then 1 else 0)
emitU32(ErrnoDefs.getErrno(cpu))

-- 6b. `0x029F4918` (`Manifest1`) & `0x029F5094` (`Manifest2`) -> missing `Data/Manifests/android/resource.manifest`
local MGR_VA = ARENA_BASE + 0x16000
local PLATSTR_VA = ARENA_BASE + 0x1D000
zeroSpan(cpu, MGR_VA, 0x6000)
writeCStr(cpu, PLATSTR_VA, "android")
AArch64Cpu.storeU64(cpu, MGR_VA + 0x20, PLATSTR_VA, 0)
AArch64Cpu.storeU64(cpu, MGR_VA + 0x5B58, PFS_VA, 0)
AArch64Cpu.storeU64(cpu, MGR_VA + 0x5B50, PFS_VA, 0)
ErrnoDefs.setErrno(cpu, 0)
runGuest(0x029F4918, MGR_VA, 2, ARENA_BASE + 0x1D100, ARENA_BASE + 0x1D200)
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(ErrnoDefs.getErrno(cpu))
ErrnoDefs.setErrno(cpu, 0)
runGuest(0x029F5094, MGR_VA, 2)
emitU32(AArch64Cpu.getW(cpu, 0))
emitU32(ErrnoDefs.getErrno(cpu))

-- 6c. `0x019BC408` (`.mesh` path resolver: plain + `_StripGeo`)
local MESHDESC_VA = ARENA_BASE + 0x1E000
local MESHBIN_VA = ARENA_BASE + 0x1E200
local MESHSRC_VA = ARENA_BASE + 0x1E400
zeroSpan(cpu, MESHDESC_VA, 0x100)
writeLibcxxSso(cpu, MESHDESC_VA + 0x68, "HeroCape.fbx")
zeroSpan(cpu, MESHBIN_VA, 256)
zeroSpan(cpu, MESHSRC_VA, 256)
runGuest(0x019BC408, MESHDESC_VA, MESHBIN_VA, MESHSRC_VA, 256)
emitBytes(readCStr(cpu, MESHBIN_VA))
emitBytes(readCStr(cpu, MESHSRC_VA))
AArch64Cpu.storeU8(cpu, MESHDESC_VA + 0x98, 1) -- `_StripGeo`
zeroSpan(cpu, MESHBIN_VA, 256)
runGuest(0x019BC408, MESHDESC_VA, MESHBIN_VA, MESHSRC_VA, 256)
emitBytes(readCStr(cpu, MESHBIN_VA))

-- 6d. `0x01E82278` (`.slug` font resolver, mounted from `PLATFORM_BATCH_02`)
local SLUGDESC_VA = ARENA_BASE + 0x1F000
local SLUGCTX_VA = ARENA_BASE + 0x1F200
zeroSpan(cpu, SLUGDESC_VA, 0x100)
zeroSpan(cpu, SLUGCTX_VA, 0x100)
AArch64Cpu.storeU16(cpu, SLUGDESC_VA + 0x34, 1)
writeLibcxxSso(cpu, SLUGDESC_VA + 0x68, "regular")
runGuest(0x01E82278, SLUGDESC_VA, SLUGCTX_VA)
emitU32(AArch64Cpu.loadU8(cpu, SLUGDESC_VA + 0x36))

local joined = table.concat(outParts)
local outBuf = buffer.create(#joined)
buffer.writestring(outBuf, 0, joined, #joined)
return outBuf
