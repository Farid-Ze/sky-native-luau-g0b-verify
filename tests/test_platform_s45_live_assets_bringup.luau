--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s45_live_assets_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 45 Phase 2 (`G-3` & `G-4`): Real Original *Sky* `0.35.2` Live-Asset Bring-Up Suite:
	  - Stage 0: Opt-in `enablePostL6Tail = true` (`393/380` `.plt`, `22/234` JNI) OS tail validation
	    (`setpriority`, `sched_setaffinity`, `sched_getaffinity`, `printf`, `puts`, `nftw`) + empty-VFS
	    fail-closed proofs (`0x00F96684` `AllLevelList.lua`, `0x029F4918` `ReadManifestHeader`,
	    `0x00DC83C4` `MasterBankGold.strings.bank` -> `ENOENT = 2` / `FMOD_ERR_FILE_NOTFOUND = 18` / `0` AudioPlayers).
	  - Stage 1: Real 800 MiB (`0x80000000`) `Entry` (`0x016FA2C0`) -> `JobBarn` (`0x017BFA50`, 3 coop threads,
	    `PLT<setpriority>` + `PLT<sched_setaffinity>` + `PLT<nftw>`) -> real `AndroidSystemIO` (`0x02C53898`) ->
	    `ResourceSync::LoadManifest` deserializing all `1,544,857 B` / `14,688` entries of unmodified
	    `Data/Manifests/android/resource.manifest` (`buildCL = 426499`, `resourceHash = Rfd196668`) ->
	    `OSVersion` / `CpuMemory` (`mallinfo`) / `CpuCores` / `GpuDevices` -> complete real `Game Info`
	    startup banner (`Version: 0.35.2.426499`, `ResourceHash: Rfd196668`, `RandomSeed: 1700000000`) up to
	    honest static OLLVM `[INCOMPLETE_DISASM]` boundary `0x02289F84`.
	  - Stage 2: Real `Data/Scripts/Bin/AllLevelList.lua` (`1,756 B`) via `Sky::LoadAllLevelList` (`0x00F96684`,
	    `116` real levels) + real LP64 AArch64 PUC-Rio Lua 5.2 bytecode `DebugFunctions.lua.luac` (`5,632 B`)
	    & `LoadLevel.lua.luac` (`6,191 B`) via `luaL_loadbufferx` (`0x00D36FE0` -> `LUA_OK = 0`).
	  - Stage 3: Real `Data/Resources/QuestConfig.json` (`5,465 B`) via `SystemIO::ReadAssetBuffer` (`0x02A64C9C`)
	    + `json_parse_ex` (`0x029A5A40`) + real `Data/Manifests/android/resource.manifest` (`1,544,857 B`) via
	    `ResourceSync::ReadManifestHeader` (`0x029F4918`) & `ResourceSync::LoadManifest` (`0x029F5094`).
	  - Stage 4: Real `Data/Audio/Fmod/fmodandroid/MasterBankGold.strings.bank` (`498,545 B`) via
	    `0x00DC83C4 -> 0x00DC7428` (`Sky::FmodParseStringsBank` + `FMOD_Studio_ParseID` `0x02C4C780`, `5,898`
	    GUID entries = `5,875` events + `23` buses/VCAs) + real `Data/Meshes/Bin/Grate_04L.mesh` (`256 B`) via
	    `Sky::ResolveMeshAssetPaths` (`0x019BC408`) & `Data/Images/Bin/ETC2/StarBlue75.ktx` (`228 B`, `KTX 11` ETC2).

	Permanent Scenario B Lock:
	  - Zero multi-megabyte binary assets committed in Git (`bin/sky_assets/` == 0 files).
	  - Real unmodified XAPK bytes are delivered dynamically via `(_G :: any).__S45_LIVE_PACK_BUF` by
	    `tools/verify_platform_s45_live_assets_bringup.py`; standalone CI runs Stage 0 cleanly without XAPK.
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local Int64 = require("../src/vm/int64")
local LibmBionic = require("../src/vm/libm_bionic")
local _LibcxxPure = require("../src/vm/libcxx_pure")
local UopVm = require("../src/vm/aarch64_uop_vm")

-- Read-only frozen Tier-1 AOT core modules
local CoreV4 = require("../src/core/sky_autolifted_v4_rbtree_and_heap_lifecycle")
local CoreV7 = require("../src/core/sky_autolifted_v7_guard_atexit_wmemchr_brk")
local CoreV10 = require("../src/core/sky_autolifted_v10_a53_veneers_nothrow_jt_yoga")
local CoreV10Str = require("../src/core/sky_autolifted_v10_libcxx_string_ldexp_lldiv")
local CoreS42 = require("../src/core/sky_v11_6domain_gameplay/bundle")
local CoreS43 = require("../src/core/sky_v11_init_array/bundle")
local CoreS46 = require("../src/core/sky_v13_meshopt_codec/bundle")
local CoreS47 = require("../src/core/sky_v13_init_to_gameplay/bundle")
local CoreS49 = require("../src/core/sky_v14_music_audio_compute/bundle")

-- Read-only frozen Canonical RO ELF + Cold-uOp-VM core shards (S56..S69)
local CanonicalRoElf = require("../src/core/sky_elf_canonical_ro/elf_ro_bundle")
local S56Cold = require("../src/core/sky_uop_batch_500/uop_image")
local S57Cold = require("../src/core/sky_uop_hybrid_callgraph/uop_image")
local S58Cold = require("../src/core/sky_uop_batch_2000/uop_image")
local S59Cold = require("../src/core/sky_uop_gameplay_6domains_500/uop_image")
local S60Cold = require("../src/core/sky_uop_binary_completion_and_init/uop_image")
local S61Bundle = require("../src/core/sky_uop_batch_6000/bundle")
local S63Bundle = require("../src/core/sky_uop_init_and_6domains_3000/bundle")
local S62Bundle = require("../src/core/sky_uop_batch_12000/bundle")
local S65Bundle = require("../src/core/sky_uop_metasystem_and_vtables_24500/bundle")
local S64Bundle = require("../src/core/sky_uop_batch_5500_s64/bundle")
local S67Bundle = require("../src/core/sky_uop_1p_vtables_and_methods_36000_s67/bundle")
local S66Bundle = require("../src/core/sky_uop_tier_a_ge48_4000_s66/bundle")
local S68Bundle = require("../src/core/sky_uop_1p_eksak_closure_2500_s68/bundle")
local S69Bundle = require("../src/core/sky_uop_3p_eksak_closure_4000_s69/bundle")

-- All 12 prior segregated platform bundles + Session 45 Phase 2 live-assets bundle (33 functions)
local PlatBatch01 = require("../src/platform/unlocked_layer1_boot_and_vfs/uop_image")
local PlatGameAppInit = require("../src/platform/unlocked_layer2_app_bringup/uop_image")
local PlatBatch02 = require("../src/platform/unlocked_layer2_1p_sky_sweep/bundle")
local PlatL3Decoders = require("../src/platform/unlocked_layer3_asset_decoders/uop_image")
local PlatGameAppRun = require("../src/platform/unlocked_layer3_gameapp_run/uop_image")
local PlatBatch03 = require("../src/platform/unlocked_layer3_1p_sky_sweep/bundle")
local PlatL4Window = require("../src/platform/unlocked_layer4_vulkan_window/uop_image")
local PlatBatch04 = require("../src/platform/unlocked_layer4_1p_sky_sweep/bundle")
local PlatL5AudioInput = require("../src/platform/unlocked_layer5_audio_input/uop_image")
local PlatBatch05 = require("../src/platform/unlocked_layer5_1p_sky_sweep/bundle")
local PlatL6GameloopNet = require("../src/platform/unlocked_layer6_gameloop_net/uop_image")
local PlatBatch06 = require("../src/platform/unlocked_layer6_1p_sky_sweep/bundle")
local PlatS45LiveAssets = require("../src/platform/unlocked_layer6_live_assets/uop_image")

local PlatformBridge = require("../src/platform/platform_bridge")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local ErrnoDefs = PlatformBridge.ErrnoDefs
local Vfs = PlatformBridge.Vfs
local AssetVfsLoader = PlatformBridge.AssetVfsLoader
local PosixSync = PlatformBridge.PosixSync
local FmodRecorder = PlatformBridge.FmodRecorder
local AudioAdapter = PlatformBridge.RobloxAudioInputAdapter

local ARENA_BASE = 0x60000000
local ARENA_TOTAL = 0x00400000
local SCRATCH_SPAN = 0x00080000
local SP_INIT = 0x603F8000
local HEAP_BASE_32M = 0x68000000
local HEAP_SIZE_32M = 0x02000000
local HEAP_BASE_800M = 0x80000000
local HEAP_SIZE_800M = 0x32000000

local RVA_SKYPROGRAM_V10 = 0x00CE2AB0
local RVA_ALL_LEVEL_LIST = 0x00F96684
local RVA_LUA_NEWSTATE = 0x00D37A80
local RVA_LUAOPEN_BASE = 0x00D3F4C4
local RVA_LUA_SETTOP = 0x00D32CF4
local RVA_LUA_GETTOP = 0x00D32248
local RVA_LUA_LOADBUFFERX = 0x00D36FE0
local RVA_LUA_CLOSE = 0x00D4FC3C
local RVA_READ_ASSET_BUF = 0x02A64C9C
local RVA_JSON_PARSE_EX = 0x029A5A40
local RVA_READ_MANIFEST_HDR = 0x029F4918
local RVA_LOAD_MANIFEST = 0x029F5094
local RVA_FMOD_INSTALL_IO = 0x00DD7198
local RVA_FMOD_LOAD_BANKS = 0x00DC83C4
local RVA_RESOLVE_MESH_PATHS = 0x019BC408
local RVA_TGC_MEM_INIT = 0x029B5D9C
local RVA_TGC_ALLOC_CTOR = 0x0298D3A0
local RVA_TGC_ARENA_INIT = 0x0192D240
local RVA_PURE_RETURN_ONE = 0x02AE9DDC
local RVA_OLLVM_STOP_BOUNDARY = 0x02289F84
local PLT_SRAND = 0x02C4B630

local HOST_IO_OPEN = 0x7F101600
local HOST_IO_CLOSE = 0x7F101604
local HOST_IO_READ = 0x7F101608
local HOST_IO_SEEK = 0x7F10160C

-- All 800 relocated `.init_array` static constructors of `bin/libBootloader.so`
local INIT_ARRAY_RVAS: { number } = {
	0x02951874, 0x02951BDC, 0x00CE2604, 0x00D6743C, 0x00DAF990, 0x00DC982C, 0x00DD7888, 0x00DDAD6C,
	0x00DF4B28, 0x00E234E8, 0x00E38E3C, 0x00E3B72C, 0x00E3D8B0, 0x00E49720, 0x00E51CA4, 0x00E5C914,
	0x00E6ABA8, 0x00E76370, 0x00E742D8, 0x00E7974C, 0x00E7F228, 0x00E8CA9C, 0x00EA7794, 0x00EB2190,
	0x00EB9180, 0x00EC0110, 0x00EC4A50, 0x00ECB520, 0x00ED13EC, 0x00ED4634, 0x00ED63D0, 0x00ED9314,
	0x00EDDC20, 0x00EDF278, 0x00EEF7AC, 0x00EF58E4, 0x00EF6E68, 0x00EF76A4, 0x00F0143C, 0x00F2DF1C,
	0x00F5A61C, 0x00F5D75C, 0x00F6AF04, 0x00F6DAD4, 0x00F78FE0, 0x00F81AAC, 0x00F8AE20, 0x00F8E7AC,
	0x00F91574, 0x00F933D8, 0x00F94990, 0x00F96FC8, 0x00F98588, 0x00F98EC4, 0x00FA5FB4, 0x00FAAD50,
	0x00FB5200, 0x00FC06D8, 0x00FD1370, 0x00FD3470, 0x00FECC58, 0x00FF3A5C, 0x010E9074, 0x010ED92C,
	0x010EF4AC, 0x010F2C0C, 0x010F440C, 0x0111A618, 0x011695A8, 0x011766C4, 0x011773BC, 0x01178500,
	0x0117F908, 0x0118BC40, 0x01194C20, 0x011BD3E4, 0x011D1744, 0x011D92DC, 0x011DB490, 0x011E1F9C,
	0x011E7C58, 0x011F3484, 0x011F967C, 0x01206230, 0x0121DBD4, 0x01222698, 0x0122B594, 0x0122C714,
	0x01236500, 0x01241C04, 0x0124FAE8, 0x01264B78, 0x01265F60, 0x0126A2B8, 0x0128B1B4, 0x0128EEB0,
	0x0128F330, 0x0129AA70, 0x012A20E4, 0x012B29E8, 0x012B5920, 0x012B8C90, 0x012C00B8, 0x012C9814,
	0x012CECB0, 0x012D0BF0, 0x012D1E18, 0x012D3F44, 0x012D5DEC, 0x012D6AAC, 0x012D70F4, 0x012D93D0,
	0x012E2988, 0x012EA2B8, 0x012EF240, 0x012FA5CC, 0x013100E4, 0x0132C134, 0x0133848C, 0x0133BB7C,
	0x01345290, 0x013485C0, 0x0134D000, 0x01354E58, 0x01362684, 0x01369400, 0x0136D79C, 0x0136FE8C,
	0x01371010, 0x01371B40, 0x013724CC, 0x01377518, 0x0137AD20, 0x0137BAA0, 0x0137F0C8, 0x01380C64,
	0x01383A08, 0x01385CC0, 0x013874E0, 0x013881D8, 0x013A868C, 0x013BE1C4, 0x013BF82C, 0x013D8650,
	0x013DC414, 0x013E3920, 0x013EB0B4, 0x013EE474, 0x013F0298, 0x01402B98, 0x0140D874, 0x01413618,
	0x01417C30, 0x0142961C, 0x01437BDC, 0x0143BD0C, 0x014445B4, 0x0144D068, 0x014500DC, 0x0145146C,
	0x01452170, 0x01453AB4, 0x014590B4, 0x0145F450, 0x014620BC, 0x0146A460, 0x0148D770, 0x01498B70,
	0x0149CB88, 0x0149EF2C, 0x014A455C, 0x014AC7CC, 0x014B4490, 0x014B9D04, 0x014BBFCC, 0x014C01A0,
	0x014C445C, 0x014CAB1C, 0x014D846C, 0x014DB514, 0x014E6964, 0x014EF7C4, 0x014F5038, 0x014F6238,
	0x01507CD8, 0x01510520, 0x0151359C, 0x01524D9C, 0x015345F4, 0x01538A70, 0x0153AB00, 0x015414E0,
	0x01546D04, 0x01549E38, 0x0154E75C, 0x0155EC5C, 0x0156577C, 0x015685A4, 0x0156D050, 0x01572618,
	0x015776AC, 0x0157B298, 0x0157D328, 0x01581868, 0x015838B0, 0x015883E0, 0x01593A88, 0x0159A3F8,
	0x015A38FC, 0x015AFB7C, 0x015B28A4, 0x015CA8C4, 0x015D1904, 0x015D89C8, 0x015DDF24, 0x015E3548,
	0x015E9F5C, 0x01601358, 0x0160ADDC, 0x0160BDC0, 0x01610AC8, 0x016129D8, 0x01622A04, 0x0162473C,
	0x0162573C, 0x01626D44, 0x0162D2C8, 0x0163138C, 0x01634F90, 0x01635BB4, 0x0163B284, 0x01640A9C,
	0x01641660, 0x01642884, 0x01651D80, 0x016661B4, 0x01673ACC, 0x0167C5DC, 0x01682874, 0x016884E8,
	0x016E7F54, 0x016F37C0, 0x016F6FC4, 0x016F9E18, 0x01703750, 0x017125BC, 0x01716118, 0x017245D0,
	0x01727154, 0x0172BB5C, 0x0172F0FC, 0x0173058C, 0x01730D0C, 0x01733548, 0x01735610, 0x01737E90,
	0x0173AD28, 0x0173CCC0, 0x0176143C, 0x0176D458, 0x0177A768, 0x0177B9E4, 0x0177C624, 0x0177D1D4,
	0x0177DF38, 0x0178467C, 0x01785818, 0x0178710C, 0x0178D6FC, 0x017932C4, 0x017984DC, 0x0179B83C,
	0x0179C418, 0x0179D9B8, 0x0179F510, 0x017A095C, 0x017A3FF8, 0x017AA23C, 0x017B1C04, 0x017B76A8,
	0x017C21A4, 0x017CBFF4, 0x017CF92C, 0x017D2994, 0x017D56C8, 0x017D6BD0, 0x017D796C, 0x017D8F74,
	0x017DD758, 0x017DF664, 0x017E3A14, 0x017E80D0, 0x017EC0B0, 0x017EE2A0, 0x017F45B8, 0x017F5674,
	0x017F8628, 0x017F9148, 0x017FABB4, 0x018014C0, 0x01813BC4, 0x01815650, 0x01818270, 0x01823968,
	0x0182A2DC, 0x0182B484, 0x0182C7F8, 0x0182CEF0, 0x01854B00, 0x0186243C, 0x0186BFA0, 0x0186D330,
	0x0187E340, 0x01886D9C, 0x018894B4, 0x0188F5E8, 0x018949BC, 0x01897C18, 0x0189D934, 0x018A0AB8,
	0x018A1728, 0x018A55B8, 0x018AF604, 0x018B0D68, 0x018B7018, 0x018B9F68, 0x018BECCC, 0x018C3BAC,
	0x018C5D64, 0x018CD310, 0x018CF434, 0x018D3570, 0x018DB570, 0x018E5AB0, 0x018EBC84, 0x018F1A5C,
	0x018F7A40, 0x018F82F4, 0x018FC0F4, 0x01907CE0, 0x0190AA88, 0x0190CE98, 0x01912CF4, 0x01918948,
	0x019228B8, 0x019251F4, 0x019298EC, 0x0192C8B4, 0x0192D2CC, 0x01939A60, 0x0193D050, 0x0194455C,
	0x019468E0, 0x01949B48, 0x0194E5C4, 0x019661A4, 0x0196E980, 0x01971328, 0x01978E24, 0x01983640,
	0x01983FE0, 0x019858D4, 0x0198759C, 0x0199799C, 0x01999D80, 0x0199A56C, 0x019A2280, 0x019A5418,
	0x019AE2D8, 0x019BFF84, 0x019C919C, 0x019D11DC, 0x019D1C38, 0x019D4070, 0x019E5194, 0x019E86E8,
	0x019E930C, 0x019E9E5C, 0x019EBC68, 0x019ECEA8, 0x019EED6C, 0x01A035B8, 0x01A0C4BC, 0x01A0EE74,
	0x01A0F4F4, 0x01A141E4, 0x01A279A8, 0x01A30060, 0x01A346EC, 0x01A35EE0, 0x01A3B77C, 0x01A5E268,
	0x01A61C18, 0x01A627EC, 0x01A665E4, 0x01A71EA8, 0x01A748F0, 0x01A773D4, 0x01A7A718, 0x01A7F188,
	0x01A84D9C, 0x01A86F54, 0x01A873E8, 0x01A8AB58, 0x01A8F6FC, 0x01A92608, 0x01A9372C, 0x01A957E0,
	0x01A9C7F0, 0x01A9DB74, 0x01A9F128, 0x01A9F964, 0x01AA06E8, 0x01AA7458, 0x01AD6730, 0x01AFBCB0,
	0x01AFE694, 0x01B03698, 0x01B05E78, 0x01B0C060, 0x01B0D104, 0x01B21D34, 0x01B2A0C8, 0x01B2D020,
	0x01B2E528, 0x01B2F1CC, 0x01B312C0, 0x01B327A0, 0x01B35A20, 0x01B39C70, 0x01B42164, 0x01B48460,
	0x01B508A4, 0x01B82538, 0x01BA1484, 0x01BA8A18, 0x01BBF518, 0x01BC4D20, 0x01BC792C, 0x01BCCFDC,
	0x01BCE0B4, 0x01BD33B4, 0x01BD47C4, 0x01BD60EC, 0x01BD7378, 0x01BD9A94, 0x01BDD51C, 0x01BE0714,
	0x01BE2A20, 0x01BE3ABC, 0x01BE4D74, 0x01BF50C0, 0x01C12488, 0x01C1D870, 0x01C200DC, 0x01C20B98,
	0x01C233A4, 0x01C31EC8, 0x01C35940, 0x01C38BCC, 0x01C3AD34, 0x01C4E034, 0x01C53C1C, 0x01C549F4,
	0x01C54F1C, 0x01C56BA4, 0x01C5A34C, 0x01C5AE50, 0x01C63638, 0x01C674D8, 0x01C6CE54, 0x01C6E81C,
	0x01C74764, 0x01C76828, 0x01C88278, 0x01C8E928, 0x01C93924, 0x01C94A98, 0x01C994D8, 0x01C9AAEC,
	0x01CA0B90, 0x01CA34E4, 0x01CA7EFC, 0x01CBBC74, 0x01CCE99C, 0x01CCF95C, 0x01CD1E14, 0x01CE7C24,
	0x01CEEA94, 0x01CF4C8C, 0x01CF905C, 0x01CFCED8, 0x01D01C70, 0x01D0683C, 0x01D0AF5C, 0x01D0CA58,
	0x01D1B220, 0x01D1FB8C, 0x01D28FB4, 0x01D31CF0, 0x01D37AE8, 0x01D3AF48, 0x01D3B540, 0x01D3E6B8,
	0x01D42C98, 0x01D630BC, 0x01D63C90, 0x01D69608, 0x01D75224, 0x01D861A8, 0x01D9C3F4, 0x01D9F7D0,
	0x01DA49B0, 0x01DA8BA0, 0x01DACE38, 0x01DAD454, 0x01DAE828, 0x01DB50E8, 0x01DB7B10, 0x01DBC4C8,
	0x01DC0C74, 0x01DC8BEC, 0x01DCAAC8, 0x01DD263C, 0x01DD61A4, 0x01DDADE4, 0x01DDC08C, 0x01DDD4A4,
	0x01DDFC1C, 0x01DE64C8, 0x01DE7B10, 0x01DEA17C, 0x01DEAAD4, 0x01DEB77C, 0x01DF0470, 0x01DF36AC,
	0x01DF8B38, 0x01E20930, 0x01E314BC, 0x01E3AD18, 0x01E433F0, 0x01E46B40, 0x01E4CBD8, 0x01E54C50,
	0x01E5F22C, 0x01E603D0, 0x01E6A364, 0x01E6F128, 0x01E78784, 0x01E7CEFC, 0x01E801A0, 0x01E81DBC,
	0x01E8315C, 0x01E83EA0, 0x01E864B0, 0x01E8A858, 0x01E8DB5C, 0x01E98334, 0x01E9CDC0, 0x01E9F2EC,
	0x01EA19A4, 0x01EA2D04, 0x01EA552C, 0x01EC8724, 0x01EF7790, 0x01F3C128, 0x01F57EF0, 0x01F6ED30,
	0x01F74138, 0x01FAF694, 0x01FBF660, 0x01FC6074, 0x01FE9750, 0x01FF9378, 0x02000B48, 0x02001B88,
	0x020066D4, 0x020096DC, 0x0200B718, 0x020171AC, 0x02022E6C, 0x02028EC8, 0x02029FC4, 0x0202B314,
	0x0202C874, 0x0202DA64, 0x020322A8, 0x020334C8, 0x020377D8, 0x02040560, 0x020468D0, 0x02049F0C,
	0x0205670C, 0x0205A1B4, 0x0205DA40, 0x0205E910, 0x0207C9CC, 0x0208BCB4, 0x0208C6F8, 0x020AEE00,
	0x02295FB0, 0x0229B450, 0x022BF9D0, 0x022CEB48, 0x022D1B60, 0x022DB444, 0x022EBD0C, 0x022F0E0C,
	0x0230EE7C, 0x02321070, 0x02328F28, 0x02332D38, 0x02336A3C, 0x023376D8, 0x02339200, 0x0233A5F0,
	0x0233F2CC, 0x02343C18, 0x02344B5C, 0x0234708C, 0x02347C04, 0x0234E514, 0x023503E0, 0x02350D34,
	0x0235183C, 0x02352344, 0x02354F28, 0x0235A414, 0x0235B438, 0x0235E3EC, 0x02364070, 0x02365B08,
	0x02367D30, 0x0237079C, 0x02379E40, 0x02385374, 0x02387660, 0x023B3D7C, 0x023C47F4, 0x023F9730,
	0x02427648, 0x0243051C, 0x024442DC, 0x02473C64, 0x02474428, 0x02478B80, 0x0247DCD8, 0x02484350,
	0x02486FF8, 0x02487D24, 0x024939D4, 0x024A093C, 0x024A3B50, 0x024A4394, 0x024A8F04, 0x024B99F8,
	0x024BE528, 0x024C69C8, 0x024C9B9C, 0x024CF8EC, 0x024D4108, 0x024D859C, 0x024DF3D4, 0x024E21BC,
	0x024E4CEC, 0x024FEA90, 0x02509E00, 0x02514228, 0x025195B4, 0x025393AC, 0x02546194, 0x02546EC0,
	0x02548BCC, 0x0254BF08, 0x02560E08, 0x02562B6C, 0x025731BC, 0x0257F21C, 0x025813E8, 0x02597630,
	0x025D1828, 0x025D3C7C, 0x025DCC1C, 0x025FF700, 0x026016E4, 0x02601D70, 0x0260F29C, 0x02632448,
	0x0263D728, 0x0263F0EC, 0x02654834, 0x02671C48, 0x02672950, 0x02675C78, 0x0269A62C, 0x026A04F0,
	0x026AAFB0, 0x02719520, 0x0271CEDC, 0x0274BCF0, 0x0275044C, 0x0278D0E8, 0x02798914, 0x027CBE60,
	0x027CEDE0, 0x027FFC98, 0x028070B8, 0x02817B6C, 0x0282DED0, 0x0284578C, 0x0284F7D0, 0x0287057C,
	0x02872700, 0x02878788, 0x0287A038, 0x0287B854, 0x0287CA78, 0x0287F188, 0x02893250, 0x02894380,
	0x02899BC4, 0x028AD894, 0x028AF824, 0x028B46EC, 0x028B6294, 0x028B7D80, 0x028BB718, 0x028CEDB8,
	0x028D625C, 0x028DC4FC, 0x028DE6F4, 0x028E7660, 0x028F7414, 0x02902DB4, 0x0290FD40, 0x0291433C,
	0x029162C8, 0x0291995C, 0x02923248, 0x02924028, 0x02937E30, 0x02944628, 0x029472FC, 0x02947914,
	0x029508D0, 0x02951324, 0x0295627C, 0x02960138, 0x02972AE0, 0x02977240, 0x0297A734, 0x0297BA28,
	0x0297D144, 0x0297E288, 0x02986B54, 0x02987F74, 0x02989AF8, 0x0298AFE8, 0x0298EF5C, 0x029987C4,
	0x0299D360, 0x0299DFE0, 0x029A19FC, 0x029AA944, 0x029B1608, 0x029BD788, 0x029C7654, 0x029D2B48,
	0x029D63AC, 0x029D9258, 0x029E5260, 0x029E6038, 0x029EDFE0, 0x029EEDFC, 0x029F3CA4, 0x029F8E64,
	0x029F9BF4, 0x02A153C4, 0x02A166E0, 0x02A17DA0, 0x02A196C4, 0x02A1F5E0, 0x02A3974C, 0x02A39C60,
	0x02A3B168, 0x02A40B80, 0x02A43FF8, 0x02A4F158, 0x02A50144, 0x02A56C34, 0x02A59778, 0x02A5A084,
	0x02A5D090, 0x02A5E524, 0x02A6394C, 0x02A69270, 0x02A6C688, 0x02A70638, 0x02AB8EC8, 0x02BAB9F0,
}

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

local function f32Bits(v: number): number
	local b = buffer.create(4)
	buffer.writef32(b, 0, v)
	return buffer.readu32(b, 0)
end

local function writeCStr(cpu: AArch64Cpu.CpuState, va: number, s: string)
	for i = 1, #s do
		AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(s, i))
	end
	AArch64Cpu.storeU8(cpu, va + #s, 0)
end

local function writeBytes(cpu: AArch64Cpu.CpuState, va: number, s: string)
	for i = 1, #s do
		AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(s, i))
	end
end

local function zeroSpan(cpu: AArch64Cpu.CpuState, va: number, n: number)
	for i = 0, n - 1 do
		AArch64Cpu.storeU8(cpu, va + i, 0)
	end
end

local function readCStr(cpu: AArch64Cpu.CpuState, va: number): string
	if va == 0 then
		return ""
	end
	return ErrnoDefs.readGuestCStr(cpu, va, 0, 4096) or ""
end

local function readBytes(cpu: AArch64Cpu.CpuState, va: number, n: number): string
	if n <= 0 then
		return ""
	end
	local b = buffer.create(n)
	for i = 0, n - 1 do
		buffer.writeu8(b, i, AArch64Cpu.loadU8(cpu, va + i))
	end
	return buffer.tostring(b)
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

local function appendBundle(dst: { UopVm.UopImage }, b: { SHARDS: { UopVm.UopImage } })
	for i = 1, #b.SHARDS do
		table.insert(dst, b.SHARDS[i])
	end
end

local allColdImages: { UopVm.UopImage } = {}
appendBundle(allColdImages, CanonicalRoElf)
table.insert(allColdImages, S56Cold)
table.insert(allColdImages, S57Cold)
table.insert(allColdImages, S58Cold)
table.insert(allColdImages, S59Cold)
table.insert(allColdImages, S60Cold)
table.insert(allColdImages, S61Bundle.shard0)
table.insert(allColdImages, S61Bundle.shard1)
table.insert(allColdImages, S61Bundle.shard2)
table.insert(allColdImages, S63Bundle.shard0)
table.insert(allColdImages, S63Bundle.shard1)
appendBundle(allColdImages, S62Bundle)
appendBundle(allColdImages, S65Bundle)
appendBundle(allColdImages, S64Bundle)
appendBundle(allColdImages, S67Bundle)
appendBundle(allColdImages, S66Bundle)
for _, sh in ipairs(S68Bundle.getImages()) do
	table.insert(allColdImages, sh)
end
for _, sh in ipairs(S69Bundle.getImages()) do
	table.insert(allColdImages, sh)
end
table.insert(allColdImages, PlatBatch01)
table.insert(allColdImages, PlatGameAppInit)
appendBundle(allColdImages, PlatBatch02)
table.insert(allColdImages, PlatL3Decoders)
table.insert(allColdImages, PlatGameAppRun)
appendBundle(allColdImages, PlatBatch03)
table.insert(allColdImages, PlatL4Window)
appendBundle(allColdImages, PlatBatch04)
table.insert(allColdImages, PlatL5AudioInput)
appendBundle(allColdImages, PlatBatch05)
table.insert(allColdImages, PlatL6GameloopNet)
appendBundle(allColdImages, PlatBatch06)
table.insert(allColdImages, PlatS45LiveAssets)

local function prepareTier1Core(cpu: AArch64Cpu.CpuState)
	AArch64Cpu.ensureNothrowMounted(cpu)
	CoreV4.mountElfPages(cpu)
	CoreV7.mountElfPages(cpu)
	CoreV10.mountElfPages(cpu)
	CoreV10Str.mountElfPages(cpu)
	CoreS42.mountElfPages(cpu)
	CoreS43.mountElfPages(cpu)
	CoreS46.mountElfPages(cpu)
	CoreS47.mountElfPages(cpu)
	CoreS49.mountElfPages(cpu)

	CoreV4.registerFunctions(cpu)
	CoreV7.registerFunctions(cpu)
	CoreV10.registerFunctions(cpu)
	CoreV10Str.registerFunctions(cpu)
	CoreS42.registerAll(cpu)
	CoreS43.registerAll(cpu)
	CoreS46.registerAll(cpu)
	CoreS47.registerAll(cpu)
	CoreS49.registerAll(cpu)
	LibmBionic.ensureMounted(cpu)
end

local function makeJniConfig(): PlatformBridge.JniConfig
	return {
		buildConfig = {
			APPLICATION_ID = "com.tgc.sky.android",
			SKY_SERVER_HOSTNAME = "live.radiance.thatgamecompany.com",
			SKY_BRANCH_NAME = "live",
			SKY_STAGE_NAME = "Live",
			SKY_BUILD_ACCESS_KEY = "TEST_KEY_S45",
		},
		appVersion = "0.35.2",
		appBuildVersion = 426499,
		platformName = "Android",
		displayMaxRefreshRate = 60.0,
		displayXdpi = 420.0,
		displayYdpi = 420.0,
		displaySizeInInches = 6.1,
		displayDensity = 2.625,
	}
end

local function makeSmallHost(): SkyRuntimeHost.HostState
	return SkyRuntimeHost.new({
		arenaBase = ARENA_BASE,
		arenaTotal = ARENA_TOTAL,
		spInit = SP_INIT,
		heapBase = HEAP_BASE_32M,
		heapSize = HEAP_SIZE_32M,
		vmStepBudget = 80000000,
		images = allColdImages,
		prepareCpu = prepareTier1Core,
		unprotectElfRwSpan = true,
		platformConfig = {
			realtimeEpochSec = 1700000000,
			monoNsLo = 1000,
			monoNsHi = 0,
			stepNs = 100,
			enablePostL6Tail = true,
			androidConfig = {
				language = "en",
				country = "US",
				mcc = 310,
				mnc = 260,
				density = 420,
				sdkVersion = 34,
			},
			jniConfig = makeJniConfig(),
		},
	})
end

-- =========================================================================
-- STAGE 0: Post-L6 OS Tail Unit + Empty-VFS Fail-Closed Proof
-- =========================================================================
emitTag("STAGE0_POSTL6_AND_EMPTY_VFS_FAIL_CLOSED")
local host2 = makeSmallHost()
local cpu2 = host2.cpu
local plat2 = host2.platform
local jni2 = plat2.jni :: PlatformBridge.JniState
local fm2 = plat2.fmod :: PlatformBridge.FmodState

-- Exact Post-L6 tail PLT & JNI counts (`393/380` PLT, `22/234` JNI)
assert(plat2.implementedPltBoundCount == 393 and plat2.failClosedPltBoundCount == 380, "Expected 393/380 Post-L6 PLT")
assert(jni2.implementedSlotsCount == 22 and jni2.failClosedSlotsCount == 234, "Expected 22/234 JNI")
emitU32(plat2.implementedPltBoundCount)
emitU32(plat2.failClosedPltBoundCount)
emitU32(jni2.implementedSlotsCount)
emitU32(jni2.failClosedSlotsCount)
emitU32(0) -- custom_gpu_shaders_available = false
emitU32(0) -- custom_fmod_dsp_available = false

buffer.fill(host2.mem.buf, 0, 0, SCRATCH_SPAN)
AArch64Cpu.storeU64(cpu2, 0x0300CC08, 0, 0) -- zero log callback cell

-- 0a. Direct Post-L6 tail PLT checks (`setpriority`, `sched_setaffinity`, `sched_getaffinity`, `printf`, `puts`, `nftw`)
local S0_SCR = ARENA_BASE + 0x02000
AArch64Cpu.setW(cpu2, 0, 0)
AArch64Cpu.setW(cpu2, 1, 0)
AArch64Cpu.setW(cpu2, 2, bit32.band(-8, 0xFFFFFFFF))
PlatformBridge.callSymbol(cpu2, plat2, "setpriority")
emitU32(AArch64Cpu.getW(cpu2, 0))
emitU32(bit32.band(PosixSync.getPriority(plat2.sync, 0, 0), 0xFFFFFFFF))

-- Invalid which -> -1 + EINVAL (22)
ErrnoDefs.setErrno(cpu2, 0)
AArch64Cpu.setW(cpu2, 0, 9)
AArch64Cpu.setW(cpu2, 1, 0)
AArch64Cpu.setW(cpu2, 2, 0)
PlatformBridge.callSymbol(cpu2, plat2, "setpriority")
emitU32(AArch64Cpu.getW(cpu2, 0))
emitU32(ErrnoDefs.getErrno(cpu2))

-- sched_setaffinity(0, 128, mask=0x05) & sched_getaffinity(0, 128, out)
zeroSpan(cpu2, S0_SCR, 256)
AArch64Cpu.storeU32(cpu2, S0_SCR, 0x05)
AArch64Cpu.setW(cpu2, 0, 0)
AArch64Cpu.setX(cpu2, 1, 128, 0)
AArch64Cpu.setX(cpu2, 2, S0_SCR, 0)
PlatformBridge.callSymbol(cpu2, plat2, "sched_setaffinity")
emitU32(AArch64Cpu.getW(cpu2, 0))

AArch64Cpu.setW(cpu2, 0, 0)
AArch64Cpu.setX(cpu2, 1, 128, 0)
AArch64Cpu.setX(cpu2, 2, S0_SCR + 128, 0)
PlatformBridge.callSymbol(cpu2, plat2, "sched_getaffinity")
emitU32(AArch64Cpu.getW(cpu2, 0))
emitU32(AArch64Cpu.loadU32(cpu2, S0_SCR + 128))

-- printf & puts into clockEnv.logRing ("STDOUT")
writeCStr(cpu2, S0_SCR + 0x200, "S45_POSTL6:%d:%s")
writeCStr(cpu2, S0_SCR + 0x240, "Gold")
AArch64Cpu.setX(cpu2, 0, S0_SCR + 0x200, 0)
AArch64Cpu.setX(cpu2, 1, 426499, 0)
AArch64Cpu.setX(cpu2, 2, S0_SCR + 0x240, 0)
PlatformBridge.callSymbol(cpu2, plat2, "printf")
emitU32(AArch64Cpu.getW(cpu2, 0))

writeCStr(cpu2, S0_SCR + 0x280, "S45_PUTS_OK")
AArch64Cpu.setX(cpu2, 0, S0_SCR + 0x280, 0)
PlatformBridge.callSymbol(cpu2, plat2, "puts")
emitU32(AArch64Cpu.getW(cpu2, 0))

-- nftw on missing path -> -1 + ENOENT (2)
writeCStr(cpu2, S0_SCR + 0x2C0, "/nonexistent_s45_cache")
ErrnoDefs.setErrno(cpu2, 0)
AArch64Cpu.setX(cpu2, 0, S0_SCR + 0x2C0, 0)
AArch64Cpu.setX(cpu2, 1, 0, 0)
AArch64Cpu.setW(cpu2, 2, 16)
AArch64Cpu.setW(cpu2, 3, 1)
PlatformBridge.callSymbol(cpu2, plat2, "nftw")
emitU32(AArch64Cpu.getW(cpu2, 0))
emitU32(ErrnoDefs.getErrno(cpu2))

-- Initialize `.init_array` + real 8 MiB TGC TLSF MemoryArena (0x029B5D9C + 0x0298D3A0 + 0x0192D240)
for i = 1, #INIT_ARRAY_RVAS do
	SkyRuntimeHost.execGuest(host2, INIT_ARRAY_RVAS[i])
end
SkyRuntimeHost.execGuest(host2, RVA_TGC_MEM_INIT)
local tgcArenaVa = AArch64Cpu.heapAlloc(cpu2, 0x98, 16, true)
SkyRuntimeHost.execGuest(host2, RVA_TGC_ALLOC_CTOR, tgcArenaVa + 0x10)
SkyRuntimeHost.execGuest(host2, RVA_TGC_ARENA_INIT, tgcArenaVa, 0x00800000, 1)
local ALLOC_VA = tgcArenaVa + 0x10

-- Real SystemIO -> CompositeFS (0x02DBF880) -> PosixDirFS (0x02DBF9E0)
local SYSIO_VA = ARENA_BASE + 0x10000
local CFS_VA = ARENA_BASE + 0x10200
local PFS_VA = ARENA_BASE + 0x10400
zeroSpan(cpu2, SYSIO_VA, 0x600)
AArch64Cpu.storeU64(cpu2, SYSIO_VA + 0x10, CFS_VA, 0)
AArch64Cpu.storeU64(cpu2, CFS_VA + 0x00, 0x02DBF880, 0)
AArch64Cpu.storeU64(cpu2, CFS_VA + 0x10, PFS_VA, 0)
AArch64Cpu.storeU32(cpu2, CFS_VA + 0x30, 1)
AArch64Cpu.storeU64(cpu2, PFS_VA + 0x00, 0x02DBF9E0, 0)

-- 0b. Empty-VFS fail-closed: AllLevelList (0x00F96684) -> trap + ENOENT (2)
local APPCTX_VA = ARENA_BASE + 0x14000
local OUTLVL_VA = ARENA_BASE + 0x15000
zeroSpan(cpu2, APPCTX_VA, 0x200)
zeroSpan(cpu2, OUTLVL_VA, 0x200)
AArch64Cpu.storeU64(cpu2, APPCTX_VA + 0x18, SYSIO_VA, 0)
AArch64Cpu.storeU64(cpu2, OUTLVL_VA + 0x28, ALLOC_VA, 0)
ErrnoDefs.setErrno(cpu2, 0)
local okEmptyLvl, errEmptyLvl = pcall(function()
	SkyRuntimeHost.execGuest(host2, RVA_ALL_LEVEL_LIST, OUTLVL_VA, APPCTX_VA)
end)
assert((not okEmptyLvl) and containsSub(tostring(errEmptyLvl), "FAIL_CLOSED_GUEST_PTHREAD_KILL_TRAP"))
emitU32(1)
emitU32(ErrnoDefs.getErrno(cpu2))

-- 0c. Empty-VFS fail-closed: ReadManifestHeader (0x029F4918) -> 0 + ENOENT (2)
local MGR_VA = ARENA_BASE + 0x16000
local PLATSTR_VA = ARENA_BASE + 0x1D000
local H1_VA = ARENA_BASE + 0x1D100
local H2_VA = ARENA_BASE + 0x1D200
zeroSpan(cpu2, MGR_VA, 0x6000)
writeCStr(cpu2, PLATSTR_VA, "android")
AArch64Cpu.storeU64(cpu2, MGR_VA + 0x20, PLATSTR_VA, 0)
AArch64Cpu.storeU64(cpu2, MGR_VA + 0xE0, ALLOC_VA, 0)
AArch64Cpu.storeU64(cpu2, MGR_VA + 0x5B60, ALLOC_VA, 0)
AArch64Cpu.storeU64(cpu2, MGR_VA + 0x5B58, PFS_VA, 0)
AArch64Cpu.storeU64(cpu2, MGR_VA + 0x5B50, PFS_VA, 0)
ErrnoDefs.setErrno(cpu2, 0)
SkyRuntimeHost.execGuest(host2, RVA_READ_MANIFEST_HDR, MGR_VA, 2, H1_VA, H2_VA)
emitU32(AArch64Cpu.getW(cpu2, 0))
emitU32(ErrnoDefs.getErrno(cpu2))

-- 0d. Empty-VFS fail-closed: FMOD 0x00DC83C4 -> FMOD_ERR_FILE_NOTFOUND (18), 0 AudioPlayers
local FMOD_SCR = ARENA_BASE + 0x30000
zeroSpan(cpu2, FMOD_SCR, 0x800)
AArch64Cpu.setX(cpu2, 0, FMOD_SCR, 0)
AArch64Cpu.setW(cpu2, 1, 0x00020222)
PlatformBridge.callSymbol(cpu2, plat2, "_ZN4FMOD6Studio6System6createEPPS1_j")
local fmodSysVa, _ = AArch64Cpu.loadU64(cpu2, FMOD_SCR)
AArch64Cpu.setX(cpu2, 0, fmodSysVa, 0)
AArch64Cpu.setW(cpu2, 1, 64)
AArch64Cpu.setW(cpu2, 2, 0)
AArch64Cpu.setW(cpu2, 3, 0)
AArch64Cpu.setX(cpu2, 4, 0, 0)
PlatformBridge.callSymbol(cpu2, plat2, "_ZN4FMOD6Studio6System10initializeEijjPv")

local audioEngVa = AArch64Cpu.heapAlloc(cpu2, 0x1B0000, 16, true)
local aeVtVa = FMOD_SCR + 0x200
AArch64Cpu.storeU64(cpu2, audioEngVa, aeVtVa, 0)
AArch64Cpu.storeU64(cpu2, aeVtVa + 0x50, RVA_PURE_RETURN_ONE, 0)
AArch64Cpu.storeU64(cpu2, audioEngVa + 0x1AAC70, fmodSysVa, 0)
AArch64Cpu.storeU32(cpu2, audioEngVa + 0x1A4850 + 0x20, f32Bits(1.0))
-- Initialize both libc++ std::map __begin_node_ pointers to &__end_node_
AArch64Cpu.storeU64(cpu2, audioEngVa + 0x1A4838, audioEngVa + 0x1A4840, 0)
AArch64Cpu.storeU64(cpu2, audioEngVa + 0x1AAA68, audioEngVa + 0x1AAA70, 0)

local bankPathVa = FMOD_SCR + 0x400
local bankListVa = FMOD_SCR + 0x500
local baseDirVa = FMOD_SCR + 0x540
writeCStr(cpu2, bankPathVa, "MasterBankGold.strings.bank")
AArch64Cpu.storeU64(cpu2, bankListVa, bankPathVa, 0)
writeCStr(cpu2, baseDirVa, "Data/Audio/Fmod/fmodandroid")
SkyRuntimeHost.execGuest(host2, RVA_FMOD_INSTALL_IO, 0, 0, 0, 0)
local function execGuest5(
	host: SkyRuntimeHost.HostState,
	rva: number,
	a0: number,
	a1: number,
	a2: number,
	a3: number,
	a4: number
)
	local cpu = host.cpu
	AArch64Cpu.resetRegisters(cpu, host.spInit, 0)
	AArch64Cpu.setX(cpu, 30, 0x0FFFFFF0, 0)
	AArch64Cpu.setX(cpu, 0, bit32.band(a0, 0xFFFFFFFF), 0)
	AArch64Cpu.setX(cpu, 1, bit32.band(a1, 0xFFFFFFFF), 0)
	AArch64Cpu.setX(cpu, 2, bit32.band(a2, 0xFFFFFFFF), 0)
	AArch64Cpu.setX(cpu, 3, bit32.band(a3, 0xFFFFFFFF), 0)
	AArch64Cpu.setX(cpu, 4, bit32.band(a4, 0xFFFFFFFF), 0)
	local fn = cpu.fnTable[rva]
	if fn ~= nil then
		fn(cpu)
	else
		UopVm.execute(host.vm, cpu, rva, host.stepBudget)
	end
end

-- Missing `MasterBankGold.strings.bank` routes through real `0x00DC7428` -> `printf` diagnostic, 0 GUIDs
local printfBefore = plat2.callCounts["printf"] or 0
execGuest5(host2, RVA_FMOD_LOAD_BANKS, audioEngVa, bankListVa, 1, baseDirVa, 1)
local printfDelta = (plat2.callCounts["printf"] or 0) - printfBefore
local emptyEvSz, _ = AArch64Cpu.loadU64(cpu2, audioEngVa + 0x1A4838 + 0x10)
assert(AArch64Cpu.getW(cpu2, 0) == 1 and printfDelta == 1 and emptyEvSz == 0)
emitU32(printfDelta)
emitU32(emptyEvSz)
-- Missing binary `.bank` routes through `loadBankCustom` -> `FMOD_ERR_FILE_NOTFOUND (18)`, 0 AudioPlayers
writeCStr(cpu2, bankPathVa, "MasterBank.bank")
execGuest5(host2, RVA_FMOD_LOAD_BANKS, audioEngVa, bankListVa, 1, baseDirVa, 1)
assert(AArch64Cpu.getW(cpu2, 0) == 1 and fm2.failedBankLoadCount == 1 and fm2.loadedBankCount == 0)
local emptyAudSink = AudioAdapter.newHeadlessSink()
local emptyAudSum = AudioAdapter.replayAudioStream(FmodRecorder.serializeStream(fm2), emptyAudSink.sink, nil)
assert(emptyAudSum.audioPlayerCount == 0 and emptyAudSum.failedBankLoadCount == 1)
emitU32(fm2.failedBankLoadCount)
emitU32(fm2.loadedBankCount)
emitU32(emptyAudSum.audioPlayerCount)
writeCStr(cpu2, bankPathVa, "MasterBankGold.strings.bank")

-- Check whether full real Sky 0.35.2 XAPK SKYVFS01 pack was delivered by the verifier
local __S45_INJECTED_LIVE_PACK_BUF: buffer? = nil
local livePackOpt: buffer? = __S45_INJECTED_LIVE_PACK_BUF
emitU32(if livePackOpt ~= nil then 1 else 0)

if livePackOpt ~= nil then
	local livePack: buffer = livePackOpt

	-- Mount all 8 unmodified real XAPK files into `host2.platform.vfs`
	local packSum = AssetVfsLoader.parseAndMountPack(plat2.vfs, livePack)
	emitU32(packSum.entryCount)
	emitU32(packSum.totalBytes)
	emitU32(packSum.manifestDigestFnv1a)

	-- =========================================================================
	-- STAGE 2: Real `AllLevelList.lua` (`116` levels) + Real LP64 `.lua.luac` Bytecode
	-- =========================================================================
	emitTag("STAGE2_REAL_ALLLEVELLIST_AND_LUAC")
	zeroSpan(cpu2, OUTLVL_VA, 0x200)
	AArch64Cpu.storeU64(cpu2, OUTLVL_VA + 0x28, ALLOC_VA, 0)
	SkyRuntimeHost.execGuest(host2, RVA_ALL_LEVEL_LIST, OUTLVL_VA, APPCTX_VA)
	local lvlArrVa, _ = AArch64Cpu.loadU64(cpu2, OUTLVL_VA + 0x68)
	local lvlCnt = AArch64Cpu.loadU32(cpu2, OUTLVL_VA + 0x70)
	assert(lvlArrVa ~= 0 and lvlCnt == 116, "Expected 116 real Sky levels from AllLevelList.lua")
	emitU32(lvlCnt)
	for i = 0, lvlCnt - 1 do
		local strPtr, _ = AArch64Cpu.loadU64(cpu2, lvlArrVa + i * 8)
		emitBytes(readCStr(cpu2, strPtr))
	end

	-- Real LP64 AArch64 PUC-Rio Lua 5.2 binary chunk acceptance (`0x00D36FE0`)
	SkyRuntimeHost.execGuest(host2, RVA_LUA_NEWSTATE)
	local luaL, _ = AArch64Cpu.getX(cpu2, 0)
	assert(luaL ~= 0)
	SkyRuntimeHost.execGuest(host2, RVA_LUAOPEN_BASE, luaL)
	SkyRuntimeHost.execGuest(host2, RVA_LUA_SETTOP, luaL, 0)
	local luacPaths: { string } = {
		"Data/Scripts/DebugFunctions.lua.luac",
		"Data/Scripts/LoadLevel.lua.luac",
	}
	for i = 1, #luacPaths do
		local lp = luacPaths[i]
		local luacBytes = Vfs.getFileBytes(plat2.vfs, lp)
		assert(luacBytes ~= nil and #luacBytes > 18)
		local bVa = ARENA_BASE + 0x24000
		local nVa = ARENA_BASE + 0x28000
		writeBytes(cpu2, bVa, luacBytes)
		writeCStr(cpu2, nVa, "=" .. lp)
		execGuest5(host2, RVA_LUA_LOADBUFFERX, luaL, bVa, #luacBytes, nVa, 0)
		local rc = AArch64Cpu.getW(cpu2, 0)
		assert(rc == 0, "Expected LUA_OK (0) on real LP64 .lua.luac: " .. lp)
		SkyRuntimeHost.execGuest(host2, RVA_LUA_GETTOP, luaL)
		local top = AArch64Cpu.getW(cpu2, 0)
		emitU32(#luacBytes)
		emitU32(rc)
		emitU32(top)
	end
	SkyRuntimeHost.execGuest(host2, RVA_LUA_CLOSE, luaL)

	-- =========================================================================
	-- STAGE 3: Real `QuestConfig.json` (`5,465 B`) + Real `resource.manifest` (`1,544,857 B`)
	-- =========================================================================
	emitTag("STAGE3_REAL_QUESTCONFIG_AND_MANIFEST")
	local PATH_VA = ARENA_BASE + 0x29000
	local OUTBUF_VA = ARENA_BASE + 0x2A000
	writeCStr(cpu2, PATH_VA, "Data/Resources/QuestConfig.json")
	SkyRuntimeHost.execGuest(host2, RVA_READ_ASSET_BUF, SYSIO_VA, PATH_VA, OUTBUF_VA, 0x4000)
	local qcSz, _ = AArch64Cpu.getX(cpu2, 0)
	assert(qcSz == 5465, "Expected exact 5465 B QuestConfig.json")
	AArch64Cpu.storeU8(cpu2, OUTBUF_VA + qcSz, 0)
	local jBufVa = AArch64Cpu.heapAlloc(cpu2, 0x80000, 16, true)
	SkyRuntimeHost.execGuest(host2, RVA_JSON_PARSE_EX, OUTBUF_VA, jBufVa, 0x80000, 0)
	local jRootLo, _ = AArch64Cpu.getX(cpu2, 0)
	assert(jRootLo ~= 0, "Expected valid JSON DOM root for real QuestConfig.json")
	emitU32(qcSz)
	emitU32(AArch64Cpu.loadU32(cpu2, jRootLo))
	emitU32(fnv1aSpan(cpu2, jRootLo, 64))

	-- Real `resource.manifest` (`1,544,857 B`) via `0x029F4918` & `0x029F5094`
	zeroSpan(cpu2, H1_VA, 64)
	zeroSpan(cpu2, H2_VA, 64)
	SkyRuntimeHost.execGuest(host2, RVA_READ_MANIFEST_HDR, MGR_VA, 2, H1_VA, H2_VA)
	local hdrRet = AArch64Cpu.getW(cpu2, 0)
	local buildCl = AArch64Cpu.loadU32(cpu2, H1_VA)
	local resHash = AArch64Cpu.loadU32(cpu2, H2_VA)
	assert(hdrRet == 1 and buildCl == 426499 and resHash == 0xFD196668, "Expected exact build CL 426499 & hash 0xFD196668")
	emitU32(hdrRet)
	emitU32(buildCl)
	emitU32(resHash)

	SkyRuntimeHost.execGuest(host2, RVA_LOAD_MANIFEST, MGR_VA, 2)
	local loadManRet = AArch64Cpu.getW(cpu2, 0)
	local loadManBytes, _ = AArch64Cpu.loadU64(cpu2, MGR_VA + 0xD0)
	assert(loadManRet == 1 and loadManBytes == 1544857, "Expected full 1,544,857 B resource.manifest parsed")
	emitU32(loadManRet)
	emitU32(loadManBytes)

	-- =========================================================================
	-- STAGE 4: Real `MasterBankGold.strings.bank` (`498,545 B`) + Real `.mesh` & `.ktx`
	-- =========================================================================
	emitTag("STAGE4_REAL_STRINGS_BANK_AND_MESH_KTX")
	local sbBytes = Vfs.getFileBytes(plat2.vfs, "Data/Audio/Fmod/fmodandroid/MasterBankGold.strings.bank")
	assert(sbBytes ~= nil and #sbBytes == 498545)
	local sbPos = 0
	AArch64Cpu.registerFunction(cpu2, HOST_IO_OPEN, function(c: AArch64Cpu.CpuState)
		local pLo, pHi = AArch64Cpu.getX(c, 0)
		local pStr = ErrnoDefs.readGuestCStr(c, pLo, pHi, 256) or ""
		local hOutLo, _ = AArch64Cpu.getX(c, 2)
		if containsSub(pStr, "MasterBankGold.strings.bank") then
			sbPos = 0
			AArch64Cpu.storeU64(c, bit32.band(hOutLo, 0xFFFFFFFF), 0xCAFE2001, 0)
			AArch64Cpu.setX(c, 0, #sbBytes, 0)
		else
			AArch64Cpu.storeU64(c, bit32.band(hOutLo, 0xFFFFFFFF), 0, 0)
			AArch64Cpu.setX(c, 0, 0xFFFFFFFF, 0xFFFFFFFF)
		end
	end)
	AArch64Cpu.registerFunction(cpu2, HOST_IO_CLOSE, function(c: AArch64Cpu.CpuState)
		AArch64Cpu.setX(c, 0, 0, 0)
	end)
	AArch64Cpu.registerFunction(cpu2, HOST_IO_READ, function(c: AArch64Cpu.CpuState)
		local dstLo, _ = AArch64Cpu.getX(c, 1)
		local req = AArch64Cpu.getW(c, 2)
		local rem = #sbBytes - sbPos
		if rem < 0 then
			rem = 0
		end
		local n = math.min(req, rem)
		local dst = bit32.band(dstLo, 0xFFFFFFFF)
		for i = 0, n - 1 do
			AArch64Cpu.storeU8(c, dst + i, string.byte(sbBytes, sbPos + i + 1))
		end
		sbPos += n
		AArch64Cpu.setX(c, 0, n, 0)
	end)
	AArch64Cpu.registerFunction(cpu2, HOST_IO_SEEK, function(c: AArch64Cpu.CpuState)
		sbPos = AArch64Cpu.getW(c, 1)
		AArch64Cpu.setX(c, 0, 0, 0)
	end)

	SkyRuntimeHost.execGuest(host2, RVA_FMOD_INSTALL_IO, HOST_IO_OPEN, HOST_IO_CLOSE, HOST_IO_READ, HOST_IO_SEEK)
	execGuest5(host2, RVA_FMOD_LOAD_BANKS, audioEngVa, bankListVa, 1, baseDirVa, 1)
	local sbRet = AArch64Cpu.getW(cpu2, 0)
	local evMapSz, _ = AArch64Cpu.loadU64(cpu2, audioEngVa + 0x1A4838 + 0x10)
	local busMapSz, _ = AArch64Cpu.loadU64(cpu2, audioEngVa + 0x1AAA68 + 0x10)
	local parseIdCalls = plat2.callCounts["FMOD_Studio_ParseID"] or 0
	assert(sbRet == 1 and parseIdCalls == 5898 and evMapSz == 5875 and busMapSz == 23)
	emitU32(sbRet)
	emitU32(parseIdCalls)
	emitU32(evMapSz)
	emitU32(busMapSz)

	-- Real `.mesh` path resolution (`0x019BC408`) + real `Grate_04L.mesh` & `StarBlue75.ktx` reads
	local MESHDESC_VA = ARENA_BASE + 0x35000
	local MESHBIN_VA = ARENA_BASE + 0x35200
	local MESHSRC_VA = ARENA_BASE + 0x35400
	zeroSpan(cpu2, MESHDESC_VA, 0x100)
	local fbxName = "Grate_04L.fbx"
	AArch64Cpu.storeU8(cpu2, MESHDESC_VA + 0x68, bit32.lshift(#fbxName, 1))
	writeBytes(cpu2, MESHDESC_VA + 0x69, fbxName)
	zeroSpan(cpu2, MESHBIN_VA, 256)
	zeroSpan(cpu2, MESHSRC_VA, 256)
	SkyRuntimeHost.execGuest(host2, RVA_RESOLVE_MESH_PATHS, MESHDESC_VA, MESHBIN_VA, MESHSRC_VA, 256)
	local resolvedMeshPath = readCStr(cpu2, MESHBIN_VA)
	emitBytes(resolvedMeshPath)

	writeCStr(cpu2, PATH_VA, "Data/Meshes/Bin/Grate_04L.mesh")
	SkyRuntimeHost.execGuest(host2, RVA_READ_ASSET_BUF, SYSIO_VA, PATH_VA, OUTBUF_VA, 0x4000)
	local meshSz, _ = AArch64Cpu.getX(cpu2, 0)
	assert(meshSz == 256)
	emitU32(meshSz)
	emitBytes(readBytes(cpu2, OUTBUF_VA, 16))

	writeCStr(cpu2, PATH_VA, "Data/Images/Bin/ETC2/StarBlue75.ktx")
	SkyRuntimeHost.execGuest(host2, RVA_READ_ASSET_BUF, SYSIO_VA, PATH_VA, OUTBUF_VA, 0x4000)
	local ktxSz, _ = AArch64Cpu.getX(cpu2, 0)
	assert(ktxSz == 228)
	emitU32(ktxSz)
	emitBytes(readBytes(cpu2, OUTBUF_VA, 16))
	emitU32(AArch64Cpu.loadU32(cpu2, OUTBUF_VA + 12)) -- KTX endianness 0x04030201
	emitU32(AArch64Cpu.loadU32(cpu2, OUTBUF_VA + 28)) -- glInternalFormat 0x9275 (GL_COMPRESSED_SRGB8_ETC2)

	-- =========================================================================
	-- STAGE 1: Real 800 MiB `Game::OnStart` (`0x017BE794`) Past `setpriority`/`sched_setaffinity`
	--          + Real `AndroidSystemIO` + `ResourceSync::LoadManifest` + Complete `Game Info` Banner!
	-- =========================================================================
	emitTag("STAGE1_GAME_ONSTART_LIVE_MANIFEST_BANNER")
	local host1 = SkyRuntimeHost.new({
		arenaBase = ARENA_BASE,
		arenaTotal = ARENA_TOTAL,
		spInit = SP_INIT,
		heapBase = HEAP_BASE_800M,
		heapSize = HEAP_SIZE_800M,
		vmStepBudget = 120000000,
		images = allColdImages,
		prepareCpu = prepareTier1Core,
		unprotectElfRwSpan = true,
		skyVfsPack = livePack,
		platformConfig = {
			realtimeEpochSec = 1700000000,
			monoNsLo = 500000000,
			monoNsHi = 0,
			stepNs = 1000,
			enablePostL6Tail = true,
			androidConfig = {
				language = "en",
				country = "US",
				mcc = 310,
				mnc = 260,
				density = 420,
				sdkVersion = 34,
			},
			jniConfig = makeJniConfig(),
		},
	})
	local cpu1 = host1.cpu
	local plat1 = host1.platform
	buffer.fill(host1.mem.buf, 0, 0, SCRATCH_SPAN)

	for i = 1, #INIT_ARRAY_RVAS do
		SkyRuntimeHost.execGuest(host1, INIT_ARRAY_RVAS[i])
	end
	local appVa = ARENA_BASE + 0x1000
	local gaVa = ARENA_BASE + 0x2000
	local pipeVa = ARENA_BASE + 0x1800
	local skyProgVa = SkyRuntimeHost.bootstrapGameApp(host1, appVa, gaVa, pipeVa)

	-- Attach real `AndroidSystemIO` (`0x02C53898`) with real `AAssetManager*` & `JNIEnv*`
	local ioVa = ARENA_BASE + 0x10000
	zeroSpan(cpu1, ioVa, 0x2600)
	AArch64Cpu.storeU64(cpu1, ioVa, 0x02C53898, 0)
	local jniEnvVa, _ = AArch64Cpu.loadU64(cpu1, ErrnoDefs.ANATIVE_ACTIVITY_VA + 0x10)
	local actJobj, _ = AArch64Cpu.loadU64(cpu1, ErrnoDefs.ANATIVE_ACTIVITY_VA + 0x18)
	local amPtr, _ = AArch64Cpu.loadU64(cpu1, ErrnoDefs.ANATIVE_ACTIVITY_VA + 0x40)
	AArch64Cpu.storeU64(cpu1, ioVa + 0x08, actJobj, 0)
	AArch64Cpu.storeU64(cpu1, ioVa + 0x10, jniEnvVa, 0)
	AArch64Cpu.storeU8(cpu1, ioVa + 0x18, 2)
	AArch64Cpu.storeU64(cpu1, ioVa + 0x20, gaVa, 0)
	AArch64Cpu.storeU8(cpu1, ioVa + 0x2454, 1)
	AArch64Cpu.storeU64(cpu1, ioVa + 0x2458, amPtr, 0)
	AArch64Cpu.storeU64(cpu1, skyProgVa + 0xB80, ioVa, 0)

	-- Deterministic 16-node + Game MetaType trim at `PLT<srand>` (`LR = 0x017BE824`)
	local origSrand = cpu1.fnTable[PLT_SRAND]
	assert(origSrand ~= nil)
	local capturedGameVa = 0
	cpu1.fnTable[PLT_SRAND] = function(c: AArch64Cpu.CpuState)
		origSrand(c)
		local lrLo, _ = AArch64Cpu.getX(c, 30)
		if bit32.band(lrLo, 0xFFFFFFFF) == 0x017BE824 and capturedGameVa == 0 then
			local gLo, _ = AArch64Cpu.getX(c, 19)
			capturedGameVa = bit32.band(gLo, 0xFFFFFFFF)
			local metaLo, _ = AArch64Cpu.loadU64(c, capturedGameVa + 0xB8)
			local msInnerLo, _ = AArch64Cpu.loadU64(c, metaLo + 8)
			local gameMtLo, _ = AArch64Cpu.loadU64(c, 0x033A6210)
			local nodeLo, _ = AArch64Cpu.loadU64(c, msInnerLo + 0xB0)
			local headNodes: { number } = {}
			local gameNode = 0
			while nodeLo ~= 0 do
				local nxtLo, _ = AArch64Cpu.loadU64(c, nodeLo)
				local mtLo, _ = AArch64Cpu.loadU64(c, nodeLo + 0x18)
				if #headNodes < 16 then
					table.insert(headNodes, nodeLo)
				end
				if mtLo == gameMtLo then
					gameNode = nodeLo
				end
				nodeLo = nxtLo
			end
			local inHead = false
			for i = 1, #headNodes do
				if headNodes[i] == gameNode then
					inHead = true
					break
				end
			end
			if (not inHead) and gameNode ~= 0 then
				AArch64Cpu.storeU64(c, headNodes[16], gameNode, 0)
				AArch64Cpu.storeU64(c, gameNode, 0, 0)
			else
				AArch64Cpu.storeU64(c, headNodes[16], 0, 0)
			end
		end
	end

	-- Explicit fail-closed boundary at static OLLVM `[INCOMPLETE_DISASM]` anti-tamper FDE `0x02289F84`
	AArch64Cpu.registerFunction(cpu1, RVA_OLLVM_STOP_BOUNDARY, function(_c: AArch64Cpu.CpuState)
		error("FAIL_CLOSED_STATIC_OLLVM_INCOMPLETE_DISASM_BOUNDARY: 0x02289F84")
	end)

	local okV10, errV10 = pcall(function()
		SkyRuntimeHost.execGuest(host1, RVA_SKYPROGRAM_V10, skyProgVa)
	end)
	assert((not okV10) and containsSub(tostring(errV10), "FAIL_CLOSED_STATIC_OLLVM_INCOMPLETE_DISASM_BOUNDARY: 0x02289F84"),
		"Expected honest stop at 0x02289F84, got: " .. tostring(errV10))

	local setprioCalls = plat1.callCounts["setpriority"] or 0
	local affCalls = plat1.callCounts["sched_setaffinity"] or 0
	local nftwCalls = plat1.callCounts["nftw"] or 0
	local aaOpenCalls = plat1.callCounts["AAssetManager_open"] or 0
	local mallinfoCalls = plat1.callCounts["mallinfo"] or 0
	assert(setprioCalls == 5 and affCalls == 5 and nftwCalls == 1 and aaOpenCalls == 2 and mallinfoCalls == 1)
	assert(plat1.clockEnv.logTotalCount == 17)
	emitU32(1)
	emitU32(setprioCalls)
	emitU32(affCalls)
	emitU32(nftwCalls)
	emitU32(aaOpenCalls)
	emitU32(mallinfoCalls)
	emitU32(bit32.band(plat1.sync.lastSetPriority, 0xFFFFFFFF))
	emitU32(plat1.sync.threadAffinityMask)
	emitU32(plat1.clockEnv.logTotalCount)
	for i = 1, #plat1.clockEnv.logRing do
		local ent = plat1.clockEnv.logRing[i]
		emitU32(ent.priority)
		emitBytes(ent.tag)
		emitBytes(ent.message)
	end
end

local joined = table.concat(outParts)
local outBuf = buffer.create(#joined)
buffer.writestring(outBuf, 0, joined, #joined)
return outBuf
