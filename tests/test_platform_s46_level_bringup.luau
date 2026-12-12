--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s46_level_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 46 Phase 3 (`G-4`): Real-Binary `Game::OnStart` (`0x017BE794`) Past OLLVM `0x02289F84`
	Through `[4/] Initialized` + `Data/Resources/Boot.lua` & Real `CandleSpace`/`Dawn` Level
	Payload + `EditableMesh`/`EditableImage` Materialization Bring-Up (`9/9` Live Backends):
	  - Stage 0 (Standalone CI + Live): Opt-in `enablePostL6Tail = true` (`393/380` `.plt`, `22/234` JNI),
	    empty-VFS fail-closed proof (`AAssetManager_open("Data/Resources/Boot.lua") == NULL`, `ENOENT = 2`),
	    and `SkyRuntimeHost` zero-dummy-geometry / zero-AudioPlayer / zero-outbound-net invariants.
	  - Stage 1 (Live Pack, 800 MiB Heap): Advances `SkyProgram` vtable `+0x10` (`0x00CE2AB0` ->
	    `Game::OnStart` `0x017BE794`) cleanly PAST OLLVM `0x02289F84` (`0x02289F64+0x20`, dead-island
	    `0xA2F2FFF1` lowered to fail-closed `OP_TRAP`) through all `45` newly compiled disjoint functions,
	    emitting `LOG[17]: [4/] Initialized` (`18` real startup logs), opening `Data/Resources/Boot.lua`
	    (`997 B`) via `AAssetManager_open`, and stopping cleanly & fail-closed at the real next boundary
	    `FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED: sym=_longjmp lib=libc.so plt=0x02C4B4B0 lr=0x00D3B0B0`.
	  - Stage 2 (Live Pack, 32 MiB Heap): Real unmodified `CandleSpace` & `Dawn` level payloads:
	      * Native ARM64 Lua 5.2 (`luaL_loadbufferx` `0x00D36FE0` -> `LUA_OK = 0`) on `Boot.lua` (`997 B`),
	        `LevelSelect.lua.luac` (`17,759 B`), `CandleSpace/Resources.lua` (`85,817 B`), and
	        `Dawn/Resources.lua` (`87,464 B`).
	      * `TGCL` v1 header inspection (`CandleSpace` `1,234,023 B` & `Dawn` `2,104,067 B` `Objects.level.bin`)
	        and `LVL0` chunk directory inspection (`CandleSpace` `3,857,224 B` & `Dawn` `10,393,039 B`
	        `BstBaked.meshes`: `GEO0`/`LOD0`/`METR`).
	      * `SkyRuntimeHost` -> `RobloxRenderAdapter` materialization of `4` real unmodified `CandleSpace`/`Dawn`
	        `.mesh` v32 files (`EditableMesh`) & `5` real unmodified `.ktx` ETC2/EAC textures (`EditableImage`).

	Permanent Scenario B Lock:
	  - Zero placeholder assets, zero dummy meshes, zero constant-color fallback RGBA buffers, zero
	    multi-MB binaries committed to Git (`bin/sky_assets/` == 0 files).
	  - Real unmodified XAPK payloads are injected dynamically via temporary git-ignored driver by
	    `tools/verify_platform_s46_level_bringup.py`; standalone CI runs Stage 0 cleanly without XAPK.
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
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

-- All 14 prior segregated platform bundles + Session 46 OLLVM & level bring-up bundle (45 functions)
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
local PlatBatch07 = require("../src/platform/unlocked_s45_1p_sky_closure/bundle")
local PlatS46OllvmLevel = require("../src/platform/unlocked_s46_ollvm_and_level/uop_image")

local PlatformBridge = require("../src/platform/platform_bridge")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local RobloxRenderAdapter = require("../src/platform/roblox_render_adapter")
local MeshDecoder = require("../src/platform/mesh_decoder")
local ErrnoDefs = PlatformBridge.ErrnoDefs

local ARENA_BASE = 0x60000000
local ARENA_TOTAL = 0x00400000
local SCRATCH_SPAN = 0x00080000
local SP_INIT = 0x603F8000
local HEAP_BASE_32M = 0x68000000
local HEAP_SIZE_32M = 0x02000000
local HEAP_BASE_800M = 0x80000000
local HEAP_SIZE_800M = 0x32000000

local RVA_SKYPROGRAM_V10 = 0x00CE2AB0
local RVA_LUA_NEWSTATE = 0x00D37A80
local RVA_LUAOPEN_BASE = 0x00D3F4C4
local RVA_LUA_SETTOP = 0x00D32CF4
local RVA_LUA_GETTOP = 0x00D32248
local RVA_LUA_LOADBUFFERX = 0x00D36FE0
local RVA_LUA_CLOSE = 0x00D4FC3C
local PLT_SRAND = 0x02C4B630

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
local function emitU32(v: number)
	local b = buffer.create(4)
	buffer.writeu32(b, 0, bit32.band(v, 0xFFFFFFFF))
	table.insert(outParts, buffer.tostring(b))
end
local function emitBytes(s: string)
	emitU32(#s)
	if #s > 0 then
		table.insert(outParts, s)
	end
end
local function emitTag(tag: string)
	emitBytes(tag)
end

local function writeCStr(cpu: AArch64Cpu.CpuState, va: number, s: string)
	for i = 1, #s do
		AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(s, i))
	end
	AArch64Cpu.storeU8(cpu, va + #s, 0)
end

local function writeBufToGuest(cpu: AArch64Cpu.CpuState, va: number, data: buffer)
	local n = buffer.len(data)
	local i = 0
	while i + 4 <= n do
		AArch64Cpu.storeU32(cpu, va + i, buffer.readu32(data, i))
		i += 4
	end
	while i < n do
		AArch64Cpu.storeU8(cpu, va + i, buffer.readu8(data, i))
		i += 1
	end
end

local function zeroSpan(cpu: AArch64Cpu.CpuState, va: number, n: number)
	for i = 0, n - 4, 4 do
		AArch64Cpu.storeU32(cpu, va + i, 0)
	end
	local rem = n % 4
	for i = n - rem, n - 1 do
		AArch64Cpu.storeU8(cpu, va + i, 0)
	end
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
appendBundle(allColdImages, PlatBatch07)
table.insert(allColdImages, PlatS46OllvmLevel)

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

-- =========================================================================
-- STAGE 0: Standalone Empty-VFS Fail-Closed Proof (Zero Assets / Zero Dummy)
-- =========================================================================
emitTag("STAGE0_S46_EMPTY_VFS_FAIL_CLOSED")
local hs0 = RobloxRenderAdapter.newHeadlessSink()
local host0 = SkyRuntimeHost.new({
	arenaBase = ARENA_BASE,
	arenaTotal = ARENA_TOTAL,
	spInit = SP_INIT,
	heapBase = HEAP_BASE_32M,
	heapSize = HEAP_SIZE_32M,
	vmStepBudget = 80000000,
	images = allColdImages,
	prepareCpu = prepareTier1Core,
	unprotectElfRwSpan = true,
	renderSink = hs0.sink,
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
local cpu0 = host0.cpu
local plat0 = host0.platform
local jni0 = plat0.jni :: PlatformBridge.JniState
assert(plat0.implementedPltBoundCount == 393 and plat0.failClosedPltBoundCount == 380)
assert(jni0.implementedSlotsCount == 22 and jni0.failClosedSlotsCount == 234)
emitU32(plat0.implementedPltBoundCount)
emitU32(plat0.failClosedPltBoundCount)
emitU32(jni0.implementedSlotsCount)
emitU32(jni0.failClosedSlotsCount)
emitU32(if host0.customGpuShadersAvailable then 1 else 0)
emitU32(if host0.customFmodDspAvailable then 1 else 0)

-- Empty VFS AAssetManager_open("Data/Resources/Boot.lua") -> NULL (0) & POSIX open -> -1 + ENOENT (2)
buffer.fill(host0.mem.buf, 0, 0, SCRATCH_SPAN)
local S0_PATH = ARENA_BASE + 0x1000
writeCStr(cpu0, S0_PATH, "Data/Resources/Boot.lua")
ErrnoDefs.setErrno(cpu0, 0)
local amPtr0, _ = AArch64Cpu.loadU64(cpu0, ErrnoDefs.ANATIVE_ACTIVITY_VA + 0x40)
AArch64Cpu.setX(cpu0, 0, amPtr0, 0)
AArch64Cpu.setX(cpu0, 1, S0_PATH, 0)
AArch64Cpu.setW(cpu0, 2, 2)
PlatformBridge.callSymbol(cpu0, plat0, "AAssetManager_open")
local aaRet0, _ = AArch64Cpu.getX(cpu0, 0)
assert(aaRet0 == 0)
AArch64Cpu.setX(cpu0, 0, S0_PATH, 0)
AArch64Cpu.setW(cpu0, 1, 0)
PlatformBridge.callSymbol(cpu0, plat0, "open")
local openRet0 = AArch64Cpu.getW(cpu0, 0)
assert(openRet0 == 0xFFFFFFFF and ErrnoDefs.getErrno(cpu0) == 2)
emitU32(aaRet0)
emitU32(openRet0)
emitU32(ErrnoDefs.getErrno(cpu0))

-- Empty streams -> 0 meshes, 0 images, 0 AudioPlayers, 0 outbound net calls
local flush0 = SkyRuntimeHost.flushAllStreams(host0)
assert(flush0.meshesCreated == 0 and flush0.imagesCreated == 0 and flush0.audioPlayersCreated == 0)
assert(flush0.netHttpEmitted == 0 and flush0.netRemoteEmitted == 0)
emitU32(flush0.meshesCreated)
emitU32(flush0.imagesCreated)
emitU32(flush0.audioPlayersCreated)

-- Dynamic live-pack injection sentinel (replaced ONLY inside transient git-ignored driver)
local __S46_LEVEL_LIVE_PACK_BUF: buffer? = nil
local livePackOpt: buffer? = __S46_LEVEL_LIVE_PACK_BUF
emitU32(if livePackOpt ~= nil then 1 else 0)

if livePackOpt ~= nil then
	local livePack: buffer = livePackOpt

	-- =========================================================================
	-- STAGE 1: Real 800 MiB `Game::OnStart` (`0x017BE794`) Past OLLVM `0x02289F84`
	--          -> `[4/] Initialized` (`18` logs) -> `Data/Resources/Boot.lua` -> `_longjmp`
	-- =========================================================================
	emitTag("STAGE1_GAME_ONSTART_PAST_0x02289F84_TO_BOOT_LUA")
	local host1 = SkyRuntimeHost.new({
		arenaBase = ARENA_BASE,
		arenaTotal = ARENA_TOTAL,
		spInit = SP_INIT,
		heapBase = HEAP_BASE_800M,
		heapSize = HEAP_SIZE_800M,
		vmStepBudget = 250000000,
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

	-- NO artificial breakpoint at 0x02289F84! Executes real compiled OLLVM code cleanly through
	-- `[4/] Initialized` and `AAssetManager_open("Data/Resources/Boot.lua")` to real `PLT<_longjmp>`!
	local okV10: boolean, errV10: any = (pcall :: any)(function()
		SkyRuntimeHost.execGuest(host1, RVA_SKYPROGRAM_V10, skyProgVa)
	end)
	local errStr = tostring(errV10)
	assert(
		(not okV10)
			and containsSub(errStr, "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED")
			and containsSub(errStr, "_longjmp")
			and containsSub(errStr, "0x02C4B4B0"),
		"Expected honest stop at PLT<_longjmp> (0x02C4B4B0), got: " .. errStr
	)

	local setprioCalls = plat1.callCounts["setpriority"] or 0
	local affCalls = plat1.callCounts["sched_setaffinity"] or 0
	local nftwCalls = plat1.callCounts["nftw"] or 0
	local aaOpenCalls = plat1.callCounts["AAssetManager_open"] or 0
	local mallinfoCalls = plat1.callCounts["mallinfo"] or 0
	assert(setprioCalls == 5 and affCalls == 5 and nftwCalls == 1 and aaOpenCalls == 3 and mallinfoCalls == 1)
	assert(plat1.clockEnv.logTotalCount == 18, "Expected 18 startup logs including [4/] Initialized")
	assert(plat1.clockEnv.logRing[18].message == "Initialized")

	emitU32(1) -- stopped cleanly at PLT<_longjmp> (0x02C4B4B0)
	emitU32(setprioCalls)
	emitU32(affCalls)
	emitU32(nftwCalls)
	emitU32(aaOpenCalls)
	emitU32(mallinfoCalls)
	emitU32(plat1.clockEnv.logTotalCount)
	for i = 1, #plat1.clockEnv.logRing do
		local ent = plat1.clockEnv.logRing[i]
		emitU32(ent.priority)
		emitBytes(ent.tag)
		emitBytes(ent.message)
	end

	-- =========================================================================
	-- STAGE 2: Real `CandleSpace` & `Dawn` Level Payloads + `SkyRuntimeHost`
	--          `EditableMesh` & `EditableImage` Materialization
	-- =========================================================================
	emitTag("STAGE2_CANDLESPACE_DAWN_LEVEL_AND_RENDER_MATERIALIZATION")
	local hs2 = RobloxRenderAdapter.newHeadlessSink()
	local host2 = SkyRuntimeHost.new({
		arenaBase = ARENA_BASE,
		arenaTotal = ARENA_TOTAL,
		spInit = SP_INIT,
		heapBase = HEAP_BASE_32M,
		heapSize = HEAP_SIZE_32M,
		vmStepBudget = 120000000,
		images = allColdImages,
		prepareCpu = prepareTier1Core,
		unprotectElfRwSpan = true,
		renderSink = hs2.sink,
		platformConfig = {
			realtimeEpochSec = 1700000000,
			monoNsLo = 2000,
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
	local sum2 = SkyRuntimeHost.mountAssetPack(host2, livePack)
	emitU32(sum2.entryCount)
	emitU32(sum2.totalBytes)
	emitU32(sum2.manifestDigestFnv1a)

	local cpu2 = host2.cpu
	local vfs2 = host2.platform.vfs
	buffer.fill(host2.mem.buf, 0, 0, SCRATCH_SPAN)

	-- 2a. Native ARM64 Lua 5.2 (`luaL_loadbufferx` 0x00D36FE0 -> LUA_OK=0) on Boot.lua, LevelSelect.lua.luac,
	--     CandleSpace/Resources.lua (85,817 B), and Dawn/Resources.lua (87,464 B)
	SkyRuntimeHost.execGuest(host2, RVA_LUA_NEWSTATE)
	local luaL, _ = AArch64Cpu.getX(cpu2, 0)
	assert(luaL ~= 0)
	SkyRuntimeHost.execGuest(host2, RVA_LUAOPEN_BASE, luaL)
	SkyRuntimeHost.execGuest(host2, RVA_LUA_SETTOP, luaL, 0)

	local luaPaths: { string } = {
		"Data/Resources/Boot.lua",
		"Data/Scripts/LevelSelect.lua.luac",
		"Data/Levels/CandleSpace/Resources.lua",
		"Data/Levels/Dawn/Resources.lua",
	}
	for i = 1, #luaPaths do
		local lp = luaPaths[i]
		local rec = vfs2.files[lp]
		assert(rec ~= nil, "Missing real Lua asset: " .. lp)
		local sz = rec.size
		local bufVa = AArch64Cpu.heapAlloc(cpu2, sz + 16, 16, false)
		local cname = "@" .. lp
		local nameVa = AArch64Cpu.heapAlloc(cpu2, #cname + 16, 16, false)
		writeBufToGuest(cpu2, bufVa, rec.data)
		writeCStr(cpu2, nameVa, cname)
		SkyRuntimeHost.execGuest(host2, RVA_LUA_LOADBUFFERX, luaL, bufVa, sz, nameVa)
		local rc = AArch64Cpu.getW(cpu2, 0)
		SkyRuntimeHost.execGuest(host2, RVA_LUA_GETTOP, luaL)
		local top = AArch64Cpu.getW(cpu2, 0)
		assert(rc == 0 and top == 1, "luaL_loadbufferx failed on " .. lp)
		SkyRuntimeHost.execGuest(host2, RVA_LUA_SETTOP, luaL, 0)
		emitBytes(lp)
		emitU32(sz)
		emitU32(rc)
		emitU32(top)
	end
	SkyRuntimeHost.execGuest(host2, RVA_LUA_CLOSE, luaL)

	-- 2b. Real `TGCL` v1 `Objects.level.bin` headers + `LVL0` `BstBaked.meshes` chunk directories
	local tgclList: { { path: string, fullBytes: number } } = {
		{ path = "Data/Levels/CandleSpace/Objects.level.bin.hdr", fullBytes = 1234023 },
		{ path = "Data/Levels/Dawn/Objects.level.bin.hdr", fullBytes = 2104067 },
	}
	for i = 1, #tgclList do
		local item = tgclList[i]
		local rec = vfs2.files[item.path]
		assert(rec ~= nil)
		local th = MeshDecoder.inspectTgclHeader(rec.data, item.fullBytes)
		assert(th.version == 1)
		emitU32(th.version)
		emitU32(th.u32Field1)
		emitU32(th.u32Field2)
		emitU32(th.u32Field3)
		emitU32(th.u32Field4)
	end

	local lvl0List: { { path: string, fullBytes: number } } = {
		{ path = "Data/Levels/CandleSpace/BstBaked.meshes.hdr", fullBytes = 3857224 },
		{ path = "Data/Levels/Dawn/BstBaked.meshes.hdr", fullBytes = 10393039 },
	}
	for i = 1, #lvl0List do
		local item = lvl0List[i]
		local rec = vfs2.files[item.path]
		assert(rec ~= nil)
		local ld = MeshDecoder.inspectLvl0Directory(rec.data, item.fullBytes)
		emitU32(ld.version)
		emitU32(ld.chunkCount)
		for ci = 1, ld.chunkCount do
			emitBytes(ld.chunks[ci].tag)
			emitU32(ld.chunks[ci].offset)
			emitU32(ld.chunks[ci].sizeBytes)
		end
	end

	-- 2c. Materialize 4 real `CandleSpace`/`Dawn` `.mesh` v32 files & 5 real `.ktx` ETC2/EAC textures
	--     directly through `SkyRuntimeHost` -> `RobloxRenderAdapter`
	local meshPaths: { string } = {
		"Data/Meshes/Bin/Grate_04L.mesh",
		"Data/Meshes/Bin/MuralDawnOriginalCave_02C.mesh",
		"Data/Meshes/Bin/MuralDawnOriginalCave_04A.mesh",
		"Data/Meshes/Bin/CandleSpaceCandlePlatformCham.mesh",
	}
	for i = 1, #meshPaths do
		local em, partId, dec = SkyRuntimeHost.materializeVfsMesh(host2, meshPaths[i], nil)
		emitBytes(dec.name)
		emitU32(dec.vertexCount)
		emitU32(dec.triangleCount)
		emitU32(dec.geometryDigestFnv1a)
		emitU32(partId)
		emitU32(em.digestFnv1a)
		hs2.sink.destroyEditableMesh(em)
	end

	local ktxPaths: { string } = {
		"Data/Images/Bin/ETC2/StarBlue75.ktx",
		"Data/Images/Bin/ETC2/Noise2Ch.ktx",
		"Data/Images/Bin/ETC2/UpNormal.ktx",
		"Data/Images/Bin/ETC2/Clear.ktx",
		"Data/Images/Bin/ETC2/FlowerTex.ktx",
	}
	for i = 1, #ktxPaths do
		local ei, dec = SkyRuntimeHost.materializeVfsKtx(host2, ktxPaths[i], true)
		emitBytes(ktxPaths[i])
		emitU32(dec.glInternalFormat)
		emitU32(dec.width)
		emitU32(dec.height)
		emitU32(dec.pixelDigestFnv1a)
		emitU32(ei.pixelDigestFnv1a)
		hs2.sink.destroyEditableImage(ei)
	end

	assert(hs2.meshCount == 4 and hs2.imageCount == 5 and hs2.totalVertices > 0 and hs2.totalTriangles > 0)
	emitU32(hs2.meshCount)
	emitU32(hs2.imageCount)
	emitU32(hs2.totalVertices)
	emitU32(hs2.totalTriangles)
	emitU32(hs2.totalImageBytes)
	emitU32(hs2.outputDigestFnv1a)
end

local joined = table.concat(outParts)
local outBuf = buffer.create(#joined)
buffer.writestring(outBuf, 0, joined, #joined)
return outBuf
