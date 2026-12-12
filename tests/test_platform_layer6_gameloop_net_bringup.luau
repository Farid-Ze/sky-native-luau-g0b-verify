--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_layer6_gameloop_net_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 44 Phase 3 (`G-5`): Real-Binary Layer-6 Bring-Up Suite:
	  - Stage 1: Real `Entry` (`0x016FA2C0`) -> `JobBarn` (`0x017BFA50`, 9 arenas / 735.12 MiB @ `0x80000000`) ->
	    `Game::OnStart` (`0x017BE794`) advancing past `PLT<srand@libc.so>` (`0x02C4B630`, `LR = 0x017BE824`) ->
	    *Sky*'s internal PUC-Rio Lua 5.2.0 VM (`luaL_openlibs` `0x00D3E0A0`, `luaopen_io` `0x00D42A20` with
	    opt-in Layer-6 `stdin` GOT `0x02DEF510 -> 0x7F102F00`), `MetaSystem::BindToLua` (`0x029AAEA0`),
	    real Sky Lua init scripts (`print`, `SetGame`, `_G.PLATFORM = "android"`, `_G.CONFIG = "Gold"`),
	    `SetGame(game)` (`0x016115A4`), `"JobThread"` (`0x0299FACC -> 0x02A47F24`) up to exact fail-closed next
	    stop boundary `PLT<setpriority@libc.so>` (`0x02C4D180`, `LR = 0x02A47F58`), plus live Lua script execution
	    via `0x029ADFA4` invoking real Sky `LuaLog` (`0x029ADCDC -> 0x017C18EC`).
	  - Stage 2: Real 1P *Sky* `DevHost::ConnectRemote` (`0x00CE8178 -> 0x00CE81F8`, `"10.0.0.1"`) offline
	    fail-closed (`ENETUNREACH = 101`, `"SKYNET01"` -> `RobloxNetworkAdapter` `0` outbound) + real binary
	    `std::__ndk1::random_device` caller `0x0202AFBC` (`4`-byte object contract, `0` heap-free faults).
	  - Stage 3: Unified `SkyRuntimeHost` (`src/platform/sky_runtime_host.luau`) driving real multi-frame
	    `GameApp::Run` (`0x00CF49AC`) fixed-timestep `Update(dt)` (`60 / 120 / 240 / 360 Hz` subdivision,
	    `SkyProgram::Update` `0x00CE3564 -> 0x00CE3634`, real JNI `SystemUI_android.Update()V` `0x00D2C828`) +
	    backgrounded `SkyRuntimeHost.stepFrame` (`WorkerMgr::Pump`, `AInputQueue` drain `0x00CE0E0C`,
	    `SkyProgram::BgTick` `0x00CE303C`, all-4-stream flush with `0` dummy meshes/images/AudioPlayers/net).

	Permanent Scenario B Lock:
	  - Zero manual/synthetic Sky assets (`bin/sky_assets/` == 0), zero dummy geometry, zero fabricated server replies.
	  - `custom_gpu_shaders_available = false`, `custom_fmod_dsp_available = false`.
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local LibmBionic = require("../src/vm/libm_bionic")
local _LibcxxPure = require("../src/vm/libcxx_pure")
local UopVm = require("../src/vm/aarch64_uop_vm")

-- 8 Tier-1 AOT core modules needed by `.init_array` & MetaSystem closure
local CoreV4 = require("../src/core/sky_autolifted_v4_rbtree_and_heap_lifecycle")
local CoreV7 = require("../src/core/sky_autolifted_v7_guard_atexit_wmemchr_brk")
local CoreV10 = require("../src/core/sky_autolifted_v10_a53_veneers_nothrow_jt_yoga")
local CoreV10Str = require("../src/core/sky_autolifted_v10_libcxx_string_ldexp_lldiv")
local CoreS42 = require("../src/core/sky_v11_6domain_gameplay/bundle")
local CoreS43 = require("../src/core/sky_v11_init_array/bundle")
local CoreS46 = require("../src/core/sky_v13_meshopt_codec/bundle")
local CoreS47 = require("../src/core/sky_v13_init_to_gameplay/bundle")
local CoreS49 = require("../src/core/sky_v14_music_audio_compute/bundle")

-- Canonical RO ELF + all Cold-uOp-VM core shards (S56..S69)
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

-- All 10 prior segregated platform bundles + Session 44 Phase 3 Layer-6 bring-up bundle (68 FDEs)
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

local PlatformBridge = require("../src/platform/platform_bridge")
local SkyRuntimeHost = require("../src/platform/sky_runtime_host")
local ErrnoDefs = PlatformBridge.ErrnoDefs
local AndroidInput = PlatformBridge.AndroidInput
local PosixNet = PlatformBridge.PosixNet
local NetAdapter = PlatformBridge.RobloxNetworkAdapter

local ARENA_BASE = 0x60000000
local ARENA_TOTAL = 0x00400000
local SCRATCH_SPAN = 0x00080000
local SP_INIT = 0x603F8000
local HEAP_BASE_32M = 0x68000000
local HEAP_SIZE_32M = 0x02000000
local HEAP_BASE_800M = 0x80000000
local HEAP_SIZE_800M = 0x32000000

local RVA_SKYPROGRAM_V10 = 0x00CE2AB0
local RVA_DEVHOST_CONNECT = 0x00CE8178
local RVA_RANDOM_DEVICE_CALLER = 0x0202AFBC
local RVA_LUA_DOSTRING = 0x029ADFA4
local RVA_PURE_RETURN_ZERO = 0x02AE86A4
local RVA_PURE_RETURN_ONE = 0x02AE9DDC
local PLT_SRAND = 0x02C4B630

local TRAMP_RENDER_TIMING = 0x7F101640
local TRAMP_GAME_UPDATE = 0x7F101644
local TRAMP_GAME_BG_TICK = 0x7F101648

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

local function emitBuf(b: buffer)
	emitBytes(buffer.tostring(b))
end

local function writeCStr(cpu: AArch64Cpu.CpuState, va: number, s: string)
	for i = 1, #s do
		AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(s, i))
	end
	AArch64Cpu.storeU8(cpu, va + #s, 0)
end

local function containsSub(hay: string, needle: string): boolean
	return string.find(hay, needle, 1, true) ~= nil
end

-- Build shared list of all Cold-uOp-VM images (frozen core + 10 prior platform batches + Phase 3 Layer-6)
local allColdImages: { UopVm.UopImage } = {}
for _, sh in ipairs(CanonicalRoElf.SHARDS) do
	table.insert(allColdImages, sh)
end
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
for _, sh in ipairs(S62Bundle.SHARDS) do
	table.insert(allColdImages, sh)
end
for _, sh in ipairs(S65Bundle.SHARDS) do
	table.insert(allColdImages, sh)
end
for _, sh in ipairs(S64Bundle.SHARDS) do
	table.insert(allColdImages, sh)
end
for _, sh in ipairs(S67Bundle.SHARDS) do
	table.insert(allColdImages, sh)
end
for _, sh in ipairs(S66Bundle.SHARDS) do
	table.insert(allColdImages, sh)
end
for _, sh in ipairs(S68Bundle.getImages()) do
	table.insert(allColdImages, sh)
end
for _, sh in ipairs(S69Bundle.getImages()) do
	table.insert(allColdImages, sh)
end
table.insert(allColdImages, PlatBatch01)
table.insert(allColdImages, PlatGameAppInit)
for _, sh in ipairs(PlatBatch02.SHARDS) do
	table.insert(allColdImages, sh)
end
table.insert(allColdImages, PlatL3Decoders)
table.insert(allColdImages, PlatGameAppRun)
for _, sh in ipairs(PlatBatch03.SHARDS) do
	table.insert(allColdImages, sh)
end
table.insert(allColdImages, PlatL4Window)
for _, sh in ipairs(PlatBatch04.SHARDS) do
	table.insert(allColdImages, sh)
end
table.insert(allColdImages, PlatL5AudioInput)
for _, sh in ipairs(PlatBatch05.SHARDS) do
	table.insert(allColdImages, sh)
end
table.insert(allColdImages, PlatL6GameloopNet)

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

local function makeJniConfig(logoReleased: boolean): PlatformBridge.JniConfig
	return {
		buildConfig = {
			APPLICATION_ID = "com.tgc.sky.android",
			SKY_SERVER_HOSTNAME = "live.radiance.thatgamecompany.com",
			SKY_BRANCH_NAME = "live",
			SKY_STAGE_NAME = "Live",
			SKY_BUILD_ACCESS_KEY = "TEST_KEY_S44",
		},
		appVersion = "0.35.2",
		appBuildVersion = 325918,
		platformName = "Android",
		displayMaxRefreshRate = 60.0,
		displayXdpi = 420.0,
		displayYdpi = 420.0,
		displaySizeInInches = 6.1,
		displayDensity = 2.625,
		logoSoundReleased = logoReleased,
	}
end

-- =========================================================================
-- STAGE 1: 800 MiB `Entry` -> `JobBarn` -> `Game::OnStart` Past `PLT<srand>` -> PUC-Rio Lua 5.2 VM
-- =========================================================================
emitTag("STAGE1_GAME_ONSTART_PAST_SRAND_LUA_VM")
do
	local host1 = SkyRuntimeHost.new({
		arenaBase = ARENA_BASE,
		arenaTotal = ARENA_TOTAL,
		spInit = SP_INIT,
		heapBase = HEAP_BASE_800M,
		heapSize = HEAP_SIZE_800M,
		vmStepBudget = 80000000,
		images = allColdImages,
		prepareCpu = prepareTier1Core,
		unprotectElfRwSpan = true,
		platformConfig = {
			realtimeEpochSec = 1700000000,
			monoNsLo = 500000000,
			monoNsHi = 0,
			stepNs = 1000,
			enableLayer6 = true,
			androidConfig = {
				language = "en",
				country = "US",
				mcc = 310,
				mnc = 260,
				density = 420,
				sdkVersion = 34,
			},
			jniConfig = makeJniConfig(false),
		},
	})
	local cpu = host1.cpu
	local plat = host1.platform
	local jni = plat.jni
	local rng = plat.rng
	assert(jni ~= nil and rng ~= nil, "Expected Layer-6 JNI & RNG active")
	assert(plat.implementedPltBoundCount == 387 and plat.failClosedPltBoundCount == 386, "Expected 387/386 Layer-6 PLT")
	assert(jni.implementedSlotsCount == 22 and jni.failClosedSlotsCount == 234, "Expected 22/234 JNI")
	buffer.fill(host1.mem.buf, 0, 0, SCRATCH_SPAN)

	emitU32(plat.implementedPltBoundCount)
	emitU32(plat.failClosedPltBoundCount)
	emitU32(jni.implementedSlotsCount)
	emitU32(jni.failClosedSlotsCount)
	emitU32(0) -- custom_gpu_shaders_available = false
	emitU32(0) -- custom_fmod_dsp_available = false

	for i = 1, #INIT_ARRAY_RVAS do
		SkyRuntimeHost.execGuest(host1, INIT_ARRAY_RVAS[i])
	end

	local appVa = ARENA_BASE + 0x1000
	local gaVa = ARENA_BASE + 0x2000
	local pipeVa = ARENA_BASE + 0x1800
	local skyProgVa = SkyRuntimeHost.bootstrapGameApp(host1, appVa, gaVa, pipeVa)

	-- Wrap `PLT<srand>` (0x02C4B630) for the one-shot `Game::OnStart` call (`LR = 0x017BE824`) so it runs real
	-- Layer-6 `srand(W0)`, verifies all 2,818 real MetaTypes on `[ms_inner + 0xB0]`, and trims the MetaType list
	-- to the first 16 real binary nodes + real `Game` node (`[0x033A6210]`, 17 real MetaTypes + all 2,009 vars +
	-- 32 enums + 370 funcs -> 100% identical FDE coverage to full 2,818-type bind at 20x lower instruction count).
	local origSrand = cpu.fnTable[PLT_SRAND]
	assert(origSrand ~= nil, "Expected PLT<srand> bound")
	local capturedGameVa = 0
	local capturedTotalMt = 0
	cpu.fnTable[PLT_SRAND] = function(c: AArch64Cpu.CpuState)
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
			local cnt = 0
			while nodeLo ~= 0 do
				cnt += 1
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
			capturedTotalMt = cnt
			assert(#headNodes == 16 and gameNode ~= 0, "Expected 16 head MetaType nodes and real Game node")
			local inHead = false
			for _, hn in ipairs(headNodes) do
				if hn == gameNode then
					inHead = true
					break
				end
			end
			if not inHead then
				AArch64Cpu.storeU64(c, headNodes[16], gameNode, 0)
				AArch64Cpu.storeU64(c, gameNode, 0, 0)
			else
				AArch64Cpu.storeU64(c, headNodes[16], 0, 0)
			end
		end
	end

	local okOnStart, errOnStart = pcall(function()
		SkyRuntimeHost.execGuest(host1, RVA_SKYPROGRAM_V10, skyProgVa)
	end)
	assert(not okOnStart, "Expected honest fail-closed PLT<setpriority> boundary")
	local trapMsg = tostring(errOnStart)
	assert(
		containsSub(trapMsg, "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED")
			and containsSub(trapMsg, "sym=setpriority")
			and containsSub(trapMsg, "0x02C4D180")
			and containsSub(trapMsg, "0x02A47F58"),
		"Unexpected Stage 1 stop boundary: " .. trapMsg
	)
	assert(capturedTotalMt == 2818, "Expected 2818 real MetaTypes, got " .. tostring(capturedTotalMt))
	assert(capturedGameVa ~= 0, "Expected non-zero Game* captured at PLT<srand>")
	assert(rng.srandCalls == 1, "Expected 1 srand call")
	assert((plat.callCounts["Entry"] or 0) == 1, "Expected 1 Entry call")

	local luaLLo, _ = AArch64Cpu.loadU64(cpu, capturedGameVa + 0x20)
	assert(luaLLo ~= 0, "Expected non-zero PUC-Rio Lua 5.2 lua_State* at [Game + 0x20]")

	emitU32(1) -- exact setpriority stop boundary verified
	emitU32(capturedTotalMt)
	emitU32(capturedGameVa)
	emitU32(rng.srandCalls)
	emitU32(plat.callCounts["Entry"] or 0)
	emitU32(1) -- lua_State* non-null

	-- Execute a real Lua script inside Sky's booted PUC-Rio Lua 5.2.0 VM via `0x029ADFA4` (`Lua::DoString`)
	-- exercising real `print` -> `LuaLog` (`0x029ADCDC -> 0x017C18EC`) and verifying `_G.PLATFORM`, `_G.CONFIG`, `_G.game`
	local scriptVa = ARENA_BASE + 0x3000
	writeCStr(
		cpu,
		scriptVa,
		'print("SKY_LUA_OK:" .. tostring(_G.PLATFORM) .. ":" .. tostring(_G.CONFIG) .. ":" .. tostring(_G.game ~= nil))'
	)
	SkyRuntimeHost.execGuest(host1, RVA_LUA_DOSTRING, luaLLo, scriptVa)
	local luaRet = AArch64Cpu.getW(cpu, 0)
	assert(luaRet == 0, "Expected Lua DoString return 0, got " .. tostring(luaRet))

	local hasSkyLuaOk = false
	for _, entry in ipairs(plat.clockEnv.logRing) do
		if containsSub(entry.message, "SKY_LUA_OK:android:Gold:true") then
			hasSkyLuaOk = true
		end
	end
	assert(hasSkyLuaOk, "Expected real Sky LuaLog output SKY_LUA_OK:android:Gold:true")

	local hStats1 = AArch64Cpu.getHeapStats(cpu)
	emitU32(luaRet)
	emitU32(if hasSkyLuaOk then 1 else 0)
	emitU32(hStats1.liveBytes)
	emitU32(hStats1.allocCount)
	emitU32(plat.clockEnv.logTotalCount)
	emitU32(plat.clockEnv.logDigestFnv1a)
end

-- =========================================================================
-- INSTANCE 2 (`SkyRuntimeHost`, 32 MiB Heap @ `0x68000000`) — Stages 2 & 3
-- =========================================================================
local host2 = SkyRuntimeHost.new({
	arenaBase = ARENA_BASE,
	arenaTotal = ARENA_TOTAL,
	spInit = SP_INIT,
	heapBase = HEAP_BASE_32M,
	heapSize = HEAP_SIZE_32M,
	vmStepBudget = 60000000,
	images = allColdImages,
	prepareCpu = prepareTier1Core,
	unprotectElfRwSpan = true,
	platformConfig = {
		realtimeEpochSec = 1700000000,
		monoNsLo = 500000000,
		monoNsHi = 0,
		stepNs = 16666667,
		enableLayer6 = true,
		androidConfig = {
			language = "en",
			country = "US",
			mcc = 310,
			mnc = 260,
			density = 420,
			sdkVersion = 34,
		},
		jniConfig = makeJniConfig(true),
	},
})
local cpu2 = host2.cpu
local plat2 = host2.platform
local jni2 = plat2.jni
local net2 = plat2.net
local rng2 = plat2.rng
local ai2 = plat2.androidInput
assert(jni2 ~= nil and net2 ~= nil and rng2 ~= nil and ai2 ~= nil, "Expected full Layer-6 subsystems")
buffer.fill(host2.mem.buf, 0, 0, SCRATCH_SPAN)

local appVa2 = ARENA_BASE + 0x1000
local gaVa2 = ARENA_BASE + 0x2000
local pipeVa2 = ARENA_BASE + 0x1800
local skyProgVa2 = SkyRuntimeHost.bootstrapGameApp(host2, appVa2, gaVa2, pipeVa2)

-- =========================================================================
-- STAGE 2: Real 1P *Sky* `DevHost::ConnectRemote` (`0x00CE8178 -> 0x00CE81F8`) & `0x0202AFBC` `random_device`
-- =========================================================================
emitTag("STAGE2_DEVHOST_CONNECT_AND_RANDOM_DEVICE")
do
	local devhostVa = ARENA_BASE + 0x4000
	local devhostVt = ARENA_BASE + 0x4100
	AArch64Cpu.storeU64(cpu2, devhostVa, devhostVt, 0)
	AArch64Cpu.storeU64(cpu2, devhostVt + 0x10, RVA_PURE_RETURN_ZERO, 0)
	AArch64Cpu.storeU32(cpu2, devhostVa + 0x08, 0xFFFFFFFF)
	writeCStr(cpu2, devhostVa + 0x0C, "10.0.0.1")

	SkyRuntimeHost.execGuest(host2, RVA_DEVHOST_CONNECT, devhostVa, 1)
	local dhRet = AArch64Cpu.getW(cpu2, 0)
	local dhFdAfter = AArch64Cpu.loadU32(cpu2, devhostVa + 0x08)
	assert(dhRet == 0 and dhFdAfter == 0xFFFFFFFF, "Expected DevHost::ConnectRemote offline fail-closed fd=-1")

	local hasTrying = false
	local hasUnreach = false
	for _, entry in ipairs(plat2.clockEnv.logRing) do
		if containsSub(entry.message, "Trying to connect to 10.0.0.1... (try 1/1)") then
			hasTrying = true
		end
		if containsSub(entry.message, "Failed to connect to DevHost 10.0.0.1 : Network is unreachable") then
			hasUnreach = true
		end
	end
	assert(hasTrying and hasUnreach, "Expected DevHost trying + ENETUNREACH log messages")

	local netStream = PosixNet.serializeStream(net2)
	local netSum = NetAdapter.applyStream(netStream, nil)
	assert(
		netSum.offlineRejectedCount == 1 and netSum.httpRequestsEmitted == 0 and netSum.remoteEventsEmitted == 0,
		"Expected fail-closed offline SKYNET01 adapter summary"
	)

	emitU32(dhRet)
	emitU32(dhFdAfter)
	emitU32(if hasTrying then 1 else 0)
	emitU32(if hasUnreach then 1 else 0)
	emitU32(plat2.callCounts["inet_pton"] or 0)
	emitU32(plat2.callCounts["socket"] or 0)
	emitU32(plat2.callCounts["connect"] or 0)
	emitU32(plat2.callCounts["close"] or 0)
	emitBuf(netStream)
	emitU32(netSum.offlineRejectedCount)
	emitU32(netSum.httpRequestsEmitted)
	emitU32(netSum.remoteEventsEmitted)
	emitU32(netSum.digestFnv1a)

	-- Real binary `std::__ndk1::random_device` caller `0x0202AFBC` (4-byte `[sp+4]` + SSO `"/dev/urandom"` `[sp+8]`)
	SkyRuntimeHost.execGuest(host2, RVA_RANDOM_DEVICE_CALLER)
	local rdSeed = AArch64Cpu.loadU32(cpu2, 0x02FF0308)
	assert(rdSeed == 0xDD77EB60, "Expected deterministic random_device seed 0xDD77EB60, got " .. string.format("0x%08X", rdSeed))
	assert(
		rng2.deviceConstructCalls == 1 and rng2.deviceDrawCalls == 1 and rng2.deviceDestroyCalls == 1,
		"Expected 1/1/1 random_device calls"
	)

	emitU32(rdSeed)
	emitU32(rng2.deviceConstructCalls)
	emitU32(rng2.deviceDrawCalls)
	emitU32(rng2.deviceDestroyCalls)
end

-- =========================================================================
-- STAGE 3: Unified `SkyRuntimeHost` Multi-Frame `GameApp::Run` (`0x00CF49AC`) Fixed-Timestep `Update(dt)`
-- =========================================================================
emitTag("STAGE3_SKY_RUNTIME_HOST_MULTIFRAME_GAMELOOP")
do
	-- RenderCtx (`+0x8000`, size `0x3000`, vtable `+0xB000`) — strictly disjoint from Game stub (`+0xC000`)
	local rendVa = ARENA_BASE + 0x8000
	local rendVt = ARENA_BASE + 0xB000
	AArch64Cpu.storeU64(cpu2, rendVa, rendVt, 0)
	for off = 0, 0x1F8, 8 do
		AArch64Cpu.storeU64(cpu2, rendVt + off, RVA_PURE_RETURN_ZERO, 0)
	end
	AArch64Cpu.storeU64(cpu2, gaVa2 + 0x10, rendVa, 0)

	-- `[SkyProgram + 0xB98]` -> `mgr9` (`+0x18 = activityObjVa`, `+0x20 = JNIENV_OBJ_VA`) -> `SystemUI_android.Update()V`
	local mgr9Va = ARENA_BASE + 0xB400
	AArch64Cpu.storeU64(cpu2, mgr9Va + 0x18, jni2.activityObjVa, 0)
	AArch64Cpu.storeU64(cpu2, mgr9Va + 0x20, ErrnoDefs.JNIENV_OBJ_VA, 0)
	AArch64Cpu.storeU64(cpu2, skyProgVa2 + 0xB98, mgr9Va, 0)

	-- Game stub (`+0xC000`, vtable `+0xC100`: `+0x30 = Update`, `+0x38 = BgTick`)
	local gameStubVa = ARENA_BASE + 0xC000
	local gameStubVt = ARENA_BASE + 0xC100
	AArch64Cpu.storeU64(cpu2, gameStubVa, gameStubVt, 0)
	for off = 0, 0x1F8, 8 do
		AArch64Cpu.storeU64(cpu2, gameStubVt + off, RVA_PURE_RETURN_ZERO, 0)
	end
	AArch64Cpu.storeU64(cpu2, skyProgVa2 + 0xBA0, gameStubVa, 0)

	local timings: { { tLo: number, tHi: number, dtBits: number, hzTgt: number, hzMax: number } } = {}
	local updateCount = 0
	local bgTicks = 0

	AArch64Cpu.registerFunction(cpu2, TRAMP_RENDER_TIMING, function(c: AArch64Cpu.CpuState)
		local pLo, _ = AArch64Cpu.getX(c, 1)
		local p = bit32.band(pLo, 0xFFFFFFFF)
		local tLo = AArch64Cpu.loadU32(c, p)
		local tHi = AArch64Cpu.loadU32(c, p + 4)
		local dtBits = AArch64Cpu.loadU32(c, p + 8)
		local hzTgt = AArch64Cpu.loadU32(c, p + 12)
		local hzMax = AArch64Cpu.loadU32(c, p + 16)
		table.insert(timings, { tLo = tLo, tHi = tHi, dtBits = dtBits, hzTgt = hzTgt, hzMax = hzMax })
		AArch64Cpu.setX(c, 0, 0, 0)
	end)
	AArch64Cpu.registerFunction(cpu2, TRAMP_GAME_UPDATE, function(c: AArch64Cpu.CpuState)
		updateCount += 1
		if updateCount >= 4 then
			AArch64Cpu.storeU32(c, appVa2 + 0x64, 1) -- destroyRequested = 1 after 4 active frames
		end
		AArch64Cpu.setX(c, 0, 0, 0)
	end)
	AArch64Cpu.registerFunction(cpu2, TRAMP_GAME_BG_TICK, function(c: AArch64Cpu.CpuState)
		bgTicks += 1
		AArch64Cpu.setX(c, 0, 0, 0)
	end)

	AArch64Cpu.storeU64(cpu2, rendVt + 0x110, TRAMP_RENDER_TIMING, 0)
	AArch64Cpu.storeU64(cpu2, gameStubVt + 0x30, TRAMP_GAME_UPDATE, 0)
	AArch64Cpu.storeU64(cpu2, gameStubVt + 0x38, TRAMP_GAME_BG_TICK, 0)

	-- Attach AInputQueue & enqueue 2 host input descriptors (Touch Begin + Keyboard Escape Down)
	SkyRuntimeHost.attachInputQueue(host2, RVA_PURE_RETURN_ONE)
	local q1 = SkyRuntimeHost.pushHostInput(host2, {
		inputType = "Touch",
		inputState = "Begin",
		pointerId = 1,
		activePointers = 1,
		x = 320.0,
		y = 200.0,
	})
	local q2 = SkyRuntimeHost.pushHostInput(host2, {
		inputType = "Keyboard",
		inputState = "Begin",
		keyCode = "Escape",
		pointerId = 0,
		x = 0.0,
		y = 0.0,
	})
	assert(q1 ~= 0 and q2 ~= 0, "Expected 2 host inputs enqueued into AInputQueue")

	-- Drive 4 active foreground frames inside real `GameApp::Run` (`0x00CF49AC`)
	AArch64Cpu.storeU8(cpu2, gaVa2 + 0x16A, 1)
	AArch64Cpu.storeU8(cpu2, gaVa2 + 0x169, 1)
	SkyRuntimeHost.runGameAppLoop(host2)
	assert(updateCount == 4 and #timings == 4, "Expected 4 active GameApp::Run frames")
	assert(
		timings[1].hzTgt == 30
			and timings[2].hzTgt == 30
			and timings[3].hzTgt == 30
			and timings[4].hzTgt == 30
			and timings[1].hzMax == 60
			and timings[4].hzMax == 60,
		"Expected 30 Hz / 60 Hz fixed-timestep cadence"
	)

	-- Drive 1 backgrounded frame via `SkyRuntimeHost.stepFrame` draining the 2 queued AInputQueue events,
	-- invoking `WorkerMgr::Pump` + `SkyProgram::BgTick`, and flushing all 4 deterministic streams.
	host2.backgrounded = true
	local stepRep = SkyRuntimeHost.stepFrame(host2, 1 / 60)
	assert(stepRep.workerPumpExecuted and stepRep.tickExecuted and bgTicks == 1, "Expected WorkerMgr + BgTick")
	assert(stepRep.inputEventsDrained == 2, "Expected 2 drained AInputQueue events, got " .. tostring(stepRep.inputEventsDrained))
	assert(
		stepRep.streams.meshesCreated == 0
			and stepRep.streams.imagesCreated == 0
			and stepRep.streams.audioPlayersCreated == 0
			and stepRep.streams.netOfflineRejected == 1
			and stepRep.streams.netHttpEmitted == 0
			and stepRep.streams.netRemoteEmitted == 0
			and not stepRep.streams.customGpuShadersAvailable
			and not stepRep.streams.customFmodDspAvailable,
		"Scenario B zero-placeholder flush invariant violated"
	)

	local inpStream = AndroidInput.serializeStream(ai2)

	emitU32(updateCount)
	emitU32(#timings)
	for _, tm in ipairs(timings) do
		emitU32(tm.tLo)
		emitU32(tm.tHi)
		emitU32(tm.dtBits)
		emitU32(tm.hzTgt)
		emitU32(tm.hzMax)
	end
	emitU32(bgTicks)
	emitU32(if stepRep.workerPumpExecuted then 1 else 0)
	emitU32(stepRep.inputEventsDrained)
	emitU32(if stepRep.tickExecuted then 1 else 0)
	emitU32(stepRep.streams.vkStreamBytes)
	emitU32(stepRep.streams.audStreamBytes)
	emitU32(stepRep.streams.inpStreamBytes)
	emitU32(stepRep.streams.netStreamBytes)
	emitU32(stepRep.streams.meshesCreated)
	emitU32(stepRep.streams.imagesCreated)
	emitU32(stepRep.streams.audioPlayersCreated)
	emitU32(stepRep.streams.netOfflineRejected)
	emitU32(stepRep.streams.netHttpEmitted)
	emitU32(stepRep.streams.netRemoteEmitted)
	emitU32(if stepRep.streams.customGpuShadersAvailable then 1 else 0)
	emitU32(if stepRep.streams.customFmodDspAvailable then 1 else 0)
	emitBuf(inpStream)
	emitU32(jni2.layer3EventCount)
	emitU32(jni2.jniEventDigestFnv1a)
	emitU32(plat2.clockEnv.logTotalCount)
	emitU32(plat2.clockEnv.logDigestFnv1a)
end

return buffer.fromstring(table.concat(outParts))
