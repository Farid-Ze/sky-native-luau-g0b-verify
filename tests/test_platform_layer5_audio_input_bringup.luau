--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_layer5_audio_input_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 43 Phase 3 (`G-5`): Real-Binary Layer-5 Audio (`0x00DC52D8`, `0x00DC6858`, `0x00DD7198`,
	`0x00DC83C4`, `0x00DD74A8`/`745C`/`71DC`/`740C`), `AInputQueue` (`0x00CE10E8`, `0x00CE0E0C`),
	ALL 6 `.dynsym` JNI Input Exports (`0x00CF8140`, `0x00CF67B4`, `0x00CF6918`, `0x00CF6F9C`,
	`0x00CF5EC8`, `0x00CF894C`) on Real `GameApp` + `SkyProgram`, Bionic LP64 `mallinfo`
	(`0x02A46E18` -> `PLT<mallinfo>` `0x02C4D290`), and Real `Entry` (`0x016FA2C0`) -> `JobBarn`
	(`0x017BFA50`, 735.12 MiB across all 9 static arenas at `0x80000000`) -> `Game::OnStart`
	(`0x017BE794`) up to exact next Layer-6 stop boundary `PLT<srand>` (`0x02C4B630`, `lr=0x017BE824`).

	Permanent Scenario B Lock:
	  - Zero manual or synthetic Sky assets (`bin/sky_assets/` == 0 -> fail-closed `-ENOENT` /
	    `FMOD_ERR_FILE_NOTFOUND (18)` -> `0` Roblox `AudioPlayer` instances).
	  - `custom_fmod_dsp_available = false` (`[TERBATAS]` explicit classification).
	  - Structural test-bank callback round-trip (`"TGBK0001"`) lives strictly inside `tests/`.
]]

local Memory = require("../src/vm/memory")
local AArch64Cpu = require("../src/vm/aarch64_cpu")
local LibmBionic = require("../src/vm/libm_bionic")
local _LibcxxPure = require("../src/vm/libcxx_pure")
local UopVm = require("../src/vm/aarch64_uop_vm")

-- 7 Tier-1 AOT core modules needed by `.init_array` & MetaSystem closure
local CoreV4 = require("../src/core/sky_autolifted_v4_rbtree_and_heap_lifecycle")
local CoreV7 = require("../src/core/sky_autolifted_v7_guard_atexit_wmemchr_brk")
local CoreV10 = require("../src/core/sky_autolifted_v10_a53_veneers_nothrow_jt_yoga")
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

-- All 8 prior segregated platform bundles + Session 43 Phase 3 Layer-5 bring-up bundle (130 FDEs)
local PlatBatch01 = require("../src/platform/unlocked_layer1_boot_and_vfs/uop_image")
local PlatGameAppInit = require("../src/platform/unlocked_layer2_app_bringup/uop_image")
local PlatBatch02 = require("../src/platform/unlocked_layer2_1p_sky_sweep/bundle")
local PlatL3Decoders = require("../src/platform/unlocked_layer3_asset_decoders/uop_image")
local PlatGameAppRun = require("../src/platform/unlocked_layer3_gameapp_run/uop_image")
local PlatBatch03 = require("../src/platform/unlocked_layer3_1p_sky_sweep/bundle")
local PlatL4Window = require("../src/platform/unlocked_layer4_vulkan_window/uop_image")
local PlatBatch04 = require("../src/platform/unlocked_layer4_1p_sky_sweep/bundle")
local PlatL5AudioInput = require("../src/platform/unlocked_layer5_audio_input/uop_image")

local PlatformBridge = require("../src/platform/platform_bridge")
local FmodRecorder = PlatformBridge.FmodRecorder
local AndroidInput = PlatformBridge.AndroidInput
local Adapter = PlatformBridge.RobloxAudioInputAdapter
local JniEnv = PlatformBridge.JniEnv

local ARENA_BASE = 0x60000000
local ARENA_TOTAL = 0x00400000
local SCRATCH_SPAN = 0x00080000
local SP_INIT = 0x603F8000
local HEAP_BASE_32M = 0x68000000
local HEAP_SIZE_32M = 0x02000000 -- 32 MiB
local HEAP_BASE_800M = 0x80000000
local HEAP_SIZE_800M = 0x32000000 -- 800 MiB (disjoint from 0x7F100000..0x7FFEFFFF platform pages)

local RVA_INIT_LOGGER = 0x00CE2604
local RVA_GAMEAPP_CTOR = 0x00CF8F58
local RVA_GAMEAPP_INIT = 0x00CF8570
local RVA_SKYPROGRAM_V10 = 0x00CE2AB0
local RVA_FMOD_ERROR_STRING = 0x00DC52D8
local RVA_FMOD_CHECK_RESULT = 0x00DC6858
local RVA_FMOD_INSTALL_IO = 0x00DD7198
local RVA_FMOD_LOAD_BANKS = 0x00DC83C4
local RVA_PROCESS_INPUT = 0x00CE0E0C
local RVA_PRE_EXEC_CMD = 0x00CE10E8
local RVA_JNI_ON_TOUCH = 0x00CF8140
local RVA_JNI_ON_STICK = 0x00CF67B4
local RVA_JNI_ON_BUTTON = 0x00CF6918
local RVA_JNI_ON_BACK = 0x00CF6F9C
local RVA_JNI_GAMEPAD_CONN = 0x00CF5EC8
local RVA_JNI_GAMEPAD_DISC = 0x00CF894C
local RVA_MEM_STATS_MALLINFO = 0x02A46E18
local RVA_PURE_RETURN_ONE = 0x02AE9DDC -- pure core `mov w0, #1; ret`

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

local function emitU64(lo: number, hi: number)
	emitU32(lo)
	emitU32(hi)
end

local function emitBytes(s: string)
	emitU32(#s)
	table.insert(outParts, s)
end

local function emitBuf(b: buffer)
	emitBytes(buffer.tostring(b))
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

local function readCStr(cpu: AArch64Cpu.CpuState, va: number): string
	if va == 0 then
		return ""
	end
	local t: { string } = {}
	for i = 0, 255 do
		local b = AArch64Cpu.loadU8(cpu, va + i)
		if b == 0 then
			break
		end
		table.insert(t, string.char(b))
	end
	return table.concat(t)
end

local function containsSub(hay: string, needle: string): boolean
	return string.find(hay, needle, 1, true) ~= nil
end

-- Compact structural test-bank payload `"TGBK0001"` (strictly inside tests/)
local function buildStructuralTestBankPayload(): string
	local chunks: { string } = {}
	local function pu32(v: number)
		local b = buffer.create(4)
		buffer.writeu32(b, 0, bit32.band(v, 0xFFFFFFFF))
		table.insert(chunks, buffer.tostring(b))
	end
	local function pstr(s: string)
		pu32(#s)
		table.insert(chunks, s)
		local pad = bit32.band(-(#s), 3)
		if pad > 0 then
			table.insert(chunks, string.rep("\0", pad))
		end
	end
	local function pguid(d1: number, d2: number, d3: number, tail8: string)
		local b = buffer.create(16)
		buffer.writeu32(b, 0, d1)
		buffer.writeu16(b, 4, d2)
		buffer.writeu16(b, 6, d3)
		buffer.writestring(b, 8, tail8)
		table.insert(chunks, buffer.tostring(b))
	end

	table.insert(chunks, "TGBK0001")
	pu32(0) -- bankFlags
	pu32(1); pu32(1); pu32(1); pu32(1) -- eventCount, busCount, vcaCount, globalParamCount
	pstr("bank:/Master.test")
	pguid(0x11223344, 0x5566, 0x7788, "\x99\xAA\xBB\xCC\xDD\xEE\xFF\x01")
	pu32(5); pu32(2400); pu32(f32Bits(1.5)); pu32(f32Bits(35.0)); pu32(1)
	pstr("event:/sky/wind_chime")
	pu32(0x11); pu32(0x22); pu32(f32Bits(0.0)); pu32(f32Bits(1.0)); pu32(f32Bits(0.5)); pu32(0)
	pstr("intensity")
	pguid(0xAABBCCDD, 0x1122, 0x3344, "\x55\x66\x77\x88\x99\xAA\xBB\xCC")
	pstr("bus:/master")
	pguid(0x10203040, 0x5060, 0x7080, "\x01\x02\x03\x04\x05\x06\x07\x08")
	pstr("vca:/music")
	pu32(0x33); pu32(0x44); pu32(f32Bits(0.0)); pu32(f32Bits(10.0)); pu32(f32Bits(2.5)); pu32(0)
	pstr("wind_level")
	return table.concat(chunks)
end

-- Build shared list of all Cold-uOp-VM images (frozen core + 8 prior platform batches + Phase 3 Layer-5)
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

local function buildInstance(heapSize: number, heapBase: number): (AArch64Cpu.CpuState, PlatformBridge.PlatformState, UopVm.UopVmState)
	local mem = Memory.createLinear(ARENA_TOTAL, 0, SP_INIT - ARENA_BASE)
	local cpu = AArch64Cpu.create(mem, SP_INIT, 0, ARENA_BASE)
	AArch64Cpu.enableHeap(cpu, heapSize, heapBase)
	AArch64Cpu.ensureNothrowMounted(cpu)

	CoreV4.mountElfPages(cpu)
	CoreV7.mountElfPages(cpu)
	CoreV10.mountElfPages(cpu)
	CoreS42.mountElfPages(cpu)
	CoreS43.mountElfPages(cpu)
	CoreS46.mountElfPages(cpu)
	CoreS47.mountElfPages(cpu)
	CoreS49.mountElfPages(cpu)

	CoreV4.registerFunctions(cpu)
	CoreV7.registerFunctions(cpu)
	CoreV10.registerFunctions(cpu)
	CoreS42.registerAll(cpu)
	CoreS43.registerAll(cpu)
	CoreS46.registerAll(cpu)
	CoreS47.registerAll(cpu)
	CoreS49.registerAll(cpu)
	LibmBionic.ensureMounted(cpu)

	local vm = UopVm.create(60000000)
	UopVm.mountImagesBatch(vm, cpu, allColdImages, true)
	assert(vm.elfPageConflicts == 0, "Expected 0 ELF page conflicts, got " .. tostring(vm.elfPageConflicts))
	for pageRva = 0x02DFA000, 0x037C9000, 0x1000 do
		if cpu.elfPages[pageRva] ~= nil then
			cpu.elfReadOnlyPages[pageRva] = nil
		elseif pageRva >= 0x03087000 then
			AArch64Cpu.mountElfZeroSpan(cpu, pageRva, 0x1000, false)
		end
	end
	UopVm.attachToCpu(vm, cpu)

	local plat = PlatformBridge.new({
		realtimeEpochSec = 1700000000,
		monoNsLo = 500000000,
		monoNsHi = 0,
		stepNs = 1000,
		enableLayer4 = true,
		enableLayer5 = true,
		androidConfig = {
			language = "en",
			country = "US",
			mcc = 310,
			mnc = 260,
			density = 420,
			sdkVersion = 34,
		},
		jniConfig = {
			buildConfig = {
				APPLICATION_ID = "com.tgc.sky.android",
				SKY_SERVER_HOSTNAME = "live.radiance.thatgamecompany.com",
				SKY_BRANCH_NAME = "live",
				SKY_STAGE_NAME = "Live",
				SKY_BUILD_ACCESS_KEY = "TEST_KEY_S43",
			},
			appVersion = "0.35.2",
			appBuildVersion = 325918,
			platformName = "Android",
			displayMaxRefreshRate = 60.0,
			displayXdpi = 420.0,
			displayYdpi = 420.0,
			displaySizeInInches = 6.1,
			displayDensity = 2.625,
		},
	})
	PlatformBridge.attach(cpu, plat)
	local jniSt = plat.jni
	assert(jniSt ~= nil, "Expected Layer-5 JNI subsystem active")
	JniEnv.initActivityStruct(cpu, jniSt)
	buffer.fill(mem.buf, 0, 0, SCRATCH_SPAN)
	return cpu, plat, vm
end

local function execFn(
	cpu: AArch64Cpu.CpuState,
	rva: number,
	a0: number?,
	a1: number?,
	a2: number?,
	a3: number?,
	a4: number?
)
	AArch64Cpu.resetRegisters(cpu, SP_INIT, 0)
	AArch64Cpu.setX(cpu, 30, 0x7FFF0000, 0)
	if a0 ~= nil then AArch64Cpu.setX(cpu, 0, a0, 0) end
	if a1 ~= nil then AArch64Cpu.setX(cpu, 1, a1, 0) end
	if a2 ~= nil then AArch64Cpu.setX(cpu, 2, a2, 0) end
	if a3 ~= nil then AArch64Cpu.setX(cpu, 3, a3, 0) end
	if a4 ~= nil then AArch64Cpu.setX(cpu, 4, a4, 0) end
	local fn = cpu.fnTable[rva]
	if fn ~= nil then
		fn(cpu)
	else
		local fb = cpu.coldFallback
		assert(fb ~= nil and fb(cpu, rva), string.format("Missing function @ 0x%08X", rva))
	end
end

local function execFnFp(
	cpu: AArch64Cpu.CpuState,
	rva: number,
	a0: number,
	a1: number,
	a2: number,
	a3: number,
	a4: number,
	s0: number?,
	s1: number?,
	s2: number?,
	s3: number?
)
	AArch64Cpu.resetRegisters(cpu, SP_INIT, 0)
	AArch64Cpu.setX(cpu, 30, 0x7FFF0000, 0)
	AArch64Cpu.setX(cpu, 0, a0, 0)
	AArch64Cpu.setX(cpu, 1, a1, 0)
	AArch64Cpu.setX(cpu, 2, a2, 0)
	AArch64Cpu.setX(cpu, 3, a3, 0)
	AArch64Cpu.setX(cpu, 4, a4, 0)
	if s0 ~= nil then AArch64Cpu.setS(cpu, 0, f32Bits(s0)) end
	if s1 ~= nil then AArch64Cpu.setS(cpu, 1, f32Bits(s1)) end
	if s2 ~= nil then AArch64Cpu.setS(cpu, 2, f32Bits(s2)) end
	if s3 ~= nil then AArch64Cpu.setS(cpu, 3, f32Bits(s3)) end
	local fn = cpu.fnTable[rva]
	if fn ~= nil then
		fn(cpu)
	else
		local fb = cpu.coldFallback
		assert(fb ~= nil and fb(cpu, rva), string.format("Missing function @ 0x%08X", rva))
	end
end

local function bootstrapGameApp(cpu: AArch64Cpu.CpuState, plat: PlatformBridge.PlatformState): (number, number, number)
	for i = 1, #INIT_ARRAY_RVAS do
		execFn(cpu, INIT_ARRAY_RVAS[i])
	end
	execFn(cpu, RVA_INIT_LOGGER)
	local appVa = ARENA_BASE + 0x1000
	local gaVa = ARENA_BASE + 0x2000
	local pipeVa = ARENA_BASE + 0x1800
	AArch64Cpu.storeU64(cpu, appVa + 0x18, PlatformBridge.ErrnoDefs.ANATIVE_ACTIVITY_VA, 0)
	AArch64Cpu.setX(cpu, 0, appVa + 0x68, 0)
	AArch64Cpu.setX(cpu, 1, 0, 0)
	PlatformBridge.callSymbol(cpu, plat, "pthread_mutex_init")
	AArch64Cpu.setX(cpu, 0, appVa + 0x90, 0)
	AArch64Cpu.setX(cpu, 1, 0, 0)
	PlatformBridge.callSymbol(cpu, plat, "pthread_cond_init")
	AArch64Cpu.setX(cpu, 0, pipeVa, 0)
	PlatformBridge.callSymbol(cpu, plat, "pipe")
	local rfd = AArch64Cpu.loadU32(cpu, pipeVa)
	local wfd = AArch64Cpu.loadU32(cpu, pipeVa + 4)
	AArch64Cpu.storeU32(cpu, appVa + 0xC0, rfd)
	AArch64Cpu.storeU32(cpu, appVa + 0xC4, wfd)
	execFn(cpu, RVA_GAMEAPP_CTOR, gaVa)
	execFn(cpu, RVA_GAMEAPP_INIT, gaVa, appVa)
	local skyProgVa, _ = AArch64Cpu.loadU64(cpu, gaVa + 0x18)
	assert(skyProgVa ~= 0, "Expected non-null SkyProgram after GameApp::Init")
	return appVa, gaVa, skyProgVa
end

-- ============================================================================
-- INSTANCE 1: 32 MiB Heap (`0x68000000`) — Stages 1, 2, 3a
-- ============================================================================
local cpu1: AArch64Cpu.CpuState?, plat1: PlatformBridge.PlatformState?, _vm1: UopVm.UopVmState?
cpu1, plat1, _vm1 = buildInstance(HEAP_SIZE_32M, HEAP_BASE_32M)
local cpu = cpu1 :: AArch64Cpu.CpuState
local plat = plat1 :: PlatformBridge.PlatformState
local jni1 = plat.jni :: PlatformBridge.JniState
local fm = plat.fmod :: PlatformBridge.FmodState
local inp = plat.androidInput :: PlatformBridge.AndroidInputState

emitTag("STAGE1_REAL_FMOD_BINARY")
assert(plat.implementedPltBoundCount == 355 and plat.failClosedPltBoundCount == 418)
assert(jni1.implementedSlotsCount == 22 and jni1.failClosedSlotsCount == 234)
emitU32(plat.implementedPltBoundCount)
emitU32(plat.failClosedPltBoundCount)
emitU32(jni1.implementedSlotsCount)
emitU32(jni1.failClosedSlotsCount)
emitU32(if FmodRecorder.CUSTOM_FMOD_DSP_AVAILABLE then 1 else 0)

local appVa, gaVa, skyProgVa = bootstrapGameApp(cpu, plat)
local gGameApp, _ = AArch64Cpu.loadU64(cpu, 0x0308A638)
assert(gGameApp == gaVa, "Expected g_GameApp == gaVa")
emitU32(gGameApp)
emitU32(if skyProgVa ~= 0 then 1 else 0)

-- Real `0x00DC52D8` (`FMOD_ErrorString`) across 8 representative codes (incl. out-of-range 82)
local errCodes: { number } = { 0, 18, 29, 30, 75, 77, 81, 82 }
for i = 1, #errCodes do
	execFn(cpu, RVA_FMOD_ERROR_STRING, errCodes[i])
	local sPtr, _ = AArch64Cpu.getX(cpu, 0)
	emitBytes(readCStr(cpu, sPtr))
end

-- Real `0x00DC6858` error checker: `0` (FMOD_OK) and `0x12` (FMOD_ERR_FILE_NOTFOUND) return gracefully
execFn(cpu, RVA_FMOD_CHECK_RESULT, 0, 0)
execFn(cpu, RVA_FMOD_CHECK_RESULT, 0x12, 0)
emitU32(1)

-- Create & initialize FMOD Studio System (0x00020222)
local SCR = ARENA_BASE + 0x10000
AArch64Cpu.setX(cpu, 0, SCR, 0)
AArch64Cpu.setW(cpu, 1, 0x00020222)
PlatformBridge.callSymbol(cpu, plat, "_ZN4FMOD6Studio6System6createEPPS1_j")
local sysVa, _ = AArch64Cpu.loadU64(cpu, SCR)
assert(sysVa ~= 0, "FMOD Studio System create failed")
emitU32(sysVa)

AArch64Cpu.setX(cpu, 0, sysVa, 0)
AArch64Cpu.setW(cpu, 1, 64)
AArch64Cpu.setW(cpu, 2, 0)
AArch64Cpu.setW(cpu, 3, 0)
AArch64Cpu.setX(cpu, 4, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZN4FMOD6Studio6System10initializeEijjPv")
emitU32(AArch64Cpu.getW(cpu, 0))

-- Minimal real AudioEngine struct (0x1B0000 B) for real `0x00DC83C4`
local audioEngVa = AArch64Cpu.heapAlloc(cpu, 0x1B0000, 16, true)
local aeVt = SCR + 0x200
AArch64Cpu.storeU64(cpu, audioEngVa, aeVt, 0)
AArch64Cpu.storeU64(cpu, aeVt + 0x50, RVA_PURE_RETURN_ONE, 0)
AArch64Cpu.storeU64(cpu, audioEngVa + 0x1AAC70, sysVa, 0)
AArch64Cpu.storeU32(cpu, audioEngVa + 0x1A4850 + 0x20, f32Bits(1.0)) -- libc++ unordered_map __max_load_factor_ = 1.0f

local bankPathVa = SCR + 0x400
writeCStr(cpu, bankPathVa, "Data/Audio/Master.bank")
local bankListVa = SCR + 0x500
AArch64Cpu.storeU64(cpu, bankListVa, bankPathVa, 0)
local baseDirVa = SCR + 0x540
writeCStr(cpu, baseDirVa, "/data/local/tmp/sky")

-- Stage 1a: Live empty `bin/sky_assets/` fail-closed proof (`0x00DD7198(0,0,0,0)` -> `0x00DC83C4` -> `FMOD_ERR_FILE_NOTFOUND (18)` -> 0 AudioPlayers)
execFn(cpu, RVA_FMOD_INSTALL_IO, 0, 0, 0, 0)
execFn(cpu, RVA_FMOD_LOAD_BANKS, audioEngVa, bankListVa, 1, baseDirVa, 1)
local ret1a = AArch64Cpu.getW(cpu, 0)
assert(ret1a == 1 and fm.failedBankLoadCount == 1 and fm.loadedBankCount == 0)
emitU32(ret1a)
emitU32(fm.failedBankLoadCount)
emitU32(fm.loadedBankCount)
local s1aStream = FmodRecorder.serializeStream(fm)
local s1aSink = Adapter.newHeadlessSink()
local s1aSummary = Adapter.replayAudioStream(s1aStream, s1aSink.sink, nil)
assert(s1aSummary.audioPlayerCount == 0 and s1aSummary.failedBankLoadCount == 1)
emitU32(s1aSummary.audioPlayerCount)
emitU32(s1aSummary.failedBankLoadCount)

-- Stage 1b: Structural test-bank callback round-trip strictly inside `tests/` through real `0x00DC83C4` -> `loadBankCustom` -> all 4 real callbacks (`0x00DD74A8`/`740C`/`71DC`/`745C`)
local testPayload = buildStructuralTestBankPayload()
local ioPos = 0
local ioOpens, ioReads, ioSeeks, ioCloses = 0, 0, 0, 0
AArch64Cpu.registerFunction(cpu, HOST_IO_OPEN, function(c: AArch64Cpu.CpuState)
	ioOpens += 1
	ioPos = 0
	local hOutLo, _ = AArch64Cpu.getX(c, 2)
	AArch64Cpu.storeU64(c, bit32.band(hOutLo, 0xFFFFFFFF), 0xCAFE1001, 0)
	AArch64Cpu.setX(c, 0, #testPayload, 0)
end)
AArch64Cpu.registerFunction(cpu, HOST_IO_CLOSE, function(c: AArch64Cpu.CpuState)
	ioCloses += 1
	AArch64Cpu.setX(c, 0, 0, 0)
end)
AArch64Cpu.registerFunction(cpu, HOST_IO_READ, function(c: AArch64Cpu.CpuState)
	ioReads += 1
	local dstLo, _ = AArch64Cpu.getX(c, 1)
	local req = AArch64Cpu.getW(c, 2)
	local rem = #testPayload - ioPos
	if rem < 0 then rem = 0 end
	local n = math.min(req, rem)
	local dst = bit32.band(dstLo, 0xFFFFFFFF)
	for i = 0, n - 1 do
		AArch64Cpu.storeU8(c, dst + i, string.byte(testPayload, ioPos + i + 1))
	end
	ioPos += n
	AArch64Cpu.setX(c, 0, n, 0)
end)
AArch64Cpu.registerFunction(cpu, HOST_IO_SEEK, function(c: AArch64Cpu.CpuState)
	ioSeeks += 1
	ioPos = AArch64Cpu.getW(c, 1)
	AArch64Cpu.setX(c, 0, 0, 0)
end)

execFn(cpu, RVA_FMOD_INSTALL_IO, HOST_IO_OPEN, HOST_IO_CLOSE, HOST_IO_READ, HOST_IO_SEEK)
execFn(cpu, RVA_FMOD_LOAD_BANKS, audioEngVa, bankListVa, 1, baseDirVa, 1)
local ret1b = AArch64Cpu.getW(cpu, 0)
local asyncBankCnt = AArch64Cpu.loadU32(cpu, audioEngVa + 0x1AE4C8)
assert(ret1b == 1 and fm.loadedBankCount == 1 and asyncBankCnt == 1)
assert(ioOpens == 1 and ioSeeks == 1 and ioReads == 1 and ioCloses == 1)
emitU32(ret1b)
emitU32(ioOpens)
emitU32(ioSeeks)
emitU32(ioReads)
emitU32(ioCloses)
emitU32(fm.loadedBankCount)
emitU32(asyncBankCnt)

-- Play & stop loaded event instance -> serialize `"SKYAUD01"` -> headless RobloxAudioInputAdapter replay
local bankNameVa = SCR + 0x600
local bankOutVa = SCR + 0x640
local edOutVa = SCR + 0x660
local edCntVa = SCR + 0x668
local instOutVa = SCR + 0x670
writeCStr(cpu, bankNameVa, "bank:/Master.test")
AArch64Cpu.setX(cpu, 0, sysVa, 0)
AArch64Cpu.setX(cpu, 1, bankNameVa, 0)
AArch64Cpu.setX(cpu, 2, bankOutVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNK4FMOD6Studio6System7getBankEPKcPPNS0_4BankE")
local loadedBankVa, _ = AArch64Cpu.loadU64(cpu, bankOutVa)
assert(loadedBankVa ~= 0, "Expected loaded Bank from real 0x00DC83C4")

AArch64Cpu.setX(cpu, 0, loadedBankVa, 0)
AArch64Cpu.setX(cpu, 1, edOutVa, 0)
AArch64Cpu.setW(cpu, 2, 1)
AArch64Cpu.setX(cpu, 3, edCntVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNK4FMOD6Studio4Bank12getEventListEPPNS0_16EventDescriptionEiPi")
local edVa, _ = AArch64Cpu.loadU64(cpu, edOutVa)
assert(edVa ~= 0, "Expected loaded EventDescription from real 0x00DC83C4")
local edId = fm.handles[edVa].id

AArch64Cpu.setX(cpu, 0, edVa, 0)
AArch64Cpu.setX(cpu, 1, instOutVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZNK4FMOD6Studio16EventDescription14createInstanceEPPNS0_13EventInstanceE")
local instVa, _ = AArch64Cpu.loadU64(cpu, instOutVa)
AArch64Cpu.setX(cpu, 0, instVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZN4FMOD6Studio13EventInstance5startEv")
AArch64Cpu.setX(cpu, 0, sysVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZN4FMOD6Studio6System6updateEv")
AArch64Cpu.setX(cpu, 0, instVa, 0)
AArch64Cpu.setW(cpu, 1, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZN4FMOD6Studio13EventInstance4stopE21FMOD_STUDIO_STOP_MODE")
AArch64Cpu.setX(cpu, 0, instVa, 0)
PlatformBridge.callSymbol(cpu, plat, "_ZN4FMOD6Studio13EventInstance7releaseEv")

local audStream = FmodRecorder.serializeStream(fm)
emitBuf(audStream)

local unmapSink = Adapter.newHeadlessSink()
local unmapSum = Adapter.replayAudioStream(audStream, unmapSink.sink, nil)
assert(unmapSum.audioPlayerCount == 0 and not unmapSum.customFmodDspAvailable)
emitU32(unmapSum.audioPlayerCount)
emitU32(unmapSink.digestFnv1a)

local mapSink = Adapter.newHeadlessSink()
local mapSum = Adapter.replayAudioStream(audStream, mapSink.sink, { [edId] = "rbxassetid://99900043" })
assert(mapSum.audioPlayerCount == 1 and mapSum.playEventCount == 1 and mapSum.stopEventCount == 1)
emitU32(mapSum.audioPlayerCount)
emitU32(mapSum.playEventCount)
emitU32(mapSum.stopEventCount)
emitU32(mapSink.digestFnv1a)

-- Free AudioEngine temporary buffer so Stage 3a starts with clean baseline heap
AArch64Cpu.heapFree(cpu, audioEngVa, 0)

-- ============================================================================
-- STAGE 2: Real `AInputQueue` (`0x00CE10E8`, `0x00CE0E0C`) & ALL 6 JNI Input Exports
-- ============================================================================
emitTag("STAGE2_REAL_AINPUTQUEUE_AND_JNI_INPUT")
AArch64Cpu.setW(cpu, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "ALooper_prepare")
local looperVa, _ = AArch64Cpu.getX(cpu, 0)
local qVa = AndroidInput.createQueue(inp)

AArch64Cpu.storeU64(cpu, appVa + 0x38, looperVa, 0)
AArch64Cpu.storeU64(cpu, appVa + 0x110, qVa, 0) -- pendingInputQueue
AArch64Cpu.storeU64(cpu, appVa + 0x10, RVA_PURE_RETURN_ONE, 0) -- onInputEvent returns 1 (handled)

-- Real `0x00CE10E8(app, APP_CMD_INPUT_CHANGED=0)` -> `AInputQueue_attachLooper(ALOOPER_ID_INPUT=2)`
execFn(cpu, RVA_PRE_EXEC_CMD, appVa, 0)
local attachedQ, _ = AArch64Cpu.loadU64(cpu, appVa + 0x40)
assert(attachedQ == qVa, "Expected 0x00CE10E8 to attach input queue")
emitU32(1)
emitU32(plat.callCounts["AInputQueue_attachLooper"] or 0)

AndroidInput.enqueueEvent(inp, cpu, qVa, AndroidInput.AINPUT_EVENT_TYPE_MOTION, 0, 0, f32Bits(120.0), f32Bits(240.0), false)
AndroidInput.enqueueEvent(inp, cpu, qVa, AndroidInput.AINPUT_EVENT_TYPE_KEY, 0, 4, 0, 0, true)
AndroidInput.enqueueEvent(inp, cpu, qVa, AndroidInput.AINPUT_EVENT_TYPE_KEY, 1, 4, 0, 0, false)

-- Verify ALooper_pollOnce wakes with ALOOPER_ID_INPUT = 2
AArch64Cpu.setW(cpu, 0, 0)
AArch64Cpu.setX(cpu, 1, SCR + 0x700, 0)
AArch64Cpu.setX(cpu, 2, SCR + 0x704, 0)
AArch64Cpu.setX(cpu, 3, SCR + 0x708, 0)
PlatformBridge.callSymbol(cpu, plat, "ALooper_pollOnce")
local pollId = AArch64Cpu.getW(cpu, 0)
assert(pollId == AndroidInput.ALOOPER_ID_INPUT)
emitU32(pollId)

-- Real `0x00CE0E0C(app)` (`process_input`) drains all 3 queued events
execFn(cpu, RVA_PROCESS_INPUT, appVa)
emitU32(plat.callCounts["AInputQueue_getEvent"] or 0)
emitU32(plat.callCounts["AInputEvent_getType"] or 0)
emitU32(plat.callCounts["AInputQueue_preDispatchEvent"] or 0)
emitU32(plat.callCounts["AInputQueue_finishEvent"] or 0)

-- Real `0x00CE10E8(app, 0)` with pendingInputQueue=0 -> `AInputQueue_detachLooper`
AArch64Cpu.storeU64(cpu, appVa + 0x110, 0, 0)
execFn(cpu, RVA_PRE_EXEC_CMD, appVa, 0)
emitU32(plat.callCounts["AInputQueue_detachLooper"] or 0)

local inpStream = AndroidInput.serializeStream(inp)
emitBuf(inpStream)

-- Pure-Luau `translateHostInput` -> feed real `.dynsym` JNI input exports on REAL `GameApp` + `SkyProgram`
local trTouch = Adapter.translateHostInput({
	inputType = "Touch",
	inputState = "Begin",
	pointerId = 1,
	activePointers = 1,
	x = 320.0,
	y = 200.0,
})
local trStick = Adapter.translateHostInput({
	inputType = "Gamepad1",
	inputState = "Change",
	keyCode = "Thumbstick1",
	pointerId = 0,
	x = 0.0,
	y = 0.0,
	lx = 0.02,
	ly = 0.75,
	rx = -0.5,
	ry = 0.01,
})
emitU32(trTouch.androidAction)
emitU32(trTouch.xBits)
emitU32(trTouch.yBits)
emitU32(trStick.lxBits)
emitU32(trStick.lyBits)

AArch64Cpu.storeU32(cpu, gaVa + 0x17C, 1080) -- display height for Y-inversion
execFnFp(cpu, RVA_JNI_ON_TOUCH, 0, 0, trTouch.codeOrPointer, trTouch.androidAction, 0, 320.0, 200.0)
emitU32(AArch64Cpu.getW(cpu, 0)) -- action 0 -> 1
execFnFp(cpu, RVA_JNI_ON_TOUCH, 0, 0, 1, 2, 0, 340.0, 210.0)
emitU32(AArch64Cpu.getW(cpu, 0)) -- action 2 -> 1
execFnFp(cpu, RVA_JNI_ON_TOUCH, 0, 0, 1, 1, 0, 340.0, 210.0)
emitU32(AArch64Cpu.getW(cpu, 0)) -- action 1 -> 1
execFnFp(cpu, RVA_JNI_ON_TOUCH, 0, 0, 1, 3, 0, 340.0, 210.0)
emitU32(AArch64Cpu.getW(cpu, 0)) -- action 3 -> 1
execFnFp(cpu, RVA_JNI_ON_TOUCH, 0, 0, 1, 4, 0, 340.0, 210.0)
emitU32(AArch64Cpu.getW(cpu, 0)) -- action 4 (OUTSIDE) -> 0 (filtered)
execFnFp(cpu, RVA_JNI_ON_TOUCH, 0, 0, 2, 5, 0, 500.0, 400.0)
emitU32(AArch64Cpu.getW(cpu, 0)) -- action 5 -> 1
execFnFp(cpu, RVA_JNI_ON_TOUCH, 0, 0, 2, 6, 0, 500.0, 400.0)
emitU32(AArch64Cpu.getW(cpu, 0)) -- action 6 -> 1

execFnFp(cpu, RVA_JNI_ON_STICK, 0, 0, 0, 0, 0, 0.02, 0.75, -0.5, 0.01)
execFn(cpu, RVA_JNI_ON_BUTTON, 0, 0, 4, 0, 1) -- source=0, key=4 (BACK) -> 1
emitU32(AArch64Cpu.getW(cpu, 0))
execFn(cpu, RVA_JNI_ON_BUTTON, 0, 0, 96, 1, 1) -- source=1, key=96 (Gamepad A) -> 1
emitU32(AArch64Cpu.getW(cpu, 0))
execFn(cpu, RVA_JNI_ON_BUTTON, 0, 0, 99, 0, 1) -- source=0, key=99 (unmapped) -> 0
emitU32(AArch64Cpu.getW(cpu, 0))
execFn(cpu, RVA_JNI_ON_BACK, 0, 0)
execFn(cpu, RVA_JNI_GAMEPAD_CONN, 0, 0)
execFn(cpu, RVA_JNI_GAMEPAD_DISC, 0, 0)

local foundInputChanged, foundBackLog = false, false
for i = 1, #plat.clockEnv.logRing do
	local m = plat.clockEnv.logRing[i].message
	if containsSub(m, "APP_CMD_INPUT_CHANGED") then foundInputChanged = true end
	if containsSub(m, "onBackPressedNative") then foundBackLog = true end
end
assert(foundInputChanged and foundBackLog)
emitU32(1)
emitU32(plat.clockEnv.logTotalCount)
emitU32(plat.clockEnv.logDigestFnv1a)

-- ============================================================================
-- STAGE 3a: Real `0x02A46E18` `mallinfo` & 32 MiB `JobBarn` OOM Diagnostic
-- ============================================================================
emitTag("STAGE3A_MALLINFO_AND_JOBBARN_32M")
local statsOutVa = SCR + 0x4000
AArch64Cpu.storeU64(cpu, statsOutVa + 0x00, 0, 0)
AArch64Cpu.storeU64(cpu, statsOutVa + 0x10, 0, 0)
execFn(cpu, RVA_MEM_STATS_MALLINFO, statsOutVa)
local uordLo, uordHi = AArch64Cpu.loadU64(cpu, statsOutVa + 0x00)
local ramLo, ramHi = AArch64Cpu.loadU64(cpu, statsOutVa + 0x10)
local hStats = AArch64Cpu.getHeapStats(cpu)
assert(uordLo == hStats.liveBytes and uordHi == 0 and ramLo == 0 and ramHi == 1)
emitU64(uordLo, uordHi)
emitU64(ramLo, ramHi)
emitU32(plat.callCounts["mallinfo"] or 0)

local ok3a, err3a = pcall(function()
	execFn(cpu, RVA_SKYPROGRAM_V10, skyProgVa)
end)
assert(not ok3a, "Expected 32 MiB JobBarn OOM diagnostic pthread_kill trap")
local err3aStr = tostring(err3a)
assert(
	containsSub(err3aStr, "FAIL_CLOSED_GUEST_PTHREAD_KILL_TRAP")
		and containsSub(err3aStr, "sig=20"),
	"Unexpected Stage 3a trap: " .. err3aStr
)
emitU32(1)
emitU32(plat.callCounts["mallinfo"] or 0)
emitU32(plat.callCounts["Entry"] or 0)

local foundCreating3a, foundJobBarn3a, foundLargeAlloc3a = false, false, false
for i = 1, #plat.clockEnv.logRing do
	local m = plat.clockEnv.logRing[i].message
	if containsSub(m, "Creating new Game") then foundCreating3a = true end
	if containsSub(m, "JobBarn using 3 jobs") then foundJobBarn3a = true end
	if containsSub(m, "LargeAlloc failed to allocate 94371840.") and containsSub(m, "/4294967296") then
		foundLargeAlloc3a = true
	end
end
assert(foundCreating3a and foundJobBarn3a and foundLargeAlloc3a)
emitU32(1)
emitU32(plat.clockEnv.logTotalCount)
emitU32(plat.clockEnv.logDigestFnv1a)

-- Release Instance 1 references before allocating 800 MiB Stage 3b arena
cpu1 = nil
plat1 = nil
_vm1 = nil

-- ============================================================================
-- STAGE 3b: Real 800 MiB (`0x80000000`) `Entry` -> Full `JobBarn` (9 Arenas, 735.12 MiB) -> `Game::OnStart`
-- ============================================================================
emitTag("STAGE3B_JOBBARN_800M_TO_GAME_ONSTART")
local cpu2, plat2, _vm2 = buildInstance(HEAP_SIZE_800M, HEAP_BASE_800M)
local _app2, _ga2, skyProg2 = bootstrapGameApp(cpu2, plat2)

local ok3b, err3b = pcall(function()
	execFn(cpu2, RVA_SKYPROGRAM_V10, skyProg2)
end)
assert(not ok3b, "Expected Stage 3b to hit exact next Layer-6 stop boundary PLT<srand>")
local err3bStr = tostring(err3b)
assert(
	containsSub(err3bStr, "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED")
		and containsSub(err3bStr, "sym=srand")
		and containsSub(err3bStr, "0x02C4B630")
		and containsSub(err3bStr, "0x017BE824"),
	"Unexpected Stage 3b stop boundary: " .. err3bStr
)
emitU32(1)
local hStats2 = AArch64Cpu.getHeapStats(cpu2)
assert(hStats2.liveBytes == 770827360 and hStats2.allocCount == 61612)
emitU32(hStats2.liveBytes)
emitU32(hStats2.peakLiveBytes)
emitU32(hStats2.allocCount)
emitU32(plat2.callCounts["Entry"] or 0)
emitU32(plat2.callCounts["mallinfo"] or 0)

local foundCreating3b, foundJobBarn3b = false, false
for i = 1, #plat2.clockEnv.logRing do
	local m = plat2.clockEnv.logRing[i].message
	if containsSub(m, "Creating new Game") then foundCreating3b = true end
	if containsSub(m, "JobBarn using 3 jobs") then foundJobBarn3b = true end
end
assert(foundCreating3b and foundJobBarn3b)
emitU32(1)
emitU32(plat2.clockEnv.logTotalCount)
emitU32(plat2.clockEnv.logDigestFnv1a)

return buffer.fromstring(table.concat(outParts))
