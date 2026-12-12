--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_layer4_window_bringup.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 42 Phase 3 (`G-5`): Real-binary `GameApp::OnInitWindow` (`0x00CF47C0`),
	`SkyProgram` vtable `+0x10` (`0x00CE2AB0` -> `PLT<Entry>` `0x02C4AF30` -> `0x016FA2C0` ->
	`"Creating new Game"` -> `JobBarn` `0x017BFA50` `"JobBarn using 3 jobs"`), and ALL 5 real
	Vulkan dynamic proc-loaders (`volkInitialize` `0x00DC1710`, `volkInitializeCustom` `0x00DBA74C`,
	`volkLoadInstanceOnly` `0x00DBA7DC`, `volkLoadInstance` `0x00DBE078`, and `SwappyVk`
	`0x00D5B140` / `0x00D5B184` / `0x00D5D17C`) under opt-in `enableLayer4 = true`.

	Permanent Scenario B Lock:
	  - Zero manual or synthetic Sky assets (`bin/sky_assets/` == 0 -> fail-closed `-ENOENT`).
	  - `custom_gpu_shaders_available = false` (`[TERBATAS]` explicit classification).
	  - Empty Vulkan render stream -> `0` meshes, `0` images (zero dummy geometry fallback).
	  - Stops cleanly and fail-closed at exact next external boundary inside `JobBarn`:
	    `FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED: sym=mallinfo lib=libc.so plt=0x02C4D290 lr=0x02A46E44`
	    when Sky's `90 MiB` `'System'` static subsystem arena (`715 MiB` total across 9 arenas)
	    exceeds the `32 MiB` sandbox guest heap cap (`posix_memalign` -> `ENOMEM` -> `0x02A46E18`).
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

-- Prior segregated platform bundles + Session 42 Layer-4 Vulkan/Window/Entry bring-up bundle (178 FDEs)
local PlatBatch01 = require("../src/platform/unlocked_layer1_boot_and_vfs/uop_image")
local PlatGameAppInit = require("../src/platform/unlocked_layer2_app_bringup/uop_image")
local PlatBatch02 = require("../src/platform/unlocked_layer2_1p_sky_sweep/bundle")
local PlatL3Decoders = require("../src/platform/unlocked_layer3_asset_decoders/uop_image")
local PlatGameAppRun = require("../src/platform/unlocked_layer3_gameapp_run/uop_image")
local PlatBatch03 = require("../src/platform/unlocked_layer3_1p_sky_sweep/bundle")
local PlatL4Window = require("../src/platform/unlocked_layer4_vulkan_window/uop_image")

local PlatformBridge = require("../src/platform/platform_bridge")
local AndroidWindow = PlatformBridge.AndroidWindow
local VulkanRecorder = PlatformBridge.VulkanRecorder
local RobloxRenderAdapter = PlatformBridge.RobloxRenderAdapter
local JniEnv = PlatformBridge.JniEnv

local ARENA_BASE = 0x60000000
local ARENA_TOTAL = 0x00400000
local SCRATCH_SPAN = 0x00080000
local SP_INIT = 0x603F8000
local HEAP_BASE = 0x68000000
local HEAP_SIZE = 0x02000000 -- 32 MiB

local RVA_INIT_LOGGER = 0x00CE2604
local RVA_GAMEAPP_CTOR = 0x00CF8F58
local RVA_GAMEAPP_INIT = 0x00CF8570
local RVA_WORKER_PUMP = 0x00CF94EC
local RVA_SKYPROGRAM_V10 = 0x00CE2AB0
local RVA_VOLK_INIT = 0x00DC1710
local RVA_VOLK_INIT_CUSTOM = 0x00DBA74C
local RVA_VOLK_LOAD_INSTANCE = 0x00DBE078
local RVA_SWAPPY_INIT = 0x00D5B140
local RVA_SWAPPY_GET_PROC = 0x00D5B184
local RVA_SWAPPY_LOAD_VK = 0x00D5D17C
local RVA_PURE_RETURN_ZERO = 0x02AE86A4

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

local function fnv1aByte(h: number, b: number): number
	local x = bit32.bxor(h, bit32.band(b, 0xFF))
	local lo = bit32.band(x, 0xFFFF) * 16777619
	local hi = bit32.band(bit32.rshift(x, 16) * 16777619, 0xFFFF)
	return bit32.band(lo + hi * 65536, 0xFFFFFFFF)
end

local function fnv1aUpdateU32(h: number, v: number): number
	h = fnv1aByte(h, v)
	h = fnv1aByte(h, bit32.rshift(v, 8))
	h = fnv1aByte(h, bit32.rshift(v, 16))
	h = fnv1aByte(h, bit32.rshift(v, 24))
	return h
end

local function containsSub(hay: string, needle: string): boolean
	return string.find(hay, needle, 1, true) ~= nil
end

local mem = Memory.createLinear(ARENA_TOTAL, 0, SP_INIT - ARENA_BASE)
local cpu = AArch64Cpu.create(mem, SP_INIT, 0, ARENA_BASE)
AArch64Cpu.enableHeap(cpu, HEAP_SIZE, HEAP_BASE)
AArch64Cpu.ensureNothrowMounted(cpu)

-- Mount Tier-1 AOT core pages & functions first (identical pattern to Unified v10)
CoreV4.mountElfPages(cpu)
CoreV7.mountElfPages(cpu)
CoreV10.mountElfPages(cpu)
CoreS42.mountElfPages(cpu)
CoreS43.mountElfPages(cpu)
CoreS46.mountElfPages(cpu)
CoreS47.mountElfPages(cpu)

CoreV4.registerFunctions(cpu)
CoreV7.registerFunctions(cpu)
CoreV10.registerFunctions(cpu)
CoreS42.registerAll(cpu)
CoreS43.registerAll(cpu)
CoreS46.registerAll(cpu)
CoreS47.registerAll(cpu)
LibmBionic.ensureMounted(cpu)

local vm = UopVm.create(60000000)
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

UopVm.mountImagesBatch(vm, cpu, allColdImages, true)
assert(vm.elfPageConflicts == 0, "Expected 0 ELF page conflicts, got " .. tostring(vm.elfPageConflicts))
-- Synchronize PT_LOAD[3] RW segment (`0x02DFA000..0x037CA000`: `.data` + `.bss`) permissions with Unicorn's
-- `UC_PROT_READ | UC_PROT_WRITE` mapping (pure-core read-only slices mark untouched `.bss` pages readOnly=true)
-- and zero-map any unmounted `.bss` pages (`0x03087000..0x037C9FFF`) while keeping all `.rodata`/`.data.rel.ro` RO!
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
			SKY_BUILD_ACCESS_KEY = "TEST_KEY_S42",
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
local awSt = plat.androidWindow
local vkSt = plat.vulkan
assert(jniSt ~= nil and awSt ~= nil and vkSt ~= nil, "Layer-4 subsystems must be active")
JniEnv.initActivityStruct(cpu, jniSt)

buffer.fill(mem.buf, 0, 0, SCRATCH_SPAN)

local function execFn(rva: number, a0: number?, a1: number?, a2: number?): (boolean, string)
	AArch64Cpu.resetRegisters(cpu, SP_INIT, 0)
	AArch64Cpu.setX(cpu, 30, 0x7FFF0000, 0)
	if a0 ~= nil then
		AArch64Cpu.setX(cpu, 0, bit32.band(a0, 0xFFFFFFFF), 0)
	end
	if a1 ~= nil then
		AArch64Cpu.setX(cpu, 1, bit32.band(a1, 0xFFFFFFFF), 0)
	end
	if a2 ~= nil then
		AArch64Cpu.setX(cpu, 2, bit32.band(a2, 0xFFFFFFFF), 0)
	end
	local fn = cpu.fnTable[rva]
	local ok, err = pcall(function()
		if fn ~= nil then
			fn(cpu)
		else
			UopVm.execute(vm, cpu, rva, 60000000)
		end
	end)
	return ok, if ok then "" else tostring(err)
end

-- =============================================================================
-- STAGE 1: Opt-In Layer-4 Counts, All 800/800 `.init_array` Ctors & GameApp::Init
-- =============================================================================
emitTag("STAGE1_INIT_ARRAY_AND_GAMEAPP")
assert(plat.implementedPltBoundCount == 221 and plat.failClosedPltBoundCount == 552, "Expected 221/552 Layer-4 PLTs")
assert(jniSt.implementedSlotsCount == 22 and jniSt.failClosedSlotsCount == 234, "Expected 22/234 Layer-4 JNI slots")
emitU32(plat.implementedPltBoundCount)
emitU32(plat.failClosedPltBoundCount)
emitU32(jniSt.implementedSlotsCount)
emitU32(jniSt.failClosedSlotsCount)

local initOkCount = 0
for i = 1, #INIT_ARRAY_RVAS do
	local ok, err = execFn(INIT_ARRAY_RVAS[i])
	assert(ok, string.format(".init_array[%d] (0x%08X) failed: %s", i, INIT_ARRAY_RVAS[i], err))
	initOkCount += 1
end
assert(initOkCount == 800, "Expected 800 .init_array executions")
emitU32(initOkCount)

local v520Lo, _ = AArch64Cpu.loadU64(cpu, 0x0362D520)
local v0d0Lo, _ = AArch64Cpu.loadU64(cpu, 0x0362E0D0)
local v210Lo, _ = AArch64Cpu.loadU64(cpu, 0x033A6210)
assert(v520Lo == 0x0362D4F8 and v0d0Lo == 0x0362E0A8 and v210Lo == 0x033A61E8, "Expected core static singletons")
emitU32(v520Lo)
emitU32(v0d0Lo)
emitU32(v210Lo)

local okLog, errLog = execFn(RVA_INIT_LOGGER)
assert(okLog, "InitLogger failed: " .. errLog)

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
AArch64Cpu.setX(cpu, 1, 0, 0)
PlatformBridge.callSymbol(cpu, plat, "pipe")
local rfd = AArch64Cpu.loadU32(cpu, pipeVa)
local wfd = AArch64Cpu.loadU32(cpu, pipeVa + 4)
AArch64Cpu.storeU32(cpu, appVa + 0xC0, rfd)
AArch64Cpu.storeU32(cpu, appVa + 0xC4, wfd)

local okCtor, errCtor = execFn(RVA_GAMEAPP_CTOR, gaVa)
assert(okCtor, "GameApp::GameApp failed: " .. errCtor)
local okInit, errInit = execFn(RVA_GAMEAPP_INIT, gaVa, appVa)
assert(okInit, "GameApp::Init failed: " .. errInit)
local skyProgVa, _ = AArch64Cpu.loadU64(cpu, gaVa + 0x18)
assert(skyProgVa ~= 0, "Expected non-NULL SkyProgram*")
emitU32(if skyProgVa ~= 0 then 1 else 0)

-- =============================================================================
-- STAGE 2: SkyProgram::v10 -> PLT<Entry> -> 0x016FA2C0 -> "Creating new Game" -> JobBarn
-- =============================================================================
emitTag("STAGE2_ENTRY_AND_JOBBARN")
local okV10, errV10 = execFn(RVA_SKYPROGRAM_V10, skyProgVa)
assert(not okV10, "Expected fail-closed PLT<mallinfo> stop inside JobBarn")
assert(
	containsSub(errV10, "FAIL_CLOSED_TERBATAS_PLT_UNIMPLEMENTED")
		and containsSub(errV10, "sym=mallinfo")
		and containsSub(errV10, "0x02C4D290")
		and containsSub(errV10, "0x02A46E44"),
	"Unexpected Stage 2 stop boundary: " .. errV10
)
emitU32(1)
emitU32(plat.callCounts["Entry"] or 0)
assert((plat.callCounts["Entry"] or 0) == 1, "Expected 1 PLT<Entry> forwarding call")
local nonNullMgrs = 0
for i = 0, 9 do
	local pLo, _ = AArch64Cpu.loadU64(cpu, skyProgVa + 0xB50 + i * 8)
	if pLo ~= 0 then
		nonNullMgrs += 1
	end
end
assert(nonNullMgrs == 10, "Expected 10 initialized SkyProgram sub-managers")
emitU32(nonNullMgrs)

local foundCreating = false
local foundJobBarn = false
for i = 1, #plat.clockEnv.logRing do
	local msg = plat.clockEnv.logRing[i].message
	if containsSub(msg, "Creating new Game") then
		foundCreating = true
	end
	if containsSub(msg, "JobBarn using 3 jobs") then
		foundJobBarn = true
	end
end
assert(foundCreating and foundJobBarn, "Expected real 'Creating new Game' and 'JobBarn using 3 jobs' logs")
emitU32(if foundCreating then 1 else 0)
emitU32(if foundJobBarn then 1 else 0)
emitU32(plat.clockEnv.logTotalCount)
emitU32(plat.clockEnv.logDigestFnv1a)

-- =============================================================================
-- STAGE 3: GameApp::OnInitWindow (1920x1080) -> OnResize -> 0x00D18370 -> [GameApp+0x16A]=1
-- =============================================================================
emitTag("STAGE3_ONINITWINDOW_ONRESIZE")
local rendVa = ARENA_BASE + 0x3000
local rendVt = ARENA_BASE + 0x3100
AArch64Cpu.storeU64(cpu, rendVa, rendVt, 0)
for slot = 0, 0x1F8, 8 do
	AArch64Cpu.storeU64(cpu, rendVt + slot, RVA_PURE_RETURN_ZERO, 0)
end
AArch64Cpu.storeU64(cpu, gaVa + 0x10, rendVa, 0)

local winVa = AndroidWindow.createWindow(awSt, 1920, 1080, 1)
AArch64Cpu.storeU64(cpu, appVa + 0x48, winVa, 0)
local workerMgrVa, _ = AArch64Cpu.loadU64(cpu, gaVa + 0x20)
AArch64Cpu.storeU32(cpu, workerMgrVa + 8, 0)
AArch64Cpu.storeU32(cpu, workerMgrVa + 16, 1) -- APP_CMD_INIT_WINDOW
AArch64Cpu.storeU32(cpu, workerMgrVa + 4, 0)
AArch64Cpu.storeU32(cpu, workerMgrVa + 0, 1)

local okWin, errWin = execFn(RVA_WORKER_PUMP, workerMgrVa, gaVa)
assert(okWin, "OnInitWindow/OnResize failed: " .. errWin)

local wStored = AArch64Cpu.loadU32(cpu, gaVa + 0x178)
local hStored = AArch64Cpu.loadU32(cpu, gaVa + 0x17C)
local flag16a = AArch64Cpu.loadU8(cpu, gaVa + 0x16A)
assert(wStored == 1920 and hStored == 1080 and flag16a == 1, "Expected 1920x1080 and windowReady=1")
emitU32(wStored)
emitU32(hStored)
emitU32(flag16a)
emitU32(plat.callCounts["ANativeWindow_getWidth"] or 0)
emitU32(plat.callCounts["ANativeWindow_getHeight"] or 0)

-- Read exact DisplayInfo metrics populated by 0x00D18370 via SkyProgram::vt[+0x90] (0x00CE3704)
local okDinfo, errDinfo = execFn(0x00CE3704, skyProgVa)
assert(okDinfo, "SkyProgram::vt[+0x90] failed: " .. errDinfo)
local dinfoVa, _ = AArch64Cpu.getX(cpu, 0)
assert(dinfoVa ~= 0, "Expected non-NULL DisplayInfo*")
emitU32(AArch64Cpu.loadU32(cpu, dinfoVa + 0x114)) -- 1920.0f bits
emitU32(AArch64Cpu.loadU32(cpu, dinfoVa + 0x118)) -- 1080.0f bits
emitU32(AArch64Cpu.loadU32(cpu, dinfoVa + 0x120)) -- xdpi 420.0f bits
emitU32(AArch64Cpu.loadU32(cpu, dinfoVa + 0x124)) -- ydpi 420.0f bits
emitU32(AArch64Cpu.loadU32(cpu, dinfoVa + 0x128)) -- aspect 1920/1080 bits
emitU32(AArch64Cpu.loadU32(cpu, dinfoVa + 0x134)) -- density 2.625f bits
emitU32(AArch64Cpu.loadU32(cpu, dinfoVa + 0xB44)) -- isTablet (0)

local foundResize = false
for i = 1, #plat.clockEnv.logRing do
	if containsSub(plat.clockEnv.logRing[i].message, "Resize: w:1920 h:1080") then
		foundResize = true
	end
end
assert(foundResize, "Expected real 'Resize: w:1920 h:1080' log")
emitU32(if foundResize then 1 else 0)
emitU32(#jniSt.jniEvents)
for i = 1, #jniSt.jniEvents do
	emitBytes(jniSt.jniEvents[i])
end
emitU32(jniSt.jniEventDigestFnv1a)
emitU32(plat.clockEnv.logTotalCount)
emitU32(plat.clockEnv.logDigestFnv1a)

-- =============================================================================
-- STAGE 4: All 5 Real Vulkan Dynamic Proc-Loaders (`volk` + `SwappyVk`) & Zero-Dummy Check
-- =============================================================================
emitTag("STAGE4_VULKAN_LOADERS")
local okV1, errV1 = execFn(RVA_VOLK_INIT)
assert(okV1, "volkInitialize failed: " .. errV1)
local v1Ret = AArch64Cpu.getW(cpu, 0)
assert(v1Ret == 0, "Expected volkInitialize == VK_SUCCESS (0)")
emitU32(v1Ret)

local getIpaVa, _ = AArch64Cpu.loadU64(cpu, 0x0309DB38)
assert(getIpaVa ~= 0, "Expected populated g_vkGetInstanceProcAddr")
local okV2, errV2 = execFn(RVA_VOLK_INIT_CUSTOM, getIpaVa)
assert(okV2, "volkInitializeCustom failed: " .. errV2)

local createInstVa, _ = AArch64Cpu.loadU64(cpu, 0x0309DB48)
assert(createInstVa ~= 0, "Expected populated g_vkCreateInstance")
local okCi, errCi = execFn(createInstVa, ARENA_BASE + 0x5000, 0, ARENA_BASE + 0x5100)
assert(okCi, "vkCreateInstance failed: " .. errCi)
local instVa, _ = AArch64Cpu.loadU64(cpu, ARENA_BASE + 0x5100)
assert(instVa ~= 0, "Expected live VkInstance handle")
emitU32(instVa)

-- Real volkLoadInstance (0x00DBE078) internally calls volkLoadInstanceOnly (0x00DBA7DC) + 495 device proc queries
local okV3, errV3 = execFn(RVA_VOLK_LOAD_INSTANCE, instVa)
assert(okV3, "volkLoadInstance failed: " .. errV3)

local nzVolk = 0
local volkHash = 0x811C9DC5
for off = 0, 0x15F8, 8 do
	local pLo, pHi = AArch64Cpu.loadU64(cpu, 0x0309DB38 + off)
	if pLo ~= 0 or pHi ~= 0 then
		nzVolk += 1
	end
	volkHash = fnv1aUpdateU32(volkHash, pLo)
	volkHash = fnv1aUpdateU32(volkHash, pHi)
end
assert(nzVolk == 121, "Expected 121 populated volk proc pointers, got " .. tostring(nzVolk))
emitU32(nzVolk)
emitU32(volkHash)

-- Real SwappyVk loader (0x00D5B140 Init + 0x00D5B184 GetProcAddr + 0x00D5D17C LoadVulkanFunctions)
local okSw1, errSw1 = execFn(RVA_SWAPPY_INIT)
assert(okSw1, "SwappyVk Init failed: " .. errSw1)
local provVa = ARENA_BASE + 0x5200
AArch64Cpu.storeU64(cpu, provVa + 8, RVA_SWAPPY_GET_PROC, 0)
local okSw2, errSw2 = execFn(RVA_SWAPPY_LOAD_VK, provVa)
assert(okSw2, "swappy::LoadVulkanFunctions failed: " .. errSw2)
emitU32(plat.callCounts["dlopen"] or 0)
emitU32(plat.callCounts["dlsym"] or 0)

-- Serialize recorded Vulkan command stream ("SKYVK001") & confirm zero-dummy-geometry adapter invariant
local vkStream = VulkanRecorder.serializeStream(vkSt)
emitBytes(buffer.tostring(vkStream))
local frameInput = VulkanRecorder.extractFrameInput(vkSt)
local hs = RobloxRenderAdapter.newHeadlessSink()
RobloxRenderAdapter.translateFrame(hs.sink, frameInput)
assert(hs.meshCount == 0 and hs.imageCount == 0, "Expected 0 meshes and 0 images on empty draw stream")
assert(not RobloxRenderAdapter.CUSTOM_GPU_SHADERS_AVAILABLE)
emitU32(hs.meshCount)
emitU32(hs.imageCount)
emitU32(hs.drawBatchCount)
emitU32(if RobloxRenderAdapter.CUSTOM_GPU_SHADERS_AVAILABLE then 1 else 0)
emitBytes(RobloxRenderAdapter.SHADER_CLASSIFICATION)

local joined = table.concat(outParts)
local outBuf = buffer.create(#joined)
buffer.writestring(outBuf, 0, joined)
return outBuf
