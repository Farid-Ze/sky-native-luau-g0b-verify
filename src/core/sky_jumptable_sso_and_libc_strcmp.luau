--!strict
--!native
--!optimize 2

--[[
	src/core/sky_jumptable_sso_and_libc_strcmp.luau
	[EKSAK 1:1] Clean-room deterministic Luau reconstruction of Slice #8
	(`SLICE_08_SKY_JUMPTABLE_SSO_AND_LIBC_STRCMP`) from `bin/libBootloader.so`
	(Sky: Children of the Light 0.35.2, ELF64 AArch64, Android API 26 / Clang 19.0.1).

	Two authentic Sky 0.35.2 subsystems proving four compiler/ABI pillars:
	  1. `getPersonalityTypeName_011855C8` (`0x011855C8..0x01185720`, 344 B, 86 insns, FDE `0x0080855C`, 0 PLT):
	     - Real `.rodata` 16-byte switch jump table @ `0x005AD1E0` + `BR X11` dispatch (`0x011855F4`).
	     - AAPCS64 indirect struct return (`sret` pointer in `X8`).
	     - Android NDK `libc++` 24-byte short-string SSO layout (`[+0]=0x2A`, overlapping `LDR Q0` +
	       `LDUR X10 [+13]` -> `STUR Q0 [+1]` + `STUR X10 [+14]`, `[+22]=0`, `[+23]` untouched;
	       invalid enum `STRH WZR, [X8]` writing `[+0..+1]=0` and leaving `[+2..+23]` untouched).
	  2. `parseAccountServiceEnum_00F12F7C` (`0x00F12F7C..0x00F13714`, 1,944 B, 486 insns, FDE `0x007AEB88`):
	     - 54-entry Sky Account Service endpoint enum parser (`0='invalid'` .. `53='reward_rotations'`).
	     - Invokes `LibcPure.strcmp` in exact binary short-circuit dispatch order (`54` `.plt` call sites
	       to `strcmp@plt` @ `0x02C4AF00`).
]]

local Memory = require("../vm/memory")
local Neon128 = require("../vm/neon128")
local ElfImage = require("../vm/elf_image")
local LibcPure = require("../vm/libc_pure")

type LinearMemory = Memory.LinearMemory

export type Slice08RodataLayout = {
	jtAddr: number,
	personalityAddrs: { number },
	caseAddrByTargetRva: { [number]: number },
	serviceStrAddrs: { number },
	totalMountedBytes: number,
}

type PersonalityCaseSpec = {
	targetRva: number,
	strRva: number,
	text: string,
}

type ServiceEndpointSpec = {
	enumVal: number,
	strRva: number,
	text: string,
}

-- Programmatically extracted from `bin/libBootloader.so` `.rodata` @ `0x005AD1E0..0x005AD1F0`
-- (SHA-256: 22D61A45DBCC7162A4BB200806D007C608E1D75C734467C9A1A61AE5FAB3EDD9)
local RODATA_JUMPTABLE_005AD1E0_U32: { number } = {
	0x20182800,
	0x24342C0C,
	0x0838143C,
	0x1C043010,
}

local SWITCH_BASE_RVA: number = 0x011855F8

-- Programmatically extracted 16 MBTI personality `.rodata` C-strings (each exact 21 chars + NUL = 22 B)
-- Concatenated NUL-terminated SHA-256: 8C9003CBBEDAB6434B65547B0B75BC06ED6A2C91999FEE819835E33489F241D7
local PERSONALITY_CASES: { PersonalityCaseSpec } = {
	{ targetRva = 0x011855F8, strRva = 0x0056096D, text = "personality_istj_name" },
	{ targetRva = 0x01185608, strRva = 0x0055670A, text = "personality_infp_name" },
	{ targetRva = 0x01185618, strRva = 0x005566F4, text = "personality_entp_name" },
	{ targetRva = 0x01185628, strRva = 0x004B319C, text = "personality_isfj_name" },
	{ targetRva = 0x01185638, strRva = 0x00504C1F, text = "personality_isfp_name" },
	{ targetRva = 0x01185648, strRva = 0x00589E1F, text = "personality_estp_name" },
	{ targetRva = 0x01185658, strRva = 0x00593C33, text = "personality_intj_name" },
	{ targetRva = 0x01185668, strRva = 0x00523C93, text = "personality_enfp_name" },
	{ targetRva = 0x01185678, strRva = 0x0045825B, text = "personality_entj_name" },
	{ targetRva = 0x01185688, strRva = 0x004A931A, text = "personality_enfj_name" },
	{ targetRva = 0x01185698, strRva = 0x0057F888, text = "personality_estj_name" },
	{ targetRva = 0x011856A8, strRva = 0x00504C09, text = "personality_esfj_name" },
	{ targetRva = 0x011856B8, strRva = 0x00494254, text = "personality_esfp_name" },
	{ targetRva = 0x011856C8, strRva = 0x0054C22D, text = "personality_infj_name" },
	{ targetRva = 0x011856D8, strRva = 0x004B31C8, text = "personality_intp_name" },
	{ targetRva = 0x011856E8, strRva = 0x004B31B2, text = "personality_istp_name" },
}

-- Programmatically extracted 54 Sky Account Service endpoint `.rodata` C-strings (total 790 B incl. NULs)
-- Concatenated NUL-terminated SHA-256: D642D1FBD5662329207CA0CEF29DD07B988525DE93D95F8F13DB74BC31FEEFA3
local ACCOUNT_SERVICE_ENDPOINTS: { ServiceEndpointSpec } = {
	{ enumVal = 0, strRva = 0x0058710A, text = "invalid" },
	{ enumVal = 1, strRva = 0x00587220, text = "achievements" },
	{ enumVal = 2, strRva = 0x00572C01, text = "achievement_defs" },
	{ enumVal = 3, strRva = 0x004D8B0A, text = "achievement_stats" },
	{ enumVal = 4, strRva = 0x00474220, text = "achievement_stats_tracking" },
	{ enumVal = 5, strRva = 0x004BA7A6, text = "set_app_badge_number" },
	{ enumVal = 6, strRva = 0x00587400, text = "set_blocked_friends" },
	{ enumVal = 7, strRva = 0x0055E525, text = "get_buff_defs" },
	{ enumVal = 8, strRva = 0x00455ADA, text = "get_buffs" },
	{ enumVal = 9, strRva = 0x00567B08, text = "checkpoints" },
	{ enumVal = 10, strRva = 0x00553F32, text = "collectibles" },
	{ enumVal = 11, strRva = 0x00469FBD, text = "get_consumable_defs" },
	{ enumVal = 12, strRva = 0x00469FD1, text = "get_consumables" },
	{ enumVal = 13, strRva = 0x0047DAEE, text = "currency" },
	{ enumVal = 14, strRva = 0x0055E533, text = "daily_quests" },
	{ enumVal = 15, strRva = 0x00502905, text = "device_capabilities" },
	{ enumVal = 16, strRva = 0x00535FAD, text = "event_currency_defs" },
	{ enumVal = 17, strRva = 0x004B0BF9, text = "event_schedule" },
	{ enumVal = 18, strRva = 0x005918EC, text = "external_account_friends" },
	{ enumVal = 19, strRva = 0x00535FC1, text = "free_gifts" },
	{ enumVal = 20, strRva = 0x004A6BC6, text = "set_friends" },
	{ enumVal = 21, strRva = 0x0052B73C, text = "set_friend_statues" },
	{ enumVal = 22, strRva = 0x00591862, text = "online_friends" },
	{ enumVal = 23, strRva = 0x00460063, text = "forge_rates" },
	{ enumVal = 24, strRva = 0x0045FF50, text = "generic_shop_defs" },
	{ enumVal = 25, strRva = 0x004CEE11, text = "gift_messages" },
	{ enumVal = 26, strRva = 0x004E3432, text = "iap_list" },
	{ enumVal = 27, strRva = 0x0047DDC4, text = "messages" },
	{ enumVal = 28, strRva = 0x00540260, text = "invite_list" },
	{ enumVal = 29, strRva = 0x004D8F28, text = "local_notifications" },
	{ enumVal = 30, strRva = 0x004BAA5D, text = "get_lootboxes" },
	{ enumVal = 31, strRva = 0x005028A8, text = "get_map_defs" },
	{ enumVal = 32, strRva = 0x00491DC2, text = "questionnaires" },
	{ enumVal = 33, strRva = 0x0057D507, text = "radiance_spawn_defs" },
	{ enumVal = 34, strRva = 0x004745C2, text = "set_rank" },
	{ enumVal = 35, strRva = 0x00455E6F, text = "relationship_defs" },
	{ enumVal = 36, strRva = 0x0055E429, text = "serendipity_matches" },
	{ enumVal = 37, strRva = 0x00455F24, text = "get_shop" },
	{ enumVal = 38, strRva = 0x0055E540, text = "spirit_shops" },
	{ enumVal = 39, strRva = 0x00460110, text = "get_star_tag_defs" },
	{ enumVal = 40, strRva = 0x00549D2C, text = "status_unlocks" },
	{ enumVal = 41, strRva = 0x00455EA9, text = "unlocks" },
	{ enumVal = 42, strRva = 0x0047457B, text = "userdata" },
	{ enumVal = 43, strRva = 0x004BAAEC, text = "video_defs" },
	{ enumVal = 44, strRva = 0x0046A2C1, text = "wing_buffs" },
	{ enumVal = 45, strRva = 0x004B0C49, text = "set_world_quests" },
	{ enumVal = 46, strRva = 0x00591A5C, text = "infractions" },
	{ enumVal = 47, strRva = 0x00521613, text = "quest_defs" },
	{ enumVal = 48, strRva = 0x00553F82, text = "trust_groups" },
	{ enumVal = 49, strRva = 0x0050C463, text = "trust_activities" },
	{ enumVal = 50, strRva = 0x0055E54D, text = "trust_tiers" },
	{ enumVal = 51, strRva = 0x0054026C, text = "leaderboards" },
	{ enumVal = 52, strRva = 0x004F83C2, text = "aggregations" },
	{ enumVal = 53, strRva = 0x00587669, text = "reward_rotations" },
}

local SkySlice08 = {}

-- Mounts all Slice #8 `.rodata` tables contiguously into `mem` starting at `baseOff`:
--   [+0 .. +15]       : 16-byte switch jump table (`0x005AD1E0`)
--   [+16 .. +367]     : 16 NUL-terminated MBTI personality strings (16 * 22 = 352 B)
--   [+368 .. +1157]   : 54 NUL-terminated Sky Account Service endpoint strings (790 B)
-- Total mounted `.rodata` span = 1,158 bytes.
function SkySlice08.mountRodata(mem: LinearMemory, baseOff: number): Slice08RodataLayout
	local cursor: number = baseOff
	local jtAddr: number = cursor
	cursor += ElfImage.mountU32Words(mem, cursor, RODATA_JUMPTABLE_005AD1E0_U32)

	local personalityAddrs: { number } = table.create(#PERSONALITY_CASES)
	local caseAddrByTargetRva: { [number]: number } = {}
	for i = 1, #PERSONALITY_CASES do
		local spec: PersonalityCaseSpec = PERSONALITY_CASES[i]
		local rawStr: buffer = buffer.fromstring(spec.text .. "\0")
		local addr: number = cursor
		cursor += ElfImage.mountBuffer(mem, cursor, rawStr)
		personalityAddrs[i] = addr
		caseAddrByTargetRva[spec.targetRva] = addr
	end

	local serviceStrAddrs: { number } = table.create(#ACCOUNT_SERVICE_ENDPOINTS)
	for i = 1, #ACCOUNT_SERVICE_ENDPOINTS do
		local spec: ServiceEndpointSpec = ACCOUNT_SERVICE_ENDPOINTS[i]
		local rawStr: buffer = buffer.fromstring(spec.text .. "\0")
		local addr: number = cursor
		cursor += ElfImage.mountBuffer(mem, cursor, rawStr)
		serviceStrAddrs[i] = addr
	end

	return {
		jtAddr = jtAddr,
		personalityAddrs = personalityAddrs,
		caseAddrByTargetRva = caseAddrByTargetRva,
		serviceStrAddrs = serviceStrAddrs,
		totalMountedBytes = cursor - baseOff,
	}
end

-- Exact 1:1 lift of `0x011855C8..0x01185720` (`getPersonalityTypeName_011855C8`).
-- AAPCS64 signature: `std::string /*X8 sret*/ getPersonalityTypeName(uint8_t enumByte /*W0*/)`
function SkySlice08.getPersonalityTypeName_011855C8(
	mem: LinearMemory,
	layout: Slice08RodataLayout,
	enumU32: number,
	sretOutAddr: number
)
	local buf: buffer = mem.buf
	-- 0x011855D0..0x011855DC: and w9, w0, #0xff; sub w9, w9, #1; cmp w9, #0xf; b.hi #0x1185714
	local rawByte: number = bit32.band(enumU32, 0xFF)
	local idx: number = rawByte - 1
	if idx < 0 or idx > 15 then
		-- 0x01185714: strh wzr, [x8] -> writes 0x0000 to [sret+0..+1], leaving [sret+2..+23] untouched
		buffer.writeu16(buf, sretOutAddr, 0)
		return
	end

	-- 0x011855E0..0x011855F4: table-driven `.rodata` jump-table read + `BR X11` dispatch
	local jtByte: number = buffer.readu8(buf, layout.jtAddr + idx)
	local targetRva: number = SWITCH_BASE_RVA + bit32.lshift(jtByte, 2)
	local srcAddr: number? = layout.caseAddrByTargetRva[targetRva]
	if srcAddr == nil then
		error("Invalid jump-table target RVA in getPersonalityTypeName_011855C8")
	end

	-- 0x011855F8..0x01185708: w9 = 0x2A (21 << 1), overlapping 16B + 8B unaligned copy into 24-byte SSO struct
	local q0 = Neon128.loadQ128(mem, srcAddr) -- 0x011856F4: ldr q0, [x10]
	local tailLo: number, tailHi: number = Memory.readu64(buf, srcAddr + 13) -- 0x011856F8: ldur x10, [x10, #0xd]

	buffer.writeu8(buf, sretOutAddr, 0x2A) -- 0x011856FC: strb w9, [x8]
	Neon128.storeQ128(mem, sretOutAddr + 1, q0) -- 0x01185700: stur q0, [x8, #1]
	Memory.writeu64(buf, sretOutAddr + 14, tailLo, tailHi) -- 0x01185704: stur x10, [x8, #0xe]
	buffer.writeu8(buf, sretOutAddr + 22, 0) -- 0x01185708: strb wzr, [x8, #0x16] ([sret+23] untouched)
end

-- Exact 1:1 lift of `0x00F12F7C..0x00F13714` (`parseAccountServiceEnum_00F12F7C`).
-- AAPCS64 signature: `uint32_t /*W0*/ parseAccountServiceEnum(const char *s /*X0*/)`
-- Returns `(enumValU32, strcmpCallCount)` preserving exact 54-step short-circuit `.plt` dispatch order.
function SkySlice08.parseAccountServiceEnum_00F12F7C(
	mem: LinearMemory,
	layout: Slice08RodataLayout,
	inputStrAddr: number
): (number, number)
	local addrs: { number } = layout.serviceStrAddrs
	local nEntries: number = #addrs -- 54
	for i = 1, nEntries - 1 do
		if LibcPure.strcmp(mem, inputStrAddr, addrs[i]) == 0 then
			return i - 1, i
		end
	end
	-- Final entry (index 54, enum 53 = "reward_rotations"): mov w8, #0x35; cmp w0, #0; csel w0, w8, wzr, eq
	local lastCmp: number = LibcPure.strcmp(mem, inputStrAddr, addrs[nEntries])
	return (if lastCmp == 0 then 53 else 0), nEntries
end

return SkySlice08
