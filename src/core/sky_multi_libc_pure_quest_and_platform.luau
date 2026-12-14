--!strict
--!native
--!optimize 2

--[[
	src/core/sky_multi_libc_pure_quest_and_platform.luau
	Session-12 Clean-Room Deterministic Reconstruction of Sky 0.35.2 First-Party
	Multi-`libc_pure` HLE & Dual SSO/Heap `std::string` Quest/Platform/Emote Module:
	  Slice #17 (`SLICE_17_SKY_MULTI_LIBC_PURE_QUEST_AND_PLATFORM`,
	             domain: `SHOP_QUEST_ACCOUNT_PLATFORM_AND_EMOTE_PROTOCOL`)

	Source Binary: `bin/libBootloader.so` (ELF64 AArch64, Android API 26 / NDK r28c, Clang 19.0.1)
	Combined 3-FDE Module (872 B, 218 insns, 4 distinct `libc_pure` PLT symbols:
	`strncmp@plt` `0x02C4B430`, `strcmp@plt` `0x02C4AF00`, `memcmp@plt` `0x02C4B340`, `strlen@plt` `0x02C4AE40`):
	  1. `checkShopQuestLocationGate_0203ABAC`   (`0x0203ABAC..0x0203ACC0`, 276 B, 69 insns, FDE `0x00B1F0BC`)
	  2. `parseExternalAccountPlatform_00ED3234` (`0x00ED3234..0x00ED339C`, 360 B, 90 insns, FDE `0x00794F94`)
	  3. `matchEmoteSuffixBearhug_0203C4DC`      (`0x0203C4DC..0x0203C5C8`, 236 B, 59 insns, FDE `0x00B1F68C`)

	Mounted `.rodata` Strings (12 unique NUL-terminated ASCII strings = 128 B via `ElfImage`):
	  `"CandleSpace"`, `"MainStreet"`, `"MainStreet_ShopSpells"`, `"questfortunelove"`,
	  `"questap15"`, `"questap20"`, `"None"`, `"STARMember"`, `"Facebook"`, `"Nintendo"`,
	  `"hug"`, `"bearhug"`.

	Classification: [EKSAK 1:1] (exact Android libc++ 24-byte short-SSO & heap long-string decoding,
	exact unsigned-char `LibcPure.{memcmp, strncmp, strlen, strcmp}` with 1:1 call-count parity).
]]

local Memory = require("../vm/memory")
local ElfImage = require("../vm/elf_image")
local LibcPure = require("../vm/libc_pure")

export type LinearMemory = Memory.LinearMemory

export type HleCounts = {
	strcmp: number,
	strncmp: number,
	memcmp: number,
	strlen: number,
}

export type RodataLayout = {
	baseAddr: number,
	candleSpaceAddr: number,
	mainStreetAddr: number,
	mainStreetShopSpellsAddr: number,
	questFortuneLoveAddr: number,
	questAp15Addr: number,
	questAp20Addr: number,
	noneAddr: number,
	starMemberAddr: number,
	facebookAddr: number,
	nintendoAddr: number,
	hugAddr: number,
	bearhugAddr: number,
	totalMountedBytes: number,
}

local RODATA_STRINGS: { string } = {
	"CandleSpace",
	"MainStreet",
	"MainStreet_ShopSpells",
	"questfortunelove",
	"questap15",
	"questap20",
	"None",
	"STARMember",
	"Facebook",
	"Nintendo",
	"hug",
	"bearhug",
}

local SkyMultiLibc = {}
SkyMultiLibc.RODATA_TOTAL_BYTES = 128

function SkyMultiLibc.createHleCounts(): HleCounts
	return {
		strcmp = 0,
		strncmp = 0,
		memcmp = 0,
		strlen = 0,
	}
end

function SkyMultiLibc.mountRodata(mem: LinearMemory, baseAddr: number): RodataLayout
	local totalLen: number = 0
	for i = 1, #RODATA_STRINGS do
		totalLen += #RODATA_STRINGS[i] + 1
	end
	local staging: buffer = buffer.create(totalLen)
	local addrs: { number } = table.create(#RODATA_STRINGS)
	local pos: number = 0
	for i = 1, #RODATA_STRINGS do
		local s: string = RODATA_STRINGS[i]
		addrs[i] = baseAddr + pos
		buffer.writestring(staging, pos, s)
		buffer.writeu8(staging, pos + #s, 0)
		pos += #s + 1
	end
	local written: number = ElfImage.mountBuffer(mem, baseAddr, staging, 0, totalLen)
	return {
		baseAddr = baseAddr,
		candleSpaceAddr = addrs[1],
		mainStreetAddr = addrs[2],
		mainStreetShopSpellsAddr = addrs[3],
		questFortuneLoveAddr = addrs[4],
		questAp15Addr = addrs[5],
		questAp20Addr = addrs[6],
		noneAddr = addrs[7],
		starMemberAddr = addrs[8],
		facebookAddr = addrs[9],
		nintendoAddr = addrs[10],
		hugAddr = addrs[11],
		bearhugAddr = addrs[12],
		totalMountedBytes = written,
	}
end

local function callStrcmp(mem: LinearMemory, a: number, b: number, counts: HleCounts?): number
	if counts ~= nil then
		counts.strcmp += 1
	end
	return LibcPure.strcmp(mem, a, b)
end

local function callStrncmp(mem: LinearMemory, a: number, b: number, n: number, counts: HleCounts?): number
	if counts ~= nil then
		counts.strncmp += 1
	end
	return LibcPure.strncmp(mem, a, b, n)
end

local function callMemcmp(mem: LinearMemory, a: number, b: number, n: number, counts: HleCounts?): number
	if counts ~= nil then
		counts.memcmp += 1
	end
	return LibcPure.memcmp(mem, a, b, n)
end

local function callStrlen(mem: LinearMemory, s: number, counts: HleCounts?): number
	if counts ~= nil then
		counts.strlen += 1
	end
	return LibcPure.strlen(mem, s)
end

-- Decodes Android `libc++` 24-byte `std::string` (`bit0==0`: short SSO `[ptr+1..]` len=`b0>>1`; `bit0==1`: long heap `[ptr+16]` len=`[ptr+8]`)
local function decodeLibcxxStringDataAndLen(buf: buffer, strPtr: number): (number, number)
	local b0: number = buffer.readu8(buf, strPtr)
	if bit32.btest(b0, 1) then
		local longLenLo: number, longLenHi: number = Memory.readu64(buf, strPtr + 8)
		local dataLo: number, _dataHi: number = Memory.readu64(buf, strPtr + 16)
		return dataLo, longLenLo + longLenHi * 4294967296
	end
	return strPtr + 1, bit32.rshift(b0, 1)
end

local function checkShopQuestLocationGateImpl(
	mem: LinearMemory,
	rodata: RodataLayout,
	questObjPtr: number,
	worldCtxPtr: number,
	counts: HleCounts?,
	useSsoOnlyControl: boolean
): number
	local buf: buffer = mem.buf
	-- 0x0203ABBC..0x0203ABFC: locate matching quest entry in [x10 + 0x188 + i * 0x140]
	local subPtr: number, _subHi: number = Memory.readu64(buf, worldCtxPtr + 0x1D8)
	local mgrPtr: number, _mgrHi: number = Memory.readu64(buf, subPtr + 0x760)
	local count: number = buffer.readu32(buf, mgrPtr + 0x184)
	local matchedEntryPtr: number = 0
	if count ~= 0 then
		local targetKey: number = buffer.readu32(buf, questObjPtr + 0x50)
		local entryPtr: number = mgrPtr + 0x188
		for _ = 1, count do
			if buffer.readu32(buf, entryPtr + 0x18) == targetKey then
				matchedEntryPtr = entryPtr
				break
			end
			entryPtr += 0x140
		end
	end

	-- 0x0203AC00..0x0203AC48: compare level name [worldCtx + 0x960] via strncmp(..., 0x20)
	local levelNamePtr: number, _lvlHi: number = Memory.readu64(buf, worldCtxPtr + 0x960)
	local inShopLevel: boolean = false
	if callStrncmp(mem, levelNamePtr, rodata.candleSpaceAddr, 0x20, counts) == 0 then
		inShopLevel = true
	elseif callStrncmp(mem, levelNamePtr, rodata.mainStreetAddr, 0x20, counts) == 0 then
		inShopLevel = true
	elseif callStrncmp(mem, levelNamePtr, rodata.mainStreetShopSpellsAddr, 0x20, counts) == 0 then
		inShopLevel = true
	end
	if not inShopLevel then
		return 0
	end

	-- 0x0203AC4C..0x0203ACAC: decode matched entry std::string (short SSO or heap long-string) & check exclusions
	local questStrPtr: number
	if useSsoOnlyControl then
		-- Negative control: ignores heap long-string bit `(b0 & 1) == 1` and blindly reads `entry + 1`!
		questStrPtr = matchedEntryPtr + 1
	else
		local decodedPtr: number, _len: number = decodeLibcxxStringDataAndLen(buf, matchedEntryPtr)
		questStrPtr = decodedPtr
	end
	if callStrcmp(mem, questStrPtr, rodata.questFortuneLoveAddr, counts) == 0 then
		return 0
	end
	if callStrcmp(mem, questStrPtr, rodata.questAp15Addr, counts) == 0 then
		return 0
	end
	if callStrcmp(mem, questStrPtr, rodata.questAp20Addr, counts) == 0 then
		return 0
	end
	return 1
end

-- Exact `[EKSAK 1:1]` reconstruction of `checkShopQuestLocationGate_0203ABAC` (`0x0203ABAC..0x0203ACC0`)
function SkyMultiLibc.checkShopQuestLocationGate_0203ABAC(
	mem: LinearMemory,
	rodata: RodataLayout,
	questObjPtr: number,
	worldCtxPtr: number,
	counts: HleCounts?
): number
	return checkShopQuestLocationGateImpl(mem, rodata, questObjPtr, worldCtxPtr, counts, false)
end

-- Negative control: ignores Android libc++ heap long-string layout (`b0 & 1 == 1`) on matched quest entry
function SkyMultiLibc.checkShopQuestLocationGate_ssoOnlyControl(
	mem: LinearMemory,
	rodata: RodataLayout,
	questObjPtr: number,
	worldCtxPtr: number
): number
	return checkShopQuestLocationGateImpl(mem, rodata, questObjPtr, worldCtxPtr, nil, true)
end

local function parseExternalAccountPlatformImpl(
	mem: LinearMemory,
	rodata: RodataLayout,
	stdStrPtr: number,
	counts: HleCounts?,
	useStrcmpControl: boolean
): number
	local buf: buffer = mem.buf
	-- 0x00ED3248..0x00ED326C: decode Android libc++ std::string (SSO or heap)
	local dataPtr: number, strLen: number = decodeLibcxxStringDataAndLen(buf, stdStrPtr)
	local function cmpBytes(litAddr: number, n: number): number
		if useStrcmpControl then
			return LibcPure.strcmp(mem, dataPtr, litAddr)
		end
		return callMemcmp(mem, dataPtr, litAddr, n, counts)
	end

	if strLen == 4 then
		return if cmpBytes(rodata.noneAddr, 4) == 0 then 0 else 4
	elseif strLen == 10 then
		return if cmpBytes(rodata.starMemberAddr, 10) == 0 then 1 else 4
	elseif strLen == 8 then
		if cmpBytes(rodata.facebookAddr, 8) == 0 then
			return 2
		end
		if cmpBytes(rodata.nintendoAddr, 8) == 0 then
			return 3
		end
		return 4
	end
	return 4
end

-- Exact `[EKSAK 1:1]` reconstruction of `parseExternalAccountPlatform_00ED3234` (`0x00ED3234..0x00ED339C`)
function SkyMultiLibc.parseExternalAccountPlatform_00ED3234(
	mem: LinearMemory,
	rodata: RodataLayout,
	stdStrPtr: number,
	counts: HleCounts?
): number
	return parseExternalAccountPlatformImpl(mem, rodata, stdStrPtr, counts, false)
end

-- Negative control: replaces `memcmp` with `strcmp` (fails on non-NUL-terminated / embedded-NUL std::string!)
function SkyMultiLibc.parseExternalAccountPlatform_strcmpControl(
	mem: LinearMemory,
	rodata: RodataLayout,
	stdStrPtr: number
): number
	return parseExternalAccountPlatformImpl(mem, rodata, stdStrPtr, nil, true)
end

local function matchEmoteSuffixBearhugImpl(
	mem: LinearMemory,
	rodata: RodataLayout,
	emoteNamePtr: number,
	targetSuffixPtr: number,
	counts: HleCounts?,
	useStrcmpControl: boolean
): number
	-- 0x0203C500..0x0203C514: ALWAYS calls strcmp(targetSuffix, "hug") then strlen(emoteName) first!
	local isNotHug: number = callStrcmp(mem, targetSuffixPtr, rodata.hugAddr, counts)
	local emoteLen32: number = bit32.band(callStrlen(mem, emoteNamePtr, counts), 0xFFFFFFFF)

	local function cmpSuffix(aPtr: number, bPtr: number): number
		if useStrcmpControl then
			return LibcPure.strcmp(mem, aPtr, bPtr)
		end
		return callStrncmp(mem, aPtr, bPtr, 0x20, counts)
	end

	if isNotHug == 0 then
		-- 0x0203C554..0x0203C5B8: targetSuffix == "hug" with explicit "bearhug" exclusion
		if emoteLen32 >= 7 then
			if cmpSuffix(emoteNamePtr + emoteLen32 - 7, rodata.bearhugAddr) == 0 then
				return 0
			end
		elseif emoteLen32 < 3 then
			return 0
		end
		return if cmpSuffix(emoteNamePtr + emoteLen32 - 3, rodata.hugAddr) == 0 then 1 else 0
	else
		-- 0x0203C518..0x0203C550: general suffix check via strlen + strncmp(..., 0x20)
		local suffixLen32: number = bit32.band(callStrlen(mem, targetSuffixPtr, counts), 0xFFFFFFFF)
		if emoteLen32 < suffixLen32 then
			return 0
		end
		return if cmpSuffix(emoteNamePtr + emoteLen32 - suffixLen32, targetSuffixPtr) == 0 then 1 else 0
	end
end

-- Exact `[EKSAK 1:1]` reconstruction of `matchEmoteSuffixBearhug_0203C4DC` (`0x0203C4DC..0x0203C5C8`)
function SkyMultiLibc.matchEmoteSuffixBearhug_0203C4DC(
	mem: LinearMemory,
	rodata: RodataLayout,
	emoteNamePtr: number,
	targetSuffixPtr: number,
	counts: HleCounts?
): number
	return matchEmoteSuffixBearhugImpl(mem, rodata, emoteNamePtr, targetSuffixPtr, counts, false)
end

-- Negative control: replaces `strncmp(..., 0x20)` with `strcmp` (diverges on >32-byte suffixes differing at byte 32!)
function SkyMultiLibc.matchEmoteSuffixBearhug_strcmpControl(
	mem: LinearMemory,
	rodata: RodataLayout,
	emoteNamePtr: number,
	targetSuffixPtr: number
): number
	return matchEmoteSuffixBearhugImpl(mem, rodata, emoteNamePtr, targetSuffixPtr, nil, true)
end

return SkyMultiLibc
