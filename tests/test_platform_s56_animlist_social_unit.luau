--!strict
--!native
--!optimize 2
--[[
	tests/test_platform_s56_animlist_social_unit.luau
	Session 56 Phase 2 (`G-3`) Differential Unit Suite (`9/9` live + `3/3` standalone CI):
	  1. Empty-VFS fail-closed check (POSIX `open` -> `-1` / `errno == ENOENT (2)` + nil catalog fail-closed).
	  2. `AnimationListParser.parseBuffer` fail-closed CWE-125/CWE-190/NaN/Inf/trailing-byte guards
	     + self-contained v8 exact-EOF decode & `SocialMenuAudienceRuntime` + `SLICE_16` (`0x01ACF4DC`).
	  3. Optional live-pack section (injected in-memory only during `9/9` verification, `nil` in CI):
	     unmodified `Data/Meshes/Bin/AnimationList.dat` (`929,859` B, `467` packs, `8,993` clips,
	     `5,512` subA, `1,367` subB, exact EOF), real `.animpack` v11 cross-validation, and all `5`
	     unmodified gameplay JSONs (`DynamicMenuGroupDefs` 19, `DynamicMenuIODefs` 209,
	     `SocialFeedPrompts` 98, `AudienceEventDefs` 10, `MessageTypes` 4).
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local UopVm = require("../src/vm/aarch64_uop_vm")
local Memory = require("../src/vm/memory")
local _ = UopVm
local Float754 = require("../src/vm/float754")
local SkyPrngU64 = require("../src/core/sky_prng_uniform_u64_umulh")
local PlatformBridge = require("../src/platform/platform_bridge")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local AnimPackV11 = require("../src/platform/animpack_v11_parser")
local AnimationListParser = require("../src/platform/animation_list_parser")
local SocialMenuAudienceRuntime = require("../src/platform/social_menu_audience_runtime")

local __S56_UNIT_LIVE_PACK_BUF: buffer? = nil

local ARENA = 0x60000000
local PLT_OPEN = 0x02C4ADF0
local PLT_ERRNO = 0x02C4AB50

local outChunks: { string } = {}
local function emitLine(s: string) table.insert(outChunks, s .. "\n") end

local function writeCString(cpu: AArch64Cpu.CpuState, va: number, s: string)
	for i = 1, #s do AArch64Cpu.storeU8(cpu, va + i - 1, string.byte(s, i)) end
	AArch64Cpu.storeU8(cpu, va + #s, 0)
end

local function buildMinimalV8Wire(ver: number, packCount: number, badFloatBits: number?, extraTrail: number): buffer
	local pName, cName, nA, pA, nB, tB = "P0", "C0", "EvA", "ArgA", "SyncB", "TgtB"
	local subALen = 4 + (4 + #nA) + (4 + #pA) + 28 + (if ver >= 6 then 1 else 0) + (if ver >= 8 then 4 else 0)
	local subBLen = 8 + (4 + #nB) + (4 + #tB) + 21 + (if ver >= 7 then 1 else 0)
	local total = 8 + (4 + #pName + 4) + (4 + #cName + 35) + subALen + subBLen + extraTrail
	local b = buffer.create(total)
	local cur = 0
	local function wu32(v: number) buffer.writeu32(b, cur, v); cur += 4 end
	local function wu8(v: number) buffer.writeu8(b, cur, v); cur += 1 end
	local function wstr(s: string) wu32(#s); buffer.writestring(b, cur, s); cur += #s end
	wu32(ver); wu32(packCount)
	wstr(pName); wu32(1)
	wstr(cName); wu32(0); wu32(24); wu32(1); wu32(if badFloatBits ~= nil then badFloatBits else Float754.f32ToBits(1.0))
	wu8(0); wu32(0); wu32(Float754.f32ToBits(0.25)); wu8(1); wu8(0); wu32(1); wu32(1)
	wu32(7); wstr(nA); wstr(pA)
	wu32(Float754.f32ToBits(0.5)); wu32(Float754.f32ToBits(1.0)); wu32(2); wu32(Float754.f32ToBits(0.125))
	wu8(1); wu8(0); wu8(1); wu8(0); wu32(3); wu32(4)
	if ver >= 6 then wu8(1) end
	if ver >= 8 then wu32(Float754.f32ToBits(0.75)) end
	wu32(11); wu32(12); wstr(nB); wstr(tB)
	wu32(Float754.f32ToBits(0.25)); wu32(Float754.f32ToBits(0.5)); wu32(Float754.f32ToBits(0.75))
	wu8(1); wu32(13); wu32(Float754.f32ToBits(1.5))
	if ver >= 7 then wu8(1) end
	return b
end

-- === SECTION A: Standalone CI + Live Common Suite ===
emitLine("S56_UNIT_BEGIN")

-- 1. Empty-VFS POSIX fail-closed check (open -> -1, errno == ENOENT (2))
local cpu = AArch64Cpu.create(Memory.createLinear(0x10000))
AArch64Cpu.mountElfZeroSpan(cpu, ARENA, 0x20000, false)
local p56 = PlatformBridge.attach(cpu, PlatformBridge.new({ enableS55Bignum = true }))
assert(p56.implementedPltBoundCount == 406 and p56.failClosedPltBoundCount == 367)
writeCString(cpu, ARENA + 0x100, "Data/Meshes/Bin/AnimationList.dat")
AArch64Cpu.setX(cpu, 0, ARENA + 0x100, 0); AArch64Cpu.setX(cpu, 1, 0, 0); AArch64Cpu.setX(cpu, 2, 0, 0)
cpu.fnTable[PLT_OPEN](cpu)
local fdLo, fdHi = AArch64Cpu.getX(cpu, 0)
assert(fdLo == 0xFFFFFFFF and fdHi == 0xFFFFFFFF, "empty VFS open must return -1")
cpu.fnTable[PLT_ERRNO](cpu)
local epLo, _ = AArch64Cpu.getX(cpu, 0)
local errNo = AArch64Cpu.loadU32(cpu, epLo)
assert(errNo == 2, "empty VFS open must set errno=ENOENT(2)")
local okNil, _, errNil = SocialMenuAudienceRuntime.loadCatalog(nil, nil, nil, nil, nil)
assert(not okNil and errNil == "FAIL_CLOSED_MISSING_SOCIAL_MENU_JSON", "nil catalog must fail closed")
emitLine(string.format("EMPTY_VFS_FAIL_CLOSED=OK fd=-1 errno=%d err=%s", errNo, tostring(errNil)))

-- 2. AnimationListParser negative controls (CWE-125/CWE-190/NaN/Inf/trailing-byte)
local okS, _, errS = AnimationListParser.parseBuffer(buffer.create(4))
assert(not okS and errS == "ERR_ANIMLIST_TOO_SHORT")
local okV4, _, errV4 = AnimationListParser.parseBuffer(buildMinimalV8Wire(4, 1, nil, 0))
assert(not okV4 and errV4 == "ERR_ANIMLIST_BAD_VERSION")
local okV9, _, errV9 = AnimationListParser.parseBuffer(buildMinimalV8Wire(9, 1, nil, 0))
assert(not okV9 and errV9 == "ERR_ANIMLIST_BAD_VERSION")
local capBuf = buffer.create(8); buffer.writeu32(capBuf, 0, 8); buffer.writeu32(capBuf, 4, 512)
local okCap, _, errCap = AnimationListParser.parseBuffer(capBuf)
assert(not okCap and errCap == "ERR_ANIMLIST_PACK_CAP")
local validWire = buildMinimalV8Wire(8, 1, nil, 0)
local truncBuf = buffer.create(buffer.len(validWire) - 5)
buffer.copy(truncBuf, 0, validWire, 0, buffer.len(validWire) - 5)
local okTr, _, errTr = AnimationListParser.parseBuffer(truncBuf)
assert(not okTr and errTr == "ERR_ANIMLIST_TRUNCATED")
local okNaN, _, errNaN = AnimationListParser.parseBuffer(buildMinimalV8Wire(8, 1, 0x7FC00000, 0))
assert(not okNaN and errNaN == "ERR_ANIMLIST_NONFINITE_F32")
local okInf, _, errInf = AnimationListParser.parseBuffer(buildMinimalV8Wire(8, 1, 0x7F800000, 0))
assert(not okInf and errInf == "ERR_ANIMLIST_NONFINITE_F32")
local okTrail, _, errTrail = AnimationListParser.parseBuffer(buildMinimalV8Wire(8, 1, nil, 1))
assert(not okTrail and errTrail == "ERR_ANIMLIST_TRAILING_BYTES")
emitLine(string.format("ANIMLIST_NEG_CONTROLS=8/8 %s %s %s %s %s %s", tostring(errS), tostring(errV4), tostring(errCap), tostring(errTr), tostring(errNaN), tostring(errTrail)))

-- 3. Valid minimal v8 exact-EOF unit parse
local okW, parsedW, errW = AnimationListParser.parseBuffer(validWire)
assert(okW and parsedW ~= nil and errW == nil, "valid minimal v8 failed: " .. tostring(errW))
local pw = parsedW :: AnimationListParser.ParsedAnimationList
assert(pw.version == 8 and pw.packCount == 1 and pw.clipCount == 1 and pw.subACount == 1 and pw.subBCount == 1 and pw.exactEof)
local clipW = AnimationListParser.findClip(pw, "P0", "C0")
assert(clipW ~= nil and clipW.endFrame == 24 and clipW.subA[1].nameA == "EvA" and clipW.subB[1].targetB == "TgtB")
emitLine(string.format("ANIMLIST_WIRE_UNIT=OK len=%d digest=0x%08X", pw.byteSize, pw.digestFnv1a))

-- 4. Frozen SLICE_16 direct ABI check (cross-checked against Unicorn ARM64 on real 0x01ACF4DC)
local prngMem = Memory.createLinear(256, 0)
Memory.writeu64(prngMem.buf, 0x00, 0x12345678, 0)
local draws: { string } = {}
local bounds: { number } = { 97, 19, 10, 5, 97, 97 }
for i = 1, #bounds do
	Memory.writeu64(prngMem.buf, 0x08, 0, 0)
	Memory.writeu64(prngMem.buf, 0x10, bounds[i], 0)
	local dLo, dHi = SkyPrngU64.sampleUniformU64_01ACF4DC(prngMem, 0, 0x00, 0x08)
	assert(dHi == 0 and dLo <= bounds[i])
	table.insert(draws, tostring(dLo))
end
local stLo, stHi = Memory.readu64(prngMem.buf, 0x00)
emitLine(string.format("SLICE16_UNIT_DRAWS=%s state=0x%08X%08X", table.concat(draws, ","), stHi, stLo))

-- 5. Self-contained statechart unit test (runs in 3/3 standalone CI without external packs)
local uGroups = '[{"id":101,"name":"unit_grp","num_pages":2,"event_trigger":"ev0"}]'
local uIo = '[{"group_id":101,"group_name":"unit_grp","page_number":1,"type":"paragraph","x":0,"y":12,"scale":9,"title_id":"t0"},{"group_id":101,"group_name":"unit_grp","page_number":2,"type":"link","x":1,"y":1,"scale":9,"url":"a/sky","localized_text":"faq"}]'
local uPrompts = '[{"name":"pA","level":"L0","pool_name":"Pool0","pool_type":"RecordingShrine","event":"eA","prompt":"kA"},{"name":"pB","level":"L0","pool_name":"Pool0","pool_type":"RecordingShrine","event":"eB","prompt":"kB"},{"name":"pC","level":"L0","pool_name":"Pool0","pool_type":"RecordingShrine","event":"eC","prompt":"kC"}]'
local uAud = '[{"reservation_event_type":"Aurora","audience_emojis":["wow","heart"],"emoji_brightness":1.0,"emoji_shout_scale":1.0}]'
local uMsg = '[{"type":"event","icon":"UiMessageTypeEvent"}]'
local okUC, uCat, errUC = SocialMenuAudienceRuntime.loadCatalog(uGroups, uIo, uPrompts, uAud, uMsg)
assert(okUC and uCat ~= nil, "unit catalog failed: " .. tostring(errUC))
local uSt = SocialMenuAudienceRuntime.createState(uCat :: SocialMenuAudienceRuntime.SocialMenuCatalog, 0x56000001, 0, 1500)
local okOp = SocialMenuAudienceRuntime.openMenuGroup(uSt, "unit_grp")
assert(okOp and #SocialMenuAudienceRuntime.getPageItems(uSt) == 1)
local okBadPg, _, errBadPg = SocialMenuAudienceRuntime.setMenuPage(uSt, 3)
assert(not okBadPg and errBadPg == "ERR_PAGE_OUT_OF_RANGE")
assert((SocialMenuAudienceRuntime.setMenuPage(uSt, 2)))
local okTrg, trgIt = SocialMenuAudienceRuntime.triggerMenuIo(uSt, 1)
assert(okTrg and trgIt ~= nil and trgIt.url == "a/sky")
local okDr, drP = SocialMenuAudienceRuntime.drawShrinePrompt(uSt, "L0", "Pool0", "RecordingShrine")
assert(okDr and drP ~= nil)
assert((SocialMenuAudienceRuntime.sendAudienceEmoji(uSt, "Aurora", "wow", 1000)))
local okCd, _, errCd = SocialMenuAudienceRuntime.sendAudienceEmoji(uSt, "Aurora", "heart", 2000)
assert(not okCd and errCd == "ERR_EMOJI_COOLDOWN")
local okUnl, _, errUnl = SocialMenuAudienceRuntime.sendAudienceEmoji(uSt, "Aurora", "free_text_spam", 5000)
assert(not okUnl and errUnl == "ERR_UNLISTED_EMOJI")
assert((SocialMenuAudienceRuntime.sendAudienceEmoji(uSt, "Aurora", "heart", 2500)))
assert(SocialMenuAudienceRuntime.validateMessageType(uCat :: SocialMenuAudienceRuntime.SocialMenuCatalog, "event") ~= nil)
assert(SocialMenuAudienceRuntime.validateMessageType(uCat :: SocialMenuAudienceRuntime.SocialMenuCatalog, "freeform") == nil)
emitLine(string.format("SOCIAL_MENU_UNIT=OK prompt=%s bursts=%d acc=%d rej=%d digest=0x%08X",
	(drP :: SocialMenuAudienceRuntime.SocialFeedPromptDef).name, uSt.emojiBurstCount, uSt.acceptedActions, uSt.rejectedActions,
	SocialMenuAudienceRuntime.stateDigestFnv1a(uSt)))

-- === SECTION B: Live Unmodified Sky 0.35.2 Pack Suite (9/9 only) ===
if __S56_UNIT_LIVE_PACK_BUF ~= nil then
	local vfs = p56.vfs
	local mountSummary = AssetVfsLoader.parseAndMountPack(vfs, __S56_UNIT_LIVE_PACK_BUF)
	assert(mountSummary.entryCount >= 8, "expected >= 8 entries in live unit pack")

	-- B1. Exact-EOF 929,859 B AnimationList.dat v8 parse
	local alBuf = vfs.files["Data/Meshes/Bin/AnimationList.dat"].data
	assert(alBuf ~= nil and buffer.len(alBuf) == 929859)
	local okAl, alParsed, errAl = AnimationListParser.parseBuffer(alBuf)
	assert(okAl and alParsed ~= nil, "live AnimationList parse failed: " .. tostring(errAl))
	local al = alParsed :: AnimationListParser.ParsedAnimationList
	assert(al.version == 8 and al.packCount == 467 and al.clipCount == 8993 and al.subACount == 5512 and al.subBCount == 1367 and al.exactEof)
	local pSkel = AnimationListParser.findPack(al, "CharSkyKid_Skeleton")
	local pFly = AnimationListParser.findPack(al, "CharKidAnimFlyState")
	local pGnd = AnimationListParser.findPack(al, "CharKidAnimGroundState")
	assert(pSkel ~= nil and pSkel.clipCount == 1 and pFly ~= nil and pFly.clipCount == 58 and pGnd ~= nil and pGnd.clipCount == 136)
	emitLine(string.format("LIVE_ANIMLIST=OK bytes=%d v=%d packs=%d clips=%d subA=%d subB=%d maxEnd=%d digest=0x%08X",
		al.byteSize, al.version, al.packCount, al.clipCount, al.subACount, al.subBCount, al.maxEndFrame, al.digestFnv1a))

	-- B2. Real .animpack v11 cross-validation (AP04CutsceneAnim.animpack & CharAP31ArtistBlink.animpack)
	local parsedAp1 = AnimPackV11.parse(vfs.files["Data/Meshes/Bin/AP04CutsceneAnim.animpack"].data)
	local parsedAp2 = AnimPackV11.parse(vfs.files["Data/Meshes/Bin/CharAP31ArtistBlink.animpack"].data)
	local cv1 = AnimationListParser.validateAgainstAnimPack(al, "AP04CutsceneAnim", parsedAp1)
	local cv2 = AnimationListParser.validateAgainstAnimPack(al, "CharAP31ArtistBlink", parsedAp2)
	assert(cv1.ok and cv1.inBoundsClips == 28 and cv1.outOfBoundsClips == 0 and cv1.animPackFrames == 1000)
	assert(cv2.ok and cv2.inBoundsClips == 1 and cv2.outOfBoundsClips == 0 and cv2.animPackFrames == 5)
	emitLine(string.format("LIVE_ANIMPACK_XVAL=OK ap1=%d/%d:0x%08X ap2=%d/%d:0x%08X",
		cv1.inBoundsClips, cv1.clipCount, cv1.digestFnv1a, cv2.inBoundsClips, cv2.clipCount, cv2.digestFnv1a))

	-- B3. All 5 final unmodified gameplay JSONs
	local okLC, lCat, errLC = SocialMenuAudienceRuntime.loadCatalog(
		vfs.files["Data/Resources/DynamicMenuGroupDefs.json"].data,
		vfs.files["Data/Resources/DynamicMenuIODefs.json"].data,
		vfs.files["Data/Resources/SocialFeedPrompts.json"].data,
		vfs.files["Data/Resources/AudienceEventDefs.json"].data,
		vfs.files["Data/Resources/MessageTypes.json"].data
	)
	assert(okLC and lCat ~= nil, "live 5-JSON catalog failed: " .. tostring(errLC))
	local cat = lCat :: SocialMenuAudienceRuntime.SocialMenuCatalog
	assert(#cat.groups == 19 and #cat.ioItems == 209 and #cat.prompts == 98 and #cat.audienceEvents == 10 and #cat.messageTypes == 4)

	local st = SocialMenuAudienceRuntime.createState(cat, 0x56A1B2C3, 0, 1500)
	local okOpen, grp = SocialMenuAudienceRuntime.openMenuGroup(st, "howtoplay_basics")
	assert(okOpen and grp ~= nil and grp.id == 1703109576 and grp.numPages == 6)
	local htpCount = 0
	for pg = 1, 6 do
		assert((SocialMenuAudienceRuntime.setMenuPage(st, pg)))
		htpCount += #SocialMenuAudienceRuntime.getPageItems(st)
	end
	assert(htpCount == 13)
	assert(not (SocialMenuAudienceRuntime.setMenuPage(st, 7)))

	assert((SocialMenuAudienceRuntime.openMenuGroup(st, 411690234)))
	assert((SocialMenuAudienceRuntime.setMenuPage(st, 2)))
	local p2Items = SocialMenuAudienceRuntime.getPageItems(st)
	local btnPos = 0
	for k = 1, #p2Items do if p2Items[k].itemType == "ap_purchase_button" then btnPos = k; break end end
	assert(btnPos > 0)
	assert((SocialMenuAudienceRuntime.triggerMenuIo(st, btnPos)))
	assert((SocialMenuAudienceRuntime.setMenuPage(st, 7)))
	local p7Items = SocialMenuAudienceRuntime.getPageItems(st)
	local lnkPos = 0
	for k = 1, #p7Items do if p7Items[k].itemType == "link" then lnkPos = k; break end end
	assert(lnkPos > 0)
	assert((SocialMenuAudienceRuntime.triggerMenuIo(st, lnkPos)))

	local drawnNames: { string } = {}
	for _ = 1, 6 do
		local okD, pr = SocialMenuAudienceRuntime.drawShrinePrompt(st, "MainStreet", "MainStreetAviaryMemoryShrine", "RecordingShrine")
		assert(okD and pr ~= nil)
		table.insert(drawnNames, (pr :: SocialMenuAudienceRuntime.SocialFeedPromptDef).name)
	end
	for _ = 1, 3 do
		local okD, pr = SocialMenuAudienceRuntime.drawShrinePrompt(st, "MainStreet_ShopProps", "MainStreet_ShopPropsNestingSharedSpaceShrine", "SharedSpaceShrine")
		assert(okD and pr ~= nil)
		table.insert(drawnNames, (pr :: SocialMenuAudienceRuntime.SocialFeedPromptDef).name)
	end
	assert(not (SocialMenuAudienceRuntime.drawShrinePrompt(st, "FakeLevel", "FakePool", "RecordingShrine")))

	assert((SocialMenuAudienceRuntime.sendAudienceEmoji(st, "Aurora", "wow", 1000)))
	assert(not (SocialMenuAudienceRuntime.sendAudienceEmoji(st, "Aurora", "heart", 1500)))
	assert((SocialMenuAudienceRuntime.sendAudienceEmoji(st, "Aurora", "heart", 2500)))
	assert((SocialMenuAudienceRuntime.sendAudienceEmoji(st, "SkyFest_MainStage", "lightstick", 4000)))
	assert(not (SocialMenuAudienceRuntime.sendAudienceEmoji(st, "Aurora", "unlisted_chat_msg", 9000)))
	assert(not (SocialMenuAudienceRuntime.sendAudienceEmoji(st, "FakeEvent", "wow", 12000)))

	for _, mt in ipairs({ "event", "misc", "update", "urgent" }) do
		assert(SocialMenuAudienceRuntime.validateMessageType(cat, mt) ~= nil)
	end
	assert(SocialMenuAudienceRuntime.validateMessageType(cat, "freeform_custom") == nil)

	emitLine(string.format("LIVE_SOCIAL_5JSON=OK g=%d io=%d p=%d a=%d m=%d cat=0x%08X htp=%d draws=%s bursts=%d acc=%d rej=%d st=0x%08X",
		#cat.groups, #cat.ioItems, #cat.prompts, #cat.audienceEvents, #cat.messageTypes,
		cat.catalogDigestFnv1a, htpCount, table.concat(drawnNames, ","), st.emojiBurstCount,
		st.acceptedActions, st.rejectedActions, SocialMenuAudienceRuntime.stateDigestFnv1a(st)))
else
	emitLine("LIVE_PACK_MODE=STANDALONE_EMPTY_VFS_CI")
end

emitLine("S56_UNIT_DONE")
local full = table.concat(outChunks)
local outBuf = buffer.create(#full)
buffer.writestring(outBuf, 0, full)
return outBuf
