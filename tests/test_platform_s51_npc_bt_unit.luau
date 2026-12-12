--!strict
--!native
--!optimize 2

--[[
	tests/test_platform_s51_npc_bt_unit.luau
	Session 51 Phase 2 (`G-3`): Deterministic Unit Verification Suite for:
	  1. `src/platform/json_rfc8259_parser.luau` (Strict RFC 8259 JSON parser, 0 `HttpService`,
	     0 `loadstring`, `JsonParser.NULL` sentinel, UTF-16 surrogate decoding, depth cap `64`).
	  2. `src/platform/behavior_tree_runtime.luau` (`NpcDefs.json` `622` NPCs + `21/21`
	     `BehaviorTrees/*.json` `79` `BT_*` node types, backed by frozen `[EKSAK 1:1]`
	     `SLICE_07` `smoothDamp3D_0298454C` & `SLICE_10` `buildGateOrthonormalBasis_01291298`).

	Supports both standalone CI fail-closed mode (`__S51_NPC_BT_LIVE_PACK_BUF == nil`, `3/3`)
	and full `9/9` live verification over unmodified Sky `0.35.2` assets.
	Outputs deterministic binary stream.
]]

local Float754 = require("../src/vm/float754")
local Vfs = require("../src/platform/vfs")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local JsonParser = require("../src/platform/json_rfc8259_parser")
local BtRuntime = require("../src/platform/behavior_tree_runtime")
local MeshSkinning = require("../src/platform/mesh_skinning_solver")

local __S51_NPC_BT_LIVE_PACK_BUF: buffer? = nil

local chunks: { string } = {}
local scratch4 = buffer.create(4)
local function emitU32(v: number)
	buffer.writeu32(scratch4, 0, v)
	table.insert(chunks, buffer.readstring(scratch4, 0, 4))
end
local function emitF32(v: number)
	emitU32(Float754.f32ToBits(v))
end
local function emitTag(tag: string)
	table.insert(chunks, tag)
end

-- Section 1: NEG1 + MINI (Runs in BOTH standalone CI 3/3 and live 9/9)
emitTag("NEG1")
local negCases: { { src: string, pat: string } } = {
	{ src = "", pat = "ERR_JSON_SYNTAX" },
	{ src = "\xEF\xBB\xBF{}", pat = "ERR_JSON_SYNTAX" },
	{ src = "[1, 2,]", pat = "ERR_JSON_SYNTAX" },
	{ src = '{"a":1,}', pat = "ERR_JSON_SYNTAX" },
	{ src = '"a\x01b"', pat = "ERR_JSON_SYNTAX" },
	{ src = "01", pat = "ERR_JSON_BAD_NUMBER" },
	{ src = "+1", pat = "ERR_JSON_BAD_NUMBER" },
	{ src = "1.", pat = "ERR_JSON_BAD_NUMBER" },
	{ src = "1e+", pat = "ERR_JSON_BAD_NUMBER" },
	{ src = '"\\uD83D"', pat = "ERR_JSON_BAD_ESCAPE" },
	{ src = '"\\uDE00"', pat = "ERR_JSON_BAD_ESCAPE" },
	{ src = string.rep("[", 65) .. string.rep("]", 65), pat = "ERR_JSON_MAX_DEPTH" },
	{ src = "{} 123", pat = "ERR_JSON_SYNTAX" },
	{ src = "NaN", pat = "ERR_JSON_SYNTAX" },
}
local negPass = 0
for _, nc in ipairs(negCases) do
	local ok, err = pcall(function()
		JsonParser.parseString(nc.src)
	end)
	if not ok and string.find(tostring(err), nc.pat, 1, true) ~= nil then
		negPass += 1
	end
end
assert(negPass == #negCases, "RFC8259 negative checks failed: " .. tostring(negPass))
emitU32(negPass)

-- Positive RFC 8259 checks: surrogate pair + dense array with NULL sentinel + escapes
local surr = JsonParser.parseString('"\\uD83D\\uDE00"')
assert(surr == utf8.char(0x1F600) and #surr == 4, "UTF-16 surrogate pair mismatch")
local arr = JsonParser.parseString('[1, null, true, false, "ok\\n\\t\\u0041", -2.5e2]')
assert(type(arr) == "table" and #arr == 6 and arr[2] == JsonParser.NULL and arr[6] == -250.0)
emitU32(#surr)
emitU32(#arr)
emitF32(arr[6])

-- Negative BT checks + inline mini BT execution exercising SLICE_07 & SLICE_10
local btNeg = 0
local okB1, errB1 = pcall(function() BtRuntime.parseNpcDefs(buffer.fromstring("{}")) end)
if not okB1 and string.find(tostring(errB1), "ERR_NPCDEFS_INVALID", 1, true) ~= nil then btNeg += 1 end
local okB2, errB2 = pcall(function() BtRuntime.compileBehaviorTree(buffer.fromstring("{}")) end)
if not okB2 and string.find(tostring(errB2), "ERR_BT_INVALID", 1, true) ~= nil then btNeg += 1 end
local miniNpc = BtRuntime.parseNpcDefs(buffer.fromstring('[{"name":"UnitGuide","16_personality":"INFJ","capeLevel":4,"ghost":false,"spirit":true,"hasRelationshipMenu":true,"headCenterOffset":0.25,"headRadius":0.16,"skeleton":"default","outfit":{"body":{"id":101}}}]'))
local miniTree = BtRuntime.compileBehaviorTree(buffer.fromstring(
	'{"treeID":"unit_patrol","blackboard":{"active":{"type":"bool","value":true}},"root":{"type":"BT_Sequence","instanceID":"r0","children":['
		.. '{"type":"BT_Action_Npc_NavTo","instanceID":"n1","properties":{"closeEnoughRange":0.4,"moveSpeed":5.0}},'
		.. '{"type":"BT_Action_Wait","instanceID":"w1","properties":{"duration":0.05}},'
		.. '{"type":"BT_Action_Npc_PlayAnim","instanceID":"a1","properties":{"animName":"Wave"}}'
		.. "]}}"
))
local miniAgent = BtRuntime.createNpcAgent("mini_0", miniNpc.entries[1], miniTree, { x = 0.0, y = 0.0, z = 0.0 }, { { x = 1.2, y = 0.0, z = 0.5 } }, 0x12345678)
local okB3, errB3 = pcall(function() BtRuntime.stepNpcAgent(miniAgent, 0 / 0) end)
if not okB3 and string.find(tostring(errB3), "ERR_BT_NONFINITE_DT", 1, true) ~= nil then btNeg += 1 end
assert(btNeg == 3, "BT negative checks failed")
emitU32(btNeg)
emitU32(miniNpc.digestFnv1a)
emitU32(miniTree.digestFnv1a)

local sawRunning = false
local sawSuccess = false
for _ = 1, 20 do
	BtRuntime.stepNpcAgent(miniAgent, 1.0 / 30.0)
	if miniAgent.lastRootStatus == BtRuntime.STATUS_RUNNING then sawRunning = true end
	if miniAgent.lastRootStatus == BtRuntime.STATUS_SUCCESS then sawSuccess = true end
end
assert(sawRunning and sawSuccess, "Mini BT must transition RUNNING -> SUCCESS")
emitU32(miniAgent.lastRootStatus)
emitF32(miniAgent.px)
emitF32(miniAgent.pz)
emitF32(miniAgent.cframeComponents[4])
emitU32(miniAgent.stateDigestFnv1a)

-- Section 2: LIVE unmodified Sky 0.35.2 NpcDefs.json + 21/21 BehaviorTrees/*.json + CharBirdAnim.mesh
if __S51_NPC_BT_LIVE_PACK_BUF == nil then
	emitTag("CION")
	emitU32(0)
else
	emitTag("LIVE")
	local vfs = Vfs.new()
	local summary = AssetVfsLoader.parseAndMountPack(vfs, __S51_NPC_BT_LIVE_PACK_BUF)
	emitU32(summary.entryCount)

	local function getBuf(p: string): buffer
		local rec = vfs.files[p]
		assert(rec ~= nil, "Missing pack entry: " .. p)
		return rec.data
	end

	-- 2A. Real Data/Resources/NpcDefs.json (622 NPCs)
	local npcDefs = BtRuntime.parseNpcDefs(getBuf("Data/Resources/NpcDefs.json"))
	assert(#npcDefs.entries == 622, "Expected 622 NPCs")
	local ghostCnt, spiritCnt, relCnt = 0, 0, 0
	for _, e in ipairs(npcDefs.entries) do
		if e.ghost then ghostCnt += 1 end
		if e.spirit then spiritCnt += 1 end
		if e.hasRelationshipMenu then relCnt += 1 end
	end
	assert(ghostCnt == 2 and spiritCnt == 493 and relCnt == 429)
	emitU32(#npcDefs.entries)
	emitU32(ghostCnt)
	emitU32(spiritCnt)
	emitU32(relCnt)
	emitU32(npcDefs.digestFnv1a)

	-- 2B. Real Quest JSON files parsed strictly via RFC 8259 parser
	local questPaths = {
		"Data/Resources/QuestConfig.json",
		"Data/Resources/DailyQuestDefs.json",
		"Data/Resources/WorldQuestDefs.json",
	}
	for _, qp in ipairs(questPaths) do
		local qDoc = JsonParser.parseBuffer(getBuf(qp))
		assert(type(qDoc) == "table")
		local cnt = 0
		for _ in pairs(qDoc) do cnt += 1 end
		assert(cnt > 0)
		emitU32(cnt)
	end

	-- 2C. Compile ALL 21/21 real Data/Resources/BehaviorTrees/*.json
	local btPaths: { string } = {}
	for path, _ in pairs(vfs.files) do
		if string.sub(path, 1, 29) == "Data/Resources/BehaviorTrees/" and string.sub(path, -5) == ".json" then
			table.insert(btPaths, path)
		end
	end
	table.sort(btPaths)
	assert(#btPaths == 21, "Expected 21 BehaviorTrees, got " .. tostring(#btPaths))
	local treesByPath: { [string]: BtRuntime.CompiledBehaviorTree } = {}
	local totalNodes = 0
	local treeDigestXor = 0
	for _, bp in ipairs(btPaths) do
		local ct = BtRuntime.compileBehaviorTree(getBuf(bp))
		treesByPath[bp] = ct
		totalNodes += ct.nodeCount
		treeDigestXor = bit32.bxor(treeDigestXor, ct.digestFnv1a)
	end
	assert(totalNodes == 590, "Expected 590 BT nodes, got " .. tostring(totalNodes))
	emitU32(#btPaths)
	emitU32(totalNodes)
	emitU32(treeDigestXor)

	-- 2D. Step 5 real Sky BehaviorTrees across 12 ticks (dt=1/30)
	local targetTrees = {
		"Data/Resources/BehaviorTrees/Behavior_IdleStand.json",
		"Data/Resources/BehaviorTrees/Behavior_Patrol.json",
		"Data/Resources/BehaviorTrees/Behavior_GuardReact.json",
		"Data/Resources/BehaviorTrees/NPC_DailyQuestGiver.json",
		"Data/Resources/BehaviorTrees/NPC_TrustCompanion.json",
	}
	local wps: { BtRuntime.Waypoint3D } = {
		{ x = 2.0, y = 0.0, z = 1.0 },
		{ x = -1.5, y = 0.0, z = 3.0 },
	}
	for idx, tp in ipairs(targetTrees) do
		local ct = treesByPath[tp]
		local npc = npcDefs.entries[idx]
		local agent = BtRuntime.createNpcAgent("sky_npc_" .. tostring(idx), npc, ct, { x = 0.0, y = 0.0, z = 0.0 }, wps, 0x51000000 + idx)
		agent.blackboard["BT_Condition_ObjectNearby"] = true
		agent.blackboard["BT_Decorator_IsObjectNearby"] = true
		for _ = 1, 12 do
			BtRuntime.stepNpcAgent(agent, 1.0 / 30.0)
		end
		emitU32(agent.lastRootStatus)
		emitF32(agent.px)
		emitF32(agent.pz)
		emitU32(agent.stateDigestFnv1a)
	end

	-- 2E. Real skinned CharBirdAnim.mesh binding check (0 dummy rigs)
	local sk = MeshSkinning.decodeSkinnedMeshV32(getBuf("Data/Meshes/Bin/CharBirdAnim.mesh"))
	local d0 = MeshSkinning.deformMeshLbsAtTime(sk, nil, 0.0, nil, nil)
	local d1 = MeshSkinning.deformMeshLbsAtTime(sk, nil, 0.25, d0.poseEval, 1.0 / 30.0)
	emitU32(sk.vertexCount)
	emitU32(sk.boneCount)
	emitU32(d0.skinningDigestFnv1a)
	emitU32(d1.skinningDigestFnv1a)
end

return buffer.fromstring(table.concat(chunks))
