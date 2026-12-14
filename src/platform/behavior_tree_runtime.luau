--!strict
--!native
--!optimize 2

--[[
	src/platform/behavior_tree_runtime.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (segregated from pure [EKSAK 1:1] core).
	Pure-Luau Flat-Table BehaviorTree Compiler & Deterministic NPC Agent Runtime (`NpcDefs.json`
	`622` NPCs + `21/21` `BehaviorTrees/*.json` `79` `BT_*` node types).
	Waypoint locomotion & orientation backed strictly by frozen pure `[EKSAK 1:1]` `SLICE_07`
	(`smoothDamp3D_0298454C`), `SLICE_10` (`buildGateOrthonormalBasis_01291298`), & `Float754`.
	ZERO Roblox globals, ZERO `HttpService`/`task.*`/`math.lerp`/`vector.lerp`/host trig.
]]

local Float754 = require("../vm/float754")
local Int64 = require("../vm/int64")
local Memory = require("../vm/memory")
local Neon128 = require("../vm/neon128")
local Slice07 = require("../core/sky_smoothdamp_3d_spring")
local Slice10 = require("../core/sky_gate_orthonormal_basis")
local JsonParser = require("./json_rfc8259_parser")

export type NpcDefEntry = {
	name: string, personality16: string, capeLevel: number,
	ghost: boolean, spirit: boolean, hasRelationshipMenu: boolean,
	headCenterOffset: number, headRadius: number, skeleton: string, outfitBodyId: number,
}
export type ParsedNpcDefs = { entries: { NpcDefEntry }, byName: { [string]: NpcDefEntry }, digestFnv1a: number }
export type FlatBtNode = { id: number, nodeType: string, instanceId: string, props: { [string]: any }, children: { number } }
export type CompiledBehaviorTree = {
	treeId: string, rootId: number, nodes: { FlatBtNode },
	defaultBlackboard: { [string]: any }, nodeCount: number, digestFnv1a: number,
}
export type Waypoint3D = { x: number, y: number, z: number }
export type NpcAgentState = {
	agentId: string, npcDef: NpcDefEntry, tree: CompiledBehaviorTree,
	blackboard: { [string]: any }, nodeTimers: { [number]: number }, nodeCooldowns: { [number]: number },
	nodeRunOnce: { [number]: boolean }, nodeLoopCounts: { [number]: number },
	waypoints: { Waypoint3D }, waypointIndex: number,
	px: number, py: number, pz: number, vx: number, vy: number, vz: number,
	dirX: number, dirY: number, dirZ: number, cframeComponents: { number },
	activeAnimName: string, activeAnimTimeSec: number, lastRootStatus: number,
	tickCount: number, rngState: number, isNaving: boolean, isOrb: boolean, stateDigestFnv1a: number,
}

local STATUS_SUCCESS, STATUS_FAILURE, STATUS_RUNNING = 1, 2, 3
local DT_MIN, DT_MAX = 1.0 / 240.0, 0.1
local FNV1A_OFFSET, FNV1A_PRIME = 0x811C9DC5, 0x01000193

local scratchMem = Memory.createLinear(4096, 1024)
local ro10 = Slice10.mountRodata(scratchMem, 0x0200)
local OFF_CUR, OFF_TGT, OFF_VEL, OFF_DIR = 0x0040, 0x0050, 0x0060, 0x0080

local BehaviorTreeRuntime = { STATUS_SUCCESS = STATUS_SUCCESS, STATUS_FAILURE = STATUS_FAILURE, STATUS_RUNNING = STATUS_RUNNING }

local function fnvByte(h: number, b: number): number return Int64.mul32(bit32.bxor(h, bit32.band(b, 0xFF)), FNV1A_PRIME) end
local function fnvU32(h: number, v: number): number
	local c = fnvByte(h, v); c = fnvByte(c, bit32.rshift(v, 8)); c = fnvByte(c, bit32.rshift(v, 16))
	return fnvByte(c, bit32.rshift(v, 24))
end
local function fnvStr(h: number, s: string): number
	local c = h
	for i = 1, #s do c = fnvByte(c, string.byte(s, i)) end
	return c
end
local function isFinite(x: number): boolean return x == x and math.abs(x) < math.huge end
local function sqrtF64Exact(x: number): number
	if x <= 0 then return 0 end
	local lo, hi = Float754.f64ToBits(x)
	local rLo, rHi = Float754.sqrtF64Bits(lo, hi)
	return Float754.f64FromBits(rLo, rHi)
end
local function nextRand01(a: NpcAgentState): number
	local x = if a.rngState ~= 0 then a.rngState else 0x51A7F00D
	x = bit32.bxor(x, bit32.lshift(x, 13))
	x = bit32.bxor(x, bit32.rshift(x, 17))
	x = bit32.bxor(x, bit32.lshift(x, 5))
	a.rngState = x
	return x / 4294967296.0
end
local function readNum(v: any, fb: number): number return if type(v) == "number" and isFinite(v) then v else fb end
local function readBool(v: any, fb: boolean): boolean return if type(v) == "boolean" then v else fb end
local function readStr(v: any, fb: string): string return if type(v) == "string" then v else fb end

local function buildBasisCFrame(px: number, py: number, pz: number, dx: number, dy: number, dz: number): { number }
	local mag = sqrtF64Exact(dx * dx + dy * dy + dz * dz)
	local nx, ny, nz = 0.0, 0.0, 1.0
	if isFinite(mag) and mag > 1e-6 then nx, ny, nz = dx / mag, dy / mag, dz / mag end
	Neon128.storeQ128(scratchMem, OFF_DIR, Neon128.fromU32Lanes(Float754.f32ToBits(nx), Float754.f32ToBits(ny), Float754.f32ToBits(nz), 0))
	local c0, c1, c2 = Slice10.buildGateOrthonormalBasis_01291298(scratchMem, ro10, OFF_DIR)
	return {
		px, py, pz,
		Float754.f32FromBits(c0.s0), Float754.f32FromBits(c1.s0), Float754.f32FromBits(c2.s0),
		Float754.f32FromBits(c0.s1), Float754.f32FromBits(c1.s1), Float754.f32FromBits(c2.s1),
		Float754.f32FromBits(c0.s2), Float754.f32FromBits(c1.s2), Float754.f32FromBits(c2.s2),
	}
end

function BehaviorTreeRuntime.parseNpcDefs(jsonBuf: buffer): ParsedNpcDefs
	local raw = JsonParser.parseBuffer(jsonBuf)
	if type(raw) ~= "table" or #raw == 0 then error("ERR_NPCDEFS_INVALID: expected array") end
	local entries: { NpcDefEntry } = table.create(#raw)
	local byName: { [string]: NpcDefEntry } = {}
	local h = fnvU32(FNV1A_OFFSET, #raw)
	for i = 1, #raw do
		local it = raw[i]
		if type(it) ~= "table" then error("ERR_NPCDEFS_INVALID: non-object entry") end
		local name = readStr(it["name"], "")
		if #name == 0 then error("ERR_NPCDEFS_INVALID: missing name") end
		local outfit = it["outfit"]
		local bodyId = if type(outfit) == "table" and type(outfit["body"]) == "table" then readNum(outfit["body"]["id"], 0) else 0
		local rec: NpcDefEntry = {
			name = name, personality16 = readStr(it["16_personality"], "NONE"), capeLevel = readNum(it["capeLevel"], 0),
			ghost = readBool(it["ghost"], false), spirit = readBool(it["spirit"], false),
			hasRelationshipMenu = readBool(it["hasRelationshipMenu"], false),
			headCenterOffset = readNum(it["headCenterOffset"], 0.0), headRadius = readNum(it["headRadius"], 0.16),
			skeleton = readStr(it["skeleton"], "default"), outfitBodyId = bodyId,
		}
		entries[i] = rec; byName[name] = rec
		h = fnvU32(fnvStr(h, name), bit32.band(rec.capeLevel + (if rec.spirit then 128 else 0) + (if rec.ghost then 256 else 0), 0xFFFFFFFF))
	end
	return { entries = entries, byName = byName, digestFnv1a = h }
end

function BehaviorTreeRuntime.compileBehaviorTree(jsonBuf: buffer): CompiledBehaviorTree
	local doc = JsonParser.parseBuffer(jsonBuf)
	if type(doc) ~= "table" or type(doc["root"]) ~= "table" then error("ERR_BT_INVALID: missing root") end
	local treeId = readStr(doc["treeID"], "unnamed_bt")
	local defBb: { [string]: any } = {}
	if type(doc["blackboard"]) == "table" then
		for k, v in pairs(doc["blackboard"]) do
			if type(k) == "string" and type(v) == "table" and v["value"] ~= JsonParser.NULL then defBb[k] = v["value"] end
		end
	end
	local nodes: { FlatBtNode } = {}
	local h = fnvStr(FNV1A_OFFSET, treeId)
	local function flatten(rn: any): number
		if type(rn) ~= "table" then error("ERR_BT_INVALID: non-object node") end
		local id = #nodes + 1
		local ntype = readStr(rn["type"], "UNKNOWN")
		local childIds: { number } = {}
		nodes[id] = { id = id, nodeType = ntype, instanceId = readStr(rn["instanceID"], tostring(id)), props = if type(rn["properties"]) == "table" then rn["properties"] else {}, children = childIds }
		h = fnvU32(fnvStr(h, ntype), id)
		if type(rn["children"]) == "table" then
			for i = 1, #rn["children"] do childIds[i] = flatten(rn["children"][i]) end
		end
		return id
	end
	local rootId = flatten(doc["root"])
	return { treeId = treeId, rootId = rootId, nodes = nodes, defaultBlackboard = defBb, nodeCount = #nodes, digestFnv1a = fnvU32(h, #nodes) }
end

local function compareNum(lhs: number, rhs: number, policy: any): boolean
	local p = if type(policy) == "string" then string.lower(policy) else "equal"
	if p == "less" or p == "lt" or p == "<" then return lhs < rhs
	elseif p == "lessequal" or p == "le" or p == "<=" then return lhs <= rhs
	elseif p == "greater" or p == "gt" or p == ">" then return lhs > rhs
	elseif p == "greaterequal" or p == "ge" or p == ">=" then return lhs >= rhs
	elseif p == "notequal" or p == "ne" or p == "!=" then return lhs ~= rhs
	end
	return lhs == rhs
end

local evalNode: (agent: NpcAgentState, nodeId: number, dt: number) -> number
local function evalChild(agent: NpcAgentState, node: FlatBtNode, dt: number): number
	return if #node.children == 0 then STATUS_SUCCESS else evalNode(agent, node.children[1], dt)
end

evalNode = function(agent: NpcAgentState, nodeId: number, dt: number): number
	local node = agent.tree.nodes[nodeId]
	local nt, props, bb = node.nodeType, node.props, agent.blackboard
	if nt == "BT_Sequence" or nt == "BT_Filter" then
		for i = 1, #node.children do
			local st = evalNode(agent, node.children[i], dt)
			if st ~= STATUS_SUCCESS then return st end
		end
		return STATUS_SUCCESS
	elseif nt == "BT_Selector" or nt == "BT_ActiveSelector" then
		for i = 1, #node.children do
			local st = evalNode(agent, node.children[i], dt)
			if st ~= STATUS_FAILURE then return st end
		end
		return STATUS_FAILURE
	elseif nt == "BT_Parallel" or nt == "BT_Monitor" then
		local anyRun, anyFail = false, false
		for i = 1, #node.children do
			local st = evalNode(agent, node.children[i], dt)
			if st == STATUS_RUNNING then anyRun = true elseif st == STATUS_FAILURE then anyFail = true end
		end
		return if anyFail then STATUS_FAILURE elseif anyRun then STATUS_RUNNING else STATUS_SUCCESS
	elseif string.sub(nt, 1, 13) == "BT_Decorator_" then
		if nt == "BT_Decorator_InvertStatus" then
			local st = evalChild(agent, node, dt)
			return if st == STATUS_SUCCESS then STATUS_FAILURE elseif st == STATUS_FAILURE then STATUS_SUCCESS else STATUS_RUNNING
		elseif nt == "BT_Decorator_ForceStatus" then
			local st = evalChild(agent, node, dt)
			return if st == STATUS_RUNNING then STATUS_RUNNING elseif readBool(props["forceSuccess"], true) then STATUS_SUCCESS else STATUS_FAILURE
		elseif nt == "BT_Decorator_RunOnce" then
			if agent.nodeRunOnce[nodeId] then return STATUS_FAILURE end
			local st = evalChild(agent, node, dt)
			if st ~= STATUS_RUNNING then agent.nodeRunOnce[nodeId] = true end
			return st
		elseif nt == "BT_Decorator_Cooldown" then
			local cd = agent.nodeCooldowns[nodeId] or 0.0
			if cd > 0.0 then agent.nodeCooldowns[nodeId] = cd - dt; return STATUS_FAILURE end
			local st = evalChild(agent, node, dt)
			if st ~= STATUS_RUNNING then
				local dk = readStr(props["durationKeyStr"], "")
				agent.nodeCooldowns[nodeId] = if #dk > 0 and type(bb[dk]) == "number" then bb[dk] else readNum(props["duration"], 0.5)
			end
			return st
		elseif nt == "BT_Decorator_Timer" then
			local el = (agent.nodeTimers[nodeId] or 0.0) + dt
			local dk = readStr(props["durationKeyStr"], "")
			local dur = if #dk > 0 and type(bb[dk]) == "number" then bb[dk] else readNum(props["duration"], 1.0)
			if el >= dur then agent.nodeTimers[nodeId] = 0.0; return STATUS_SUCCESS end
			agent.nodeTimers[nodeId] = el
			return evalChild(agent, node, dt)
		elseif nt == "BT_Decorator_Loop" then
			local lim, cnt = readNum(props["numLoops"], 2), agent.nodeLoopCounts[nodeId] or 0
			local st = evalChild(agent, node, dt)
			if st == STATUS_RUNNING then return STATUS_RUNNING end
			cnt += 1
			if lim > 0 and cnt >= lim then agent.nodeLoopCounts[nodeId] = 0; return STATUS_SUCCESS end
			agent.nodeLoopCounts[nodeId] = cnt
			return STATUS_RUNNING
		elseif nt == "BT_Decorator_CompareBool" then
			local v, e = readBool(bb[readStr(props["keyStr"], "")], false), readBool(props["value"], false)
			local ok = if readStr(props["comparePolicy"], "Equal") == "NotEqual" then (v ~= e) else (v == e)
			return if ok then evalChild(agent, node, dt) else STATUS_FAILURE
		elseif nt == "BT_Decorator_CompareFloat" or nt == "BT_Decorator_CompareInt" then
			return if compareNum(readNum(bb[readStr(props["keyStr"], "")], 0.0), readNum(props["value"], 0.0), props["comparePolicy"]) then evalChild(agent, node, dt) else STATUS_FAILURE
		elseif nt == "BT_Decorator_IsObjectValid" then
			local ok = bb[readStr(props["keyStr"], "")] ~= nil
			if readBool(props["invert"], false) then ok = not ok end
			return if ok then evalChild(agent, node, dt) else STATUS_FAILURE
		elseif nt == "BT_Decorator_Npc_IsNaving" then
			local ok = if readBool(props["invert"], false) then (not agent.isNaving) else agent.isNaving
			return if ok then evalChild(agent, node, dt) else STATUS_FAILURE
		elseif nt == "BT_Decorator_IsGrounded" or nt == "BT_Decorator_AvatarState" then
			return evalChild(agent, node, dt)
		end
		return if readBool(bb[nt], false) then evalChild(agent, node, dt) else STATUS_FAILURE
	elseif string.sub(nt, 1, 13) == "BT_Condition_" then
		if nt == "BT_Condition_RandomChance" then return if nextRand01(agent) * 100.0 <= readNum(props["percentChance"], 50.0) then STATUS_SUCCESS else STATUS_FAILURE
		elseif nt == "BT_Condition_IsWaypointAvailable" then return if #agent.waypoints > 0 then STATUS_SUCCESS else STATUS_FAILURE
		elseif nt == "BT_Condition_AvatarState" then return if readBool(props["allowDefault"], true) then STATUS_SUCCESS else STATUS_FAILURE
		end
		return if readBool(bb[nt], false) then STATUS_SUCCESS else STATUS_FAILURE
	elseif string.sub(nt, 1, 11) == "BT_Subtree_" then
		if nt == "BT_Subtree_Patrol" and #agent.waypoints > 0 then agent.isNaving = true end
		return STATUS_SUCCESS
	elseif nt == "BT_Action_Wait" then
		local dk = readStr(props["durationKeyStr"], "")
		local baseD = if #dk > 0 and type(bb[dk]) == "number" then bb[dk] else readNum(props["duration"], 0.25)
		local dur = if baseD > 0.0 then baseD else 0.1
		local el = (agent.nodeTimers[nodeId] or 0.0) + dt
		if el >= dur then agent.nodeTimers[nodeId] = 0.0; return STATUS_SUCCESS end
		agent.nodeTimers[nodeId] = el; return STATUS_RUNNING
	elseif nt == "BT_Action_Idle" then agent.activeAnimName = "Idle"; return STATUS_SUCCESS
	elseif nt == "BT_Action_SetBool" then
		local k = readStr(props["key"], ""); if #k > 0 then bb[k] = readBool(props["value"], false) end; return STATUS_SUCCESS
	elseif nt == "BT_Action_SetFloat" then
		local k = readStr(props["key"], ""); if #k > 0 then bb[k] = readNum(props["value"], 0.0) end; return STATUS_SUCCESS
	elseif nt == "BT_Action_AddFloat" then
		local k, ak = readStr(props["key"], ""), readStr(props["amountKey"], "")
		local amt = if #ak > 0 and type(bb[ak]) == "number" then bb[ak] else readNum(props["amount"], 0.0)
		if #k > 0 then bb[k] = readNum(bb[k], 0.0) + amt end; return STATUS_SUCCESS
	elseif nt == "BT_Action_RandomRange" then
		local mn, mx, rk = readNum(props["min"], 0.0), readNum(props["max"], 1.0), readStr(props["resultKeyStr"], "")
		if #rk > 0 then bb[rk] = mn + (mx - mn) * nextRand01(agent) end; return STATUS_SUCCESS
	elseif nt == "BT_Action_ClearObjectKey" then
		local k = readStr(props["keyStr"], ""); if #k > 0 then bb[k] = nil end; return STATUS_SUCCESS
	elseif nt == "BT_Action_SelectFromClump" then
		local ok, ck = readStr(props["outputKeyStr"], ""), readStr(props["clumpKeyStr"], "")
		if #ok > 0 then bb[ok] = if #ck > 0 then ck .. "_entry0" else "clump_entry0" end; return STATUS_SUCCESS
	elseif nt == "BT_Action_Npc_PlayAnim" or nt == "BT_Action_Npc_PlayBehaviorAnim" or nt == "BT_Action_Npc_PlayAction" then
		local an = readStr(props["animName"], readStr(props["behaviorTag"], readStr(props["actionTag"], "")))
		if #an == 0 then local ak = readStr(props["animKeyStr"], ""); an = if #ak > 0 and type(bb[ak]) == "string" then bb[ak] else "NpcIdle" end
		agent.activeAnimName = an; return STATUS_SUCCESS
	elseif nt == "BT_Action_Npc_Waypoint" or nt == "BT_Action_Npc_SelectWaypoint" or nt == "BT_Action_Npc_SetLinkedWaypoint" then
		if #agent.waypoints == 0 then return STATUS_FAILURE end
		agent.waypointIndex = (agent.waypointIndex % #agent.waypoints) + 1
		local wk = readStr(props["waypointKeyStr"], ""); if #wk > 0 then bb[wk] = agent.waypoints[agent.waypointIndex] end
		return STATUS_SUCCESS
	elseif nt == "BT_Action_Npc_NavTo" then
		if #agent.waypoints == 0 then agent.isNaving = false; return STATUS_FAILURE end
		local wp = agent.waypoints[agent.waypointIndex]
		local closeRange, spd = readNum(props["closeEnoughRange"], 0.35), readNum(props["moveSpeed"], 4.0)
		local dx, dy, dz = wp.x - agent.px, wp.y - agent.py, wp.z - agent.pz
		local dist = sqrtF64Exact(dx * dx + dy * dy + dz * dz)
		if dist <= closeRange then agent.isNaving = false; return STATUS_SUCCESS end
		agent.isNaving = true; agent.dirX, agent.dirY, agent.dirZ = dx / dist, dy / dist, dz / dist
		Neon128.storeQ128(scratchMem, OFF_CUR, Neon128.fromU32Lanes(Float754.f32ToBits(agent.px), Float754.f32ToBits(agent.py), Float754.f32ToBits(agent.pz), 0))
		Neon128.storeQ128(scratchMem, OFF_TGT, Neon128.fromU32Lanes(Float754.f32ToBits(wp.x), Float754.f32ToBits(wp.y), Float754.f32ToBits(wp.z), 0))
		Neon128.storeQ128(scratchMem, OFF_VEL, Neon128.fromU32Lanes(Float754.f32ToBits(agent.vx), Float754.f32ToBits(agent.vy), Float754.f32ToBits(agent.vz), 0))
		local outPos = Slice07.smoothDamp3D_0298454C(scratchMem, OFF_CUR, OFF_TGT, OFF_VEL, Float754.f32ToBits(0.25), Float754.f32ToBits(if spd > 0.1 then spd else 4.0), Float754.f32ToBits(dt))
		local outVel = Neon128.loadQ128(scratchMem, OFF_VEL)
		agent.px, agent.py, agent.pz = Float754.f32FromBits(outPos.s0), Float754.f32FromBits(outPos.s1), Float754.f32FromBits(outPos.s2)
		agent.vx, agent.vy, agent.vz = Float754.f32FromBits(outVel.s0), Float754.f32FromBits(outVel.s1), Float754.f32FromBits(outVel.s2)
		return STATUS_RUNNING
	elseif nt == "BT_Action_Npc_LookAt" then
		if #agent.waypoints > 0 then
			local wp = agent.waypoints[agent.waypointIndex]
			local dx, dy, dz = wp.x - agent.px, wp.y - agent.py, wp.z - agent.pz
			local dist = sqrtF64Exact(dx * dx + dy * dy + dz * dz)
			if dist > 1e-4 then agent.dirX, agent.dirY, agent.dirZ = dx / dist, dy / dist, dz / dist end
		end
		return STATUS_SUCCESS
	elseif nt == "BT_Action_Npc_BecomeOrb" then agent.isOrb = true; return STATUS_SUCCESS
	elseif nt == "BT_Action_Npc_BecomeAvatar" then agent.isOrb = false; return STATUS_SUCCESS
	end
	return STATUS_SUCCESS
end

function BehaviorTreeRuntime.createNpcAgent(agentId: string, npcDef: NpcDefEntry, tree: CompiledBehaviorTree, startPos: Waypoint3D, waypoints: { Waypoint3D }, rngSeed: number?): NpcAgentState
	local bb: { [string]: any } = {}
	for k, v in pairs(tree.defaultBlackboard) do bb[k] = v end
	local seed = if rngSeed ~= nil and bit32.band(rngSeed, 0xFFFFFFFF) ~= 0 then bit32.band(rngSeed, 0xFFFFFFFF) else 0x51C0FFEE
	return {
		agentId = agentId, npcDef = npcDef, tree = tree, blackboard = bb,
		nodeTimers = {}, nodeCooldowns = {}, nodeRunOnce = {}, nodeLoopCounts = {},
		waypoints = waypoints, waypointIndex = 1,
		px = startPos.x, py = startPos.y, pz = startPos.z, vx = 0.0, vy = 0.0, vz = 0.0,
		dirX = 0.0, dirY = 0.0, dirZ = 1.0, cframeComponents = buildBasisCFrame(startPos.x, startPos.y, startPos.z, 0.0, 0.0, 1.0),
		activeAnimName = "Idle", activeAnimTimeSec = 0.0, lastRootStatus = STATUS_SUCCESS,
		tickCount = 0, rngState = seed, isNaving = false, isOrb = false, stateDigestFnv1a = FNV1A_OFFSET,
	}
end

function BehaviorTreeRuntime.stepNpcAgent(agent: NpcAgentState, dtSec: number): NpcAgentState
	if not isFinite(dtSec) then error("ERR_BT_NONFINITE_DT") end
	local cdt = if dtSec < DT_MIN then DT_MIN elseif dtSec > DT_MAX then DT_MAX else dtSec
	agent.tickCount += 1; agent.activeAnimTimeSec += cdt
	agent.lastRootStatus = evalNode(agent, agent.tree.rootId, cdt)
	agent.cframeComponents = buildBasisCFrame(agent.px, agent.py, agent.pz, agent.dirX, agent.dirY, agent.dirZ)
	local h = fnvU32(fnvU32(fnvStr(FNV1A_OFFSET, agent.activeAnimName), agent.lastRootStatus), agent.tickCount)
	h = fnvU32(fnvU32(fnvU32(h, Float754.f32ToBits(agent.px)), Float754.f32ToBits(agent.py)), Float754.f32ToBits(agent.pz))
	agent.stateDigestFnv1a = fnvU32(h, Float754.f32ToBits(agent.cframeComponents[4]))
	return agent
end

return BehaviorTreeRuntime
