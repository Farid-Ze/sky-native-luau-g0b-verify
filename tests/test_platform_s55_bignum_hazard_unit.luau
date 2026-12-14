--!strict
--!native
--!optimize 2
--[[
	tests/test_platform_s55_bignum_hazard_unit.luau
	Session 55 Phase 2 (`G-3`) Differential Unit Suite (`9/9` live + `3/3` standalone CI):
	  1. Opt-in `enableS55Bignum` isolation (`false -> 405/368`, `true -> 406/367`, `ecp_nistz256_*` fail-closed).
	  2. `PLT<bn_mul_mont>` (`0x02C4DA20` vs real ELF `0x02B28400`) across `num = 0, 1, -1, 2, 3, 4, 6, 8, 16, 32`
	     (RSA-2048), `64` (RSA-4096), `A = N - 1, B = N - 1`, `rp==ap`, `rp==bp`, `ap==bp`, `rp==ap==bp`.
	  3. Frozen pure-core `SLICE_14..16` mathematical ABI vectors (`0x0170946C`, `0x014A8F10`, `0x01ACF4DC`).
	  4. Optional live-pack section (injected in-memory only during `9/9` verification, `nil` in CI):
	     unmodified `DarknessSpawnWaveDefs.json` (54), `RadianceSpawnDefs.json` (47), `StormSpawnerDefs.json` (23),
	     plus real `CandleSpace` & `Dawn` `TGCL` `EnvNode`s.
]]

local AArch64Cpu = require("../src/vm/aarch64_cpu")
local UopVm = require("../src/vm/aarch64_uop_vm")
local Memory = require("../src/vm/memory")
local _ = UopVm
local Int64 = require("../src/vm/int64")
local Float754 = require("../src/vm/float754")
local SkyEnvVarsLerp = require("../src/core/sky_envvars_polymorphic_lerp")
local SkyCloudAndMC = require("../src/core/sky_cloud_voxel_and_marching_cubes")
local SkyPrngU64 = require("../src/core/sky_prng_uniform_u64_umulh")
local PlatformBridge = require("../src/platform/platform_bridge")
local AssetVfsLoader = require("../src/platform/asset_vfs_loader")
local LevelTgclParser = require("../src/platform/level_tgcl_parser")
local WorldHazardEnvRuntime = require("../src/platform/world_hazard_env_runtime")

local __S55_UNIT_LIVE_PACK_BUF: buffer? = nil

local ARENA = 0x60000000
local PLT_BN_MUL_MONT = 0x02C4DA20
local PLT_ECP_MUL_MONT = 0x02C4DA50

local outChunks: { string } = {}
local function emitTag(t: string) table.insert(outChunks, t .. "\n") end
local function emitU32(v: number)
	local b = buffer.create(4); buffer.writeu32(b, 0, bit32.band(v, 0xFFFFFFFF)); table.insert(outChunks, buffer.tostring(b))
end

-- Exact SplitMix64 generator matching Python census/verifier bit-for-bit via Int64
local function splitMixStep(xLo: number, xHi: number): (number, number, number, number)
	local nLo, nHi = Int64.add64(xLo, xHi, 0x7F4A7C15, 0x9E3779B9)
	local zLo, zHi = nLo, nHi
	local sLo, sHi = Int64.shr64(zLo, zHi, 30)
	zLo, zHi = bit32.bxor(zLo, sLo), bit32.bxor(zHi, sHi)
	zLo, zHi = Int64.mul64(zLo, zHi, 0x1CE4E5B9, 0xBF58476D)
	sLo, sHi = Int64.shr64(zLo, zHi, 27)
	zLo, zHi = bit32.bxor(zLo, sLo), bit32.bxor(zHi, sHi)
	zLo, zHi = Int64.mul64(zLo, zHi, 0x133111EB, 0x94D049BB)
	sLo, sHi = Int64.shr64(zLo, zHi, 31)
	zLo, zHi = bit32.bxor(zLo, sLo), bit32.bxor(zHi, sHi)
	return nLo, nHi, zLo, zHi
end

local function genLimbs(seed: number, num: number, forceOdd: boolean): { { lo: number, hi: number } }
	local xLo, xHi = bit32.band(seed, 0xFFFFFFFF), 0
	local out: { { lo: number, hi: number } } = table.create(num)
	for i = 1, num do
		local zLo, zHi
		xLo, xHi, zLo, zHi = splitMixStep(xLo, xHi)
		out[i] = { lo = zLo, hi = zHi }
	end
	if forceOdd and num > 0 then
		out[1].lo = bit32.bor(out[1].lo, 1)
		out[num].hi = bit32.bor(out[num].hi, 0x80000000)
	end
	return out
end

-- Exact -N[0]^{-1} mod 2^64 via Newton-Raphson in Int64
local function montN0_64(nLo: number, nHi: number): (number, number)
	local invLo, invHi = 1, 0
	for _ = 1, 6 do
		local pLo, pHi = Int64.mul64(nLo, nHi, invLo, invHi)
		local twoMinusLo, twoMinusHi = Int64.sub64(2, 0, pLo, pHi)
		invLo, invHi = Int64.mul64(invLo, invHi, twoMinusLo, twoMinusHi)
	end
	return Int64.sub64(0, 0, invLo, invHi)
end

-- Ensure A < N by clearing top bit of A if needed (deterministic, identical in Python)
local function clampBelowN(a: { { lo: number, hi: number } }, n: { { lo: number, hi: number } })
	local k = #a
	a[k].hi = bit32.band(a[k].hi, 0x7FFFFFFF)
	local _ = n
end

local function writeLimbs(cpu: AArch64Cpu.CpuState, va: number, limbs: { { lo: number, hi: number } })
	for i = 1, #limbs do
		local off = (i - 1) * 8
		AArch64Cpu.storeU32(cpu, va + off, limbs[i].lo)
		AArch64Cpu.storeU32(cpu, va + off + 4, limbs[i].hi)
	end
end

local function hashGuestBytes(cpu: AArch64Cpu.CpuState, va: number, nBytes: number): number
	local h = 0x811C9DC5
	for i = 0, nBytes - 1 do
		local x = bit32.bxor(h, AArch64Cpu.loadU8(cpu, va + i))
		local lo = bit32.band(x, 0xFFFF) * 16777619
		local hi = bit32.band(bit32.rshift(x, 16) * 16777619, 0xFFFF)
		h = bit32.band(lo + hi * 65536, 0xFFFFFFFF)
	end
	return h
end

-- 1. Opt-in isolation & fail-closed guards
emitTag("S55_UNIT_OPTIN_ISOLATION")
local cpuDef = AArch64Cpu.create(Memory.createLinear(0x10000))
AArch64Cpu.mountElfZeroSpan(cpuDef, ARENA, 0x20000, false)
local pDef = PlatformBridge.attach(cpuDef, PlatformBridge.new({ enableS54Syscall = true }))
assert(pDef.implementedPltBoundCount == 405 and pDef.failClosedPltBoundCount == 368)
emitU32(pDef.implementedPltBoundCount); emitU32(pDef.failClosedPltBoundCount)
local okTrapDef, errTrapDef = pcall(function() cpuDef.fnTable[PLT_BN_MUL_MONT](cpuDef) end)
assert(not okTrapDef and string.find(tostring(errTrapDef), "sym=bn_mul_mont", 1, true) ~= nil)
emitU32(1)

local cpu = AArch64Cpu.create(Memory.createLinear(0x10000))
AArch64Cpu.mountElfZeroSpan(cpu, ARENA, 0x20000, false)
local p55 = PlatformBridge.attach(cpu, PlatformBridge.new({ enableS55Bignum = true }))
assert(p55.implementedPltBoundCount == 406 and p55.failClosedPltBoundCount == 367)
emitU32(p55.implementedPltBoundCount); emitU32(p55.failClosedPltBoundCount)
local okTrapEcp, errTrapEcp = pcall(function() cpu.fnTable[PLT_ECP_MUL_MONT](cpu) end)
assert(not okTrapEcp and string.find(tostring(errTrapEcp), "sym=ecp_nistz256_mul_mont", 1, true) ~= nil)
emitU32(1)
local okEmptyCat, _, errEmptyCat = WorldHazardEnvRuntime.loadCatalog(nil, nil, nil)
assert(not okEmptyCat and errEmptyCat == "FAIL_CLOSED_MISSING_WORLD_HAZARD_JSON")
emitU32(1)

-- 2. PLT<bn_mul_mont> (0x02C4DA20) edge cases + num=2..64 + max_n_minus_1 + aliasing/squaring
emitTag("S55_UNIT_BN_MUL_MONT_18_VECTORS")
local apVa, bpVa, npVa, n0Va, rpVa = ARENA + 0x1000, ARENA + 0x2000, ARENA + 0x3000, ARENA + 0x4000, ARENA + 0x5000
for _, badNum in { 0, 1, 0xFFFFFFFF } do
	for i = 0, 15 do AArch64Cpu.storeU8(cpu, rpVa + i, 0xCC) end
	AArch64Cpu.setX(cpu, 0, rpVa, 0); AArch64Cpu.setX(cpu, 1, apVa, 0); AArch64Cpu.setX(cpu, 2, bpVa, 0)
	AArch64Cpu.setX(cpu, 3, npVa, 0); AArch64Cpu.setX(cpu, 4, n0Va, 0); AArch64Cpu.setX(cpu, 5, badNum, 0)
	cpu.fnTable[PLT_BN_MUL_MONT](cpu)
	local rLo, _ = AArch64Cpu.getX(cpu, 0)
	assert(rLo == 0)
	emitU32(rLo); emitU32(hashGuestBytes(cpu, rpVa, 16))
end

local vectors: { { num: number, mode: string, seed: number } } = {
	{ num = 2, mode = "normal", seed = 0x1001 },
	{ num = 3, mode = "normal", seed = 0x1002 },
	{ num = 4, mode = "normal", seed = 0x1003 },
	{ num = 6, mode = "normal", seed = 0x1004 },
	{ num = 8, mode = "normal", seed = 0x1005 },
	{ num = 16, mode = "normal", seed = 0x1006 },
	{ num = 32, mode = "normal", seed = 0x1007 },
	{ num = 64, mode = "normal", seed = 0x1008 },
	{ num = 4, mode = "max_n_minus_1", seed = 0x1009 },
	{ num = 32, mode = "max_n_minus_1", seed = 0x100A },
	{ num = 6, mode = "rp_eq_ap", seed = 0x100B },
	{ num = 6, mode = "rp_eq_bp", seed = 0x100C },
	{ num = 6, mode = "ap_eq_bp", seed = 0x100D },
	{ num = 32, mode = "ap_eq_bp", seed = 0x100E },
	{ num = 8, mode = "rp_eq_ap_eq_bp", seed = 0x100F },
}

for _, vec in vectors do
	local num, mode, seed = vec.num, vec.mode, vec.seed
	local nL = genLimbs(bit32.bxor(seed, 0xAAAA5555), num, true)
	local aL: { { lo: number, hi: number } }
	local bL: { { lo: number, hi: number } }
	if mode == "max_n_minus_1" then
		aL = table.create(num); bL = table.create(num)
		for i = 1, num do
			local lo = if i == 1 then bit32.band(nL[i].lo - 1, 0xFFFFFFFF) else nL[i].lo
			aL[i] = { lo = lo, hi = nL[i].hi }; bL[i] = { lo = lo, hi = nL[i].hi }
		end
	else
		aL = genLimbs(bit32.bxor(seed, 0x12345678), num, false); clampBelowN(aL, nL)
		bL = if mode == "ap_eq_bp" or mode == "rp_eq_ap_eq_bp" then aL else genLimbs(bit32.bxor(seed, 0x87654321), num, false)
		if bL ~= aL then clampBelowN(bL, nL) end
	end
	local n0Lo, n0Hi = montN0_64(nL[1].lo, nL[1].hi)
	writeLimbs(cpu, npVa, nL)
	AArch64Cpu.storeU32(cpu, n0Va, n0Lo); AArch64Cpu.storeU32(cpu, n0Va + 4, n0Hi)
	local useAp, useBp, useRp = apVa, bpVa, rpVa
	writeLimbs(cpu, apVa, aL)
	if mode == "ap_eq_bp" then useBp = apVa
	elseif mode == "rp_eq_ap" then useRp = apVa; writeLimbs(cpu, bpVa, bL)
	elseif mode == "rp_eq_bp" then writeLimbs(cpu, bpVa, bL); useRp = bpVa
	elseif mode == "rp_eq_ap_eq_bp" then useBp = apVa; useRp = apVa
	else writeLimbs(cpu, bpVa, bL) end

	AArch64Cpu.setX(cpu, 0, useRp, 0); AArch64Cpu.setX(cpu, 1, useAp, 0); AArch64Cpu.setX(cpu, 2, useBp, 0)
	AArch64Cpu.setX(cpu, 3, npVa, 0); AArch64Cpu.setX(cpu, 4, n0Va, 0); AArch64Cpu.setX(cpu, 5, num, 0)
	cpu.fnTable[PLT_BN_MUL_MONT](cpu)
	local retLo, _ = AArch64Cpu.getX(cpu, 0)
	assert(retLo == 1)
	emitU32(retLo); emitU32(hashGuestBytes(cpu, useRp, num * 8))
end

-- 3. Standalone SLICE_14..16 deterministic ABI proof
emitTag("S55_UNIT_SLICE14_15_16_ABI")
local mem = Memory.createLinear(512)
Memory.writeu64(mem.buf, 0, 0x13579BDF, 0); Memory.writeu64(mem.buf, 8, 0, 0); Memory.writeu64(mem.buf, 16, 99, 0)
for _ = 1, 6 do local dLo, _ = SkyPrngU64.sampleUniformU64_01ACF4DC(mem, 0, 0, 8); emitU32(dLo) end
buffer.writeu32(mem.buf, 0x20, 2); buffer.writeu32(mem.buf, 0x24, 1); buffer.writeu32(mem.buf, 0x28, 3)
buffer.writeu32(mem.buf, 0x30, 32); buffer.writeu32(mem.buf, 0x34, 16); buffer.writeu32(mem.buf, 0x38, 32)
buffer.writeu32(mem.buf, 0x40, 17); buffer.writeu32(mem.buf, 0x44, 0xFFFFFFF7); buffer.writeu32(mem.buf, 0x48, 25)
local flat = SkyCloudAndMC.cloudSparseGridStep_014A8F10(mem, 0x20, 0x30, 0x40, 8)
emitU32(flat); emitU32(buffer.readu32(mem.buf, 0x20)); emitU32(buffer.readu32(mem.buf, 0x24)); emitU32(buffer.readu32(mem.buf, 0x28))
buffer.writeu32(mem.buf, 0x60, 10); buffer.writeu32(mem.buf, 0x64, 0)
buffer.writeu32(mem.buf, 0x80, Float754.f32ToBits(0.25)); buffer.writeu32(mem.buf, 0x84, Float754.f32ToBits(0.5))
buffer.writeu32(mem.buf, 0x88, Float754.f32ToBits(0.75)); buffer.writeu32(mem.buf, 0x8C, Float754.f32ToBits(1.0))
buffer.writeu32(mem.buf, 0xC0, Float754.f32ToBits(0.85)); buffer.writeu32(mem.buf, 0xC4, Float754.f32ToBits(0.2))
buffer.writeu32(mem.buf, 0xC8, Float754.f32ToBits(0.35)); buffer.writeu32(mem.buf, 0xCC, Float754.f32ToBits(1.0))
SkyEnvVarsLerp.envVarLerp_0170946C(mem, 0x60, 0x80, 0xC0, 0x100, Float754.f32ToBits(0.375))
for o = 0, 12, 4 do emitU32(buffer.readu32(mem.buf, 0x100 + o)) end

-- 4. Optional Live-Pack WorldHazardEnvRuntime over unmodified Sky 0.35.2 JSONs & TGCL EnvNodes
if __S55_UNIT_LIVE_PACK_BUF == nil then
	emitU32(0)
else
	emitU32(1)
	emitTag("S55_UNIT_LIVE_WORLD_HAZARD_ENV")
	local pack = __S55_UNIT_LIVE_PACK_BUF :: buffer
	local vfs = p55.vfs
	local mountSummary = AssetVfsLoader.parseAndMountPack(vfs, pack)
	emitU32(mountSummary.entryCount)
	local okCat, catOpt, errCat = WorldHazardEnvRuntime.loadCatalog(
		vfs.files["Data/Resources/DarknessSpawnWaveDefs.json"].data,
		vfs.files["Data/Resources/RadianceSpawnDefs.json"].data,
		vfs.files["Data/Resources/StormSpawnerDefs.json"].data
	)
	assert(okCat and catOpt ~= nil, tostring(errCat))
	local cat = catOpt :: WorldHazardEnvRuntime.WorldHazardCatalog
	emitU32(cat.darknessWaveCount); emitU32(#cat.radianceList); emitU32(cat.stormSpawnerCount)

	local csTgcl = LevelTgclParser.parse(vfs.files["Data/Levels/CandleSpace/Objects.level.bin"].data)
	local dnTgcl = LevelTgclParser.parse(vfs.files["Data/Levels/Dawn/Objects.level.bin"].data)
	assert(#csTgcl.envNodes >= 2 and #dnTgcl.envNodes >= 2)
	emitU32(#csTgcl.envNodes); emitU32(#dnTgcl.envNodes)

	local st = WorldHazardEnvRuntime.newState(cat, 0x55AA1234, 0, "CandleSpace")
	local okW1, sp1 = WorldHazardEnvRuntime.startStormWave(st, "intensity_1,2_night_desert", 1, 10, 0, -20)
	assert(okW1 and sp1 > 0)
	emitU32(sp1)
	local firstId = st.hazards[1].hazardId
	local okFar, _, errFar = WorldHazardEnvRuntime.burnDarknessPlant(st, firstId, 999, 0, 999, 12)
	assert(not okFar and errFar == "OUT_OF_RANGE")
	local okBurn, wax1 = WorldHazardEnvRuntime.burnDarknessPlant(st, firstId, st.hazards[1].posX + 1, 0, st.hazards[1].posZ, 12)
	assert(okBurn and wax1 > 0)
	local okDup, _, errDup = WorldHazardEnvRuntime.burnDarknessPlant(st, firstId, st.hazards[1].posX, 0, st.hazards[1].posZ, 12)
	assert(not okDup and errDup == "ALREADY_BURNED")
	emitU32(wax1)

	-- Radiance harvest + daily cap rejection (Prairie_Island has small_per_day = 0!)
	local okZeroCap, _, errZeroCap = WorldHazardEnvRuntime.harvestRadianceNode(st, "Prairie_Island", "small")
	assert(not okZeroCap and errZeroCap == "DAILY_CAP_SMALL")
	for _ = 1, 6 do
		local okR, rew = WorldHazardEnvRuntime.harvestRadianceNode(st, "Prairie_NestAndKeeper", "large")
		assert(okR and rew ~= nil)
	end
	local okCapHit, _, errCapHit = WorldHazardEnvRuntime.harvestRadianceNode(st, "Prairie_NestAndKeeper", "large")
	assert(not okCapHit and errCapHit == "DAILY_CAP_LARGE")
	emitU32(st.waxCollected)

	-- Multi-step SLICE_14 EnvNode interpolation + SLICE_15 cloud sparse-grid step
	WorldHazardEnvRuntime.stepFixed(st, 0.016, csTgcl.envNodes[1], csTgcl.envNodes[2], 0.5, 13, -5, 9, 8)
	WorldHazardEnvRuntime.stepFixed(st, 0.016, dnTgcl.envNodes[1], dnTgcl.envNodes[2], 0.25, -7, 11, 4, 8)
	local okW3, sp3 = WorldHazardEnvRuntime.startStormWave(st, "intensity_1,2_night_desert", 3, -5, 2, 12)
	assert(okW3 and sp3 > 0)
	emitU32(sp3); emitU32(st.acceptedActions); emitU32(st.rejectedActions)
	emitU32(WorldHazardEnvRuntime.stateDigestFnv1a(st))
end

local full = table.concat(outChunks)
local outBuf = buffer.create(#full)
buffer.writestring(outBuf, 0, full)
return outBuf
