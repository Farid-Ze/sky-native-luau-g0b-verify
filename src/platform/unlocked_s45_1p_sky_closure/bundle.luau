--!strict
--!native
--!optimize 2

--[[
	src/platform/unlocked_s45_1p_sky_closure/bundle.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE]
	Session 45 Phase 3 (PLATFORM_BATCH_07 — 281 Brand-New 100.0% 1P Sky Closure FDEs).
	Strictly segregated from frozen pure [EKSAK 1:1] core (artifacts/slices.json untouched).
]]

local UopVm = require("../../vm/aarch64_uop_vm")
local Shard0 = require("./shard_0")
local Shard1 = require("./shard_1")

local Bundle = {}
Bundle.CLASSIFICATION = "[TERBATAS_PLATFORM_BRIDGE]"
Bundle.SHARDS = { Shard0, Shard1 } :: { UopVm.UopImage }
Bundle.TOTAL_FDES = 281

return Bundle
