--!strict
--!native
--!optimize 2

--[[
	src/platform/unlocked_layer6_1p_sky_sweep/bundle.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE]
	Session 44 Phase 4 (`PLATFORM_BATCH_06`, `G-7`): 2-shard LZSS v2 `--external-ro-elf` bundle
	for brand-new 1P Sky (`>= 0x00DD8000`) FDEs unlocked under `enableLayer6 = true`.
]]

local UopVm = require("../../vm/aarch64_uop_vm")
local Shard0 = require("./shard_0")
local Shard1 = require("./shard_1")

local Bundle = {}
Bundle.SHARDS = { Shard0, Shard1 } :: { UopVm.UopImage }

return Bundle
