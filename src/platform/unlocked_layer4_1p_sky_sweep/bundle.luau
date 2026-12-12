--!strict
--!native
--!optimize 2

--[[
	src/platform/unlocked_layer4_1p_sky_sweep/bundle.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE]
	Session 42 Phase 4 (`PLATFORM_BATCH_04`): 3,525 brand-new 1P Sky (`>= 0x00DD8000`, `>= 8 B`)
	FDEs split across 2 lean `--external-ro-elf` `LZSS v2` shards (`1,762` + `1,763`),
	strictly segregated from the frozen pure `[EKSAK 1:1]` core (`artifacts/slices.json` untouched).
]]

local UopVm = require("../../vm/aarch64_uop_vm")
local Shard0 = require("./shard_0")
local Shard1 = require("./shard_1")

export type UopImage = UopVm.UopImage

local M = {}

M.SHARDS = ({
	Shard0,
	Shard1,
} :: { UopImage })

return M
