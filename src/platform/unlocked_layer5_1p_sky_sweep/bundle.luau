--!strict
--!native
--!optimize 2

--[[
	src/platform/unlocked_layer5_1p_sky_sweep/bundle.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE]
	Session 43 Phase 4 (`PLATFORM_BATCH_05`): 3,230 brand-new non-stub FDEs
	(3,222 1P Sky `>= 0x00DD8000` + 8 3P MetaArg helpers, `>= 8 B`, `0` 4B stubs)
	split across 2 lean `--external-ro-elf` `LZSS v2` shards (`1,615` + `1,615`),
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
