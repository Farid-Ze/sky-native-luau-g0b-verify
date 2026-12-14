--!strict
--!native
--!optimize 2

--[[
	src/platform/yoga_self_plt_table.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 58 Phase 2 (`G-3`): Canonical sorted table of all 133 Meta Yoga `libBootloader.so[self_plt]`
	stub RVAs mapped 1-to-1 to their real in-ELF `.dynsym` `.text` RVAs (`66` already in frozen pure core,
	`67` unmounted -> fail-closed unless compiled). Strictly opt-in behind `enableS58YogaSelfPlt = true`.
	Zero Roblox globals, zero approximations: forwards directly via `AArch64Cpu.tailCallIndirect`.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")

type CpuState = AArch64Cpu.CpuState

export type YogaSelfPltEntry = {
	sym: string,
	pltRva: number,
	targetRva: number,
}

local YogaSelfPltTable = {}

YogaSelfPltTable.COUNT = 133

YogaSelfPltTable.YOGA_SELF_PLT_TARGETS = {
	{ sym = "YGConfigFree", pltRva = 0x02C4CE60, targetRva = 0x02AC713C },
	{ sym = "YGConfigGetDefault", pltRva = 0x02C4D950, targetRva = 0x02ABF710 },
	{ sym = "YGConfigNew", pltRva = 0x02C4CD20, targetRva = 0x02AC8524 },
	{ sym = "YGConfigSetLogger", pltRva = 0x02C4CD30, targetRva = 0x02ABF0E8 },
	{ sym = "YGNodeCalculateLayout", pltRva = 0x02C4CDC0, targetRva = 0x02AC6774 },
	{ sym = "YGNodeCalculateLayoutWithContext", pltRva = 0x02C4D980, targetRva = 0x02AC7E5C },
	{ sym = "YGNodeCanUseCachedMeasurement", pltRva = 0x02C4D9A0, targetRva = 0x02AC7378 },
	{ sym = "YGNodeClone", pltRva = 0x02C4D550, targetRva = 0x02AC6A20 },
	{ sym = "YGNodeFree", pltRva = 0x02C4CE20, targetRva = 0x02AC52DC },
	{ sym = "YGNodeFreeRecursiveWithCleanupFunc", pltRva = 0x02C4D990, targetRva = 0x02AC6C08 },
	{ sym = "YGNodeGetChild", pltRva = 0x02C4CD10, targetRva = 0x02AC7CE4 },
	{ sym = "YGNodeGetChildCount", pltRva = 0x02C4CD00, targetRva = 0x02ABEC8C },
	{ sym = "YGNodeGetContext", pltRva = 0x02C4CE30, targetRva = 0x02AC653C },
	{ sym = "YGNodeGetOwner", pltRva = 0x02C4CDE0, targetRva = 0x02ABF0D4 },
	{ sym = "YGNodeHasMeasureFunc", pltRva = 0x02C4CD40, targetRva = 0x02ABF464 },
	{ sym = "YGNodeInsertChild", pltRva = 0x02C4CE40, targetRva = 0x02AC6644 },
	{ sym = "YGNodeLayoutGetBorder", pltRva = 0x02C4CDA0, targetRva = 0x02AC8590 },
	{ sym = "YGNodeLayoutGetHeight", pltRva = 0x02C4CD70, targetRva = 0x02AC5920 },
	{ sym = "YGNodeLayoutGetLeft", pltRva = 0x02C4CD80, targetRva = 0x02AC5274 },
	{ sym = "YGNodeLayoutGetPadding", pltRva = 0x02C4CDB0, targetRva = 0x02AC5F74 },
	{ sym = "YGNodeLayoutGetTop", pltRva = 0x02C4CD90, targetRva = 0x02AC79C8 },
	{ sym = "YGNodeLayoutGetWidth", pltRva = 0x02C4CD60, targetRva = 0x02ABF288 },
	{ sym = "YGNodeMarkDirty", pltRva = 0x02C4CE50, targetRva = 0x02AC7E08 },
	{ sym = "YGNodeNewWithConfig", pltRva = 0x02C4CE00, targetRva = 0x02AC7C54 },
	{ sym = "YGNodeRemoveChild", pltRva = 0x02C4CDF0, targetRva = 0x02AC5AC8 },
	{ sym = "YGNodeSetContext", pltRva = 0x02C4CE10, targetRva = 0x02AC6AF0 },
	{ sym = "YGNodeSetMeasureFunc", pltRva = 0x02C4CD50, targetRva = 0x02AC911C },
	{ sym = "YGNodeStyleSetAlignContent", pltRva = 0x02C4D070, targetRva = 0x02ABF644 },
	{ sym = "YGNodeStyleSetAlignItems", pltRva = 0x02C4D040, targetRva = 0x02AC88F4 },
	{ sym = "YGNodeStyleSetAlignSelf", pltRva = 0x02C4D050, targetRva = 0x02AC5CB8 },
	{ sym = "YGNodeStyleSetAspectRatio", pltRva = 0x02C4CFE0, targetRva = 0x02ABF4A8 },
	{ sym = "YGNodeStyleSetBorder", pltRva = 0x02C4CEF0, targetRva = 0x02ABF96C },
	{ sym = "YGNodeStyleSetDisplay", pltRva = 0x02C4CE70, targetRva = 0x02AC5854 },
	{ sym = "YGNodeStyleSetFlexDirection", pltRva = 0x02C4D020, targetRva = 0x02AC79DC },
	{ sym = "YGNodeStyleSetFlexGrow", pltRva = 0x02C4D000, targetRva = 0x02AC7C1C },
	{ sym = "YGNodeStyleSetFlexShrink", pltRva = 0x02C4D010, targetRva = 0x02ABF570 },
	{ sym = "YGNodeStyleSetFlexWrap", pltRva = 0x02C4D060, targetRva = 0x02AC7178 },
	{ sym = "YGNodeStyleSetGap", pltRva = 0x02C4CDD0, targetRva = 0x02AC845C },
	{ sym = "YGNodeStyleSetHeight", pltRva = 0x02C4CF50, targetRva = 0x02AC9AE4 },
	{ sym = "YGNodeStyleSetHeightAuto", pltRva = 0x02C4CF30, targetRva = 0x02AC5A98 },
	{ sym = "YGNodeStyleSetHeightPercent", pltRva = 0x02C4CF40, targetRva = 0x02AC51EC },
	{ sym = "YGNodeStyleSetJustifyContent", pltRva = 0x02C4D030, targetRva = 0x02AC7070 },
	{ sym = "YGNodeStyleSetMargin", pltRva = 0x02C4CEC0, targetRva = 0x02AC60DC },
	{ sym = "YGNodeStyleSetMarginAuto", pltRva = 0x02C4CEA0, targetRva = 0x02AC7994 },
	{ sym = "YGNodeStyleSetMarginPercent", pltRva = 0x02C4CEB0, targetRva = 0x02ABF4E0 },
	{ sym = "YGNodeStyleSetMaxHeight", pltRva = 0x02C4CFD0, targetRva = 0x02AC5C14 },
	{ sym = "YGNodeStyleSetMaxHeightPercent", pltRva = 0x02C4CFC0, targetRva = 0x02AC59C8 },
	{ sym = "YGNodeStyleSetMaxWidth", pltRva = 0x02C4CF80, targetRva = 0x02AC6B04 },
	{ sym = "YGNodeStyleSetMaxWidthPercent", pltRva = 0x02C4CFB0, targetRva = 0x02AC4EE8 },
	{ sym = "YGNodeStyleSetMinHeight", pltRva = 0x02C4CF70, targetRva = 0x02AC695C },
	{ sym = "YGNodeStyleSetMinHeightPercent", pltRva = 0x02C4CFA0, targetRva = 0x02AC6E48 },
	{ sym = "YGNodeStyleSetMinWidth", pltRva = 0x02C4CF60, targetRva = 0x02AC61AC },
	{ sym = "YGNodeStyleSetMinWidthPercent", pltRva = 0x02C4CF90, targetRva = 0x02ABF1B8 },
	{ sym = "YGNodeStyleSetOverflow", pltRva = 0x02C4D080, targetRva = 0x02ABF370 },
	{ sym = "YGNodeStyleSetPadding", pltRva = 0x02C4CEE0, targetRva = 0x02AC4E5C },
	{ sym = "YGNodeStyleSetPaddingPercent", pltRva = 0x02C4CED0, targetRva = 0x02ABF108 },
	{ sym = "YGNodeStyleSetPosition", pltRva = 0x02C4CE90, targetRva = 0x02ABF5A8 },
	{ sym = "YGNodeStyleSetPositionPercent", pltRva = 0x02C4CE80, targetRva = 0x02AC89D0 },
	{ sym = "YGNodeStyleSetPositionType", pltRva = 0x02C4CFF0, targetRva = 0x02ABEBC0 },
	{ sym = "YGNodeStyleSetWidth", pltRva = 0x02C4CF20, targetRva = 0x02AC9B68 },
	{ sym = "YGNodeStyleSetWidthAuto", pltRva = 0x02C4CF10, targetRva = 0x02AC6168 },
	{ sym = "YGNodeStyleSetWidthPercent", pltRva = 0x02C4CF00, targetRva = 0x02ABFA74 },
	{ sym = "_ZN6YGNode11insertChildEPS_j", pltRva = 0x02C4D630, targetRva = 0x02AC9E40 },
	{ sym = "_ZN6YGNode11removeChildEPS_", pltRva = 0x02C4D8E0, targetRva = 0x02ACD5C0 },
	{ sym = "_ZN6YGNode11setPositionE11YGDirectionfff", pltRva = 0x02C4D800, targetRva = 0x02ACC374 },
	{ sym = "_ZN6YGNode12replaceChildEPS_j", pltRva = 0x02C4D760, targetRva = 0x02ACB230 },
	{ sym = "_ZN6YGNode13clearChildrenEv", pltRva = 0x02C4D750, targetRva = 0x02ACB1E0 },
	{ sym = "_ZN6YGNode14isNodeFlexibleEv", pltRva = 0x02C4D740, targetRva = 0x02ACB0A0 },
	{ sym = "_ZN6YGNode14setMeasureFuncEPF6YGSizePS_f13YGMeasureModefS2_E", pltRva = 0x02C4D860, targetRva = 0x02ACC9A4 },
	{ sym = "_ZN6YGNode15setLayoutBorderEfi", pltRva = 0x02C4D8F0, targetRva = 0x02ACD658 },
	{ sym = "_ZN6YGNode15setLayoutMarginEfi", pltRva = 0x02C4D8D0, targetRva = 0x02ACD2C8 },
	{ sym = "_ZN6YGNode16resolveDimensionEv", pltRva = 0x02C4D660, targetRva = 0x02ACA30C },
	{ sym = "_ZN6YGNode16resolveDirectionE11YGDirection", pltRva = 0x02C4D830, targetRva = 0x02ACC6B8 },
	{ sym = "_ZN6YGNode16setLayoutPaddingEfi", pltRva = 0x02C4D770, targetRva = 0x02ACB4E8 },
	{ sym = "_ZN6YGNode17setLayoutPositionEfi", pltRva = 0x02C4D640, targetRva = 0x02ACA028 },
	{ sym = "_ZN6YGNode18setLayoutDimensionEfi", pltRva = 0x02C4D670, targetRva = 0x02ACA788 },
	{ sym = "_ZN6YGNode18setLayoutDirectionE11YGDirection", pltRva = 0x02C4D7D0, targetRva = 0x02ACBEA8 },
	{ sym = "_ZN6YGNode20setLayoutHadOverflowEb", pltRva = 0x02C4D7E0, targetRva = 0x02ACBF34 },
	{ sym = "_ZN6YGNode21cloneChildrenIfNeededEPv", pltRva = 0x02C4D920, targetRva = 0x02ACD910 },
	{ sym = "_ZN6YGNode21markDirtyAndPropagateEv", pltRva = 0x02C4D6D0, targetRva = 0x02ACCEDC },
	{ sym = "_ZN6YGNode26setLayoutComputedFlexBasisE15YGFloatOptional", pltRva = 0x02C4D910, targetRva = 0x02ACD8FC },
	{ sym = "_ZN6YGNode26setLayoutMeasuredDimensionEfi", pltRva = 0x02C4D820, targetRva = 0x02ACC6A0 },
	{ sym = "_ZN6YGNode30markDirtyAndPropagateDownwardsEv", pltRva = 0x02C4D7B0, targetRva = 0x02ACB918 },
	{ sym = "_ZN6YGNode36setLayoutComputedFlexBasisGenerationEj", pltRva = 0x02C4D790, targetRva = 0x02ACB74C },
	{ sym = "_ZN6YGNode5printEPv", pltRva = 0x02C4D8B0, targetRva = 0x02ACCF6C },
	{ sym = "_ZN6YGNode5resetEv", pltRva = 0x02C4D880, targetRva = 0x02ACCADC },
	{ sym = "_ZN6YGNode7measureEf13YGMeasureModefS0_Pv", pltRva = 0x02C4D7C0, targetRva = 0x02ACBE64 },
	{ sym = "_ZN6YGNode8baselineEffPv", pltRva = 0x02C4D720, targetRva = 0x02ACAF08 },
	{ sym = "_ZN6YGNode8setDirtyEb", pltRva = 0x02C4D7F0, targetRva = 0x02ACC310 },
	{ sym = "_ZN6YGNode9setConfigEP8YGConfig", pltRva = 0x02C4D6C0, targetRva = 0x02ACA9F0 },
	{ sym = "_ZN6YGNodeC1EP8YGConfig", pltRva = 0x02C4D890, targetRva = 0x02ACD6E0 },
	{ sym = "_ZN6YGNodeC2EP8YGConfig", pltRva = 0x02C4D900, targetRva = 0x02ACD6E0 },
	{ sym = "_ZN8YGConfig10setContextEPv", pltRva = 0x02C4D530, targetRva = 0x02ABE7D8 },
	{ sym = "_ZN8YGConfig12removeErrataE8YGErrata", pltRva = 0x02C4D580, targetRva = 0x02ABE904 },
	{ sym = "_ZN8YGConfig17setUseWebDefaultsEb", pltRva = 0x02C4D590, targetRva = 0x02ABE920 },
	{ sym = "_ZN8YGConfig18setShouldPrintTreeEb", pltRva = 0x02C4D610, targetRva = 0x02ABEAF0 },
	{ sym = "_ZN8YGConfig19setPointScaleFactorEf", pltRva = 0x02C4CCF0, targetRva = 0x02ABE7C4 },
	{ sym = "_ZN8YGConfig20setCloneNodeCallbackEPFP6YGNodeS1_S1_iE", pltRva = 0x02C4D570, targetRva = 0x02ABE8C4 },
	{ sym = "_ZN8YGConfig29setExperimentalFeatureEnabledE21YGExperimentalFeatureb", pltRva = 0x02C4D500, targetRva = 0x02ABE74C },
	{ sym = "_ZN8YGConfig9addErrataE8YGErrata", pltRva = 0x02C4D520, targetRva = 0x02ABE7A8 },
	{ sym = "_ZN8YGConfig9setErrataE8YGErrata", pltRva = 0x02C4D5E0, targetRva = 0x02ABEA90 },
	{ sym = "_ZN8YGConfig9setLoggerEPFiPS_P6YGNode10YGLogLevelPKcSt9__va_listE", pltRva = 0x02C4D560, targetRva = 0x02ABE878 },
	{ sym = "_ZN8YGConfigC1EPFiPS_P6YGNode10YGLogLevelPKcSt9__va_listE", pltRva = 0x02C4D620, targetRva = 0x02ABE898 },
	{ sym = "_ZN8facebook4yoga5Event7publishERK6YGNodeNS1_4TypeERKNS1_4DataE", pltRva = 0x02C4D970, targetRva = 0x02ACE99C },
	{ sym = "_ZN8facebook4yoga6detail3Log3logEP6YGNode10YGLogLevelPvPKcz", pltRva = 0x02C4D960, targetRva = 0x02ACE814 },
	{ sym = "_ZNK6YGNode13getGapForAxisE15YGFlexDirectionf", pltRva = 0x02C4D840, targetRva = 0x02ACC750 },
	{ sym = "_ZNK6YGNode15resolveFlexGrowEv", pltRva = 0x02C4D850, targetRva = 0x02ACC960 },
	{ sym = "_ZNK6YGNode16getLeadingBorderE15YGFlexDirection", pltRva = 0x02C4D710, targetRva = 0x02ACB248 },
	{ sym = "_ZNK6YGNode16getLeadingMarginE15YGFlexDirectionf", pltRva = 0x02C4D6A0, targetRva = 0x02ACB974 },
	{ sym = "_ZNK6YGNode16getMarginForAxisE15YGFlexDirectionf", pltRva = 0x02C4D690, targetRva = 0x02ACA9A8 },
	{ sym = "_ZNK6YGNode17getLeadingPaddingE15YGFlexDirectionf", pltRva = 0x02C4D700, targetRva = 0x02ACD2E0 },
	{ sym = "_ZNK6YGNode17getTrailingBorderE15YGFlexDirection", pltRva = 0x02C4D8C0, targetRva = 0x02ACD028 },
	{ sym = "_ZNK6YGNode17getTrailingMarginE15YGFlexDirectionf", pltRva = 0x02C4D6B0, targetRva = 0x02ACC05C },
	{ sym = "_ZNK6YGNode17resolveFlexShrinkEv", pltRva = 0x02C4D870, targetRva = 0x02ACCA38 },
	{ sym = "_ZNK6YGNode18getLeadingPositionE15YGFlexDirectionf", pltRva = 0x02C4D650, targetRva = 0x02ACA040 },
	{ sym = "_ZNK6YGNode18getTrailingPaddingE15YGFlexDirectionf", pltRva = 0x02C4D8A0, targetRva = 0x02ACCBFC },
	{ sym = "_ZNK6YGNode18marginLeadingValueE15YGFlexDirection", pltRva = 0x02C4D810, targetRva = 0x02ACC550 },
	{ sym = "_ZNK6YGNode19getTrailingPositionE15YGFlexDirectionf", pltRva = 0x02C4D6E0, targetRva = 0x02ACAB1C },
	{ sym = "_ZNK6YGNode19marginTrailingValueE15YGFlexDirection", pltRva = 0x02C4D780, targetRva = 0x02ACB500 },
	{ sym = "_ZNK6YGNode19resolveFlexBasisPtrEv", pltRva = 0x02C4D730, targetRva = 0x02ACAF4C },
	{ sym = "_ZNK6YGNode20isTrailingPosDefinedE15YGFlexDirection", pltRva = 0x02C4D680, targetRva = 0x02ACA7A0 },
	{ sym = "_ZNK6YGNode24isLeadingPositionDefinedE15YGFlexDirection", pltRva = 0x02C4D7A0, targetRva = 0x02ACB760 },
	{ sym = "_ZNK6YGNode26getLeadingPaddingAndBorderE15YGFlexDirectionf", pltRva = 0x02C4D6F0, targetRva = 0x02ACADE8 },
	{ sym = "_ZNK6YGNode27getTrailingPaddingAndBorderE15YGFlexDirectionf", pltRva = 0x02C4D930, targetRva = 0x02ACD9B0 },
	{ sym = "_ZNK8YGConfig10getContextEv", pltRva = 0x02C4D5F0, targetRva = 0x02ABEAC4 },
	{ sym = "_ZNK8YGConfig14useWebDefaultsEv", pltRva = 0x02C4D600, targetRva = 0x02ABEAD8 },
	{ sym = "_ZNK8YGConfig19getPointScaleFactorEv", pltRva = 0x02C4D510, targetRva = 0x02ABE794 },
	{ sym = "_ZNK8YGConfig28isExperimentalFeatureEnabledE21YGExperimentalFeature", pltRva = 0x02C4D5B0, targetRva = 0x02ABE988 },
	{ sym = "_ZNK8YGConfig3logEPS_P6YGNode10YGLogLevelPvPKcSt9__va_list", pltRva = 0x02C4D5C0, targetRva = 0x02ABE9CC },
	{ sym = "_ZNK8YGConfig9cloneNodeEP6YGNodeS1_iPv", pltRva = 0x02C4D540, targetRva = 0x02ABE7EC },
	{ sym = "_ZNK8YGConfig9getErrataEv", pltRva = 0x02C4D5A0, targetRva = 0x02ABE974 },
	{ sym = "_ZNK8YGConfig9hasErrataE8YGErrata", pltRva = 0x02C4D5D0, targetRva = 0x02ABEA54 },
	{ sym = "_ZeqRK7YGStyleS1_", pltRva = 0x02C4D940, targetRva = 0x02ACE030 },
} :: { YogaSelfPltEntry }

function YogaSelfPltTable.registerS58YogaHandlers(regSym: (string, (CpuState) -> ()) -> ()): number
	local targets = YogaSelfPltTable.YOGA_SELF_PLT_TARGETS
	for i = 1, #targets do
		local entry = targets[i]
		local dst = entry.targetRva
		regSym(entry.sym, function(c: CpuState)
			AArch64Cpu.tailCallIndirect(c, dst, 0)
		end)
	end
	return #targets
end

return YogaSelfPltTable
