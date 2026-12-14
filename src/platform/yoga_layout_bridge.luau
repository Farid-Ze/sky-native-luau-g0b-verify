--!strict
--!native
--!optimize 2

--[[
	src/platform/yoga_layout_bridge.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Session 58 Phase 2 (`G-3`): Deterministic pure-Luau Meta Yoga Flexbox tree layout evaluator &
	pixel-grid snapper matching `YGEnums.h`/`YGValue.h`:
	  - `YG_UNDEFINED = 0 / 0` with explicit `v ~= v` NaN guards.
	  - `flexDirection` (`Column`, `ColumnReverse`, `Row`, `RowReverse`).
	  - `justifyContent` (`FlexStart`, `Center`, `FlexEnd`, `SpaceBetween`, `SpaceAround`, `SpaceEvenly`).
	  - `alignItems` (`Stretch`, `FlexStart`, `Center`, `FlexEnd`).
	  - 4-edge `padding`/`margin`, `gap`, `flexGrow`/`flexShrink`, `width`/`height`/`min*`/`max*`,
	    and `pointScaleFactor` pixel-grid snapping.
	Zero Roblox globals, zero `math.lerp`/`vector.lerp`, zero host trig.
]]

export type FlexDirection = "Column" | "ColumnReverse" | "Row" | "RowReverse"
export type JustifyContent = "FlexStart" | "Center" | "FlexEnd" | "SpaceBetween" | "SpaceAround" | "SpaceEvenly"
export type AlignItems = "Stretch" | "FlexStart" | "Center" | "FlexEnd"

export type EdgeInsets = {
	left: number,
	top: number,
	right: number,
	bottom: number,
}

export type YogaStyle = {
	flexDirection: FlexDirection,
	justifyContent: JustifyContent,
	alignItems: AlignItems,
	padding: EdgeInsets,
	margin: EdgeInsets,
	gap: number,
	flexGrow: number,
	flexShrink: number,
	width: number,
	height: number,
	minWidth: number,
	maxWidth: number,
	minHeight: number,
	maxHeight: number,
}

export type LayoutBox = {
	left: number,
	top: number,
	width: number,
	height: number,
}

export type YogaNode = {
	id: string,
	style: YogaStyle,
	children: { YogaNode },
	layout: LayoutBox,
}

local YogaLayoutBridge = {}

local YG_UNDEFINED: number = 0 / 0
YogaLayoutBridge.YG_UNDEFINED = YG_UNDEFINED

local FNV_OFFSET = 0x811C9DC5
local FNV_PRIME = 0x01000193

local function isUndefined(v: number): boolean
	return v ~= v
end
YogaLayoutBridge.isUndefined = isUndefined

local function isDefined(v: number): boolean
	return v == v
end

local function clampDim(v: number, minV: number, maxV: number): number
	local out = v
	if isDefined(maxV) and out > maxV then
		out = maxV
	end
	if isDefined(minV) and out < minV then
		out = minV
	end
	if out < 0 then
		out = 0
	end
	return out
end

local function roundValueToPixelGrid(value: number, pointScaleFactor: number, forceCeil: boolean): number
	if pointScaleFactor <= 0 or isUndefined(value) then
		return value
	end
	local scaled = value * pointScaleFactor
	local frac = scaled - math.floor(scaled)
	local rounded: number
	if forceCeil then
		rounded = if frac > 1e-4 then math.ceil(scaled) else math.floor(scaled)
	else
		rounded = if frac >= 0.5 - 1e-4 then math.ceil(scaled) else math.floor(scaled)
	end
	return rounded / pointScaleFactor
end
YogaLayoutBridge.roundValueToPixelGrid = roundValueToPixelGrid

function YogaLayoutBridge.newNode(id: string, overrides: { [string]: any }?): YogaNode
	local ov = overrides or ({} :: { [string]: any })
	local pad = ov.padding :: EdgeInsets?
	local mar = ov.margin :: EdgeInsets?
	local style: YogaStyle = {
		flexDirection = (ov.flexDirection or "Column") :: FlexDirection,
		justifyContent = (ov.justifyContent or "FlexStart") :: JustifyContent,
		alignItems = (ov.alignItems or "Stretch") :: AlignItems,
		padding = {
			left = if pad ~= nil then pad.left else 0,
			top = if pad ~= nil then pad.top else 0,
			right = if pad ~= nil then pad.right else 0,
			bottom = if pad ~= nil then pad.bottom else 0,
		},
		margin = {
			left = if mar ~= nil then mar.left else 0,
			top = if mar ~= nil then mar.top else 0,
			right = if mar ~= nil then mar.right else 0,
			bottom = if mar ~= nil then mar.bottom else 0,
		},
		gap = if type(ov.gap) == "number" then ov.gap else 0,
		flexGrow = if type(ov.flexGrow) == "number" then ov.flexGrow else 0,
		flexShrink = if type(ov.flexShrink) == "number" then ov.flexShrink else 0,
		width = if type(ov.width) == "number" then ov.width else YG_UNDEFINED,
		height = if type(ov.height) == "number" then ov.height else YG_UNDEFINED,
		minWidth = if type(ov.minWidth) == "number" then ov.minWidth else YG_UNDEFINED,
		maxWidth = if type(ov.maxWidth) == "number" then ov.maxWidth else YG_UNDEFINED,
		minHeight = if type(ov.minHeight) == "number" then ov.minHeight else YG_UNDEFINED,
		maxHeight = if type(ov.maxHeight) == "number" then ov.maxHeight else YG_UNDEFINED,
	}
	return {
		id = id,
		style = style,
		children = {},
		layout = { left = 0, top = 0, width = 0, height = 0 },
	}
end

function YogaLayoutBridge.appendChild(parent: YogaNode, child: YogaNode): YogaNode
	table.insert(parent.children, child)
	return child
end

local function layoutSubtree(node: YogaNode, availW: number, availH: number, leftOff: number, topOff: number, scale: number)
	local st = node.style
	local nodeW = if isDefined(st.width) then st.width else (if isDefined(availW) then availW else 0)
	local nodeH = if isDefined(st.height) then st.height else (if isDefined(availH) then availH else 0)
	nodeW = clampDim(nodeW, st.minWidth, st.maxWidth)
	nodeH = clampDim(nodeH, st.minHeight, st.maxHeight)

	node.layout.left = roundValueToPixelGrid(leftOff, scale, false)
	node.layout.top = roundValueToPixelGrid(topOff, scale, false)
	node.layout.width = roundValueToPixelGrid(nodeW, scale, true)
	node.layout.height = roundValueToPixelGrid(nodeH, scale, true)

	local children = node.children
	local count = #children
	if count == 0 then
		return
	end

	local isRow = st.flexDirection == "Row" or st.flexDirection == "RowReverse"
	local isRev = st.flexDirection == "RowReverse" or st.flexDirection == "ColumnReverse"
	local innerW = math.max(0, nodeW - st.padding.left - st.padding.right)
	local innerH = math.max(0, nodeH - st.padding.top - st.padding.bottom)
	local mainAvail = if isRow then innerW else innerH
	local crossAvail = if isRow then innerH else innerW
	local gap = math.max(0, st.gap)
	local totalGaps = if count > 1 then gap * (count - 1) else 0

	local baseMains = table.create(count, 0)
	local mainMargins = table.create(count, 0)
	local sumBase = 0
	local sumGrow = 0
	local sumShrinkWeight = 0

	for i = 1, count do
		local cs = children[i].style
		local mLead = if isRow then cs.margin.left else cs.margin.top
		local mTrail = if isRow then cs.margin.right else cs.margin.bottom
		local mSum = mLead + mTrail
		local rawBase = if isRow then cs.width else cs.height
		local baseM = if isDefined(rawBase) then rawBase else 0
		baseM = if isRow then clampDim(baseM, cs.minWidth, cs.maxWidth) else clampDim(baseM, cs.minHeight, cs.maxHeight)
		baseMains[i] = baseM
		mainMargins[i] = mSum
		sumBase += baseM + mSum
		if cs.flexGrow > 0 then
			sumGrow += cs.flexGrow
		end
		if cs.flexShrink > 0 then
			sumShrinkWeight += cs.flexShrink * math.max(1, baseM)
		end
	end

	local freeSpace = mainAvail - sumBase - totalGaps
	local finalMains = table.create(count, 0)
	local usedMain = totalGaps
	for i = 1, count do
		local cs = children[i].style
		local sz = baseMains[i]
		if freeSpace > 0 and sumGrow > 0 and cs.flexGrow > 0 then
			sz += freeSpace * (cs.flexGrow / sumGrow)
		elseif freeSpace < 0 and sumShrinkWeight > 0 and cs.flexShrink > 0 then
			sz += freeSpace * ((cs.flexShrink * math.max(1, baseMains[i])) / sumShrinkWeight)
		end
		sz = if isRow then clampDim(sz, cs.minWidth, cs.maxWidth) else clampDim(sz, cs.minHeight, cs.maxHeight)
		finalMains[i] = sz
		usedMain += sz + mainMargins[i]
	end

	local remSpace = math.max(0, mainAvail - usedMain)
	local cursorOffset = 0
	local betweenExtra = 0
	if st.justifyContent == "Center" then
		cursorOffset = remSpace * 0.5
	elseif st.justifyContent == "FlexEnd" then
		cursorOffset = remSpace
	elseif st.justifyContent == "SpaceBetween" and count > 1 then
		betweenExtra = remSpace / (count - 1)
	elseif st.justifyContent == "SpaceAround" and count > 0 then
		betweenExtra = remSpace / count
		cursorOffset = betweenExtra * 0.5
	elseif st.justifyContent == "SpaceEvenly" and count > 0 then
		betweenExtra = remSpace / (count + 1)
		cursorOffset = betweenExtra
	end

	local cursor = (if isRow then st.padding.left else st.padding.top) + cursorOffset
	for step = 1, count do
		local idx = if isRev then (count - step + 1) else step
		local ch = children[idx]
		local cs = ch.style
		local mLead = if isRow then cs.margin.left else cs.margin.top
		local mTrail = if isRow then cs.margin.right else cs.margin.bottom
		local cLead = if isRow then cs.margin.top else cs.margin.left
		local cTrail = if isRow then cs.margin.bottom else cs.margin.right
		local cMain = finalMains[idx]

		local rawCross = if isRow then cs.height else cs.width
		local cCross: number
		if isDefined(rawCross) then
			cCross = rawCross
		elseif st.alignItems == "Stretch" then
			cCross = math.max(0, crossAvail - cLead - cTrail)
		else
			cCross = 0
		end
		cCross = if isRow then clampDim(cCross, cs.minHeight, cs.maxHeight) else clampDim(cCross, cs.minWidth, cs.maxWidth)

		local crossStart = if isRow then st.padding.top else st.padding.left
		local crossFree = math.max(0, crossAvail - cCross - cLead - cTrail)
		local crossPos: number
		if st.alignItems == "Center" then
			crossPos = crossStart + cLead + crossFree * 0.5
		elseif st.alignItems == "FlexEnd" then
			crossPos = crossStart + cLead + crossFree
		else
			crossPos = crossStart + cLead
		end

		local mainPos = cursor + mLead
		if isRow then
			layoutSubtree(ch, cMain, cCross, mainPos, crossPos, scale)
		else
			layoutSubtree(ch, cCross, cMain, crossPos, mainPos, scale)
		end
		cursor += mLead + cMain + mTrail + gap + betweenExtra
	end
end

function YogaLayoutBridge.calculateLayout(root: YogaNode, availW: number, availH: number, pointScaleFactor: number?): YogaNode
	local scale = if pointScaleFactor ~= nil then pointScaleFactor else 1.0
	layoutSubtree(root, availW, availH, 0, 0, scale)
	return root
end

local function fnvByte(h: number, b: number): number
	local x = bit32.bxor(h, b)
	local lo = bit32.band(x, 0xFFFF) * FNV_PRIME
	local hi = bit32.band(bit32.rshift(x, 16) * FNV_PRIME, 0xFFFF)
	return bit32.band(lo + hi * 65536, 0xFFFFFFFF)
end

local function fnvU32(h: number, v: number): number
	local u = bit32.band(v, 0xFFFFFFFF)
	h = fnvByte(h, bit32.band(u, 0xFF))
	h = fnvByte(h, bit32.band(bit32.rshift(u, 8), 0xFF))
	h = fnvByte(h, bit32.band(bit32.rshift(u, 16), 0xFF))
	return fnvByte(h, bit32.band(bit32.rshift(u, 24), 0xFF))
end

local function fnvStr(h: number, s: string): number
	for i = 1, #s do
		h = fnvByte(h, string.byte(s, i))
	end
	return h
end

local function mixF32(h: number, v: number): number
	local b = buffer.create(4)
	buffer.writef32(b, 0, v)
	return fnvU32(h, buffer.readu32(b, 0))
end

function YogaLayoutBridge.digestLayoutTree(root: YogaNode): (number, number)
	local h = FNV_OFFSET
	local nodes = 0
	local function walk(n: YogaNode)
		nodes += 1
		h = fnvStr(h, n.id)
		h = mixF32(h, n.layout.left)
		h = mixF32(h, n.layout.top)
		h = mixF32(h, n.layout.width)
		h = mixF32(h, n.layout.height)
		for i = 1, #n.children do
			walk(n.children[i])
		end
	end
	walk(root)
	return h, nodes
end

return YogaLayoutBridge
