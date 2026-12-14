--!strict
--!native
--!optimize 2

--[[
	src/platform/posix_rng.luau
	Classification: [TERBATAS_PLATFORM_BRIDGE] (strictly segregated from pure [EKSAK 1:1] core).
	Opt-in Layer-6 deterministic PRNG & entropy PLT bridge (`enableLayer6 = true`):
	  1. `srand(unsigned int)` (`0x02C4B630`, `libc.so`)
	  2. `rand(void) -> int [0..0x7FFFFFFF]` (`0x02C4B0B0`, `libc.so`)
	  3. `getentropy(void* buf, size_t len) -> int` (`0x02C4DB40`, `libc.so`, max 256 B)
	  4. `_ZNSt6__ndk113random_deviceC2ERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE` (`0x02C4A400`)
	  5. `_ZNSt6__ndk113random_deviceD1Ev` (`0x02C4A640`)
	  6. `_ZNSt6__ndk113random_deviceclEv` (`0x02C4A7B0`)

	CRITICAL 4-BYTE OBJECT GUARD:
	  Verified caller `0x0202AFBC` allocates `std::__ndk1::random_device` at `[sp + 4..sp + 7]`
	  adjacent to an SSO `std::string` at `[sp + 8..sp + 0x1F]`. `C2`/`clEv`/`D1Ev` ONLY touch
	  the 4-byte `u32` handle at `[X0]` (`storeU32`/`loadU32`), never `storeU64` and never `[X1]`.
	ZERO host `math.random`, ZERO host entropy, 100% bit-exact pure-integer `bit32` math.
]]

local AArch64Cpu = require("../vm/aarch64_cpu")
local ErrnoDefs = require("./errno_defs")

type CpuState = AArch64Cpu.CpuState

export type RngConfig = {
	initialRandSeed: number?,
	entropySeed: number?,
	randomDeviceSeed: number?,
}

export type RngState = {
	randState: number,
	srandCalls: number,
	randCalls: number,
	entropyCounter: number,
	getentropyCalls: number,
	getentropyBytes: number,
	syscallGetrandomCalls: number,
	syscallGetrandomBytes: number,
	nextDeviceId: number,
	deviceSeedBase: number,
	deviceStreams: { [number]: number },
	deviceActive: { [number]: boolean },
	deviceConstructCalls: number,
	deviceDrawCalls: number,
	deviceDestroyCalls: number,
}

local DEFAULT_RAND_STATE = 1
local DEFAULT_ENTROPY_SEED = 0x534B5936 -- "SKY6"
local DEFAULT_RD_SEED = 0x52445636 -- "RDV6"

-- Exact 32-bit unsigned multiplication without float53 rounding (`(a * b) & 0xFFFFFFFF`)
local function mulU32(a: number, b: number): number
	local ua = bit32.band(a, 0xFFFFFFFF)
	local ub = bit32.band(b, 0xFFFFFFFF)
	local aLo = bit32.band(ua, 0xFFFF)
	local aHi = bit32.rshift(ua, 16)
	local bLo = bit32.band(ub, 0xFFFF)
	local bHi = bit32.rshift(ub, 16)
	local mid = bit32.band(aLo * bHi + aHi * bLo, 0xFFFF)
	return bit32.band(aLo * bLo + mid * 65536, 0xFFFFFFFF)
end

-- Pure 32-bit SplitMix / Murmur3 finalizer (1:1 mirrored in `tools/platform_layer6_twin.py`)
local function stepSplitMix32(curState: number): (number, number)
	local nextState = bit32.band(curState + 0x9E3779B9, 0xFFFFFFFF)
	local z = nextState
	z = mulU32(bit32.bxor(z, bit32.rshift(z, 16)), 0x85EBCA6B)
	z = mulU32(bit32.bxor(z, bit32.rshift(z, 13)), 0xC2B2AE35)
	z = bit32.bxor(z, bit32.rshift(z, 16))
	return nextState, bit32.band(z, 0xFFFFFFFF)
end

local PosixRng = {}

function PosixRng.new(cfg: RngConfig?): RngState
	local c = cfg or ({} :: RngConfig)
	return {
		randState = bit32.band(if c.initialRandSeed ~= nil then c.initialRandSeed else DEFAULT_RAND_STATE, 0xFFFFFFFF),
		srandCalls = 0,
		randCalls = 0,
		entropyCounter = bit32.band(if c.entropySeed ~= nil then c.entropySeed else DEFAULT_ENTROPY_SEED, 0xFFFFFFFF),
		getentropyCalls = 0,
		getentropyBytes = 0,
		syscallGetrandomCalls = 0,
		syscallGetrandomBytes = 0,
		nextDeviceId = 1,
		deviceSeedBase = bit32.band(if c.randomDeviceSeed ~= nil then c.randomDeviceSeed else DEFAULT_RD_SEED, 0xFFFFFFFF),
		deviceStreams = {},
		deviceActive = {},
		deviceConstructCalls = 0,
		deviceDrawCalls = 0,
		deviceDestroyCalls = 0,
	}
end

function PosixRng.nextRand(state: RngState): number
	-- Exact glibc/Bionic-style 31-bit LCG: state = (state * 1103515245 + 12345) & 0x7FFFFFFF
	local prod = mulU32(state.randState, 1103515245)
	local nextSt = bit32.band(prod + 12345, 0x7FFFFFFF)
	state.randState = nextSt
	state.randCalls += 1
	return nextSt
end

function PosixRng.registerLayer6Handlers(
	state: RngState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	-- 1. `srand(unsigned int seed)` (`0x02C4B630`)
	regSym("srand", function(cpu: CpuState)
		local seed = AArch64Cpu.getW(cpu, 0)
		state.randState = bit32.band(seed, 0xFFFFFFFF)
		state.srandCalls += 1
	end)

	-- 2. `rand(void) -> int [0..0x7FFFFFFF]` (`0x02C4B0B0`)
	regSym("rand", function(cpu: CpuState)
		local v = PosixRng.nextRand(state)
		AArch64Cpu.setW(cpu, 0, v)
	end)

	-- 3. `getentropy(void* buf [X0], size_t len [X1]) -> int [W0]` (`0x02C4DB40`)
	regSym("getentropy", function(cpu: CpuState)
		state.getentropyCalls += 1
		local bufLo, bufHi = AArch64Cpu.getX(cpu, 0)
		local lenLo, lenHi = AArch64Cpu.getX(cpu, 1)
		if lenHi ~= 0 or lenLo > 256 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EIO)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		if lenLo == 0 then
			AArch64Cpu.setW(cpu, 0, 0)
			return
		end
		if bufLo == 0 and bufHi == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		if bufHi ~= 0 then
			error(string.format("FAIL_CLOSED_GETENTROPY_INVALID_PTR: 0x%08X_%08X", bufHi, bufLo))
		end
		local dst = bit32.band(bufLo, 0xFFFFFFFF)
		local word = 0
		for i = 0, lenLo - 1 do
			local lane = bit32.band(i, 3)
			if lane == 0 then
				local ns, outW = stepSplitMix32(state.entropyCounter)
				state.entropyCounter = ns
				word = outW
			end
			local b = bit32.band(bit32.rshift(word, lane * 8), 0xFF)
			AArch64Cpu.storeU8(cpu, dst + i, b)
		end
		state.getentropyBytes += lenLo
		AArch64Cpu.setW(cpu, 0, 0)
	end)

	-- 4. `std::__ndk1::random_device::random_device(const string&)` (`C2`, `0x02C4A400`)
	-- STRICT 4-BYTE OBJECT CONTRACT: ONLY writes `u32` handle at `[X0]`, never touches `[X0+4..]` or `[X1]`.
	regSym(
		"_ZNSt6__ndk113random_deviceC2ERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE",
		function(cpu: CpuState)
			local thisLo, thisHi = AArch64Cpu.getX(cpu, 0)
			if (thisLo == 0 and thisHi == 0) or thisHi ~= 0 then
				error(string.format("FAIL_CLOSED_RANDOM_DEVICE_NULL_THIS: 0x%08X_%08X", thisHi, thisLo))
			end
			local id = state.nextDeviceId
			state.nextDeviceId += 1
			state.deviceConstructCalls += 1
			state.deviceActive[id] = true
			state.deviceStreams[id] = bit32.band(state.deviceSeedBase + mulU32(id, 0x6D2B79F5), 0xFFFFFFFF)
			AArch64Cpu.storeU32(cpu, bit32.band(thisLo, 0xFFFFFFFF), id)
			AArch64Cpu.setX(cpu, 0, thisLo, thisHi)
		end
	)

	-- 5. `std::__ndk1::random_device::operator()()` (`0x02C4A7B0`)
	regSym("_ZNSt6__ndk113random_deviceclEv", function(cpu: CpuState)
		local thisLo, thisHi = AArch64Cpu.getX(cpu, 0)
		if (thisLo == 0 and thisHi == 0) or thisHi ~= 0 then
			error(string.format("FAIL_CLOSED_RANDOM_DEVICE_NULL_THIS: 0x%08X_%08X", thisHi, thisLo))
		end
		local id = AArch64Cpu.loadU32(cpu, bit32.band(thisLo, 0xFFFFFFFF))
		if not state.deviceActive[id] then
			error(string.format("FAIL_CLOSED_RANDOM_DEVICE_INVALID_HANDLE: id=0x%08X", id))
		end
		local cur = state.deviceStreams[id] or state.deviceSeedBase
		local ns, outW = stepSplitMix32(cur)
		state.deviceStreams[id] = ns
		state.deviceDrawCalls += 1
		AArch64Cpu.setW(cpu, 0, outW)
	end)

	-- 6. `std::__ndk1::random_device::~random_device()` (`D1`, `0x02C4A640`)
	regSym("_ZNSt6__ndk113random_deviceD1Ev", function(cpu: CpuState)
		local thisLo, thisHi = AArch64Cpu.getX(cpu, 0)
		if (thisLo == 0 and thisHi == 0) or thisHi ~= 0 then
			error(string.format("FAIL_CLOSED_RANDOM_DEVICE_NULL_THIS: 0x%08X_%08X", thisHi, thisLo))
		end
		local va = bit32.band(thisLo, 0xFFFFFFFF)
		local id = AArch64Cpu.loadU32(cpu, va)
		if state.deviceActive[id] then
			state.deviceActive[id] = nil
			state.deviceStreams[id] = nil
		end
		state.deviceDestroyCalls += 1
		AArch64Cpu.storeU32(cpu, va, 0xFFFFFFFF)
		AArch64Cpu.setX(cpu, 0, thisLo, thisHi)
	end)
end

-- Opt-in Session 54 `PLT<syscall>` (`0x02C4D1A0`, libc `long syscall(long number, ...)` ABI):
-- Handles ONLY AArch64 `__NR_getrandom` (`278`); fails closed on any other syscall number.
function PosixRng.registerS54SyscallHandlers(
	state: RngState,
	regSym: (string, (CpuState) -> ()) -> ()
)
	regSym("syscall", function(cpu: CpuState)
		local nrLo, nrHi = AArch64Cpu.getX(cpu, 0)
		local lrLo, _ = AArch64Cpu.getX(cpu, 30)
		if nrHi ~= 0 or nrLo ~= 278 then
			error(string.format("FAIL_CLOSED_SYSCALL_UNHANDLED: nr=%d lr=0x%08X", nrLo, bit32.band(lrLo, 0xFFFFFFFF)))
		end
		local bufLo, bufHi = AArch64Cpu.getX(cpu, 1)
		local lenLo, lenHi = AArch64Cpu.getX(cpu, 2)
		local flags = AArch64Cpu.getW(cpu, 3)
		-- Linux getrandom(2) flags: GRND_NONBLOCK(0x1) | GRND_RANDOM(0x2) | GRND_INSECURE(0x4),
		-- rejecting unknown bits or GRND_INSECURE|GRND_RANDOM (0x6) with EINVAL (22) & 0 PRNG steps.
		if bit32.band(flags, bit32.bnot(0x7)) ~= 0 or bit32.band(flags, 0x6) == 0x6 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EINVAL)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		if lenHi == 0 and lenLo == 0 then
			AArch64Cpu.setX(cpu, 0, 0, 0)
			return
		end
		if bufHi == 0 and bufLo == 0 then
			ErrnoDefs.setErrno(cpu, ErrnoDefs.EFAULT)
			AArch64Cpu.setX(cpu, 0, 0xFFFFFFFF, 0xFFFFFFFF)
			return
		end
		if bufHi ~= 0 or lenHi ~= 0 or lenLo > 16777216 then
			error(string.format("FAIL_CLOSED_GETRANDOM_INVALID_ARGS: buf=0x%08X_%08X len=0x%08X_%08X", bufHi, bufLo, lenHi, lenLo))
		end
		local n = math.min(lenLo, 33554431)
		local dst = bit32.band(bufLo, 0xFFFFFFFF)
		local word = 0
		for i = 0, n - 1 do
			local lane = bit32.band(i, 3)
			if lane == 0 then
				local ns, outW = stepSplitMix32(state.entropyCounter)
				state.entropyCounter = ns
				word = outW
			end
			local b = bit32.band(bit32.rshift(word, lane * 8), 0xFF)
			AArch64Cpu.storeU8(cpu, dst + i, b)
		end
		state.syscallGetrandomCalls += 1
		state.syscallGetrandomBytes += n
		AArch64Cpu.setX(cpu, 0, n, 0)
	end)
end

return PosixRng
