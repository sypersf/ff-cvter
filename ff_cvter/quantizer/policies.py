from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from ff_cvter.ir.types import CType, QFormat


@dataclass(frozen=True)
class SymbolContext:
    symbol_id: str
    role: str  # "signal_array", "struct_state", "struct_array", "coeff_const", "accumulator", "local", "param", "return", "math_expr"
    ctype: CType
    peak_abs: float
    headroom_bits: int = 1


class QuantPolicy:
    """Base class for pluggable Q-format allocation policies."""

    name: str = "base"

    def choose_bits(self, ctx: SymbolContext) -> int:
        raise NotImplementedError

    def allocate(self, ctx: SymbolContext) -> QFormat:
        bits = self.choose_bits(ctx)
        # Const coefficient arrays don't grow dynamically at runtime, so 0 extra headroom needed
        # beyond safety_margin=1.02 unless peak is near power-of-2.
        if ctx.role == "coeff_const":
            return QFormat.from_peak(ctx.peak_abs, bits=bits, headroom_bits=0, safety_margin=1.02)
        if ctx.role == "accumulator":
            return QFormat.from_peak(ctx.peak_abs, bits=64, headroom_bits=2, safety_margin=1.5)
        return QFormat.from_peak(
            ctx.peak_abs,
            bits=bits,
            headroom_bits=ctx.headroom_bits,
            safety_margin=1.25,
        )


class Q31Policy(QuantPolicy):
    name = "q31"

    def choose_bits(self, ctx: SymbolContext) -> int:
        if ctx.role == "accumulator":
            return 64
        return 32


class Q15Policy(QuantPolicy):
    name = "q15"

    def choose_bits(self, ctx: SymbolContext) -> int:
        if ctx.role == "accumulator":
            return 64
        return 16


class AudioMixedPolicy(QuantPolicy):
    """Audio-optimized mixed precision:
    - 16-bit for bulk audio arrays/buffers & FIR coeffs
    - 32-bit for recursive IIR/struct scalar state, double vars, and math-heavy locals
    - 64-bit for MAC accumulators
    """

    name = "audio-mixed"

    def choose_bits(self, ctx: SymbolContext) -> int:
        if ctx.role == "accumulator":
            return 64
        if ctx.ctype.base == "double":
            return 32
        if ctx.role in ("struct_state", "math_expr", "return"):
            return 32
        if ctx.role == "struct_array" and isinstance(ctx.ctype.array_size, int) and ctx.ctype.array_size <= 8:
            return 32
        if ctx.role in ("signal_array", "struct_array", "coeff_const"):
            if ctx.role in ("signal_array", "struct_array") and ctx.peak_abs > 4.0:
                return 32
            return 16
        # Scalar params/locals: 32-bit if high dynamic range (> 8.0), else 32-bit for scalars
        # (scalar audio gain/metrics/IIR intermediates benefit from 32-bit precision at negligible cost)
        return 32


class PolicyRegistry:
    def __init__(self) -> None:
        self._policies: Dict[str, QuantPolicy] = {}

    def register(self, policy: QuantPolicy) -> None:
        self._policies[policy.name] = policy

    def get(self, name: str) -> QuantPolicy:
        if name not in self._policies:
            available = ", ".join(sorted(self._policies))
            raise KeyError(f"Unknown policy '{name}'. Available: {available}")
        return self._policies[name]

    def names(self) -> list[str]:
        return sorted(self._policies)


DEFAULT_POLICY_REGISTRY = PolicyRegistry()
DEFAULT_POLICY_REGISTRY.register(AudioMixedPolicy())
DEFAULT_POLICY_REGISTRY.register(Q31Policy())
DEFAULT_POLICY_REGISTRY.register(Q15Policy())
