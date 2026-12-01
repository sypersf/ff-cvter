from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Optional, Union


@dataclass(frozen=True)
class CType:
    """Normalized C type representation used across IR, profiling, quantization, and codegen."""

    base: str  # void, int, unsigned int, int16_t, int32_t, int64_t, size_t, float, double, struct, bool
    struct_name: Optional[str] = None
    ptr_depth: int = 0
    is_const: bool = False
    array_size: Optional[Union[int, str]] = None

    @property
    def is_float_scalar(self) -> bool:
        return self.ptr_depth == 0 and self.array_size is None and self.base in ("float", "double")

    @property
    def is_float_like(self) -> bool:
        return self.base in ("float", "double")

    @property
    def is_float_ptr(self) -> bool:
        return self.base in ("float", "double") and (self.ptr_depth > 0 or self.array_size is not None)

    @property
    def is_struct(self) -> bool:
        return self.base == "struct" and self.struct_name is not None

    @property
    def is_struct_ptr(self) -> bool:
        return self.is_struct and self.ptr_depth > 0

    def deref(self) -> CType:
        if self.array_size is not None:
            return CType(
                base=self.base,
                struct_name=self.struct_name,
                ptr_depth=self.ptr_depth,
                is_const=self.is_const,
                array_size=None,
            )
        if self.ptr_depth > 0:
            return CType(
                base=self.base,
                struct_name=self.struct_name,
                ptr_depth=self.ptr_depth - 1,
                is_const=self.is_const,
                array_size=None,
            )
        return self

    def with_const(self, is_const: bool) -> CType:
        return CType(
            base=self.base,
            struct_name=self.struct_name,
            ptr_depth=self.ptr_depth,
            is_const=is_const,
            array_size=self.array_size,
        )

    def c_spelling(self, var_name: str = "") -> str:
        const_prefix = "const " if self.is_const else ""
        if self.base == "struct":
            # Prefer typedef alias style when struct_name doesn't start with "struct "
            base_str = self.struct_name or "void"
        else:
            base_str = self.base
        stars = "*" * self.ptr_depth
        if var_name:
            arr = f"[{self.array_size}]" if self.array_size is not None else ""
            sep = "" if stars else " "
            if stars:
                return f"{const_prefix}{base_str} {stars}{var_name}{arr}"
            return f"{const_prefix}{base_str}{sep}{var_name}{arr}"
        if stars:
            return f"{const_prefix}{base_str} {stars}"
        return f"{const_prefix}{base_str}"


_Q_PATTERN_SINGLE = re.compile(r"^[Qq](-?\d+)$")
_Q_PATTERN_PAIR = re.compile(r"^[Qq](\d+)\.(-?\d+)$")


@dataclass(frozen=True)
class QFormat:
    """Signed fixed-point Q(int_bits).(frac) format stored in 16, 32, or 64 bits."""

    bits: int
    frac: int
    signed: bool = True

    def __post_init__(self) -> None:
        if self.bits not in (16, 32, 64):
            raise ValueError(f"QFormat bits must be 16, 32, or 64, got {self.bits}")

    @property
    def min_int(self) -> int:
        if not self.signed:
            return 0
        return -(1 << (self.bits - 1))

    @property
    def max_int(self) -> int:
        if not self.signed:
            return (1 << self.bits) - 1
        return (1 << (self.bits - 1)) - 1

    @property
    def scale(self) -> float:
        return math.ldexp(1.0, self.frac)

    @property
    def min_float(self) -> float:
        return math.ldexp(float(self.min_int), -self.frac)

    @property
    def max_float(self) -> float:
        return math.ldexp(float(self.max_int), -self.frac)

    @property
    def c_type(self) -> str:
        prefix = "int" if self.signed else "uint"
        return f"{prefix}{self.bits}_t"

    @property
    def int_bits(self) -> int:
        return self.bits - self.frac

    def quantize(self, val: float) -> int:
        if math.isnan(val):
            return 0
        if math.isinf(val):
            return self.max_int if val > 0 else self.min_int
        scaled = math.ldexp(val, self.frac)
        # Round half-up to match ff_rshift_round64 / NEON vrshrn_n_s64
        rounded = math.floor(scaled + 0.5)
        if rounded > self.max_int:
            return self.max_int
        if rounded < self.min_int:
            return self.min_int
        return int(rounded)

    def dequantize(self, ival: int) -> float:
        return math.ldexp(float(ival), -self.frac)

    @classmethod
    def from_peak(
        cls,
        peak_abs: float,
        bits: int,
        headroom_bits: int = 1,
        safety_margin: float = 1.25,
    ) -> QFormat:
        """Select largest frac that fits peak_abs * safety_margin plus extra headroom bits."""
        if bits not in (16, 32, 64):
            raise ValueError(f"Unsupported bit width: {bits}")
        target_peak = max(float(peak_abs), 1e-6) * safety_margin
        # Check discrete bounds directly so power-of-2 boundaries like 1.0 never overflow Q15
        for frac in range(bits - 1, -17, -1):
            candidate = cls(bits=bits, frac=frac)
            if candidate.max_float >= target_peak and -candidate.min_float >= target_peak:
                chosen_frac = frac - max(0, headroom_bits)
                return cls(bits=bits, frac=chosen_frac)
        return cls(bits=bits, frac=0)

    @classmethod
    def parse(cls, spec: str) -> QFormat:
        s = spec.strip()
        m1 = _Q_PATTERN_SINGLE.match(s)
        if m1:
            frac = int(m1.group(1))
            bits = 16 if frac <= 15 else 32
            return cls(bits=bits, frac=frac)
        m2 = _Q_PATTERN_PAIR.match(s)
        if m2:
            int_b = int(m2.group(1))
            frac = int(m2.group(2))
            total = int_b + frac
            if total <= 16:
                bits = 16
            elif total <= 32:
                bits = 32
            elif total <= 64:
                bits = 64
            else:
                raise ValueError(f"QFormat total width {total} exceeds 64 bits: {spec}")
            return cls(bits=bits, frac=frac)
        raise ValueError(f"Invalid QFormat spec: {spec!r}")

    def __str__(self) -> str:
        return f"Q{self.bits - self.frac}.{self.frac}"
