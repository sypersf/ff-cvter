from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

from ff_cvter.ir.types import QFormat


@dataclass(frozen=True)
class MathSpec:
    c_names: Tuple[str, ...]
    emit_call: Callable[[List[Tuple[str, QFormat]], QFormat], str]


def _wrap_q16_if_needed(expr_32: str, out_q: QFormat) -> str:
    if out_q.bits == 16:
        return f"ff_sat16({expr_32})"
    return expr_32


class MathRegistry:
    """Extensible registry mapping C <math.h> functions to pure fixed-point ff_math.h primitives."""

    def __init__(self) -> None:
        self._map: Dict[str, MathSpec] = {}

    def register(self, spec: MathSpec) -> None:
        for name in spec.c_names:
            self._map[name] = spec

    def supports(self, name: str) -> bool:
        return name in self._map

    def emit(self, name: str, args: List[Tuple[str, QFormat]], out_q: QFormat) -> str:
        if name not in self._map:
            raise KeyError(f"Unsupported math function: {name}")
        return self._map[name].emit_call(args, out_q)


def _make_unary_q32(ff_fn: str) -> Callable[[List[Tuple[str, QFormat]], QFormat], str]:
    def _emit(args: List[Tuple[str, QFormat]], out_q: QFormat) -> str:
        a_code, a_q = args[0]
        call = f"{ff_fn}((int64_t)({a_code}), {a_q.frac}, {out_q.frac})"
        return _wrap_q16_if_needed(call, out_q)

    return _emit


def _make_fabs() -> Callable[[List[Tuple[str, QFormat]], QFormat], str]:
    def _emit(args: List[Tuple[str, QFormat]], out_q: QFormat) -> str:
        a_code, a_q = args[0]
        if out_q.bits == 16 and a_q.bits == 16:
            return f"ff_fabs_q16({a_code}, {a_q.frac}, {out_q.frac})"
        call = f"ff_fabs_q32((int32_t)({a_code}), {a_q.frac}, {out_q.frac})"
        return _wrap_q16_if_needed(call, out_q)

    return _emit


def _make_binary_minmax(ff_fn_32: str, ff_fn_16: str) -> Callable[[List[Tuple[str, QFormat]], QFormat], str]:
    def _emit(args: List[Tuple[str, QFormat]], out_q: QFormat) -> str:
        a_code, a_q = args[0]
        b_code, b_q = args[1]
        if out_q.bits == 16 and a_q.bits == 16 and b_q.bits == 16:
            return f"{ff_fn_16}({a_code}, {a_q.frac}, {b_code}, {b_q.frac}, {out_q.frac})"
        call = f"{ff_fn_32}((int32_t)({a_code}), {a_q.frac}, (int32_t)({b_code}), {b_q.frac}, {out_q.frac})"
        return _wrap_q16_if_needed(call, out_q)

    return _emit


def _emit_pow(args: List[Tuple[str, QFormat]], out_q: QFormat) -> str:
    a_code, a_q = args[0]
    b_code, b_q = args[1]
    call = f"ff_pow_q32((int64_t)({a_code}), {a_q.frac}, (int64_t)({b_code}), {b_q.frac}, {out_q.frac})"
    return _wrap_q16_if_needed(call, out_q)


def _emit_atan2(args: List[Tuple[str, QFormat]], out_q: QFormat) -> str:
    y_code, y_q = args[0]
    x_code, x_q = args[1]
    call = f"ff_atan2_q32((int64_t)({y_code}), {y_q.frac}, (int64_t)({x_code}), {x_q.frac}, {out_q.frac})"
    return _wrap_q16_if_needed(call, out_q)


def _emit_always_zero(args: List[Tuple[str, QFormat]], out_q: QFormat) -> str:
    return "0"


def _emit_isinf(args: List[Tuple[str, QFormat]], out_q: QFormat) -> str:
    a_code, a_q = args[0]
    bits = a_q.bits if a_q.bits in (16, 32, 64) else 32
    return f"ff_isinf_q{bits}({a_code})"


DEFAULT_MATH_REGISTRY = MathRegistry()
DEFAULT_MATH_REGISTRY.register(MathSpec(("fabsf", "fabs"), _make_fabs()))
DEFAULT_MATH_REGISTRY.register(MathSpec(("fmaxf", "fmax"), _make_binary_minmax("ff_fmax_q32", "ff_fmax_q16")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("fminf", "fmin"), _make_binary_minmax("ff_fmin_q32", "ff_fmin_q16")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("sqrtf", "sqrt"), _make_unary_q32("ff_sqrt_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("log2f", "log2"), _make_unary_q32("ff_log2_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("logf", "log"), _make_unary_q32("ff_log_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("log10f", "log10"), _make_unary_q32("ff_log10_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("exp2f", "exp2"), _make_unary_q32("ff_exp2_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("expf", "exp"), _make_unary_q32("ff_exp_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("powf", "pow"), _emit_pow))
DEFAULT_MATH_REGISTRY.register(MathSpec(("sinf", "sin"), _make_unary_q32("ff_sin_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("cosf", "cos"), _make_unary_q32("ff_cos_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("tanf", "tan"), _make_unary_q32("ff_tan_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("tanhf", "tanh"), _make_unary_q32("ff_tanh_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("asinf", "asin"), _make_unary_q32("ff_asin_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("acosf", "acos"), _make_unary_q32("ff_acos_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("atanf", "atan"), _make_unary_q32("ff_atan_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("atan2f", "atan2"), _emit_atan2))
DEFAULT_MATH_REGISTRY.register(MathSpec(("floorf", "floor"), _make_unary_q32("ff_floor_q32")))
DEFAULT_MATH_REGISTRY.register(MathSpec(("ceilf", "ceil"), _make_unary_q32("ff_ceil_q32")))
DEFAULT_MATH_REGISTRY.register(
    MathSpec(
        (
            "isnan",
            "__builtin_isnan",
            "__inline_isnanf",
            "__inline_isnand",
            "__inline_isnanl",
        ),
        _emit_always_zero,
    )
)
DEFAULT_MATH_REGISTRY.register(
    MathSpec(
        (
            "isinf",
            "__builtin_isinf",
            "__inline_isinff",
            "__inline_isinfd",
            "__inline_isinfl",
        ),
        _emit_isinf,
    )
)
