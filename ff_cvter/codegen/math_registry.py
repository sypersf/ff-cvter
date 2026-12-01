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
DEFAULT_MATH_REGISTRY.register(MathSpec(("tanhf", "tanh"), _make_unary_q32("ff_tanh_q32")))
