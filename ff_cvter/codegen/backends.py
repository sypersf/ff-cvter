from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class BackendTarget:
    name: str
    compile_flags: List[str]
    description: str


class BackendRegistry:
    """Extensible registry of target SIMD backends."""

    def __init__(self) -> None:
        self._backends: Dict[str, BackendTarget] = {}

    def register(self, backend: BackendTarget) -> None:
        self._backends[backend.name] = backend

    def get(self, name: str) -> BackendTarget:
        if name not in self._backends:
            available = ", ".join(sorted(self._backends))
            raise KeyError(f"Unknown backend '{name}'. Available: {available}")
        return self._backends[name]

    def names(self) -> List[str]:
        return sorted(self._backends)


DEFAULT_BACKEND_REGISTRY = BackendRegistry()
DEFAULT_BACKEND_REGISTRY.register(
    BackendTarget("scalar", ["-DFF_BACKEND_SCALAR"], "Portable C99 scalar fixed-point reference")
)
DEFAULT_BACKEND_REGISTRY.register(
    BackendTarget("neon", ["-DFF_BACKEND_NEON"], "ARM NEON SIMD fixed-point acceleration")
)
DEFAULT_BACKEND_REGISTRY.register(
    BackendTarget("avx2", ["-DFF_BACKEND_AVX2", "-mavx2"], "x86/Windows AVX2 SIMD fixed-point acceleration")
)
DEFAULT_BACKEND_REGISTRY.register(
    BackendTarget("auto", [], "Auto-detect NEON or AVX2 at compile time via ff_simd.h")
)
