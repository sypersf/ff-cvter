# ff-cvter

A modular, extensible **Float-to-Fixed C Transpiler** for multi-file audio C algorithms with **ARM NEON / x86 AVX2 SIMD acceleration**, **dynamic range profiling**, **3-way differential verification**, and **AI Skill** support.

## Architecture

```
C Sources (.c/.h) ──▶ Clang JSON AST Frontend ──▶ Unified ProjectIR
                                                       │
     ┌─────────────────────────────────────────────────┴──────────────────────────┐
     ▼                                                                            ▼
Dynamic Float Profiler                                                  Whole-Program Quantizer
(ff_probe_rt + driver.c) ──▶ ProfileData (min/max/rms) ──▶ Union-Find ABI + PolicyRegistry (audio-mixed/q31/q15)
                                                                                  │
                                                                                  ▼
                                                                     SIMD Loop Vectorization Pass
                                                                     (dot, dot_rev, vscale, vaxpy, vadd/sub/mul, vclamp)
                                                                                  │
                                                                                  ▼
                                                                     Fixed-Point C + Runtime Codegen
                                                                     (ff_fixed.h, ff_math.h, ff_simd_{scalar,neon,avx2}.h)
                                                                                  │
                                                                                  ▼
                                                                     3-Way Differential Verifier
                                                                     (Float vs Scalar-Fixed vs SIMD-Fixed + Cross-Target AVX2/NEON)
```

## Quick Start

Run end-to-end conversion and 3-way verification on the multi-file `examples/audio_chain` project:

```bash
python3 -m ff_cvter run \
  examples/audio_chain/fir_filter.c \
  examples/audio_chain/biquad_eq.c \
  examples/audio_chain/gain_mix.c \
  examples/audio_chain/audio_pipeline.c \
  -I examples/audio_chain \
  --driver examples/audio_chain/driver.c \
  --policy audio-mixed \
  --backend auto \
  --out /tmp/ff_cvter_out \
  --json
```

Install editable CLI + AI Skill:

```bash
pip install -e .
ff-cvter --help
```

## Extensibility Points

- **Policies** (`ff_cvter/quantizer/policies.py`): subclass `QuantPolicy` and register in `PolicyRegistry`.
- **SIMD Patterns** (`ff_cvter/passes/vectorize.py`): subclass `SimdPattern` and register in `SimdPatternRegistry`.
- **Math Primitives** (`ff_cvter/codegen/math_registry.py` + `ff_cvter/runtime/ff_math.h`): register new `<math.h>` mappings in `MathRegistry`.
- **SIMD Backends** (`ff_cvter/runtime/ff_simd*.h` + `ff_cvter/codegen/backends.py`): add a backend header (e.g., SVE, AVX-512) and register in `BackendRegistry`.

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
