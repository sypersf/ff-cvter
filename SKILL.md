---
name: ff-cvter
description: Convert multi-file floating-point C audio algorithms into bit-exact, SIMD-accelerated (ARM NEON / x86 AVX2) fixed-point C code with dynamic range profiling and 3-way differential verification.
---

# ff-cvter — Audio Float-to-Fixed C Converter Skill

Use `ff-cvter` whenever the user wants to convert floating-point (`float`/`double`) C audio/DSP modules (FIR, IIR/biquad, mixers, gain/limiters, RMS/dB meters, multi-file pipelines) into standalone fixed-point C with SIMD acceleration (`neon`, `avx2`, `scalar`, `auto`) and verified numeric accuracy.

## Prerequisites

- `python3` (>= 3.9) and `clang` available on `PATH`.
- Invoke either via `ff-cvter` (if installed with `pip install -e .`) or `python3 -m ff_cvter` from the `ff-cvter` repository root.

## Standard Workflow

1. **Analyze** multi-file C dependencies, structs, and call graph:
   ```bash
   python3 -m ff_cvter analyze <src1.c> <src2.c> ... -I <inc_dir> --json
   ```
2. **One-Shot Convert + 3-Way Verify (`run`)**:
   ```bash
   python3 -m ff_cvter run <src1.c> <src2.c> ... -I <inc_dir> \
     --driver <driver.c> --policy audio-mixed --backend auto \
     --min-sqnr 60.0 --auto-refine --out <out_dir> --json
   ```
3. **Inspect JSON Output**:
   - `verification.passed`: must be `true`.
   - `verification.simd_bit_exact`: must be `true` (`simd_max_int_diff == 0`).
   - `verification.overflow_count`: should be `0` (increase headroom or use `--config` overrides if non-zero).
   - `verification.sqnr_db`: signal-to-quantization-noise ratio in dB (`>= 60 dB` for 16-bit mixed, `>= 90 dB` for `q31`).
   - `verification.avx2_compile_ok` / `neon_compile_ok`: verifies cross-platform SIMD readiness.
   - `vectorized_loops`: lists every loop lowered to `dot`, `dot_rev`, `vscale`, `vadd`, `vsub`, `vmul`, `vaxpy`, or `vclamp`.

## Manual Q-Format Overrides (`--config`)

When a specific state variable (e.g., high-Q IIR accumulator) or buffer needs custom Q-format precision, pass `--config config.json`:
```json
{
  "overrides": {
    "BiquadState::z1": "Q4.28",
    "BiquadState::z2": "Q4.28",
    "fir_process_block::out": "Q1.15"
  }
}
```
Symbol IDs follow `<StructName>::<field>`, `<func>::<param>`, `<func>::var_<local>`, `<func>::__return`, or `global::<name>`, all visible in `analyze --json` or `quant_plan.symbols`.

## Policies & Backends

- `--policy`:
  - `audio-mixed` (default): 16-bit audio buffers & FIR coeffs, 32-bit recursive struct states & math expressions, 64-bit MAC accumulators.
  - `q31`: 32-bit signals/states/coeffs, 64-bit accumulators (~90+ dB SQNR).
  - `q15`: 16-bit signals/states/coeffs, 64-bit accumulators.
- `--backend`: `auto` (compile-time NEON/AVX2 dispatch), `neon`, `avx2`, `scalar`.
