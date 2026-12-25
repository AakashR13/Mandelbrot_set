# GPU tuning summary

Measured on a GTX 1660 Ti Mobile at 8192 × 8192 with `tools/tune.py` (GPU only, runs interleaved, medians). Full tables: [basic](tuning_basic.md), [silver](tuning_silver.md), [fastmath](tuning_fastmath.md).

| What | Tried | Result | Kept |
|---|---|---|---|
| Per-pixel kernel block shape | 256×1, 128×1, 512×1, 64×4, 32×8, 16×16, 32×16 | Double: all within 1% (limited by the FP64 rate). Float: within about 5%, the run-to-run noise | 256×1 (unchanged) |
| Mariani-Silver settings | initial grid 8/16/32, split 2/4, minimum size 16/32/64, threads 128/256 | 32×32 initial grid with 4×4 splits: about 10% faster in double, about 8% in float. No setting changes more than 0.0001% of pixels (the tuned settings fill over 22–30 pixels per 8192² image, against 0–9 before) | grid 32, split 4, minimum 32, 128 threads (was grid 16, 256 threads) |
| `-ftz=true`, `--use_fast_math` | separate builds | No gain (0–4% slower, within noise); output unchanged | off |
| Registers | `-Xptxas -v` | 26–44 registers per thread, enough for full occupancy | no `__launch_bounds__` needed |
