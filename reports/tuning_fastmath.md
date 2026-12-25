# Tuning: fastmath

8192 x 8192, median of 7 interleaved runs. Times are summed over both fractals. "% differ" is the worse fractal's share of pixels whose count differs from the per-pixel reference with default settings (gpu-basic for double, gpu-float for float).

| Config | float compute ms | float total ms | float % differ | silver-float compute ms | silver-float total ms | silver-float % differ | basic compute ms | basic total ms | basic % differ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 54.1 | 78.5 | 0.0000 | 12.1 | 36.6 | 0.0000 | 1279.1 | 1303.9 | 0.0000 |
| fast_math | 56.2 | 80.6 | 0.0000 | 12.7 | 37.2 | 0.0000 | 1279.1 | 1302.8 | 0.0000 |
| ftz | 56.3 | 82.6 | 0.0000 | 12.7 | 36.9 | 0.0000 | 1279.1 | 1302.8 | 0.0000 |
