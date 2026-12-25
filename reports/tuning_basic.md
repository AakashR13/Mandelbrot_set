# Tuning: basic

8192 x 8192, median of 5 interleaved runs. Times are summed over both fractals. "% differ" is the worse fractal's share of pixels whose count differs from the per-pixel reference with default settings (gpu-basic for double, gpu-float for float).

| Config | basic compute ms | basic total ms | basic % differ | float compute ms | float total ms | float % differ |
|---|---:|---:|---:|---:|---:|---:|
| 16x16 | 1263.8 | 1288.1 | 0.0000 | 58.0 | 81.9 | 0.0000 |
| 32x8 | 1278.9 | 1302.9 | 0.0000 | 56.5 | 80.7 | 0.0000 |
| 128x1 | 1279.1 | 1304.2 | 0.0000 | 51.7 | 76.2 | 0.0000 |
| 64x4 | 1279.1 | 1303.0 | 0.0000 | 54.7 | 79.2 | 0.0000 |
| 256x1 | 1279.6 | 1303.4 | 0.0000 | 53.9 | 79.7 | 0.0000 |
| 32x16 | 1279.9 | 1303.5 | 0.0000 | 60.2 | 85.3 | 0.0000 |
| 512x1 | 1280.0 | 1303.7 | 0.0000 | 59.3 | 83.3 | 0.0000 |
