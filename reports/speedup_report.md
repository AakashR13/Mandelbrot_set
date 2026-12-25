# Speedup report

- Image: 8192 x 8192; 10 timed trials per variant after one discarded warm-up round, variants interleaved within each trial.
- GPU: NVIDIA GeForce GTX 1660 Ti; SM clock 1455–1920 MHz while busy (median 1920), temperature 38–52 °C.
- CPU threads: 12. Date: 2026-12-25.
- Time = wall clock for device allocation, compute and the copy of 16-bit counts to a pinned host buffer. Compute and copy are measured with CUDA events. Allocating the host buffer and saving images are excluded.
- Speedups use medians. "% px differ" and "max Δ iter" compare iteration counts with cpu-1t, pixel by pixel.

## mandelbrot

| Variant | Description | Median ms (IQR) | Mean ms | Compute / copy ms | vs cpu-1t | vs cpu-12t | % px differ | max Δ iter |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cpu-1t | CPU, 1 thread | 13546.20 (13498.32–13633.52) | 13567.93 | – | 1.0x | 0.1x | ref | ref |
| cpu-12t | CPU, OpenMP, all threads | 1474.56 (1463.91–1482.28) | 1474.63 | – | 9.2x | 1.0x | 0.0000 | 0 |
| gpu-basic | GPU, one thread per pixel (double) | 505.09 (488.82–508.18) | 500.44 | 492.5 / 11.8 | 26.8x | 2.9x | 0.0015 | 188 |
| gpu-silver | GPU, Mariani-Silver (double) | 88.90 (88.58–89.16) | 89.04 | 76.8 / 11.8 | 152.4x | 16.6x | 0.0015 | 358 |
| gpu-float | GPU, one thread per pixel (float) | 35.87 (35.81–35.98) | 35.90 | 23.9 / 11.6 | 377.7x | 41.1x | 0.1649 | 414 |
| gpu-silver-float | GPU, Mariani-Silver (float) | 17.16 (16.95–17.46) | 17.24 | 5.0 / 11.8 | 789.6x | 85.9x | 0.1649 | 414 |

## triple_mandelbrot

| Variant | Description | Median ms (IQR) | Mean ms | Compute / copy ms | vs cpu-1t | vs cpu-12t | % px differ | max Δ iter |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cpu-1t | CPU, 1 thread | 34442.80 (34415.50–34447.65) | 34392.67 | – | 1.0x | 0.1x | ref | ref |
| cpu-12t | CPU, OpenMP, all threads | 3663.06 (3658.56–3675.26) | 3667.68 | – | 9.4x | 1.0x | 0.0000 | 0 |
| gpu-basic | GPU, one thread per pixel (double) | 844.79 (843.73–847.46) | 845.47 | 833.0 / 11.7 | 40.8x | 4.3x | 0.0026 | 210 |
| gpu-silver | GPU, Mariani-Silver (double) | 151.73 (150.94–152.38) | 151.68 | 139.9 / 11.7 | 227.0x | 24.1x | 0.0027 | 320 |
| gpu-float | GPU, one thread per pixel (float) | 41.27 (41.20–41.56) | 41.36 | 29.3 / 11.7 | 834.6x | 88.8x | 0.1847 | 410 |
| gpu-silver-float | GPU, Mariani-Silver (float) | 18.19 (18.12–18.23) | 18.19 | 6.1 / 11.9 | 1893.4x | 201.4x | 0.1847 | 410 |

