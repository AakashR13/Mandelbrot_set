# Speedup report

- Image: 8192 x 8192, 10 trials per variant
- GPU: NVIDIA GeForce GTX 1660 Ti; CPU threads: 12
- Date: 2026-12-25
- GPU times include device allocation and the copy of 16-bit counts back to a pinned host buffer; allocating that buffer and saving the image are excluded.
- "% px differ" compares each image with the cpu-1t image, pixel by pixel.

## mandelbrot

| Variant | Description | Time (ms) | vs cpu-1t | vs cpu-12t | % px differ |
|---|---|---:|---:|---:|---:|
| cpu-1t | CPU, 1 thread | 15576.48 ± 344.69 | 1.0x | 0.1x | ref |
| cpu-12t | CPU, OpenMP, all threads | 2309.68 ± 83.32 | 6.7x | 1.0x | 0.0000 |
| gpu-basic | GPU, one thread per pixel (double) | 542.40 ± 23.44 | 28.7x | 4.3x | 0.0015 |
| gpu-streams | GPU, basic kernel over 8 streams, copies overlapped | 524.69 ± 23.84 | 29.7x | 4.4x | 0.0015 |
| gpu-silver | GPU, Mariani-Silver subdivision (double) | 139.28 ± 6.19 | 111.8x | 16.6x | 0.0015 |
| gpu-float | GPU, basic kernel in single precision | 50.16 ± 2.61 | 310.5x | 46.0x | 0.1649 |
| gpu-silver-float | GPU, Mariani-Silver in single precision | 22.07 ± 1.71 | 705.9x | 104.7x | 0.1649 |

## triple_mandelbrot

| Variant | Description | Time (ms) | vs cpu-1t | vs cpu-12t | % px differ |
|---|---|---:|---:|---:|---:|
| cpu-1t | CPU, 1 thread | 39609.16 ± 1406.40 | 1.0x | 0.1x | ref |
| cpu-12t | CPU, OpenMP, all threads | 5837.59 ± 176.26 | 6.8x | 1.0x | 0.0000 |
| gpu-basic | GPU, one thread per pixel (double) | 962.75 ± 42.47 | 41.1x | 6.1x | 0.0026 |
| gpu-streams | GPU, basic kernel over 8 streams, copies overlapped | 958.52 ± 45.59 | 41.3x | 6.1x | 0.0026 |
| gpu-silver | GPU, Mariani-Silver subdivision (double) | 194.06 ± 16.54 | 204.1x | 30.1x | 0.0027 |
| gpu-float | GPU, basic kernel in single precision | 60.19 ± 2.51 | 658.1x | 97.0x | 0.1847 |
| gpu-silver-float | GPU, Mariani-Silver in single precision | 22.11 ± 0.80 | 1791.6x | 264.1x | 0.1847 |

