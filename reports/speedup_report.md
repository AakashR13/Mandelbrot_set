# Speedup report

- Image: 8192 x 8192, 10 trials per variant
- GPU: NVIDIA GeForce GTX 1660 Ti; CPU threads: 12
- Date: 2026-12-25
- GPU times include device allocation and the copy back to the host; image saving is excluded.
- "% px differ" compares each image with the cpu-1t image, pixel by pixel.

## mandelbrot

| Variant | Description | Time (ms) | vs cpu-1t | vs cpu-12t | % px differ |
|---|---|---:|---:|---:|---:|
| cpu-1t | CPU, 1 thread | 13661.44 ± 184.44 | 1.0x | 0.2x | ref |
| cpu-12t | CPU, OpenMP, all threads | 2075.12 ± 135.17 | 6.6x | 1.0x | 0.0000 |
| gpu-basic | GPU, one thread per pixel (double) | 511.71 ± 15.70 | 26.7x | 4.1x | 0.0015 |
| gpu-streams | GPU, basic kernel over 8 streams, copies overlapped | 496.78 ± 17.11 | 27.5x | 4.2x | 0.0015 |
| gpu-silver | GPU, Mariani-Silver subdivision (double) | 142.06 ± 4.07 | 96.2x | 14.6x | 0.0015 |
| gpu-float | GPU, basic kernel in single precision | 63.21 ± 1.22 | 216.1x | 32.8x | 0.1649 |

## triple_mandelbrot

| Variant | Description | Time (ms) | vs cpu-1t | vs cpu-12t | % px differ |
|---|---|---:|---:|---:|---:|
| cpu-1t | CPU, 1 thread | 34479.86 ± 259.42 | 1.0x | 0.2x | ref |
| cpu-12t | CPU, OpenMP, all threads | 5281.63 ± 33.97 | 6.5x | 1.0x | 0.0000 |
| gpu-basic | GPU, one thread per pixel (double) | 881.42 ± 19.75 | 39.1x | 6.0x | 0.0026 |
| gpu-streams | GPU, basic kernel over 8 streams, copies overlapped | 878.07 ± 21.41 | 39.3x | 6.0x | 0.0026 |
| gpu-silver | GPU, Mariani-Silver subdivision (double) | 200.16 ± 17.56 | 172.3x | 26.4x | 0.0027 |
| gpu-float | GPU, basic kernel in single precision | 73.54 ± 0.42 | 468.8x | 71.8x | 0.1847 |

