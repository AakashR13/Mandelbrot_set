# Mandelbrot Set: CPU vs GPU

Renders the Mandelbrot set (z² + c) and the "triple" Mandelbrot set (z³ + c) at 8192 × 8192 with up to 500 iterations per pixel. Each image is rendered by six paths, from a single CPU thread to Mariani-Silver on the GPU, and the paths are compared for speed and pixel-level correctness.

![Mandelbrot and triple Mandelbrot](docs/preview.png)

## Paths

| Variant | What it does |
|---|---|
| `cpu-1t` | Reference CPU version, one thread (`src/mandel.cpp`) |
| `cpu-12t` | Same code, rows split across all cores with OpenMP |
| `gpu-basic` | One CUDA thread per pixel, double precision |
| `gpu-streams` | Basic kernel split over 8 streams, with the copies back to the host overlapped with compute |
| `gpu-silver` | Mariani-Silver: if a rectangle's border pixels all have the same iteration count, fill it without computing the inside; otherwise split it into 4 × 4 and repeat |
| `gpu-float` | Basic kernel in single precision |

All GPU paths share one iteration function (`src/fractal_kernels.cuh`). `src/mandel.cu` selects the path with a command-line argument: `bin/mandelbrot_acc <basic|streams|silver|float>`.

## Results

8192 × 8192, 500 iterations, mean of 10 trials. Hardware: GTX 1660 Ti and a 12-thread CPU ([full report](reports/speedup_report.md)).

| Variant | Mandelbrot (ms) | Speedup vs 1 thread | Speedup vs 12 threads | Triple (ms) | Speedup vs 1 thread | Speedup vs 12 threads |
|---|---:|---:|---:|---:|---:|---:|
| `cpu-1t` | 13,661 | 1.0× | – | 34,480 | 1.0× | – |
| `cpu-12t` | 2,075 | 6.6× | 1.0× | 5,282 | 6.5× | 1.0× |
| `gpu-basic` | 512 | 26.7× | 4.1× | 881 | 39.1× | 6.0× |
| `gpu-streams` | 497 | 27.5× | 4.2× | 878 | 39.3× | 6.0× |
| `gpu-silver` | 142 | 96.2× | 14.6× | 200 | 172.3× | 26.4× |
| `gpu-float` | 63 | 216.1× | 32.8× | 74 | 468.8× | 71.8× |

GPU times include allocating device memory and copying the result back to the host. CPU and GPU times exclude saving the image.

**Correctness.** `make check` compares every image with the `cpu-1t` image, pixel by pixel.
- `cpu-12t` is identical to `cpu-1t`.
- The double-precision GPU paths differ in 0.0015% (Mandelbrot) and 0.0026% (triple) of pixels. These are points on the edge of the set, where the GPU's fused multiply-add rounds slightly differently and changes the iteration count.
- `gpu-silver` matches `gpu-basic` exactly for the Mandelbrot. For the triple fractal, 9 of 67 million pixels differ: Mariani-Silver fills over a detail that sits inside a rectangle whose border pixels all share one value.
- `gpu-float` differs in about 0.17% of pixels, since single precision loses accuracy near the edge of the set.

**What the numbers show.**
- The GTX 1660 Ti runs double precision at 1/32 of its single-precision rate, which is why `float` is 8–12× faster than `basic`.
- Streams barely help: copying the result takes about 1.5 ms, against hundreds of milliseconds of compute. A profile confirms that the copies do overlap with the kernels.
- Mariani-Silver avoids computing most of the image, including the expensive interior of the set, where every pixel runs all 500 iterations.

## Requirements

- CUDA Toolkit (tested with 13.1) and an NVIDIA GPU
- g++ with OpenMP (tested with 13.3)
- libpng (`sudo apt install libpng-dev`)
- Python 3 with `venv`, for the benchmark and image check

## Building and running

```bash
git clone https://github.com/AakashR13/Mandelbrot_set.git
cd Mandelbrot_set
make venv          # once: Python environment for the scripts
make               # build both versions, run every path, check the images
```

| Command | What it does |
|---|---|
| `make SIZE=2048 build build-gpu` | Build at another image size (default 8192) |
| `make run` | Run every path; images go to `res/`, timings to `reports/timings.csv` |
| `make check` | Compare every image with the `cpu-1t` image, pixel by pixel (`reports/similarity.txt`) |
| `make bench-quick` | 2048², 3 trials: a quick check after a change |
| `make bench` | 8192², 10 trials: writes `reports/speedup_report.md` |
| `make profiler` | Nsight Systems and Nsight Compute profiles |
| `make clean` | Remove `bin/` and `res/` (`make clean-reports` removes `reports/`) |

## Project structure

```
src/
  mandel.cpp            CPU version (OpenMP)
  mandel.cu             GPU host code: modes, timing, output
  fractal_kernels.cuh   GPU kernels: iteration, basic, Mariani-Silver
  gpu_utils.cuh         CUDA error checking and device info
  save_image.cpp        Colouring and PNG output (libpng)
  params.h              Image size and iteration limit
find_speedup.py         Benchmark driver
similarity.py           Pixel-by-pixel image check
reports/                Benchmark results
```

## License

This project is based on [sol-prog/Mandelbrot_set](https://github.com/sol-prog/Mandelbrot_set) ([article](http://solarianprogrammer.com/2013/02/28/mandelbroot-set-cpp-11/)) and is licensed under **GPL v3**; see [LICENSE](LICENSE).

CUDA extensions and benchmarking were added by **Aakash Gorla**.

Original copyright: 2013 Sol from www.solarianprogrammer.com
