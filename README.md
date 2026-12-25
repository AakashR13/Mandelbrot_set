# Mandelbrot Set: CPU vs GPU

Renders the Mandelbrot set (z² + c) and the "triple" Mandelbrot set (z³ + c) at 8192 × 8192 with up to 500 iterations per pixel. Each image is rendered by seven paths, from a single CPU thread to Mariani-Silver on the GPU, and the paths are compared for speed and pixel-level correctness.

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
| `gpu-silver-float` | Mariani-Silver in single precision |

All GPU paths share one iteration function (`src/fractal_kernels.cuh`). `src/mandel.cu` selects the path with a command-line argument: `bin/mandelbrot_acc <basic|streams|silver|float|silver-float>`. Every GPU path returns 16-bit iteration counts into pinned host memory, which halves the copy back to the host and speeds it up.

## Results

8192 × 8192, 500 iterations, mean of 10 trials. Hardware: GTX 1660 Ti and a 12-thread CPU ([full report](reports/speedup_report.md)).

| Variant | Mandelbrot (ms) | Speedup vs 1 thread | Speedup vs 12 threads | Triple (ms) | Speedup vs 1 thread | Speedup vs 12 threads |
|---|---:|---:|---:|---:|---:|---:|
| `cpu-1t` | 15,576 | 1.0× | – | 39,609 | 1.0× | – |
| `cpu-12t` | 2,310 | 6.7× | 1.0× | 5,838 | 6.8× | 1.0× |
| `gpu-basic` | 542 | 28.7× | 4.3× | 963 | 41.1× | 6.1× |
| `gpu-streams` | 525 | 29.7× | 4.4× | 959 | 41.3× | 6.1× |
| `gpu-silver` | 139 | 111.8× | 16.6× | 194 | 204.1× | 30.1× |
| `gpu-float` | 50 | 310.5× | 46.0× | 60 | 658.1× | 97.0× |
| `gpu-silver-float` | 22 | 705.9× | 104.7× | 22 | 1791.6× | 264.1× |

GPU times include allocating device memory and copying the result back to the host. They exclude allocating the pinned host buffer, which a renderer would allocate once, just as the CPU times exclude allocating their output. Image saving is excluded throughout.

**Correctness.** `make check` compares every image with the `cpu-1t` image, pixel by pixel.
- `cpu-12t` is identical to `cpu-1t`.
- The double-precision GPU paths differ in 0.0015% (Mandelbrot) and 0.0026% (triple) of pixels. These are points on the edge of the set, where the GPU's fused multiply-add rounds slightly differently and changes the iteration count.
- Mariani-Silver adds almost no error. `gpu-silver` matches `gpu-basic` exactly for the Mandelbrot and differs in 9 of 67 million pixels for the triple fractal. `gpu-silver-float` differs from `gpu-float` in 2 and 9 pixels. Each of these is a detail inside a rectangle whose border pixels all share one value, so the method fills over it.
- The float paths differ in about 0.17–0.18% of pixels, since single precision loses accuracy near the edge of the set. At deeper zooms float stops being usable whichever method you use.

**What the numbers show.**
- The GTX 1660 Ti runs double precision at 1/32 of its single-precision rate, which is why `float` is 10–16× faster than `basic`.
- Mariani-Silver avoids computing most of the image, including the expensive interior of the set, where every pixel runs all 500 iterations. It cuts compute by 4–5×.
- Streams barely help: the copy is small next to the compute, and a profile confirms the copies do overlap with the kernels.
- At 22 ms, `gpu-silver-float` spends about 8 ms computing and 13 ms copying the 134 MB result. Copying is now the largest cost, and only keeping the result on the GPU (for example, to display it) would avoid it.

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
