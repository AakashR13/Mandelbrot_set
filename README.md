# Mandelbrot Set: CPU vs GPU

[![build](https://github.com/AakashR13/Mandelbrot_set/actions/workflows/build.yml/badge.svg)](https://github.com/AakashR13/Mandelbrot_set/actions/workflows/build.yml)

Renders the Mandelbrot set (z² + c) and the "triple" Mandelbrot set (z³ + c) six ways, from a single CPU thread to Mariani-Silver subdivision on the GPU. Each path is benchmarked at 8192 × 8192 and checked against the CPU output pixel by pixel. The same GPU code also drives a deep-zoom animation and a real-time explorer.

![Mandelbrot and triple Mandelbrot, smooth colouring](docs/hero.png)

## Zoom and explorer

![Zoom into Seahorse Valley](docs/zoom.webp)

A 3.4-trillion-times zoom into Seahorse Valley (`make zoom`), at 640 × 360. The first 74 frames render in single precision at about 0.4 ms each. Past that point neighbouring pixels are too close together for float, so the renderer switches to double, at 10–50 ms per frame. The iteration limit rises from 500 to 4,000 as the zoom deepens.

![Explorer](docs/explorer.png)

`make explore` opens a window you can pan and zoom live. CUDA renders each frame directly into an OpenGL buffer, taking about 0.55 ms for 1280 × 720, so the frame rate is set by the display.

| Input | Action |
|---|---|
| Drag | Pan |
| Wheel | Zoom at the cursor |
| `+` / `-` | Change the iteration limit |
| `1` / `2` | Mandelbrot / triple Mandelbrot |
| `p` | Precision: auto, float or double |
| `s` | Save a screenshot |
| `r` | Reset the view |
| `Esc` | Quit |

On laptops with two GPUs, OpenGL normally runs on the integrated one, where CUDA can't share buffers with it. `make explore` asks for the NVIDIA GPU (PRIME offload). Without it, the explorer copies each frame through host memory instead, which works but costs a copy per frame.

## The six paths

| Variant | What it does |
|---|---|
| `cpu-1t` | Reference CPU version, one thread (`src/mandel.cpp`) |
| `cpu-12t` | Same code, rows split across all cores with OpenMP |
| `gpu-basic` | One CUDA thread per pixel, double precision |
| `gpu-silver` | Mariani-Silver: if a rectangle's border pixels all have the same iteration count, fill it without computing the inside; otherwise split it into 4 × 4 and repeat |
| `gpu-float` | One thread per pixel, single precision |
| `gpu-silver-float` | Mariani-Silver, single precision |

All GPU paths share one iteration function (`src/fractal_kernels.cuh`) and return 16-bit iteration counts into pinned host memory. `bin/mandelbrot_acc <basic|silver|float|silver-float>` selects the path.

## Results

8192 × 8192, 500 iterations, median of 10 trials. Hardware: GTX 1660 Ti Mobile (SM clock 1920 MHz for most of the run) and a 12-thread CPU. The [full report](reports/speedup_report.md) has the spread, means and compute/copy splits.

| Variant | Mandelbrot (ms) | Speedup vs 1 thread | Speedup vs 12 threads | Triple (ms) | Speedup vs 1 thread | Speedup vs 12 threads |
|---|---:|---:|---:|---:|---:|---:|
| `cpu-1t` | 13,546 | 1.0× | – | 34,443 | 1.0× | – |
| `cpu-12t` | 1,475 | 9.2× | 1.0× | 3,663 | 9.4× | 1.0× |
| `gpu-basic` | 505 | 27× | 2.9× | 845 | 41× | 4.3× |
| `gpu-silver` | 88.9 | 152× | 17× | 152 | 227× | 24× |
| `gpu-float` | 35.9 | 378× | 41× | 41.3 | 835× | 89× |
| `gpu-silver-float` | 17.2 | 790× | 86× | 18.2 | 1,893× | 201× |

![Median time per variant, log scale](docs/speedup.png)

![Share of GPU time spent computing vs copying](docs/breakdown.png)

**Correctness** (iteration counts compared with `cpu-1t`, pixel by pixel; [details](reports/similarity.txt)):
- `cpu-12t` is identical.
- The double-precision GPU paths differ in 0.0015% (Mandelbrot) and 0.0026% (triple) of pixels. These are points on the edge of the set, where the GPU's fused multiply-add rounds slightly differently.
- Mariani-Silver differs from the per-pixel kernel in 22–30 pixels out of 67 million: details inside a rectangle whose border pixels all share one value, which the method fills over. The faster tuned settings cause slightly more of these than the old ones (0–9 pixels).
- The float paths differ in 0.16–0.18% of pixels.

## How it's measured

- **What's timed.** GPU: wall-clock time for allocating device memory, computing and copying the counts back to the host. CUDA events split that into compute and copy. CPU: the computation only. Allocating the output buffer and saving images are excluded for both.
- **Repeats.** One warm-up round is discarded, then each variant runs 10 times. The variants are interleaved within each round, so a change in conditions affects all of them. Reported times are medians, with the 25th–75th percentile range in the [full report](reports/speedup_report.md).
- **GPU state.** `nvidia-smi` samples the SM clock and temperature throughout, and the report records the range. This is a laptop GPU, which slows down as it heats up.
- **Correctness.** Every variant saves its raw iteration counts as a lossless 16-bit PNG, and `similarity.py` compares them with the `cpu-1t` counts pixel by pixel.

## What I learned

- **A weak baseline inflates speedups.** The first version reported 240×, against a CPU loop that went through `std::function` and full complex-number checks. Fixing those made the single-threaded CPU about 9× faster, and OpenMP adds another 9×. Against all 12 CPU threads, the per-pixel GPU kernel in double is only 3–4× faster.
- **This GPU is slow at double precision.** The GTX 1660 Ti runs FP64 at 1/32 of its FP32 rate, so float needs 20–28× less compute time than double. It's also why changing the block shape made no difference in double.
- **Float is accurate enough for overviews but not for counts.** Float carries about 7 significant digits. Near the edge of the set, where iteration is chaotic, that rounding changes the escape count of about 0.17% of pixels; double changes about 100× fewer. It also limits float to roughly a 10⁶× zoom.
- **Once compute is fast, copying dominates.** Storing counts in 16 bits and copying into pinned memory cut the copy from 29 ms to 12 ms per image. Even so, `gpu-silver-float` spends twice as long copying (12 ms) as computing (5–6 ms).
- **Mariani-Silver trades a few pixels for a big speedup.** Skipping uniform regions, including the costly interior where every pixel runs all 500 iterations, cuts compute about 6×, at the cost of a few dozen pixels per image.
- **Overlapping copies with compute only helps if copies matter.** An earlier version split the work across CUDA streams. A profile confirmed the copies overlapped, but they took about 1.5 ms against hundreds of milliseconds of compute, so it was removed.
- **Tuning came in small steps.** A sweep of Mariani-Silver settings found a 32 × 32 starting grid about 10% faster than 16 × 16. Fast-math flags and block shapes didn't help ([tuning summary](reports/tuning.md)).

## Requirements

- CUDA Toolkit (tested with 13.1) and an NVIDIA GPU
- g++ with OpenMP (tested with 13.3)
- libpng, freeglut and GLEW: `sudo apt install libpng-dev libglut-dev libglew-dev`
- Python 3 with `venv`, for the benchmark, tests and charts

## Building and running

```bash
git clone https://github.com/AakashR13/Mandelbrot_set.git
cd Mandelbrot_set
make venv          # once: Python environment for the scripts
make               # build, run every path, check the counts
```

| Command | What it does |
|---|---|
| `make test` | Render every variant at 512² and 1000² and check the counts (`make test-cpu` needs no GPU) |
| `make bench-quick` | 2048², 3 trials: a quick check after a change |
| `make bench` | 8192², 10 trials: writes `reports/speedup_report.md` |
| `make explore` | Real-time explorer |
| `make zoom` | Render the zoom frames and encode `docs/zoom.webp` |
| `make render` | Smooth-coloured 2048² images in `res/` |
| `make profiler` | Nsight Systems and Nsight Compute profiles |
| `make clean` | Remove `bin/`, `res/` and `build/` (`make clean-reports` removes `reports/`) |

Both benchmark programs accept `--size N`, `--out DIR`, `--no-save` and `--save-counts`. `tools/tune.py` runs the tuning sweeps, and `tools/make_charts.py` draws the charts from `reports/timings.csv`.

## Project structure

```
src/
  mandel.cpp            CPU version (OpenMP)
  mandel.cu             GPU benchmark program: modes, timing, output
  fractal_kernels.cuh   GPU kernels: iteration, per-pixel, Mariani-Silver
  render.cuh            Smooth-colour GPU renderer (explorer, zoom, render mode)
  explorer.cu           Real-time explorer (freeglut, GLEW, CUDA-OpenGL interop)
  zoom.cu               Zoom animation frames
  save_image.cpp        PNG output (libpng)
  gpu_utils.cuh         CUDA error checking and device info
  cli.h, params.h       Options and defaults
find_speedup.py         Benchmark driver
similarity.py           Pixel-by-pixel count comparison
tests/                  End-to-end output checks
tools/                  Tuning sweeps, charts, animation encoding
reports/                Benchmark, accuracy and tuning results
docs/                   Images for this README
```

## License

This project is based on [sol-prog/Mandelbrot_set](https://github.com/sol-prog/Mandelbrot_set) ([article](http://solarianprogrammer.com/2013/02/28/mandelbroot-set-cpp-11/)) and is licensed under **GPL v3**; see [LICENSE](LICENSE).

CUDA extensions and benchmarking were added by **Aakash Gorla**.

Original copyright: 2013 Sol from www.solarianprogrammer.com
