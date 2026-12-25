#include <vector>
#include <chrono>
#include <cstring>
#include <string>
#include <algorithm>
#include <utility>

#include "gpu_utils.cuh"
#include "fractal_kernels.cuh"
#include "window.h"
#include "save_image.h"
#include "params.h"
#include "cli.h"

// GPU implementation. Usage: mandelbrot_acc <basic|silver|float|silver-float> [--size N] [--out DIR] [--no-save] [--save-counts]
//   basic   - one thread per pixel, double precision
//   silver  - Mariani-Silver border-tracing subdivision, double precision
//   float   - basic kernel in single precision
//   silver-float - Mariani-Silver in single precision

constexpr int THREADS = 256;

enum class Mode { Basic, Silver, Float, SilverFloat };

static size_t blocks_for(size_t n) { return (n + THREADS - 1) / THREADS; }

template <int P>
// Launch the compute only; fractal() copies the result back and times both parts.
static void run_basic(dwell_t* d_colors, size_t n, bool use_float) {
    if (use_float)
        basic_kernel<P, float><<<blocks_for(n), THREADS>>>(d_colors, 0, n);
    else
        basic_kernel<P, double><<<blocks_for(n), THREADS>>>(d_colors, 0, n);
    CUDA_CHECK(cudaGetLastError());
}

template <int P>
static void run_silver(dwell_t* d_colors, int width, int height, bool use_float) {
    // Children are only made from rectangles wider/taller than MS_MIN_SIZE, so
    // every rectangle is at least MS_MIN_SIZE / MS_SUBDIV pixels per side.
    const int min_side = MS_MIN_SIZE / MS_SUBDIV;
    const size_t capacity = static_cast<size_t>(width / min_side + 1) * (height / min_side + 1)
                          + MS_INIT_DIV * MS_INIT_DIV;

    std::vector<Rect> init;
    for (int j = 0; j < MS_INIT_DIV; j++)
        for (int i = 0; i < MS_INIT_DIV; i++) {
            const int x0 = i * width / MS_INIT_DIV,  x1 = (i + 1) * width / MS_INIT_DIV;
            const int y0 = j * height / MS_INIT_DIV, y1 = (j + 1) * height / MS_INIT_DIV;
            if (x1 > x0 && y1 > y0) init.push_back(Rect{x0, y0, x1 - x0, y1 - y0});
        }

    Rect *d_in, *d_out;
    int* d_n_out;
    CUDA_CHECK(cudaMalloc(&d_in, capacity * sizeof(Rect)));
    CUDA_CHECK(cudaMalloc(&d_out, capacity * sizeof(Rect)));
    CUDA_CHECK(cudaMalloc(&d_n_out, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, init.data(), init.size() * sizeof(Rect), cudaMemcpyHostToDevice));

    int n = static_cast<int>(init.size());
    for (int level = 0; n > 0; level++) {
        CUDA_CHECK(cudaMemset(d_n_out, 0, sizeof(int)));
        const bool last = level == MS_MAX_LEVEL - 1;
        if (use_float)
            ms_level<P, float><<<n, MS_THREADS>>>(d_colors, d_in, d_out, d_n_out, last);
        else
            ms_level<P, double><<<n, MS_THREADS>>>(d_colors, d_in, d_out, d_n_out, last);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(&n, d_n_out, sizeof(int), cudaMemcpyDeviceToHost));
        if (static_cast<size_t>(n) > capacity) {
            std::cerr << "Mariani-Silver queue overflow (" << n << " > " << capacity << ")" << std::endl;
            std::exit(EXIT_FAILURE);
        }
        std::swap(d_in, d_out);
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_n_out));
}

template <int P>
static void fractal(window<int>& scr, window<double>& fract, Mode mode, const Options& opt,
                    const std::string& variant, const std::string& name) {
    FractalParams h_params(scr, fract, kDefaultIter);
    CUDA_CHECK(cudaMemcpyToSymbol(d_params, &h_params, sizeof(FractalParams)));
    const size_t n = scr.size();
    // Pinned host buffer for the result. Allocated outside the timed region, like
    // the CPU version's output vector (a renderer would allocate it once).
    dwell_t* h_colors;
    CUDA_CHECK(cudaMallocHost(&h_colors, n * sizeof(dwell_t)));

    cudaEvent_t ev_start, ev_computed, ev_copied;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_computed));
    CUDA_CHECK(cudaEventCreate(&ev_copied));

    // Total (wall clock): device allocation, compute and copy back to the host.
    // CUDA events split it into compute and copy.
    auto start = std::chrono::steady_clock::now();
    dwell_t* d_colors;
    CUDA_CHECK(cudaMalloc(&d_colors, n * sizeof(dwell_t)));
    CUDA_CHECK(cudaEventRecord(ev_start));
    switch (mode) {
        case Mode::Basic:       run_basic<P>(d_colors, n, false); break;
        case Mode::Float:       run_basic<P>(d_colors, n, true);  break;
        case Mode::Silver:      run_silver<P>(d_colors, scr.width(), scr.height(), false); break;
        case Mode::SilverFloat: run_silver<P>(d_colors, scr.width(), scr.height(), true);  break;
    }
    CUDA_CHECK(cudaEventRecord(ev_computed));
    CUDA_CHECK(cudaMemcpy(h_colors, d_colors, n * sizeof(dwell_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev_copied));
    CUDA_CHECK(cudaEventSynchronize(ev_copied));
    CUDA_CHECK(cudaFree(d_colors));
    auto end = std::chrono::steady_clock::now();

    const double ms = std::chrono::duration<double, std::milli>(end - start).count();
    float compute_ms = 0, copy_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&compute_ms, ev_start, ev_computed));
    CUDA_CHECK(cudaEventElapsedTime(&copy_ms, ev_computed, ev_copied));
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_computed));
    CUDA_CHECK(cudaEventDestroy(ev_copied));

    std::cout << variant << " " << name << ": " << ms << " ms (compute " << compute_ms
              << ", copy " << copy_ms << ")" << std::endl;

    if (opt.save_image)
        plot(scr, h_colors, kDefaultIter, opt.res(name + "_" + variant + ".png").c_str(), true);
    if (opt.save_counts)
        save_counts(scr, h_colors, opt.counts(name + "_" + variant + ".png").c_str());
    CUDA_CHECK(cudaFreeHost(h_colors));

    std::ofstream out(opt.report("timings.csv"), std::ios::app);
    if (!out) {
        std::cerr << "Unable to open reports/timings.csv" << std::endl;
        return;
    }
    out << variant << "," << name << "," << scr.width() << "," << ms << "," << compute_ms << "," << copy_ms << "\n";
}

int main(int argc, char** argv) {
    static const char* usage = "Usage: mandelbrot_acc <basic|silver|float|silver-float> [--size N] [--out DIR] [--no-save] [--save-counts]";
    Options opt = parse_options(argc, argv, usage);
    if (opt.mode.empty()) opt.mode = "basic";
    const char* arg = opt.mode.c_str();
    Mode mode;
    if      (!std::strcmp(arg, "basic"))   mode = Mode::Basic;
    else if (!std::strcmp(arg, "silver"))  mode = Mode::Silver;
    else if (!std::strcmp(arg, "float"))   mode = Mode::Float;
    else if (!std::strcmp(arg, "silver-float")) mode = Mode::SilverFloat;
    else {
        std::cerr << usage << std::endl;
        return 1;
    }
    const std::string variant = std::string("gpu-") + arg;

    if (getDeviceProps(opt.report("device_properties.txt").c_str())) return 1;
    // Warm up: create the CUDA context and touch the allocator before timing.
    int* warm;
    CUDA_CHECK(cudaMalloc(&warm, static_cast<size_t>(opt.size) * opt.size * sizeof(dwell_t)));
    CUDA_CHECK(cudaFree(warm));

    window<int> scr(0, opt.size, 0, opt.size);
    window<double> fract(-2.2, 1.2, -1.7, 1.7);
    fractal<2>(scr, fract, mode, opt, variant, "mandelbrot");

    window<double> fract3(-1.5, 1.5, -1.5, 1.5);
    fractal<3>(scr, fract3, mode, opt, variant, "triple_mandelbrot");
    return 0;
}
