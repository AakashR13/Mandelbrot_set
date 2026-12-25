#include <vector>
#include <chrono>
#include <cstring>
#include <string>
#include <utility>

#include "gpu_utils.cuh"
#include "fractal_kernels.cuh"
#include "window.h"
#include "save_image.h"
#include "params.h"

// GPU implementation. Usage: mandelbrot_acc <basic|streams|silver|float|silver-float>
//   basic   - one thread per pixel, double precision
//   streams - basic kernel split across N_STREAMS streams, overlapping copies with compute
//   silver  - Mariani-Silver border-tracing subdivision, double precision
//   float   - basic kernel in single precision
//   silver-float - Mariani-Silver in single precision

#ifndef N_STREAMS
#define N_STREAMS 8
#endif

constexpr int THREADS = 256;

enum class Mode { Basic, Streams, Silver, Float, SilverFloat };

static size_t blocks_for(size_t n) { return (n + THREADS - 1) / THREADS; }

template <int P>
static void run_basic(dwell_t* d_colors, dwell_t* h_colors, size_t n, bool use_float) {
    if (use_float)
        basic_kernel<P, float><<<blocks_for(n), THREADS>>>(d_colors, 0, n);
    else
        basic_kernel<P, double><<<blocks_for(n), THREADS>>>(d_colors, 0, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_colors, d_colors, n * sizeof(dwell_t), cudaMemcpyDeviceToHost));
}

template <int P>
static void run_streams(dwell_t* d_colors, dwell_t* h_colors, size_t n) {
    // h_colors is pinned, so the async copies can overlap with kernels in other streams.

    cudaStream_t streams[N_STREAMS];
    for (int i = 0; i < N_STREAMS; i++)
        CUDA_CHECK(cudaStreamCreate(&streams[i]));

    const size_t step = (n + N_STREAMS - 1) / N_STREAMS;
    for (int i = 0; i < N_STREAMS; i++) {
        const size_t offx = step * i;
        if (offx >= n) break;
        const size_t count = std::min(step, n - offx);
        basic_kernel<P, double><<<blocks_for(count), THREADS, 0, streams[i]>>>(d_colors + offx, offx, count);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(h_colors + offx, d_colors + offx, count * sizeof(dwell_t),
                                   cudaMemcpyDeviceToHost, streams[i]));
    }

    for (int i = 0; i < N_STREAMS; i++) {
        CUDA_CHECK(cudaStreamSynchronize(streams[i]));
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
    }
}

template <int P>
static void run_silver(dwell_t* d_colors, dwell_t* h_colors, size_t n_pixels, bool use_float) {
    // Children are only made from rectangles wider/taller than MS_MIN_SIZE, so
    // every rectangle is at least MS_MIN_SIZE / MS_SUBDIV pixels per side.
    const int min_side = MS_MIN_SIZE / MS_SUBDIV;
    const size_t capacity = static_cast<size_t>(win_width / min_side + 1) * (win_height / min_side + 1)
                          + MS_INIT_DIV * MS_INIT_DIV;

    std::vector<Rect> init;
    for (int j = 0; j < MS_INIT_DIV; j++)
        for (int i = 0; i < MS_INIT_DIV; i++) {
            const int x0 = i * win_width / MS_INIT_DIV,  x1 = (i + 1) * win_width / MS_INIT_DIV;
            const int y0 = j * win_height / MS_INIT_DIV, y1 = (j + 1) * win_height / MS_INIT_DIV;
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

    CUDA_CHECK(cudaMemcpy(h_colors, d_colors, n_pixels * sizeof(dwell_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_n_out));
}

template <int P>
static void fractal(window<int>& scr, window<double>& fract, Mode mode,
                    const std::string& variant, const std::string& name) {
    FractalParams h_params(scr, fract);
    CUDA_CHECK(cudaMemcpyToSymbol(d_params, &h_params, sizeof(FractalParams)));
    const size_t n = scr.size();
    // Pinned host buffer for the result. Allocated outside the timed region, like
    // the CPU version's output vector (a renderer would allocate it once).
    dwell_t* h_colors;
    CUDA_CHECK(cudaMallocHost(&h_colors, n * sizeof(dwell_t)));

    // Timed: device allocation, compute, and copy back to the host.
    auto start = std::chrono::steady_clock::now();
    dwell_t* d_colors;
    CUDA_CHECK(cudaMalloc(&d_colors, n * sizeof(dwell_t)));
    switch (mode) {
        case Mode::Basic:   run_basic<P>(d_colors, h_colors, n, false); break;
        case Mode::Float:   run_basic<P>(d_colors, h_colors, n, true);  break;
        case Mode::Streams: run_streams<P>(d_colors, h_colors, n);      break;
        case Mode::Silver:  run_silver<P>(d_colors, h_colors, n, false); break;
        case Mode::SilverFloat: run_silver<P>(d_colors, h_colors, n, true); break;
    }
    CUDA_CHECK(cudaFree(d_colors));
    auto end = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << variant << " " << name << ": " << ms << " ms" << std::endl;

    const std::string fname = "./res/" + name + "_" + variant + ".png";
    plot(scr, h_colors, iter_max, fname.c_str(), true);
    CUDA_CHECK(cudaFreeHost(h_colors));

    std::ofstream out("./reports/timings.csv", std::ios::app);
    if (!out) {
        std::cerr << "Unable to open reports/timings.csv" << std::endl;
        return;
    }
    out << variant << "," << name << "," << win_width << "," << ms << "\n";
}

int main(int argc, char** argv) {
    const char* arg = argc > 1 ? argv[1] : "basic";
    Mode mode;
    if      (!std::strcmp(arg, "basic"))   mode = Mode::Basic;
    else if (!std::strcmp(arg, "streams")) mode = Mode::Streams;
    else if (!std::strcmp(arg, "silver"))  mode = Mode::Silver;
    else if (!std::strcmp(arg, "float"))   mode = Mode::Float;
    else if (!std::strcmp(arg, "silver-float")) mode = Mode::SilverFloat;
    else {
        std::cerr << "Usage: " << argv[0] << " <basic|streams|silver|float|silver-float>" << std::endl;
        return 1;
    }
    const std::string variant = std::string("gpu-") + arg;

    if (getDeviceProps("./reports/device_properties.txt")) return 1;
    // Warm up: create the CUDA context and touch the allocator before timing.
    int* warm;
    CUDA_CHECK(cudaMalloc(&warm, static_cast<size_t>(win_width) * win_height * sizeof(int)));
    CUDA_CHECK(cudaFree(warm));

    window<int> scr(0, win_width, 0, win_height);
    window<double> fract(-2.2, 1.2, -1.7, 1.7);
    fractal<2>(scr, fract, mode, variant, "mandelbrot");

    window<double> fract3(-1.5, 1.5, -1.5, 1.5);
    fractal<3>(scr, fract3, mode, variant, "triple_mandelbrot");
    return 0;
}
