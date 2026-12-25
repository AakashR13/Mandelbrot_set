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

// GPU implementation. Usage: mandelbrot_acc <basic|streams|silver|float>
//   basic   - one thread per pixel, double precision
//   streams - basic kernel split across N_STREAMS streams, overlapping copies with compute
//   silver  - Mariani-Silver border-tracing subdivision, double precision
//   float   - basic kernel in single precision

#ifndef N_STREAMS
#define N_STREAMS 8
#endif

constexpr int THREADS = 256;

enum class Mode { Basic, Streams, Silver, Float };

static size_t blocks_for(size_t n) { return (n + THREADS - 1) / THREADS; }

template <int P>
static void run_basic(int* d_colors, std::vector<int>& colors, bool use_float) {
    const size_t n = colors.size();
    if (use_float)
        basic_kernel<P, float><<<blocks_for(n), THREADS>>>(d_colors, 0, n);
    else
        basic_kernel<P, double><<<blocks_for(n), THREADS>>>(d_colors, 0, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(colors.data(), d_colors, n * sizeof(int), cudaMemcpyDeviceToHost));
}

template <int P>
static void run_streams(int* d_colors, std::vector<int>& colors) {
    const size_t n = colors.size();
    // Pin the host buffer so async copies can overlap with kernels in other streams.
    CUDA_CHECK(cudaHostRegister(colors.data(), n * sizeof(int), cudaHostRegisterDefault));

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
        CUDA_CHECK(cudaMemcpyAsync(colors.data() + offx, d_colors + offx, count * sizeof(int),
                                   cudaMemcpyDeviceToHost, streams[i]));
    }

    for (int i = 0; i < N_STREAMS; i++) {
        CUDA_CHECK(cudaStreamSynchronize(streams[i]));
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
    }
    CUDA_CHECK(cudaHostUnregister(colors.data()));
}

template <int P>
static void run_silver(int* d_colors, std::vector<int>& colors) {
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
        ms_level<P><<<n, MS_THREADS>>>(d_colors, d_in, d_out, d_n_out, level == MS_MAX_LEVEL - 1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(&n, d_n_out, sizeof(int), cudaMemcpyDeviceToHost));
        if (static_cast<size_t>(n) > capacity) {
            std::cerr << "Mariani-Silver queue overflow (" << n << " > " << capacity << ")" << std::endl;
            std::exit(EXIT_FAILURE);
        }
        std::swap(d_in, d_out);
    }

    CUDA_CHECK(cudaMemcpy(colors.data(), d_colors, colors.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_n_out));
}

template <int P>
static void fractal(window<int>& scr, window<double>& fract, Mode mode,
                    const std::string& variant, const std::string& name) {
    FractalParams h_params(scr, fract);
    CUDA_CHECK(cudaMemcpyToSymbol(d_params, &h_params, sizeof(FractalParams)));
    std::vector<int> colors(scr.size());

    // Timed: device allocation, compute, and copy back to the host.
    auto start = std::chrono::steady_clock::now();
    int* d_colors;
    CUDA_CHECK(cudaMalloc(&d_colors, colors.size() * sizeof(int)));
    switch (mode) {
        case Mode::Basic:   run_basic<P>(d_colors, colors, false); break;
        case Mode::Float:   run_basic<P>(d_colors, colors, true);  break;
        case Mode::Streams: run_streams<P>(d_colors, colors);      break;
        case Mode::Silver:  run_silver<P>(d_colors, colors);       break;
    }
    CUDA_CHECK(cudaFree(d_colors));
    auto end = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << variant << " " << name << ": " << ms << " ms" << std::endl;

    const std::string fname = "./res/" + name + "_" + variant + ".png";
    plot(scr, colors, iter_max, fname.c_str(), true);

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
    else {
        std::cerr << "Usage: " << argv[0] << " <basic|streams|silver|float>" << std::endl;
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
