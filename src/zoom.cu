// Deep-zoom animation frames into Seahorse Valley.
// Usage: mandelbrot_zoom [--frames 240] [--width 640] [--height 360] [--depth 1e-12] [--out build/zoom]
// Writes <out>/frame_0000.png ... and prints render times. tools/make_gif.py turns them into a GIF.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "gpu_utils.cuh"
#include "render.cuh"
#include "save_image.h"

int main(int argc, char** argv) {
    int frames = 240, width = 640, height = 360;
    double depth = 1e-12;                 // final view width
    std::string out = "build/zoom";
    for (int i = 1; i < argc; i++) {
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << argv[i] << std::endl; std::exit(1); }
            return argv[++i];
        };
        if      (!std::strcmp(argv[i], "--frames")) frames = std::atoi(next());
        else if (!std::strcmp(argv[i], "--width"))  width = std::atoi(next());
        else if (!std::strcmp(argv[i], "--height")) height = std::atoi(next());
        else if (!std::strcmp(argv[i], "--depth"))  depth = std::atof(next());
        else if (!std::strcmp(argv[i], "--out"))    out = next();
        else {
            std::cerr << "Usage: mandelbrot_zoom [--frames N] [--width W] [--height H] [--depth D] [--out DIR]" << std::endl;
            return 1;
        }
    }
    if (frames < 2) frames = 2;
    std::filesystem::create_directories(out);

    View v;
    v.cx = -0.743643887037151;            // Seahorse Valley
    v.cy = 0.131825904205330;
    v.width = width;
    v.height = height;
    const double start_scale = 3.4;

    const size_t n = static_cast<size_t>(width) * height;
    uchar4 *d_rgba, *h_rgba;
    CUDA_CHECK(cudaMalloc(&d_rgba, n * sizeof(uchar4)));
    CUDA_CHECK(cudaMallocHost(&h_rgba, n * sizeof(uchar4)));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    double float_ms = 0, double_ms = 0;
    int float_frames = 0, double_frames = 0;
    for (int f = 0; f < frames; f++) {
        const double t = static_cast<double>(f) / (frames - 1);
        v.scale = start_scale * std::pow(depth / start_scale, t);           // geometric zoom
        const double zoom_decades = std::log10(start_scale / v.scale);
        v.iter_max = static_cast<int>(500 + 280 * zoom_decades);            // more detail as we zoom in

        CUDA_CHECK(cudaEventRecord(e0));
        const bool used_float = render(d_rgba, v);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        CUDA_CHECK(cudaGetLastError());
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        (used_float ? float_ms : double_ms) += ms;
        (used_float ? float_frames : double_frames)++;

        CUDA_CHECK(cudaMemcpy(h_rgba, d_rgba, n * sizeof(uchar4), cudaMemcpyDeviceToHost));
        char name[64];
        std::snprintf(name, sizeof(name), "/frame_%04d.png", f);
        save_rgba(reinterpret_cast<const uint8_t*>(h_rgba), width, height, (out + name).c_str());
        std::printf("frame %3d/%d  width %.3e  iterations %4d  %s  %7.2f ms\n",
                    f + 1, frames, v.scale, v.iter_max, used_float ? "float " : "double", ms);
    }

    std::printf("\n%d x %d: %d float frames, mean %.2f ms; %d double frames, mean %.2f ms\n", width, height,
                float_frames, float_frames ? float_ms / float_frames : 0.0,
                double_frames, double_frames ? double_ms / double_frames : 0.0);

    CUDA_CHECK(cudaFree(d_rgba));
    CUDA_CHECK(cudaFreeHost(h_rgba));
    return 0;
}
