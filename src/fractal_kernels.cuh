#ifndef FRACTAL_KERNELS_CUH
#define FRACTAL_KERNELS_CUH

#include <cstdint>
#include <cuda_runtime.h>
#include "window.h"
#include "params.h"

// Per-pixel iteration count. 16 bits halves the result copy compared with int.
using dwell_t = uint16_t;
constexpr int kMaxDwell = UINT16_MAX;   // iter_max must not exceed this

// Mapping from pixel coordinates to the complex plane, kept in constant memory
struct FractalParams {
    int width;              // image size in pixels
    int height;
    int iter_max;           // iteration limit
    double scr_width;       // width and height as doubles, for the coordinate mapping
    double scr_height;
    double fr_x_min;
    double fr_y_min;
    double fr_x_dif;
    double fr_y_dif;

    FractalParams() = default;

    FractalParams(const window<int>& scr, const window<double>& fract, int iter)
    :   width(scr.width()), height(scr.height()), iter_max(iter),
        scr_width(scr.width()), scr_height(scr.height()),
        fr_x_min(fract.x_min()), fr_y_min(fract.y_min()),
        fr_x_dif(fract.x_max() - fract.x_min()), fr_y_dif(fract.y_max() - fract.y_min())
        {}
};

__constant__ FractalParams d_params;

__device__ __forceinline__ double fmaR(double a, double b, double c) { return fma(a, b, c); }
__device__ __forceinline__ float  fmaR(float a, float b, float c)    { return fmaf(a, b, c); }

// Escape-time iteration count ("dwell") for pixel (x, y).
// P = 2: z^2 + c (Mandelbrot), P = 3: z^3 + c (triple Mandelbrot).
// The coordinate mapping is done in double (same order of operations as the
// CPU version), then the iteration runs in Real.
template <int P, class Real>
__device__ int dwell(int x, int y) {
    const Real c_real = static_cast<Real>(x / d_params.scr_width  * d_params.fr_x_dif + d_params.fr_x_min);
    const Real c_imag = static_cast<Real>(y / d_params.scr_height * d_params.fr_y_dif + d_params.fr_y_min);

    Real z_real = 0, z_imag = 0;
    int iter = 0;
    while (iter < d_params.iter_max && z_real * z_real + z_imag * z_imag < Real(4)) {
        Real re, im;
        if constexpr (P == 2) {
            re = fmaR(z_real, z_real, fmaR(-z_imag, z_imag, c_real));     // zr^2 - zi^2 + cr
            im = fmaR(Real(2) * z_real, z_imag, c_imag);                    // 2 zr zi + ci
        } else {
            const Real zi2 = z_imag * z_imag;
            re = fmaR(z_real, fmaR(z_real, z_real, Real(-3) * zi2), c_real); // zr (zr^2 - 3 zi^2) + cr
            im = fmaR(z_imag, fmaR(Real(3) * z_real, z_real, -zi2), c_imag); // zi (3 zr^2 - zi^2) + ci
        }
        z_real = re;
        z_imag = im;
        iter++;
    }
    return iter;
}

// One thread per pixel, 2D grid of 2D blocks (block shape chosen by the host).
template <int P, class Real>
__global__ void basic_kernel(dwell_t* colors) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= d_params.width || y >= d_params.height) return;
    colors[static_cast<size_t>(y) * d_params.width + x] = static_cast<dwell_t>(dwell<P, Real>(x, y));
}

// ---------------------------------------------------------------------------
// Mariani-Silver: if every pixel on a rectangle's border has the same dwell,
// fill the whole rectangle with it; otherwise subdivide (or, once small,
// compute every pixel). One block per rectangle, one kernel launch per level.
// Real selects double or float iteration.
// ---------------------------------------------------------------------------
struct Rect { int x0, y0, w, h; };

// Tunable parameters (defaults chosen by tools/tune.py; see reports/tuning.md).
struct MsConfig {
    int init_div = 32;   // initial grid: init_div x init_div rectangles
    int subdiv   = 4;    // each split makes subdiv x subdiv children
    int min_size = 32;   // rectangles this small are computed per pixel
    int threads  = 128;  // threads per block (one block per rectangle)
};
constexpr int MS_MAX_LEVEL = 12;   // safety cap on recursion depth

constexpr int MS_UNSET = -2;       // no border dwell seen yet
constexpr int MS_DIFF  = -1;       // border dwells differ

__device__ __forceinline__ int ms_combine(int a, int b) {
    if (a == MS_UNSET) return b;
    if (b == MS_UNSET) return a;
    return (a == b) ? a : MS_DIFF;
}

__device__ __forceinline__ void ms_store(dwell_t* colors, int x, int y, int d) {
    colors[static_cast<size_t>(y) * d_params.width + x] = static_cast<dwell_t>(d);
}

template <int P, class Real>
__global__ void ms_level(dwell_t* colors, const Rect* in, Rect* out, int* n_out, bool last,
                         int subdiv, int min_size) {
    const Rect r = in[blockIdx.x];
    const int t = threadIdx.x;

    // Tiny rectangles have no interior worth sharing: compute directly.
    if (r.w < 3 || r.h < 3) {
        for (int p = t; p < r.w * r.h; p += blockDim.x) {
            const int x = r.x0 + p % r.w, y = r.y0 + p / r.w;
            ms_store(colors, x, y, dwell<P, Real>(x, y));
        }
        return;
    }

    __shared__ int s_common;
    if (t == 0) s_common = MS_UNSET;
    __syncthreads();

    // 1. Border: compute (and store) every border pixel, combine dwells.
    const int perim = 2 * r.w + 2 * (r.h - 2);
    int local = MS_UNSET;
    for (int p = t; p < perim; p += blockDim.x) {
        int x, y;
        if (p < r.w)          { x = r.x0 + p;            y = r.y0; }
        else if (p < 2 * r.w) { x = r.x0 + p - r.w;      y = r.y0 + r.h - 1; }
        else {
            const int q = p - 2 * r.w;
            if (q < r.h - 2)  { x = r.x0;                y = r.y0 + 1 + q; }
            else              { x = r.x0 + r.w - 1;      y = r.y0 + 1 + q - (r.h - 2); }
        }
        const int d = dwell<P, Real>(x, y);
        ms_store(colors, x, y, d);
        local = ms_combine(local, d);
    }
    // Block-wide combine: s_common only moves UNSET -> value -> DIFF.
    if (local != MS_UNSET) {
        const int old = atomicCAS(&s_common, MS_UNSET, local);
        if (old != MS_UNSET && old != local) atomicExch(&s_common, MS_DIFF);
    }
    __syncthreads();
    const int common = s_common;

    const int iw = r.w - 2, ih = r.h - 2;   // interior size
    if (common >= 0) {
        // 2a. Uniform border: fill the interior.
        for (int p = t; p < iw * ih; p += blockDim.x)
            ms_store(colors, r.x0 + 1 + p % iw, r.y0 + 1 + p / iw, common);
    } else if (last || r.w <= min_size || r.h <= min_size) {
        // 2b. Small enough: compute every interior pixel.
        for (int p = t; p < iw * ih; p += blockDim.x) {
            const int x = r.x0 + 1 + p % iw, y = r.y0 + 1 + p / iw;
            ms_store(colors, x, y, dwell<P, Real>(x, y));
        }
    } else if (t == 0) {
        // 2c. Subdivide into subdiv x subdiv children for the next level.
        const int base = atomicAdd(n_out, subdiv * subdiv);
        for (int j = 0; j < subdiv; j++) {
            for (int i = 0; i < subdiv; i++) {
                const int x0 = r.x0 + i * r.w / subdiv, x1 = r.x0 + (i + 1) * r.w / subdiv;
                const int y0 = r.y0 + j * r.h / subdiv, y1 = r.y0 + (j + 1) * r.h / subdiv;
                out[base + j * subdiv + i] = Rect{x0, y0, x1 - x0, y1 - y0};
            }
        }
    }
}

#endif
