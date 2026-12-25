#ifndef RENDER_CUH
#define RENDER_CUH

// Smooth-coloured rendering on the GPU, shared by the render mode, the zoom
// animation and the real-time explorer. Writes RGBA pixels, top row first.

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

// What to draw: a view of the complex plane centred on (cx, cy), `scale`
// units wide, at width x height pixels.
struct View {
    double cx = -0.5, cy = 0.0;
    double scale = 3.4;
    int width = 1280, height = 720;
    int iter_max = 500;
    int power = 2;              // 2: z^2 + c, 3: z^3 + c

    __host__ __device__ double pixel() const { return scale / width; }
};

// Float runs out of precision once neighbouring pixels are closer than a few
// float steps apart; past that point use double.
inline bool float_is_enough(const View& v) {
    const double mag = std::fmax(std::fmax(std::fabs(v.cx), std::fabs(v.cy)), 0.5);
    return v.pixel() > 1e-6 * mag;
}

__device__ __forceinline__ double fmaR2(double a, double b, double c) { return fma(a, b, c); }
__device__ __forceinline__ float  fmaR2(float a, float b, float c)    { return fmaf(a, b, c); }

// Fractional escape count: n + 1 - log_P(log|z|), escape radius 256.
// Returns -1 for points that never escape (inside the set).
template <int P, class Real>
__device__ float smooth_dwell(Real c_real, Real c_imag, int iter_max) {
    const Real bailout = Real(256 * 256);
    Real zr = 0, zi = 0, r2 = 0;
    int iter = 0;
    while (iter < iter_max) {
        Real re, im;
        if constexpr (P == 2) {
            re = fmaR2(zr, zr, fmaR2(-zi, zi, c_real));
            im = fmaR2(Real(2) * zr, zi, c_imag);
        } else {
            const Real zi2 = zi * zi;
            re = fmaR2(zr, fmaR2(zr, zr, Real(-3) * zi2), c_real);
            im = fmaR2(zi, fmaR2(Real(3) * zr, zr, -zi2), c_imag);
        }
        zr = re;
        zi = im;
        iter++;
        r2 = zr * zr + zi * zi;
        if (r2 >= bailout) break;
    }
    if (iter >= iter_max && r2 < bailout) return -1.0f;
    const float log_zn = 0.5f * logf(static_cast<float>(r2));        // log|z|
    return iter + 1.0f - logf(log_zn) / logf(static_cast<float>(P));
}

// Cyclic gradient (deep blue -> sky -> white -> orange -> near black).
__device__ __forceinline__ uchar4 palette(float nu) {
    const int N = 5;
    const float stops[N][3] = {{0, 7, 100}, {32, 107, 203}, {237, 255, 255}, {255, 170, 0}, {0, 2, 0}};
    // sqrt spreads low counts and compresses high ones, so bands stay similar
    // in width as the iteration limit grows during a zoom.
    // Offset so points far from the set (nu near 1) start at deep blue.
    float t = (sqrtf(fmaxf(nu, 0.0f)) - 1.0f) * 0.25f;
    t = (t - floorf(t)) * N;
    const int i = static_cast<int>(t) % N, j = (i + 1) % N;
    const float f = t - floorf(t);
    return make_uchar4(static_cast<unsigned char>(stops[i][0] + f * (stops[j][0] - stops[i][0])),
                       static_cast<unsigned char>(stops[i][1] + f * (stops[j][1] - stops[i][1])),
                       static_cast<unsigned char>(stops[i][2] + f * (stops[j][2] - stops[i][2])), 255);
}

template <int P, class Real>
__global__ void render_kernel(uchar4* out, View v) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= v.width || y >= v.height) return;
    const double px = v.pixel();
    // Row 0 is the top of the image, so the imaginary part decreases with y.
    const Real cr = static_cast<Real>(v.cx + (x - 0.5 * v.width + 0.5) * px);
    const Real ci = static_cast<Real>(v.cy - (y - 0.5 * v.height + 0.5) * px);
    const float nu = smooth_dwell<P, Real>(cr, ci, v.iter_max);
    out[static_cast<size_t>(y) * v.width + x] = nu < 0 ? make_uchar4(0, 0, 0, 255) : palette(nu);
}

enum class Precision { Auto, Float, Double };

// Launch the renderer. Returns true if it used float.
inline bool render(uchar4* d_out, const View& v, Precision prec = Precision::Auto, cudaStream_t stream = 0) {
    const bool use_float = prec == Precision::Float || (prec == Precision::Auto && float_is_enough(v));
    const dim3 block(32, 8);
    const dim3 grid((v.width + block.x - 1) / block.x, (v.height + block.y - 1) / block.y);
    if (v.power == 3) {
        if (use_float) render_kernel<3, float><<<grid, block, 0, stream>>>(d_out, v);
        else           render_kernel<3, double><<<grid, block, 0, stream>>>(d_out, v);
    } else {
        if (use_float) render_kernel<2, float><<<grid, block, 0, stream>>>(d_out, v);
        else           render_kernel<2, double><<<grid, block, 0, stream>>>(d_out, v);
    }
    return use_float;
}

#endif
