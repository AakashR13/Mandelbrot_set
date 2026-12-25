#include <tuple>
#include <iostream>

#include <cstdio>
#include <vector>
#include <png.h>
#include "window.h"
#include "save_image.h"

std::tuple<int, int, int> get_rgb_piecewise_linear(int n, int iter_max) {
	int N = 256; // colors per element
	int N3 = N * N * N;
	// map n on the 0..1 interval (real numbers)
	double t = (double)n/(double)iter_max;
	// expand n on the 0 .. 256^3 interval (integers)
	n = (int)(t * (double) N3);

	int b = n/(N * N);
	int nn = n - b * N * N;
	int r = nn/N;
	int g = nn - r * N;
	return std::tuple<int, int, int>(r, g, b);
}

std::tuple<int, int, int> get_rgb_smooth(int n, int iter_max) {
	// map n on the 0..1 interval
	double t = (double)n/(double)iter_max;

	// Use smooth polynomials for r, g, b
	int r = (int)(9*(1-t)*t*t*t*255);
	int g = (int)(15*(1-t)*(1-t)*t*t*255);
	int b =  (int)(8.5*(1-t)*(1-t)*(1-t)*t*255);	
	return std::tuple<int, int, int>(r, g, b);
}


template <class T>
static void plot_impl(window<int> &scr, const T *colors, int iter_max, const char *fname, bool smooth_color) {
    const int width = scr.width(), height = scr.height();

    FILE *fp = std::fopen(fname, "wb");
    if (!fp) {
        std::cerr << "Failed to open " << fname << " for writing." << std::endl;
        return;
    }
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    if (!png || !info || setjmp(png_jmpbuf(png))) {
        std::cerr << "Failed to save image to " << fname << "." << std::endl;
        png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        return;
    }

    png_init_io(png, fp);
    png_set_compression_level(png, 1);   // fast: images are large and not timed
    png_set_IHDR(png, info, width, height, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    // Row 0 of `colors` is the bottom of the image (imaginary axis points up),
    // so write rows from last to first.
    std::vector<png_byte> row(3 * width);
    for (int i = height - 1; i >= 0; --i) {
        for (int j = 0; j < width; ++j) {
            const int n = colors[(size_t)i * width + j];
            const std::tuple<int, int, int> rgb = smooth_color ? get_rgb_smooth(n, iter_max)
                                                               : get_rgb_piecewise_linear(n, iter_max);
            row[3 * j]     = (png_byte)std::get<0>(rgb);
            row[3 * j + 1] = (png_byte)std::get<1>(rgb);
            row[3 * j + 2] = (png_byte)std::get<2>(rgb);
        }
        png_write_row(png, row.data());
    }

    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    std::fclose(fp);
}

void plot(window<int> &scr, std::vector<int> &colors, int iter_max, const char *fname, bool smooth_color) {
    plot_impl(scr, colors.data(), iter_max, fname, smooth_color);
}

void plot(window<int> &scr, const uint16_t *colors, int iter_max, const char *fname, bool smooth_color) {
    plot_impl(scr, colors, iter_max, fname, smooth_color);
}

void save_counts(window<int> &scr, const uint16_t *counts, const char *fname) {
    const int width = scr.width(), height = scr.height();
    FILE *fp = std::fopen(fname, "wb");
    if (!fp) {
        std::cerr << "Failed to open " << fname << " for writing." << std::endl;
        return;
    }
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    if (!png || !info || setjmp(png_jmpbuf(png))) {
        std::cerr << "Failed to save counts to " << fname << "." << std::endl;
        png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        return;
    }
    png_init_io(png, fp);
    png_set_compression_level(png, 1);
    png_set_IHDR(png, info, width, height, 16, PNG_COLOR_TYPE_GRAY, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    png_set_swap(png);   // PNG stores 16-bit samples big-endian; ours are little-endian
    for (int i = height - 1; i >= 0; --i)
        png_write_row(png, reinterpret_cast<png_const_bytep>(counts + (size_t)i * width));
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    std::fclose(fp);
}

void save_rgba(const uint8_t *rgba, int width, int height, const char *fname) {
    FILE *fp = std::fopen(fname, "wb");
    if (!fp) {
        std::cerr << "Failed to open " << fname << " for writing." << std::endl;
        return;
    }
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    if (!png || !info || setjmp(png_jmpbuf(png))) {
        std::cerr << "Failed to save image to " << fname << "." << std::endl;
        png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        return;
    }
    png_init_io(png, fp);
    png_set_compression_level(png, 6);
    png_set_IHDR(png, info, width, height, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    png_set_filler(png, 0, PNG_FILLER_AFTER);   // input rows are RGBA; drop the alpha byte
    for (int i = 0; i < height; ++i)
        png_write_row(png, rgba + (size_t)i * width * 4);
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    std::fclose(fp);
}
