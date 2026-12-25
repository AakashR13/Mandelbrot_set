#include <iostream>
#include <complex>
#include <vector>
#include <chrono>
#include <fstream>
#include <string>
#include <omp.h>

#include "window.h"
#include "save_image.h"
#include "params.h"
#include "cli.h"

// CPU reference implementation. Usage: mandelbrot_nonacc [--size N] [--out DIR] [--no-save] [--save-counts]
// Thread count comes from OMP_NUM_THREADS;
// the run is labelled cpu-<threads>t in reports/timings.csv.

using Complex = std::complex<double>;

// Convert a pixel coordinate to the complex domain
static Complex scale(const window<int> &scr, const window<double> &fr, double x, double y) {
	return Complex(x / (double)scr.width() * fr.width() + fr.x_min(),
	               y / (double)scr.height() * fr.height() + fr.y_min());
}

// Number of iterations before the point escapes (|z| >= 2), capped at kDefaultIter
template <class F>
static int escape(Complex c, F func) {
	Complex z(0);
	int iter = 0;
	while (std::norm(z) < 4.0 && iter < kDefaultIter) {
		z = func(z, c);
		iter++;
	}
	return iter;
}

template <class F>
static void get_number_iterations(const window<int> &scr, const window<double> &fract,
                                  std::vector<int> &colors, F func) {
	const int width = scr.width();
	#pragma omp parallel for schedule(dynamic)
	for (int i = scr.y_min(); i < scr.y_max(); ++i) {
		for (int j = scr.x_min(); j < scr.x_max(); ++j) {
			Complex c = scale(scr, fract, j, i);
			colors[(size_t)(i - scr.y_min()) * width + (j - scr.x_min())] = escape(c, func);
		}
	}
}

template <class F>
static void fractal(window<int> &scr, window<double> &fract, F func, const Options &opt, const std::string &name) {
	const std::string variant = "cpu-" + std::to_string(omp_get_max_threads()) + "t";
	std::vector<int> colors(scr.size());

	auto start = std::chrono::steady_clock::now();
	get_number_iterations(scr, fract, colors, func);
	auto end = std::chrono::steady_clock::now();
	double ms = std::chrono::duration<double, std::milli>(end - start).count();

	std::cout << variant << " " << name << ": " << ms << " ms" << std::endl;

	if (opt.save_image)
		plot(scr, colors, kDefaultIter, opt.res(name + "_" + variant + ".png").c_str(), true);
	if (opt.save_counts) {
		const std::vector<uint16_t> counts(colors.begin(), colors.end());
		save_counts(scr, counts.data(), opt.counts(name + "_" + variant + ".png").c_str());
	}

	std::ofstream out(opt.report("timings.csv"), std::ios::app);
	if (!out) {
		std::cerr << "Unable to open reports/timings.csv" << std::endl;
		return;
	}
	out << variant << "," << name << "," << scr.width() << "," << ms << "," << ms << ",0\n";
}

int main(int argc, char** argv) {
	const Options opt = parse_options(argc, argv, "Usage: mandelbrot_nonacc [--size N] [--out DIR] [--no-save] [--save-counts]");
	window<int> scr(0, opt.size, 0, opt.size);

	window<double> fract(-2.2, 1.2, -1.7, 1.7);
	fractal(scr, fract, [](Complex z, Complex c) { return z * z + c; }, opt, "mandelbrot");

	window<double> fract3(-1.5, 1.5, -1.5, 1.5);
	fractal(scr, fract3, [](Complex z, Complex c) { return z * z * z + c; }, opt, "triple_mandelbrot");

	return 0;
}
