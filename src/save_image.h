#include <cstdint>
#include <vector>

#ifndef SAVE_IMAGE__H
#define SAVE_IMAGE__H

#include "window.h"

void plot(window<int> &scr, std::vector<int> &colors, int iter_max, const char *fname, bool smooth_color);
void plot(window<int> &scr, const uint16_t *colors, int iter_max, const char *fname, bool smooth_color);

// Raw iteration counts as a lossless 16-bit greyscale PNG (same orientation as plot).
void save_counts(window<int> &scr, const uint16_t *counts, const char *fname);

#endif
