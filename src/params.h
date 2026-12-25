#ifndef PARAMS_H
#define PARAMS_H

// Image size; override at compile time with -DWIN_SIZE=<n> (make SIZE=<n>)
#ifndef WIN_SIZE
#define WIN_SIZE 8192
#endif

constexpr int win_width = WIN_SIZE;
constexpr int win_height = WIN_SIZE;
constexpr int iter_max = 500;

#endif
