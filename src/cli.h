#ifndef CLI_H
#define CLI_H

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

#include "params.h"

// Command-line options shared by the CPU and GPU benchmark programs.
struct Options {
    std::string mode;            // GPU mode (positional); unused by the CPU program
    int size = kDefaultSize;     // --size N: image is N x N pixels
    std::string out = ".";       // --out DIR: write DIR/res and DIR/reports
    bool save_image = true;      // --no-save: skip the colour PNG (for timing runs)
    bool save_counts = false;    // --save-counts: write raw counts as 16-bit PNG to res/counts/

    std::string res(const std::string& file) const { return out + "/res/" + file; }
    std::string counts(const std::string& file) const { return out + "/res/counts/" + file; }
    std::string report(const std::string& file) const { return out + "/reports/" + file; }
};

inline Options parse_options(int argc, char** argv, const char* usage) {
    Options o;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << a << "\n" << usage << std::endl; std::exit(1); }
            return argv[++i];
        };
        if (a == "--size")      o.size = std::atoi(value().c_str());
        else if (a == "--out")  o.out = value();
        else if (a == "--no-save") o.save_image = false;
        else if (a == "--save-counts") o.save_counts = true;
        else if (a == "-h" || a == "--help") { std::cout << usage << std::endl; std::exit(0); }
        else if (!a.empty() && a[0] != '-' && o.mode.empty()) o.mode = a;
        else { std::cerr << "Unknown option " << a << "\n" << usage << std::endl; std::exit(1); }
    }
    if (o.size < 16) { std::cerr << "--size must be at least 16" << std::endl; std::exit(1); }
    std::filesystem::create_directories(o.out + "/res/counts");
    std::filesystem::create_directories(o.out + "/reports");
    return o;
}

#endif
