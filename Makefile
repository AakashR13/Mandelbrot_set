CXX = g++
CXXFLAGS = -std=c++17 -O3 -fopenmp -fcx-limited-range
NVCC = nvcc
NVCC_ARCH ?= -arch=native
NVCCFLAGS = $(NVCC_ARCH) -std=c++17 -O3
LDFLAGS = -lpng
OUTPUT_DIR = bin
SRC_DIR = src
RES_DIR = res
REP_DIR = reports
VENV = .venv
PY = $(VENV)/bin/python
NCU = $(shell which ncu)
GPU_MODES = basic silver float silver-float

CPU_SRC = $(SRC_DIR)/mandel.cpp $(SRC_DIR)/save_image.cpp
GPU_SRC = $(SRC_DIR)/mandel.cu $(SRC_DIR)/save_image.cpp

all: prepare build build-gpu run check

prepare:
	@mkdir -p $(OUTPUT_DIR) $(RES_DIR) $(REP_DIR)

venv:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install --quiet numpy pillow

build: prepare
	@echo "Building CPU version..."
	$(CXX) $(CXXFLAGS) $(CPU_SRC) $(LDFLAGS) -o $(OUTPUT_DIR)/mandelbrot_nonacc

build-gpu: prepare
	@echo "Building GPU version..."
	$(NVCC) $(NVCCFLAGS) $(GPU_SRC) $(LDFLAGS) -o $(OUTPUT_DIR)/mandelbrot_acc

run: run-cpu run-gpu

run-cpu:
	OMP_NUM_THREADS=1 $(OUTPUT_DIR)/mandelbrot_nonacc --save-counts
	$(OUTPUT_DIR)/mandelbrot_nonacc --save-counts

run-gpu:
	@for m in $(GPU_MODES); do $(OUTPUT_DIR)/mandelbrot_acc $$m --save-counts || exit 1; done

# End-to-end output checks at small sizes (test-cpu needs no GPU)
test: build build-gpu
	$(PY) tests/check_outputs.py

test-cpu: build
	$(PY) tests/check_outputs.py --cpu-only

check:
	$(PY) similarity.py

# Quick benchmark for testing changes; full benchmark for final numbers
bench-quick:
	$(PY) find_speedup.py --size 2048 --trials 3

bench:
	$(PY) find_speedup.py --size 8192 --trials 10

profiler:
	-nsys profile -o $(REP_DIR)/nsys_profile.nsys-rep --force-overwrite true $(OUTPUT_DIR)/mandelbrot_acc basic
	nsys-ui $(REP_DIR)/nsys_profile.nsys-rep
	sudo $(NCU) -o $(REP_DIR)/ncu-rep.ncu-rep -f --set full $(OUTPUT_DIR)/mandelbrot_acc basic
	ncu-ui $(REP_DIR)/ncu-rep.ncu-rep

clean:
	rm -rf $(OUTPUT_DIR) $(RES_DIR) build

clean-reports:
	rm -rf $(REP_DIR)

.PHONY: all prepare venv build build-gpu run run-cpu run-gpu test test-cpu check bench-quick bench profiler clean clean-reports
