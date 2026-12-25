# Image size (pixels per side); e.g. `make SIZE=2048 build build-gpu`
SIZE ?= 8192

CXX = g++
CXXFLAGS = -std=c++11 -O3 -fopenmp -fcx-limited-range -DWIN_SIZE=$(SIZE)
NVCC = nvcc
NVCCFLAGS = -arch=native -std=c++17 -O3 -DWIN_SIZE=$(SIZE)
LDFLAGS = -lpng
OUTPUT_DIR = bin
SRC_DIR = src
RES_DIR = res
REP_DIR = reports
VENV = .venv
PY = $(VENV)/bin/python
NCU = $(shell which ncu)
GPU_MODES = basic streams silver float silver-float

CPU_SRC = $(SRC_DIR)/mandel.cpp $(SRC_DIR)/save_image.cpp $(SRC_DIR)/utils.cpp
GPU_SRC = $(SRC_DIR)/mandel.cu $(SRC_DIR)/save_image.cpp

all: prepare build build-gpu run check

prepare:
	@mkdir -p $(OUTPUT_DIR) $(RES_DIR) $(REP_DIR)

venv:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install --quiet numpy pillow

build: prepare
	@echo "Building CPU version (SIZE=$(SIZE))..."
	$(CXX) $(CXXFLAGS) $(CPU_SRC) $(LDFLAGS) -o $(OUTPUT_DIR)/mandelbrot_nonacc

build-gpu: prepare
	@echo "Building GPU version (SIZE=$(SIZE))..."
	$(NVCC) $(NVCCFLAGS) $(GPU_SRC) $(LDFLAGS) -o $(OUTPUT_DIR)/mandelbrot_acc

run: run-cpu run-gpu

run-cpu:
	OMP_NUM_THREADS=1 $(OUTPUT_DIR)/mandelbrot_nonacc
	$(OUTPUT_DIR)/mandelbrot_nonacc

run-gpu:
	@for m in $(GPU_MODES); do $(OUTPUT_DIR)/mandelbrot_acc $$m || exit 1; done

check:
	$(PY) similarity.py

# Quick benchmark for testing changes; full benchmark for final numbers
bench-quick:
	$(PY) find_speedup.py --size 2048 --trials 3

bench:
	$(PY) find_speedup.py --size 8192 --trials 10

profiler:
	-nsys profile -o $(REP_DIR)/nsys_profile.nsys-rep --force-overwrite true $(OUTPUT_DIR)/mandelbrot_acc streams
	nsys-ui $(REP_DIR)/nsys_profile.nsys-rep
	sudo $(NCU) -o $(REP_DIR)/ncu-rep.ncu-rep -f --set full $(OUTPUT_DIR)/mandelbrot_acc basic
	ncu-ui $(REP_DIR)/ncu-rep.ncu-rep

clean:
	rm -rf $(OUTPUT_DIR) $(RES_DIR)

clean-reports:
	rm -rf $(REP_DIR)

.PHONY: all prepare venv build build-gpu run run-cpu run-gpu check bench-quick bench profiler clean clean-reports
