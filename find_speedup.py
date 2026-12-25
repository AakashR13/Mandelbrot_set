"""Benchmark every path at one image size and write reports/speedup_report.md.

Steps: build; one discarded warm-up round; N timed rounds (variants
interleaved, no image saving); one verification run that saves colour
images and raw counts; pixel-by-pixel count comparison. GPU clock and
temperature are sampled throughout.

Usage: python find_speedup.py [--size 8192] [--trials 10]
"""
import argparse
import csv
import datetime
import os
import statistics
import subprocess
import sys
import threading

import similarity

TIMINGS = "./reports/timings.csv"
REPORT = "./reports/speedup_report.md"
FRACTALS = ["mandelbrot", "triple_mandelbrot"]
N_THREADS = os.cpu_count()

# (label, command, extra environment, description)
VARIANTS = [
    ("cpu-1t", ["./bin/mandelbrot_nonacc"], {"OMP_NUM_THREADS": "1"}, "CPU, 1 thread"),
    (f"cpu-{N_THREADS}t", ["./bin/mandelbrot_nonacc"], {"OMP_NUM_THREADS": str(N_THREADS)},
     "CPU, OpenMP, all threads"),
    ("gpu-basic", ["./bin/mandelbrot_acc", "basic"], {}, "GPU, one thread per pixel (double)"),
    ("gpu-silver", ["./bin/mandelbrot_acc", "silver"], {}, "GPU, Mariani-Silver (double)"),
    ("gpu-float", ["./bin/mandelbrot_acc", "float"], {}, "GPU, one thread per pixel (float)"),
    ("gpu-silver-float", ["./bin/mandelbrot_acc", "silver-float"], {}, "GPU, Mariani-Silver (float)"),
]


def run(cmd, env=None, quiet=False):
    result = subprocess.run(cmd, env={**os.environ, **(env or {})},
                            stdout=subprocess.DEVNULL if quiet else None)
    if result.returncode != 0:
        sys.exit(f"Command failed ({result.returncode}): {' '.join(cmd)}")


def run_round(size, flags):
    for _label, cmd, env, _desc in VARIANTS:
        run(cmd + ["--size", str(size)] + flags, env, quiet=True)


class GpuSampler:
    """Polls nvidia-smi in the background: temperature always, SM clock while the GPU is busy."""

    def __init__(self, interval_ms=100):
        self.busy_clocks = []
        self.temps = []
        self.proc = None
        self.interval_ms = interval_ms

    def __enter__(self):
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,temperature.gpu",
                 "--format=csv,noheader,nounits", f"-lms={self.interval_ms}"],
                stdout=subprocess.PIPE, text=True)
        except OSError:
            return self
        threading.Thread(target=self._read, daemon=True).start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            try:
                util, clock, temp = (float(x) for x in line.split(","))
            except ValueError:
                continue
            self.temps.append(temp)
            if util >= 10:
                self.busy_clocks.append(clock)

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            self.proc.wait()

    def summary(self):
        if not self.temps:
            return "clock and temperature not available"
        temp = f"temperature {min(self.temps):.0f}–{max(self.temps):.0f} °C"
        if not self.busy_clocks:
            return temp + "; GPU runs too short to sample the clock"
        c = self.busy_clocks
        return f"SM clock {min(c):.0f}–{max(c):.0f} MHz while busy (median {statistics.median(c):.0f}), " + temp


def gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        return out.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return "unknown GPU"


def read_timings():
    """{(variant, fractal): {"total": [...], "compute": [...], "copy": [...]}}"""
    data = {}
    with open(TIMINGS) as f:
        for variant, fractal, _size, total, compute, copy in csv.reader(f):
            d = data.setdefault((variant, fractal), {"total": [], "compute": [], "copy": []})
            d["total"].append(float(total))
            d["compute"].append(float(compute))
            d["copy"].append(float(copy))
    return data


def quartiles(values):
    if len(values) < 2:
        return values[0], values[0]
    q = statistics.quantiles(values, n=4, method="inclusive")
    return q[0], q[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=8192, help="image width and height in pixels")
    parser.add_argument("--trials", type=int, default=10, help="timed runs per variant")
    args = parser.parse_args()

    run(["make", "build", "build-gpu"])
    os.makedirs("./reports", exist_ok=True)

    with GpuSampler() as sampler:
        print("Warm-up round (discarded)...", flush=True)
        if os.path.exists(TIMINGS):
            os.remove(TIMINGS)
        run_round(args.size, ["--no-save"])
        os.remove(TIMINGS)

        for trial in range(1, args.trials + 1):
            print(f"Trial {trial}/{args.trials}...", flush=True)
            run_round(args.size, ["--no-save"])
        times = read_timings()

    print("Verification run (saves images and counts)...", flush=True)
    run_round(args.size, ["--save-counts"])
    # Keep only the timed trials in timings.csv
    with open(TIMINGS, "w", newline="") as f:
        w = csv.writer(f)
        for (variant, fractal), d in times.items():
            for row in zip(d["total"], d["compute"], d["copy"]):
                w.writerow([variant, fractal, args.size, *row])

    print("Comparing counts...", flush=True)
    diffs = similarity.main(".")

    ref_n = f"cpu-{N_THREADS}t"
    lines = [
        "# Speedup report",
        "",
        f"- Image: {args.size} x {args.size}; {args.trials} timed trials per variant after one discarded "
        "warm-up round, variants interleaved within each trial.",
        f"- GPU: {gpu_name()}; {sampler.summary()}.",
        f"- CPU threads: {N_THREADS}. Date: {datetime.date.today().isoformat()}.",
        "- Time = wall clock for device allocation, compute and the copy of 16-bit counts to a pinned host "
        "buffer. Compute and copy are measured with CUDA events. Allocating the host buffer and saving "
        "images are excluded.",
        "- Speedups use medians. \"% px differ\" and \"max Δ iter\" compare iteration counts with cpu-1t, "
        "pixel by pixel.",
        "",
    ]
    for fractal in FRACTALS:
        base1 = statistics.median(times[("cpu-1t", fractal)]["total"])
        baseN = statistics.median(times[(ref_n, fractal)]["total"])
        lines += [
            f"## {fractal}",
            "",
            f"| Variant | Description | Median ms (IQR) | Mean ms | Compute / copy ms | vs cpu-1t "
            f"| vs {ref_n} | % px differ | max Δ iter |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for label, _cmd, _env, desc in VARIANTS:
            d = times[(label, fractal)]
            med = statistics.median(d["total"])
            q1, q3 = quartiles(d["total"])
            split = ("–" if label.startswith("cpu")
                     else f"{statistics.median(d['compute']):.1f} / {statistics.median(d['copy']):.1f}")
            if label == "cpu-1t":
                pct, mx = "ref", "ref"
            else:
                r = diffs.get((fractal, label))
                pct, mx = (f"{r['pct']:.4f}", str(r["max"])) if r else ("n/a", "n/a")
            lines.append(f"| {label} | {desc} | {med:.2f} ({q1:.2f}–{q3:.2f}) | {statistics.mean(d['total']):.2f} "
                         f"| {split} | {base1 / med:.1f}x | {baseN / med:.1f}x | {pct} | {mx} |")
        lines.append("")

    text = "\n".join(lines)
    print("\n" + text)
    with open(REPORT, "w") as f:
        f.write(text + "\n")
    print(f"Report saved to {REPORT}")


if __name__ == "__main__":
    main()
