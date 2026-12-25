"""Build every path at one image size, time it over several trials, check its
output against the CPU reference, and write reports/speedup_report.md.

Usage: python find_speedup.py [--size 8192] [--trials 10]
"""
import argparse
import csv
import datetime
import os
import statistics
import subprocess
import sys

import similarity

TIMINGS = "./reports/timings.csv"
REPORT = "./reports/speedup_report.md"
FRACTALS = ["mandelbrot", "triple_mandelbrot"]

# (variant label, command, extra environment)
VARIANTS = [
    ("cpu-1t", ["./bin/mandelbrot_nonacc"], {"OMP_NUM_THREADS": "1"}),
    ("cpu-{n}t", ["./bin/mandelbrot_nonacc"], {}),
    ("gpu-basic", ["./bin/mandelbrot_acc", "basic"], {}),
    ("gpu-streams", ["./bin/mandelbrot_acc", "streams"], {}),
    ("gpu-silver", ["./bin/mandelbrot_acc", "silver"], {}),
    ("gpu-float", ["./bin/mandelbrot_acc", "float"], {}),
    ("gpu-silver-float", ["./bin/mandelbrot_acc", "silver-float"], {}),
]

DESCRIPTIONS = {
    "cpu-1t": "CPU, 1 thread",
    "cpu-{n}t": "CPU, OpenMP, all threads",
    "gpu-basic": "GPU, one thread per pixel (double)",
    "gpu-streams": "GPU, basic kernel over 8 streams, copies overlapped",
    "gpu-silver": "GPU, Mariani-Silver subdivision (double)",
    "gpu-float": "GPU, basic kernel in single precision",
    "gpu-silver-float": "GPU, Mariani-Silver in single precision",
}


def run(cmd, env=None):
    result = subprocess.run(cmd, env={**os.environ, **(env or {})})
    if result.returncode != 0:
        sys.exit(f"Command failed ({result.returncode}): {' '.join(cmd)}")


def gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        return out.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return "unknown GPU"


def read_timings():
    times = {}
    with open(TIMINGS) as f:
        for variant, fractal, _size, ms in csv.reader(f):
            times.setdefault((variant, fractal), []).append(float(ms))
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=8192, help="image width and height in pixels")
    parser.add_argument("--trials", type=int, default=10, help="runs per variant")
    args = parser.parse_args()

    run(["make", f"SIZE={args.size}", "build", "build-gpu"])
    os.makedirs("./res", exist_ok=True)
    os.makedirs("./reports", exist_ok=True)
    if os.path.exists(TIMINGS):
        os.remove(TIMINGS)

    n_threads = os.cpu_count()
    labels = [v[0].format(n=n_threads) for v in VARIANTS]
    for trial in range(1, args.trials + 1):
        print(f"\n--- Trial {trial}/{args.trials} ---", flush=True)
        for _label, cmd, env in VARIANTS:
            run(cmd, env)

    print("\n--- Checking images ---", flush=True)
    diffs = similarity.main()

    times = read_timings()
    lines = [
        "# Speedup report",
        "",
        f"- Image: {args.size} x {args.size}, {args.trials} trials per variant",
        f"- GPU: {gpu_name()}; CPU threads: {n_threads}",
        f"- Date: {datetime.date.today().isoformat()}",
        "- GPU times include device allocation and the copy of 16-bit counts back to a pinned host buffer; allocating that buffer and saving the image are excluded.",
        "- \"% px differ\" compares each image with the cpu-1t image, pixel by pixel.",
        "",
    ]
    for fractal in FRACTALS:
        base1 = statistics.mean(times[("cpu-1t", fractal)])
        baseN = statistics.mean(times[(f"cpu-{n_threads}t", fractal)])
        lines += [
            f"## {fractal}",
            "",
            "| Variant | Description | Time (ms) | vs cpu-1t | vs cpu-%dt | %% px differ |" % n_threads,
            "|---|---|---:|---:|---:|---:|",
        ]
        for (raw, _cmd, _env), label in zip(VARIANTS, labels):
            t = times[(label, fractal)]
            mean = statistics.mean(t)
            sd = statistics.stdev(t) if len(t) > 1 else 0.0
            diff = "ref" if label == "cpu-1t" else f"{diffs.get((fractal, label), float('nan')):.4f}"
            lines.append(f"| {label} | {DESCRIPTIONS[raw]} | {mean:.2f} ± {sd:.2f} "
                         f"| {base1 / mean:.1f}x | {baseN / mean:.1f}x | {diff} |")
        lines.append("")

    text = "\n".join(lines)
    print("\n" + text)
    with open(REPORT, "w") as f:
        f.write(text + "\n")
    print(f"Report saved to {REPORT}")


if __name__ == "__main__":
    main()
