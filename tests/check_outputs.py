"""End-to-end output checks: render every variant at small sizes and compare
iteration counts. Exit code 1 if any check fails.

Usage: python tests/check_outputs.py [--cpu-only]
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import similarity  # noqa: E402

SIZES = [512, 1000]          # 1000 is not a multiple of the block or tile sizes
GPU_MODES = ["basic", "silver", "float", "silver-float"]
N_THREADS = os.cpu_count()
CPU_N = f"cpu-{N_THREADS}t"

failures = []


def check(ok, message):
    print(("PASS  " if ok else "FAIL  ") + message)
    if not ok:
        failures.append(message)


def run(cmd, env=None):
    result = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})},
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        sys.exit(f"Command failed ({result.returncode}): {' '.join(cmd)}")


def counts(out, fractal, variant):
    return similarity.load_counts(os.path.join(out, "res", "counts", f"{fractal}_{variant}.png"))


def diff_pct(out, fractal, a, b):
    return similarity.compare(counts(out, fractal, a), counts(out, fractal, b))["pct"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true", help="skip the GPU variants (no GPU needed)")
    args = parser.parse_args()

    for size in SIZES:
        out = os.path.join(ROOT, "build", "test", str(size))
        flags = ["--size", str(size), "--out", out, "--save-counts", "--no-save"]
        run(["./bin/mandelbrot_nonacc"] + flags, {"OMP_NUM_THREADS": "1"})
        run(["./bin/mandelbrot_nonacc"] + flags, {"OMP_NUM_THREADS": str(N_THREADS)})
        variants = ["cpu-1t", CPU_N]
        if not args.cpu_only:
            for mode in GPU_MODES:
                run(["./bin/mandelbrot_acc", mode] + flags)
            variants += [f"gpu-{m}" for m in GPU_MODES]

        print(f"\n--- {size} x {size} ---")
        for fractal in similarity.FRACTALS:
            for v in variants:
                shape = counts(out, fractal, v).shape
                check(shape == (size, size), f"{fractal} {v}: image is {shape[1]}x{shape[0]}")
            if N_THREADS > 1:
                p = diff_pct(out, fractal, "cpu-1t", CPU_N)
                check(p == 0, f"{fractal} {CPU_N} identical to cpu-1t ({p:.4f}% differ)")
            if args.cpu_only:
                continue
            for a, b, limit in [("cpu-1t", "gpu-basic", 0.01),
                                ("gpu-basic", "gpu-silver", 0.01),
                                ("cpu-1t", "gpu-float", 1.0),
                                ("gpu-float", "gpu-silver-float", 0.01)]:
                p = diff_pct(out, fractal, a, b)
                check(p <= limit, f"{fractal} {b} vs {a}: {p:.4f}% differ (limit {limit}%)")

    print(f"\n{len(failures)} check(s) failed" if failures else "\nAll checks passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
