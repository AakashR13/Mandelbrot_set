"""GPU tuning sweeps. Times each configuration (GPU only, runs interleaved),
checks its counts against the per-pixel reference, and writes
reports/tuning_<group>.md.

Usage: python tools/tune.py <basic|silver|fastmath> [--runs 5] [--size 8192]
  basic    - block shape of the per-pixel kernel (--block XxY)
  silver   - Mariani-Silver initial grid, subdivision, minimum size, threads
  fastmath - nvcc -ftz=true / --use_fast_math for the float paths (separate builds)
"""
import argparse
import csv
import itertools
import os
import shutil
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import similarity  # noqa: E402

BIN = os.path.join(ROOT, "bin", "mandelbrot_acc")
WORK = os.path.join(ROOT, "build", "tune")
FRACTALS = similarity.FRACTALS


def sh(cmd):
    r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        sys.exit(f"Failed: {' '.join(cmd)}\n{r.stderr}")


def build_variant(name, flags):
    """Compile mandel.cu with extra nvcc flags; returns the binary path."""
    out = os.path.join(WORK, "bin", name, "mandelbrot_acc")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    arch = os.environ.get("NVCC_ARCH", "-arch=native")
    sh(["nvcc", arch, "-std=c++17", "-O3", *flags, "src/mandel.cu", "src/save_image.cpp", "-lpng", "-o", out])
    return out


def configs_for(group):
    """[(name, binary, extra runtime args)], modes, reference-mode map."""
    if group == "basic":
        shapes = ["256x1", "128x1", "512x1", "64x4", "32x8", "16x16", "32x16"]
        return [(s, BIN, ["--block", s]) for s in shapes], ["basic", "float"], {"basic": "basic", "float": "float"}
    if group == "silver":
        cfgs = []
        for init, sub, mn, thr in itertools.product([8, 16, 32], [2, 4], [16, 32, 64], [128, 256]):
            name = f"init{init}-sub{sub}-min{mn}-t{thr}"
            cfgs.append((name, BIN, ["--ms-init", str(init), "--ms-subdiv", str(sub),
                                     "--ms-min", str(mn), "--ms-threads", str(thr)]))
        return cfgs, ["silver", "silver-float"], {"silver": "basic", "silver-float": "float"}
    if group == "fastmath":
        cfgs = [("default", build_variant("default", []), []),
                ("ftz", build_variant("ftz", ["-ftz=true"]), []),
                ("fast_math", build_variant("fast_math", ["--use_fast_math"]), [])]
        return cfgs, ["float", "silver-float", "basic"], {"float": "float", "silver-float": "float", "basic": "basic"}
    sys.exit(f"Unknown group {group}")


def read_csv(path):
    data = {}
    with open(path) as f:
        for variant, fractal, _size, total, compute, _copy in csv.reader(f):
            d = data.setdefault((variant, fractal), {"total": [], "compute": []})
            d["total"].append(float(total))
            d["compute"].append(float(compute))
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", choices=["basic", "silver", "fastmath"])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--size", type=int, default=8192)
    args = ap.parse_args()

    sh(["make", "build-gpu"])
    shutil.rmtree(os.path.join(WORK, args.group), ignore_errors=True)
    configs, modes, ref_mode = configs_for(args.group)
    size = ["--size", str(args.size)]

    # Reference counts from the default binary and settings
    ref_dir = os.path.join(WORK, args.group, "_ref")
    for m in sorted(set(ref_mode.values())):
        sh([BIN, m, *size, "--out", ref_dir, "--no-save", "--save-counts"])

    # Timing: interleave configurations within each run
    for r in range(args.runs):
        print(f"Run {r + 1}/{args.runs}", flush=True)
        for name, binary, extra in configs:
            for m in modes:
                sh([binary, m, *size, *extra, "--out", os.path.join(WORK, args.group, name), "--no-save"])

    rows = []
    for name, binary, extra in configs:
        out = os.path.join(WORK, args.group, name)
        times = read_csv(os.path.join(out, "reports", "timings.csv"))
        # Accuracy: one extra run that saves counts (not timed)
        for m in modes:
            sh([binary, m, *size, *extra, "--out", out + "_counts", "--no-save", "--save-counts"])
        row = {"name": name}
        for m in modes:
            comp = sum(statistics.median(times[(f"gpu-{m}", f)]["compute"]) for f in FRACTALS)
            total = sum(statistics.median(times[(f"gpu-{m}", f)]["total"]) for f in FRACTALS)
            worst = max(similarity.compare(
                similarity.load_counts(os.path.join(ref_dir, "res", "counts", f"{f}_gpu-{ref_mode[m]}.png")),
                similarity.load_counts(os.path.join(out + "_counts", "res", "counts", f"{f}_gpu-{m}.png")))["pct"]
                for f in FRACTALS)
            row[m] = (comp, total, worst)
        rows.append(row)

    key = modes[0]
    rows.sort(key=lambda r: r[key][0])
    lines = [f"# Tuning: {args.group}", "",
             f"{args.size} x {args.size}, median of {args.runs} interleaved runs. Times are summed over both "
             "fractals. \"% differ\" is the worse fractal's share of pixels whose count differs from the "
             "per-pixel reference with default settings (gpu-basic for double, gpu-float for float).", "",
             "| Config | " + " | ".join(f"{m} compute ms | {m} total ms | {m} % differ" for m in modes) + " |",
             "|---|" + "---:|" * (3 * len(modes))]
    for r in rows:
        lines.append(f"| {r['name']} | " + " | ".join(
            f"{r[m][0]:.1f} | {r[m][1]:.1f} | {r[m][2]:.4f}" for m in modes) + " |")
    text = "\n".join(lines)
    print("\n" + text)
    path = os.path.join(ROOT, "reports", f"tuning_{args.group}.md")
    with open(path, "w") as f:
        f.write(text + "\n")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
