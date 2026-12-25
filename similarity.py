"""Compare every variant's iteration counts with the CPU reference, pixel by pixel.

Reads the lossless 16-bit count images res/counts/<fractal>_<variant>.png
(written with --save-counts) and compares each with the cpu-1t counts.
Writes reports/similarity.txt.

Usage: python similarity.py [--dir OUT_DIR]   (default: current directory)
"""
import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image

FRACTALS = ["mandelbrot", "triple_mandelbrot"]
REFERENCE = "cpu-1t"


def load_counts(path):
    img = Image.open(path)
    if img.mode not in ("I;16", "I;16B", "I"):
        raise ValueError(f"{path} is not a 16-bit count image (mode {img.mode})")
    return np.asarray(img).astype(np.int32)


def compare(ref, other):
    """Return dict: pct (% of pixels that differ), mean and max |delta iterations|."""
    if ref.shape != other.shape:
        raise ValueError(f"size mismatch: {ref.shape} vs {other.shape}")
    delta = np.abs(ref - other)
    return {"pct": 100.0 * np.count_nonzero(delta) / delta.size,
            "mean": float(delta.mean()), "max": int(delta.max())}


def count_files(out_dir, fractal):
    """{variant: path} for one fractal."""
    prefix = os.path.join(out_dir, "res", "counts", fractal + "_")
    found = {p[len(prefix):-4]: p for p in sorted(glob.glob(prefix + "*.png"))}
    # Variant names have no underscore, so "mandelbrot_" doesn't match triple_mandelbrot files.
    return {v: p for v, p in found.items() if "_" not in v}


def compare_dir(out_dir=".", reference=REFERENCE):
    """Compare all variants with `reference`. Returns {(fractal, variant): stats}."""
    results = {}
    for fractal in FRACTALS:
        files = count_files(out_dir, fractal)
        if reference not in files:
            print(f"No {reference} counts for {fractal} in {out_dir}; skipping.", file=sys.stderr)
            continue
        ref = load_counts(files[reference])
        for variant, path in files.items():
            if variant != reference:
                results[(fractal, variant)] = compare(ref, load_counts(path))
    return results


def format_table(results, out_dir="."):
    lines = [f"Iteration counts compared with {REFERENCE}, pixel by pixel", ""]
    for fractal in FRACTALS:
        rows = {v: r for (f, v), r in results.items() if f == fractal}
        if not rows:
            continue
        shape = load_counts(count_files(out_dir, fractal)[REFERENCE]).shape
        lines.append(f"{fractal} ({shape[1]}x{shape[0]})")
        lines.append(f"  {'variant':<18}{'% pixels differ':>17}{'mean |d iter|':>15}{'max |d iter|':>14}")
        for v, r in rows.items():
            lines.append(f"  {v:<18}{r['pct']:>16.4f}%{r['mean']:>15.4f}{r['max']:>14d}")
        lines.append("")
    return "\n".join(lines)


def main(out_dir="."):
    results = compare_dir(out_dir)
    text = format_table(results, out_dir)
    print(text)
    report = os.path.join(out_dir, "reports", "similarity.txt")
    os.makedirs(os.path.dirname(report), exist_ok=True)
    with open(report, "w") as f:
        f.write(text + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=".", help="folder containing res/ and reports/")
    main(parser.parse_args().dir)
