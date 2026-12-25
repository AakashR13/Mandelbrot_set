"""Pixel-by-pixel comparison of every variant's image against the CPU reference.

For each fractal, compares res/<fractal>_<variant>.png with
res/<fractal>_cpu-1t.png and writes the results to reports/similarity.txt.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

RES_DIR = "./res"
OUT_FILE = "./reports/similarity.txt"
FRACTALS = ["mandelbrot", "triple_mandelbrot"]
REFERENCE = "cpu-1t"


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def compare(ref, img):
    """Return (% of pixels that differ, mean abs channel diff, max abs channel diff)."""
    if ref.shape != img.shape:
        raise ValueError(f"size mismatch: {ref.shape} vs {img.shape}")
    diff = np.abs(ref.astype(np.int16) - img.astype(np.int16)).astype(np.uint8)
    differing = diff.any(axis=2)
    return 100.0 * differing.mean(), float(diff.mean()), int(diff.max())


def variants_for(fractal):
    prefix = os.path.join(RES_DIR, fractal + "_")
    paths = sorted(glob.glob(prefix + "*.png"))
    return {p[len(prefix):-4]: p for p in paths if "_comparison" not in p}


def main():
    results = {}
    lines = [f"Pixel comparison against {REFERENCE}", ""]
    for fractal in FRACTALS:
        paths = variants_for(fractal)
        # Only consider variants whose name has no further underscore part
        # (so "mandelbrot_*" doesn't pick up "mandelbrot_triple..." files).
        paths = {v: p for v, p in paths.items() if "_" not in v}
        if REFERENCE not in paths:
            print(f"No reference image for {fractal} ({REFERENCE}); skipping.", file=sys.stderr)
            continue
        ref = load(paths[REFERENCE])
        lines.append(f"{fractal} ({ref.shape[1]}x{ref.shape[0]})")
        lines.append(f"  {'variant':<14}{'% pixels differ':>17}{'mean abs diff':>15}{'max diff':>10}")
        for variant, path in paths.items():
            if variant == REFERENCE:
                continue
            pct, mean, mx = compare(ref, load(path))
            results[(fractal, variant)] = pct
            lines.append(f"  {variant:<14}{pct:>16.4f}%{mean:>15.4f}{mx:>10d}")
        lines.append("")

    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    with open(OUT_FILE, "w") as f:
        f.write(text + "\n")
    return results


if __name__ == "__main__":
    main()
