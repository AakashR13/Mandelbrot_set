"""Charts for the README from reports/timings.csv (written by find_speedup.py).

  docs/speedup.png    median time per variant, log scale, one panel per fractal
  docs/breakdown.png  share of each GPU variant's time spent computing vs copying

Usage: python tools/make_charts.py [--timings reports/timings.csv] [--out docs]
"""
import argparse
import csv
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# Reference palette (dataviz skill, light mode)
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES_1 = "#257de0"   # blue
SERIES_2 = "#f47230"   # orange

FRACTALS = [("mandelbrot", "Mandelbrot (z² + c)"), ("triple_mandelbrot", "Triple (z³ + c)")]
ORDER = ["cpu-1t", "cpu-{n}t", "gpu-basic", "gpu-silver", "gpu-float", "gpu-silver-float"]


def load(path):
    data = {}
    with open(path) as f:
        for variant, fractal, size, total, compute, copy in csv.reader(f):
            d = data.setdefault((variant, fractal), {"total": [], "compute": [], "copy": []})
            d["total"].append(float(total))
            d["compute"].append(float(compute))
            d["copy"].append(float(copy))
            data["_size"] = int(size)
    return data


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fmt_ms(v):
    return f"{v:,.0f} ms" if v >= 100 else f"{v:.1f} ms" if v >= 10 else f"{v:.2f} ms"


def speedup_chart(data, variants, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True, facecolor=SURFACE)
    for ax, (key, title) in zip(axes, FRACTALS):
        style(ax)
        meds = [statistics.median(data[(v, key)]["total"]) for v in variants]
        base = meds[0]
        y = range(len(variants))
        ax.barh(y, meds, height=0.55, color=SERIES_1)
        ax.set_xscale("log")
        ax.set_xlim(min(meds) / 2, max(meds) * 12)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        for yi, m in zip(y, meds):
            label = fmt_ms(m) if m == base else f"{fmt_ms(m)}  ·  {base / m:,.0f}×"
            ax.text(m * 1.12, yi, label, va="center", fontsize=9, color=TEXT)
        ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=8)
        ax.set_xlabel("median time per image (ms, log scale)", fontsize=9, color=TEXT_2)
    axes[0].set_yticks(range(len(variants)), variants, fontsize=9, color=TEXT)
    axes[0].invert_yaxis()
    fig.suptitle(f"{data['_size']} × {data['_size']} pixels, 500 iterations · speedup vs cpu-1t",
                 x=0.01, ha="left", fontsize=10, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def breakdown_chart(data, variants, out):
    gpu = [v for v in variants if v.startswith("gpu")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.0), sharey=True, facecolor=SURFACE)
    for ax, (key, title) in zip(axes, FRACTALS):
        style(ax)
        comp = [statistics.median(data[(v, key)]["compute"]) for v in gpu]
        copy = [statistics.median(data[(v, key)]["copy"]) for v in gpu]
        tot = [c + p for c, p in zip(comp, copy)]
        share_c = [100 * c / t for c, t in zip(comp, tot)]
        share_p = [100 * p / t for p, t in zip(copy, tot)]
        y = range(len(gpu))
        ax.barh(y, share_c, height=0.55, color=SERIES_1, label="compute",
                edgecolor=SURFACE, linewidth=2)
        ax.barh(y, share_p, left=share_c, height=0.55, color=SERIES_2, label="copy to host",
                edgecolor=SURFACE, linewidth=2)
        for yi, c, p, sc in zip(y, comp, copy, share_c):
            if sc > 18:
                ax.text(sc / 2, yi, fmt_ms(c), va="center", ha="center", fontsize=8.5, color="white")
            ax.text(101.5, yi, f"copy {fmt_ms(p)}", va="center", fontsize=8.5, color=TEXT)
        ax.set_xlim(0, 125)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=8)
    axes[0].set_yticks(range(len(gpu)), gpu, fontsize=9, color=TEXT)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, frameon=False,
                   fontsize=9, labelcolor=TEXT, handlelength=1.2)
    fig.suptitle("Share of GPU time: compute vs copying the result back (CUDA events, median)",
                 x=0.01, ha="left", fontsize=10, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timings", default="reports/timings.csv")
    ap.add_argument("--out", default="docs")
    args = ap.parse_args()
    data = load(args.timings)
    n = next(v.split("-")[1] for v, _ in [k for k in data if k != "_size"] if v.startswith("cpu-") and v != "cpu-1t")
    variants = [v.replace("{n}t", n) for v in ORDER]
    os.makedirs(args.out, exist_ok=True)
    speedup_chart(data, variants, os.path.join(args.out, "speedup.png"))
    breakdown_chart(data, variants, os.path.join(args.out, "breakdown.png"))
    print(f"Saved {args.out}/speedup.png and {args.out}/breakdown.png")


if __name__ == "__main__":
    main()
