"""Turn zoom frames into an animated image small enough for a README.

Usage: python tools/make_gif.py [--frames build/zoom] [--out docs/zoom.webp] [--fps 20] [--max-mb 10]

The format follows the extension: .webp (much smaller for detailed frames) or .gif.

If the result is too large, it retries at a smaller size, then with every other frame.
"""
import argparse
import glob
import io
import os
import sys

from PIL import Image


def encode(paths, width, fps, fmt):
    frames = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        if img.width != width:
            img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
        if fmt == "GIF":
            img = img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        frames.append(img)
    buf = io.BytesIO()
    extra = {"optimize": True} if fmt == "GIF" else {"quality": 75, "method": 4}
    frames[0].save(buf, format=fmt, save_all=True, append_images=frames[1:],
                   duration=round(1000 / fps), loop=0, **extra)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="build/zoom")
    ap.add_argument("--out", default="docs/zoom.webp")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--max-mb", type=float, default=10)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.frames, "frame_*.png")))
    if not paths:
        sys.exit(f"No frames in {args.frames}")
    width = Image.open(paths[0]).width
    fmt = "GIF" if args.out.lower().endswith(".gif") else "WEBP"

    attempts = [(width, 1), (width * 3 // 4, 1), (width // 2, 1), (width // 2, 2)]
    for w, step in attempts:
        data = encode(paths[::step], w, args.fps / step, fmt)
        mb = len(data) / 1e6
        print(f"{len(paths[::step])} frames at {w} px wide: {mb:.1f} MB")
        if mb <= args.max_mb:
            break
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(data)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
