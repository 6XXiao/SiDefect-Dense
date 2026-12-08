#!/usr/bin/env python3
"""fmsc_wa.py - FMSC-WA contrast enhancement (SiDefect-Dense verification code).

Multi-scale CLAHE with weighted fusion on the Lab L channel (A/B unchanged).
Paper setting: clip_limit = 3.0, tile grids (4,4)/(8,8)/(16,16),
fusion weights 1.5/1.0/0.5 (normalised internally).

Usage:
  python fmsc_wa.py [input_dir] [output_dir]
Defaults: input_dir=data/subset/images, output_dir=output/fmsc
"""

import os
import sys

import cv2
import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
CLIP_LIMIT = 3.0
TILE_GRIDS = [(4, 4), (8, 8), (16, 16)]
WEIGHTS = [1.5, 1.0, 0.5]


def fmsc_wa(image, clip_limit=CLIP_LIMIT, tile_grid_sizes=TILE_GRIDS,
            weights=WEIGHTS):
    """Enhance a BGR uint8 image with multi-scale CLAHE fusion."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    w = [x / sum(weights) for x in weights]
    l_stack = [cv2.createCLAHE(clipLimit=clip_limit,
                               tileGridSize=t).apply(l) for t in tile_grid_sizes]
    fused = np.average(l_stack, axis=0, weights=w).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((fused, a, b)), cv2.COLOR_LAB2BGR)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "data/subset/images"
    dst = sys.argv[2] if len(sys.argv) > 2 else "output/fmsc"
    if not os.path.isdir(src):
        sys.exit(f"error: input folder not found: {src}")
    files = sorted(f for f in os.listdir(src) if f.lower().endswith(IMAGE_EXTS))
    if not files:
        sys.exit(f"error: no images found in {src}")
    os.makedirs(dst, exist_ok=True)
    n = 0
    for name in files:
        img = cv2.imread(os.path.join(src, name))
        if img is None:
            continue
        cv2.imwrite(os.path.join(dst, name), fmsc_wa(img))
        n += 1
    print(f"done: {n}/{len(files)} images enhanced (clip={CLIP_LIMIT}) -> {dst}")


if __name__ == "__main__":
    main()
