#!/usr/bin/env python3
"""evaluate_metrics.py - FMSC-WA enhancement metrics (SiDefect-Dense verification code).

Per image pair (original vs. enhanced, matched by filename), averaged over the
folder: contrast gain (grayscale std difference), gradient gain (mean Sobel
magnitude difference), SSIM (grayscale, data_range=255);  and
optional --qdes W_C W_G (paper's selection score QDES = W_C*contrast_gain +
W_G*gradient_gain, paper weights 1.0/0.1, used to select clip=3.0).

Dependencies: numpy, opencv-python, scikit-image
Example:
  python evaluate_metrics.py --original data/subset/images --enhanced output/fmsc --qdes 1.0 0.1
"""

import argparse, os, sys
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def contrast_gain(original, enhanced):
    """Contrast gain: std(gray_enhanced) - std(gray_original)."""
    g_o = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    g_e = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    return float(np.std(g_e) - np.std(g_o))


def gradient_gain(original, enhanced):
    """Gradient gain: mean |Sobel| difference (edge sharpness)."""
    def mean_sobel(gray):
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        return float(np.mean(np.sqrt(gx ** 2 + gy ** 2)))
    g_o = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    g_e = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    return mean_sobel(g_e) - mean_sobel(g_o)


def ssim_score(original, enhanced):
    """SSIM between grayscale versions (data_range=255)."""
    g_o = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    g_e = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    return float(ssim(g_o, g_e, data_range=255))


def run_folder(original_dir, enhanced_dir, qdes_weights=None):
    """Evaluate all filename-matched pairs; print folder-level averages."""
    if not os.path.isdir(original_dir):
        sys.exit(f"error: original folder not found: {original_dir}")
    if not os.path.isdir(enhanced_dir):
        sys.exit(f"error: enhanced folder not found: {enhanced_dir}")
    names = sorted(f for f in os.listdir(enhanced_dir) if f.lower().endswith(IMAGE_EXTS))
    if not names:
        sys.exit(f"error: no images found in {enhanced_dir}")
    c_gains, g_gains, ssims = [], [], []
    for name in names:
        o_img = cv2.imread(os.path.join(original_dir, name))
        e_img = cv2.imread(os.path.join(enhanced_dir, name))
        if o_img is None:
            print(f"warning: original missing/unreadable, skipped: {name}")
            continue
        if e_img is None:
            print(f"warning: enhanced unreadable, skipped: {name}")
            continue
        if o_img.shape != e_img.shape:
            print(f"warning: size mismatch, skipped: {name}")
            continue
        c_gains.append(contrast_gain(o_img, e_img))
        g_gains.append(gradient_gain(o_img, e_img))
        ssims.append(ssim_score(o_img, e_img))

    n = len(c_gains)
    if n == 0:
        sys.exit("error: no valid image pairs found")
    c, g, s = float(np.mean(c_gains)), float(np.mean(g_gains)), float(np.mean(ssims))
    line = f"n={n}  contrast_gain={c:.2f}  gradient_gain={g:.2f}  ssim={s:.2f}"

    if qdes_weights is not None:
        qdes = qdes_weights[0] * c + qdes_weights[1] * g
        line += f"  QDES={qdes:.2f} (w_c={qdes_weights[0]:g}, w_g={qdes_weights[1]:g})"
    print(line)
    return {"n": n, "contrast_gain": c, "gradient_gain": g, "ssim": s}


def main():
    ap = argparse.ArgumentParser(description="FMSC-WA enhancement metrics")
    ap.add_argument("--original", default="data/subset/images")
    ap.add_argument("--enhanced", default="data/subset/images_fmsc_wa")
    ap.add_argument("--qdes", nargs=2, type=float, default=(1.0,0.1), metavar=("W_C", "W_G"),
                    help="also report QDES = W_C*contrast_gain + W_G*gradient_gain (paper: 1.0 0.1)")
    args = ap.parse_args()
    run_folder(args.original, args.enhanced,
               qdes_weights=tuple(args.qdes) if args.qdes else None)


if __name__ == "__main__":
    main()
