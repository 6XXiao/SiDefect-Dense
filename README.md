# SiDefect-Dense — Verification Code
Verification code for FMSC-WA contrast enhancement, train/test independence audits (SSIM/Mask-IoU annotation leakage; ORB-RANSAC FOV overlap), and image-level bootstrap confidence intervals on the SiDefect-Dense dataset.

## Scope
This repository contains the verification/audit code and a small annotated test subset (14 images); it does not include model weights or the full training pipeline.

## Dependencies
Python 3.9+ with numpy, opencv-python, scikit-image, tqdm, and matplotlib.

## Usage
1) FMSC-WA enhancement (paper setting: clip = 3.0) -> output/fmsc
python fmsc_wa.py

2) Enhancement metrics: contrast/gradient gain, SSIM, QDES (Table 3 protocol)
python fmsc_wa_evaluate_metrics.py --original data/subset/images --enhanced output/fmsc

3) ORB-RANSAC FOV-overlap audit (within-subset demonstration; self-pairs excluded; original, unenhanced images) – expected: strong = 0, safe tiers only
python fov_overlap_audit.py

4) Image-level bootstrap CI (subset demo via precomputed per-image stats; no weights / GPU needed)
python bootstrap_ci_yolo.py --stats data/subset/bootstrap_stats_subset.npy

(subset values differ from Table 10 by construction: 14 vs 42 test FOVs)

5) SSIM/Mask-IoU leakage audit (test split vs. training partition; edit the dataset paths in  `__main__`)
python leakage_audit_ssim_maskiou.py


## Reproduction notes
Commands 1–4 run entirely on the 14-image subset. For the leakage audit (command 5), the subset images serve as the test side: a demonstration needs only the training partition, while the paper’s leakage statistics (test + validation splits vs. training) need the complete dataset. All subset runs verify the workflows only; the paper’s values were computed on the complete dataset (Table 10 additionally requires the trained model), so subset outputs are not expected to match them.

## Image format
The sensor's active spatial resolution is 1224×1024 px (pixel scale 0.2743 µm/px). Files exported from the profilometer software include a 1-pixel black frame drawn by the viewer (a display artifact containing no measurement data), so the exported file dimensions are 1226×1026. All annotations were created on these exported files, and all experiments in the paper use this image–label format consistently.


