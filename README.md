## SiDefect-Dense — Verification Code
Verification code for FMSC-WA contrast enhancement and train/test independence audits (SSIM/Mask-IoU annotation leakage; ORB-RANSAC FOV overlap; image-level bootstrap CI) on the SiDefect-Dense dataset.

## Scope
This repository contains the verification/audit code and a small annotated test subset (14 images); it does not include model weights or the full training pipeline.

## Dependencies
Python 3.9+ with numpy, opencv-python, scikit-image, tqdm, matplotlib, and ultralytics (e.g. pip install numpy opencv-python scikit-image tqdm matplotlib ultralytics).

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

5) SSIM/Mask-IoU leakage audit (test split vs. training partition; edit the dataset paths in  `__main__`) – requires the full dataset
python leakage_audit_ssim_maskiou.py


The FMSC-WA enhancement, the enhancement metrics, the FOV-overlap audit, and the bootstrap estimation run end-to-end on the 14-image subset (pairwise comparisons within the subset). The leakage audit compares the test split against the training partition and therefore requires the complete dataset,  available under a data-sharing agreement; reproducing the Table 10 confidence intervals additionally requires the trained model.

## Image format
The sensor's active spatial resolution is 1224×1024 px (pixel scale 0.2743 µm/px). Files exported from the profilometer software include a 1-pixel black frame drawn by the viewer (a display artifact containing no measurement data), so the exported file dimensions are 1226×1026. All annotations were created on these exported files, and all experiments in the paper use this image–label format consistently.


