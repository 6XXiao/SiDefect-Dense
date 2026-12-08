# SiDefect-Dense
Verification code for FMSC-WA contrast enhancement and train/test independence audits (SSIM/Mask-IoU leakage; ORB-RANSAC FOV overlap) on the SiDefect-Dense dataset.

Scope: this repository contains the verification/audit code and a small annotated data subset; it does not include model weights or the full training pipeline.


Usage
FMSC-WA enhancement
python fmsc_wa.py --input data/subset/images --output output/fmsc

SSIM/Mask-IoU leakage audit (pairwise within the subset)
python leakage_audit_ssim_maskiou.py --images data/subset/images --labels data/subset/labels

ORB-RANSAC FOV overlap audit (pairwise within the subset)
python fov_overlap_audit_orb.py --images data/subset/images

Bootstrap CI of FMSC-WA contrast gain
python bootstrap_ci.py --images data/subset/images --n 1000

Scope
The subset supports end-to-end execution of all four scripts (pairwise comparisons within the subset); the full train-vs-test audit of the paper requires the complete dataset, available under a data-sharing agreement. Expected outputs for each script are listed in docs/expected_outputs.md.


Image format
The sensor’s active spatial resolution is 1224×1024 px (pixel scale 0.2743 µm/px). Files exported from the profilometer software include a 1-pixel black frame drawn by the viewer (a display artifact containing no measurement data), so the exported file dimensions are 1226×1026. All annotations were created on these exported files, and all experiments in the paper use this image–label format consistently.



5) bootstrap_ci_yolo.py --stats (subset demo)
Reference output (n_boot=10000, seed=0, 14 subset images):
Box mAP50: point 61.81% | boot 62.37±2.42% | 95% CI [57.27%, 66.68%]
Box mAP50-95: point 37.85% | boot 38.11±1.73% | 95% CI [34.96%, 41.70%]
Mask mAP50: point 45.72% | boot 46.08±2.50% | 95% CI [41.09%, 50.81%]
Mask mAP50-95: point 19.54% | boot 19.82±1.44% | 95% CI [17.16%, 22.81%]

NOTE: These are computed on the 14-image public subset and are NOT the
paper’s Table 10 values, which use the complete 42-image test split with
the trained model. The differences are the expected behaviour of image-level
resampling: all four subset point estimates fall inside the full-split 95%
CIs of Table 10, and the subset bootstrap stds are ~1.3–1.7× the full-split
stds, consistent with the sqrt(42/14) ≈ 1.7 scaling expected for a 3×
smaller sample. Reproducing Table 10 requires the trained model and the
full test split (data-sharing agreement):
python bootstrap_ci_yolo.py --weights <best.pt> --data <dataset.yaml>
