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
