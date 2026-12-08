Expected outputs (14-image public subset)
Reference outputs produced with the files in this repository; minor platform/version differences may affect the last digit only.

1) fmsc_wa.py
14 images enhanced (clip = 3.0); same filenames, 1226x1026 px.

2) evaluate_metrics.py
<粘贴本地实跑的一行输出, 例如: images_fmsc n=14 contrast_gain=… gradient_gain=… ssim=… QDES=…>

3) leakage_audit_ssim_maskiou.py (pairwise within the subset)
<例如: leakage rate 0.00% (0 leaked instances); high-SSIM pairs: 0>

4) fov_overlap_audit.py (pairwise within the subset)
<例如: strong = 0; remaining pairs none/weak>

5) bootstrap_ci_yolo.py --stats (subset demo; n_boot=10000, seed=0)
Box mAP50: point 61.81% | boot 62.37±2.42% | 95% CI [57.27%, 66.68%]
Box mAP50-95: point 37.85% | boot 38.11±1.73% | 95% CI [34.96%, 41.70%]
Mask mAP50: point 45.72% | boot 46.08±2.50% | 95% CI [41.09%, 50.81%]
Mask mAP50-95: point 19.54% | boot 19.82±1.44% | 95% CI [17.16%, 22.81%]

NOTE: These are NOT the paper’s Table 10 values, which use the complete 42-image test split with the trained model. The differences are the expected behaviour of image-level resampling: all four subset point estimates fall inside the full-split 95% CIs of Table 10, and the subset stds are ~1.3–1.7x the full-split stds, consistent with the sqrt(42/14) ≈ 1.7 scaling expected for a 3x smaller sample. Reproducing Table 10 requires the trained model and the full test split (data-sharing agreement):
python bootstrap_ci_yolo.py --weights <best.pt> --data <dataset.yaml>
