#!/usr/bin/env python3
"""bootstrap_ci_yolo.py - image-level bootstrap CIs for the test-split metrics
(SiDefect-Dense verification code).

Two modes
---------
1. Subset demo (no weights, no GPU needed):
     python bootstrap_ci_yolo.py --stats data/subset/bootstrap_stats_subset.npy
   Resamples the precomputed per-image statistics of the public subset images
   (official Ultralytics metric implementation). Demonstrates the resampling
   code path; the resulting CIs are NOT the paper's CIs (those use the full
   test split).

2. Full reproduction (needs trained weights + full test split, available
   under the project's data-sharing agreement):
     python bootstrap_ci_yolo.py --weights <best.pt> --data <dataset.yaml>

Captures per-image TP/FP statistics through Ultralytics' official validator
path (model.val, batch=1), then resamples test images (n_boot, seed=0) for
95% CIs of Box/Mask mAP50 and mAP50-95.

Dependencies: numpy, ultralytics (official metric implementation).
"""

import argparse
import sys

import numpy as np

_CAP = {}


def _np(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def collect_stats(weights, data, split, conf, imgsz, device, workers, is_seg):
    """Run model.val() once (batch=1); capture per-image stats, names, files."""
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.models.yolo.segment import SegmentationValidator

    model = YOLO(weights)
    # compat shim: tolerate both fuse() signatures in locally patched ultralytics
    inner = getattr(model, "model", None)
    if inner is not None and callable(getattr(inner, "fuse", None)):
        _orig = inner.fuse

        def _fuse(verbose=True, *a, **kw):
            try:
                return _orig(verbose=verbose, *a, **kw)
            except TypeError:
                return _orig(*a, **kw)
        inner.fuse = _fuse

    BaseV = SegmentationValidator if is_seg else DetectionValidator

    class _CaptureValidator(BaseV):
        # forward by keyword: model.val() calls validator(model=self.model)
        def __call__(self, trainer=None, model=None):
            super().__call__(trainer=trainer, model=model)
            _CAP["stats"], _CAP["names"] = self.stats, self.names

        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            _CAP.setdefault("files", []).extend(list(batch["im_file"]))

    model.val(validator=_CaptureValidator, data=data, split=split, conf=conf,
              imgsz=imgsz, batch=1, device=device, workers=workers,
              rect=False, verbose=False, save_json=False)
    return _CAP["stats"], _CAP["names"], _CAP["files"]


def compute(stats, names, idx, is_seg):
    """Recompute mAP metrics over selected image indices (official metrics)."""
    from ultralytics.utils.metrics import DetMetrics, SegmentMetrics

    def gather(key):
        return np.concatenate([_np(stats[key][i]) for i in idx], axis=0)

    tp, conf = gather("tp"), gather("conf")
    pred_cls, target_cls = gather("pred_cls"), gather("target_cls")
    out = {}
    if is_seg:
        sm = SegmentMetrics(names=names)
        sm.process(tp, gather("tp_m"), conf, pred_cls, target_cls)
        rb, rm = sm.box.mean_results(), sm.seg.mean_results()
        out["Box mAP50"], out["Box mAP50-95"] = float(rb[2]), float(rb[3])
        out["Mask mAP50"], out["Mask mAP50-95"] = float(rm[2]), float(rm[3])
    else:
        dm = DetMetrics(names=names)
        dm.process(tp, conf, pred_cls, target_cls)
        r = dm.mean_results()
        out["Box mAP50"], out["Box mAP50-95"] = float(r[2]), float(r[3])
    return out


def main():
    ap = argparse.ArgumentParser(
        description="image-level bootstrap CI (Ultralytics official metrics)")
    ap.add_argument("--stats", default="data/subset/bootstrap_stats_subset.npy",
                    help="subset demo: .npy with precomputed per-image stats "
                         "(skips model.val(); no weights/GPU needed)")
    ap.add_argument("--weights", default=None, help="trained .pt (full mode)")
    ap.add_argument("--data", default=None, help="dataset yaml (full mode)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--detect", action="store_true",
                    help="detection model (default: instance segmentation)")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.001,
                    help="YOLO val default; do NOT raise this")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    is_seg = not args.detect

    if args.stats:
        d = np.load(args.stats, allow_pickle=True).item()
        stats, names = d["stats"], d["names"]
        print(f"loaded precomputed stats: {len(stats['tp'])} images from {args.stats}")
    else:
        if not (args.weights and args.data):
            sys.exit("error: provide --weights + --data (full mode) "
                     "or --stats (subset demo)")
        stats, names, _ = collect_stats(args.weights, args.data, args.split,
                                        args.conf, args.imgsz, args.device,
                                        args.workers, is_seg)

    n = len(stats["tp"])
    print(f"per-image stats: n = {n} images | classes: {list(names.values())}")

    point = compute(stats, names, list(range(n)), is_seg)
    print("\nPoint estimates (full mode should reproduce the paper's test metrics):")
    for k, v in point.items():
        print(f"  {k}: {v * 100:.2f}%")

    rng = np.random.default_rng(0)
    keys = list(point.keys())
    boot = {k: [] for k in keys}
    for _ in range(args.n_boot):
        idx = rng.choice(n, size=n, replace=True)   # resample test images
        r = compute(stats, names, idx, is_seg)
        for k in keys:
            boot[k].append(r[k])

    print(f"\nBootstrap results (n_boot={args.n_boot}, seed=0, image-level resampling):")
    for k in keys:
        a = np.asarray(boot[k])
        lo, hi = np.percentile(a, [2.5, 97.5])
        print(f"  {k}: {a.mean() * 100:.2f}% ± {a.std() * 100:.2f}%, "
              f"95% CI [{lo * 100:.2f}%, {hi * 100:.2f}%]")


if __name__ == "__main__":
    main()
