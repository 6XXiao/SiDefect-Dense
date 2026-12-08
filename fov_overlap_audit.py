#!/usr/bin/env python3
"""FOV partial-overlap audit (ORB features + Lowe ratio test + RANSAC homography).

For each test image, the top-k most SSIM-similar candidate images are checked
and classified into six verdicts; only "strong" (high inliers passing all four
geometric criteria, including pure-translation consistency) counts as a
candidate genuine overlap. Run on the ORIGINAL unenhanced images: FMSC-WA is
applied after acquisition and does not change the physical identity of a field
of view, whereas enhancement artifacts create spurious matches.

Usage:
  python fov_overlap_audit.py --train TRAIN_DIR --test TEST_DIR [--draw] [--outdir DIR]
Defaults point both directories to the public subset (within-subset
demonstration; self-pairs are excluded). For the paper's test-vs-train audit,
pass the full-dataset train and test folders explicitly.
"""

import argparse
import json
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

# ---------- Decision thresholds (centralised for sensitivity analysis) ----------
TH = dict(
    ratio_test=0.75,          # Lowe ratio test (smaller = stricter)
    reproj=5.0,               # RANSAC per-point reprojection threshold (px, 256-space)
    min_good=8,               # fewer good matches than this -> verdict "none"
    inlier_hard=15,           # >= 15 inliers -> strong-tier count condition
    inlier_soft=8,            # 8-14 inliers -> suspect tier (4-7 -> weak)
    inlier_rate=0.55,         # criterion (i): inliers/good floor
    spread_min=18.0,          # criterion (ii): inliers spatially distributed rather than clustered (mean per-axis std of inlier coords, px)
    det_lo=1e-3, det_hi=1e3,  # non-degeneracy precondition on |det(H)|
    trans_max=0.10,           # criterion (iii): deviation from pure-translation form
    persp_max=0.01,           # criterion (iii): perspective-component cap
    reproj_max=3.0,           # criterion (iv): mean inlier reprojection error cap (px)
)


# ---------- numpy types -> native Python types (safe JSON serialisation) ----------
class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def _native(info):
    out = {}
    for k, v in info.items():
        if isinstance(v, np.bool_):
            out[k] = bool(v)
        elif isinstance(v, np.integer):
            out[k] = int(v)
        elif isinstance(v, np.floating):
            out[k] = float(v)
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()
        else:
            out[k] = v
    return out


def imread_gray(p):
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)


def thumb(img, s=256):
    if img is None:
        return None
    return cv2.resize(img, (s, s))


def check_pair(a, b):
    """Return (verdict, info) for one image pair. Verdicts: strong /
    strong_geo_fail / suspect / suspect_geo_fail / weak / none."""
    orb = cv2.ORB_create(nfeatures=2000)
    k1, d1 = orb.detectAndCompute(a, None)
    k2, d2 = orb.detectAndCompute(b, None)
    info = dict(good=0, inliers=0, rate=0.0, spread=0.0, det=0.0,
                h_ok=False, rigid_ok=False, geo_ok=False,
                trans_err=0.0, persp=0.0, reproj_err=0.0, reproj_ok=False)
    if d1 is None or d2 is None or len(d1) < 4 or len(d2) < 4:
        return "none", _native(info)

    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for m, n in knn if m.distance < TH["ratio_test"] * n.distance]
    info["good"] = len(good)
    if len(good) < TH["min_good"]:
        return "none", _native(info)

    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, TH["reproj"])
    if mask is None:
        return "none", _native(info)
    inl = int(mask.sum())
    info["inliers"] = inl
    info["rate"] = inl / max(len(good), 1)

    inl_mask = mask.ravel() == 1
    pin = dst[inl_mask]
    if len(pin) < 4:
        return "none", _native(info)

    # Criterion (iv): mean reprojection error over the inliers
    proj = cv2.perspectiveTransform(src[inl_mask].reshape(-1, 1, 2), H)
    info["reproj_err"] = float(np.mean(np.linalg.norm(pin - proj, axis=2)))
    reproj_ok = bool(info["reproj_err"] <= TH["reproj_max"])
    info["reproj_ok"] = reproj_ok

    # Non-degeneracy: a degenerate H cannot be a pure translation (det = 1)
    det = float(np.linalg.det(H)) if H is not None else 0.0
    info["det"] = det
    h_ok = bool(H is not None and TH["det_lo"] < abs(det) < TH["det_hi"])
    info["h_ok"] = h_ok

    # Criterion (ii): spatial spread of the inliers (guards clustered texture)
    spread = float(np.mean(pin.std(axis=0)))
    info["spread"] = spread

    # Criterion (iii): is H consistent with a pure translation?
    # A genuine overlap is a translated copy of the same physical region, so
    # Hn should approximate [[1,0,tx],[0,1,ty],[0,0,1]].
    rigid_ok = False
    if h_ok:
        Hn = H / H[2, 2]
        a, b, c, d = Hn[0, 0], Hn[0, 1], Hn[1, 0], Hn[1, 1]
        trans_err = abs(a - 1.0) + abs(d - 1.0) + abs(b) + abs(c)
        persp = abs(Hn[2, 0]) + abs(Hn[2, 1])
        info["trans_err"] = float(trans_err)
        info["persp"] = float(persp)
        rigid_ok = bool(trans_err < TH["trans_max"] and persp < TH["persp_max"])
    info["rigid_ok"] = rigid_ok

    # geo_ok = criteria (i) + (ii) + (iv) + non-degeneracy; strong/suspect
    # additionally require criterion (iii) (rigid_ok).
    geo_ok = bool(h_ok and reproj_ok and info["rate"] >= TH["inlier_rate"]
                  and spread >= TH["spread_min"])
    info["geo_ok"] = geo_ok

    if inl >= TH["inlier_hard"]:
        verdict = "strong" if (geo_ok and rigid_ok) else "strong_geo_fail"
    elif inl >= TH["inlier_soft"]:
        verdict = "suspect" if (geo_ok and rigid_ok) else "suspect_geo_fail"
    elif inl >= 4:
        verdict = "weak"
    else:
        verdict = "none"
    return verdict, _native(info)


def draw_pair(a, b, path):
    """Render match lines: green = initial matches, red = RANSAC inliers
    (for visual inspection and archiving)."""
    orb = cv2.ORB_create(nfeatures=2000)
    k1, d1 = orb.detectAndCompute(a, None)
    k2, d2 = orb.detectAndCompute(b, None)
    if d1 is None or d2 is None:
        return
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for m, n in knn if m.distance < TH["ratio_test"] * n.distance]
    if len(good) < 4:
        return
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, TH["reproj"])
    vis = cv2.drawMatches(
        a, k1, b, k2, good, None,
        matchColor=(0, 255, 0), singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    if mask is not None:
        for m, s in zip(good, mask.ravel()):
            if int(s):
                p = k1[m.queryIdx].pt
                q = k2[m.trainIdx].pt
                cv2.line(vis, (int(p[0]), int(p[1])),
                         (int(q[0]) + a.shape[1], int(q[1])), (0, 0, 255), 1)
    cv2.imwrite(str(path), vis)


def write_markdown(records, cnt, hits, outdir):
    """Write a Markdown summary table and per-test-image details to outdir."""
    lines = []
    lines.append("## FOV overlap audit - summary")
    lines.append("")
    lines.append("| Verdict | Count | Interpretation |")
    lines.append("|---|---:|---|")
    meaning = {
        "strong": "high inliers + sound geometry (incl. pure translation) -> candidate genuine overlap",
        "strong_geo_fail": "high inliers but geometric conditions not met -> texture coincidence",
        "suspect": "medium inliers + sound geometry (incl. pure translation) -> borderline",
        "suspect_geo_fail": "medium inliers, geometric conditions not met -> ignore",
        "weak": "4-7 inliers (below the 8-inlier suspect floor) -> safe",
        "none": "no match -> safe",
    }
    for k in ["strong", "strong_geo_fail", "suspect",
              "suspect_geo_fail", "weak", "none"]:
        lines.append(f"| {k} | {cnt.get(k, 0)} | {meaning[k]} |")
    lines.append("")
    lines.append(f"**Genuine overlaps (strong) = {cnt.get('strong', 0)}**")
    lines.append("")
    lines.append("## Per-test-image detail (best/most suspicious match)")
    lines.append("")
    lines.append("| Test image | Verdict | Inliers | Matched candidate image |")
    lines.append("|---|---|---:|---|")
    for r in records:
        lines.append(f"| {r['test']} | {r['verdict']} | {r['inliers']} | {r['vs']} |")
    (outdir / "audit.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="FOV partial-overlap audit (ORB + RANSAC)")
    ap.add_argument("--train", default="data/subset/images",
                    help="candidate (train-side) image folder")
    ap.add_argument("--test", default="data/subset/images",
                    help="target (test-side) image folder")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--thumb", type=int, default=256)
    ap.add_argument("--outdir", default="overlap_audit")
    ap.add_argument("--draw", action="store_true", help="export match visualizations")
    ap.add_argument("--draw_min", type=int, default=8,
                    help="draw only pairs with inliers >= this value")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    tr = sorted(Path(args.train).glob("*"))
    te = sorted(Path(args.test).glob("*"))
    tr_img = [(f, thumb(imread_gray(f), args.thumb)) for f in tr]
    te_img = [(f, thumb(imread_gray(f), args.thumb)) for f in te]
    tr_img = [(f, t) for f, t in tr_img if t is not None]

    records, hits = [], {}
    for tf, tt in te_img:
        if tt is None:
            continue
        sc = [ssim(tt, rt, data_range=255) for _, rt in tr_img]
        cand = np.argsort(sc)[-args.topk:][::-1]
        best = dict(verdict="none", inliers=0, vs=None, info={})
        for j in cand:
            vf, rt = tr_img[j]
            if vf.resolve() == tf.resolve():
                continue  # exclude self-pairs (within-subset demonstration)
            v, info = check_pair(tt, rt)
            # keep the most suspicious outcome; ties broken by inlier count
            rank = ["none", "weak", "suspect_geo_fail", "suspect",
                    "strong_geo_fail", "strong"]
            if (rank.index(v) > rank.index(best["verdict"]) or
                    (rank.index(v) == rank.index(best["verdict"]) and
                     info["inliers"] > best["inliers"])):
                best = dict(verdict=v, inliers=info["inliers"],
                            vs=vf.name, info=info)
            if v in ("suspect", "strong", "strong_geo_fail"):
                hits.setdefault(vf.name, []).append(tf.name)
            if args.draw and info["inliers"] >= args.draw_min:
                draw_pair(tt, rt, outdir / f"{tf.stem}_vs_{vf.stem}.png")
        rec = dict(test=tf.name, verdict=best["verdict"],
                   inliers=best["inliers"], vs=best["vs"])
        rec.update(best["info"])
        records.append(rec)
        print(f"{tf.name}: {best['verdict']:16s} "
              f"inliers={best['inliers']:3d} vs {best['vs']}")

    # ---- summary ----
    cnt = Counter(r["verdict"] for r in records)
    print("\n=== Verdict summary ===")
    for k in ["strong", "strong_geo_fail", "suspect",
              "suspect_geo_fail", "weak", "none"]:
        print(f"  {k:16s}: {cnt.get(k, 0)}")
    print("\n=== Candidate images hit by >= 2 test images (suspect or above) ===")
    any_hit = False
    for k, v in sorted(hits.items(), key=lambda x: -len(x[1])):
        if len(v) >= 2:
            any_hit = True
            print(f"  {k}: {len(v)} -> {v}")
    if not any_hit:
        print("  (none)")

    # ---- output files ----
    (outdir / "audit.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False, cls=NpEncoder),
        encoding="utf-8")
    write_markdown(records, cnt, hits, outdir)
    print(f"\nDetails: {outdir / 'audit.json'}")
    print(f"Summary table: {outdir / 'audit.md'}")
    if args.draw:
        print(f"Match visualizations: {outdir}/ (inliers >= {args.draw_min})")

    # ---- reading guide ----
    print("\n=== How to read the verdicts ===")
    print("  strong          : high inliers + all four criteria passed -> candidate genuine overlap")
    print("  strong_geo_fail : high inliers but criteria not met -> texture coincidence (inspect visually)")
    print("  suspect/_geo_fail: medium inliers -> borderline")
    print("  weak / none     : few/no consistent matches -> safe")
    if cnt.get("strong", 0) == 0:
        print("\n[Conclusion] strong = 0 -> no genuine overlap; "
              "test-set independence supported.")


if __name__ == "__main__":
    main()
