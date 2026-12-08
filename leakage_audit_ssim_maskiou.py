"""
Annotation Leakage Detection for Instance Segmentation
(Adapted for YOLO Polygon TXT format)

Core Logic:
  A target instance is "leaked" if:
    (1) Its image has SSIM >= 0.8 with some training image, AND
    (2) One of its polygon masks has Mask-IoU >= 0.75 with
        a polygon mask from that training image.
"""

import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib as mpl

# ============================================================
# Global Settings
# ============================================================
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Times New Roman']
mpl.rcParams['axes.unicode_minus'] = False


# ============================================================
# 1. Utility Functions
# ============================================================
def get_image_paths(directory):
    """Get all image paths in a directory (supports jpg/png/bmp)"""
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp')
    if not os.path.exists(directory):
        print(f"Warning: Directory does not exist: {directory}")
        return []
    return [os.path.join(directory, f) for f in os.listdir(directory)
            if f.lower().endswith(valid_exts)]


def get_yolo_label_path(label_dir, img_filename):
    """Construct the YOLO TXT label path from image filename"""
    base_name = os.path.splitext(img_filename)[0]
    return os.path.join(label_dir, base_name + '.txt')


def read_yolo_polygons(label_path):
    """
    Read YOLO format TXT annotation file for instance segmentation.
    Expected format per line: class_id x1 y1 x2 y2 ... xn yn
    Coordinates are normalized [0, 1].
    """
    polygons = []
    if not os.path.exists(label_path):
        return polygons

    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:  # Must have at least class_id + 1 pair (3 values)
                continue

            # Extract coordinates (skip class_id)
            coords = [float(p) for p in parts[1:]]

            # Convert to array of shape (N, 2)
            points = np.array(coords, dtype=np.float32).reshape(-1, 2)
            polygons.append({
                'class_id': int(parts[0]),
                'points': points
            })
    return polygons


def polygon_to_mask(polygon_norm, mask_h=256, mask_w=256):
    """Convert normalized polygon points to a binary mask at given resolution"""
    points = polygon_norm['points'].copy()
    # Scale from [0, 1] to mask resolution
    points[:, 0] *= mask_w
    points[:, 1] *= mask_h
    points = points.astype(np.int32)

    mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask


def calculate_mask_iou(mask1, mask2):
    """Calculate IoU between two binary masks (instance segmentation)"""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return intersection / union if union != 0 else 0


# ============================================================
# 2. Core Leakage Calculation
# ============================================================
def _calculate_leakage_for_set(train_img_dir, train_label_dir,
                                target_img_dir, target_label_dir,
                                train_imgs_cache,
                                ssim_threshold=0.8,
                                iou_threshold=0.75,
                                mask_size=256):
    """
    Calculate annotation leakage rate for a target set (test or val)
    against the training set.
    """
    target_img_paths = get_image_paths(target_img_dir)
    total_instances = 0
    leaked_instances = 0
    high_ssim_pairs = 0
    max_ssim_values = []  # [FIX] Track max SSIM for each target image

    for p_target in tqdm(target_img_paths,
                         desc=f"Processing {os.path.basename(target_img_dir)}"):
        img_target = cv2.imread(p_target, cv2.IMREAD_GRAYSCALE)
        if img_target is None:
            continue
        img_resized = cv2.resize(img_target, (mask_size, mask_size))

        # --- Step 1: Find the most similar training image via SSIM ---
        max_ssim = -1
        best_train_path = None
        for p_train, img_train in train_imgs_cache.items():
            score, _ = ssim(img_resized, img_train, full=True)
            if score > max_ssim:
                max_ssim = score
                best_train_path = p_train

        max_ssim_values.append(max_ssim)  # [FIX] Record for reporting

        # [FIX] Always read target annotations to count total_instances
        target_label_path = get_yolo_label_path(
            target_label_dir, os.path.basename(p_target))
        target_polys = read_yolo_polygons(target_label_path)
        target_masks = [polygon_to_mask(p, mask_size, mask_size)
                        for p in target_polys]

        total_instances += len(target_masks)

        # [FIX] Only check for leakage if SSIM is high enough
        if max_ssim < ssim_threshold:
            continue

        high_ssim_pairs += 1

        # --- Step 2: Read training annotations ---
        train_label_path = get_yolo_label_path(
            train_label_dir, os.path.basename(best_train_path))
        train_polys = read_yolo_polygons(train_label_path)
        train_masks = [polygon_to_mask(p, mask_size, mask_size)
                       for p in train_polys]

        # --- Step 3: Check mask-level IoU for leakage ---
        for t_mask in target_masks:
            is_leaked = False
            for tr_mask in train_masks:
                miou = calculate_mask_iou(t_mask, tr_mask)
                if miou >= iou_threshold:
                    is_leaked = True
                    break
            if is_leaked:
                leaked_instances += 1

    stats = {
        'total_images': len(target_img_paths),
        'high_ssim_pairs': high_ssim_pairs,
        'total_instances': total_instances,
        'leaked_instances': leaked_instances,
        'avg_max_ssim': float(np.mean(max_ssim_values)) if max_ssim_values else 0,
        'max_ssim_overall': float(np.max(max_ssim_values)) if max_ssim_values else 0,
    }

    if total_instances == 0:
        return 0.0, stats
    return leaked_instances / total_instances, stats


def calculate_annotation_leakage(train_img_dir, train_label_dir,
                                  test_img_dir, test_label_dir,
                                  val_img_dir=None, val_label_dir=None,
                                  ssim_threshold=0.8,
                                  iou_threshold=0.75):
    """
    Calculate annotation leakage rates for test set (and optionally val set)
    against the training set.
    """
    # --- Pre-load and cache training images (resized to 256x256) ---
    train_img_paths = get_image_paths(train_img_dir)
    train_imgs_cache = {}
    print(f"\nLoading {len(train_img_paths)} training images...")
    for p in tqdm(train_img_paths, desc="Loading Train Set"):
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            train_imgs_cache[p] = cv2.resize(img, (256, 256))

    # --- Calculate Test Set Leakage ---
    print(f"\nCalculating Test Set Leakage "
          f"(SSIM >= {ssim_threshold}, Mask-IoU >= {iou_threshold})...")
    test_leakage, test_stats = _calculate_leakage_for_set(
        train_img_dir, train_label_dir,
        test_img_dir, test_label_dir,
        train_imgs_cache,
        ssim_threshold, iou_threshold
    )

    # --- Calculate Validation Set Leakage (optional) ---
    val_leakage = None
    val_stats = None
    if val_img_dir and val_label_dir and os.path.isdir(val_img_dir) and os.path.isdir(val_label_dir):

        print(f"\nCalculating Validation Set Leakage "
              f"(SSIM >= {ssim_threshold}, Mask-IoU >= {iou_threshold})...")
        val_leakage, val_stats = _calculate_leakage_for_set(
            train_img_dir, train_label_dir,
            val_img_dir, val_label_dir,
            train_imgs_cache,
            ssim_threshold, iou_threshold
        )

    return test_leakage, val_leakage, test_stats, val_stats


# ============================================================
# 3. Visualization
# ============================================================
def plot_leakage_results(test_leakage, val_leakage=None,
                         test_stats=None, val_stats=None,
                         save_path=None):
    """Generate annotation leakage visualization (English labels, high quality)"""

    has_val = val_leakage is not None
    labels = ['Test Set', 'Validation Set'] if has_val else ['Test Set']
    leakages = [test_leakage, val_leakage] if has_val else [test_leakage]

    # Collect statistics for annotation
    if test_stats and val_stats:
        stats_list = [test_stats, val_stats]
    elif test_stats:
        stats_list = [test_stats]
    else:
        stats_list = None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # ==================== (a) Pie Chart ====================
    ax1 = axes[0]
    if test_stats and test_stats['total_instances'] > 0:  # [FIX] Guard against 0
        leaked = test_stats['leaked_instances']
        non_leaked = test_stats['total_instances'] - leaked
        sizes = [leaked, non_leaked]
        pie_labels = [f'Leaked\n({leaked})', f'Non-Leaked\n({non_leaked})']
        colors_pie = ['#E74C3C', '#27AE60']

        wedges, texts, autotexts = ax1.pie(
            sizes, labels=pie_labels, autopct='%1.1f%%',
            startangle=90, colors=colors_pie,
            explode=(0.05, 0),
            wedgeprops={'edgecolor': 'black', 'linewidth': 1.2},
            textprops={'fontsize': 12}
        )
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_weight('bold')
            autotext.set_fontsize(13)
        ax1.set_title('(a) Test Set Annotation Leakage Distribution',
                      fontsize=13, pad=15, weight='bold')
        ax1.axis('equal')
    else:
        # [FIX] Handle the case where total_instances is 0
        ax1.text(0.5, 0.5, 'No instances found\nin test set',
                 ha='center', va='center', fontsize=14, weight='bold',
                 transform=ax1.transAxes)
        ax1.set_title('(a) Test Set Annotation Leakage Distribution',
                      fontsize=13, pad=15, weight='bold')
        ax1.set_axis_off()

    # ==================== (b) Bar Chart ====================
    ax2 = axes[1]
    bar_colors = ['#C0392B', '#E67E22'] if has_val else ['#C0392B']
    bars = ax2.bar(labels, [l * 100 for l in leakages],
                   color=bar_colors, edgecolor='black',
                   linewidth=1.2, width=0.5)

    ax2.set_facecolor('#f8f9fa')
    ax2.grid(color='white', linestyle='-', linewidth=1.2,
             axis='y', zorder=0)
    ax2.set_title('(b) Annotation Leakage Rate Comparison',
                  fontsize=13, pad=15, weight='bold')
    ax2.set_ylabel('Leakage Rate (%)', fontsize=12, weight='bold')

    # [FIX] Handle the case where all leakages are 0
    max_val = max([l * 100 for l in leakages]) if leakages else 0
    ax2.set_ylim(0, max(max_val * 1.4, 1) + 1)  # Ensure non-zero y-limit
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_color('#cccccc')
    ax2.spines['bottom'].set_color('#cccccc')

    # Add data labels with instance counts
    for i, bar in enumerate(bars):
        height = bar.get_height()
        label_text = f'{height:.2f}%'
        if stats_list and i < len(stats_list):
            s = stats_list[i]
            label_text += f"\n({s['leaked_instances']}/{s['total_instances']})"
        ax2.text(bar.get_x() + bar.get_width() / 2., height + 0.3,
                 label_text, ha='center', va='bottom',
                 fontsize=11, weight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
        print(f"Result saved to: {save_path}")
    # plt.show()


# ============================================================
# 4. Main Entry Point
# ============================================================
if __name__ == "__main__":
    # ====== Modify these paths to your actual dataset locations ======
    # Image directories
    train_img_dir = "images/train"
    test_img_dir  = "images/test"
    val_img_dir   = "images/val"

    # YOLO TXT label directories
    train_label_dir = "labels/train"
    test_label_dir  = "labels/test"
    val_label_dir   = "labels/val"
    # ================================================================

    # Thresholds
    SSIM_THRESHOLD = 0.8   # Image-level similarity threshold
    IOU_THRESHOLD  = 0.75   # Instance-level mask IoU threshold

    print("=" * 60)
    print("  Annotation Leakage Detection for Instance Segmentation")
    print("  (YOLO Polygon TXT Format)")
    print("=" * 60)
    print(f"  SSIM Threshold: {SSIM_THRESHOLD}")
    print(f"  Mask IoU Threshold: {IOU_THRESHOLD}")
    print(f"  Train images: {train_img_dir}")
    print(f"  Test images:  {test_img_dir}")
    if val_img_dir:
        print(f"  Val images:   {val_img_dir}")
    print("=" * 60)

    test_leakage, val_leakage, test_stats, val_stats = \
        calculate_annotation_leakage(
            train_img_dir, train_label_dir,
            test_img_dir, test_label_dir,
            val_img_dir, val_label_dir,
            ssim_threshold=SSIM_THRESHOLD,
            iou_threshold=IOU_THRESHOLD
        )

    # Print Results
    print("\n" + "=" * 60)
    print("  Annotation Leakage Rate Statistics")
    print("=" * 60)
    print(f"  Test Set:")
    print(f"    Total images:        {test_stats['total_images']}")
    print(f"    High-SSIM pairs:     {test_stats['high_ssim_pairs']}")
    print(f"    Total instances:     {test_stats['total_instances']}")
    print(f"    Leaked instances:    {test_stats['leaked_instances']}")
    print(f"    Leakage rate:        {test_leakage:.4f} ({test_leakage*100:.2f}%)")
    print(f"    Avg max SSIM:        {test_stats['avg_max_ssim']:.4f}")
    print(f"    Overall max SSIM:    {test_stats['max_ssim_overall']:.4f}")

    if val_leakage is not None:
        print(f"\n  Validation Set:")
        print(f"    Total images:        {val_stats['total_images']}")
        print(f"    High-SSIM pairs:     {val_stats['high_ssim_pairs']}")
        print(f"    Total instances:     {val_stats['total_instances']}")
        print(f"    Leaked instances:    {val_stats['leaked_instances']}")
        print(f"    Leakage rate:        {val_leakage:.4f} ({val_leakage*100:.2f}%)")
        print(f"    Avg max SSIM:        {val_stats['avg_max_ssim']:.4f}")
        print(f"    Overall max SSIM:    {val_stats['max_ssim_overall']:.4f}")

    print("=" * 60)

    # Generate visualization
    plot_leakage_results(
        test_leakage, val_leakage,
        test_stats, val_stats,
        save_path="annotation_leakage_plot.png"
    )
