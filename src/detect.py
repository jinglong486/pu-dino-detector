"""Heatmap -> detections via peak finding / NMS."""
import numpy as np

try:
    from skimage.feature import peak_local_max
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


def find_peaks(score_map, top_k=20, min_distance_px=30, patch_size=14,
               threshold=0.0):
    """score_map is at patch resolution [Ph, Pw].
    Returns list of dicts with x_px, y_px, score, patch coords.
    """
    if HAS_SKIMAGE:
        min_dist_patch = max(1, min_distance_px // patch_size)
        coords = peak_local_max(score_map, min_distance=min_dist_patch,
                                threshold_abs=threshold, num_peaks=top_k)
        # peak_local_max returns (row, col) = (y_patch, x_patch)
        dets = []
        for py, px in coords:
            dets.append({
                "x_px": int(px * patch_size + patch_size // 2),
                "y_px": int(py * patch_size + patch_size // 2),
                "score": float(score_map[py, px]),
                "patch_x": int(px), "patch_y": int(py),
            })
        dets = sorted(dets, key=lambda d: d["score"], reverse=True)[:top_k]
        return dets
    else:
        # fallback: global top-k with simple NMS
        flat = score_map.flatten()
        idx = np.argsort(flat)[::-1]
        dets = []
        ph, pw = score_map.shape
        suppressed = np.zeros_like(score_map, dtype=bool)
        min_dist_patch = max(1, min_distance_px // patch_size)
        for i in idx:
            if len(dets) >= top_k:
                break
            py, px = divmod(int(i), pw)
            if flat[i] < threshold:
                break
            if suppressed[py, px]:
                continue
            dets.append({
                "x_px": int(px * patch_size + patch_size // 2),
                "y_px": int(py * patch_size + patch_size // 2),
                "score": float(flat[i]),
                "patch_x": int(px), "patch_y": int(py),
            })
            y0 = max(0, py - min_dist_patch); y1 = min(ph, py + min_dist_patch + 1)
            x0 = max(0, px - min_dist_patch); x1 = min(pw, px + min_dist_patch + 1)
            suppressed[y0:y1, x0:x1] = True
        return dets


def attach_cluster(detections, best_cluster_map, patch_size=14):
    """Add cluster id to each detection from the best_cluster map."""
    for d in detections:
        py, px = d["patch_y"], d["patch_x"]
        if 0 <= py < best_cluster_map.shape[0] and 0 <= px < best_cluster_map.shape[1]:
            d["cluster"] = int(best_cluster_map[py, px])
        else:
            d["cluster"] = -1
    return detections


def upsample_score(score_map, target_h, target_w):
    """For visualization: resize patch score map to image size."""
    from PIL import Image
    img = Image.fromarray(((score_map - score_map.min()) /
                           (score_map.max() - score_map.min() + 1e-8) * 255).astype(np.uint8))
    img = img.resize((target_w, target_h), Image.BILINEAR)
    return np.asarray(img)
