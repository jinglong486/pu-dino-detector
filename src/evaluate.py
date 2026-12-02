"""Hold-out evaluation without manual labels.

Metric: recall@K — is a held-out high-mag spot within R pixels
of a top-K detection? R = footprint radius in low-mag pixels.
"""
import numpy as np


def recall_at_k(detections, true_points, radius_px=60, k=20):
    """detections: list of dicts with x_px, y_px sorted by score desc
    true_points: list of (x, y)
    Returns recall, and per-point hit flag.
    """
    if not true_points:
        return 0.0, []
    top = detections[:k]
    hits = []
    for tx, ty in true_points:
        hit = any((d["x_px"] - tx) ** 2 + (d["y_px"] - ty) ** 2 <= radius_px ** 2
                  for d in top)
        hits.append(hit)
    return float(np.mean(hits)), hits


def evaluate_all(results_by_map):
    """results_by_map: {map_id: (detections, true_points)}"""
    recalls = []
    for map_id, (dets, trues) in results_by_map.items():
        r, _ = recall_at_k(dets, trues)
        recalls.append(r)
        print(f"[eval] {map_id}: recall@20 = {r:.2f}  ({len(trues)} held-out spots)")
    mean_r = float(np.mean(recalls)) if recalls else 0.0
    print(f"[eval] MEAN recall@20 = {mean_r:.3f} over {len(recalls)} maps")
    return mean_r
