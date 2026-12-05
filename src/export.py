"""Detections -> CSV, in low-mag pixel coordinates."""
import csv
from pathlib import Path


def detections_to_csv(detections, output_path):
    """detections: list of dicts with x_px, y_px, score, cluster"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_px", "y_px", "score", "cluster"])
        for d in detections:
            w.writerow([d["x_px"], d["y_px"], f'{d["score"]:.4f}',
                        d.get("cluster", -1)])
    print(f"[export] wrote {len(detections)} detections to {output_path}")
    return output_path
