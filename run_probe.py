"""Step 2: train weak-supervised probe on frozen DINO features.

Usage:
  python run_probe.py --config config.yaml

Trains MLP probe, saves to outputs/probe.pt, re-scores maps
with probe instead of prototype matching, evaluates hold-out.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import torch

from src.preprocess import load_tem
from src.dino import DinoExtractor, load_or_extract_dense
from src.train_probe import extract_patch_dataset, train_probe, probe_score_map
from src.detect import find_peaks, attach_cluster
from src.evaluate import evaluate_all
from src.tfs_export import detections_to_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--max_maps", type=int, default=50)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out_dir = Path(cfg["outputs"]["dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cfg["outputs"].get("cache_dir", "outputs/cache"))

    pairs = pd.read_csv(cfg["data"]["pairs_csv"])
    rng = np.random.default_rng(cfg["data"].get("seed", 0))
    is_holdout = rng.random(len(pairs)) < cfg["data"].get("holdout_frac", 0.2)
    train_pairs = pairs[~is_holdout]
    holdout_pairs = pairs[is_holdout]

    extractor = DinoExtractor(cfg["model"]["name"], device=cfg["model"].get("device"))

    # collect feature maps for train maps
    feat_maps, pos_lists = [], []
    map_ids = []
    for map_id, group in train_pairs.groupby("low_mag_id"):
        if len(map_ids) >= args.max_maps:
            break
        feat_map, gray = load_or_extract_dense(extractor, group.iloc[0]["low_mag_path"], cache_dir)
        feat_maps.append(feat_map)
        pos_lists.append([(int(r.x_px), int(r.y_px)) for r in group.itertuples()])
        map_ids.append(map_id)

    X, y = extract_patch_dataset(feat_maps, pos_lists)
    model = train_probe(X, y, dim=X.shape[1], hidden=cfg["probe"]["hidden_dim"],
                        epochs=cfg["probe"]["epochs"], lr=cfg["probe"]["lr"])
    torch.save(model.state_dict(), out_dir / "probe.pt")
    print(f"[probe] saved to {out_dir / 'probe.pt'}")

    # evaluate on all maps (including hold-out maps)
    results = {}
    for map_id, group in pairs.groupby("low_mag_id"):
        if len(results) >= args.max_maps:
            break
        feat_map, gray = load_or_extract_dense(extractor, group.iloc[0]["low_mag_path"], cache_dir)
        score = probe_score_map(model, feat_map)
        # probe score is 0-1 probability, convert to centered score for thresholding
        score_centered = (score - 0.5) * 2
        dets = find_peaks(score_centered, top_k=cfg["detection"]["top_k"],
                          min_distance_px=cfg["detection"]["nms_min_distance_px"],
                          threshold=0.0)
        hold_pts = [(int(r.x_px), int(r.y_px)) for r in holdout_pairs[holdout_pairs.low_mag_id == map_id].itertuples()]
        h, w = gray.shape
        px_size = float(group.iloc[0].get("low_mag_pixel_size_nm", cfg["scale"]["low_mag_pixel_size_nm"]))
        detections_to_csv(dets, out_dir / f"probe_detections_{map_id}.csv", h, w, px_size,
                          cfg["tfs"]["map_center_stage_x_um"], cfg["tfs"]["map_center_stage_y_um"],
                          y_flip=cfg["tfs"].get("y_flip", True))
        if hold_pts:
            results[map_id] = (dets, hold_pts)
    evaluate_all(results)


if __name__ == "__main__":
    main()
