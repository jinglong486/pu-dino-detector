"""Step 1: frozen DINO prototype matching baseline.

Usage:
  python run_baseline.py --config config.yaml

Outputs in outputs/:
  detections.csv per map, heatmap pngs, metrics.json
  prototype_bank.npz
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from src.preprocess import load_tem, simulate_lowmag_view
from src.dino import DinoExtractor, load_or_extract_dense
from src.prototypes import build_prototype_bank, sample_background_patches, score_map
from src.detect import find_peaks, attach_cluster, upsample_score
from src.evaluate import evaluate_all
from src.tfs_export import detections_to_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--max_maps", type=int, default=50, help="start small, not all 10k")
    ap.add_argument("--split", default="holdout", choices=["holdout", "none"],
                    help="holdout: train on 80%%, test on 20%% (default). "
                         "none: train on all pairs, no hold-out eval.")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.split == "none":
        cfg["data"]["holdout_frac"] = 0.0
    out_dir = Path(cfg["outputs"]["dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cfg["outputs"].get("cache_dir", "outputs/cache"))
    if cfg["outputs"].get("save_feature_cache"):
        cache_dir.mkdir(parents=True, exist_ok=True)
    else:
        cache_dir = None

    pairs = pd.read_csv(cfg["data"]["pairs_csv"])
    print(f"[main] {len(pairs)} high-mag pairs, {pairs['low_mag_id'].nunique()} maps")

    # Hold-out split by high-mag row
    rng = np.random.default_rng(cfg["data"].get("seed", 0))
    is_holdout = rng.random(len(pairs)) < cfg["data"].get("holdout_frac", 0.2)
    train_pairs = pairs[~is_holdout]
    holdout_pairs = pairs[is_holdout]
    print(f"[main] train {len(train_pairs)} / holdout {len(holdout_pairs)}")

    extractor = DinoExtractor(cfg["model"]["name"], device=cfg["model"].get("device"))

    # --- Build positive prototypes ---
    pos_feats = []
    for _, row in train_pairs.iterrows():
        high = load_tem(row["high_mag_path"])
        mag_ratio = float(row.get("high_mag_mag", 20000) / row.get("low_mag_mag", 500)) \
            if "high_mag_mag" in row and "low_mag_mag" in row else cfg["scale"]["mag_ratio"]
        lowmag_view = simulate_lowmag_view(high, mag_ratio)
        feat = extractor.extract_pooled(lowmag_view)
        pos_feats.append(feat)
        print(f"[proto] {row['high_mag_path']} -> pooled {feat.shape}")
    pos_feats = np.stack(pos_feats)
    bank = build_prototype_bank(pos_feats, n_clusters=cfg["prototypes"]["n_clusters"])
    print(f"[proto] {len(pos_feats)} prototypes -> {bank['n_clusters']} clusters")
    np.savez(out_dir / "prototype_bank.npz", centers=bank["centers"],
             prototypes=bank["prototypes"], labels=bank["labels"])

    # --- Detect per map ---
    results = {}
    for map_id, group in pairs.groupby("low_mag_id"):
        if len(results) >= args.max_maps:
            break
        low_path = group.iloc[0]["low_mag_path"]
        print(f"\n[detect] {map_id}: {low_path}")
        feat_map, gray = load_or_extract_dense(extractor, low_path, cache_dir)

        train_pts = [(int(r.x_px), int(r.y_px)) for r in train_pairs[train_pairs.low_mag_id == map_id].itertuples()]
        hold_pts = [(int(r.x_px), int(r.y_px)) for r in holdout_pairs[holdout_pairs.low_mag_id == map_id].itertuples()]

        bg = sample_background_patches(feat_map, train_pts,
                                       n_samples=cfg["prototypes"]["n_background_prototypes"],
                                       min_distance_px=cfg["prototypes"]["background_min_distance_px"])
        score, best_cluster = score_map(feat_map, bank["centers"], bg)
        dets = find_peaks(score, top_k=cfg["detection"]["top_k"],
                          min_distance_px=cfg["detection"]["nms_min_distance_px"],
                          threshold=cfg["detection"]["score_threshold"])
        dets = attach_cluster(dets, best_cluster)

        # save
        h, w = gray.shape
        px_size = float(group.iloc[0].get("low_mag_pixel_size_nm", cfg["scale"]["low_mag_pixel_size_nm"]))
        detections_to_csv(dets, out_dir / f"detections_{map_id}.csv", h, w, px_size,
                          cfg["tfs"]["map_center_stage_x_um"], cfg["tfs"]["map_center_stage_y_um"],
                          y_flip=cfg["tfs"].get("y_flip", True))
        if cfg["outputs"].get("save_heatmaps"):
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            heat = upsample_score(score, h, w)
            plt.figure(figsize=(10, 10))
            plt.imshow(gray, cmap="gray"); plt.imshow(heat, cmap="jet", alpha=0.4)
            for d in dets:
                plt.plot(d["x_px"], d["y_px"], "wo", markersize=6, markerfacecolor="none")
            for tx, ty in hold_pts:
                plt.plot(tx, ty, "gx", markersize=10)
            plt.title(f"{map_id} — white: detections, green x: held-out truth")
            plt.savefig(out_dir / f"heatmap_{map_id}.png", dpi=150)
            plt.close()

        if hold_pts:
            results[map_id] = (dets, hold_pts)

    mean_r = evaluate_all(results) if results else 0.0
    json.dump({"mean_recall_at_20": mean_r, "n_maps": len(results)},
              open(out_dir / "metrics.json", "w"), indent=2)
    print(f"\nDone. Mean recall@20 = {mean_r:.3f}. See {out_dir}/")


if __name__ == "__main__":
    main()
