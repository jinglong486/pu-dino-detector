# PU DINO Detector — feature finder in low-mag electron micrographs

One model for *various* features, no manual bounding boxes.
Uses natural weak labels: wherever a high-mag image was taken, that spot in the low-mag map was interesting.

This is Positive-Unlabeled (PU) learning on real paired data: high-mag selections are reliable positives, but unselected areas are *unlabeled*, not confirmed background — so unselected real features are never learned as background.

If low-mag maps are synthesized from high-mag images with known paste locations and known clean backgrounds, that path is no longer PU. It is fully supervised: positives and background are both known by construction. PU applies to real data; synthetic training is supervised, with PU-aware evaluation (recall@K) still used on real maps.

**Public data only.** This repo is built and evaluated on public data, so it can be cloned and run anywhere. No proprietary or company data is included. Public data is pilot / testing only, to prove the concept and workflow. Its background does not need to match production.

## Public data

**Cross-section bench (target domain).** The production target is semiconductor TEM cross-sections, for which no public dataset exists. `bench/` renders procedural tilted-cut lamellae (FinFET, GAA, planar) at ~13kx and ~88kx, with diffraction contrast (bend contours, thickness fringes, grain contrast) and exact labels for where fins/sheets are cleanly imageable. `python bench/xsection_bench.py --out bench_out` renders all 216 scenario combinations. See `bench/README.md`. The bio EM data below tests the general machinery only.


- **Primary — MitoEM** (Wei et al., MICCAI 2020): annotated mitochondria instance segmentation, human + rat cortex, 500 publicly labelled 4096×4096 slices per subset, CC BY 4.0. A subset of annotated mitochondria are the reliable positives; the rest are unlabeled; recall@K is measured against held-out labels. https://huggingface.co/datasets/MedOtter/MitoEM
- **Second — TEM virus dataset** (Matuszewski & Sintorn 2021): true TEM images of 9 virus types. https://zenodo.org/records/7025602
- **Unlabeled pools — Warwick TEM** (17,266 experimental TEM images, CC BY, https://github.com/Jeffrey-Ede/datasets) and **CEM500K** (500k cellular EM images, CC0, EMPIAR-10592).

**Low-mag is simulated honestly:** high-res public images are downsampled to simulate low-mag views. That simulation is stated here, not presented as real low-mag/high-mag pairs. In the synthetic path, low-mag maps are built from downsampled high-mag features pasted onto generated backgrounds, with known locations, so training labels are known.

## Idea in 30 seconds

```
low-mag map (e.g. 500x)  +  high-mag images taken from it (e.g. 20kx)
        |                              |
        v                              v
  background patches          positive prototypes
  (random, away from           (DINO features, downsampled
   high-mag spots)             to low-mag scale, clustered)
        |                              |
        +------ DINOv2 ViT-L/14 -------+
                      |
              heatmap = sim(pos) - sim(bg)
                      |
              peaks -> (x, y, score) in low-mag pixel coordinates
```

* **No per-feature YOLO.** One "interestingness" score. Feature *type* comes free from clustering the high-mag prototypes (cluster 0, 1, 2...).
* **No labeling.** Positive = inside a high-mag footprint. Negative = elsewhere.
* **Scale is the trap.** A feature at 20kx looks nothing like it at 500x. We downsample high-mag to low-mag pixel size *before* extracting DINO features, so matching happens at the same physical scale.

## With 10k+ images, do this differently than a small pilot

You have enough data that frozen DINO is only Step 1:

1. **Step 1 — frozen DINO baseline (1-2 days):** `run_baseline.py`. Prototype matching only. If recall@20 on held-out high-mag spots is >50%, ship this.
2. **Step 2 — probe (week 1):** `run_probe.py`. Train a tiny MLP on frozen DINO patch embeddings. Positives = patches inside high-mag boxes, negatives = random + hard negatives (grid bars, holes, ice). Retrains in minutes.
3. **Step 3 — domain adaptation (week 2-3, now feasible):** fine-tune DINOv2 last 2 blocks with LoRA on 10k unlabeled TEM crops using DINO self-distillation or MAE. Only do this if Step 1/2 fires on contamination / carbon edges instead of real features. See `src/finetune_dino.py` stub.
4. **Step 4 — active learning loop:** every new high-mag you add becomes a new prototype automatically. Export detections as CSV, re-run.

## Folder layout

```
data/
  pairs.csv            # one row per high-mag image (see example)
  low_mag/             # .tif / .png / .dm4 converted to tif
  high_mag/
src/
  preprocess.py        # TEM -> DINO-ready tensor, tiling
  dino.py              # frozen DINOv2 extractor, dense patch features, caching
  prototypes.py        # prototype bank, clustering, FAISS index
  detect.py            # heatmap + NMS -> detections
  train_probe.py       # weak-supervised MLP probe
  evaluate.py          # recall@K on held-out high-mag spots (no labels needed)
  export.py            # detections -> CSV (x_px, y_px, score, cluster)
  finetune_dino.py     # LoRA DINO fine-tune stub for 10k+ unlabeled
bench/
  xsection_bench.py    # procedural tilted-cut cross-sections with exact good-interval labels
  README.md
synthesis/
  tem_low_mag_synthesis_pipeline.py  # generate low-mag maps from high-mag
  tem_unet_harmonizer.py             # self-supervised harmonizer (optional)
  tem_high_mag_to_low_mag_detection_strategy.md
  README.md
run_baseline.py
run_probe.py
config.yaml
```

## Data format

`data/pairs.csv`:
```csv
low_mag_id,low_mag_path,high_mag_path,x_px,y_px,low_mag_pixel_size_nm,low_mag_mag,high_mag_mag
map001,data/low_mag/map001.tif,data/high_mag/map001_a.tif,1234,876,12.5,500,20000
map001,data/low_mag/map001.tif,data/high_mag/map001_b.tif,2100,1500,12.5,500,20000
```

* `x_px, y_px`: center of the high-mag acquisition *in low-mag pixel coordinates*, from the paired acquisition log or from synthesis (known paste location).
* If you don't have coordinates yet for old data, you can still run Step 1 in "discovery" mode: cluster high-mag prototypes and match them, then manually verify top hits. Coordinates just make evaluation honest.

TEM files: convert .dm4 / .ser to 16-bit .tif first (e.g. with HyperSpy / DigitalMicrograph export). Keep original bit depth, do not JPEG.

## Quickstart

```bash
pip install -r requirements.txt
# 1. download the public data above and build data/pairs.csv (see data/pairs_example.csv)
# 2. edit config.yaml: paths, mag ratio, model
python run_baseline.py --config config.yaml --max_maps 50 --split holdout  # 80% train / 20% hold-out; use --split none to train on all pairs
# outputs: outputs/heatmap_map001.png, outputs/detections.csv, outputs/metrics.json

# 3. if baseline is promising, train probe:
python run_probe.py --config config.yaml
```

## Outputs

Detections are written as CSV with `x_px, y_px, score, cluster`, in low-mag pixel coordinates. See `src/export.py: detections_to_csv()`.

## Key hyperparameters (config.yaml)

* `model: facebook/dinov2-large` — ViT-L/14, 1024-d patch features. ViT-B is faster for prototyping, ViT-L is better for fine detail.
* `input_size: 518` — DINO native. Tile low-mag with 50% overlap.
* `mag_ratio`: high_mag / low_mag, e.g. 40. Used to downsample high-mag.
* `n_clusters: 8` — start with 8 discovered feature types, adjust after looking at cluster montages.
* `n_background_prototypes: 512` — sample from low-mag away from positives.
* `top_k: 20` — detections per map for human review.

## Evaluation without labels

Hold out 20% of high-mag spots before building prototypes. Metric is recall@K: is the true spot within R pixels of a top-K peak? R = high-mag footprint radius in low-mag pixels. Also look at precision@10 by eye — top 10 should be mostly real.

Hard negatives that will hurt you: grid bars, carbon holes, ice contamination, thick carbon edges. Sample them explicitly as background. If your heatmap lights up holes, add more hole patches to the background bank.

## What to do next

1. Run baseline on 20-50 maps first, not all 10k. Look at heatmaps.
2. If scale mismatch is the main failure, check your mag ratio / pixel size calibration first — it's usually a metadata bug, not a model bug.
3. Send me a sample pair (one low-mag + 2-3 high-mag + pairs.csv row) and I can debug the heatmap with you.
