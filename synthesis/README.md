# Synthesis — generate low-mag maps from high-mag

Track B of the dual-track plan. Track A (PU on real paired data) is kept in parallel; this folder is the generative path, which may fail and fall back to Track A.

Public data here is pilot / testing only, to prove concept and workflow. Its background does not need to match production.

## Files

- `tem_high_mag_to_low_mag_detection_strategy.md` — strategy, data requirements, and method table. The synthesis script name in it is `tem_low_mag_synthesis_pipeline.py`.
- `tem_low_mag_synthesis_pipeline.py` — downsample high-mag by exact pixel-size ratio (`cv2.INTER_AREA`), stitch tiles horizontally with feathering, pad top/bottom, apply low-mag degradation (gradient, blur, noise). Carries YOLO boxes through. Inputs are high-mag images with optional YOLO `.txt` labels.
- `tem_unet_harmonizer.py` — self-supervised 2D UNet harmonizer, trained on unlabeled real low-mag patches by corrupting masked regions and learning to restore them. Optional; use it when you have 10–20 real low-mag images.

## Usage

Generate synthetic low-mag maps:

```bash
python synthesis/tem_low_mag_synthesis_pipeline.py \
  --input ./high_mag_images \
  --output ./synthetic_low_mag \
  --count 20 \
  --scale 0.35 \
  --tiles 4 \
  --pad-top 120 \
  --pad-bottom 180 \
  --top-tex ./real_low_mag/vacuum_crop.png \
  --bot-tex ./real_low_mag/substrate_crop.png
```

For pilot data with no semiconductor stack, set `--pad-top 0 --pad-bottom 0` or pass background crops from the pilot pool instead. `--top-tex` / `--bot-tex` are optional; without them the script reflects edge strips.

Train the harmonizer on real low-mag (10–20 minimum, 30–50 sweet spot):

```bash
python synthesis/tem_unet_harmonizer.py train \
  --data-dir ./real_low_mag \
  --out-dir ./runs/harmonizer \
  --encoder resnet34 \
  --patch-size 512 \
  --epochs 80 \
  --batch-size 8
```

Harmonize a composite:

```bash
python synthesis/tem_unet_harmonizer.py infer \
  --checkpoint ./runs/harmonizer/best_harmonizer.pt \
  --image ./synthetic_low_mag/syn_lowmag_0000.png \
  --band 120 260 \
  --output ./synthetic_low_mag/syn_lowmag_0000_harmonized.png
```

## How it feeds the detector

Synthetic maps become `data/low_mag/`. Each YOLO box center becomes a `pairs.csv` row (`x_px, y_px` in synthetic low-mag coordinates). Prototypes still come from the original high-mag archive via `run_baseline.py` / `run_probe.py`.

Training on synthetic data is supervised: positives and background are both known by construction. Evaluation is two-tier: synthetic held-out (full recall + precision) and real held-out (recall@K only).

## Data needed

| Option | Real low-mag minimum | Sweet spot |
| :--- | :--- | :--- |
| OpenCV stitching + real background crops | 1–5 | 5–15 |
| UNet harmonizer | 10–20 | 30–50 |
| FLUX.1 Fill / SDXL outpainting + LoRA | 10–15 | 20–50 |
| LaMa fine-tuned | 30–50 | 100–200 |
| CUT / SinCUT | 50–100 (1+ for SinCUT) | 200–500 |
| StyleGAN2-ADA / DDPM background generator | 200–300 | 1,000+ |

## Dependencies

```bash
pip install opencv-python numpy
pip install torch torchvision segmentation-models-pytorch opencv-python numpy  # harmonizer only
```
