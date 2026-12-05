# High-Mag to Low-Mag Object Detection in TEM Cross-Sections

## 1. Problem Overview
Training an object detector exclusively on **high-magnification (high-mag)** zoomed-in TEM images and running inference on **low-magnification (low-mag)** zoomed-out overviews introduces two major domain gaps:
1. **Scale Gap:** Features (e.g., semiconductor fins, gates, STI) shrink significantly in pixel dimensions.
2. **Context & Noise Gap:** Low-mag overviews contain wide-FOV backgrounds (bright vacuum/Pt-C cap, dark Si substrate), thickness wedges, diffraction contrast/bend contours, and lower signal-to-noise ratios.

Because semiconductor TEM cross-sections follow a strict **vertical stack** (vacuum/cap $\rightarrow$ active device band $\rightarrow$ Si substrate) and **horizontal periodicity**, you do not need "pure" blank backgrounds to synthesize realistic training data.

---

## 2. Core Pipeline Strategies

### A. Horizon-Aligned Synthesis (Copy-Paste + Stitching + Padding)
Instead of isolating individual fins/gates onto blank backgrounds, treat the entire high-mag field of view as a horizontal building block:
* **Exact Scale Downsampling:** Downsample high-mag images using the exact physical pixel-size ratio ($\text{scale} = \frac{\text{high\_mag nm/px}}{\text{low\_mag nm/px}}$) with `cv2.INTER_AREA` to avoid aliasing on periodic structures.
* **Horizontal Stitching:** Sample different high-mag images (with random horizontal flips) and stitch them side-by-side using linear alpha feathering along the vertical seams.
* **Vertical Padding:** Extend the top with bright vacuum/cap and the bottom with dark Si substrate—either by reflecting/blurring the strip edges or by sampling real crops from unlabeled low-mag overviews.
* **Low-Mag TEM Degradation:** Apply mild 2D low-frequency illumination/thickness gradients, slight Gaussian blur, and additive shot/read noise.
* *Implementation:* Provided in the companion script `tem_low_mag_synthesis_pipeline.py`.

### B. Tiled Inference & Interface-Band Pre-Filtering
* **Interface-Band Cropping:** In low-mag overviews, 70–80% of the image is empty vacuum or deep Si substrate. Use a vertical intensity profile to locate the bright-to-dark transition zone and crop only the active device band before running detection.
* **Tiled Inference (SAHI):** Never resize a full low-mag overview directly to a small detector input (e.g., $640 \times 640$). Slice the cropped band into overlapping native-resolution tiles (20–25% overlap) using **SAHI** (Slicing Aided Hyper Inference) and merge predictions via NMS or Weighted Boxes Fusion (WBF).

### C. Adaptation with Unlabeled Low-Mag Overviews
* **Scale-Matched Dense Feature Matching:** Downsample high-mag reference crops to the low-mag `nm/pixel` scale, extract dense patch embeddings with a frozen backbone (**DINOv2** / **DINOv3**), and compute cosine similarity heatmaps across the low-mag overview to generate initial pseudo-labels.
* **Pseudo-Labeling & Hard-Negative Mining:** Run your synthetic-trained model on unlabeled low-mag tiles, retain high-confidence predictions as pseudo-labels, and include background-only low-mag tiles during retraining to suppress false positives.

---

## 3. Combining Copy-Paste with Generative Models for Realistic Backgrounds

To preserve exact geometric fidelity of your labeled high-mag features while generating authentic low-mag backgrounds, you can combine copy-paste with a generative model in three ways:

1. **Copy-Paste First $\rightarrow$ Vertical-Only Outpainting:**
   * Place your stitched high-mag strip across the full width of the canvas, freeze it with a binary mask, and outpaint *only* the top (vacuum/cap) and bottom (Si substrate) regions using **LaMa** or **FLUX.1 Fill [dev] + LoRA**.
   * *Why vertical-only?* Leaving empty horizontal space next to periodic fins causes outpainters to hallucinate extra unlabeled fins, creating false negatives during detector training.
2. **Generate Background $\rightarrow$ Copy-Paste $\rightarrow$ Harmonize:**
   * Generate feature-free backgrounds (e.g., **StyleGAN2-ADA** or real low-mag crops), paste downsampled high-mag crops, and run an unpaired translation model (**CUT** / **SinCUT**) to blend seams and match low-mag contrast/noise.
3. **Self-Supervised 2D UNet Harmonizer (Easiest to Build):**
   * Take real unlabeled low-mag TEM patches, artificially corrupt random rectangular or horizontal-band regions (brightness/contrast shifts, gamma, sharpening/blur, and shot-noise changes) to simulate pasted high-mag crops, and train a 2D UNet (`[corrupted_image, binary_mask]` $\rightarrow$ `original_image`) to seamlessly harmonize pasted crops without altering object geometry.
   * *Implementation:* Provided in the companion script `tem_unet_harmonizer.py`.

---

## 4. Data Requirements (Real Low-Mag Images Needed)

| Option | Minimum Real Low-Mag Images | Sweet Spot | Notes |
| :--- | :--- | :--- | :--- |
| **OpenCV Stitching + Real Background Crops** *(No ML)* | **1–5** | **5–15** | Zero overfitting risk; seams may look slightly artificial. |
| **Self-Supervised 2D UNet Harmonizer** | **10–20** | **30–50** | Random patches + synthetic corruptions yield thousands of training pairs. |
| **FLUX.1 Fill / SDXL Outpainting + LoRA** | **10–15** | **20–50** | Pretrained weights handle structure; LoRA learns TEM contrast/noise. |
| **LaMa (Fine-tuned from Pretrained)** | **30–50** | **100–200** | Fast Fourier Convolutions excel at periodic structures; from scratch needs 1,000+. |
| **CUT / SinCUT (Unpaired Translation)** | **50–100** *(1+ for SinCUT)* | **200–500** | Patchwise contrastive loss preserves bounding box alignment. |
| **StyleGAN2-ADA / DDPM (Background Generator)** | **200–300** *(transfer learning)* | **1,000+** | Prone to mode collapse/memorization below a few hundred images. |

### Rule of Thumb
* **$< 15$ low-mag images:** Use `tem_low_mag_synthesis_pipeline.py` with real vacuum/substrate crops, optionally paired with `tem_unet_harmonizer.py` or **SinCUT**.
* **$15\text{--}50$ low-mag images:** Train `tem_unet_harmonizer.py` or a **FLUX.1 Fill / SDXL LoRA** for vertical outpainting.
* **$100+$ low-mag images:** Fine-tune **LaMa** (vertical outpainting) or train **CUT** on crops.

---

## 5. Open-Source Repositories & Frameworks

| Method | Pretrained or Scratch? | Repository / Docs | TEM Usage Notes |
| :--- | :--- | :--- | :--- |
| **2D UNet Harmonizer (DIY)** | Pretrained encoder (`imagenet`) | [qubvel-org/segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) | Instantiate UNet with `in_channels=2` (`[gray_img, mask]`) and `classes=1`. |
| **SSH (Self-Supervised Harmonization)** | Pretrained weights available | [VITA-Group/SSHarmonization](https://github.com/vita-group/ssharmonization) | Ready-made ICCV 2021 self-supervised harmonization framework. |
| **FLUX.1 Fill [dev]** | Pretrained (fine-tune via LoRA) | [huggingface/diffusers (`FluxFillPipeline`)](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux/pipeline_flux_fill.py) | Official `diffusers` pipeline for masked inpainting/outpainting. |
| **LaMa (Large Mask Inpainting)** | Pretrained (`big-lama` weights) | [advimman/lama](https://github.com/advimman/lama) | Generalizes well to high-res (~2k) periodic structures; fast inference. |
| **CUT / SinCUT** | Train from scratch (fast) | [taesungp/contrastive-unpaired-translation](https://github.com/taesungp/contrastive-unpaired-translation) | Supports `--model sincut` for single-image domain translation. |
| **StyleGAN2-ADA** | Transfer learning from `.pkl` | [NVlabs/stylegan2-ada-pytorch](https://github.com/NVlabs/stylegan2-ada-pytorch) | Designed for limited-data GAN training via Adaptive Discriminator Augmentation. |

---

## 6. Companion Scripts & Usage

### 6.1 Horizon-Aligned Synthesis (`tem_low_mag_synthesis_pipeline.py`)
Generates synthetic low-mag TEM overviews from high-mag images (with optional matching YOLO `.txt` label files) via scale-matched downsampling, horizontal feathered stitching, vertical vacuum/substrate padding, and TEM degradation.

```bash
python tem_low_mag_synthesis_pipeline.py \
  --input ./high_mag_images \
  --output ./synthetic_low_mag \
  --count 20 \
  --scale 0.35 \
  --tiles 4 \
  --pad-top 120 \
  --pad-bottom 180
```

### 6.2 Self-Supervised 2D UNet Harmonizer (`tem_unet_harmonizer.py`)
A standalone PyTorch training and inference script built on `segmentation_models_pytorch` (`smp.Unet` with a pretrained ImageNet encoder and `in_channels=2` for `[grayscale_image, binary_mask]`).

**Key Components:**
* **Self-Supervised Corruption (`SelfSupervisedTEMHarmonizerDataset`):** Samples random $512 \times 512$ crops from unlabeled real low-mag TEM overviews (8-bit or 16-bit), generates either full-width horizontal band masks or rectangular crop masks, and corrupts only the masked region with random brightness/contrast, gamma, sharpening/blur, and shot-noise shifts.
* **Seam-Gated Residual UNet (`TEMHarmonizerNet`):** Predicts a residual correction gated by a slightly dilated mask (`--seam-dilate 9`) so the network blends across the paste seam while leaving distant background pixels untouched.
* **Edge-Preserving Loss (`HarmonizationLoss`):** Combines mask-weighted $L_1$, seam-band $L_1$, and Sobel gradient consistency loss to prevent over-smoothing of fine semiconductor edges (fins/gates).
* **Training Utilities:** Mixed-precision training (`torch.amp`), `AdamW` with cosine LR decay, and side-by-side `[corrupted | harmonized | ground_truth]` preview grids saved under `previews/`.

**Dependencies:**
```bash
pip install torch torchvision segmentation-models-pytorch opencv-python numpy
```

**1. Train on unlabeled real low-mag TEM overviews:**
```bash
python tem_unet_harmonizer.py train \
  --data-dir ./real_low_mag \
  --out-dir ./runs/harmonizer \
  --encoder resnet34 \
  --patch-size 512 \
  --epochs 80 \
  --batch-size 8
```

**2. Harmonize a copy-pasted composite (using a binary mask or a horizontal `--band y0 y1`):**
```bash
# Using a binary mask (255 = pasted region)
python tem_unet_harmonizer.py infer \
  --checkpoint ./runs/harmonizer/best_harmonizer.pt \
  --image ./synthetic_low_mag/syn_lowmag_0000.png \
  --mask ./synthetic_low_mag/syn_lowmag_0000_mask.png \
  --output ./synthetic_low_mag/syn_lowmag_0000_harmonized.png

# Or directly specifying a horizontal stitched strip (e.g., rows 120 to 260)
python tem_unet_harmonizer.py infer \
  --checkpoint ./runs/harmonizer/best_harmonizer.pt \
  --image ./synthetic_low_mag/syn_lowmag_0000.png \
  --band 120 260 \
  --output ./synthetic_low_mag/syn_lowmag_0000_harmonized.png
```