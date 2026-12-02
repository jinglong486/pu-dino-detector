"""Domain adaptation stub — only needed if frozen DINO fails.

With tens of thousands of unlabeled TEM images you CAN do this:
fine-tune DINOv2 last 2 blocks with LoRA using self-distillation
(DINO loss) or MAE reconstruction on TEM crops.

This is a stub / starting point, not a full trainer. Do Step 1-2
first. If your heatmaps fire on ice / holes / carbon edges,
come back here.

Approach:
  1. Sample 10k random 518px crops from low-mag + high-mag images.
  2. Use facebook/dinov2-large as teacher (frozen) + student (LoRA).
  3. DINO loss: student sees small crops, teacher sees global crop,
     match distributions. Or simpler: MAE — mask 75% patches, reconstruct.
  4. Train 10-20 epochs on 1 GPU, then re-run prototypes.py with
     the adapted backbone.

Libraries to use: peft (LoRA), transformers, or the official
facebookresearch/dinov2 training code. Do NOT full-fine-tune
ViT-L on a small TEM set — it will catastrophically forget.
Keep LR 1e-5 to 5e-5, LoRA r=8-16, only last 2 blocks.
"""
# TODO: implement when frozen baseline shows domain gap.
# See README Step 3 for when to trigger this.
print("finetune_dino.py is a stub — run run_baseline.py first.")
