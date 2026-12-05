"""Self-Supervised 2D UNet Harmonizer for High-Mag -> Low-Mag TEM Copy-Paste.

Trains a pretrained-encoder UNet (via segmentation_models_pytorch) purely on
unlabeled real low-mag TEM overviews by synthetically corrupting random masked
regions (contrast, brightness, gamma, sharpness, and noise-floor mismatch) and
learning to restore seamless low-mag TEM appearance.

Dependencies:
    pip install torch torchvision segmentation-models-pytorch opencv-python numpy

Usage:
    # 1. Train on a folder of unlabeled real low-mag TEM overviews
    python tem_unet_harmonizer.py train \
        --data-dir ./real_low_mag \
        --out-dir ./runs/harmonizer \
        --encoder resnet34 \
        --patch-size 512 \
        --epochs 80 \
        --batch-size 8

    # 2. Harmonize a copy-pasted composite using a binary mask (255 = pasted region)
    python tem_unet_harmonizer.py infer \
        --checkpoint ./runs/harmonizer/best_harmonizer.pt \
        --image ./synthetic_low_mag/syn_lowmag_0000.png \
        --mask ./synthetic_low_mag/syn_lowmag_0000_mask.png \
        --output ./synthetic_low_mag/syn_lowmag_0000_harmonized.png

    # 3. Or specify a horizontal strip band directly (y0 y1 in pixels)
    python tem_unet_harmonizer.py infer \
        --checkpoint ./runs/harmonizer/best_harmonizer.pt \
        --image ./synthetic_low_mag/syn_lowmag_0000.png \
        --band 120 260 \
        --output ./synthetic_low_mag/syn_lowmag_0000_harmonized.png
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    import segmentation_models_pytorch as smp
except ImportError as exc:
    raise ImportError(
        "segmentation_models_pytorch is required. Install with: "
        "pip install segmentation-models-pytorch"
    ) from exc


IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def list_images(directory: Path) -> List[Path]:
    paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not paths:
        raise FileNotFoundError(f"No images found under {directory}")
    return paths


def read_grayscale_float(path: Path) -> np.ndarray:
    """Reads an 8-bit or 16-bit TEM image as float32 normalized to [0, 1]."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint16:
        lo, hi = np.percentile(img, (0.5, 99.5))
        img = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    else:
        img = img.astype(np.float32) / 255.0
    return img


def generate_random_paste_mask(h: int, w: int) -> np.ndarray:
    """Generates a binary mask mimicking either a full-width strip or local crop."""
    mask = np.zeros((h, w), dtype=np.float32)
    mode = random.random()

    if mode < 0.5:
        # Full-width horizontal device band (matches stitched TEM strips)
        band_h = random.randint(max(32, h // 6), max(48, int(h * 0.55)))
        y0 = random.randint(0, h - band_h)
        mask[y0 : y0 + band_h, :] = 1.0
    else:
        # One or two rectangular pasted regions (matches isolated fin/gate crops)
        num_boxes = random.choice([1, 1, 2])
        for _ in range(num_boxes):
            bh = random.randint(max(32, h // 8), max(48, int(h * 0.6)))
            bw = random.randint(max(32, w // 8), max(48, int(w * 0.7)))
            y0 = random.randint(0, h - bh)
            x0 = random.randint(0, w - bw)
            mask[y0 : y0 + bh, x0 : x0 + bw] = 1.0

    return mask


def corrupt_masked_region(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Synthetically corrupts the masked region to simulate high-mag paste mismatch."""
    region = img.copy()

    # 1. Brightness & contrast shift
    alpha = random.uniform(0.65, 1.40)
    beta = random.uniform(-0.18, 0.18)
    mean_val = float(region[mask > 0.5].mean()) if np.any(mask > 0.5) else 0.5
    region = (region - mean_val) * alpha + mean_val + beta
    region = np.clip(region, 0.0, 1.0)

    # 2. Gamma / nonlinear tone-curve mismatch
    if random.random() < 0.7:
        gamma = random.uniform(0.75, 1.35)
        region = np.power(np.clip(region, 1e-6, 1.0), gamma)

    # 3. Sharpness mismatch (high-mag crops are often crisper than low-mag)
    sharp_mode = random.random()
    if sharp_mode < 0.55:
        blurred = cv2.GaussianBlur(region, (0, 0), sigmaX=random.uniform(0.8, 2.0))
        amount = random.uniform(0.3, 1.2)
        region = np.clip(region + amount * (region - blurred), 0.0, 1.0)
    elif sharp_mode < 0.8:
        region = cv2.GaussianBlur(region, (0, 0), sigmaX=random.uniform(0.4, 1.2))

    # 4. Noise-floor mismatch (different shot/read noise or cleaner downsampled crop)
    if random.random() < 0.75:
        noise_std = random.uniform(0.005, 0.035)
        region = np.clip(
            region + np.random.normal(0.0, noise_std, region.shape).astype(np.float32),
            0.0,
            1.0,
        )

    # Optional slight feathering of the paste boundary so the model handles both
    # hard seams and feathered OpenCV blends
    if random.random() < 0.4:
        k = random.choice([3, 5, 7])
        blend_mask = cv2.GaussianBlur(mask, (k, k), 0)
    else:
        blend_mask = mask

    corrupted = img * (1.0 - blend_mask) + region * blend_mask
    return np.clip(corrupted, 0.0, 1.0).astype(np.float32)


class SelfSupervisedTEMHarmonizerDataset(Dataset):
    """Samples random patches from unlabeled low-mag TEM images and corrupts a mask."""

    def __init__(
        self,
        image_paths: List[Path],
        patch_size: int = 512,
        samples_per_epoch: int = 800,
    ) -> None:
        self.images = [read_grayscale_float(p) for p in image_paths]
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _random_crop(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape
        ps = self.patch_size
        if h < ps or w < ps:
            pad_h = max(0, ps - h)
            pad_w = max(0, ps - w)
            img = cv2.copyMakeBorder(
                img, 0, pad_h, 0, pad_w, borderType=cv2.BORDER_REFLECT_101
            )
            h, w = img.shape
        y0 = random.randint(0, h - ps)
        x0 = random.randint(0, w - ps)
        crop = img[y0 : y0 + ps, x0 : x0 + ps]

        # Horizontal flip preserves vertical TEM stack (vacuum top, Si bottom)
        if random.random() < 0.5:
            crop = np.ascontiguousarray(crop[:, ::-1])
        return crop

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_img = self.images[idx % len(self.images)]
        clean = self._random_crop(base_img)
        mask = generate_random_paste_mask(self.patch_size, self.patch_size)
        corrupted = corrupt_masked_region(clean, mask)

        inp = np.stack([corrupted, mask], axis=0)  # (2, H, W)
        target = clean[None, :, :]  # (1, H, W)
        mask_t = mask[None, :, :]  # (1, H, W)
        return (
            torch.from_numpy(inp),
            torch.from_numpy(target),
            torch.from_numpy(mask_t),
        )


class TEMHarmonizerNet(nn.Module):
    """Residual UNet harmonizer with a dilated mask gate to protect far background."""

    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: Optional[str] = "imagenet",
        seam_dilate_px: int = 9,
    ) -> None:
        super().__init__()
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=2,
            classes=1,
            activation=None,
        )
        self.seam_dilate_px = seam_dilate_px

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        corrupted = x[:, 0:1]
        mask = x[:, 1:2]
        delta = torch.tanh(self.unet(x))

        # Dilate mask slightly so the network can blend right across the seam
        # while keeping distant unmasked background pixels untouched.
        if self.seam_dilate_px > 0:
            k = 2 * self.seam_dilate_px + 1
            gate = F.max_pool2d(mask, kernel_size=k, stride=1, padding=self.seam_dilate_px)
            gate = F.avg_pool2d(gate, kernel_size=5, stride=1, padding=2)
        else:
            gate = mask

        return torch.clamp(corrupted + gate * delta, 0.0, 1.0)


class HarmonizationLoss(nn.Module):
    """Combines mask-weighted L1, seam-band L1, and Sobel gradient consistency."""

    def __init__(
        self,
        fg_weight: float = 4.0,
        seam_weight: float = 6.0,
        grad_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.fg_weight = fg_weight
        self.seam_weight = seam_weight
        self.grad_weight = grad_weight

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        sobel_y = sobel_x.transpose(2, 3).contiguous()
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _gradient_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        px = F.conv2d(pred, self.sobel_x, padding=1)
        py = F.conv2d(pred, self.sobel_y, padding=1)
        tx = F.conv2d(target, self.sobel_x, padding=1)
        ty = F.conv2d(target, self.sobel_y, padding=1)
        return F.l1_loss(px, tx) + F.l1_loss(py, ty)

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        dilated = F.max_pool2d(mask, kernel_size=11, stride=1, padding=5)
        eroded = -F.max_pool2d(-mask, kernel_size=11, stride=1, padding=5)
        seam = torch.clamp(dilated - eroded, 0.0, 1.0)

        weights = 1.0 + self.fg_weight * mask + self.seam_weight * seam
        l1 = (torch.abs(pred - target) * weights).mean()
        grad = self._gradient_loss(pred, target)
        return l1 + self.grad_weight * grad


def save_preview(
    out_path: Path,
    corrupted: torch.Tensor,
    pred: torch.Tensor,
    target: torch.Tensor,
) -> None:
    """Saves a side-by-side [corrupted | harmonized | ground-truth] preview."""
    c = (corrupted[0, 0].detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    p = (pred[0, 0].detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    t = (target[0, 0].detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    grid = np.concatenate([c, p, t], axis=1)
    cv2.imwrite(str(out_path), grid)


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} | encoder={args.encoder} | patch={args.patch_size}")

    image_paths = list_images(args.data_dir)
    print(f"Found {len(image_paths)} unlabeled low-mag TEM images.")

    dataset = SelfSupervisedTEMHarmonizerDataset(
        image_paths=image_paths,
        patch_size=args.patch_size,
        samples_per_epoch=args.samples_per_epoch,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = TEMHarmonizerNet(
        encoder_name=args.encoder,
        encoder_weights=None if args.scratch else "imagenet",
        seam_dilate_px=args.seam_dilate,
    ).to(device)
    criterion = HarmonizationLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = args.out_dir / "previews"
    preview_dir.mkdir(exist_ok=True)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        last_batch = None

        for inp, target, mask in loader:
            inp = inp.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
                pred = model(inp)
                loss = criterion(pred, target, mask)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            last_batch = (inp, pred, target)

        scheduler.step()
        avg_loss = running_loss / max(1, len(loader))
        print(f"Epoch {epoch:03d}/{args.epochs:03d} | loss={avg_loss:.5f} | lr={scheduler.get_last_lr()[0]:.2e}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "encoder_name": args.encoder,
                    "seam_dilate_px": args.seam_dilate,
                    "epoch": epoch,
                    "loss": best_loss,
                },
                args.out_dir / "best_harmonizer.pt",
            )

        if last_batch is not None and (epoch == 1 or epoch % args.preview_every == 0):
            save_preview(preview_dir / f"epoch_{epoch:03d}.png", *last_batch)

    print(f"Done. Best checkpoint saved to {args.out_dir / 'best_harmonizer.pt'}")


@torch.inference_mode()
def infer(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)

    model = TEMHarmonizerNet(
        encoder_name=ckpt.get("encoder_name", "resnet34"),
        encoder_weights=None,
        seam_dilate_px=ckpt.get("seam_dilate_px", 9),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    img = read_grayscale_float(args.image)
    h, w = img.shape

    if args.mask is not None:
        mask = read_grayscale_float(args.mask)
        mask = (mask > 0.5).astype(np.float32)
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    elif args.band is not None:
        y0, y1 = args.band
        mask = np.zeros((h, w), dtype=np.float32)
        mask[max(0, y0) : min(h, y1), :] = 1.0
    else:
        raise ValueError("Provide either --mask <path> or --band <y0> <y1>.")

    # Pad to multiple of 32 for UNet encoder/decoder alignment
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    img_pad = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    mask_pad = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0.0)

    inp = np.stack([img_pad, mask_pad], axis=0)[None, :, :, :]
    inp_t = torch.from_numpy(inp).to(device)

    with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
        out_t = model(inp_t)

    out = out_t[0, 0, :h, :w].cpu().numpy()
    out_u8 = (out * 255.0).clip(0, 255).astype(np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), out_u8)
    print(f"Saved harmonized image to {args.output} ({w}x{h})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Self-Supervised 2D UNet Harmonizer for TEM Copy-Paste Synthesis."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train harmonizer on unlabeled low-mag TEM images.")
    p_train.add_argument("--data-dir", type=Path, required=True, help="Folder of real low-mag TEM images.")
    p_train.add_argument("--out-dir", type=Path, default=Path("./runs/harmonizer"), help="Output directory.")
    p_train.add_argument("--encoder", type=str, default="resnet34", help="SMP encoder backbone (e.g. resnet34, convnext_tiny).")
    p_train.add_argument("--scratch", action="store_true", help="Initialize encoder randomly instead of ImageNet.")
    p_train.add_argument("--patch-size", type=int, default=512, help="Training crop size (must be divisible by 32).")
    p_train.add_argument("--samples-per-epoch", type=int, default=800, help="Random patches sampled per epoch.")
    p_train.add_argument("--epochs", type=int, default=80)
    p_train.add_argument("--batch-size", type=int, default=8)
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--workers", type=int, default=4)
    p_train.add_argument("--seam-dilate", type=int, default=9, help="Seam dilation radius in pixels for residual gating.")
    p_train.add_argument("--preview-every", type=int, default=10, help="Save preview grid every N epochs.")

    p_infer = sub.add_parser("infer", help="Harmonize a copy-pasted synthetic low-mag TEM image.")
    p_infer.add_argument("--checkpoint", type=Path, required=True, help="Path to best_harmonizer.pt.")
    p_infer.add_argument("--image", type=Path, required=True, help="Composite low-mag TEM image.")
    p_infer.add_argument("--mask", type=Path, default=None, help="Binary mask image (white = pasted region).")
    p_infer.add_argument("--band", type=int, nargs=2, metavar=("Y0", "Y1"), default=None, help="Horizontal strip range [y0, y1].")
    p_infer.add_argument("--output", type=Path, required=True, help="Output harmonized image path.")

    return parser


if __name__ == "__main__":
    cli_args = build_parser().parse_args()
    if cli_args.command == "train":
        train(cli_args)
    else:
        infer(cli_args)
