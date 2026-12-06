"""Frozen DINOv2 extractor with dense patch features + disk cache.

With tens of thousands of images, cache features once. Re-extracting
DINO on every run is the main time sink.

Model: facebook/dinov2-large (ViT-L/14, 1024-d) via transformers.
Patch grid for 518px input: 37x37 = 1369 patches.
"""
import os
import hashlib
import numpy as np
import torch
from pathlib import Path

from .preprocess import load_tem, to_dino_tensor, tile_image


class DinoExtractor:
    def __init__(self, model_name="facebook/dinov2-large", device=None):
        from transformers import AutoModel, AutoImageProcessor
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[dino] loading {model_name} on {self.device}")
        # AutoImageProcessor is not needed if we do our own norm in preprocess,
        # but keep model loading via transformers for reproducibility.
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.patch_size = 14
        self.embed_dim = self.model.config.hidden_size

    @torch.no_grad()
    def extract_dense(self, gray_01):
        """Single image (already ~518px or any size) -> patch features.

        Returns: feats [H_patch, W_patch, D], L2-normalized.
        Input is resized to 518 inside to_dino_tensor, so for a
        full low-mag map use extract_dense_tiled() instead.
        """
        x = to_dino_tensor(gray_01, size=518).to(self.device)
        out = self.model(pixel_values=x)
        # last_hidden_state: [1, 1+37*37, D] (CLS + patches)
        tokens = out.last_hidden_state[0, 1:, :]  # drop CLS
        n = int(np.sqrt(tokens.shape[0]))
        feats = tokens.reshape(n, n, -1).cpu().numpy().astype(np.float32)
        feats = feats / (np.linalg.norm(feats, axis=-1, keepdims=True) + 1e-8)
        return feats

    @torch.no_grad()
    def extract_dense_tiled(self, gray_full, tile_size=518, overlap=0.5):
        """Full low-mag map -> dense feature map at patch resolution.

        Returns: feats [H_patch_total, W_patch_total, D]
        Patch size in original pixels = 14 * (tile_size / 518) = 14
        if tile_size == 518. For larger maps this is a big array,
        so we stitch by averaging overlaps.
        """
        h, w = gray_full.shape
        # number of patches per dimension
        ph = h // self.patch_size
        pw = w // self.patch_size
        feat_map = np.zeros((ph, pw, self.embed_dim), dtype=np.float32)
        count_map = np.zeros((ph, pw), dtype=np.float32)

        for y0, x0, tile in tile_image(gray_full, tile_size=tile_size, overlap=overlap,
                                      patch_size=self.patch_size):
            feats = self.extract_dense(tile)  # 37x37
            # tile covers y0:y0+518, x0:x0+518 -> patch coords
            # y0, x0 are multiples of patch_size (see tile_image), so this aligns.
            py0, px0 = y0 // self.patch_size, x0 // self.patch_size
            py1, px1 = py0 + feats.shape[0], px0 + feats.shape[1]
            # clip to bounds (edge tiles)
            py1 = min(py1, ph); px1 = min(px1, pw)
            fh = py1 - py0; fw = px1 - px0
            if fh <= 0 or fw <= 0:
                continue
            feat_map[py0:py1, px0:px1] += feats[:fh, :fw]
            count_map[py0:py1, px0:px1] += 1

        count_map = np.maximum(count_map, 1)
        feat_map = feat_map / count_map[..., None]
        feat_map = feat_map / (np.linalg.norm(feat_map, axis=-1, keepdims=True) + 1e-8)
        return feat_map

    @torch.no_grad()
    def extract_pooled(self, gray_01):
        """Mean-pooled DINO feature for a single crop (prototype)."""
        feats = self.extract_dense(gray_01)
        pooled = feats.mean(axis=(0, 1))
        pooled = pooled / (np.linalg.norm(pooled) + 1e-8)
        return pooled.astype(np.float32)


def cache_path(cache_dir, key_str):
    h = hashlib.md5(key_str.encode()).hexdigest()[:12]
    return Path(cache_dir) / f"{h}.npy"


def load_or_extract_dense(extractor, image_path, cache_dir=None,
                          tile_size=518, overlap=0.5):
    """Cached dense extraction for a low-mag map."""
    gray = load_tem(image_path)
    if cache_dir is None:
        return extractor.extract_dense_tiled(gray, tile_size=tile_size, overlap=overlap), gray
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    key = (f"dense:{extractor.model_name}:{image_path}:"
           f"{os.path.getmtime(image_path)}:tile{tile_size}:overlap{overlap}")
    cp = cache_path(cache_dir, key)
    if cp.exists():
        return np.load(cp), gray
    feats = extractor.extract_dense_tiled(gray, tile_size=tile_size, overlap=overlap)
    np.save(cp, feats)
    return feats, gray
