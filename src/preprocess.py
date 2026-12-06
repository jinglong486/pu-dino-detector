"""TEM image loading + DINO-ready preprocessing.

TEM is grayscale, low contrast, 16-bit. DINO expects 3-channel RGB,
ImageNet-normalized, ~518px input. Keep preprocessing light: DINO
is sensitive to aggressive CLAHE / sharpening.
"""
import numpy as np
from PIL import Image
import tifffile

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_tem(path):
    """Load .tif/.png/.jpg as float32 2D array in [0, 1]."""
    path = str(path)
    if path.lower().endswith((".tif", ".tiff")):
        arr = tifffile.imread(path)
    else:
        arr = np.array(Image.open(path))
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        # take first channel if RGB saved by mistake, or mean
        arr = arr[..., 0] if arr.shape[-1] in (3, 4) else arr.mean(axis=-1)
    # Clip 1-99 percentile to kill hot pixels / dead pixels, common in TEM
    lo, hi = np.percentile(arr, [1, 99])
    if hi > lo:
        arr = np.clip(arr, lo, hi)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    return arr


def to_dino_tensor(gray_01, size=518):
    """gray [H, W] in [0,1] -> torch tensor [1, 3, size, size], ImageNet norm."""
    import torch
    img = Image.fromarray((gray_01 * 255).astype(np.uint8), mode="L")
    img = img.resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.stack([arr, arr, arr], axis=-1)  # grayscale -> 3ch
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr).unsqueeze(0)


def simulate_lowmag_view(high_mag_gray, mag_ratio, crop_size=518):
    """Downsample high-mag to low-mag appearance.

    If mag_ratio = 40, a 2048px high-mag image corresponds to ~51px
    in the low-mag map. We downsample by mag_ratio, then resize
    back up to crop_size for DINO, so DINO sees the feature at
    low-mag scale, not high-mag detail.
    This is the single most important step. Skip it and matching fails.
    """
    h, w = high_mag_gray.shape
    # downsample
    small_h = max(8, int(h / mag_ratio))
    small_w = max(8, int(w / mag_ratio))
    img = Image.fromarray((high_mag_gray * 255).astype(np.uint8), mode="L")
    img_small = img.resize((small_w, small_h), Image.BILINEAR)
    # center crop / resize to DINO input size
    # If small is tiny, upscaling is blurry - that's correct, that's
    # what it looks like in low-mag.
    img_up = img_small.resize((crop_size, crop_size), Image.BILINEAR)
    return np.asarray(img_up, dtype=np.float32) / 255.0


def tile_image(gray, tile_size=518, overlap=0.5, patch_size=14):
    """Yield (y0, x0, tile_gray) tiles covering the image.

    Tile origins are multiples of patch_size so DINO patch grids
    align when stitched. Stride is snapped down to a multiple of
    patch_size (e.g. 518px tile, 50% overlap -> stride 252, not 259).
    Images smaller than tile_size are reflect-padded to tile_size
    and yielded once.
    """
    h, w = gray.shape
    if h <= tile_size or w <= tile_size:
        pad_h = max(0, tile_size - h)
        pad_w = max(0, tile_size - w)
        padded = np.pad(gray, ((0, pad_h), (0, pad_w)), mode="reflect")
        yield 0, 0, padded[:tile_size, :tile_size]
        return
    stride = int(tile_size * (1 - overlap))
    stride = max(patch_size, (stride // patch_size) * patch_size)

    def _origins(length):
        origins = list(range(0, length - tile_size + 1, stride))
        last_aligned = ((length - tile_size) // patch_size) * patch_size
        if last_aligned not in origins:
            origins.append(last_aligned)
        return sorted(set(origins))

    for y0 in _origins(h):
        for x0 in _origins(w):
            yield y0, x0, gray[y0:y0 + tile_size, x0:x0 + tile_size]
