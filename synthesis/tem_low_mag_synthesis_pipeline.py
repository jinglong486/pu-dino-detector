import argparse
import random
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Bounding box format: [x1, y1, x2, y2, class_id] in pixel coordinates
Box = List[float]


def read_grayscale_u8(path: Path) -> Optional[np.ndarray]:
    """Read a TEM image as uint8 grayscale, preserving 16-bit range.

    16-bit .tif files are scaled with 0.5–99.5 percentile clipping,
    the same as the harmonizer. IMREAD_GRAYSCALE would truncate
    16-bit to 8-bit.
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint16:
        lo, hi = np.percentile(img, (0.5, 99.5))
        img = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return (img * 255.0).astype(np.uint8)
    if img.dtype != np.uint8:
        img = np.clip(img.astype(np.float32), 0, 255).astype(np.uint8)
    return img


def load_yolo_boxes(label_path: Path, img_w: int, img_h: int) -> List[Box]:
    """Loads YOLO normalized labels (cls cx cy w h) as pixel [x1, y1, x2, y2, cls]."""
    if not label_path.exists():
        return []
    boxes: List[Box] = []
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, w, h = map(float, parts[1:5])
        x1 = (cx - w / 2.0) * img_w
        y1 = (cy - h / 2.0) * img_h
        x2 = (cx + w / 2.0) * img_w
        y2 = (cy + h / 2.0) * img_h
        boxes.append([x1, y1, x2, y2, cls_id])
    return boxes


def save_yolo_boxes(label_path: Path, boxes: List[Box], img_w: int, img_h: int) -> None:
    """Saves pixel [x1, y1, x2, y2, cls] boxes in YOLO normalized format."""
    lines = []
    for x1, y1, x2, y2, cls_id in boxes:
        x1 = np.clip(x1, 0, img_w)
        y1 = np.clip(y1, 0, img_h)
        x2 = np.clip(x2, 0, img_w)
        y2 = np.clip(y2, 0, img_h)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 1 or bh <= 1:
            continue
        cx = (x1 + x2) / (2.0 * img_w)
        cy = (y1 + y2) / (2.0 * img_h)
        lines.append(f"{int(cls_id)} {cx:.6f} {cy:.6f} {bw / img_w:.6f} {bh / img_h:.6f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def hflip_with_boxes(img: np.ndarray, boxes: List[Box]) -> Tuple[np.ndarray, List[Box]]:
    """Horizontally flips an image and its bounding boxes."""
    w = img.shape[1]
    flipped = cv2.flip(img, 1)
    flipped_boxes = [[w - b[2], b[1], w - b[0], b[3], b[4]] for b in boxes]
    return flipped, flipped_boxes


def downsample_with_boxes(
    img: np.ndarray, boxes: List[Box], scale: float
) -> Tuple[np.ndarray, List[Box]]:
    """Downsamples image by exact magnification ratio using INTER_AREA."""
    h, w = img.shape[:2]
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    sx, sy = new_w / w, new_h / h
    scaled_boxes = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy, b[4]] for b in boxes]
    return resized, scaled_boxes


def stitch_horizontally(
    tiles: List[Tuple[np.ndarray, List[Box]]], overlap_px: int = 16
) -> Tuple[np.ndarray, List[Box]]:
    """Stitches multiple tiles horizontally with linear alpha feathering."""
    target_h = min(t[0].shape[0] for t in tiles)
    norm_tiles = []
    for img, boxes in tiles:
        if img.shape[0] != target_h:
            scale_h = target_h / img.shape[0]
            new_w = max(1, int(round(img.shape[1] * scale_h)))
            img = cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)
            boxes = [
                [b[0] * scale_h, b[1] * scale_h, b[2] * scale_h, b[3] * scale_h, b[4]]
                for b in boxes
            ]
        norm_tiles.append((img.astype(np.float32), boxes))

    overlap_px = min(overlap_px, min(t[0].shape[1] for t in norm_tiles) // 3)
    total_w = sum(t[0].shape[1] for t in norm_tiles) - overlap_px * (len(norm_tiles) - 1)
    is_color = norm_tiles[0][0].ndim == 3
    canvas_shape = (target_h, total_w, norm_tiles[0][0].shape[2]) if is_color else (target_h, total_w)

    canvas = np.zeros(canvas_shape, dtype=np.float32)
    weight_map = np.zeros((target_h, total_w), dtype=np.float32)
    all_boxes: List[Box] = []

    cursor_x = 0
    for idx, (img, boxes) in enumerate(norm_tiles):
        w = img.shape[1]
        w_mask = np.ones((target_h, w), dtype=np.float32)

        if idx > 0 and overlap_px > 0:
            w_mask[:, :overlap_px] *= np.linspace(0.0, 1.0, overlap_px, dtype=np.float32)[None, :]
        if idx < len(norm_tiles) - 1 and overlap_px > 0:
            w_mask[:, -overlap_px:] *= np.linspace(1.0, 0.0, overlap_px, dtype=np.float32)[None, :]

        if is_color:
            canvas[:, cursor_x : cursor_x + w] += img * w_mask[:, :, None]
        else:
            canvas[:, cursor_x : cursor_x + w] += img * w_mask
        weight_map[:, cursor_x : cursor_x + w] += w_mask

        for b in boxes:
            all_boxes.append([b[0] + cursor_x, b[1], b[2] + cursor_x, b[3], b[4]])

        cursor_x += w - overlap_px

    weight_map = np.maximum(weight_map, 1e-6)
    stitched = canvas / (weight_map[:, :, None] if is_color else weight_map)
    return np.clip(stitched, 0, 255).astype(np.uint8), all_boxes


def pad_vertically(
    img: np.ndarray,
    boxes: List[Box],
    pad_top: int,
    pad_bottom: int,
    top_texture: Optional[np.ndarray] = None,
    bottom_texture: Optional[np.ndarray] = None,
    blend_px: int = 12,
) -> Tuple[np.ndarray, List[Box]]:
    """Pads top (vacuum/cap) and bottom (Si substrate) and shifts bounding boxes."""
    h, w = img.shape[:2]
    is_color = img.ndim == 3

    def _make_pad(source: Optional[np.ndarray], edge_strip: np.ndarray, pad_h: int) -> np.ndarray:
        if pad_h <= 0:
            return np.empty((0, w, img.shape[2]) if is_color else (0, w), dtype=np.uint8)
        if source is not None:
            return cv2.resize(source, (w, pad_h), interpolation=cv2.INTER_LINEAR)
        repeats = int(np.ceil(pad_h / max(1, edge_strip.shape[0])))
        tiled = np.concatenate(
            [edge_strip if i % 2 == 0 else edge_strip[::-1] for i in range(repeats)],
            axis=0,
        )[:pad_h]
        return cv2.GaussianBlur(tiled, (5, 5), 0)

    band = max(8, min(24, h // 8))
    top_pad = _make_pad(top_texture, img[:band], pad_top)
    bot_pad = _make_pad(bottom_texture, img[-band:], pad_bottom)

    padded = np.concatenate([top_pad, img, bot_pad], axis=0).astype(np.float32)

    for seam_y in (pad_top, pad_top + h):
        if 0 < seam_y < padded.shape[0]:
            y0 = max(0, seam_y - blend_px)
            y1 = min(padded.shape[0], seam_y + blend_px)
            padded[y0:y1] = cv2.GaussianBlur(padded[y0:y1], (1, 15), 0)

    shifted_boxes = [[b[0], b[1] + pad_top, b[2], b[3] + pad_top, b[4]] for b in boxes]
    return np.clip(padded, 0, 255).astype(np.uint8), shifted_boxes


def apply_tem_degradation(
    img: np.ndarray,
    blur_sigma: float = 0.5,
    noise_std: float = 3.5,
    gradient_strength: float = 0.10,
) -> np.ndarray:
    """Applies low-frequency thickness/diffraction gradient, mild blur, and shot noise."""
    out = img.astype(np.float32)
    h, w = out.shape[:2]

    if gradient_strength > 0:
        y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
        y_norm = (y_grid / max(1, h - 1)) - 0.5
        x_norm = (x_grid / max(1, w - 1)) - 0.5
        angle = np.random.uniform(0, 2 * np.pi)
        grad = 1.0 + gradient_strength * (np.cos(angle) * x_norm + np.sin(angle) * y_norm)
        out *= grad[:, :, None] if out.ndim == 3 else grad

    if blur_sigma > 0:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=blur_sigma)

    if noise_std > 0:
        out += np.random.normal(0.0, noise_std, out.shape).astype(np.float32)

    return np.clip(out, 0, 255).astype(np.uint8)


def synthesize_low_mag(
    input_images: List[Tuple[np.ndarray, List[Box]]],
    scale: float = 0.35,
    num_tiles: int = 4,
    overlap_px: int = 16,
    pad_top: int = 120,
    pad_bottom: int = 180,
    top_texture: Optional[np.ndarray] = None,
    bottom_texture: Optional[np.ndarray] = None,
    blur_sigma: float = 0.5,
    noise_std: float = 3.5,
    gradient_strength: float = 0.10,
) -> Tuple[np.ndarray, List[Box]]:
    """End-to-end synthesis of a low-mag TEM overview from high-mag inputs."""
    tiles = []
    for _ in range(num_tiles):
        img, boxes = random.choice(input_images)
        if random.random() < 0.5:
            img, boxes = hflip_with_boxes(img, boxes)
        low_img, low_boxes = downsample_with_boxes(img, boxes, scale=scale)
        tiles.append((low_img, low_boxes))

    stitched_img, stitched_boxes = stitch_horizontally(tiles, overlap_px=overlap_px)
    padded_img, final_boxes = pad_vertically(
        stitched_img,
        stitched_boxes,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
        top_texture=top_texture,
        bottom_texture=bottom_texture,
    )
    degraded_img = apply_tem_degradation(
        padded_img,
        blur_sigma=blur_sigma,
        noise_std=noise_std,
        gradient_strength=gradient_strength,
    )
    return degraded_img, final_boxes


def main():
    parser = argparse.ArgumentParser(description="Synthesize low-mag TEM overviews from high-mag images.")
    parser.add_argument("--input", type=Path, required=True, help="Path to a high-mag image or directory of images.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory.")
    parser.add_argument("--count", type=int, default=1, help="Number of synthetic low-mag images to generate.")
    parser.add_argument("--scale", type=float, default=0.35, help="Downsample ratio (high_mag_nm_px / low_mag_nm_px).")
    parser.add_argument("--tiles", type=int, default=4, help="Number of high-mag tiles stitched horizontally.")
    parser.add_argument("--overlap", type=int, default=16, help="Horizontal feathering overlap in pixels.")
    parser.add_argument("--pad-top", type=int, default=120, help="Top vacuum/cap padding in pixels.")
    parser.add_argument("--pad-bottom", type=int, default=180, help="Bottom Si substrate padding in pixels.")
    parser.add_argument("--top-tex", type=Path, default=None, help="Optional real low-mag vacuum crop.")
    parser.add_argument("--bot-tex", type=Path, default=None, help="Optional real low-mag substrate crop.")
    args = parser.parse_args()

    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    if args.input.is_file():
        img_paths = [args.input]
    else:
        img_paths = sorted(p for p in args.input.iterdir() if p.suffix.lower() in exts)

    if not img_paths:
        raise FileNotFoundError(f"No images found at {args.input}")

    dataset: List[Tuple[np.ndarray, List[Box]]] = []
    for p in img_paths:
        img = read_grayscale_u8(p)
        if img is None:
            continue
        boxes = load_yolo_boxes(p.with_suffix(".txt"), img.shape[1], img.shape[0])
        dataset.append((img, boxes))

    top_tex = read_grayscale_u8(args.top_tex) if args.top_tex else None
    bot_tex = read_grayscale_u8(args.bot_tex) if args.bot_tex else None

    args.output.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        syn_img, syn_boxes = synthesize_low_mag(
            dataset,
            scale=args.scale,
            num_tiles=args.tiles,
            overlap_px=args.overlap,
            pad_top=args.pad_top,
            pad_bottom=args.pad_bottom,
            top_texture=top_tex,
            bottom_texture=bot_tex,
        )
        out_img_path = args.output / f"syn_lowmag_{i:04d}.png"
        cv2.imwrite(str(out_img_path), syn_img)
        if syn_boxes:
            save_yolo_boxes(
                out_img_path.with_suffix(".txt"), syn_boxes, syn_img.shape[1], syn_img.shape[0]
            )
        print(f"Saved {out_img_path} ({syn_img.shape[1]}x{syn_img.shape[0]}, {len(syn_boxes)} boxes)")


if __name__ == "__main__":
    main()