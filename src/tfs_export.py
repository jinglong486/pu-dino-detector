"""TFS pixel -> stage conversion + Autoscript stub.

Thermo Fisher Scientific TEMs are driven via Autoscript
(autoscript-sdb-microscope-client). The exact API varies by
software version — the stub below is the common pattern.
Adapt the marked lines to your TFS version, test stage moves
with a dummy map first, never blind.
"""
import csv
from pathlib import Path


def pixel_to_stage(x_px, y_px, image_w, image_h,
                   pixel_size_nm, center_stage_x_um, center_stage_y_um,
                   y_flip=True):
    """Convert low-mag pixel coords to stage coords in microns.

    image center = map center stage position.
    dx_um = (x - cx) * pixel_size_nm / 1000
    dy_um = (y - cy) * pixel_size_nm / 1000, with optional Y flip
    (TFS stage Y is often inverted vs image Y).
    """
    cx, cy = image_w / 2.0, image_h / 2.0
    dx_um = (x_px - cx) * pixel_size_nm / 1000.0
    dy_um = (y_px - cy) * pixel_size_nm / 1000.0
    if y_flip:
        dy_um = -dy_um
    return center_stage_x_um + dx_um, center_stage_y_um + dy_um


def stage_to_pixel(stage_x_um, stage_y_um, image_w, image_h,
                   pixel_size_nm, center_stage_x_um, center_stage_y_um,
                   y_flip=True):
    dx_um = stage_x_um - center_stage_x_um
    dy_um = stage_y_um - center_stage_y_um
    if y_flip:
        dy_um = -dy_um
    x_px = image_w / 2.0 + dx_um * 1000.0 / pixel_size_nm
    y_px = image_h / 2.0 + dy_um * 1000.0 / pixel_size_nm
    return int(round(x_px)), int(round(y_px))


def detections_to_csv(detections, output_path, image_w, image_h,
                      pixel_size_nm, center_stage_x_um, center_stage_y_um,
                      y_flip=True):
    """detections: list of dicts with x_px, y_px, score, cluster"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_px", "y_px", "score", "cluster", "stage_x_um", "stage_y_um"])
        for d in detections:
            sx, sy = pixel_to_stage(d["x_px"], d["y_px"], image_w, image_h,
                                    pixel_size_nm, center_stage_x_um,
                                    center_stage_y_um, y_flip=y_flip)
            w.writerow([d["x_px"], d["y_px"], f'{d["score"]:.4f}',
                        d.get("cluster", -1), f"{sx:.3f}", f"{sy:.3f}"])
    print(f"[tfs] wrote {len(detections)} detections to {output_path}")
    return output_path


class TFSController:
    """Minimal Autoscript wrapper. EDIT the methods marked TFS-VERSION.

    Requires: pip install autoscript-sdb-microscope-client
    and network access to the microscope PC.
    """
    def __init__(self, ip="127.0.0.1", port=7520):
        self.ip = ip; self.port = port
        self.microscope = None

    def connect(self):
        try:
            from autoscript_sdb_microscope_client import SdbMicroscopeClient
            from autoscript_sdb_microscope_client.structures import StagePosition
            self._StagePosition = StagePosition
            # TFS-VERSION: check your Autoscript version for the exact
            # client class name / port. Some versions use 7520, others differ.
            self.microscope = SdbMicroscopeClient()
            self.microscope.connect(self.ip, port=self.port)
            print(f"[tfs] connected to {self.ip}:{self.port}")
        except Exception as e:
            print(f"[tfs] connect failed (is Autoscript running on scope PC?): {e}")
            print("[tfs] Running in DRY-RUN mode — moves will only be printed.")
            self.microscope = None

    def move_to_stage(self, x_um, y_um):
        if self.microscope is None:
            print(f"[tfs dry-run] move stage to x={x_um:.2f} um, y={y_um:.2f} um")
            return
        # TFS-VERSION: adapt to your API
        pos = self._StagePosition(x=x_um * 1e-6, y=y_um * 1e-6, z=0, r=0, t=0)
        # Common pattern: self.microscope.specimen.stage.absolute_move(pos)
        self.microscope.specimen.stage.absolute_move(pos)

    def acquire_image(self, magnification=20000, filename="auto.tif"):
        if self.microscope is None:
            print(f"[tfs dry-run] acquire at {magnification}x -> {filename}")
            return filename
        # TFS-VERSION: adapt acquisition call to your setup
        # e.g. image = self.microscope.imaging.get_image(...)
        # Save via your existing acquisition script.
        raise NotImplementedError("Wire acquire_image() to your TFS acquisition call")
