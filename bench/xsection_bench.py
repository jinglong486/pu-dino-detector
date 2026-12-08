"""Procedural TEM cross-section bench: tilted-cut lamellae with exact labels.

Why this exists
---------------
In a cross-section lamella the beam projects through the whole lamella
thickness t. If the lamella plane is rotated by a small angle theta away from
the fin / nanosheet direction, the slab drifts sideways across the structures
as you move along the lamella. Fins (or sheets) therefore appear and disappear
with a beat period

    L = struct_pitch / sin(theta)

e.g. 30 nm fin pitch at 0.5 deg -> L ~ 3.4 um. Only the parts of the lamella
where the slab holds exactly one structure cleanly are worth imaging at high
mag. This bench renders that effect from first principles and records exactly
where those "good" intervals are, so detectors can be tested on public data.

Geometry
--------
Wafer coordinates: u along the fin / channel, v across fins (into the beam when
perfectly aligned), y depth (down). Lamella coordinates: x along the lamella
(image columns), z along the beam, y depth (image rows). The lamella is
rotated by theta about y:

    u = x cos(theta) - z sin(theta) + u0
    v = x sin(theta) + z cos(theta) + v0

Gates repeat along u (the fine pitch you see along x); fins / sheet stacks /
active areas repeat along v (the pitch that produces the beat). Contrast is
mass-thickness only: I = exp(-integral mu dz). No diffraction contrast, bend
contours or real curtaining physics; see bench/README.md for the limits.

Usage
-----
    python bench/xsection_bench.py --out bench_out --count 12 --seed 0
    python bench/xsection_bench.py --out bench_out --count 3 --arch gaa \
        --highmag-per-image 4 --highmag-size 2048

Each sample writes <name>_lowmag.tif (uint16), <name>_preview.png (8-bit,
green strip = good columns), <name>_hm_<j>.tif high-mag crops of the same
sample, and <name>.json with all parameters and labels.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d

# Attenuation per nm (mass-thickness proxy, arbitrary but ordered by Z / density).
MU = {
    "vac": 0.0,
    "ptc": 0.006,   # Pt/C protective cap (amorphous)
    "ox": 0.004,    # ILD / STI oxide
    "si": 0.005,    # Si fin / sheet / substrate
    "epi": 0.009,   # SiGe source/drain epi
    "gate": 0.035,  # metal gate stack
    "w": 0.045,     # W contact
}

# u classes (along gates), v classes (across structures)
U_GATE, U_CONTACT, U_GAP = 0, 1, 2
V_IN, V_OUT = 0, 1
N_UC, N_VC = 3, 2


@dataclass
class Geometry:
    arch: str
    gate_pitch: float      # nm, along u (fine pitch seen along x)
    gate_len: float        # nm
    contact_width: float   # nm, trench contact centered in each gate gap
    struct_pitch: float    # nm, along v (drives the beat)
    struct_width: float    # nm, fin width / sheet width / active width
    thickness: float       # nm, mean lamella thickness
    theta_deg: float       # lamella misalignment
    u0: float
    v0: float
    height: float = 1000.0  # nm, rendered depth range
    wedge: float = 0.0      # relative thickness change end to end
    curtain_amp: float = 0.0  # relative thickness ripple amplitude
    curtain_corr_nm: float = 250.0

    @property
    def beat_period_nm(self) -> float:
        s = abs(math.sin(math.radians(self.theta_deg)))
        return float("inf") if s == 0 else self.struct_pitch / s


# ---------------------------------------------------------------------------
# Depth profiles: mu(y) for every (u class, v class) combination
# ---------------------------------------------------------------------------

def _profile_table(arch: str, y: np.ndarray) -> np.ndarray:
    """Return table [N_UC, N_VC, len(y)] of attenuation along depth."""
    t = np.zeros((N_UC, N_VC, len(y)), dtype=np.float32)
    for uc in range(N_UC):
        for vc in range(N_VC):
            t[uc, vc] = [_mu_at(arch, uc, vc, yy) for yy in y]
    return t


def _mu_at(arch: str, uc: int, vc: int, y: float) -> float:
    vac_end, cap_end, gate_top, sti_bot = 60.0, 220.0, 320.0, 500.0
    inside = vc == V_IN
    if y < vac_end:
        return MU["vac"]
    if y < cap_end:
        return MU["ptc"]
    if y >= sti_bot:
        return MU["si"]

    if arch == "finfet":
        fin_top, sti_top = 360.0, 410.0
        if y < gate_top:
            return MU["w"] if uc == U_CONTACT else MU["ox"]
        if y < fin_top:
            if uc == U_GATE:
                return MU["gate"]
            if uc == U_CONTACT:
                return MU["w"]
            return MU["epi"] if inside else MU["ox"]
        if y < sti_top:
            if inside:
                return MU["si"] if uc == U_GATE else MU["epi"]
            return MU["gate"] if uc == U_GATE else MU["ox"]
        return MU["si"] if inside else MU["ox"]  # STI between fins

    if arch == "gaa":
        sheets = [(352.0, 358.0), (367.0, 373.0), (382.0, 388.0)]
        stack_bot, sti_top, sd_top = 397.0, 410.0, 345.0
        if y < gate_top:
            return MU["w"] if uc == U_CONTACT else MU["ox"]
        if y < stack_bot:
            if uc == U_GATE:
                if inside and any(a <= y < b for a, b in sheets):
                    return MU["si"]
                return MU["gate"]  # gate metal wraps between and around sheets
            if y < sd_top:
                return MU["w"] if uc == U_CONTACT else MU["ox"]
            return MU["epi"] if inside else MU["ox"]
        if y < sti_top:
            if inside:
                return MU["si"]
            return MU["gate"] if uc == U_GATE else MU["ox"]
        return MU["si"] if inside else MU["ox"]

    if arch == "planar":
        si_top = 380.0
        if y < gate_top:
            return MU["w"] if uc == U_CONTACT else MU["ox"]
        if y < si_top:
            if uc == U_GATE:
                return MU["gate"]
            return MU["w"] if uc == U_CONTACT else MU["ox"]
        return MU["si"] if inside else MU["ox"]  # active vs STI

    raise ValueError(f"unknown arch {arch}")


DEVICE_BAND_NM = {"finfet": (320.0, 410.0), "gaa": (320.0, 410.0), "planar": (320.0, 470.0)}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def thickness_profile(g: Geometry, x_nm: np.ndarray, lamella_len: float,
                      rng: np.random.Generator) -> np.ndarray:
    """Lamella thickness along x: linear wedge plus smooth curtain-like ripple.

    The ripple is drawn on a fixed 1 nm grid over the full lamella so that
    low-mag and high-mag renders of the same sample agree.
    """
    grid = np.arange(0.0, lamella_len + 1.0, 1.0)
    ripple = rng.standard_normal(len(grid))
    ripple = gaussian_filter1d(ripple, sigma=g.curtain_corr_nm)
    ripple /= ripple.std() + 1e-12
    t_grid = g.thickness * (1.0 + g.wedge * (grid / lamella_len - 0.5)
                            + g.curtain_amp * ripple)
    t_grid = np.maximum(t_grid, 3.0)
    return np.interp(x_nm, grid, t_grid)


def _classes(g: Geometry, x: np.ndarray, z: np.ndarray):
    th = math.radians(g.theta_deg)
    u = x * math.cos(th) - z * math.sin(th) + g.u0
    v = x * math.sin(th) + z * math.cos(th) + g.v0
    um = np.mod(u, g.gate_pitch)
    gap_center = g.gate_len + (g.gate_pitch - g.gate_len) / 2.0
    uc = np.full(um.shape, U_GAP, dtype=np.int8)
    uc[np.abs(um - gap_center) < g.contact_width / 2.0] = U_CONTACT
    uc[um < g.gate_len] = U_GATE
    vc = np.where(np.mod(v, g.struct_pitch) < g.struct_width, V_IN, V_OUT).astype(np.int8)
    return uc, vc


def project(g: Geometry, x_nm: np.ndarray, y_nm: np.ndarray, t_x: np.ndarray,
            nz: int = 96, chunk: int = 4096) -> np.ndarray:
    """Projected path integral of mu, shape [len(y), len(x)].

    Uses the fact that mu depends on (u class, v class, y) only, so the z
    integral reduces to class fractions along each beam column times a
    depth-profile table.
    """
    table = _profile_table(g.arch, y_nm).reshape(N_UC * N_VC, len(y_nm))
    zf = (np.arange(nz) + 0.5) / nz - 0.5
    out = np.empty((len(y_nm), len(x_nm)), dtype=np.float32)
    for s in range(0, len(x_nm), chunk):
        xs = x_nm[s:s + chunk]
        ts = t_x[s:s + chunk]
        z = zf[None, :] * ts[:, None]
        uc, vc = _classes(g, xs[:, None], z)
        combo = uc.astype(np.int16) * N_VC + vc
        frac = np.stack([(combo == c).mean(axis=1) for c in range(N_UC * N_VC)], axis=1)
        path = (frac.astype(np.float32) @ table) * ts[:, None].astype(np.float32)
        out[:, s:s + chunk] = path.T
    return out


def render(g: Geometry, x0: float, x1: float, y0: float, y1: float, px: float,
           t_fn, ss: int = 2, nz: int = 96) -> np.ndarray:
    """Noise-free transmission image over [x0,x1) x [y0,y1) nm at px nm/pixel."""
    nx = int(round((x1 - x0) / px))
    ny = int(round((y1 - y0) / px))
    xs = x0 + (np.arange(nx * ss) + 0.5) * px / ss
    ys = y0 + (np.arange(ny * ss) + 0.5) * px / ss
    path = project(g, xs, ys, t_fn(xs), nz=nz)
    img = np.exp(-path)
    return img.reshape(ny, ss, nx, ss).mean(axis=(1, 3))


def degrade(img: np.ndarray, rng: np.random.Generator, dose: float, blur_px: float,
            read_noise: float, illum: float, texture: float) -> np.ndarray:
    """Detector + illumination model -> uint16 counts."""
    h, w = img.shape
    out = img.astype(np.float32)
    if texture > 0:  # amorphous-like mottling of the projected signal
        tex = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), 1.5)
        out *= 1.0 + texture * tex / (tex.std() + 1e-8)
    if illum > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a = rng.uniform(0, 2 * np.pi)
        out *= 1.0 + illum * (np.cos(a) * (xx / w - 0.5) + np.sin(a) * (yy / h - 0.5))
    if blur_px > 0:
        out = gaussian_filter(out, blur_px)
    counts = rng.poisson(np.clip(out, 0, None) * dose).astype(np.float32)
    counts += rng.normal(0.0, read_noise, counts.shape).astype(np.float32)
    scale = 60000.0 / max(dose * 1.3, 1.0)
    return np.clip(counts * scale, 0, 65535).astype(np.uint16)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def good_mask(g: Geometry, x_nm: np.ndarray, t_x: np.ndarray,
              min_frac: float = 0.9, other_max: float = 0.1) -> np.ndarray:
    """True where the slab holds exactly one structure cleanly.

    The slab at x spans v in [vc - h, vc + h], h = t(x)/2 cos(theta). Let
    req = min(slab width, structure width): a thin fin must sit fully inside
    the slab; a wide sheet must contain the whole slab. Good if one structure
    overlaps >= min_frac * req and all others together <= other_max * req.
    """
    th = math.radians(g.theta_deg)
    vc = x_nm * math.sin(th) + g.v0
    h = t_x / 2.0 * math.cos(th)
    a, b = vc - h, vc + h
    p, w = g.struct_pitch, g.struct_width
    req = np.minimum(b - a, w)
    k0 = np.floor(a / p)
    ovs = []
    for off in (-1, 0, 1, 2):
        s = (k0 + off) * p
        ovs.append(np.clip(np.minimum(b, s + w) - np.maximum(a, s), 0.0, None))
    ovs = np.stack(ovs)
    best = ovs.max(axis=0)
    rest = ovs.sum(axis=0) - best
    return (best >= min_frac * req) & (rest <= other_max * req)


def runs(mask: np.ndarray):
    """[start, end) index runs of True."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def sample_geometry(arch: str, rng: np.random.Generator) -> Geometry:
    th = rng.uniform(0.15, 0.6) * rng.choice([-1, 1])
    if arch == "finfet":
        sp, sw = rng.uniform(24, 34), rng.uniform(5, 8)
        t = rng.uniform(sw + 5, max(sw + 6, sp - sw - 2))
        gp, gl = rng.uniform(42, 57), rng.uniform(14, 20)
    elif arch == "gaa":
        sw = rng.uniform(18, 40)
        sp = sw + rng.uniform(15, 30)
        t = rng.uniform(8, max(9, sw - 5))
        gp, gl = rng.uniform(42, 50), rng.uniform(14, 18)
    elif arch == "planar":
        sp = rng.uniform(300, 500)
        sw = sp * rng.uniform(0.5, 0.75)
        t = rng.uniform(30, 80)
        gp, gl = rng.uniform(80, 120), rng.uniform(25, 35)
    else:
        raise ValueError(arch)
    return Geometry(
        arch=arch, gate_pitch=float(gp), gate_len=float(gl), contact_width=14.0,
        struct_pitch=float(sp), struct_width=float(sw), thickness=float(t),
        theta_deg=float(th), u0=float(rng.uniform(0, gp)), v0=float(rng.uniform(0, sp)),
        wedge=float(rng.uniform(-0.25, 0.25)), curtain_amp=float(rng.uniform(0.0, 0.06)),
    )


def _preview(img16: np.ndarray, good: np.ndarray, path: Path, max_w: int = 3000) -> None:
    img = img16.astype(np.float32)
    lo, hi = np.percentile(img, (0.5, 99.5))
    img8 = (np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    rgb = np.stack([img8] * 3, axis=-1)
    strip = np.zeros((24, img8.shape[1], 3), dtype=np.uint8)
    strip[:, good] = (40, 200, 60)
    strip[:, ~good] = (200, 40, 40)
    rgb = np.concatenate([strip, rgb], axis=0)
    im = Image.fromarray(rgb)
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)), Image.BILINEAR)
    im.save(path)


def make_sample(i: int, arch: str, args, rng: np.random.Generator, out: Path) -> dict:
    g = sample_geometry(arch, rng)
    L = args.lamella_um * 1000.0
    t_state = np.random.default_rng(int(rng.integers(2**62))).bit_generator.state

    def t_fn(x):  # same thickness profile for every render of this sample
        return thickness_profile(g, x, L, _fixed(t_state))

    name = f"sample_{i:04d}_{arch}"

    px_lo = args.lowmag_px_nm
    clean = render(g, 0.0, L, 0.0, g.height, px_lo, t_fn, ss=2)
    lm = degrade(clean, rng, dose=rng.uniform(200, 800), blur_px=rng.uniform(0.6, 1.2),
                 read_noise=2.0, illum=rng.uniform(0.0, 0.15), texture=0.03)
    x_cols = (np.arange(lm.shape[1]) + 0.5) * px_lo
    good = good_mask(g, x_cols, t_fn(x_cols))
    tifffile.imwrite(out / f"{name}_lowmag.tif", lm)
    _preview(lm, good, out / f"{name}_preview.png")

    # high-mag crops of the same sample; mostly inside good intervals, like an archive
    px_hi = args.highmag_px_nm
    fov = args.highmag_size * px_hi
    band = DEVICE_BAND_NM[arch]
    yc = (band[0] + band[1]) / 2.0
    y0 = float(np.clip(yc - fov / 2, 0, max(0.0, g.height - fov)))
    good_runs = [(s * px_lo, e * px_lo) for s, e in runs(good) if (e - s) * px_lo >= fov]
    hms = []
    for j in range(args.highmag_per_image):
        if good_runs and rng.random() < args.highmag_good_frac:
            a, b = good_runs[rng.integers(len(good_runs))]
            xc = rng.uniform(a + fov / 2, b - fov / 2)
        else:
            xc = rng.uniform(fov / 2, L - fov / 2)
        x0 = xc - fov / 2
        hc = render(g, x0, x0 + fov, y0, y0 + fov, px_hi, t_fn, ss=1)
        hm = degrade(hc, rng, dose=rng.uniform(50, 200), blur_px=rng.uniform(1.0, 2.0),
                     read_noise=1.0, illum=rng.uniform(0.0, 0.05), texture=0.02)
        hpath = out / f"{name}_hm_{j}.tif"
        tifffile.imwrite(hpath, hm)
        xs = np.linspace(x0, x0 + fov, 64)
        hms.append({
            "file": hpath.name, "x_center_nm": float(xc), "y_center_nm": float(y0 + fov / 2),
            "x_center_lowmag_px": float(xc / px_lo), "y_center_lowmag_px": float((y0 + fov / 2) / px_lo),
            "fov_nm": float(fov), "fully_good": bool(good_mask(g, xs, t_fn(xs)).all()),
        })

    meta = {
        "name": name,
        "geometry": asdict(g),
        "beat_period_nm": g.beat_period_nm,
        "lowmag": {
            "file": f"{name}_lowmag.tif", "pixel_size_nm": px_lo,
            "shape_hw": list(lm.shape),
            "device_band_px": [band[0] / px_lo, band[1] / px_lo],
        },
        "good_intervals_px": runs(good),
        "good_intervals_nm": [[s * px_lo, e * px_lo] for s, e in runs(good)],
        "good_fraction": float(good.mean()),
        "highmag": {"pixel_size_nm": px_hi, "size_px": args.highmag_size, "crops": hms},
    }
    (out / f"{name}.json").write_text(json.dumps(meta, indent=2))
    return meta


def _fixed(state):
    """Fresh generator restored to a saved state, so t(x) is identical per call."""
    bg = np.random.PCG64()
    bg.state = state
    return np.random.Generator(bg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", default="finfet,gaa,planar",
                    help="comma list; samples cycle through it")
    ap.add_argument("--lamella-um", type=float, default=12.0)
    ap.add_argument("--lowmag-px-nm", type=float, default=1.1, help="~13kx on a 4k camera")
    ap.add_argument("--highmag-px-nm", type=float, default=0.16, help="~88kx on a 4k camera")
    ap.add_argument("--highmag-size", type=int, default=2048, help="crop size in px (4096 = full frame)")
    ap.add_argument("--highmag-per-image", type=int, default=3)
    ap.add_argument("--highmag-good-frac", type=float, default=0.8,
                    help="fraction of high-mag crops placed inside good intervals")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    archs = [a.strip() for a in args.arch.split(",") if a.strip()]
    index = []
    for i in range(args.count):
        meta = make_sample(i, archs[i % len(archs)], args, rng, args.out)
        g = meta["geometry"]
        print(f"[bench] {meta['name']}: theta={g['theta_deg']:+.2f} deg, t={g['thickness']:.1f} nm, "
              f"beat={meta['beat_period_nm'] / 1000:.2f} um, good={meta['good_fraction']:.0%}, "
              f"{len(meta['good_intervals_px'])} good intervals")
        index.append({"name": meta["name"], "arch": g["arch"], "json": f"{meta['name']}.json"})
    (args.out / "index.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
