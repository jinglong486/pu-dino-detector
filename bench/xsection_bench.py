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
active areas repeat along v (the pitch that produces the beat).

Contrast
--------
1. Mass-thickness: I = exp(-integral mu dz) over all materials.
2. Diffraction (two-beam): crystalline Si and SiGe epi scatter into a Bragg
   beam that the objective aperture removes. With crystalline path c and
   excitation error s,
       I_g = sin^2(pi c s_eff) / (xi s_eff)^2,  s_eff = sqrt(s^2 + 1/xi^2)
   and the bright-field signal is multiplied by (1 - I_g). s varies smoothly
   along the bent lamella, giving bend contours (dark bands where s ~ 0) and
   thickness fringes (c changes along a wedge).
3. Grain contrast: polycrystalline W contacts and metal gates get extra,
   grain-by-grain attenuation.

Every field is defined in nm on the sample, so low-mag and high-mag renders of
the same sample agree.

Usage
-----
    # default: every scenario combination once (see SCENARIO_AXES), parallel
    python bench/xsection_bench.py --out bench_out

    # subset / more
    python bench/xsection_bench.py --out bench_out --arch gaa --diffraction strong
    python bench/xsection_bench.py --out bench_out --repeats 3 --workers 8
    python bench/xsection_bench.py --out bench_out --count 20

Each sample writes <name>_lowmag.tif (uint16, zlib), <name>_preview.png (8-bit,
green strip = good columns), <name>_hm_<j>.tif high-mag crops of the same
sample, and <name>.json with all parameters and labels. manifest.csv lists
every sample in the output folder with its scenario and key numbers.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d

# Attenuation per nm (mass-thickness proxy, arbitrary but ordered by Z / density).
MU = {
    "vac": 0.0,
    "ptc": 0.006,   # Pt/C protective cap (amorphous)
    "ox": 0.004,    # ILD / STI oxide (amorphous)
    "si": 0.005,    # Si fin / sheet / substrate (crystalline)
    "epi": 0.009,   # SiGe source/drain epi (crystalline)
    "gate": 0.035,  # metal gate stack (polycrystalline)
    "w": 0.045,     # W contact (polycrystalline)
}
MATERIALS = list(MU)

# u classes (along gates), v classes (across structures)
U_GATE, U_CONTACT, U_GAP = 0, 1, 2
V_IN, V_OUT = 0, 1
N_UC, N_VC = 3, 2

DEVICE_BAND_NM = {"finfet": (320.0, 410.0), "gaa": (320.0, 410.0), "planar": (320.0, 470.0)}

# Every combination of these is one scenario. Default run = full grid once.
SCENARIO_AXES = {
    "arch": ["finfet", "gaa", "planar"],
    "beat": ["long", "medium", "short"],        # misalignment angle -> beat period
    "thickness": ["thin", "thick"],             # within the arch's valid range
    "diffraction": ["off", "weak", "strong"],   # strong = bend contours cross the lamella
    "prep": ["clean", "rough"],                 # wedge, curtain ripple, illumination
    "dose": ["low", "high"],                    # electrons per pixel
}


@dataclass
class Diffraction:
    regime: str = "off"
    length_nm: float = 12000.0
    xi_si: float = 60.0        # extinction distance, nm
    xi_epi: float = 55.0
    s_center: float = 0.0      # excitation error at lamella center, 1/nm
    s_span: float = 0.0        # peak-to-peak change of s along the lamella
    s_y: float = 0.0           # change of s over 1000 nm depth
    ds_epi: float = 0.0        # strain offset of SiGe epi
    lin: float = 1.0           # weight of the linear bend term
    waves: list = field(default_factory=list)  # [amp, period_nm, phase] smooth bending
    grain_w: float = 0.0       # extra attenuation per nm for W grains (x grain value 0..1)
    grain_gate: float = 0.0
    grain_seed: int = 0

    @property
    def enabled(self) -> bool:
        return self.regime != "off"

    def s_field(self, x_nm: np.ndarray, y_nm: np.ndarray) -> np.ndarray:
        """Excitation error, shape [len(x), len(y)]."""
        b = self.lin * (2.0 * x_nm / self.length_nm - 1.0)
        for amp, period, phase in self.waves:
            b = b + amp * np.sin(2 * np.pi * x_nm / period + phase)
        s = self.s_center + 0.5 * self.s_span * b
        return s[:, None] + self.s_y * (y_nm[None, :] / 1000.0 - 0.5)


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
    ripple_seed: int = 0
    diffraction: Diffraction = field(default_factory=Diffraction)

    @property
    def beat_period_nm(self) -> float:
        s = abs(math.sin(math.radians(self.theta_deg)))
        return float("inf") if s == 0 else self.struct_pitch / s


# ---------------------------------------------------------------------------
# Depth profiles: material at depth y for every (u class, v class)
# ---------------------------------------------------------------------------

def _mat_at(arch: str, uc: int, vc: int, y: float) -> str:
    vac_end, cap_end, gate_top, sti_bot = 60.0, 220.0, 320.0, 500.0
    inside = vc == V_IN
    if y < vac_end:
        return "vac"
    if y < cap_end:
        return "ptc"
    if y >= sti_bot:
        return "si"

    if arch == "finfet":
        fin_top, sti_top = 360.0, 410.0
        if y < gate_top:
            return "w" if uc == U_CONTACT else "ox"
        if y < fin_top:
            if uc == U_GATE:
                return "gate"
            if uc == U_CONTACT:
                return "w"
            return "epi" if inside else "ox"
        if y < sti_top:
            if inside:
                return "si" if uc == U_GATE else "epi"
            return "gate" if uc == U_GATE else "ox"
        return "si" if inside else "ox"  # STI between fins

    if arch == "gaa":
        sheets = [(352.0, 358.0), (367.0, 373.0), (382.0, 388.0)]
        stack_bot, sti_top, sd_top = 397.0, 410.0, 345.0
        if y < gate_top:
            return "w" if uc == U_CONTACT else "ox"
        if y < stack_bot:
            if uc == U_GATE:
                if inside and any(a <= y < b for a, b in sheets):
                    return "si"
                return "gate"  # gate metal wraps between and around sheets
            if y < sd_top:
                return "w" if uc == U_CONTACT else "ox"
            return "epi" if inside else "ox"
        if y < sti_top:
            if inside:
                return "si"
            return "gate" if uc == U_GATE else "ox"
        return "si" if inside else "ox"

    if arch == "planar":
        si_top = 380.0
        if y < gate_top:
            return "w" if uc == U_CONTACT else "ox"
        if y < si_top:
            if uc == U_GATE:
                return "gate"
            return "w" if uc == U_CONTACT else "ox"
        return "si" if inside else "ox"  # active vs STI

    raise ValueError(f"unknown arch {arch}")


def material_tables(arch: str, y: np.ndarray) -> dict:
    """Per (u,v) class combo and depth: mu, and indicator of each material.

    Returns dict of float32 arrays shaped [N_UC*N_VC, len(y)].
    """
    idx = np.empty((N_UC * N_VC, len(y)), dtype=np.int8)
    for uc in range(N_UC):
        for vc in range(N_VC):
            idx[uc * N_VC + vc] = [MATERIALS.index(_mat_at(arch, uc, vc, yy)) for yy in y]
    mu = np.array([MU[m] for m in MATERIALS], dtype=np.float32)
    tabs = {"mu": mu[idx]}
    for m in ("si", "epi", "gate", "w"):
        tabs[m] = (idx == MATERIALS.index(m)).astype(np.float32)
    return tabs


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def thickness_profile(g: Geometry, x_nm: np.ndarray, lamella_len: float) -> np.ndarray:
    """Lamella thickness along x: linear wedge plus smooth curtain-like ripple.

    The ripple is drawn on a fixed 1 nm grid over the full lamella from
    g.ripple_seed, so every render of this sample sees the same thickness.
    """
    grid = np.arange(0.0, lamella_len + 1.0, 1.0)
    ripple = np.random.default_rng(g.ripple_seed).standard_normal(len(grid))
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


def class_fractions(g: Geometry, x_nm: np.ndarray, t_x: np.ndarray, nz: int = 96) -> np.ndarray:
    """Fraction of each beam column (length t) in each (u,v) class: [len(x), 6].

    mu depends only on (u class, v class, y), so every path integral along z
    reduces to these fractions times t times a depth table.
    """
    zf = (np.arange(nz) + 0.5) / nz - 0.5
    uc, vc = _classes(g, x_nm[:, None], zf[None, :] * t_x[:, None])
    combo = uc.astype(np.int16) * N_VC + vc
    return np.stack([(combo == c).mean(axis=1) for c in range(N_UC * N_VC)], axis=1)


def two_beam_ig(c: np.ndarray, s: np.ndarray, xi: float) -> np.ndarray:
    """Diffracted-beam intensity for crystalline path c and excitation error s."""
    seff = np.sqrt(s * s + 1.0 / (xi * xi))
    return (np.sin(np.pi * c * seff) / (xi * seff)) ** 2


def grain_field(x_nm: np.ndarray, y_nm: np.ndarray, seed: int,
                cell_x: float = 12.0, cell_y: float = 30.0) -> np.ndarray:
    """Deterministic brick-like grain values in [0, 1], shape [len(x), len(y)].

    Hash-based so any region of the sample renders the same grains.
    """
    iy = np.floor(y_nm / cell_y).astype(np.int64)
    off = ((iy * 2246822519 + seed) & 0xFFFF) / 65535.0 * cell_x  # stagger rows
    ix = np.floor((x_nm[:, None] + off[None, :]) / cell_x).astype(np.int64)
    h = (ix * 73856093) ^ (iy[None, :] * 19349663) ^ seed
    h = (h * 2654435761) & 0xFFFFFFFF
    return (h % 65536).astype(np.float32) / 65535.0


def render(g: Geometry, x0: float, x1: float, y0: float, y1: float, px: float,
           t_fn, ss: int = 2, nz: int = 96, chunk_px: int = 1024) -> np.ndarray:
    """Noise-free bright-field image over [x0,x1) x [y0,y1) nm at px nm/pixel."""
    nx = int(round((x1 - x0) / px))
    ny = int(round((y1 - y0) / px))
    ys = y0 + (np.arange(ny * ss) + 0.5) * px / ss
    tabs = material_tables(g.arch, ys)
    d = g.diffraction
    out = np.empty((ny, nx), dtype=np.float32)
    for c0 in range(0, nx, chunk_px):
        c1 = min(nx, c0 + chunk_px)
        xs = x0 + (np.arange(c0 * ss, c1 * ss) + 0.5) * px / ss
        t = t_fn(xs)
        tf = (class_fractions(g, xs, t, nz) * t[:, None]).astype(np.float32)
        img = np.exp(-(tf @ tabs["mu"]))                     # [n_x, n_y]
        if d.enabled:
            s = d.s_field(xs, ys)
            img *= 1.0 - two_beam_ig(tf @ tabs["si"], s, d.xi_si)
            img *= 1.0 - two_beam_ig(tf @ tabs["epi"], s + d.ds_epi, d.xi_epi)
            if d.grain_w > 0 or d.grain_gate > 0:
                gw = grain_field(xs, ys, d.grain_seed)
                gg = grain_field(xs, ys, d.grain_seed + 1, cell_x=8.0, cell_y=12.0)
                img *= np.exp(-(d.grain_w * gw * (tf @ tabs["w"])
                                + d.grain_gate * gg * (tf @ tabs["gate"])))
        out[:, c0:c1] = img.T.reshape(ny, ss, c1 - c0, ss).mean(axis=(1, 3))
    return out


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
    Geometry only: diffraction contrast does not change the label.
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
# Scenarios
# ---------------------------------------------------------------------------

BEAT_THETA_DEG = {"long": (0.10, 0.22), "medium": (0.22, 0.45), "short": (0.45, 1.0)}
DOSE = {"low": {"lowmag": (80, 200), "highmag": (20, 60)},
        "high": {"lowmag": (500, 1500), "highmag": (150, 400)}}


def scenario_grid(filters: dict | None = None) -> list[dict]:
    """All combinations of SCENARIO_AXES, optionally restricted per axis."""
    filters = filters or {}
    axes = {k: [v for v in vals if k not in filters or v in filters[k]]
            for k, vals in SCENARIO_AXES.items()}
    for k, vals in axes.items():
        if not vals:
            raise ValueError(f"no values left for axis {k!r}; choose from {SCENARIO_AXES[k]}")
    keys = list(axes)
    return [dict(zip(keys, combo)) for combo in itertools.product(*axes.values())]


def _thickness_range(arch: str, sp: float, sw: float) -> tuple[float, float]:
    if arch == "finfet":   # thin fin must fit in the slab, slab must fit between fins
        return sw + 5, max(sw + 6, sp - sw - 2)
    if arch == "gaa":      # slab must fit inside a sheet
        return 8.0, max(9.0, sw - 5)
    return 30.0, 80.0


def sample_diffraction(regime: str, length_nm: float, rng: np.random.Generator) -> Diffraction:
    if regime == "off":
        return Diffraction(regime="off", length_nm=length_nm)
    n_waves = int(rng.integers(1, 4))
    w = rng.dirichlet(np.ones(n_waves + 1))  # split bend amplitude: linear + waves
    waves = [[float(w[i + 1]), float(rng.uniform(1500, 8000)), float(rng.uniform(0, 2 * np.pi))]
             for i in range(n_waves)]
    if regime == "weak":   # near but never at Bragg: faint, smooth modulation
        span = rng.uniform(0.005, 0.02)
        center = rng.choice([-1, 1]) * rng.uniform(0.03, 0.07)
        gw, gg = rng.uniform(0.0, 0.006), rng.uniform(0.0, 0.004)
    else:                  # strong: s crosses zero -> bend contours on the lamella
        span = rng.uniform(0.05, 0.4)  # broad (thin, little bending) to narrow contours
        center = rng.uniform(-0.4, 0.4) * span
        gw, gg = rng.uniform(0.005, 0.02), rng.uniform(0.003, 0.012)
    return Diffraction(
        regime=regime, length_nm=length_nm,
        xi_si=float(rng.uniform(50, 80)), xi_epi=float(rng.uniform(45, 70)),
        s_center=float(center), s_span=float(span),
        s_y=float(rng.uniform(-0.3, 0.3) * span), ds_epi=float(rng.uniform(-0.01, 0.01)),
        lin=float(w[0]), waves=waves,
        grain_w=float(gw), grain_gate=float(gg), grain_seed=int(rng.integers(2**31)),
    )


def sample_geometry(sc: dict, length_nm: float, rng: np.random.Generator) -> Geometry:
    arch = sc["arch"]
    if arch == "finfet":
        sp, sw = rng.uniform(24, 34), rng.uniform(5, 8)
        gp, gl = rng.uniform(42, 57), rng.uniform(14, 20)
    elif arch == "gaa":
        sw = rng.uniform(18, 40)
        sp = sw + rng.uniform(15, 30)
        gp, gl = rng.uniform(42, 50), rng.uniform(14, 18)
    elif arch == "planar":
        sp = rng.uniform(300, 500)
        sw = sp * rng.uniform(0.5, 0.75)
        gp, gl = rng.uniform(80, 120), rng.uniform(25, 35)
    else:
        raise ValueError(arch)
    lo, hi = _thickness_range(arch, sp, sw)
    mid = (lo + hi) / 2
    t = rng.uniform(lo, mid) if sc["thickness"] == "thin" else rng.uniform(mid, hi)
    th = rng.uniform(*BEAT_THETA_DEG[sc["beat"]]) * rng.choice([-1, 1])
    if sc["prep"] == "clean":
        wedge, curtain = rng.uniform(-0.05, 0.05), rng.uniform(0.0, 0.01)
    else:
        wedge = rng.choice([-1, 1]) * rng.uniform(0.15, 0.35)
        curtain = rng.uniform(0.04, 0.10)
    return Geometry(
        arch=arch, gate_pitch=float(gp), gate_len=float(gl), contact_width=14.0,
        struct_pitch=float(sp), struct_width=float(sw), thickness=float(t),
        theta_deg=float(th), u0=float(rng.uniform(0, gp)), v0=float(rng.uniform(0, sp)),
        wedge=float(wedge), curtain_amp=float(curtain), ripple_seed=int(rng.integers(2**31)),
        diffraction=sample_diffraction(sc["diffraction"], length_nm, rng),
    )


def sample_name(i: int, sc: dict) -> str:
    return f"s{i:05d}_" + "_".join(sc[k] for k in SCENARIO_AXES)


# ---------------------------------------------------------------------------
# One sample
# ---------------------------------------------------------------------------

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


def make_sample(i: int, sc: dict, cfg: dict) -> dict:
    """Render one sample. Deterministic in (cfg['seed'], i) regardless of workers."""
    out = Path(cfg["out"])
    name = sample_name(i, sc)
    jpath = out / f"{name}.json"
    if jpath.exists() and not cfg["overwrite"]:
        return json.loads(jpath.read_text())

    rng = np.random.default_rng([cfg["seed"], i])
    L = cfg["lamella_um"] * 1000.0
    g = sample_geometry(sc, L, rng)

    def t_fn(x):
        return thickness_profile(g, x, L)

    dose_lo, dose_hi = DOSE[sc["dose"]]["lowmag"], DOSE[sc["dose"]]["highmag"]
    illum = rng.uniform(0.0, 0.05) if sc["prep"] == "clean" else rng.uniform(0.1, 0.25)

    px_lo = cfg["lowmag_px_nm"]
    clean = render(g, 0.0, L, 0.0, g.height, px_lo, t_fn, ss=2)
    lm = degrade(clean, rng, dose=rng.uniform(*dose_lo), blur_px=rng.uniform(0.6, 1.2),
                 read_noise=2.0, illum=illum, texture=0.03)
    x_cols = (np.arange(lm.shape[1]) + 0.5) * px_lo
    good = good_mask(g, x_cols, t_fn(x_cols))
    tifffile.imwrite(out / f"{name}_lowmag.tif", lm, compression="zlib")
    _preview(lm, good, out / f"{name}_preview.png")

    # high-mag crops of the same sample; mostly inside good intervals, like an archive
    px_hi = cfg["highmag_px_nm"]
    fov = cfg["highmag_size"] * px_hi
    band = DEVICE_BAND_NM[sc["arch"]]
    yc = (band[0] + band[1]) / 2.0
    y0 = float(np.clip(yc - fov / 2, 0, max(0.0, g.height - fov)))
    good_runs = [(s * px_lo, e * px_lo) for s, e in runs(good) if (e - s) * px_lo >= fov]
    hms = []
    for j in range(cfg["highmag_per_image"]):
        if good_runs and rng.random() < cfg["highmag_good_frac"]:
            a, b = good_runs[rng.integers(len(good_runs))]
            xc = rng.uniform(a + fov / 2, b - fov / 2)
        else:
            xc = rng.uniform(fov / 2, L - fov / 2)
        x0 = xc - fov / 2
        hc = render(g, x0, x0 + fov, y0, y0 + fov, px_hi, t_fn, ss=1)
        hm = degrade(hc, rng, dose=rng.uniform(*dose_hi), blur_px=rng.uniform(1.0, 2.0),
                     read_noise=1.0, illum=rng.uniform(0.0, 0.05), texture=0.02)
        hpath = out / f"{name}_hm_{j}.tif"
        tifffile.imwrite(hpath, hm, compression="zlib")
        xs = np.linspace(x0, x0 + fov, 64)
        hms.append({
            "file": hpath.name, "x_center_nm": float(xc), "y_center_nm": float(y0 + fov / 2),
            "x_center_lowmag_px": float(xc / px_lo), "y_center_lowmag_px": float((y0 + fov / 2) / px_lo),
            "fov_nm": float(fov), "fully_good": bool(good_mask(g, xs, t_fn(xs)).all()),
        })

    meta = {
        "name": name,
        "index": i,
        "seed": cfg["seed"],
        "scenario": sc,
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
        "highmag": {"pixel_size_nm": px_hi, "size_px": cfg["highmag_size"], "crops": hms},
    }
    jpath.write_text(json.dumps(meta, indent=2))
    return meta


def _work(job):
    i, sc, cfg = job
    t0 = time.time()
    meta = make_sample(i, sc, cfg)
    return meta, time.time() - t0


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

MANIFEST_COLS = ["name", "index", *SCENARIO_AXES, "theta_deg", "thickness_nm", "struct_pitch_nm",
                 "struct_width_nm", "gate_pitch_nm", "beat_period_nm", "good_fraction",
                 "n_good_intervals", "n_highmag", "lowmag_file", "json"]


def write_manifest(out: Path) -> int:
    rows = []
    for jp in sorted(out.glob("s*.json")):
        m = json.loads(jp.read_text())
        g = m["geometry"]
        rows.append({
            "name": m["name"], "index": m["index"], **m["scenario"],
            "theta_deg": round(g["theta_deg"], 4), "thickness_nm": round(g["thickness"], 2),
            "struct_pitch_nm": round(g["struct_pitch"], 2), "struct_width_nm": round(g["struct_width"], 2),
            "gate_pitch_nm": round(g["gate_pitch"], 2), "beat_period_nm": round(m["beat_period_nm"], 1),
            "good_fraction": round(m["good_fraction"], 4), "n_good_intervals": len(m["good_intervals_px"]),
            "n_highmag": len(m["highmag"]["crops"]), "lowmag_file": m["lowmag"]["file"], "json": jp.name,
        })
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_jobs(args) -> list[tuple[int, dict]]:
    filters = {k: [v.strip() for v in getattr(args, k).split(",")]
               for k in SCENARIO_AXES if getattr(args, k) != "all"}
    grid = scenario_grid(filters)
    order = np.random.default_rng(args.seed).permutation(len(grid))  # balanced prefixes
    grid = [grid[k] for k in order]
    n = args.count if args.count > 0 else len(grid) * args.repeats
    return [(args.start + k, grid[k % len(grid)]) for k in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate procedural tilted-cut TEM cross-sections. "
                    "Default: every scenario combination once.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=0,
                    help="number of samples; 0 = full scenario grid x --repeats (default)")
    ap.add_argument("--repeats", type=int, default=1, help="passes over the scenario grid")
    ap.add_argument("--start", type=int, default=0, help="first sample index (to add to an existing set)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--overwrite", action="store_true", help="re-render samples that already exist")
    for k, vals in SCENARIO_AXES.items():
        ap.add_argument(f"--{k}", default="all", help=f"comma list from {vals} (default all)")
    ap.add_argument("--lamella-um", type=float, default=12.0)
    ap.add_argument("--lowmag-px-nm", type=float, default=1.1, help="~13kx on a 4k camera")
    ap.add_argument("--highmag-px-nm", type=float, default=0.16, help="~88kx on a 4k camera")
    ap.add_argument("--highmag-size", type=int, default=2048, help="crop size in px (4096 = full frame)")
    ap.add_argument("--highmag-per-image", type=int, default=2)
    ap.add_argument("--highmag-good-frac", type=float, default=0.8,
                    help="fraction of high-mag crops placed inside good intervals")
    ap.add_argument("--dry-run", action="store_true", help="list what would be generated and exit")
    args = ap.parse_args()

    jobs = build_jobs(args)
    lm_mb = (args.lamella_um * 1000 / args.lowmag_px_nm) * (1000 / args.lowmag_px_nm) * 2 / 1e6
    hm_mb = args.highmag_size ** 2 * 2 / 1e6 * args.highmag_per_image
    print(f"[bench] {len(jobs)} samples over {len(scenario_grid())} possible scenarios, "
          f"{args.workers} workers -> {args.out}")
    print(f"[bench] up to ~{len(jobs) * (lm_mb + hm_mb) / 1000:.1f} GB before compression "
          f"({lm_mb:.0f} MB low-mag + {hm_mb:.0f} MB high-mag per sample)")
    if args.dry_run:
        for i, sc in jobs:
            print(sample_name(i, sc))
        return

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool))}
    cfg["out"] = str(args.out)
    work = [(i, sc, cfg) for i, sc in jobs]
    t0 = time.time()
    done = 0
    try:
        if args.workers > 1:
            with Pool(args.workers) as pool:
                for meta, dt in pool.imap_unordered(_work, work):
                    done += 1
                    _report(meta, dt, done, len(work), t0)
        else:
            for job in work:
                meta, dt = _work(job)
                done += 1
                _report(meta, dt, done, len(work), t0)
    finally:
        n = write_manifest(args.out)
        print(f"[bench] manifest.csv: {n} samples in {args.out}")


def _report(meta: dict, dt: float, done: int, total: int, t0: float) -> None:
    eta = (time.time() - t0) / done * (total - done)
    print(f"[bench] {done}/{total} {meta['name']}: beat={meta['beat_period_nm'] / 1000:.2f} um, "
          f"good={meta['good_fraction']:.0%}, {dt:.1f}s, eta {eta / 60:.1f} min", flush=True)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
