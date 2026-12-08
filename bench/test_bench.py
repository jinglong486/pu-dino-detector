"""Sanity checks for the procedural cross-section bench.  Run: python -m pytest bench"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xsection_bench import Geometry, good_mask, render, runs  # noqa: E402


def _fin(theta=0.4, t=14.0):
    return Geometry(arch="finfet", gate_pitch=48, gate_len=16, contact_width=14,
                    struct_pitch=30, struct_width=7, thickness=t, theta_deg=theta,
                    u0=0.0, v0=3.0)


def test_good_intervals_repeat_with_beat_period():
    g = _fin()
    x = np.arange(0, 40000, 1.0)
    starts = [s for s, _ in runs(good_mask(g, x, np.full_like(x, g.thickness)))]
    assert len(starts) >= 4
    spacing = np.diff(starts[1:]).mean()  # first run may be clipped at x=0
    assert abs(spacing - g.beat_period_nm) / g.beat_period_nm < 0.01


def test_good_fraction_matches_geometry():
    # thin fin inside a thicker slab; the 90% overlap rule lets 10% of the fin
    # stick out on either side, so the good fraction is (t - 0.8 w) / pitch
    g = _fin(t=14.0)
    x = np.arange(0, 200000, 1.0)
    frac = good_mask(g, x, np.full_like(x, g.thickness)).mean()
    assert abs(frac - (14 - 0.8 * 7) / 30) < 0.01


def test_fin_visible_only_in_good_columns():
    g = _fin()
    t_fn = lambda x: np.full_like(x, g.thickness)  # noqa: E731
    x = np.arange(0, 8000, 1.0)
    good = good_mask(g, x, t_fn(x))
    img = render(g, 0, 8000, 360, 405, 1.0, t_fn, ss=1)
    # inside gates, a fin in the slab replaces metal with Si -> brighter
    gate_cols = np.mod(x * math.cos(math.radians(g.theta_deg)) + g.u0, g.gate_pitch) < g.gate_len
    col = img.mean(axis=0)
    assert col[gate_cols & good].mean() > col[gate_cols & ~good].mean() + 0.05


def test_scenario_grid_is_full_factorial():
    from xsection_bench import SCENARIO_AXES, scenario_grid
    grid = scenario_grid()
    n = int(np.prod([len(v) for v in SCENARIO_AXES.values()]))
    assert len(grid) == n == 216
    assert len({tuple(sorted(sc.items())) for sc in grid}) == n
    sub = scenario_grid({"arch": ["gaa"], "diffraction": ["strong", "off"]})
    assert len(sub) == n // 3 // 3 * 2 and all(sc["arch"] == "gaa" for sc in sub)


def test_bend_contour_follows_two_beam_formula():
    from xsection_bench import Diffraction, two_beam_ig
    t = 20.0
    t_fn = lambda x: np.full_like(x, t)  # noqa: E731
    plain = _fin(t=t)
    bent = _fin(t=t)
    bent.diffraction = Diffraction(regime="strong", length_nm=4000, xi_si=60, s_center=0.0,
                                   s_span=0.0, lin=0.0, waves=[])
    rows = (600, 700)  # substrate: crystalline path = t everywhere
    a = render(plain, 0, 2000, *rows, 1.0, t_fn, ss=1)
    b = render(bent, 0, 2000, *rows, 1.0, t_fn, ss=1)
    expected = 1 - two_beam_ig(np.array(t), np.array(0.0), 60.0)
    assert np.allclose(b / a, expected, rtol=1e-4)


def test_lowmag_and_highmag_render_the_same_sample():
    from xsection_bench import sample_geometry, thickness_profile
    rng = np.random.default_rng(3)
    sc = {"arch": "finfet", "beat": "short", "thickness": "thin",
          "diffraction": "strong", "prep": "rough", "dose": "high"}
    g = sample_geometry(sc, 12000.0, rng)
    t_fn = lambda x: thickness_profile(g, x, 12000.0)  # noqa: E731
    lo = render(g, 3000, 3300, 300, 600, 1.0, t_fn, ss=1)
    hi = render(g, 3000, 3300, 300, 600, 0.1, t_fn, ss=1)
    hi_binned = hi.reshape(lo.shape[0], 10, lo.shape[1], 10).mean(axis=(1, 3))
    assert np.abs(hi_binned - lo).mean() < 0.02
