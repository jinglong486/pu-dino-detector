# Procedural cross-section bench

A public stand-in for semiconductor TEM cross-sections, built to reproduce the
effect that makes high-mag targeting hard: **imageable areas that appear and
disappear along a tilted-cut lamella.**

## The effect

A TEM image projects through the whole lamella thickness `t`. If the lamella is
rotated by a small angle `theta` from the fin / nanosheet direction, the slab
slides sideways across the structures as you move along it. Fins or sheets go
in and out of the slab with a beat period

```
L = struct_pitch / sin(theta)        e.g. 30 nm pitch, 0.5 deg  ->  L ~ 3.4 um
```

Inside a **good interval** the slab holds exactly one structure cleanly: a thin
fin sits fully inside the slab, or the slab sits fully inside a wide sheet.
Outside it the slab sits between structures or cuts through two at once, and
the device looks blank or blurred. Good intervals are usually several high-mag
frames wide, and finding them is the targeting problem.

| Good interval | Between fins |
| :--- | :--- |
| Fin visible through the lower half of each gate | Gates are solid metal |

## What it renders

Three architectures, each a 3D structure periodic in two directions (gates
along the lamella, fins / sheets / active areas into the beam):

- `finfet`: fins under gates, S/D epi, STI, trench contacts.
- `gaa`: three-sheet nanosheet stacks with gate metal wrapping between sheets.
- `planar`: wide active areas. Their pitch is hundreds of nm, so the beat is far
  longer than the lamella. This is a control with almost no alternation.

Per sample, all with the same geometry:

| File | Content |
| :--- | :--- |
| `<name>_lowmag.tif` | uint16, full 12 um lamella at ~1.1 nm/px (~13kx) |
| `<name>_preview.png` | 8-bit preview; top strip green = good columns |
| `<name>_hm_<j>.tif` | high-mag crops at ~0.16 nm/px (~88kx), 80% placed in good intervals, like an archive |
| `<name>.json` | geometry, beat period, `good_intervals_px` / `_nm`, device band rows, high-mag crop positions in low-mag pixels and whether each is fully good |

Randomized per sample: pitches, widths, gate length, thickness, angle (0.15–0.6
deg either way), phase, thickness wedge, curtain-like thickness ripple, dose,
blur, illumination gradient.

```bash
pip install numpy scipy tifffile pillow
python bench/xsection_bench.py --out bench_out --count 12 --seed 0
python bench/xsection_bench.py --out bench_out --count 4 --arch gaa --highmag-size 4096
python -m pytest bench
```

About 4 s per sample on a CPU.

## Using it

- **Detector evaluation:** a proposed high-mag frame counts as acceptable if it
  lies fully inside one of `good_intervals_px`. Report precision@K and how many
  good intervals the top K cover.
- **Unpaired setting (matches production):** take high-mag crops from one set
  of samples and low-mag maps from a disjoint set, by seed or by sample index.
  The crops of a sample are paired with its own low-mag only for checking.
- **Leave-one-architecture-out:** train with `finfet` only and test on `gaa`,
  to see whether the model learned "clean device structure" rather than one
  shape.
- **Baselines to beat:** the fin-band intensity along x, and local spectral
  strength at the gate pitch. Both should rise inside good intervals.

## Limits: what it does not model

Contrast is mass-thickness only: `I = exp(-integral mu dz)` with made-up `mu`
values ordered by density. Missing:

- diffraction contrast in crystalline Si, bend contours, Fresnel fringes
- real FIB curtaining, amorphized surface layers, redeposition, contamination
- BEOL metal layers, spacers, liners, gate dielectric
- realistic edge roughness and run-to-run process variation

Images are cleaner and more regular than real TEM. Treat the bench as a test of
whether a method *can* find good intervals and how it fails, not as a predictor
of performance on real data. Real numbers need real low-mag maps with labeled
good intervals.
