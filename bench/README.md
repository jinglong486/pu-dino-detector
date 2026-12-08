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

## Quick start

```bash
pip install numpy scipy tifffile pillow
python bench/xsection_bench.py --out bench_out            # full scenario grid: 216 samples
python -m pytest bench
```

The default run renders **every scenario combination once** (below) in
parallel. Each sample takes about 10 s on one core and about 33 MB on disk,
so the full grid is about 7 GB, and about 15 min on 3 workers.
Useful options:

| Option | Effect |
| :--- | :--- |
| `--repeats N` | N passes over the grid, each with fresh random parameters |
| `--count N` | exactly N samples, cycling through the grid in a balanced, shuffled order |
| `--arch gaa,finfet`, `--diffraction strong`, ... | restrict any scenario axis |
| `--workers N` | parallel processes (default: CPU count - 1, at most 8) |
| `--start N` | first sample index, to add to an existing folder |
| `--overwrite` | re-render; otherwise existing samples are skipped, so an interrupted run resumes |
| `--dry-run` | print the sample list and disk estimate, render nothing |
| `--highmag-size`, `--highmag-per-image`, `--highmag-good-frac` | high-mag crops |
| `--lowmag-px-nm`, `--highmag-px-nm`, `--lamella-um` | imaging setup (defaults ~13kx, ~88kx, 12 um) |

Sample `i` with seed `s` is the same image whatever the worker count or run
order.

## Scenarios

Every combination of these axes is one scenario (3 x 3 x 2 x 3 x 2 x 2 = 216):

| Axis | Values | What changes |
| :--- | :--- | :--- |
| `arch` | `finfet`, `gaa`, `planar` | device type (below) |
| `beat` | `long`, `medium`, `short` | misalignment 0.10–0.22 / 0.22–0.45 / 0.45–1.0 deg |
| `thickness` | `thin`, `thick` | lower / upper half of the architecture's valid thickness range |
| `diffraction` | `off`, `weak`, `strong` | none / faint modulation near Bragg / bend contours crossing the lamella |
| `prep` | `clean`, `rough` | thickness wedge ±5% vs ±15–35%, curtain ripple ≤1% vs 4–10%, illumination gradient |
| `dose` | `low`, `high` | low-mag 80–200 vs 500–1500 e/px, high-mag 20–60 vs 150–400 e/px |

Within a scenario, all other parameters are drawn at random: pitches, widths,
gate length, phases, extinction distances, bend shape, grain strength, blur.

### Device types

| | Structure across the beam (drives the beat) | Gates along the lamella |
| :--- | :--- | :--- |
| `finfet` | fins 5–8 nm wide, 24–34 nm pitch, SiGe S/D epi, STI | 14–20 nm long, 42–57 nm pitch, W trench contacts |
| `gaa` | 3 Si sheets (6 nm thick, 9 nm apart), 18–40 nm wide, stacks 15–30 nm apart, gate metal between sheets | 14–18 nm long, 42–50 nm pitch |
| `planar` | active areas, 300–500 nm pitch; beat far longer than the lamella, so a near-constant control | 25–35 nm long, 80–120 nm pitch |

All share the vertical stack: vacuum, Pt/C cap, oxide with W contacts, device
layer, STI, Si substrate.

## Contrast model

1. **Mass-thickness:** `I = exp(-integral mu dz)`, with `mu` per material
   (vacuum, Pt/C, oxide, Si, SiGe, metal gate, W) ordered by density.
2. **Diffraction contrast (two-beam):** crystalline Si and SiGe scatter into a
   Bragg beam that the objective aperture removes. For crystalline path `c` and
   excitation error `s`:

   ```
   I_g = sin^2(pi c s_eff) / (xi s_eff)^2,   s_eff = sqrt(s^2 + 1/xi^2)
   bright field  *=  (1 - I_g)
   ```

   `s` varies smoothly along the lamella (a linear tilt plus 1–3 slow bends)
   and slightly with depth. This produces **bend contours**: dark bands where
   `s` crosses zero, broad for thin lamellae and narrow for strong bending.
   It also produces **thickness fringes**, where `c` changes along a wedge.
   SiGe epi has its own strain offset and extinction distance, so it can go
   dark where the Si does not. Fins, sheets and substrate all take part, so
   a device region can look darker or lighter depending on where it sits on
   a contour.
3. **Grain contrast:** W contacts and metal gates get extra attenuation from a
   brick-like grain field (W grains ~12 x 30 nm, gate grains ~8 x 12 nm).

All fields are defined in nm on the sample, so the low-mag image and the
high-mag crops of one sample agree (checked in the tests).

The good-interval labels are geometric only: diffraction contrast changes how
a region looks, not whether the slab holds one structure cleanly.

## Output

Per sample, named `s<index>_<arch>_<beat>_<thickness>_<diffraction>_<prep>_<dose>`:

| File | Content |
| :--- | :--- |
| `<name>_lowmag.tif` | uint16 (zlib), full lamella at ~1.1 nm/px |
| `<name>_preview.png` | 8-bit preview; top strip green = good columns |
| `<name>_hm_<j>.tif` | high-mag crops at ~0.16 nm/px, 80% inside good intervals, like an archive |
| `<name>.json` | scenario, all geometry and diffraction parameters, beat period, `good_intervals_px` / `_nm`, device band rows, high-mag crop positions in low-mag pixels and whether each is fully good |

`manifest.csv` in the output folder has one row per sample: scenario columns,
angle, thickness, pitches, beat period, good fraction, number of good
intervals. It is rebuilt at the end of every run, so filter it with pandas to
build train and test splits.

## Using it

- **Detector evaluation:** a proposed high-mag frame counts as acceptable if it
  lies fully inside one of `good_intervals_px`. Report precision@K and how many
  good intervals the top K cover.
- **Unpaired setting (matches production):** take high-mag crops from one set
  of samples and low-mag maps from a disjoint set. The crops of a sample are
  paired with its own low-mag only for checking.
- **Hold out whole scenarios:** e.g. train on `diffraction=off,weak`, test on
  `strong`; or train on `finfet` and test on `gaa`. This shows whether the
  model learned "clean device structure" or just one look.
- **Baselines to beat:** the fin-band intensity along x, and local spectral
  strength at the gate pitch. Bend contours and wedges are what make the naive
  intensity baseline fail.

## Limits: what it does not model

- Diffraction is a two-beam approximation at a single reflection. There is no
  many-beam / zone-axis dynamical scattering, no phase or Fresnel contrast,
  and no strain fields around individual structures.
- No real FIB curtaining (only a smooth thickness ripple), amorphized surface
  layers, redeposition, contamination, holes or lamella edges.
- No BEOL metal, spacers, liners, gate dielectric, defects, edge roughness or
  structure-to-structure process variation.

Images are cleaner and more regular than real TEM. Treat the bench as a test of
whether a method *can* find good intervals and how it fails, not as a predictor
of performance on real data. Real numbers need real low-mag maps with labeled
good intervals.
