# Disordered media without Rayleigh scattering

[![Data and code](https://img.shields.io/badge/data%20and%20code-10.5281%2Fzenodo.25613491-1f4fd8)](https://doi.org/10.5281/zenodo.25613491)
[![Preprint](https://img.shields.io/badge/preprint-10.5281%2Fzenodo.25638365-d81f2a)](https://doi.org/10.5281/zenodo.25638365)

Particle shapes, code and data for the article of this title by Hyoseok Park, Department of Physics, Chungnam National University, Daejeon, Republic of Korea. The article is available as a [preprint](https://doi.org/10.5281/zenodo.25638365) (December 2026, not peer reviewed).

In a disordered medium of small identical spheres the scattered power rises as the fourth power of the frequency at long wavelengths (Rayleigh scattering). Placing the spheres at stealthy hyperuniform positions does not remove this term, because each of them has other neighbors and therefore another local field. The particles in this repository have shapes for which a static field is uniform inside each particle and the same in all of them. With equal heights of the paraboloids described below, or with heights adjusted to make the filled volume stealthy, the fourth-power term vanishes, also at random positions. The scattering that is left grows roughly as the eighth power of the frequency in three dimensions and as the seventh in two. This repository holds such media in two and three dimensions, the programs that make them, and the calculations of the light in them.

All results are numerical. No sample has been made. In three dimensions absorption is neglected.

![Membrane on paraboloids, section, and the resulting particles](docs/images/construction.png)

Construction of the shapes, shown in two dimensions for random positions. A membrane rests on equal paraboloids, one at each particle position. The regions of contact are the particles.

![Field inside identical spheres at random and stealthy positions and inside shaped particles](docs/images/fields.png)

Deviation of the static field from its mean, (a) for identical spheres at random positions, (b) for identical spheres at stealthy positions and (c) for shaped particles at the positions of (a) (permittivity 12, volume fraction 0.2, cube of edge 5*a* cut out of a periodic box). (d) Ratio of the spacing *a* to the mean free path &#8467; against the wave number *k* of light in the three media.

![Waves in slabs of spheres and of shaped particles, transmission and scattered fraction](docs/images/slabs.png)

A wave enters slabs of 400 spacings from the left (*ka* = 1.34, permittivity 12): (a) identical spheres at random positions, (b) identical spheres at stealthy positions and (c) shaped particles at the positions of (a). (d) Power transmitted without deflection against the thickness. At 800 spacings and *ka* about 1 it is 57 %, 94 % and 99.9 %. (e) Fraction of the power scattered by slabs of 800 spacings. (f) Transmission of these slabs against the wavelength in the host, all calculated points; the lines are fits of exp(&minus;*Ak*&#8308;) for the spheres and exp(&minus;*Bk*&#8312;) for the shaped particles. The shaped particles transmit more than 99 % at all calculated wavelengths from 5.7*a* to 25.7*a*.

## The media

All lengths are in units of the mean spacing *a*, so that the number density is 1. Permittivities are relative to that of the host.

| files in [`media/`](media) | what |
|---|---|
| `boxes/512_*.npy`, `boxes/1728_*.npy` | positions in periodic cubes of 512 or 1728 particles, array (N, 3), in units of *a*, edge of the cube N<sup>1/3</sup> |
| `boxes/*_n*_M*.npz` | shaped particles in these cubes, and in one of 216 particles for the test with errors of size and position (Table S7), volume fraction 0.2 |
| `slabs/pat_einc@12_H800.npz` | shaped particles at random positions in a cell of 16 &times; 16 &times; 800, 204,800 particles, volume fraction 0.2, heights for 12 cells per spacing (Fig. 4(c, d)) |
| `slabs/pat_einc@16_H800.npz` | the same particles, heights for 16 cells per spacing (Fig. 4(e, f)) |
| `slabs/pat_einc_H800.npz`, `slabs/pat_einc@12_H200.npz` | the same for 9 cells per spacing, and 51,200 particles in a cell of 16 &times; 16 &times; 200 |
| `slabs/pat_ball_H800.npz` | identical spheres at the positions of the slab of 800 spacings, volume fraction 0.2 |
| `slabs/pat_ball_sh83_H800.npz` | identical spheres at stealthy positions, window 3.1/*a*, least distance 0.83*a*, same cell, number and volume fraction |
| `slabs/pat_ball_sh83_H120.npz`, `slabs/sh83_L12_H*.npy` | stealthy positions of the same kind in thinner slabs, for the test of the grid (16 &times; 16 &times; 120) and with 12 &times; 12 &times; 48 and 12 &times; 12 &times; 96 |
| `slabs/pat_*.npz` (others) | positions of 204,800 identical spheres with a smooth edge, volume fraction 0.1 |
| `rods/*.npz` | contours of shaped rods, area fraction 0.35; `r500_1_M24` and `s500_0_M24` are the media of the static values in two dimensions in the Supplemental Material |
| `spheres_sharp/*.npz` | positions of identical spheres before (`x0`) and after (`x`) the search in periodic cubes, in units of the edge of the cube, volume fraction 0.1, names KIND_N_window_seed. The positions `x0` are the stealthy patterns of the test of Eq. (5), with windows of 2.03/*a* to 4.15/*a* and a least distance of 0.726*a*. `data/search/law.jsonl` lists the 209 of them. Files of the kinds `one`, `two`, `alld` and `pair` hold `x0` only |
| `spheres_smooth/*.npz`, `polarization/*.npz` | positions in periodic cubes, in units of the edge of the cube |

In the names `rsa` or `R` stands for random positions (random sequential addition), `sh83` for stealthy ones with the window 3.1/*a* and the least distance 0.83*a* (all stealthy positions of Figs. 1, 2 and 4; the box of 216 particles of Table S7 has 4.91/*a* and 0.83*a*), `shu`, `sh` or `S` for other stealthy ones, `einc` and `tuned` for shaped particles, `ball` and `spheres` for identical spheres, `rule` for positions at which the density and the dipole fields of the neighbors have no Fourier component in the window, and `all` and `relax` for positions solved for a permittivity of 12.

**Shaped particles in three dimensions.** A medium is stored as positions `x` and heights `h`. The particles are the regions in which the smallest function *u* with

*u* &ge; max<sub>*i*</sub>(*h<sub>i</sub>* &minus; |**r** &minus; **r**<sub>*i*</sub>|&sup2;/2) and &nabla;&sup2;*u* &le; 3*f*/(1 &minus; *f*)

touches the paraboloids on the right. The map of the particles on a grid is calculated from this on a CPU:

```bash
cd boxes
python shape.py ../media/boxes/512_sh83_0_n192_M14.npz 96 map.npz      # 12 cells per spacing, some seconds
```

`map.npz` holds the share of every grid cell that is filled (`s`, periodic) and the edge of the cube (`L`). The heights in the files are adjusted so that the volume of the particles, too, is stealthy for |**Q**| < 3.1/*a* (3.31/*a* in the box of 216 particles). They belong to the grid in the name of the file (`n` cells per edge). On another grid the volume is stealthy only approximately. The fields inside are equal for any heights. The heights change only the volumes: with equal heights the fluctuations of the filled volume are small at long wavelengths, with adjusted heights they vanish in the window. The files also contain the volume `V` of each particle, its half axes `axes` (ellipsoid with the same second moments) and the distance `centre` of its centroid from its point.

**Rods.** Rod *i* has its centroid at the complex number `x[i]` (depth + i &times; width) and the radii `r[i]` at 96 equally spaced angles from 0 to 2&pi;:

```python
import numpy as np
z = np.load('media/rods/f1265_0.npz')
t = 2*np.pi*np.arange(96)/96
contours = z['x'][:, None] + z['r']*np.exp(1j*t)      # (1265, 96), in units of a
```

`r500_1` (random positions) and `s500_0` (stealthy positions) fill a periodic square of edge `L`. `r500_1_M24` and `s500_0_M24` are the same media refined with 24 multipole orders and 160 angles (use 160 instead of 96 above). From them come the static values for 500 rods in the Supplemental Material (`python tables.py statics2d`). The other rods are not in the present version of the article: `r4000_0` is a larger periodic square with random positions, `f1265_0` is the sample of `figures/rods.py` and `f4000_0` one of the same kind that is three times as thick. The faces are part of the calculation of the last two. A piece cut out of a larger medium scatters more. In a sample with a spacing of 4.5 mm `f1265_0` has a smallest gap of 0.46 mm and a smallest radius of curvature of 0.27 mm.

## Proof for a finite patch

[`proof/`](proof) holds a proof that a finite patch of such particles scatters light in proportion to the eighth power of the frequency at long wavelengths. The particles belong to any finite set of sites, the outer boundary of the patch follows from the same obstacle problem, and the exterior has the effective permittivity. The total cross section is then *Ck*&#8312; + *o*(*k*&#8312;) with *C* > 0 for every direction and polarization and for every permittivity of the particles different from that of the host. The mean free path in an unbounded medium is not covered by this proof.

| file | what |
|---|---|
| [`eighth_power.pdf`](proof/eighth_power.pdf), [`eighth_power.tex`](proof/eighth_power.tex) | the proof |
| [`lean/`](proof/lean) | the same law in Lean 4 with Mathlib, derived from the properties of the obstacle problem and of the Green function that its README lists |
| [`coated_sphere.py`](proof/coated_sphere.py) | check with the multipole series for one site (exponent 8.000) |

## Installation

Python 3.10 or newer:

```bash
git clone https://github.com/hyoseokp/disordered-media-without-rayleigh-scattering
cd disordered-media-without-rayleigh-scattering
pip install -r requirements.txt
```

This is enough for the figures and tables. The programs for the media and waves also need PyTorch 2. The programs that make rod contours need Numba instead. The slabs of Fig. 4 were calculated with [TorchFDTD](https://github.com/hyoseokp/TorchFDTD) 1.8.0, the other slabs with our own programs in CuPy, all on an NVIDIA GPU.

## Quick checks

```bash
python figures/fig2.py                    # any of fig1 to fig4, rods and optimized, seconds from the stored records (fig3 solves a small problem itself, up to a minute)
python tables.py                          # numbers of Tables S2 to S7, of the text, and of data that are not in the article
cd boxes && CPU=1 python exact.py check cpu      # 64 shaped particles from their positions: static F and a wave, half a minute
```

`CPU=1` makes the programs run without a GPU. The full calculations take minutes to more than an hour on one GPU with 96 GB. The commands, running times and the relation of the files to the figures and tables are in [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Limits of the data

- The static scattering coefficient *F* of the shaped particles in three dimensions is set by the grid. It falls as the cells are made smaller. The stored values are upper limits.
- The waves in periodic boxes rest on few final states, and *a*/&#8467; is good to a factor of about 1.5. The exponents are fits to two to four wave numbers.
- There is one slab of each kind with 800 spacings, and one polarization at this thickness. The scattering of the slab of shaped particles for *ka* below about 0.8 is an upper limit: from 12 to 16 cells per spacing it falls by 57 % at *ka* = 0.48 and by 29 % at 0.68, but by 4 % and 2 % at 0.85 and 1.01. The transmission of the identical spheres at random positions is 0.57 at 800 spacings and *ka* about 1. An extrapolation from 12 and 16 cells gives 0.59.
- The identical spheres in the slabs with volume fraction 0.1 have a smooth edge of width 0.12*a*. Their numbers do not hold for spheres with a sharp surface.
- The fields are equal only in the static limit. Above *k* = *K*/2, where *K* is the window of the volume, nothing is guaranteed.

## Contents

| path | content |
|---|---|
| [`media/`](media) | positions, particle shapes and rod contours |
| [`data/`](data) | records behind every figure and table |
| [`figures/`](figures) | scripts for the figures of the article, `rods.py` and `optimized.py` for data that are not in the article |
| [`tables.py`](tables.py) | numbers of the tables and of the text of the Supplemental Material |
| [`boxes/`](boxes) | shaped particles in periodic boxes: obstacle problem, adjustment of the heights, static solution, waves |
| [`slabs/`](slabs) | thick slabs in the time domain, making of their patterns |
| [`rods/`](rods) | contours of rods, static response, multiple scattering, time domain |
| [`spheres_sharp/`](spheres_sharp) | identical spheres: multipoles without a grid, search for positions |
| [`spheres_smooth/`](spheres_smooth) | identical spheres with a smooth edge: search and waves |
| [`polarization/`](polarization) | parallel and crossed scattering of identical spheres |
| [`proof/`](proof) | proof of the eighth-power law for a finite patch, also in Lean 4 |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | commands and running times |

The programs in these folders are the research programs in the form in which they were used, apart from paths. They are compact and only briefly commented. Each folder is complete in itself, so that some files occur more than once.

For questions, please open an issue.

## Citation

```bibtex
@misc{Park2026Rayleigh,
  author = {Park, Hyoseok},
  title  = {Disordered media without {Rayleigh} scattering},
  year   = {2026},
  doi    = {10.5281/zenodo.25638365},
  note   = {Preprint, Zenodo}
}

@misc{Park2026RayleighData,
  author = {Park, Hyoseok},
  title  = {Disordered media without {Rayleigh} scattering: particle shapes, code and data},
  year   = {2026},
  doi    = {10.5281/zenodo.25613491},
  url    = {https://github.com/hyoseokp/disordered-media-without-rayleigh-scattering},
  note   = {Version 1.3.1}
}
```

## Changes

**1.3.1** Spheres at random positions whose volumes alone are adjusted (`boxes/volsph.py`, `tables.py volumes`): their static scattering coefficient is about ten times smaller than that of identical spheres, that of the shaped particles five orders of magnitude. Test of the largest window for positions without a smallest distance (`boxes/window.py`). New `tables.py heights` for Table S2; the numbers of the later tables move by one.

**1.3.0** Proof of the eighth-power law for a finite patch in `proof/`, with a version in Lean 4. New stealthy positions for the identical spheres. The earlier transmission of 0.76 through 800 spacings at *ka* about 1 came from nearly touching spheres on a coarse grid: the least distance of the centers was 0.726*a*, the diameter of the spheres, and the grid had 12 cells per spacing. With a least distance of 0.83*a*, the same as at random positions, and 16 cells per spacing the transmission is 0.94. In slabs of 100 spacings most of the difference comes from the positions (0.971 before, 0.993 now, both with 16 cells) and a smaller part from the grid (old positions: 0.965 with 12, 0.974 with 20 cells). All stealthy boxes of Figs. 1 and 2 and the thinner slabs were replaced and calculated again. The slab of shaped particles with 800 spacings was calculated with 16 cells per spacing, too. The shaped particles of Fig. 1 are now those at random positions. New programs: `slabs/fdtd_multi.py` (slabs on several GPUs) and `boxes/stau.py` (*S*<sub>&tau;</sub> of Eq. (5)). New records: all 209 patterns of the test of Eq. (5) (`tables.py law`; 46 of them were missing) and the static values of 500 rods with 24 multipole orders (`tables.py statics2d`). Figure and table numbers follow the new version of the article: the former Fig. 5 is Fig. 4(f), and the scripts of the former Figs. 6 and S1 are `figures/rods.py` and `figures/optimized.py`. The positions, records and pictures of the old stealthy patterns were removed. They are in version 1.2.3.

**1.2.3** Inset of Fig. 5 with 1 &minus; *T* on a logarithmic axis. New `tables.py balance` for the energy balance of the slabs of Fig. 5 (Table S9); the numbers of the later tables move by one. The data are unchanged.

**1.2.2** The transmission of the slabs of 800 spacings against the wavelength is Fig. 5 of the article now and shows every calculated point. Correction: version 1.2.1 (`figS2.py`) converted wave numbers to wavelengths in the host with one permittivity, 1.627, for all three slabs. The script uses that of each slab now (1.600 and 1.627 for spheres at random and stealthy positions, 1.568 for shaped particles). The shaped particles transmit more than 99 % from 5.7*a* to 25.7*a* (before: 5.8*a* to 26*a*) and more than 99.9 % from 7.3*a* (before: 7.5*a*). New `tables.py decay`. Figure and table numbers follow the new version of the article. The data are unchanged.

**1.2.1** Program for a new figure (then Fig. S2), the transmission of the slabs of 800 spacings against the wavelength. The data are unchanged.

**1.2.0** Identical spheres at stealthy positions were added to the slabs of Fig. 4 (transmission 0.76 at 800 spacings and *ka* about 1) and identical spheres at random positions to the pictures of Fig. 1, with the pattern, the records and the programs.

**1.1.0** The slabs of Fig. 4 were calculated again with TorchFDTD, with 12 instead of 9 cells per spacing and the full permittivity tensor at the surfaces of the identical spheres. Version 1.0.0 used only its diagonal components for these spheres, which gave too much scattering (transmission 0.41 instead of 0.57 at 800 spacings). The old records of the spheres were removed. `spheres_sharp/mp.py` was corrected for permittivities below 1.

## Licenses

The code is under the [MIT License](LICENSE), the particle shapes and the data are under [CC BY 4.0](LICENSE-DATA.md). Neither license covers the figures of the article: the pictures in `docs/images/` (parts of Figs. 1, 3 and 4), `box_random.png`, `box_sh83.png` and `box_shaped_random.png` in `data/figures/` (parts of Fig. 1), and the figures that the scripts write.
