# Figures, tables and calculations

The commands of the first section are run from the root of the repository, all others in the folder that is named. The numbers of the tables (S1, S2, ...) are those of the Supplemental Material.

## From the stored records (CPU, seconds)

| result | command | records |
|---|---|---|
| Fig. 1 | `python figures/fig1.py` | `data/figures/`, `data/boxes/` |
| Fig. 2 | `python figures/fig2.py` | `data/boxes/exact.jsonl`, `data/spheres_sharp/fig2a.jsonl` |
| Fig. 3 | `python figures/fig3.py` | none, it solves the two-dimensional problem itself (about a minute) |
| Fig. 4 | `python figures/fig4.py` | `data/slabs/slabs_torchfdtd.jsonl`, `cut_*_H400.npz` |
| Fig. 5 | `python figures/fig5.py` | `data/slabs/slabs_torchfdtd.jsonl` |
| Fig. 6 | `python figures/fig6.py` | `media/rods/f1265_0.npz`, `data/rods/multiple_scattering.jsonl` |
| Fig. S1 | `python figures/figS1.py` | `data/spheres_sharp/`, `data/search/`, `data/slabs/slabs_800.jsonl` |
| Table S2, small wave vectors, rods | `python tables.py bloch` | `data/rods/bloch.jsonl` |
| polarization (not in the article) | `python tables.py polarization` | `data/polarization/` |
| Table S3, shapes | `python tables.py shapes` | `media/boxes/` |
| Tables S4 and S5, static coefficient | `python tables.py static cells` | `data/boxes/`, `data/spheres_sharp/fig2a.jsonl` |
| Tables S6 and S7, waves and exponents | `python tables.py waves powers` | `data/boxes/` |
| searches (not in the article) | `python tables.py search` | `data/search/` |
| Table S8, sharp spheres | `python tables.py sharp` | `data/spheres_sharp/` |
| smooth edge (not in the article) | `python tables.py smooth` | `data/spheres_smooth/` |
| Table S9, energy balance of the slabs of Fig. 5 | `python tables.py balance` | `data/slabs/slabs_torchfdtd.jsonl` |
| Table S10, decay of the transmission in the slabs | `python tables.py decay` | `data/slabs/slabs_torchfdtd.jsonl` |
| Table S11, slabs of 800 spacings, and other grids | `python tables.py slabs` | `data/slabs/slabs_800.jsonl`, `slabs_torchfdtd.jsonl` |
| slabs of 96 spacings (text) | `python tables.py slabs96` | `data/slabs/slabs_96.jsonl` |
| Table S12, errors | `python tables.py errors` | `data/boxes/errors.txt` |
| Table S13, rods | `python tables.py rods` | `data/rods/multiple_scattering.jsonl` |

The figures are written to `figures/`. The font is Times New Roman. Without it matplotlib takes another one and the figures look slightly different. Table S1 is a list of the patterns and has no script. For Table S12 the values of the identical spheres are written in the script: the wave solution at permittivity 4 and the static law at 12. `tables.py polarization` prints all grids and box sizes. The main result is that with 1000 spheres and a grid of 192.

The records are text files with one JSON object per line. The most important keys are `ratio` (permittivity of the particles), `F` (static scattering coefficient, 1/&#8467; = *k*&#8308;*F*/6&pi;), `eps` (effective permittivity), `k` (wave number in the medium), `inv_kl` (1/(*k*&#8467;)), `n` (grid points per edge), `res` (residual of the solver), and for slabs `T`, `R`, `fwd`, `bwd` (transmitted, reflected, and scattered power in front of and behind the slab, relative to the incident power). In `slabs_800.jsonl` and `slabs_torchfdtd.jsonl` `k` is given in units of `K2` = 2.3509/*a*, and `m` is the number of cells per spacing (9 in `slabs_800.jsonl` if not given). In `data/rods/multiple_scattering.jsonl` `T`, `R`, `loss`, `absorb` and `side` (share scattered to the side) hold three values for beams centered at `y0` = &minus;9, 0 and 9 *a*. Fig. 6 and Table S13 use the mean. The runs in `time_domain.jsonl` have one beam at `y0` = 0 and no absorption, with `n` = 24, 36 and 48 cells per spacing. They have to be compared with the second of the three values (`tan` = 1e-4, no taper), not with the mean: `side` then agrees within 2% for `n` = 48. In `data/boxes/` the medium `equal_heights` has equal inner fields but no adjusted volume.

## Requirements of the programs

The programs need PyTorch 2, those of `slabs/` also CuPy, and `fdtd_*.py` in `slabs/` [TorchFDTD](https://github.com/hyoseokp/TorchFDTD) 1.8.0. `uni.py`, `slabgeo.py`, `slabpat.py`, `conv.py` and `stat2.py` in `rods/` need Numba and no PyTorch. A release of Numba accepts only certain versions of NumPy. The programs ran with Numba 0.60.0 and NumPy 1.26.4, whereas Numba 0.60.0 refuses NumPy 2.4. A separate environment for Numba avoids the conflict. The times are minutes on one GPU with 96 GB (NVIDIA GH200) unless something else is said. Where a program is marked with "CPU", it also runs without a GPU, with `CPU=1` in the environment or with `cpu` as the last argument. This is only practical for small cases.

## Shaped particles in periodic boxes, `boxes/`

```bash
mkdir -p out
CPU=1 python exact.py check cpu                       # CPU, 0.5 min: 64 particles against stored numbers
B=../media/boxes
# positions, grid points per edge, window, volume fraction, permittivities (static), permittivities (waves), k/K, directions
for p in rsa_0 rsa_1 shu35_0 shu35_1; do              # 12 min each
  python exact.py out/exact.jsonl $B/512_$p.npy 192 14 .2 .0833333,.25,1.5,2.5,4,6.5,12,24,50 4,12 .2,.3,.4,.45,.6 2; done
for p in rsa_0 shu35_0; do
  python exact.py out/exact.jsonl $B/512_$p.npy 128 14 .2 .0833333,4,12,50 4,12 .3,.45 2             # 4 min
  python exact.py out/exact.jsonl $B/512_$p.npy 256 14 .2 .0833333,4,12,50 4,12 .3,.45 2             # 10 min
  python exact.py out/exact.jsonl $B/1728_$p.npy 288 35 .2 .0833333,1.5,4,12,50 4,12 .2,.3,.4 2      # 20 min
  python exact.py out/exact_18_cells.jsonl $B/1728_$p.npy 216 35 .2 4,12 12 .2,.3,.4 2; done         # 5 min
```

The program adjusts the heights, stores the medium in `out/` and appends the results to the first argument.

Errors of size and position (Table S12): `python errors.py $B/216_0.35_0.83_0_n96_M9.npz .003/0,.01/0,0/.01,.01/.01 4,12 .2,.4 3`.

Pictures of Fig. 1(b, c), on the CPU with about 15 GB of memory: `python fields.py build 192`, `python fields.py field 192 spheres 2`, `python fields.py field 192 tuned 2`, then `python render_box.py spheres box_spheres.png 2000` and the same with `tuned` (picture `box_shaped.png`). Fig. 1(a): the same with `MEDIUM=rsa_0` in the environment for `fields.py`, kind `spheres`, picture `box_random.png`. The maps and fields of the two media have the same file names.

Heights that vary slowly in space, two dimensions, 20 s on the CPU: `python slow_heights.py`.

## Slabs in the time domain, `slabs/`

```bash
mkdir -p out
python chk.py                                                                    # a minute on the GPU, against stored numbers
S="12/soft/800x,400,200,100/6 4/soft/800x,400,200,100/6"
python einc.py out/res einc 16 800 $S                                            # shaped particles, 9 cells per spacing (text on faces), 75 min with sharp faces
python pat.py rsa 16 800 60; python pat.py sh35 16 800 600                       # positions for spheres with a smooth edge
python pat.py sh20 16 800 600; python pat.py rule 16 800 1200; python pat.py relax 16 800 2400      # 70 min
for p in rsa sh20 sh35 rule relax; do for r in 12 4; do python wave.py out/res $p $r soft 800x,400,200,100; done; done      # 13 to 20 min each pair of lines
```

`wave.py` needs the pattern as `out/pat_KIND.npz`; the stored ones are in `media/slabs/`. The start positions of the slabs of shaped particles and of spheres with a sharp surface are in `slabs/data/rsa_16_800.npy`. The stealthy positions of the spheres with a sharp surface were made with `python stealthy.py 800 7000` (CPU, 2 h). The programs were written for a GPU. With `CPU=1` they run on small cells with the kernels of `cpuyee.py`.

The slabs of Fig. 4 and the tests of the grid were calculated with TorchFDTD. It does the time steps, the absorbing layers, the source and the monitors. The permittivity on the grid is made by `medium()` of `wave.py` and handed over as a tensor. Arguments: name of the records, pattern in `media/slabs/`, cells per spacing, steps of the height adjustment on a new grid, thickness with polarizations.

```bash
python fdtd_run.py ball ball_H800 12 0 800x                                      # 1 h; identical spheres
python fdtd_run.py ball ball_H800 12 0 400xy                                     # with the field of Fig. 4(a)
python fdtd_run.py ball_sh ball_sh_H800 12 0 800x                                # 1.8 h; identical spheres at stealthy positions
python fdtd_run.py ball_sh ball_sh_H800 12 0 400xy 200x 100x                     # 1 h, with the field of Fig. 4(b)
python fdtd_run.py einc einc_H800 12 3 400xy                                     # shaped particles, with the field of Fig. 4(c)
python fdtd_run800.py map; python fdtd_run800.py run                             # shaped particles, 800 spacings; two processes, since the memory is nearly full
python fdtd_run.py ball ball_H800 12 0 200x 100x; python fdtd_run.py einc einc@12_H200 12 0 200x 100x
python fdtd_run.py ball ball_H800 16 0 200x 100x; python fdtd_run.py einc einc@12_H200 16 3 200x 100x      # finer grid
python fdtd_run.py ball ball_H800 12 0 300x; python fdtd_run.py ball ball_H800 16 0 300x
for m in 9 12 16; do python fdtd_run.py rsa rsa $m 0 200x; done; python fdtd_run.py sh20 sh20 12 0 200x    # smooth edge
```

Slabs of 48 and 96 spacings with both polarizations and four permittivities:

```bash
python slabu.py out/slabu.jsonl shu35 12 96 12 10 3.1 12,4,24,2.25 0             # 22 min; positions, width, thickness, cells per spacing, soft face, window, permittivities, seed
python slabu.py out/slabu.jsonl rsa 12 96 12 10 3.1 12,4,24,2.25 0               # 22 min
python slabu.py out/slabu.jsonl shu35 12 48 16 10 3.1 12,4 0                     # 10 min
```

## Rods, `rods/`

```bash
CPU=1 python chk.py cpu                                                          # three solvers against stored numbers, 1 to 2 min on the CPU
P=../media/rods/places
python slabpat.py places.npz $P/start_4000.npz:x:1 4.0 43.25 .70                 # CPU, 1 min: positions in a strip
python slabgeo.py thin.npz $P/f1265_0.npz:x .35 4.0 0                            # CPU, 2 min: contours of the sample of Fig. 6
python uni.py s500_0.npz $P/N500_chi0.40_c0.70_0_3.npz:r:0 .35 4.48 places 96 16 # CPU, 20 s: stealthy positions
python uni.py r500_1.npz rsa500:.7:1 .35 2.6 apex 96 16 .3                       # CPU, 2 min: random positions
python stat2.py ../media/rods/s500_0.npz 1/12,1.5,4,10,50 16                     # CPU, 1 min: static response, spectral accuracy

M=../media/rods; K=.7,.8,.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2.0,2.1,2.2,2.4
python clu.py out.jsonl $M/f1265_0.npz u thin 10 1e-4 $K 5 8 0                   # 1 min (CPU: 0.5 min per wave number): shaped rods
python clu.py out.jsonl $M/f1265_0.npz c thinc 10 1e-4 $K 5 8 0                  # 1 min: circles of the same area at the same centers
CUT=20 python clu.py out.jsonl $M/r4000_0.npz e thinrc 10 1e-4 $K 5 8 0          # 1 min: circles at random positions
python clu.py out.jsonl $M/f4000_0.npz u flat 10 1e-4 $K 5 8 0                   # 3 min: thick sample
python yeeslab.py yee.jsonl $M/f4000_0.npz,$M/f4000_0.npz u,c flat,flatc 10 0 48 500 1.0,1.2,1.4      # time domain, independent of clu.py
python grid2.py grid.jsonl $M/s500_0.npz 1024 1/12,1.5,4,10,50 10,4 .2,.3,.4,.5,.6 32 uc              # grid, static and waves
for m in s500_0 r500_1; do CPU=1 python bloch.py $m u 10,55,100,145 .5,.8,1.25 rows.jsonl; done       # CPU, 10 s per point; r500_1 with .45,.7,1.1
```

The contours of `r500_1` do not converge to the same accuracy as those at stealthy positions (F at a permittivity of 10 is 8 &times; 10<sup>&minus;11</sup> to 6 &times; 10<sup>&minus;9</sup> with 16 orders for three media, against 2 to 5 &times; 10<sup>&minus;13</sup>). `conv.py` refines a stored medium.

## Identical spheres with a sharp surface, `spheres_sharp/`

```bash
mkdir -p out
python scan.py out/scan_rule_512.jsonl rule 512 .98,1.02,1.08,.9,1.2,1.5,.95,.97,.99,1.0,1.01,1.04 0:3 40 8      # 4 min; size, conditions per coordinate, seeds, steps, minutes
python scan.py out/scan_all_512.jsonl all 512 .98,1.02,1.08,.9,1.2,1.5,.95,.97,.99,1.0,1.01,1.04 0:3 40 9        # 8 min
python scan.py out/small.jsonl rule 128 .9 0:1 20 2 cpu                                                          # CPU, seconds
for k in "rule start" "rule result" "all result"; do python order3.py $k; done                                   # CPU: F of Fig. S1(a) and Table S8 
python fig2a.py shu35_0 4 1/12,.25,1.5,2.5,4,6.5,12,24,50                                                        # CPU: spheres of Fig. 2
```

## Identical spheres with a smooth edge, `spheres_smooth/`

```bash
S=../media/spheres_smooth/start/nf1f55_N1000_c20_p150
python pk.py univ ${S}_s0.npz 13 12 .1 .12 96 0 240      # 13 min; positions, window, permittivity, volume fraction, edge, grid, seed, seconds
```

The seeds 0 to 3 were run for the permittivities 12 and 4, the seeds 4 (12) and 5 (4) with the window 16. The start positions already fulfill the condition for density and dipole fields. `python tables.py smooth` gives *F* of a stealthy pattern, of these start positions, and of the result. The mode `shape` of `pk.py` is not used in the article.

## Polarization, `polarization/`

```bash
python fq.py --files "../media/polarization/S1000_s*.npz" --phi .2 --r 1.5,4,12 --n 192 --w .03125 --s 0:32 --out hS1000 --tol 1e-7      # 8 min
python fq.py --files "../media/polarization/S4096_s*.npz" --phi .2 --r 1.5,4,12 --n 288 --w .0333333 --s 0:6 --out hS4096 --tol 1e-7
```

The same with `R` gives the random positions. With `--dev cpu --n 64 --w .09375 --s 0:1` it runs on a CPU (seconds for each permittivity). The width `--w` of the edge has to grow with the size of the cells: with .03125 on a grid of 64 the solver does not converge. It stops after 1500 iterations and still prints and stores a value, so check the residual `res` at the end of the line.
