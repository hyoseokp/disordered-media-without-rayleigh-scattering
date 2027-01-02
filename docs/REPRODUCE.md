# Figures, tables and calculations

The commands of the first section are run from the root of the repository, all others in the folder that is named. The numbers of the tables (S1, S2, ...) are those of the Supplemental Material.

## From the stored records (CPU, seconds)

| result | command | records |
|---|---|---|
| Fig. 1 | `python figures/fig1.py` | `data/figures/`, `data/boxes/` |
| Fig. 2 | `python figures/fig2.py` | `data/boxes/exact.jsonl`, `data/boxes/stau.jsonl`, `data/spheres_sharp/fig2a.jsonl` |
| Fig. 3 | `python figures/fig3.py` | none, it solves the two-dimensional problem itself (about a minute) |
| Fig. 4 | `python figures/fig4.py` | `data/slabs/slabs_torchfdtd.jsonl`, `cut_*_H400.npz` |
| Table S2, equal and adjusted heights | `python tables.py heights` | `data/boxes/exact.jsonl` |
| Table S3, static coefficient | `python tables.py static` | `data/boxes/exact.jsonl`, `data/spheres_sharp/fig2a.jsonl` |
| Table S4, static coefficient and grid | `python tables.py cells` | `data/boxes/exact.jsonl` |
| Table S5, exponents of the waves | `python tables.py powers` | `data/boxes/exact.jsonl`, `exact_18_cells.jsonl` |
| Table S6, decay of the transmission in the slabs | `python tables.py decay` | `data/slabs/slabs_torchfdtd.jsonl`, `data/boxes/stau.jsonl` |
| Table S7, errors | `python tables.py errors` | `data/boxes/errors.txt` |
| volumes and axes of the shaped particles (text) | `python tables.py shapes` | `media/boxes/` |
| test of Eq. (5) (text) | `python tables.py law` | `data/search/law.jsonl`, `data/spheres_sharp/F3_rule_start.json`, `fig2a.jsonl`, `data/boxes/stau.jsonl` |
| static values of 500 rods (text) | `python tables.py statics2d` | `data/rods/static.jsonl` |
| *a*/&#8467; of Fig. 1(d), ratio to the static law (text) | `python tables.py waves` | `data/boxes/exact.jsonl`, `exact_18_cells.jsonl` |
| slabs of 800 spacings, and other grids (text) | `python tables.py slabs` | `data/slabs/slabs_torchfdtd.jsonl`, `slabs_800.jsonl` |
| energy balance of the slabs of Fig. 4(f) (text) | `python tables.py balance` | `data/slabs/slabs_torchfdtd.jsonl` |

Not in the present version of the article (of the spheres with optimized positions only the stealthy starting positions are in it, for the test of Eq. (5)):

| result | command | records |
|---|---|---|
| rods in a strip, picture and numbers | `python figures/rods.py`, `python tables.py rods` | `media/rods/f1265_0.npz`, `data/rods/multiple_scattering.jsonl` |
| rods, small wave vectors | `python tables.py bloch` | `data/rods/bloch.jsonl` |
| identical spheres at optimized positions | `python figures/optimized.py`, `python tables.py sharp` | `data/spheres_sharp/`, `data/search/`, `data/slabs/slabs_800.jsonl` |
| searches | `python tables.py search` | `data/search/` |
| smooth edge | `python tables.py smooth` | `data/spheres_smooth/` |
| polarization | `python tables.py polarization` | `data/polarization/` |
| slabs of 48 and 96 spacings | `python tables.py slabs96` | `data/slabs/slabs_96.jsonl` |

The figures are written to `figures/`. The font is Times New Roman. Without it matplotlib takes another one and the figures look slightly different. Table S1 is a list of the patterns and has no script. For Table S7 the values of the identical spheres are written in the script: the wave solution at permittivity 4 and the static law at 12. `tables.py polarization` prints all grids and box sizes. The main result is that with 1000 spheres and a grid of 192.

The records are text files with one JSON object per line. The most important keys are `ratio` (permittivity of the particles), `F` (static scattering coefficient, 1/&#8467; = *k*&#8308;*F*/6&pi;), `eps` (effective permittivity), `k` (wave number in the medium), `inv_kl` (1/(*k*&#8467;)), `n` (grid points per edge), `res` (residual of the solver), and for slabs `T`, `R`, `fwd`, `bwd` (transmitted, reflected, and scattered power in front of and behind the slab, relative to the incident power). In `slabs_800.jsonl` and `slabs_torchfdtd.jsonl` `k` is given in units of `K2` = 2.3509/*a*, and `m` is the number of cells per spacing (9 in `slabs_800.jsonl` if not given). In `data/rods/multiple_scattering.jsonl` `T`, `R`, `loss`, `absorb` and `side` (share scattered to the side) hold three values for beams centered at `y0` = &minus;9, 0 and 9 *a*. `figures/rods.py` and `tables.py rods` use the mean. The runs in `time_domain.jsonl` have one beam at `y0` = 0 and no absorption, with `n` = 24, 36 and 48 cells per spacing. They have to be compared with the second of the three values (`tan` = 1e-4, no taper), not with the mean: `side` then agrees within 2% for `n` = 48. `data/boxes/stau.jsonl` holds *S*<sub>&tau;</sub> as the plain mean over the window (`S_tau`) and as the mean over |**Q**| &le; `q` with the weight 1/*Q* (`weighted`), which gives the static law of Table S6 with `q` = 2*k*. In `data/boxes/` the medium `equal_heights` has equal inner fields but no adjusted volume.

## Requirements of the programs

The programs need PyTorch 2, those of `slabs/` also CuPy, and `fdtd_*.py` in `slabs/` [TorchFDTD](https://github.com/hyoseokp/TorchFDTD) 1.8.0. `uni.py`, `slabgeo.py`, `slabpat.py`, `conv.py` and `stat2.py` in `rods/` need Numba and no PyTorch. A release of Numba accepts only certain versions of NumPy. The programs ran with Numba 0.60.0 and NumPy 1.26.4, whereas Numba 0.60.0 refuses NumPy 2.4. A separate environment for Numba avoids the conflict. The times are minutes on one GPU with 96 GB (NVIDIA GH200) unless something else is said. Where a program is marked with "CPU", it also runs without a GPU, with `CPU=1` in the environment or with `cpu` as the last argument. This is only practical for small cases.

## Shaped particles in periodic boxes, `boxes/`

```bash
mkdir -p out
CPU=1 python exact.py check cpu                       # CPU, 0.5 min: 64 particles against stored numbers
B=../media/boxes
# positions, grid points per edge, window, volume fraction, permittivities (static), permittivities (waves), k/K, directions
for p in rsa_0 rsa_1 sh83_0 sh83_1; do                # 12 min each
  python exact.py out/exact.jsonl $B/512_$p.npy 192 14 .2 .0833333,.25,1.5,2.5,4,6.5,12,24,50 4,12 .2,.3,.4,.45,.6 2; done
for p in rsa_0 sh83_0; do
  python exact.py out/exact.jsonl $B/512_$p.npy 128 14 .2 .0833333,4,12,50 4,12 .3,.45 2             # 4 min
  python exact.py out/exact.jsonl $B/512_$p.npy 256 14 .2 .0833333,4,12,50 4,12 .3,.45 2; done       # 10 min
python exact.py out/exact.jsonl $B/1728_rsa_0.npy 288 35 .2 .0833333,1.5,4,12,50 4,12 .2,.3,.4 2        # 20 min
python exact.py out/exact_18_cells.jsonl $B/1728_rsa_0.npy 216 35 .2 4,12 12 .2,.3,.4 2                # 5 min
python exact.py out/exact.jsonl $B/1728_sh83_0.npy 288 35 .2 .0833333,1.5,4,12,50 4 .2,.3,.4 2
python exact.py out/exact.jsonl $B/1728_sh83_0.npy 288 35 .2 - 12 .2 2; ONLY=spheres python exact.py out/exact.jsonl $B/1728_sh83_0.npy 288 35 .2 - 12 .3 2
for p in 512_sh83_0 512_sh83_1 1728_sh83_0; do python stau.py $B/$p.npy 3.1415 out/stau.jsonl; done     # CPU, seconds: S_tau of Eq. (5)
python stau.py ../media/slabs/pat_ball_sh83_H800.npz 2.25 out/stau.jsonl                              # CPU, 1 min: the same for the slab of Fig. 4, Table S6
```

`exact.py` adjusts the heights, stores the medium in `out/` and appends the results to the first argument. The stealthy positions were made with `python stealthy.py box 8 60 0` in `slabs/` (CPU, seconds; seed 1 for the second box, edge 12 for 1728 particles).

Spheres whose volumes alone are adjusted: `python volsph.py rsa_0 24 12` (4 min on a CPU, `python tables.py volumes`). Largest window without a smallest distance: `python window.py free 5`.

Errors of size and position (Table S7): `python errors.py $B/216_0.35_0.83_0_n96_M9.npz .003/0,.01/0,0/.01,.01/.01 4,12 .2,.4 3`.

Picture of Fig. 1(b), on the CPU with about 15 GB of memory: `python fields.py build 192`, `python fields.py field 192 spheres 2`, then `python render_box.py spheres box_sh83.png 2000`. Fig. 1(a, c): the same with `MEDIUM=rsa_0` in the environment for `fields.py`, kinds `spheres` and `tuned`, pictures `box_random.png` and `box_shaped_random.png`. The maps and fields of the two media have the same file names.

Heights that vary slowly in space, two dimensions, 20 s on the CPU: `python slow_heights.py`.

## Slabs in the time domain, `slabs/`

```bash
mkdir -p out
python chk.py                                                                    # a minute on the GPU, against stored numbers
S="12/soft/800x,400,200,100/6 4/soft/800x,400,200,100/6"
python einc.py out/res einc 16 800 $S                                            # shaped particles, 9 cells per spacing, 75 min with sharp faces
python pat.py rsa 16 800 60; python pat.py sh35 16 800 600                       # positions for spheres with a smooth edge
python pat.py sh20 16 800 600; python pat.py rule 16 800 1200; python pat.py relax 16 800 2400      # 70 min
for p in rsa sh20 sh35 rule relax; do for r in 12 4; do python wave.py out/res $p $r soft 800x,400,200,100; done; done      # 13 to 20 min each pair of lines
```

`wave.py` needs the pattern as `out/pat_KIND.npz`; the stored ones are in `media/slabs/`. The start positions of the slabs of shaped particles and of spheres with a sharp surface are in `slabs/data/rsa_16_800.npy`. The stealthy positions of the spheres with a sharp surface were made with `stealthy.py` (`slab 800 7000`, CPU, 2 h; the last steps ran on a GPU; `slab 120 600`, `thin 48 60`, `thin 96 60`). The programs were written for a GPU. With `CPU=1` they run on small cells with the kernels of `cpuyee.py`.

The slabs of Fig. 4 and the tests of the grid were calculated with TorchFDTD, those with 12 cells per spacing on one GPU. It does the time steps, the absorbing layers, the source and the monitors. The permittivity on the grid is made by `medium()` of `wave.py` and handed over as a tensor. Arguments: name of the records, pattern in `media/slabs/`, cells per spacing, steps of the height adjustment on a new grid, thickness with polarizations.

```bash
python fdtd_run.py ball ball_H800 12 0 800x                                      # 1 h; identical spheres
python fdtd_run.py ball ball_H800 12 0 400xy                                     # with the field of Fig. 4(a)
python fdtd_run.py ball_sh83 ball_sh83_H800 12 0 400y                            # identical spheres at stealthy positions, field of Fig. 4(b)
python fdtd_run.py einc einc_H800 12 3 400xy                                     # shaped particles, with the field of Fig. 4(c)
python fdtd_run800.py map; python fdtd_run800.py run                             # shaped particles, 800 spacings; two processes, since the memory is nearly full
python fdtd_run.py ball ball_H800 12 0 200x 100x; python fdtd_run.py einc einc@12_H200 12 0 200x 100x
python fdtd_run.py ball ball_H800 16 0 200x 100x; python fdtd_run.py einc einc@12_H200 16 3 200x 100x      # finer grid
python fdtd_run.py ball ball_H800 12 0 300x; python fdtd_run.py ball ball_H800 16 0 300x
EE=1.58276 python fdtd_run.py ball_sh83_H120 ball_sh83_H120 12 0 100x; EE=1.57561 python fdtd_run.py ball_sh83_H120 ball_sh83_H120 16 0 100x; EE=1.59 python fdtd_run.py ball_sh83_H120 ball_sh83_H120 20 0 100x
for m in 9 12 16; do python fdtd_run.py rsa rsa $m 0 200x; done; python fdtd_run.py sh20 sh20 12 0 200x    # smooth edge
```

The slabs of 800 spacings with 16 cells per spacing do not fit on one GPU. `fdtd_multi.py` divides them among several (`torchrun` or the variables `RANK`, `WORLD_SIZE`, `LOCAL_RANK` of the queueing system). The third argument is the effective permittivity on this grid, or the pattern that holds it.

```bash
torchrun --nproc_per_node 32 fdtd_multi.py ball_sh83 ball_sh83_H800 1.57561 16 0 800 400 200 100          # Fig. 4(d-f), identical spheres at stealthy positions, 32 GPUs
torchrun --nproc_per_node 16 fdtd_multi.py einc einc@16_H800 einc@16_H800 16 0 800                       # Fig. 4(e, f), shaped particles, 16 GPUs
CPU=1 python fdtd_multi.py test ball_sh83_H120 1.57561 4 0 20/1                                         # CPU, 2 min: only shows that the program runs, the grid is far too coarse
```

The stored field `cut_ball_sh83_H400.npz` leaves out the depths from 100 to 200 spacings. Slabs of 48 and 96 spacings with both polarizations and four permittivities:

```bash
for r in 12 4 24 2.25; do python slabu.py out/slabu.jsonl sh83 12 96 16 10 3.1 $r 0; done      # positions, width, thickness, cells per spacing, soft face, window, permittivities, seed
python slabu.py out/slabu.jsonl rsa 12 96 12 10 3.1 12,4,24,2.25 0               # 22 min
python slabu.py out/slabu.jsonl sh83 12 48 16 10 3.1 12,4 0                      # 10 min
python slabu.py out/slabu.jsonl sh83 12 48 16 0 3.1 12,4 0                       # plane faces
for r in 12 4; do python slabu.py out/slabu.jsonl sh83 12 48 20 10 3.1 $r 0; done      # finer grid
```

## Rods, `rods/`

```bash
CPU=1 python chk.py cpu                                                          # three solvers against stored numbers, 1 to 2 min on the CPU
P=../media/rods/places
python slabpat.py places.npz $P/start_4000.npz:x:1 4.0 43.25 .70                 # CPU, 1 min: positions in a strip
python slabgeo.py thin.npz $P/f1265_0.npz:x .35 4.0 0                            # CPU, 2 min: contours of the sample of figures/rods.py
python uni.py s500_0.npz $P/N500_chi0.40_c0.70_0_3.npz:r:0 .35 4.48 places 96 16 # CPU, 20 s: stealthy positions
python uni.py r500_1.npz rsa500:.7:1 .35 2.6 apex 96 16 .3                       # CPU, 2 min: random positions
python stat2.py ../media/rods/s500_0.npz 1/12,1.5,4,10,50 16                     # CPU, 1 min: static response, spectral accuracy
for m in r500_1 s500_0; do                                                       # CPU, 2 to 3 min each: static values of the Supplemental Material
  python conv.py ../media/rods/$m.npz ${m}_M24.npz 24 160                        # refined contours, stored in media/rods/
  python stat2.py ../media/rods/${m}_M24.npz 1/12,1.5,4,10,50 24; done           # data/rods/static.jsonl

M=../media/rods; K=.7,.8,.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2.0,2.1,2.2,2.4
python clu.py out.jsonl $M/f1265_0.npz u thin 10 1e-4 $K 5 8 0                   # 1 min (CPU: 0.5 min per wave number): shaped rods
python clu.py out.jsonl $M/f1265_0.npz c thinc 10 1e-4 $K 5 8 0                  # 1 min: circles of the same area at the same centers
CUT=20 python clu.py out.jsonl $M/r4000_0.npz e thinrc 10 1e-4 $K 5 8 0          # 1 min: circles at random positions
python clu.py out.jsonl $M/f4000_0.npz u flat 10 1e-4 $K 5 8 0                   # 3 min: thick sample
python yeeslab.py yee.jsonl $M/f4000_0.npz,$M/f4000_0.npz u,c flat,flatc 10 0 48 500 1.0,1.2,1.4      # time domain, independent of clu.py
python grid2.py grid.jsonl $M/s500_0.npz 1024 1/12,1.5,4,10,50 10,4 .2,.3,.4,.5,.6 32 uc              # grid, static and waves
for m in s500_0 r500_1; do CPU=1 python bloch.py $m u 10,55,100,145 .5,.8,1.25 rows.jsonl; done       # CPU, 10 s per point; r500_1 with .45,.7,1.1
```

The contours of `r500_1` do not converge to the same accuracy as those at stealthy positions (F at a permittivity of 10 is 8 &times; 10<sup>&minus;11</sup> to 6 &times; 10<sup>&minus;9</sup> with 16 orders for three media, against 2 to 5 &times; 10<sup>&minus;13</sup>). `conv.py` refines a stored medium. With 24 orders *F* at a permittivity of 10 is 1.2 &times; 10<sup>&minus;12</sup> for `r500_1_M24` and 4.4 &times; 10<sup>&minus;15</sup> for `s500_0_M24`. In `data/rods/static.jsonl` `uniform` stands for the shaped rods and `circles` for circular rods of the same areas at the same centroids.

## Identical spheres with a sharp surface, `spheres_sharp/`

Each line of `data/search/law.jsonl` gives for one stealthy pattern (positions `x0` in `media/spheres_sharp/`) the static coefficient `F0` with multipoles up to order 2 and `Stau0`, *S*<sub>&tau;</sub> over the window. They were calculated by `scan.py` at the start of each search. The searches of the kinds `one`, `two`, `alld` and `pair` are not stored, only their starting positions. The three patterns from permittivity 1/12 to 50 are those of `order3.py rule start` (order 3).

```bash
mkdir -p out
python scan.py out/scan_rule_512.jsonl rule 512 .98,1.02,1.08,.9,1.2,1.5,.95,.97,.99,1.0,1.01,1.04 0:3 40 8      # 4 min; size, conditions per coordinate, seeds, steps, minutes
python scan.py out/scan_all_512.jsonl all 512 .98,1.02,1.08,.9,1.2,1.5,.95,.97,.99,1.0,1.01,1.04 0:3 40 9        # 8 min
python scan.py out/small.jsonl rule 128 .9 0:1 20 2 cpu                                                          # CPU, seconds
for k in "rule start" "rule result" "all result"; do python order3.py $k; done                                   # CPU: F of tables.py sharp
python fig2a.py sh83_0 4  1/12,.25,1.5,2.5,4,6.5,12,24,50                                                        # CPU: spheres of Fig. 2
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
