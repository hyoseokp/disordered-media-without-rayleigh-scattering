"""Residual floor against the width of the window at fixed effort.
python scan.py OUT KIND N0 F,F,.. S0:S1 STEPS MINUTES [DEV]
KIND (real conditions per pair +-Q): dens 2 (density alone), rule 12 (density + traceless dipole sums), all 18 (polarisation to all orders, r = 12), one 6 and two 12 (all orders, field along one or two fixed axes), alld 20 (all orders + density), pair 36 (all orders at r = 12 and r = 4)
F = conditions/(3N-3); N near N0 and a full shell of wave vectors are chosen to meet it. Effort: at most 2 STEPS Levenberg-Marquardt steps; if 2 STEPS end the run, the weak conditions had weight 10 in the first half."""
import sys, json, time, os, numpy as np, torch
from math import pi
from mp import *
from lm import *
from pat import order
from gen_shu import shu
torch.backends.cuda.matmul.allow_tf32 = False; torch.set_grad_enabled(False)
R0, FILL, D = 12., .1, (6*.2/pi)**(1/3); NC = dict(dens=2, one=6, rule=12, two=12, all=18, alld=20, pair=36); n2 = np.sort((half_ball(1200)**2).sum(1))
def window(nc, N0, f):
    m = min(np.unique(n2)[:-60], key=lambda m: abs(1+nc*(n2 <= m).sum()/3/f-N0)); M = int((n2 <= m).sum()); return int(m), M, round(1+nc*M/3/f)
def start(kind, N, m, seed, dev):
    """dens: random numbers; else an ordinary stealthy pattern with the same window and the same smallest distance"""
    return torch.as_tensor(np.random.default_rng(seed).random((N, 3)) if kind == 'dens' else shu(N, m, D*1.0001, 1000+seed, dev, tol=1e-13)[0], device=dev)
def problem(kind, N, m, dev, wa):
    S = lambda r=R0, **k: Sphere(N, m, dev, FILL, r, 2, **k)
    return dict(dens=lambda: Density(N, m, dev), rule=lambda: Rule(N, m, dev, 30.), all=lambda: S(wa=wa), one=lambda: S(cols=(2,)), two=lambda: S(cols=(0, 1), wa=wa), alld=lambda: S(wa=wa, wr=1.), pair=lambda: Join(S(wa=wa), S(4., wa=wa)))[kind]()
def design(kind, x0, m, steps, tmax, dev, log=None):
    """returns pattern and a record: residual relative to the start (dens: mean S(Q) in the window), history, steps, evaluations, seconds"""
    N = len(x0); T = problem(kind, N, m, dev, 1.); c0 = 1. if kind == 'dens' else float((T.res(x0)[0]**2).sum()); two = kind in ('all', 'two', 'alld', 'pair'); x = x0; H = []; st = ev = 0; t = time.time()
    for P, k in ((problem(kind, N, m, dev, 10.), steps), (T, steps)) if two else ((T, 2*steps),):
        x, h, stop, nf = lm(P, x, D, steps=k, goal=1e-20, scale=c0, tmax=tmax-(time.time()-t), log=log, every=10); H += [float(f'{v:.3g}') for v in h[:, 1]]; st += len(h)-1; ev += nf
        if stop == 'goal' or time.time()-t > tmax: break
    if dev != 'cpu': torch.cuda.synchronize()
    return x, dict(res=float((T.res(x)[0]**2).sum())/c0, start=c0, stop=stop, steps=st, evals=ev, sec=time.time()-t, hist=H, contacts=float(h[-1][2]))
def facts(kind, x0, x, m, dev):
    N = len(x); o = dict(F={}, F0={}); R = Rule(N, m, dev, 30.); R.res(x); o.update(S=R.S, Stau=R.St); ok = kind != 'dens'
    if ok: R.res(x0); o.update(S0=R.S, Stau0=R.St)
    for r in (12., 4., 1.5) if N < 5000 else ():                                                                # memory: two matrices of (8N)^2
        V = Sphere(N, m, dev, FILL, r, 2); o['F'][f'{r:g}'], o['eps'+f'{r:g}'] = V.value(x)
        if ok: o['F0'][f'{r:g}'] = V.value(x0)[0]
    if N < 1200: V = Sphere(N, m, dev, FILL, R0, 3); o['F_l3'] = V.value(x)[0]; o['F0_l3'] = V.value(x0)[0] if ok else None
    o['order'] = order(x.cpu().numpy(), dev, x0.cpu().numpy() if ok else None)
    if ok: o['order0'] = {k: v for k, v in order(x0.cpu().numpy(), dev).items() if not isinstance(v, list)}
    return o
if __name__ == '__main__':
    O, kind, N0, fs, sd, steps, mins = sys.argv[1:8]; dev = sys.argv[8] if len(sys.argv) > 8 else 'cuda'; t0 = time.time(); s0, s1 = map(int, sd.split(':')); os.makedirs('out/pat', exist_ok=True); left = lambda: 60*float(mins)-(time.time()-t0)
    for seed in range(s0, s1):
        for f in map(float, fs.split(',')):
            if left() < 20: print('out of time before', kind, f, seed); continue
            m, M, N = window(NC[kind], int(N0), f); L = N**(1/3); x0 = start(kind, N, m, seed, dev); q = dict(kind=kind, n_c=NC[kind], N=N, m=m, M=M, f=NC[kind]*M/(3*N-3), K2=2*pi/L*(m+1)**.5, Ke=(12*pi**2*M/N)**(1/3), chi=M/(3*N-3), seed=seed, r=R0, fill=FILL, D=D)
            x, d = design(kind, x0, m, int(steps), left(), dev, lambda s: print(s, flush=True)); q.update(d); q.update(facts(kind, x0, x, m, dev)); np.savez(f'out/pat/{kind}_{N}_{m}_{seed}.npz', x0=x0.cpu().numpy(), x=x.cpu().numpy(), m=m, f=q['f'])
            open(O, 'a').write(json.dumps(q)+'\n'); a = q['order']; print(f"{kind} N {N} m {m} f {q['f']:.4f} K2 {q['K2']:.3f} seed {seed}: residual {q['res']:.1e} ({q['stop']}, {q['steps']} steps, {q['evals']} evaluations, {q['sec']:.0f}s)  F/F0 at r 12, 4, 1.5:", *([f"{q['F'][r]/q['F0'][r]:.1e}" for r in q['F']] if q['F0'] else [f"F {v:.1e}" for v in q['F'].values()]), f"S {q['S']:.0e} dmin {a['dmin']:.3f} Smax {a['Smax']:.1f} Q6 {a['Q6']:.3f} q6 {a['q6']:.3f} moved {a.get('moved', 0):.2f}  {time.time()-t0:.0f}s", flush=True)
            if dev != 'cpu': print(f'   memory {torch.cuda.max_memory_allocated()/1e9:.1f} GB', flush=True); torch.cuda.empty_cache()
