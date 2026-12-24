"""All-order wave solver at finite k: does the static floor decide?
python kwave.py OUT N0 F18 J,J,.. CELLS STEPS MINUTES [DEV]      ordinary stealthy pattern, rule pattern and all-order pattern with the same window and start; F18 = 18 pairs/(3N-3); k = 2 pi/L sqrt(J)
For every k: 1/(kl) of the full solution, and of the static response of the same grid medium for exactly the same incident and scattered waves; law = k^3 F/(6 pi) with F of the sharp spheres (mean over the window).
The grid spheres have soft edges (1.2 cells); their radius is adjusted once per grid so that the effective permittivity of the stealthy pattern equals that of sharp spheres."""
import sys, json, time, numpy as np, torch
from math import pi
from med import indicator, Medium, pol_basis
from tmat import Lip, mg
def lattice(j): g = np.arange(-4, 5); p = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3); return p[(p**2).sum(1) == j]
def medium(x, fill, r, n, dev): L = len(x)**(1/3); return Medium(indicator(torch.as_tensor(x), L, fill, n, 1.2*L/n, dev), r, L, True)
def inv_kl(med, N, e0, j, h=.01, eta=.02, gap=.1, tol=1e-7):
    """waves along all lattice directions of length sqrt(j), scattering into all others of this length; returns 1/(kl), k, effective permittivity, iterations, true residual, number of scattered waves"""
    L = N**(1/3); p = lattice(j); p = p[:len(p)//2]; k = 2*pi/L*j**.5; u = p/j**.5; R = []; ee = []
    for b in range(0, len(u), 3):
        v = u[b:b+3]
        for ev in pol_basis(v):
            lp = Lip(med, L, k*v, k, eta, False, gap)
            for _ in range(0 if R else 2): lp.ref(e0); P, it, res = lp.solve(ev, 1e-4); e0 = e0*(1+float(lp.pol0(P, ev).real.mean()))
            lp.ref(e0); P, it, res = lp.solve(ev, tol); R.append(lp.shell(P, h)[0]); ee.append(float((e0*(1+lp.pol0(P, ev))).real.mean())); del P, lp
    R = np.concatenate(R); return float(k**3/4/pi*R[:, 0].sum()/R[:, 3].sum()), k, float(np.mean(ee)), it, res, int(R[:, 2].sum())
def static_kl(med, N, e0, js, tols=(1e-4, 1e-4, 1e-4, 1e-8)):
    """1/(kl) of the static response T(Q), Q = k'-k, for the waves of inv_kl; also the effective permittivity"""
    L = N**(1/3); lp = Lip(med, L, np.zeros((3, 3)), 1e-9, 0., False, 0.); e = np.eye(3)
    for tol in tols: es = e0; lp.ref(es); P, it, res = lp.solve(e, tol); e0 = es*(1+float(lp.pol0(P, e).real.mean()))
    n = med.et.shape[0]; o = []
    for j in js:
        p = lattice(j); a, b = [i.ravel() for i in np.meshgrid(range(len(p)), range(len(p)), indexing='ij')]; on = a != b; a, b = p[a[on]], p[b[on]]; q = torch.as_tensor((b-a) % n); T = P[:, :, q[:, 0], q[:, 1], q[:, 2]].permute(2, 1, 0).cpu().numpy(); t = lambda v: np.eye(3)-v[:, :, None]*v[:, None, :]/j; o.append(float((2*pi/L*j**.5)**3/4/pi*N*(np.abs(t(b)@T@t(a))**2).sum((1, 2)).mean()/2))
    return o, e0
def match(x, fill, r, n, dev, eps, rounds=3):
    """fill of the grid spheres for which the grid medium has the effective permittivity eps of the sharp spheres (their dipole is right then)"""
    f = fill
    for _ in range(rounds): es = static_kl(medium(x, f, r, n, dev), len(x), eps, [], (1e-4,)*3)[1]; f *= (eps-1)/(es-1)
    return f
if __name__ == '__main__':
    from scan import *
    O, N0, f, js, cells, steps, mins = sys.argv[1:8]; dev = sys.argv[8] if len(sys.argv) > 8 else 'cuda'; t0 = time.time(); js = [int(j) for j in js.split(',')]; m, M, N = window(18, int(N0), float(f)); L = N**(1/3); K2 = 2*pi/L*(m+1)**.5; n = min((2**a*3**b*5**c for a in range(1, 9) for b in range(4) for c in range(4)), key=lambda n: (abs(n-float(cells)*L), n)); x0 = start('all', N, m, 0, dev); V = Sphere(N, m, dev, FILL, R0, 3 if N < 1200 else 2)
    fl = match(x0.cpu().numpy(), FILL, R0, n, dev, V.value(x0)[1]); print(f'fill of the grid spheres {fl:.4f} (sharp {FILL}) {time.time()-t0:.0f}s', flush=True)
    for a in ('stealthy', 'rule', 'all'):
        x = x0; d = {}
        if a != 'stealthy': x, d = design(a, x0, m, int(steps), 60*float(mins)/4, dev, lambda s: print(s, flush=True))
        F, e = V.value(x); med = medium(x.cpu().numpy(), fl, R0, n, dev); st, es = static_kl(med, N, e, js); q = dict(pattern=a, N=N, m=m, K2=K2, f18=18*M/(3*N-3), f12=12*M/(3*N-3), n=n, fill_grid=fl, F=F, eps=e, eps_grid=es, res=d.get('res'), wave=[])
        for j, s in zip(js, st):
            if time.time()-t0 > 60*float(mins): print('out of time'); break
            v = inv_kl(med, N, es, j); q['wave'].append(dict(j=j, k=v[1], kK=v[1]/K2, inv_kl=v[0], static=s, law=v[1]**3*F/6/pi, eps=v[2], it=v[3], res=v[4], waves=v[5])); w = q['wave'][-1]
            print(f"{a} N {N} K2 {K2:.3f} grid {n}: k/K2 {w['kK']:.3f} 1/(kl) {v[0]:.3e}, static response of the same medium {s:.3e}, law with F = {F:.2e} {w['law']:.3e}; eps {v[2]:.4f} (static {es:.4f}, sharp {e:.4f}) iterations {v[3]} residual {v[4]:.0e} waves {v[5]}  {time.time()-t0:.0f}s", flush=True)
        open(O, 'a').write(json.dumps(q)+'\n'); del med
