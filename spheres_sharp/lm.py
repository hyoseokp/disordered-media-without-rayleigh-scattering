"""Levenberg-Marquardt with a dense exact Jacobian for sum r(x)^2, contacts r_ij >= D as constraints that are switched on only when a step would break them, second-order correction of every step."""
import time, numpy as np, torch
from math import sqrt
from scipy.spatial import cKDTree
F64 = torch.float64
def near(x, L, R):
    """pairs closer than R: indices, difference vectors, distances (spacings)"""
    y = x.cpu().numpy() % 1.; y[y >= 1] = 0; p = cKDTree(y, boxsize=1.).query_pairs(R/L, output_type='ndarray'); d = y[p[:, 0]]-y[p[:, 1]]; d = (d-np.round(d))*L; return torch.as_tensor(p, device=x.device), torch.as_tensor(d, device=x.device), torch.as_tensor(np.sqrt((d**2).sum(1)), device=x.device)
def dmin(x): y = np.asarray(x) % 1.; y[y >= 1] = 0; return float(cKDTree(y, boxsize=1.).query(y, k=2)[0][:, 1].min()*len(y)**(1/3))
def lm(P, x, D, steps=60, tmax=1e9, goal=1e-22, wc=10., cap=.12, mu=1e-3, scale=None, log=None, every=5, second=True):
    """P: problem with res(x) -> (r, state), jac(state) -> J (derivative with respect to positions in spacings). scale: value of sum r^2 that counts as 1 (default: start).
    Returns x, history (step, sum r^2/scale, contact energy, mu, largest step, seconds), reason of the stop (goal; steps; time; minimum: the linear model promises less than 1e-9 of the sum; no descent), evaluations of r"""
    t0 = time.time(); L, n = P.L, 3*P.N; r, st = P.res(x); c = float((r**2).sum()); sc = scale or c; w = 1/sqrt(sc); r = r*w; ec = lambda x: float((wc*(1-near(x, L, D)[2]/D)).square().sum()); e = ec(x); cost = c/sc+e; H = [(0, c/sc, e, mu, 0., 0.)]; nu = 2.; stop = 'steps'; nf = 1; ns = 0
    for it in range(1, steps+1):
        J = P.jac(st); del st; J *= w; A = J.T@J; g = J.T@r; dg = float(A.diagonal().mean()); ij, d, l = near(x, L, D+.3); u = d/l[:, None]; rc = wc*(1-l/D); ok = False; I = ij[:, 0], ij[:, 1]; lin = lambda dx: rc-wc/D*((dx[I[0]]-dx[I[1]])*u).sum(1)
        for tr in range(12):
            on = rc > 0
            for ps in range(8):
                B = A.clone(); B.diagonal().add_(mu*dg); h = g.clone().view(-1, 3); k = torch.nonzero(on).ravel()
                if len(k):
                    a, b, v = I[0][k], I[1][k], u[k]; T = (wc/D)**2*v[:, :, None]*v[:, None, :]; f = (-wc/D*rc[k])[:, None]*v; h.index_add_(0, a, f); h.index_add_(0, b, -f); o = torch.arange(3, device=x.device)
                    for p, q, s in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)): B.index_put_(((3*p[:, None]+o)[:, :, None].expand(-1, 3, 3), (3*q[:, None]+o)[:, None, :].expand(-1, 3, 3)), s*T, accumulate=True)
                F, bad = torch.linalg.cholesky_ex(B); del B
                if int(bad): mu = max(4*mu, 1e-14); continue
                dx = -torch.cholesky_solve(h.reshape(-1, 1), F).view(-1, 3); m = float(dx.abs().max()); q = min(1., cap/m) if m > 0 else 1.; dx = dx*q; new = (lin(dx) > 1e-9) & ~on
                if not bool(new.any()): break
                on = on | new
            y = (x+dx/L) % 1.; r1, s1 = P.res(y); r1 = r1*w; nf += 1; c1 = float((r1**2).sum()); e1 = ec(y); v = dx.reshape(-1); pred = cost-(c/sc+2*float(g@v)+float(v@(A@v))+float((lin(dx)[on]**2).sum())); rho = (cost-c1-e1)/pred if pred > 0 else -1.
            if tr == 0: p0 = pred
            if second and np.isfinite(c1) and rho < .9 and c1+e1 > goal:                                                         # what the linear model missed is corrected with the same matrix
                h = (J.T@(r1-r-J@v)).view(-1, 3)
                if len(k): f = -(wc/D)*(wc*(1-near_l(y, I, L)[k]/D)-lin(dx)[k])[:, None]*u[k]; h.index_add_(0, I[0][k], f); h.index_add_(0, I[1][k], -f)
                d2 = -torch.cholesky_solve(h.reshape(-1, 1), F).view(-1, 3)
                if float(d2.norm()) < .75*float(dx.norm()):
                    z = (x+(dx+d2)/L) % 1.; r2, s2 = P.res(z); r2 = r2*w; nf += 1; c2 = float((r2**2).sum()); e2 = ec(z)
                    if c2+e2 < c1+e1: y, r1, s1, c1, e1 = z, r2, s2, c2, e2; rho = (cost-c1-e1)/pred if pred > 0 else -1.; ns += 1
                    del s2
            del F
            if c1+e1 < cost: ok = True; break
            del s1; mu = max(mu, 1e-15)*nu; nu *= 2
        if not ok: stop = 'minimum' if p0 < 1e-9*cost else 'no descent'; break
        del J, A; mu = max(mu*((.1 if tr == 0 else .5) if rho > .7 else .5 if rho > .4 else 1. if rho > .2 else 2.) if q == 1. else mu, 1e-15); nu = 2.; x, r, st, c, e = y, r1, s1, c1*sc, e1; cost = c1+e1; del r1, s1; H.append((it, c1, e1, mu, m, time.time()-t0))
        if log and (it % every == 0 or cost < goal): log(f'   {it}: {c1:.2e} contacts {e1:.1e} ({int(on.sum())}) mu {mu:.0e} step {m:.1e} gain ratio {rho:.2f} evaluations {nf} second {ns} {time.time()-t0:.0f}s')
        if cost < goal: stop = 'goal'; break
        if time.time()-t0 > tmax: stop = 'time'; break
    return x, np.array(H), stop, nf
def near_l(x, I, L): d = x[I[0]]-x[I[1]]; d = (d-torch.round(d))*L; return torch.linalg.norm(d, dim=1)
