"""Stealthy hyperuniform point patterns in a periodic cube (unit density) with a soft-core repulsion, plus RSA controls."""
import os, sys, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np, torch
from scipy.optimize import minimize
from scipy.spatial import cKDTree
torch.set_num_threads(2)

def half_ball(n2max):
    """Integer vectors with 0 < n^2 <= n2max, one of each +-pair."""
    m = int(np.sqrt(n2max)) + 1
    g = np.arange(-m, m + 1)
    n = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    n2 = (n**2).sum(1)
    n = n[(n2 > 0) & (n2 <= n2max)]
    first = np.where(n[:, 0] != 0, n[:, 0], np.where(n[:, 1] != 0, n[:, 1], n[:, 2]))
    return n[first > 0]

def pick_shell(N, chi):
    """Largest n2max whose half ball holds at most chi*3*(N-1) vectors."""
    best = 1
    for n2 in range(1, 100000):
        if len(half_ball(n2)) > chi * 3 * (N - 1):
            break
        best = n2
    return best

class Energy:
    def __init__(self, N, n2max, D, A, dev):
        self.N, self.L, self.D, self.A, self.dev = N, N ** (1 / 3), D, A, dev
        n = half_ball(n2max)
        self.M = len(n)
        self.n = torch.tensor(n, device=dev)
        self.nd = self.n.to(torch.float64)
        self.m = int(np.abs(n).max())
        self.chunk = max(1, int(6e6 // N))

    def rho_terms(self, x):
        """Phase tables exp(-2 pi i n x) for every axis."""
        k = torch.arange(-self.m, self.m + 1, device=self.dev, dtype=torch.float64)
        ph = -2 * np.pi * x[:, :, None] * k
        return torch.complex(torch.cos(ph), torch.sin(ph))

    def stealth(self, x):
        t = self.rho_terms(x); E = 0.0; g = torch.zeros_like(x)
        for s in range(0, self.M, self.chunk):
            n = self.n[s:s + self.chunk] + self.m
            e = t[:, 0, n[:, 0]] * t[:, 1, n[:, 1]] * t[:, 2, n[:, 2]]
            r = e.sum(0)
            E += float((r.real**2 + r.imag**2).sum())
            w = r.conj()[:, None] * self.nd[s:s + self.chunk]          # d|rho|^2/dx = 2 Re[conj(rho) (-2 pi i n) e]
            g += 2 * 2 * np.pi * (e @ w).imag
        return E / self.N, g / self.N

    def core(self, x):
        X = x % 1.0
        X[X >= 1.0] = 0.0
        p = cKDTree(X, boxsize=1.0).query_pairs(self.D / self.L, output_type="ndarray")
        g = np.zeros_like(x)
        if len(p) == 0:
            return 0.0, g
        d = X[p[:, 0]] - X[p[:, 1]]; d -= np.round(d)
        r = np.sqrt((d**2).sum(1)) + 1e-300
        u = 1 - r * self.L / self.D
        f = (-2 * u * self.L / self.D / r)[:, None] * d
        np.add.at(g, p[:, 0], f); np.add.at(g, p[:, 1], -f)
        return self.A * float((u**2).sum()), self.A * g

    def __call__(self, v):
        x = v.reshape(-1, 3)
        E, g = self.stealth(torch.tensor(x, device=self.dev))
        g = g.cpu().numpy()
        if self.A:
            e2, g2 = self.core(x); E += e2; g = g + g2
        return E, g.ravel()

def shu(N, n2max, D, seed, dev, A=10.0, tol=1e-21, maxit=20000, verbose=False):
    """Minimise until the summed structure factor plus core energy is below tol."""
    rng = np.random.default_rng(seed)
    en = Energy(N, n2max, D, A, dev)
    x = rng.random((N, 3)).ravel(); t0 = time.time(); tot = 0
    for r in range(8):
        res = minimize(en, x, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxit, maxfun=maxit * 2, maxcor=30, ftol=0, gtol=1e-300, maxls=40))
        x = res.x; tot += res.nfev
        if verbose:
            print(f"  round {r} E={res.fun:.3e} nfev={res.nfev} {time.time()-t0:.0f}s {res.message}", flush=True)
        if res.fun < tol:
            break
    X = x.reshape(-1, 3) % 1.0
    Es = en.stealth(torch.tensor(X, device=dev))[0]
    d = cKDTree(np.where(X >= 1, 0, X), boxsize=1.0).query(X, k=2)[0][:, 1].min() * en.L
    return X, Es / en.M, d, tot, time.time() - t0

def rsa(N, D, seed):
    """Random sequential addition of hard spheres, diameter D, unit density."""
    rng = np.random.default_rng(seed); L = N ** (1 / 3); x = np.empty((N, 3)); n = 0
    while n < N:
        p = rng.random((4096, 3))
        for q in p:
            d = x[:n] - q; d -= np.round(d)
            if n == 0 or ((d**2).sum(1)).min() * L * L > D * D:
                x[n] = q; n += 1
                if n == N:
                    break
    return x

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=1000); ap.add_argument("--chi", type=float, default=0.35)
    ap.add_argument("--phi", type=float, default=0.25); ap.add_argument("--seeds", type=str, default="0:4")
    ap.add_argument("--kind", default="shu"); ap.add_argument("--dev", default="cuda"); ap.add_argument("--v", action="store_true")
    a = ap.parse_args()
    D = (6 * a.phi / np.pi) ** (1 / 3)
    s0, s1 = map(int, a.seeds.split(":"))
    here = os.path.dirname(os.path.abspath(__file__))
    if a.kind == "shu":
        n2 = pick_shell(a.N, a.chi); M = len(half_ball(n2)); L = a.N ** (1 / 3)
        print(f"N={a.N} n2max={n2} M={M} chi={M/3/(a.N-1):.4f} K={2*np.pi/L*np.sqrt(n2+1):.4f} D={D:.4f}", flush=True)
    for s in range(s0, s1):
        if a.kind == "shu":
            x, S, d, nf, t = shu(a.N, n2, D * 1.0001, 1000 + s, a.dev, verbose=a.v)
            f = f"{here}/data/shu_N{a.N}_c{int(round(a.chi*100))}_p{int(round(a.phi*1000))}_s{s}.npz"
            np.savez(f, x=x, n2max=n2, phi=a.phi, chi=M / 3 / (a.N - 1), Smean=S, dmin=d)
            print(f"seed {s}: mean S(q<K) = {S:.2e}, dmin = {d:.4f} (D={D:.4f}), nfev={nf}, {t:.0f}s", flush=True)
        else:
            t = time.time(); x = rsa(a.N, D, 5000 + s)
            f = f"{here}/data/rsa_N{a.N}_p{int(round(a.phi*1000))}_s{s}.npz"
            np.savez(f, x=x, n2max=0, phi=a.phi, chi=0.0, Smean=np.nan, dmin=D)
            print(f"rsa seed {s} {time.time()-t:.0f}s", flush=True)
