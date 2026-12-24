"""Finite sample of rods with any smooth contour in air, Gaussian beam at normal incidence, exact multiple scattering (cyl.py with the full scattering matrix of every rod, tmt.py).
python clu.py OUT.jsonl MEDIUM.npz WHICH NAME ratio|rigid tan k,k,.. [M] [w] [taper] [seed]      environment: SC (rms contour error), SP (rms position error), SE (rms permittivity error), all in units of the spacing (relative for SE); SA (rms relative area error), SO (common offset of all contours), CUT (thickness: only rods with |x| < CUT/2), REP (copies of the cell side by side along y)
rigid: metal rods with H along them, or sound past rigid rods.
WHICH: u stored contours, c circles of the same areas at the same centroids, e equal circles at the given places x0 or key x of a pattern file (fill .35)
loss = 1-|S21|^2-|S11|^2, side = share of the power scattered to 34-146 degrees on both sides (definitions of slab2.py), k = wave number in the medium with the Maxwell Garnett index"""
import sys, json, time
from tmt import *
import torch
import cyl
from slab2 import beam_s
if not torch.cuda.is_available() or os.environ.get("CPU"): torch.set_num_threads(int(os.environ.get("TH", 2)))


class Blk:
    """makes cyl.Rods.solve use full matrices in place of the diagonal"""
    def __init__(s, T): s.T = T
    def __getitem__(s, i): return s
    def __mul__(s, x): return torch.einsum("jmn,jnr->jmr", s.T, x)


class Shp(cyl.Rods):
    def __init__(s, x, k0, T, a, dev="cuda", dt=torch.complex64):
        """T (N, 2M+1, 2M+1) numpy; a: typical radius, sets the scaling of the unknowns"""
        M = T.shape[1]//2; super().__init__(x, k0, .1, 1.0, M, "te", dev, dt); h = abs(hankel1(np.arange(-M, M+1), k0*a)); s.h = torch.as_tensor(h, device=dev, dtype=torch.float32 if dt == torch.complex64 else torch.float64)[None, :, None]; s.s = Blk(torch.as_tensor(T*h[None, :, None], device=dev, dtype=dt))
    def G(s, b): return super().G(b/s.h)
    def solve(s, inc, tol=1e-6, mm=1500): return super().solve(inc, tol, mm)/s.h


def medium(f, which, fill=.35):
    """places (complex), contours, cell, fill"""
    z = np.load(f); key = None
    if "V" not in z.files: x = z["x"]; x = x[0] if x.ndim == 3 else x; L = len(x)**.5; x = (x[:, 0]+1j*x[:, 1])*L; V = np.full(len(x), fill); r = None
    else: L = float(z["L"]); x, V, r = z["x"], z["V"], z["r"]
    if which == "e": x = z["x0"] if "x0" in z.files else x; V = np.full(len(V), V.mean())
    if which in "ec": r = np.repeat(np.sqrt(V/pi)[:, None], 96, 1)
    x = np.mod(x.real, L)-L/2+1j*(np.mod(x.imag, L)-L/2); f = float((r**2).mean()*pi); return x, r, L, f*len(x)/L**2 if len(x) > .98*L**2 else f          # last: area share of the rods inside the sample


def spoil(x, r, sc, sp, sa, g, nh=6, so=0.):
    """contour error: equal rms in the harmonics 2..nh+1, position error, area error; so: the same offset of the contour for all rods"""
    N, nt = r.shape; t = 2*pi*np.arange(nt)/nt; m = np.arange(2, 2+nh); c = g.normal(size=(N, nh))+1j*g.normal(size=(N, nh)); r = r+so+sc/nh**.5*(c@np.exp(1j*m[:, None]*t)).real; return x+sp*(g.normal(size=N)+1j*g.normal(size=N)), r*np.sqrt(np.maximum(1+sa*g.normal(size=N), .1))[:, None]


def sample(x, r, taper, cut=0.):
    """whole rods with |x| < cut/2, centred on the beam waist; rod size grows as sin over taper spacings behind both faces (0: sharp faces). Returns places, contours, mask"""
    k = abs(x.real) < (cut/2 if cut else 1e9); x, r = x[k], r[k]; x = x-(x.real.min()+x.real.max())/2; X = x.real; d = np.minimum(X-X.min(), X.max()-X); s = np.sin(pi/2*np.clip((d+.5)/taper, .02, 1)) if taper else np.ones(len(x)); return x, r*s[:, None], k


def mg(r, th): return 1+2*th*(r-1)/(r+1-th*(r-1))


if __name__ == "__main__":
    a = sys.argv; dev = "cuda" if torch.cuda.is_available() and not os.environ.get("CPU") else "cpu"; x, r, L, fill = medium(a[2], a[3]); rig = a[5] == "rigid"; ra, tan = 1. if rig else float(eval(a[5])), float(a[6]); ks = [float(v) for v in a[7].split(",")]; M = int(a[8]) if len(a) > 8 else 5; w = float(a[9]) if len(a) > 9 else 8.; tp = float(a[10]) if len(a) > 10 else 8.; seed = int(a[11]) if len(a) > 11 else 0
    E = {k: float(os.environ.get(k, 0)) for k in ("SC", "SP", "SE", "SA", "SO")}; g = np.random.default_rng(100+seed); x, r = spoil(x, r, E["SC"], E["SP"], E["SA"], g, so=E["SO"]); eps = ra*(1+E["SE"]*g.normal(size=len(x)))*(1+1j*tan); CUT = float(os.environ.get("CUT", 0)); x, r, keep = sample(x, r, tp, CUT); REP = int(os.environ.get("REP", 1)); x = np.concatenate([x+1j*L*(j-(REP-1)/2) for j in range(REP)]); r = np.tile(r, (REP, 1)); eps = np.tile(eps[keep], REP); X = np.stack([x.real, x.imag], 1); ne = (1+fill)**.5 if rig else mg(ra, fill)**.5; y0 = np.array([float(v) for v in os.environ.get("Y0", "-9,0,9").split(",")])
    dt = torch.complex128 if os.environ.get("DP") else torch.complex64
    for k in ks:
        t0 = time.time(); k0 = k/ne; n1 = len(r)//REP; R = Shp(X, k0, np.tile(tmat(r[:n1] if dev == "cuda" else fine(r[:n1], 48), k0, eps[:n1], M, "rigid" if rig else "te", dev, 1000 if dev == "cuda" else 100), (REP, 1, 1)), (fill/pi)**.5, dev, dt); R.w = w; b = R.solve(R.beam(w, y0), float(os.environ.get("TOL", 1e-6))); t, rr, ext, sca, side, ph, W = beam_s(R, b, X[:, 0].min(), X[:, 0].max())
        q = dict(name=a[4], which=a[3], N=len(x), ratio="rigid" if rig else ra, tan=tan, k=k, k0=k0, M=M, w=w, taper=tp, cut=CUT, rep=REP, seed=seed, **E, T=(abs(t)**2).tolist(), R=(rr**2).tolist(), loss=(1-abs(t)**2-rr**2).tolist(), absorb=(ext-sca).tolist(), side=side.tolist(), it=R.it, res=R.res, W=W[::4].mean(1).tolist()); open(a[1], "a").write(json.dumps(q)+"\n")
        print("SLAB %s %s ratio %g tan %g k %.2f (k0 %.3f) M %d %s: T %.5f R %.1e loss %.5f absorbed %.5f side %.3e, it %d, residual %.0e, %.0f s" % (a[4], a[3], 0 if rig else ra, tan, k, k0, M, " ".join("%s %g" % v for v in list(E.items())+[("CUT", CUT)] if v[1]), np.mean(q["T"]), np.mean(q["R"]), np.mean(q["loss"]), np.mean(q["absorb"]), np.mean(q["side"]), R.it, R.res, time.time()-t0), flush=True); del R, b
        if dev == "cuda": torch.cuda.empty_cache()
