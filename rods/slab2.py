"""Finite slab of rods in air, Gaussian beam at normal incidence: coherent transmission and reflection, scattered power, angular pattern. Exact multiple scattering (cyl.py).
python slab2.py OUT.jsonl LABEL PATTERN.npz key phi eps pol w sigma dspread tan nrel k,k,.. [M] [dev] [seed0]
PATTERN: positions r (n,2) in units of the spacing with keys Lx, Ly. k = wave number in the medium of the design (k0 = k/n_eff, n_eff from the static tensor for te, mean eps for tm; neff = number or function of k overrides it: use it, the index of the rods grows by 5 % up to k = 2)
loss = 1 - |S21|^2 - |S11|^2 with S21, S11 = overlap with the incident beam mode behind and in front of the sample, refocused (a slab of index n shifts the focus by L (1 - 1/n))"""
import sys, json, time, os
from cyl import *


def beam_s(r, b, x0, x1, th_side=(0.6, 2.54)):
    """S21, S11 (overlap with the same beam at best focus: the slab shifts the waist; mirror at the best plane), forward and backward power, power scattered to the side; relative to the incident power"""
    q, th, kx = r.bq, r.bth, np.sqrt(r.k0**2-r.bq**2); dq = q[1]-q[0]; a = np.exp(-q**2*r.w**2/4)[:, None]*np.exp(-1j*q[:, None]*r.y0); f = r.far(b, th); P0 = (kx[:, None]*abs(a)**2).sum(0)
    o = kx[:, None]*a.conj()*(a+2/kx[:, None]*f); Z = np.linspace(-.6*(x1-x0), .2*(x1-x0), 81); tt = np.array([(o*np.exp(-1j*(kx[:, None]-r.k0)*z)).sum(0)/P0 for z in Z]); t = tt[abs(tt).argmax(0), np.arange(tt.shape[1])]; g = r.far(b, np.pi-th); X = np.linspace(x0, x1, 41); rr = np.array([abs((a.conj()*2*g*np.exp(-2j*kx[:, None]*x)).sum(0)/P0) for x in X]).max(0)
    n = 1440; ph = 2*np.pi*(np.arange(n)+0.5)/n-np.pi; W = 2/np.pi*abs(r.far(b, ph))**2/(P0*dq/2/np.pi); d = 2*np.pi/n; ext = -4*(a.conj()*f).real.sum(0)*dq/2/np.pi/(P0*dq/2/np.pi); side = W[(abs(ph) > th_side[0]) & (abs(ph) < th_side[1])].sum(0)*d; return t, rr, ext, W.sum(0)*d, side, ph, W


def run(out, lab, x, phi, eps, pol, w, sig, dsp, tan, nrel, ks, M=2, dev="cuda", seed0=0, y0=None, neff=None, ang=None, direct=None, taper=0.0):
    a = (phi/np.pi)**.5; be = (eps-1)/(eps+1) if np.isfinite(eps) else 1.0; ne = neff or ((1+phi*be)/(1-phi*be) if pol != "tm" else 1+phi*(eps-1))**.5; N = len(x); direct = N*(2*M+1) <= 10500 if direct is None else direct; y0 = np.zeros(1) if y0 is None else np.asarray(y0, float); res = []
    for s in range(seed0, seed0+nrel):
        g = np.random.default_rng(1000+s); X = x+sig*g.normal(size=x.shape); A = a*(1+dsp*g.normal(size=N)); d = np.minimum(X[:, 0]-X[:, 0].min(), X[:, 0].max()-X[:, 0]); A = A*np.sin(np.pi/2*np.clip((d+.5)/taper, .02, 1)) if taper else A          # taper: rod area grows as sin^2 over this length behind the front and the back face
        for k in ks:
            t0 = time.time(); k0 = k/(ne(k) if callable(ne) else ne); r = Rods(X, k0, A, eps*(1+1j*tan), M, pol, dev, C64); inc = r.beam(w, y0); r.w = w; b = r.solve(inc, 1e-5, direct=direct); t, rr, ext, sca, side, ph, W = beam_s(r, b, x[:, 0].min(), x[:, 0].max())
            q = dict(lab=lab, N=N, phi=phi, eps=eps, pol=pol, w=w, sig=sig, dsp=dsp, taper=taper, tan=tan, s=s, k=k, k0=k0, M=M, T=(abs(t)**2).tolist(), arg=np.angle(t).tolist(), R=(rr**2).tolist(), loss=(1-abs(t)**2-rr**2).tolist(), absorb=(ext-sca).tolist(), side=side.tolist(), it=r.it, res=r.res, sec=round(time.time()-t0, 1)); open(out, "a").write(json.dumps(q)+"\n"); res.append(q)
            if ang: np.savez(ang % (lab, pol, k, s), ph=ph, W=W)
            del r, b
            if dev == "cuda": torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    a = sys.argv; z = np.load(a[3]); x = z[a[4]]; Ly = float(z["Ly"]); w = float(a[8]); M = int(a[14]) if len(a) > 14 else 2; dev = a[15] if len(a) > 15 else "cuda"; s0 = int(a[16]) if len(a) > 16 else 0
    for q in run(a[1], a[2], x, float(a[5]), float(eval(a[6])), a[7], w, float(a[9]), float(a[10]), float(a[11]), int(a[12]), [float(v) for v in a[13].split(",")], M, dev, s0, None if "Y0" not in os.environ else [float(v) for v in os.environ["Y0"].split(",")], taper=float(os.environ.get("TAPER", 0))): print(q["lab"], q["pol"], "k %.3f T %.4f R %.4f loss %.4f absorbed %.5f side %.5f it %d res %.0e %.0fs" % (q["k"], *[np.mean(q[c]) for c in ("T", "R", "loss", "absorb", "side")], q["it"], q["res"], q["sec"]), flush=True)
