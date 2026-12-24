"""Long-wave amplitude T_ij(Q) = D_i - es E_i of the exact static response to a uniform field j, at the smallest wave vectors Q of the box (no wave solver).
V<T_ij T_kl*> = A d_ij d_kl + B(...)  ->  F = A+4B (law 1/(k l) = k^3 F/(6 pi)), VH/VV = B/(A+2B). Works for density fluctuations too (Q > 0).
python fq.py --files GLOB --phi 0.2 --r 1.5,4,12 --n 80 --w 0.15 --s 0:8 --qmax 4 --out NAME   (w in units of the mean spacing; tensor interface averaging unless --iso)"""
import sys, glob, json, time, argparse
from static import *
HERE = os.path.dirname(os.path.abspath(__file__))
def tq(med, L, e0, tol, qmax):
    """box tensor eps (3,3) and T(Q) for one of each +-Q pair with |Q|^2 <= qmax (2 pi/L)^2"""
    st = Stat(med, L); st.ref(e0); P, it, res = st.solve(np.eye(3), tol, 1500); n = st.n
    e = e0*(np.eye(3)+P[:, :, 0, 0, 0].real.cpu().numpy()); m = int(np.sqrt(qmax)); T = []; Q = []
    es = np.trace(e)/3
    for a in range(-m, m+1):
        for b in range(-m, m+1):
            for c in range(-m, m+1):
                q = np.array([a, b, c]); q2 = q@q
                if q2 == 0 or q2 > qmax or tuple(q) < tuple(-q): continue
                p = P[:, :, a % n, b % n, c % n].cpu().numpy(); u = q/np.sqrt(q2); lon = (p@u)[:, None]*u      # p = (eps/e0-1)E at Q for field j (rows); E_Q = -uu.p ; D_Q/e0 = p - uu.p
                D = e0*(p-lon); E = -lon; T.append((D-es*E)); Q.append(q)
    return e, np.array(T), np.array(Q), it, res
def ABc(T, V, es):
    """A, B (times V/es^2) from complex amplitudes (n,3,3)"""
    s = 0.5*(T+T.transpose(0, 2, 1)); tr = np.trace(s, axis1=1, axis2=2); dv = s-tr[:, None, None]*np.eye(3)/3; an = T-s
    B = (np.abs(dv)**2).sum((1, 2)).mean()/10; A = (np.abs(tr)**2).mean()/9-2*B/3; return A*V/es**2, B*V/es**2, (np.abs(an)**2).sum((1, 2)).mean()/max((np.abs(T)**2).sum((1, 2)).mean(), 1e-300)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("--files"); A("--phi", type=float, default=.2); A("--r", default="4"); A("--n", type=int, default=80); A("--w", type=float, default=.15); A("--s", default="0:8"); A("--qmax", type=int, default=4); A("--iso", action="store_true"); A("--tol", type=float, default=1e-7); A("--dev", default="cuda"); A("--out"); A("--tmax", type=float, default=1e9)
    a = ap.parse_args(); s0, s1 = map(int, a.s.split(":")); fs = sorted(glob.glob(a.files), key=lambda s: int(s.split("_s")[-1][:-4]))[s0:s1]; t0 = time.time(); R = {}; os.makedirs(HERE+"/out", exist_ok=True); torch.backends.cuda.matmul.allow_tf32 = False
    for f in fs:
        z = np.load(f); x = z["x"]; N = len(x); L = N**(1/3); s = indicator(x, L, a.phi, a.n, a.w, a.dev)
        for r in [float(t) for t in a.r.split(",")]:
            if time.time()-t0 > a.tmax: break
            e, T, Q, it, res = tq(Medium(s, r, L, not a.iso), L, mg(r, a.phi), a.tol, a.qmax); R.setdefault(r, []).append((e, T))
    for r, v in R.items():
        E = np.array([q[0] for q in v]); T = np.array([q[1] for q in v]); es = np.trace(E.mean(0))/3; V = float(N); ns = len(v); al = lambda i: ABc(T[i].reshape(-1, 3, 3), V, es); A_, B_, an = al(np.arange(ns)); J = np.array([al(np.delete(np.arange(ns), i)) for i in range(ns)]) if ns > 1 else np.zeros((1, 3))
        q = lambda A, B: np.array([A+4*B, B/(A+2*B)]); jk = np.array([q(*j[:2]) for j in J]); er = np.sqrt((ns-1)/ns*((jk-jk.mean(0))**2).sum(0)) if ns > 1 else [0, 0]; F, rat = q(A_, B_)
        d = 0.5*(E+E.transpose(0, 2, 1))-es*np.eye(3); t = np.trace(d, axis1=1, axis2=2)/3; dv = d-t[:, None, None]*np.eye(3); Fb = V*((t**2).mean()+(dv**2).sum((1, 2)).mean()/3)/es**2
        print(f"{a.out} r={r:g} phi={a.phi:g} N={N} n={a.n} w={a.w:g} {'iso' if a.iso else 'tensor'} samples {ns}: eps {es:.4f} F(Q) {F:.3e}({er[0]:.1e}) VH/VV {rat:.4f}({er[1]:.4f}) A/B {A_/B_:+.4f} antisym {an:.1e} | F(box tensor) {Fb:.3e} | it {it} res {res:.0e} {time.time()-t0:.0f}s", flush=True)
        np.savez(f"{HERE}/out/fq_{a.out}_r{r:g}_n{a.n}_w{a.w:g}{'_iso' if a.iso else ''}.npz", E=E, T=T, V=V, phi=a.phi)
