"""Rods (cross-sections in a square periodic cell) that all have the same uniform inner field: contours r_i(t) about given places (= centroids) with given areas, spectral accuracy; tuning of areas and/or places until the area density has no component at 0 < |Q| < KW.
Condition for every rod i, n >= 1:  int r^(1-n)/(1-n) exp(-i(n+1)t) dt = b_in  (n = 1: ln r), b_in = Taylor coefficients of the field of all the other rods (lap2.py); then the field of a uniform polarisation is uniform in every rod.
python uni.py OUT.npz PLACES FILL KW MODE [NT M VMIN]     PLACES: file.npy|file.npz:key[:index] (places in units of the cell), rsaN:core:seed;  MODE none | areas | places | both | apex"""
import sys, time
from lap2 import *
pi = np.pi


def moments(r, M):
    """int w^m dA, m = 0..M"""
    t = 2*pi*np.arange(r.shape[1])/r.shape[1]; o = []; p = r*r
    for k in range(M+1): o.append(2*pi/(k+2)*(p*np.exp(1j*k*t)).mean(1)); p = p*r
    return np.stack(o, 1)


def lhs(r, M):
    """left-hand sides C_n, n = 1..M"""
    t = 2*pi*np.arange(r.shape[1])/r.shape[1]; o = [2*pi*(np.log(r)*np.exp(-2j*t)).mean(1)]; p = 1/r
    for n in range(2, M+1): o.append(2*pi/(1-n)*(p*np.exp(-1j*(n+1)*t)).mean(1)); p = p/r
    return np.stack(o, 1)


def step(r, V, a, M, b, c):
    """one Newton step of every rod for given outside field b (n = 1..M), area V and centroid at the origin; returns the change of r and the residual in units of a"""
    N, nt = r.shape; t = 2*pi*np.arange(nt)/nt; m = np.arange(1, M+2); Phi = np.concatenate([np.ones((1, nt))]+[np.stack([np.cos(k*t), np.sin(k*t)]) for k in m]); w = 2*pi/nt; sc = a[:, None]**np.arange(1, M+1); X = (lhs(r, M)-b)*sc; Y = c[:, 1]/a**2; R = np.stack([(c[:, 0].real-V)/a, Y.real, Y.imag], 1); R = np.concatenate([R, X.real, X.imag], 1); q = np.empty((N, M, nt), complex); p = 1/r
    for k in range(M): q[:, k] = p*np.exp(-1j*(k+2)*t)*sc[:, k:k+1]; p = p/r
    g = r*r*np.exp(1j*t)/a[:, None]**2; G = np.concatenate([(r/a[:, None])[:, None], g.real[:, None], g.imag[:, None], q.real, q.imag], 1)*w; d = np.linalg.solve(G@Phi.T, -R[..., None])[..., 0]@Phi; return d*np.minimum(1, .3*a/abs(d).max(1))[:, None], abs(R/a[:, None]).max()


def shapes(x, V, L, M=16, nt=96, r=None, tol=1e-12, mm=60, per=None, dl=0.):
    """contours for centroids x (complex) and areas V; dl: constant added to the condition n = 1 = pi (N_y - N_x), different inner fields for the two field directions (slab in a cell with empty space beside it: dl = -pi (fill in the slab - fill of the cell) keeps the rods inside round on average)"""
    per = per or Per(x, L, M); a = np.sqrt(V/pi); r = np.repeat(a[:, None], nt, 1) if r is None else r*np.sqrt(V/moments(r, 0)[:, 0].real)[:, None]
    for it in range(mm):
        c = moments(r, M); b = per.field(c)[:, 1:]; b[:, 0] += dl; d, err = step(r, V, a, M, b, c)
        if err < tol: break
        r = r+d
    return r, err, it


def shapes_apex(x, V, L, M=16, nt=96, r=None, o=None, tol=1e-10, mm=200, mem=8):
    """contours for given apex places x of the paraboloids (always solvable) and areas V; returns contours about their centroids o"""
    N = len(x); a = np.sqrt(V/pi); th = V.sum()/L**2; o = x.copy() if o is None else o.copy(); r = np.repeat(a[:, None], nt, 1) if r is None else r*np.sqrt(V/moments(r, 0)[:, 0].real)[:, None]; H = []; t = 2*pi*np.arange(nt)/nt
    for it in range(mm):
        per = Per(o, L, M); c = moments(r, M); b = per.field(c); d, err = step(r, V, a, M, b[:, 1:], c); C0 = (r*np.exp(-1j*t)).mean(1)*2*pi; g = -(1-th)*(o+np.conj(C0-b[:, 0]-per.back(c))/pi/(1-th)-x); p, q = (b[:, 1]/pi).real, (b[:, 1]/pi).imag          # d - conj(b1 d)/pi = g
        D = (1-p)*(1+p)-q*q; u = ((1+p)*g.real-q*g.imag)/D+1j*((1-p)*g.imag-q*g.real)/D; u = u*np.minimum(1, .15*a/np.maximum(abs(u), 1e-300)); e2 = abs(g/a).max()
        if max(err, e2) < tol: break
        S, G = np.concatenate([r.ravel(), o.real, o.imag]), np.concatenate([d.ravel(), u.real, u.imag]); H.append((S, G)); H = H[-mem:]; n = S+G
        if len(H) > 2 and max(err, e2) < .2: X = np.stack([G-h[1] for h in H[:-1]], 1); k = X.T@X; w = np.linalg.solve(k+1e-13*np.trace(k)*np.eye(len(k)), X.T@G); n = n-sum(v*(S-h[0]+G-h[1]) for v, h in zip(w, H[:-1]))
        r = n[:N*nt].reshape(N, nt); o = n[N*nt:N*nt+N]+1j*n[N*nt+N:]
    return r, o, max(err, e2), it


@nb.njit(parallel=True, fastmath=True, cache=True)
def dens(x, w, dw, Q):
    """sum_j exp(-iQ x_j) int_Dj exp(-iQ w) dA from the contours w, dw = dw/dt * (2 pi/nt)"""
    o = np.zeros(len(Q), np.complex128)
    for k in nb.prange(len(Q)):
        qx, qy = Q[k, 0], Q[k, 1]; sr = si = 0.
        for j in range(len(x)):
            for l in range(w.shape[1]):
                p = qx*(x[j].real+w[j, l].real)+qy*(x[j].imag+w[j, l].imag); f = qx*dw[j, l].imag-qy*dw[j, l].real; sr += f*np.sin(p); si += f*np.cos(p)
        o[k] = (sr+1j*si)/(qx*qx+qy*qy)
    return o


def diff(f):
    """derivative with respect to the angle (periodic, last axis)"""
    n = f.shape[-1]; k = np.fft.fftfreq(n, 1/n); k[n//2] = 0; g = np.fft.ifft(1j*k*np.fft.fft(f)); return g.real if np.isrealobj(f) else g


def contour(r, sub=1):
    t = 2*pi*np.arange(r.shape[1])/r.shape[1]; w = r*np.exp(1j*t); return w[:, ::sub], (diff(w)*2*pi/r.shape[1])[:, ::sub]*sub


def window(L, KW):
    """one of every pair +-Q with 0 < |Q| < KW"""
    m = int(KW*L/2/pi)+1; g = np.array([(i, j) for i in range(0, m+1) for j in range(-m, m+1) if i > 0 or j > 0]); q = 2*pi/L*g; return q[np.hypot(*q.T) < KW-1e-9]


def posi(J, t, V0, vmin, it=60):
    """areas closest to V0 with J V = t and V >= vmin (semismooth Newton for the multipliers)"""
    l = np.zeros(len(t))
    for i in range(it):
        V = np.maximum(vmin, V0+J.T@l); F = J@V-t; e = abs(F).max()/abs(t).max()
        if e < 1e-13: break
        D = (V > vmin); H = (J*D)@J.T; H[np.diag_indices(len(H))] += 1e-12*np.trace(H)/len(H); l = l-np.linalg.solve(H, F)
    return V, e, i


def tune(x, V, L, KW, mode="areas", M=16, nt=96, vmin=.3, steps=14, goal=1e-20, log=print, tol=1e-10, start=None, dl=None, big=.12, reg=1e-13):
    """returns centroids, areas, contours, history of the mean spectral density of the area in the window, A <|s(Q)|^2>.
    mode: areas (given centroids), places (equal areas, centroids move), both; apex = areas for given places of the paraboloids (random patterns; there the rods shift against a density wave, which divides the response by up to (1+fill)/(1-fill), less at larger |Q|, empirical). Newton steps with the derivatives of circles; start = (centroids, contours) for a warm start; dl: slab with faces normal to x (constant of shapes()), conditions with Q_y = 0 left out; big: largest move of a rod per step, reg: damping of nearly dependent conditions (strips)"""
    from scipy.special import j0, j1
    y = x; x = x.copy(); N = len(x); A = L*L; Q = window(L, KW); Q = Q if dl is None else Q[abs(Q[:, 1]) > 1e-9]; q = np.hypot(*Q.T); r = None; h = []; x, r = (x, None) if start is None else (start[0].copy(), start[1]); t0 = time.time(); vb = V.mean(); Vo = V; ri = lambda z: np.concatenate([z.real, z.imag]); per = None; th = V.sum()/A; back = 1/(1+2*th/(1-th)*np.exp(-q**2/6.5))[:, None] if mode == "apex" else 1.
    for i in range(steps+1):
        ti = max(tol, min(1e-3, .003*h[-1]**.5)) if h and goal < 1e-15 else 1e-3 if i == 0 and mode != "none" else tol
        while True:
            if mode == "apex":
                d = np.log(V/Vo); ns = max(1, int(np.ceil(abs(d).max()/.4)))          # large changes of area in stages
                for u in range(1, ns): Vi = Vo*np.exp(d*u/ns); r, x, *_ = shapes_apex(y, Vi*V.sum()/Vi.sum(), L, M, nt, r, x, 3e-2)
                r, x, err, it = shapes_apex(y, V, L, M, nt, r, x, ti); Vo = V
            else: per = Per(x, L, M) if per is None or mode != "areas" else per; r, err, it = shapes(x, V, L, M, nt, r, ti, 60, per, dl or 0.)
            w, dw = contour(r, 2 if nt >= 96 else 1); S = dens(x, w, dw, Q); C = (abs(S)**2).mean()/A
            if ti <= max(tol, .02*C**.5): break
            ti = max(tol, .003*C**.5)
        h.append(C); log("  step %d: density in the window %.2e, areas rms %.4f (%.3f..%.3f), shape residual %.0e in %d, %.0f s" % (i, C, V.std()/vb, V.min()/vb, V.max()/vb, err, it, time.time()-t0), flush=True)
        if i == steps or C < goal or mode == "none" or (i > 5 and C > .5*h[-2]): break
        a = np.sqrt(V/pi); e = np.exp(-1j*(Q[:, :1]*x.real+Q[:, 1:]*x.imag)); qa = q[:, None]*a; F = ri(S)
        if mode in ("areas", "apex"):
            J = np.concatenate([ri(e*j0(qa)*back), np.ones((1, N))]); F = np.append(F, V.sum()-N*vb); V, er, k = posi(J, J@V-F, np.full(N, vb), vmin*vb)
        else:
            f = 2*pi*a*j1(qa)/q[:, None]*e*-1j; J = [ri(f*Q[:, :1]), ri(f*Q[:, 1:])]; B = mode == "both"
            if B: J = [np.concatenate([J[0], np.zeros((1, N))]), np.concatenate([J[1], np.zeros((1, N))]), np.concatenate([ri(e*j0(qa)), np.ones((1, N))])*.3]; F = np.append(F, V.sum()-N*vb)
            J = np.concatenate(J, 1); H = J@J.T; H[np.diag_indices(len(H))] += reg*np.trace(H)/len(H); d = -J.T@np.linalg.solve(H, F); mv = d[:N]+1j*d[N:2*N]; x = x+mv*np.minimum(1, big/np.maximum(abs(mv), 1e-300)); V = V+.3*d[2*N:] if B else V
    return x, V, r, np.array(h), err


def report(x, V, r, L):
    """gap between neighbours, radius of curvature, half axes, roundness"""
    from scipy.spatial import cKDTree
    N, nt = r.shape; w, dw = contour(r); d1 = dw*nt/2/pi; d2 = diff(d1); kap = (d1.conj()*d2).imag/abs(d1)**3; f = np.fft.fft(r)/nt; big = 8*nt; F = np.zeros((N, big), complex); F[:, :nt//2] = f[:, :nt//2]; F[:, -(nt//2-1):] = f[:, -(nt//2-1):]; rb = np.fft.ifft(F).real*big; tb = 2*pi*np.arange(big)/big; z = x[:, None]+rb*np.exp(1j*tb); p = np.stack([z.real.ravel(), z.imag.ravel()], 1) % L; p[p >= L] = 0; own = np.repeat(np.arange(N), big); T = cKDTree(p, boxsize=L); g = np.full(N, np.inf)
    y = np.stack([x.real, x.imag], 1) % L; y[y >= L] = 0; pr = cKDTree(y, boxsize=L).query_pairs(1.6, output_type="ndarray")
    for i, j in pr:
        s = x[j]-x[i]; s -= L*(np.round(s.real/L)+1j*np.round(s.imag/L)); A = rb[i, ::4]*np.exp(1j*tb[::4]); B = s+rb[j, ::4]*np.exp(1j*tb[::4]); d = abs(A[:, None]-B).min(); g[i] = min(g[i], d); g[j] = min(g[j], d)
    c = np.stack([2*pi/4*(r**4*np.exp(2j*2*pi*np.arange(nt)/nt)).mean(1), 2*pi/4*(r**4).mean(1)], 1); e = abs(c[:, 0])/c[:, 1].real; ax = np.sqrt((1+e)/(1-e))
    return dict(gap_min=g.min(), gap_median=np.median(g), curv_radius_min=1/kap.max(), concave=float((kap < 0).any(1).mean()), aspect_mean=ax.mean(), aspect_max=ax.max(), rmin=(r/np.sqrt(V/pi)[:, None]).min(), rmax=(r/np.sqrt(V/pi)[:, None]).max(), area_rms=V.std()/V.mean(), area_min=V.min()/V.mean(), area_max=V.max()/V.mean()), g, 1/kap.max(1), ax


def rsa(N, core, seed):
    """random sequential places in units of the cell"""
    g = np.random.default_rng(seed); s = core/N**.5; m = int(1/s); cell = {}; x = []
    while len(x) < N:
        y = g.random(2); c = (int(y[0]*m), int(y[1]*m)); ok = True
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for q in cell.get(((c[0]+i) % m, (c[1]+j) % m), ()):
                    d = x[q]-y; d -= np.round(d)
                    if (d*d).sum() < s*s: ok = False
        if ok: cell.setdefault(c, []).append(len(x)); x.append(y)
    return np.array(x)


def places(f):
    if f.startswith("rsa"): N, c, s = f[3:].split(":"); return rsa(int(N), float(c), int(s))
    p = f.split(":"); k = 2 if len(p[0]) == 1 else 1; name = ":".join(p[:k]); z = np.load(name)
    if name.endswith("npz"): z = z[p[k]]; z = z[int(p[k+1])] if len(p) > k+1 else z
    return z


if __name__ == "__main__":
    a = sys.argv; y = places(a[2]); th, KW, mode = float(a[3]), float(a[4]), a[5]; nt = int(a[6]) if len(a) > 6 else 96; M = int(a[7]) if len(a) > 7 else 16; vm = float(a[8]) if len(a) > 8 else .3; N = len(y); L = N**.5; x = (y[:, 0]+1j*y[:, 1])*L; V = np.full(N, th)
    print("%s: N %d, fill %.2f, KW %.3f, pairs %d = %.2f of N/2, mode %s" % (a[2], N, th, KW, len(window(L, KW)), len(window(L, KW))/(N/2), mode), flush=True); x1, V, r, h, err = tune(x, V, L, KW, mode, M, nt, vm); q, g, c, ax = report(x1, V, r, L); mv = x1-x; print("  "+", ".join("%s %.4f" % (k, v) for k, v in q.items())+", places moved rms %.4f" % (abs(mv)**2).mean()**.5, flush=True); np.savez(a[1], x=x1, V=V, r=r, L=L, fill=th, KW=KW, hist=h, err=err, gap=g, curv=c, aspect=ax, x0=x)
