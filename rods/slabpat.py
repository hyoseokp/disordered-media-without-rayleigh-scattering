"""Points in a strip of a square periodic cell (empty strip of width GAP beside it) with no Fourier component at 0 < |Q| < KW, Q_y != 0, and no pair closer than CORE: start from a cut periodic pattern, energy sum |rho(Q)|^2/N + contacts + walls, L-BFGS.
python slabpat.py OUT.npz PLACES KW GAP CORE [EDGE]     EDGE: smallest distance of a centre from the faces of the strip"""
from uni import *
from scipy.optimize import minimize
from scipy.spatial import cKDTree


W = 12; BE = 2.3*W


@nb.njit(fastmath=True, cache=True)
def spread(x, y, n, B):
    """kernel sum on an n x n grid; x, y in grid units"""
    a = np.empty(W); b = np.empty(W)
    for j in range(len(x)):
        ix = int(np.ceil(x[j]-W/2)); iy = int(np.ceil(y[j]-W/2))
        for k in range(W): z = 2*(ix+k-x[j])/W; a[k] = np.exp(BE*(np.sqrt(max(1-z*z, 0.))-1)); z = 2*(iy+k-y[j])/W; b[k] = np.exp(BE*(np.sqrt(max(1-z*z, 0.))-1))
        for k in range(W):
            p = (ix+k) % n
            for l in range(W): B[p, (iy+l) % n] += a[k]*b[l]


@nb.njit(fastmath=True, cache=True)
def back(x, y, F, gx, gy):
    """derivative of sum F * kernel with respect to the places"""
    n = len(F); a = np.empty(W); b = np.empty(W); da = np.empty(W); db = np.empty(W)
    for j in range(len(x)):
        ix = int(np.ceil(x[j]-W/2)); iy = int(np.ceil(y[j]-W/2)); u = v = 0.
        for k in range(W):
            z = 2*(ix+k-x[j])/W; r = np.sqrt(max(1-z*z, 1e-12)); a[k] = np.exp(BE*(r-1)); da[k] = a[k]*BE*z/r*2/W; z = 2*(iy+k-y[j])/W; r = np.sqrt(max(1-z*z, 1e-12)); b[k] = np.exp(BE*(r-1)); db[k] = b[k]*BE*z/r*2/W
        for k in range(W):
            p = (ix+k) % n
            for l in range(W): f = F[p, (iy+l) % n]; u += f*da[k]*b[l]; v += f*a[k]*db[l]
        gx[j] = u; gy[j] = v


class Sum:
    """sum over the window (half plane) of |rho(Q)|^2 and its gradient, non-uniform FFT"""
    def __init__(s, L, Q):
        g = np.rint(Q*L/2/pi).astype(int); s.n = n = int(2*np.ceil(2.2*(abs(g).max()+1))); s.g, s.L = g, L; z = (np.arange(4000)+.5)/4000*2-1; ph = np.exp(BE*(np.sqrt(1-z*z)-1)); ft = lambda m: (ph*np.cos(2*pi*m/n*z*W/2)).mean()*W; d = np.array([ft(m) for m in range(abs(g).max()+1)]); s.w = np.zeros((n, n)); s.w[g[:, 0] % n, g[:, 1] % n] = 1/(d[abs(g[:, 0])]*d[abs(g[:, 1])])**2
    def __call__(s, X, Y):
        n = s.n; x, y = np.mod(X, s.L)*n/s.L, np.mod(Y, s.L)*n/s.L; B = np.zeros((n, n)); spread(x, y, n, B); F = np.fft.fft2(B); e = (s.w*abs(F)**2).sum(); G = 2*np.fft.ifft2(s.w*F).real*n*n; gx, gy = np.empty(len(x)), np.empty(len(x)); back(x, y, G, gx, gy); return e/len(x), np.stack([gx, gy])*n/s.L/len(x)


def make(x, L, KW, gap, core, edge=.4, w=200., it=2000, log=print):
    """x complex places inside the strip 0 < Re x < L - gap"""
    Q = window(L, KW); Q = Q[abs(Q[:, 1]) > 1e-9]; N = len(x); H = L-gap; t0 = time.time(); eg = Sum(L, Q)
    def f(v):
        X, Y = v[:N], v[N:]; e, g = eg(X, Y); p = np.stack([X % L, Y % L], 1); p[p >= L] = 0; pr = cKDTree(p, boxsize=L).query_pairs(core, output_type="ndarray"); i, j = pr[:, 0], pr[:, 1]; dx, dy = X[i]-X[j], Y[i]-Y[j]; dx -= L*np.round(dx/L); dy -= L*np.round(dy/L); d = np.sqrt(dx*dx+dy*dy)+1e-12; u = 1-d/core; e += w*(u*u).sum(); h = -2*w*u/core/d; g = g.copy()
        for a, b in ((0, dx), (1, dy)): g[a] += np.bincount(i, h*b, N)-np.bincount(j, h*b, N)
        lo, hi = np.maximum(edge-X, 0), np.maximum(X-(H-edge), 0); e += w*(lo**2+hi**2).sum(); g[0] += 2*w*(hi-lo); return e, g.ravel()
    v = np.concatenate([x.real, x.imag])
    for s in range(6):
        r = minimize(f, v, jac=True, method="L-BFGS-B", options=dict(maxiter=it, maxfun=it, maxcor=30, ftol=1e-30, gtol=1e-12)); v = r.x; log("  energy per point %.1e after %d evaluations, %.0f s" % (r.fun/N, r.nfev, time.time()-t0), flush=True)
        if r.fun/N < 4e-7 or r.nfev < it: break
    return v[:N]+1j*v[N:], r.fun/N, len(Q)


if __name__ == "__main__":
    a = sys.argv; y = places(a[2]); KW, gap, core = float(a[3]), float(a[4]), float(a[5]); ed = float(a[6]) if len(a) > 6 else .4; L = len(y)**.5; x = np.mod(y[:, 0]*L, L)+1j*np.mod(y[:, 1]*L, L); x = x[x.real < L-gap]; N = len(x); print("%s: %d points in a strip %.2f x %.2f, KW %.2f" % (a[2], N, L-gap, L, KW), flush=True)
    z, e, n = make(x, L, KW, gap, core, ed); mv = z-x; print("  %d pairs, %.3f conditions per coordinate, moved rms %.3f" % (n, n/N, (abs(mv)**2).mean()**.5)); np.savez(a[1], x=np.stack([z.real, z.imag], 1)/L, L=L, gap=gap, KW=KW, energy=e)
