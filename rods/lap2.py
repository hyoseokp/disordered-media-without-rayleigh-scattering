"""Periodic Laplace sums in two dimensions (square cell), one-level fast multipole scheme with FFT.
Kernel zeta(z) (Weierstrass, square lattice). Per(x, L, M).field(c): Taylor coefficients b_in, n <= M, about every place x_i of  sum_j int_Dj zeta(z - z') dm(z')  from the moments c_jm = int (z'-x_j)^m dm; the own free-space part 1/(z-z') is left out."""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ.setdefault(v, "2")
import numpy as np, numba as nb
from scipy.special import comb
G4 = 3.15121200215389753821768994222


def latsum(kmax, S):
    """sum over R != 0 outside the square |R| <= S of R^(-4k), k = 1..kmax (period 1)"""
    g = np.arange(-400, 401); R = (g[:, None]+1j*g[None]).ravel(); m = np.maximum(abs(R.real), abs(R.imag)); far = R[m > S]; near = R[(m > 0) & (m <= S)]; o = [G4-(near**-4.).sum().real]
    return np.array(o+[((far**-4.)**k).sum().real for k in range(2, kmax+1)])


@nb.njit(cache=True, parallel=True, fastmath=True)
def near(x, L, c, st, nbj, B, b):
    """direct sum over listed pairs: b_in += (-1)^n sum_m C(n+m,m) c_jm / d^(n+m+1), d = x_i - x_j nearest image"""
    N, M = c.shape
    for i in nb.prange(N):
        q = np.empty(2*M, np.complex128)
        for e in range(st[i], st[i+1]):
            j = nbj[e]; dx = x[i].real-x[j].real; dy = x[i].imag-x[j].imag; dx -= L*np.round(dx/L); dy -= L*np.round(dy/L); v = 1/(dx+1j*dy); q[0] = v
            for p in range(1, 2*M-1): q[p] = q[p-1]*v
            for n in range(M):
                t = 0j
                for m in range(M): t += B[n, m]*c[j, m]*q[n+m]
                b[i, n] += t if n % 2 == 0 else -t


class Per:
    def __init__(s, x, L, M, P=36, nc=None):
        N = len(x); s.L, s.M, s.P = L, M, P; s.nc = nc = nc or max(6, int(round((N/4)**.5))); s.h = h = L/nc; y = np.mod(x.real, L)+1j*np.mod(x.imag, L); ix = np.minimum((y.real/h).astype(int), nc-1); iy = np.minimum((y.imag/h).astype(int), nc-1); s.g = ix*nc+iy; d = (y-(ix+.5+1j*(iy+.5))*h)/h; s.x = y
        k = np.arange(P+1); pw = d[:, None]**k; bn = comb(k[:, None], np.arange(M+1)[None]); s.A = np.zeros((N, P+1, M+1), complex)
        for m in range(M+1): s.A[:, m:, m] = bn[m:, m]*pw[:, :P+1-m]
        s.B = comb(np.arange(M+1)[:, None]+np.arange(M+1)[None], np.arange(M+1)[None]); s.hm = h**-np.arange(M+1.)
        u = np.arange(nc); u = (u+nc//2) % nc-nc//2; D = (u[:, None]+1j*u[None])*h/L; S = 3; r = np.arange(-S, S+1); R = (r[:, None]+1j*r[None]).ravel(); nearc = (abs(u[:, None]) <= 2) & (abs(u[None]) <= 2); G = latsum(12, S); Z = np.zeros((2*P+1, nc, nc), complex)
        v = D[..., None]-R; own = R == 0; w = np.where(own & nearc[..., None], np.inf, v); w = 1/w; q = w.copy(); hh = h/L
        for p in range(2*P+1): Z[p] = (-1)**p*q.sum(-1)*hh**(p+1); q = q*w*1.0;
        for a, gk in enumerate(G):
            e = 4*(a+1)-1
            for p in range(0, e+1): Z[p] -= gk*comb(e, p)*D**(e-p)*hh**(p+1)
        s.dl = d*h; s.KD = np.fft.fft2(D*L); F = np.fft.fft2(Z); n = np.arange(P+1); s.T = np.moveaxis(F[n[:, None]+n[None]], (0, 1), (2, 3))*((-1.)**n[None]*comb(n[:, None]+n[None], n[None]))
        o = np.argsort(s.g, kind="stable"); cs = np.searchsorted(s.g[o], np.arange(nc*nc+1)); L_ = []; st = [0]
        for i in range(N):
            j = np.concatenate([o[cs[a*nc+b]:cs[a*nc+b+1]] for a in ((ix[i]+np.arange(-2, 3)) % nc) for b in ((iy[i]+np.arange(-2, 3)) % nc)]); j = j[j != i]; L_.append(j); st.append(st[-1]+len(j))
        s.nbj = np.concatenate(L_); s.st = np.array(st)

    def field(s, c):
        nc, P = s.nc, s.P; c = np.ascontiguousarray(c, complex); m = np.einsum("jkm,jm->jk", s.A, c*s.hm); M = np.zeros((nc*nc, P+1), complex); np.add.at(M, s.g, m); f = np.fft.fft2(M.reshape(nc, nc, P+1), axes=(0, 1)); l = np.fft.ifft2(np.einsum("abnk,abk->abn", s.T, f), axes=(0, 1)).reshape(nc*nc, P+1)
        b = np.einsum("ikn,ik->in", s.A, l[s.g])*s.hm/s.h; near(s.x, s.L, c, s.st, s.nbj, s.B, b); return b


    def back(s, c):
        """what the uniform neutralising background adds to b_i0:  -(pi/L^2) sum_j [c_j0 conj(d_ij) - conj(c_j1)], with the images used in field()"""
        nc = s.nc; q = c[:, 0].real; g = np.bincount(s.g, q, nc*nc).reshape(nc, nc); f = np.fft.ifft2(s.KD*np.fft.fft2(g)).ravel()[s.g]+s.dl*q.sum()-(q*s.dl).sum(); return -np.pi/s.L**2*(f.conj()-c[:, 1].sum().conj())


def direct(x, L, c, S=40):
    """slow check: explicit images |R| <= S and the tail sums"""
    N, M = c.shape; b = np.zeros((N, M), complex); r = np.arange(-S, S+1); R = (r[:, None]+1j*r[None]).ravel()*L; G = latsum(6, S)
    for i in range(N):
        for j in range(N):
            d = x[i]-x[j]; v = d-R; v = v[abs(v) > 1e-12]
            for p in range(2*M-1):
                z = (-1)**p*(v**(-p-1.)).sum()-sum(G[a]*comb(4*a+3, p)*(d/L)**(4*a+3-p) for a in range(6) if 4*a+3 >= p)/L**(p+1)
                for n in range(max(0, p-M+1), min(M, p+1)): m = p-n; b[i, n] += (-1)**m*comb(p, m)*z*c[j, m]
    return b


if __name__ == "__main__":
    import time
    g = np.random.default_rng(0); N, L, M = 40, 40**.5, 8; x = (g.random(N)+1j*g.random(N))*L; keep = [0]
    for i in range(1, N):
        d = x[i]-x[keep]; d -= L*(np.round(d.real/L)+1j*np.round(d.imag/L))
        if abs(d).min() > .5: keep.append(i)
    x = x[keep]; N = len(x); c = (g.normal(size=(N, M+1))+1j*g.normal(size=(N, M+1)))*.3**np.arange(M+1); a = Per(x, L, M).field(c); b = direct(x, L, c)
    print("N", N, "largest relative deviation from the direct lattice sum, order by order:", " ".join("%.0e" % (abs(a-b)[:, n].max()/abs(b[:, n]).max()) for n in range(M+1)))
    c[:, 0] = abs(c[:, 0]); p = Per(x, L, M); a = p.field(c)[:, 0]+p.back(c); d = x[:, None]-x; b = direct(x, L, c)[:, 0]-np.pi/L**2*((c[:, 0]*d.conj()).sum(1)-c[:, 1].sum().conj()); print("order 0 with the background: %.0e" % (abs(a-b).max()/abs(b).max()))
    N = 4000; L = N**.5; x = (g.random(N)+1j*g.random(N))*L; t = time.time(); p = Per(x, L, 16); t1 = time.time(); c = np.ones((N, 17), complex); p.field(c); t2 = time.time(); p.field(c); print("N 4000: set-up %.1f s, sum %.2f s" % (t1-t, time.time()-t2))
