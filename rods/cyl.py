"""Exact multiple scattering of a 2D wave by a finite set of circular rods in air (cylindrical waves, T-matrix of every rod, GMRES on the full interaction).
te: H along the rods, E in the plane; tm: E along the rods; rigid: sound past rigid rods. Rod radii and (complex) permittivities may differ from rod to rod.
Field = incident + sum_j sum_n b_jn H_n(k0 rho_j) exp(i n th_j);  far amplitude f(th) = sum_j exp(-i k'.r_j) sum_n (-i)^n b_jn exp(i n th).
Beams: H(0,y) = int dq/2pi A(q) exp(i q (y - y0)), A = exp(-q^2 w^2/4), travelling along +x. Lengths rho^(-1/2), k0 = vacuum wave number."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np, torch
from scipy.special import jv, jvp, hankel1, h1vp
torch.set_num_threads(2)
C64, C128 = torch.complex64, torch.complex128


def tco(k0, a, eps, M, pol):
    """b_n / a_n of one rod, orders -M..M; arrays (N, 2M+1)"""
    if pol == "rigid": u, inv = np.unique(np.asarray(a, float), return_inverse=True); n = np.arange(-M, M+1); x = (k0*u)[:, None]; return (-jvp(n, x)/h1vp(n, x)).astype(complex)[inv.ravel()]          # sound past rigid rods (Neumann)
    a, eps = np.broadcast_arrays(np.asarray(a, float), np.asarray(eps, complex)); u, inv = np.unique(np.stack([a, eps.real, eps.imag], 1), axis=0, return_inverse=True); n = np.arange(-M, M+1); x = (k0*u[:, 0])[:, None]; m = np.sqrt(u[:, 1]+1j*u[:, 2])[:, None]; f = 1/m if pol == "te" else m
    s = -(jvp(n, x)*jv(n, m*x)-f*jv(n, x)*jvp(n, m*x))/(h1vp(n, x)*jv(n, m*x)-f*hankel1(n, x)*jvp(n, m*x)); return s[inv.ravel()]


class Rods:
    def __init__(s, x, k0, a, eps, M=3, pol="te", dev="cuda", dt=C64):
        s.x = np.asarray(x, float); s.N, s.k0, s.M, s.dev, s.dt = len(x), k0, M, dev, dt; N = s.N; s.s = torch.as_tensor(tco(k0, np.broadcast_to(a, (N,)), np.broadcast_to(eps, (N,)), M, pol), device=dev, dtype=dt)
        X = torch.as_tensor(s.x, device=dev); s.B = torch.empty((4*M+1, N, N), dtype=dt, device=dev); ch = max(1, int(1.5e6/N))
        for i in range(0, N, ch):                                     # rows = receiving rod j, columns = source l; R = r_j - r_l; block 2M+m holds H_m(k R) exp(i m phi)
            d = X[i:i+ch, None]-X[None]; r = torch.sqrt((d**2).sum(-1)); own = r == 0; r = torch.where(own, 1.0, r); z = k0*r; h = [torch.complex(torch.special.bessel_j0(z), torch.special.bessel_y0(z)), torch.complex(torch.special.bessel_j1(z), torch.special.bessel_y1(z))]
            for l in range(1, 2*M): h.append(2*l/z*h[l]-h[l-1])
            e = torch.complex(d[..., 0], d[..., 1])/r; p = torch.ones_like(e)
            for l in range(2*M+1):
                if l: p = p*e
                q = torch.where(own, 0j, h[l]); s.B[2*M+l, i:i+ch] = (q*p).to(dt); s.B[2*M-l, i:i+ch] = ((-1)**l*q*p.conj()).to(dt)

    def full(s): return s

    def G(s, b):
        """b (N, 2M+1, R): sum over l of b_lm H_(m-n)(k R) exp(i (m-n) phi)"""
        M = s.M; n = 2*M+1; o = torch.zeros_like(b)
        for l in range(-2*M, 2*M+1): lo, hi = max(0, l), min(n, n+l); Y = s.B[2*M+l]@b[:, lo:hi].reshape(s.N, -1); o[:, lo-l:hi-l] += Y.view(s.N, hi-lo, -1)
        return o

    def solve(s, inc, tol=1e-5, mm=1500, direct=False):
        """inc (N, 2M+1, R) regular-wave coefficients; b = s (inc + G b), all right-hand sides together: GMRES without restart, or LU of the full matrix with one refinement"""
        inc = torch.as_tensor(inc, device=s.dev, dtype=s.dt); S = s.s[:, :, None]; b0 = S*inc; R = b0.shape[-1]; sh = b0.shape; n = 2*s.M+1; f = lambda b: b-S*s.G(b)
        if direct:
            A = torch.zeros((s.N, n, s.N, n), dtype=s.dt, device=s.dev)
            for p in range(n):
                for q in range(n): A[:, p, :, q] = -s.s[:, p, None]*s.B[2*s.M+q-p]
            A = A.view(s.N*n, s.N*n); A.diagonal().add_(1); LU = torch.linalg.lu_factor(A); del A; x = torch.linalg.lu_solve(*LU, b0.reshape(-1, R)).view(sh)
            for _ in range(2): x = x+torch.linalg.lu_solve(*LU, (b0-f(x)).reshape(-1, R)).view(sh)
            s.it, s.res = 0, float(((b0-f(x)).reshape(-1, R).norm(dim=0)/b0.reshape(-1, R).norm(dim=0)).max()); return x
        v = b0.reshape(-1, R); nb = v.norm(dim=0); Q = [v/nb]; H = np.zeros((R, mm+1, mm), complex); c = np.zeros((R, mm)); d = np.zeros((R, mm), complex); g = np.zeros((R, mm+1), complex); g[:, 0] = 1
        for j in range(mm):
            w = f(Q[j].view(sh)).reshape(-1, R); K = torch.stack(Q) if j % 50 == 0 else torch.cat((K, Q[-1][None])); h = np.zeros((R, j+2), complex)
            for _ in range(2): p = torch.einsum("kir,ir->kr", K.conj(), w); w = w-torch.einsum("kir,kr->ir", K, p); h[:, :j+1] += p.T.cpu().numpy()
            nw = w.norm(dim=0); h[:, j+1] = nw.cpu().numpy(); Q.append(w/nw)
            for i in range(j): h[:, i], h[:, i+1] = c[:, i]*h[:, i]+d[:, i]*h[:, i+1], -d[:, i].conj()*h[:, i]+c[:, i]*h[:, i+1]       # Givens rotations
            t = np.sqrt(abs(h[:, j])**2+abs(h[:, j+1])**2); u = np.where(abs(h[:, j]) > 0, h[:, j]/np.where(abs(h[:, j]) > 0, abs(h[:, j]), 1), 1); c[:, j] = abs(h[:, j])/t; d[:, j] = u*h[:, j+1].conj()/t; h[:, j] = u*t; h[:, j+1] = 0; g[:, j+1] = -d[:, j].conj()*g[:, j]; g[:, j] = c[:, j]*g[:, j]; H[:, :j+1, j] = h[:, :j+1]
            if abs(g[:, j+1]).max() < tol: break
        y = np.stack([np.linalg.solve(H[r, :j+1, :j+1], g[r, :j+1]) for r in range(R)]); y = torch.as_tensor(y, device=s.dev, dtype=s.dt); x = (torch.einsum("kir,rk->ir", torch.stack(Q[:j+1]), y)*nb).view(sh); s.it, s.res = j+1, float(((b0-f(x)).reshape(-1, R).norm(dim=0)/nb).max()); return x

    def plane(s, th):
        """regular-wave coefficients of unit plane waves with directions th: i^n exp(-i n th) exp(i k.r_j)"""
        n = np.arange(-s.M, s.M+1); th = np.atleast_1d(th); return np.exp(1j*s.k0*(s.x@np.stack([np.cos(th), np.sin(th)])))[:, None]*((1j**n)[:, None]*np.exp(-1j*n[:, None]*th))[None]

    def beam(s, w, y0, nq=161):
        """Gaussian beams along +x with waists w at x = 0 and centres y0"""
        q = np.linspace(-1, 1, nq)*min(5.5/w, 0.95*s.k0); th = np.arcsin(q/s.k0); A = np.exp(-q**2*w*w/4)*(q[1]-q[0])/2/np.pi; s.bq, s.bA, s.bth, s.y0 = q, A, th, np.atleast_1d(y0); P = s.plane(th); return np.einsum("jnq,qb->jnb", P, A[:, None]*np.exp(-1j*q[:, None]*s.y0))

    def far(s, b, th):
        """f(th) for every right-hand side: (len(th), R)"""
        n = np.arange(-s.M, s.M+1); b = b.cpu().numpy() if torch.is_tensor(b) else b; o = np.zeros((len(th), b.shape[-1]), complex); u = np.stack([np.cos(th), np.sin(th)])
        for i in range(0, len(th), 64): j = slice(i, i+64); o[j] = np.einsum("jt,jnr,nt->tr", np.exp(-1j*s.k0*(s.x@u[:, j])), b, ((-1j)**n)[:, None]*np.exp(1j*n[:, None]*th[j]), optimize=True)
        return o

    def beam_out(s, b, nth=720):
        """received amplitude of the same beam behind the sample, forward and backward power, scattered power per angle; all relative to the incident power"""
        q, A, th = s.bq, s.bA, s.bth; dq = q[1]-q[0]; kx = np.sqrt(s.k0**2-q*q); a = (A/dq*2*np.pi)[:, None]*np.exp(-1j*q[:, None]*s.y0); f = s.far(b, th); P0 = (kx[:, None]*abs(a)**2).sum(0); t = (kx[:, None]*a.conj()*(a+2/kx[:, None]*f)).sum(0)/P0
        g = 2*np.pi*(np.arange(nth)+0.5)/nth-np.pi; F = s.far(b, g); W = 2/np.pi*abs(F)**2/(P0*dq/2/np.pi); d = 2*np.pi/nth; fwd = abs(g) < np.pi/2; Rb = W[~fwd].sum(0)*d; e = W.sum(0)*d+2*(((2/np.pi)*np.pi/2)*(a.conj()*2*f).real).sum(0)*dq/2/np.pi/(P0*dq/2/np.pi)/1.0
        return t, 1+e-Rb, Rb, g, W
