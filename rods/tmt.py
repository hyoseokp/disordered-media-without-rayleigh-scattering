"""Scattering matrices of single rods with any smooth contour: field in the plane (te, H along the rods) or impermeable rods (rigid: metal with H along the rods, or sound past rigid rods). Boundary integral equations (Mueller) with the quadrature of Kress for the logarithmic kernels, torch.
Outside: sum a_n J_n(k0 rho) exp(i n th) + b_n H_n(k0 rho) exp(i n th), b = T a.     python tmt.py FILES    test: circles against the series, energy, reciprocity, number of points"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "2")
import numpy as np, torch
from scipy.special import jv, hankel1
pi = np.pi; C = torch.complex128


def diff(f):
    """derivative with respect to the angle (periodic, last axis)"""
    n = f.shape[-1]; k = np.fft.fftfreq(n, 1/n); k[n//2] = 0; g = np.fft.ifft(1j*k*np.fft.fft(f)); return g.real if np.isrealobj(f) else g


def contour(r, sub=1):
    t = 2*pi*np.arange(r.shape[1])/r.shape[1]; w = r*np.exp(1j*t); return w[:, ::sub], (diff(w)*2*pi/r.shape[1])[:, ::sub]*sub


def jall(z, L, top=44):
    """J_l(z), l = -L..L (last axis), downward recurrence, |z| < 12"""
    a = torch.zeros_like(z); b = torch.full_like(z, 1e-280); o = [None]*(L+1); s = torch.zeros_like(z)
    for l in range(top, 0, -1):          # b = J_l, a = J_(l+1) up to a factor
        if l <= L: o[l] = b
        if l % 2 == 0: s = s+2*b
        a, b = b, 2*l/z*b-a
    o[0] = b; s = s+b; J = [v/s for v in o]; return torch.stack([(-1)**l*J[l] for l in range(L, 0, -1)]+J, -1)


def hall(x, L):
    """H_l(x), l = -L..L, real x"""
    J = jall(x, L)[..., L:]; Y = [torch.special.bessel_y0(x), torch.special.bessel_y1(x)]
    for l in range(1, L): Y.append(2*l/x*Y[l]-Y[l-1])
    H = torch.complex(J, torch.stack(Y, -1)); return torch.cat([H[..., 1:].flip(-1)*torch.tensor([(-1.)**l for l in range(L, 0, -1)], device=x.device), H], -1)


def h01(z, top=44):
    """J0, J1, H0, H1 of a (complex) argument, |z| < 12: downward recurrence and Neumann series"""
    a = torch.zeros_like(z); b = torch.full_like(z, 1e-280); s = torch.zeros_like(z); p = torch.zeros_like(z); q = torch.zeros_like(z); j1 = None
    for l in range(top, 0, -1):          # b = J_l up to a factor
        if l % 2 == 0: s = s+2*b; p = p+(-1)**(l//2)/(l//2)*b
        elif l > 1: k = (l-1)//2; q = q+(-1)**k*(2*k+1)/k/(k+1)*b
        if l == 1: j1 = b
        a, b = b, 2*l/z*b-a
    s = s+b; j0, j1, p, q = b/s, j1/s, p/s, q/s; g = 0.5772156649015329; l = torch.log(z/2)+g; return j0, j1, j0+1j*(2/pi*l*j0-4/pi*p), j1+1j*(-2/pi/z*j0+2/pi*(l-1)*j1-2/pi*q)


def solve(A, B): return torch.as_tensor(np.linalg.solve(A.numpy(), B.numpy())) if A.device.type == "cpu" else torch.linalg.solve(A, B)          # the CPU routine of torch fails here for complex batches


def tmat(r, k0, eps, M, pol="te", dev="cpu", batch=250):
    """r contours (N, nt), nt even, eps number or array (N,); returns (N, 2M+1, 2M+1) numpy, rows = outgoing order"""
    N, nt = r.shape; n = nt//2; t = 2*pi*np.arange(nt)/nt; w = r*np.exp(1j*t); d1 = diff(w); d2 = diff(d1); eps = np.broadcast_to(np.asarray(eps, complex), (N,)); te = lambda v: torch.as_tensor(np.array(v), device=dev); T = np.empty((N, 2*M+1, 2*M+1), complex); ii = torch.arange(nt, device=dev); m = np.arange(-M, M+1)
    dt = t[:, None]-t[None]; k = np.arange(1, n); R = te(-2*pi/n*(np.cos(k*dt[..., None])/k).sum(-1)-pi/n**2*np.cos(n*dt)); lg = 4*np.sin(dt/2)**2; np.fill_diagonal(lg, 1); lg = te(np.log(lg)); gam = 0.5772156649015329; I = torch.eye(nt, dtype=C, device=dev)
    for s in range(0, N, batch):
        i = slice(s, s+batch); W, D1, D2 = te(w[i]), te(d1[i]), te(d2[i]); sp = D1.abs(); nu = -1j*D1; nn = nu/sp; d = W[:, :, None]-W[:, None, :]; d[:, ii, ii] = 1; q = d.abs(); dy = (d*nu.conj()[:, None, :]).real; dx = (d*nn.conj()[:, :, None]).real*sp[:, None, :]; cv = (D2*nu.conj()).real/sp**2/4/pi; Q = lambda K1, K2: R*K1+pi/n*K2
        def ker(kk, hyper=True):
            """single layer, double layer, its adjoint, hypersingular part without -1/(2 pi r^2)"""
            z = kk*q; z = z.to(C) if z.is_complex() or torch.is_tensor(kk) else z; j0, j1, h0, h1 = h01(z.to(C)); lk = torch.log(kk[:, 0]*sp/2) if torch.is_tensor(kk) else torch.log(kk*sp/2); k_ = kk; o = []
            K1 = -j0/4/pi*sp[:, None]; K2 = .25j*h0*sp[:, None]-K1*lg; K1[:, ii, ii] = (-sp/4/pi).to(C); K2[:, ii, ii] = (.25j-gam/2/pi-lk/2/pi)*sp; o.append(Q(K1, K2))
            K1 = -k_/4/pi*j1/q*dy; K2 = .25j*k_*h1/q*dy-K1*lg; K1[:, ii, ii] = 0; K2[:, ii, ii] = cv.to(C); o.append(Q(K1, K2))
            if not hyper: return o
            K1 = k_/4/pi*j1/q*dx; K2 = -.25j*k_*h1/q*dx-K1*lg; K1[:, ii, ii] = 0; K2[:, ii, ii] = cv.to(C); o.append(Q(K1, K2))
            c = (nn[:, :, None]*nn.conj()[:, None, :]).real*sp[:, None]; e = dx*dy/sp[:, None]/q**2*sp[:, None]/sp[:, None]*1.0; A, A1 = -.25j*k_*h1/q+1/(2*pi*q**2), k_/4/pi*j1/q; B, B1 = -.25j*k_**2*(h0-h1/(k_*q))-1/(2*pi*q**2), k_**2/4/pi*(j0-j1/(k_*q)); K1 = -((B1-A1)*e+A1*c); K2 = -((B-A)*e+A*c)-K1*lg
            k2 = (kk[:, 0]**2 if torch.is_tensor(kk) else kk**2); K1[:, ii, ii] = -(k2/8/pi*sp).to(C) if torch.is_tensor(k2) else (-(k2/8/pi)*sp).to(C); K2[:, ii, ii] = -(-.125j*k2+k2/4/pi*(lk+gam-.5))*sp; o.append(Q(K1, K2)); return o
        x = k0*W.abs(); J = jall(x, M+1)*torch.exp(1j*te(np.arange(-M-1, M+2.))*torch.angle(W)[..., None]); u0 = J[..., 1:-1]; g0 = .5*k0*(J[..., :-2]*nn[..., None]-J[..., 2:]*nn.conj()[..., None])          # incident waves and normal derivatives
        if pol == "rigid": E = ker(k0, False); u = solve(.5*I-E[1], u0); g = torch.zeros_like(u)
        else:
            ep = te(eps[i])[:, None, None]; E, F = ker(k0), ker(k0*torch.sqrt(ep)); A = torch.cat([torch.cat([I-(E[1]-F[1]), E[0]-ep*F[0]], 2), torch.cat([-(E[3]-F[3]), .5*(1+ep)*I+E[2]-ep*F[2]], 2)], 1); y = solve(A, torch.cat([u0, g0], 1)); u, g = y[:, :nt], y[:, nt:]
        T[i] = (.25j*pi/n*((g0.conj()*sp[..., None]).transpose(1, 2)@u-(u0.conj()*sp[..., None]).transpose(1, 2)@g)).cpu().numpy()
    return T


def fine(r, nt):
    """contours on nt points (Fourier interpolation)"""
    n = r.shape[1]; f = np.fft.rfft(r)/n; f[:, -1] = 0; g = np.zeros((len(r), nt//2+1), complex); k = min(f.shape[1], g.shape[1]); g[:, :k] = f[:, :k]; return np.fft.irfft(g*nt, nt)


if __name__ == "__main__":
    import sys, time; from cyl import tco
    a = np.array([.334, .2, .03]); c = np.repeat(a[:, None], 96, 1); mx = lambda v: float(abs(v).max())
    for pol, eps in (("te", 10.), ("te", 24.*(1+1e-3j)), ("te", 1/12), ("rigid", 1.)):
        for k0 in (.5, 1.4): print("circles %s eps %s k0 %.1f: against the series %.1e" % (pol, eps, k0, mx(tmat(c, k0, eps, 5, pol)-np.stack([np.diag(v) for v in tco(k0, a, eps, 5, pol)]))))
    for f in sys.argv[1:]:
        r = np.load(f)["r"]; o = np.argsort(r.max(1)/r.min(1))[-24:]; r = r[o]; m = np.arange(-5, 6)
        for pol, eps in (("te", 10.), ("rigid", 1.)):
            for k0 in (.745, 1.34):
                ref = tmat(fine(r, 192), k0, eps, 5, pol)
                for nt in (64, 96, 128): t0 = time.time(); X = tmat(fine(r, nt), k0, eps, 5, pol); E = np.einsum("jmn,jmk->jnk", X.conj(), X)+(X+np.swapaxes(X.conj(), 1, 2))/2; S = ((-1.)**(m[:, None]+m[None]))*np.swapaxes(X[:, ::-1, ::-1], 1, 2); print("%s %s k0 %.2f points %d: energy %.1e reciprocity %.1e, against 192 points %.1e (largest entry %.2f), %.1f s" % (f, pol, k0, nt, mx(E), mx(S-X), mx(X-ref), mx(X), time.time()-t0), flush=True)
