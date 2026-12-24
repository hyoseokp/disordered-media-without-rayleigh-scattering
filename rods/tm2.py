"""All-order scattering of a coherent wave in a periodic 2D cell of disks (volume integral equation, FFT, BiCGStab).
TE: E in the plane; TM: E along the rods (scalar). Coherent component held fixed, effective permittivity self-consistent.
1/(k l) = (k^2/4) V <|e'.P(k')|^2> over the shell |q| = k(1 +- h), P = (eps/eps_e - 1) E for unit coherent field; k = wave number in the medium.
Disk edges: Gaussian of width w from exact Fourier coefficients; aniso: harmonic mean along the normal, arithmetic along the edge (2nd order towards sharp disks)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np, torch
from scipy.special import j1
torch.set_num_threads(2)
C = torch.complex128


def gv(n, L, dev):
    f = torch.fft.fftfreq(n, d=1.0/n, device=dev, dtype=torch.float64)*2*np.pi/L; return torch.stack(torch.meshgrid(f, f, indexing="ij"))


def rho(x, n, L, dev):
    """sum_j exp(-i G.x_j) on the grid; x in length units; weights = 1"""
    f = torch.fft.fftfreq(n, d=1.0/n, device=dev, dtype=torch.float64)*2*np.pi/L; x = torch.as_tensor(x, device=dev, dtype=torch.float64); e = torch.exp(-1j*x[:, :, None]*f); return e[:, 0].T@e[:, 1]


class Med2:
    """disks of permittivity r (may be complex) and radius a (number or array) in matrix 1"""
    def __init__(s, x, L, a, r, n, w, dev="cuda", aniso=True):
        G = gv(n, L, dev); q = torch.sqrt((G**2).sum(0)); qn = q.cpu().numpy(); a = np.broadcast_to(np.asarray(a, float), (len(x),)); c = 0
        for v in np.unique(a):
            f = np.where(qn > 0, 2*np.pi*v*j1(qn*v)/np.where(qn > 0, qn, 1), np.pi*v*v); c = c+rho(x[a == v], n, L, dev)*torch.as_tensor(f, device=dev)
        c = c*torch.exp(-(w*q)**2/4)/L**2
        if n % 2 == 0: c[n//2] = 0; c[:, n//2] = 0
        s.s = torch.fft.ifft2(c, norm="forward").real; s.L, s.n, s.dev, s.r = L, n, dev, r; s.et = 1+(r-1)*s.s; s.aniso = aniso
        if aniso:
            g = torch.stack([torch.fft.ifft2(1j*G[i]*c, norm="forward").real for i in (0, 1)]); m = torch.sqrt((g**2).sum(0)); s.nv = torch.where(m > 1e-9*m.max(), g/m.clamp_min(1e-300), 0.0); s.dn = 1/(1+(1/r-1)*s.s)-s.et

    def D(s, E, e0):
        P = (s.et/e0-1)*E
        if s.aniso: P = P+(s.dn/e0)*s.nv*(s.nv*E).sum(1, keepdim=True)
        return P


class Wave:
    def __init__(s, med, kv, k, eta=0.02, scalar=False, gap=0.0):
        """kv (B,2) incident wave vectors, k on-shell wave number (0 = static)"""
        s.m, s.k, s.scalar, s.dev, s.L = med, k, scalar, med.dev, med.L; s.kv = torch.as_tensor(np.asarray(kv, float), device=s.dev); q = gv(med.n, med.L, s.dev)[None]+s.kv[:, :, None, None]; s.q2 = (q**2).sum(1); s.qa = torch.sqrt(s.q2)
        s.qh = q/torch.where(s.qa > 0, s.qa, 1.0)[:, None]; g = (k*k/(s.q2-k*k*(1+1j*eta))) if k > 0 else torch.zeros_like(s.q2, dtype=C); g[:, 0, 0] = 0
        if gap: g = torch.where((s.qa-k).abs() < gap*k, 0.0, g.real).to(C)
        s.g = g

    def G(s, P):
        F = torch.fft.fft2(P)
        if s.scalar: return torch.fft.ifft2(s.g*F)
        lo = s.qh*(s.qh*F).sum(1, keepdim=True); lo[:, :, 0, 0] = 0; F = s.g[:, None]*(F-lo)-lo; F[:, :, 0, 0] = 0; return torch.fft.ifft2(F)

    def dm(s, E): return (s.m.et/s.e0-1)*E if s.scalar else s.m.D(E, s.e0)

    def solve(s, e0, ev, tol=1e-8, mmax=600):
        s.e0 = e0; B = len(s.kv); e = torch.ones((B, 1, 1), dtype=C, device=s.dev) if s.scalar else torch.as_tensor(np.asarray(ev, complex), device=s.dev).reshape(B, 2, 1, 1); A = lambda P: P-s.dm(s.G(P))
        n = s.m.n; b = s.dm(e.expand((B, n, n) if s.scalar else (B, 2, n, n))); ax = tuple(range(1, b.ndim)); sh = (-1,)+(1,)*(b.ndim-1); dot = lambda a, c: (a.conj()*c).sum(ax).view(sh); nb = torch.sqrt(dot(b, b).real)
        x = torch.zeros_like(b); r = b.clone(); r0 = b.clone(); p = b.clone(); rh = dot(r0, r); nm = 0
        while nm < mmax:
            v = A(p); al = rh/dot(r0, v); r = r-al*v; x = x+al*p; t = A(r); om = dot(t, r)/dot(t, t); x = x+om*r; r = r-om*t; nm += 2
            if float((torch.sqrt(dot(r, r).real)/nb).max()) < tol: break
            q = dot(r0, r); p = r+(q/rh)*(al/om)*(p-om*v); rh = q
        d = b-A(x); s.res = float((torch.sqrt(dot(d, d).real)/nb).max()); s.nm = nm; return torch.fft.fft2(x, norm="forward")

    def p0(s, P, ev): return P[:, 0, 0] if s.scalar else (P[:, :, 0, 0]*torch.as_tensor(np.asarray(ev, complex), device=s.dev).conj()).sum(1)

    def shell(s, P, h, nb=0):
        """per direction: sum of V |amplitude|^2 / q, sum of 1/q; optional list (angle, V|amplitude|^2)"""
        o, tab = [], []
        for b in range(len(s.kv)):
            m = (s.qa[b]-s.k).abs() < h*s.k; m[0, 0] = False; w = 1/s.qa[b][m]
            if s.scalar: I = P[b][m].abs()**2;
            else: h_ = s.qh[b][:, m]; p = P[b][:, m]; I = (h_[0]*p[1]-h_[1]*p[0]).abs()**2
            o.append([float((w*I).sum())*s.L**2, float(w.sum())])
            if nb: u = s.kv[b]/s.k; h_ = s.qh[b][:, m]; tab.append(np.stack([torch.atan2(u[0]*h_[1]-u[1]*h_[0], (u[:, None]*h_).sum(0)).cpu().numpy(), (I*s.L**2).cpu().numpy(), w.cpu().numpy()]))
        return np.array(o), tab


def static(med, e0, tol=1e-9):
    """apparent tensor (component, field)"""
    W = Wave(med, [[0., 0.], [0., 0.]], 0.0); P = W.solve(e0, [[1, 0], [0, 1]], tol)[:, :, 0, 0].cpu().numpy(); return e0*(np.eye(2)+P.T.real), W.nm


def ext(med, k, th, e0, eta=0.02, scalar=False, h=0.1, tol=1e-8, gap=0.0, its=3, nb=0):
    """1/(k l) numerators for directions th; e0 = first guess of the effective permittivity; returns (rows (sum, weight), eps_e, info)"""
    u = np.stack([np.cos(th), np.sin(th)], 1); ev = np.stack([-u[:, 1], u[:, 0]], 1); W = Wave(med, k*u, k, eta, scalar, gap)
    for _ in range(its): P = W.solve(e0, ev, 1e-4); e0 = e0*(1+float(W.p0(P, ev).real.mean()))
    P = W.solve(e0, ev, tol); o, tab = W.shell(P, h, nb); ee = (e0*(1+W.p0(P, ev))).cpu().numpy(); return o, ee, dict(it=W.nm, res=W.res, e0=e0), tab
