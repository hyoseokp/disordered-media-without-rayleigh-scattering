"""Static response of identical dielectric spheres in a periodic cube (density 1): multipoles up to l = lmax, all orders in the contrast, with exact derivatives with respect to the positions.
G = periodic Green function of -Laplace. H_LM(r) = Y_LM(d) G(r), Y_LM = harmonic polynomials that are orthonormal for <p,q> = p(d)q. A potential near a point is sum_lm Y_lm(s) [Y_lm(d) phi]; a multipole b makes the potential b Y_lm(d) G."""
import os, numpy as np, torch
from math import factorial, pi, sqrt
from scipy.special import spherical_jn
F64 = torch.float64

def mono(L): return [(i, j, L-i-j) for i in range(L, -1, -1) for j in range(L-i, -1, -1)]
fact = lambda e: factorial(e[0])*factorial(e[1])*factorial(e[2])
_Y, _C = {}, {}
def harm(L):
    """rows = harmonic polynomials of degree L (coefficients of the monomials)"""
    if L not in _Y:
        e = mono(L); w = np.array([1/sqrt(fact(v)) for v in e])
        if L < 2: _Y[L] = np.eye(len(e))
        else:
            k = {v: i for i, v in enumerate(mono(L-2))}; A = np.zeros((len(k), len(e)))
            for c, v in enumerate(e):
                for a in range(3):
                    if v[a] > 1: u = list(v); u[a] -= 2; A[k[tuple(u)], c] += v[a]*(v[a]-1)*w[c]
            _Y[L] = np.linalg.svd(A)[2][len(k):]*w
    return _Y[L]
def prod(l1, l2):
    """<Y_{L,M}, Y_{l1,m1} Y_{l2,m2}> with L = l1+l2: harmonic part of a product, array (2 l1+1, 2 l2+1, 2 L+1)"""
    if (l1, l2) not in _C:
        L = l1+l2; k = {v: i for i, v in enumerate(mono(L))}; Y = harm(L)*np.array([fact(v) for v in mono(L)]); T = np.zeros((len(mono(l1)), len(mono(l2)), 2*L+1))
        for i, a in enumerate(mono(l1)):
            for j, b in enumerate(mono(l2)): T[i, j] = Y[:, k[tuple(p+q for p, q in zip(a, b))]]
        _C[l1, l2] = np.einsum('ai,bj,ijm->abm', harm(l1), harm(l2), T); _C[l1, l2][np.abs(_C[l1, l2]) < 1e-14] = 0
    return _C[l1, l2]
def poly(L, v, p=None):
    """Y_LM(v) for v = (3, ...); p = powers of v if they are known"""
    if p is None:
        p = [torch.ones_like(v)]
        for i in range(L): p.append(p[-1]*v)
    return torch.tensordot(torch.as_tensor(harm(L), device=v.device), torch.stack([p[i][0]*p[j][1]*p[k][2] for i, j, k in mono(L)]), dims=1)

class Geo:
    """tables of H_LM(r_i - r_j) by Ewald sums (in real space the images closer than L, at most 8; all wave vectors up to the cut; the error is about exp(-c^2))"""
    def __init__(s, N, dev, c=4.8):
        s.N, s.L, s.dev = N, N**(1/3), dev; s.al = c/s.L; m = int(np.ceil(2*s.al*c*s.L/2/pi)); s.m = m; g = torch.arange(-m, m+1, device=dev); q = torch.stack(torch.meshgrid(g, g, g[m:], indexing='ij')).reshape(3, -1)
        k = ((q**2).sum(0) <= m*m) & ((q[2] > 0) | ((q[2] == 0) & ((q[1] > 0) | ((q[1] == 0) & (q[0] > 0))))); s.iq = q[:, k]; s.q = s.iq.to(F64)*(2*pi/s.L); q2 = (s.q**2).sum(0); s.w = 2/N*torch.exp(-q2/4/s.al**2)/q2; s.sh = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    def tab(s, x, Ls):
        """x scaled to the unit cube; returns {L: (2L+1, N, N)}"""
        N, al, Ls = s.N, s.al, list(Ls); a = 2*pi*(x@s.iq.to(F64)); C, S = torch.cos(a), torch.sin(a); H = {}
        for L in Ls:
            w = s.w*poly(L, s.q)*(-1)**((L+1)//2); H[L] = torch.empty((2*L+1, N, N), dtype=F64, device=s.dev)
            for M in range(2*L+1):
                if L % 2: A = (S*w[M])@C.T; H[L][M] = A-A.T
                else: H[L][M] = (C*w[M])@C.T+(S*w[M])@S.T
        nr = max(1, int(4e6//N))
        for a in range(0, N, nr):
            d0 = x[a:a+nr, None]-x[None]; d0 = (d0-torch.round(d0)).permute(2, 0, 1); i = torch.arange(d0.shape[1], device=s.dev)
            sg = torch.sign(d0)
            for h in s.sh:
                d = (d0-sg*torch.tensor(h, device=s.dev, dtype=F64)[:, None, None])*s.L; r2 = (d**2).sum(0); r2[i, a+i] = 1.; r = torch.sqrt(r2); e = torch.exp(-al**2*r2)/al/sqrt(pi); B = torch.erfc(al*r)/r; p = [torch.ones_like(d)]
                for L in range(1, max(Ls)+1):
                    B = ((2*L-1)*B+(2*al**2)**L*e)/r2; p.append(p[-1]*d)
                    if L in H:
                        f = B*((-1)**L/4/pi); f[i, a+i] = 0; H[L][:, a:a+nr] += poly(L, d, p)*f
        return H

def half_ball(m):
    """integer vectors with 0 < n^2 <= m, one of each pair"""
    k = int(np.sqrt(m))+1; g = np.arange(-k, k+1); n = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3); n2 = (n**2).sum(1); n = n[(n2 > 0) & (n2 <= m)]; f = np.where(n[:, 0] != 0, n[:, 0], np.where(n[:, 1] != 0, n[:, 1], n[:, 2])); return n[f > 0]

class Window:
    def __init__(s, N, m, dev):
        s.N, s.L, s.dev, s.m = N, N**(1/3), dev, m; s.n = half_ball(m); s.M = len(s.n); s.nt = torch.as_tensor(s.n, device=dev, dtype=F64); s.q = s.nt*(2*pi/s.L)
    def ph(s, x):
        a = -2*pi*(x@s.nt.T); return torch.complex(torch.cos(a), torch.sin(a))                                   # exp(-iQ r_i), (N, M)

class Density(Window):
    """2 conditions per pair: r = rho(Q)/sqrt(N M), sum r^2 = mean S(Q) in the window"""
    n_c = 2
    def res(s, x): p = s.ph(x); z = p.sum(0)/sqrt(s.N*s.M); return torch.cat([z.real, z.imag]), p
    def jac(s, p): J = -1j*(p.T[:, :, None]*s.q[:, None, :]).reshape(s.M, -1)/sqrt(s.N*s.M); return torch.cat([J.real, J.imag])

class Rule(Window):
    """12 conditions per pair: density (weight wr) and the five components of the traceless dipole field of the neighbours. sum r^2 = mean over the window of S_tau(Q) + wr S(Q), S_tau = sum_ab |sum_i tau_i,ab exp(-iQ r_i)|^2 / N"""
    n_c = 12
    def __init__(s, N, m, dev, wr): super().__init__(N, m, dev); s.g = Geo(N, dev); s.wr = wr; s.A = torch.as_tensor(prod(2, 1), device=dev)
    def res(s, x):
        t = s.g.tab(x, [2])[2].sum(2)*sqrt(2); p = s.ph(x); c = 1/sqrt(s.N*s.M); z = torch.cat([sqrt(s.wr)*p.sum(0)[None], t.to(p.dtype)@p])*c; s.S = float((z[0].abs()**2).sum())/s.wr; s.St = float((z[1:].abs()**2).sum()); return torch.cat([z.real, z.imag]).ravel(), (x, t, p)
    def jac(s, st):
        x, t, p = st; H3 = s.g.tab(x, [3])[3]; c = 1/sqrt(s.N*s.M); Pr, Pi = p.real, p.imag; J = torch.empty((2, 6, s.M, s.N, 3), dtype=F64, device=s.dev); ex = -1j*p.T[:, :, None]*s.q[:, None, :]*c; J[0, 0], J[1, 0] = ex.real*sqrt(s.wr), ex.imag*sqrt(s.wr); K = [torch.complex(h@Pr, h@Pi) for h in H3]; e = [h.sum(1)[:, None] for h in H3]
        V = [(k+f*p)*(c*sqrt(2)) for k, f in zip(K, e)]
        for a in range(5):
            for d in range(3): y = sum(float(s.A[a, d, k])*V[k] for k in range(7) if s.A[a, d, k] != 0).T+ex[:, :, d]*t[a]; J[0, 1+a, :, :, d], J[1, 1+a, :, :, d] = y.real, y.imag
        return J.reshape(12*s.M, -1)

class Sphere(Window):
    """18 conditions per pair: polarisation P_ab(Q) of the medium in a unit uniform mean field, spheres of radius a, permittivity ratio r. sum r^2 = F, mean over the window of V <|(D - es E)(Q)|^2>/es^2
    cols: directions b of the mean field that count, 6 conditions each (F stays the average over three directions in s.F and value, the sum in r covers cols only).
    wa: factor on the antisymmetric part of P_ab(Q), a and b in cols, in r and J. wr > 0: two more conditions, wr S(Q)."""
    def __init__(s, N, m, dev, fill, r, lmax, es=None, wr=0., cols=(0, 1, 2), wa=1.):
        super().__init__(N, m, dev); s.g = Geo(N, dev); s.a = (3*fill/4/pi)**(1/3); s.r, s.lm, s.nb = r, lmax, (lmax+1)**2-1; s.off = [l*l-1 for l in range(lmax+3)]; s.wr = wr; s.cols = list(cols); o = torch.zeros(3, device=dev, dtype=F64); o[s.cols] = 1; s.wa = (wa-1)/2*o[:, None]*o; s.n_c = 6*len(s.cols)+(2 if wr else 0); s.fill = fill
        s.be = [None]+[4*pi*(r-1)*l*s.a**(2*l+1)/np.prod(np.arange(1, 2*l, 2, dtype=float))/(l*r+l+1) for l in range(1, lmax+1)]; b = (r-1)/(r+2); s.es = es or (1+2*fill*b)/(1-fill*b); s.C = {(l, k): torch.as_tensor(prod(l, k), device=dev) for l in range(1, lmax+2) for k in range(1, lmax+1)}; s.set_w()
    def weights(s, q):
        """w[l m, a](Q): P_a(Q) = -(1/V) sum_i exp(-iQ r_i) sum_lm w g_i,lm"""
        qa = np.linalg.norm(q, axis=1)*s.a; w = np.zeros((s.nb, 3, len(q)), complex); Q = torch.as_tensor(q.T)
        for l in range(1, s.lm+1):
            f = np.prod(np.arange(1, 2*l+2, 2, dtype=float))*spherical_jn(l, qa)/np.maximum(qa, 1e-12)**l if l else 1; f = np.where(qa > 1e-6, f, 1.); G = poly(l-1, Q).numpy()                       # d_a Y_lm = sum_k <Y_lm, x_a Y_{l-1,k}> Y_{l-1,k}
            w[s.off[l]:s.off[l+1]] = (-1j)**(l-1)*np.einsum('kam,kq->maq', prod(l-1, 1), G)*f/l
        return w
    def set_w(s):
        s.w = torch.as_tensor(s.weights(s.q.cpu().numpy()), device=s.dev); u = s.q/torch.linalg.norm(s.q, dim=1, keepdim=True); s.W = (torch.eye(3, device=s.dev, dtype=F64)+(s.es-1)*u[:, :, None]*u[:, None, :])*sqrt(1/(3*s.N*s.es**2*s.M))
    def block(s, H, l, m, sgn=True):
        """row block (l m) against all multipoles: N x nb N, factor (-1)^l' for the source"""
        o = []
        for k in range(1, s.lm+1):
            for n in range(2*k+1):
                c = s.C[l, k][m, n]; B = 0.
                for M in torch.nonzero(c).ravel().tolist(): B = B+float(c[M])*(-1)**k*H[l+k][M]
                if not torch.is_tensor(B): B = torch.zeros((s.N, s.N), dtype=F64, device=s.dev)
                if l == k == 1 and m == n: B = B-1/3/s.N
                o.append(B)
        return torch.cat(o, 1)
    def fact(s, H):
        A = torch.empty((s.nb*s.N, s.nb*s.N), dtype=F64, device=s.dev)
        for l in range(1, s.lm+1):
            for m in range(2*l+1): i = (s.off[l]+m)*s.N; A[i:i+s.N] = s.block(H, l, m); A[i:i+s.N, i:i+s.N].diagonal().add_(1/s.be[l])
        s.sg = 1. if s.r > 1 else -1.; s.keep = A if getattr(s, 'debug', 0) else None; K, bad = torch.linalg.cholesky_ex(s.sg*A); return None if int(bad) else K                                    # fails when spheres overlap
    def res(s, x):
        H = s.g.tab(x, range(2, 2*s.lm+1)); K = s.fact(H); N = s.N
        if K is None: return torch.full((s.n_c*s.M,), float('inf'), dtype=F64, device=s.dev), None
        b = torch.zeros((s.nb*N, 3), dtype=F64, device=s.dev)
        for a in range(3): b[a*N:(a+1)*N, a] = -1.*s.sg
        g = torch.cholesky_solve(b, K).view(s.nb, N, 3); p = s.ph(x); s.eps = (torch.eye(3, dtype=F64, device=s.dev)-g[:3].sum(1)/N).cpu().numpy(); e = torch.einsum('mnb,nq->mbq', g.to(p.dtype), p); P = -torch.einsum('maq,mbq->qab', s.w, e); s.P = P; W = s.W.to(p.dtype); s.F = float(((W@P).abs()**2).sum()); z = (W@(P+s.wa*(P-P.transpose(1, 2))))[..., s.cols].permute(1, 2, 0); r = torch.cat([z.real, z.imag]).ravel()
        if s.wr: y = p.sum(0)*sqrt(s.wr/N/s.M); s.S = float((y.abs()**2).sum())/s.wr; r = torch.cat([r, y.real, y.imag])
        return r, (H, K, g, p, x)
    def jac(s, st):
        H, K, g, p, x = st; N, M, nb = s.N, s.M, s.nb; H.update(s.g.tab(x, [2*s.lm+1])); w = (s.w[:, None]*p[None, :, None, :]).reshape(nb*N, 3*M); la = torch.cholesky_solve(torch.cat([w.real, w.imag], 1), K).view(nb, N, 6*M); del w                         # columns: re/im, a, Q
        ks = [(k, m) for k in range(2, s.lm+2) for m in range(2*k+1)]; G = g.reshape(nb*N, 3); Fg = torch.empty((len(ks), N, 3), dtype=F64, device=s.dev); Fl = torch.empty((len(ks), N, 6*M), dtype=F64, device=s.dev)
        for i, (k, m) in enumerate(ks): B = s.block(H, k, m); Fg[i] = B@G; Fl[i] = B@la.view(nb*N, -1)
        Ug = torch.zeros((nb, N, 3, 3), dtype=F64, device=s.dev); Gk = torch.zeros((len(ks), N, 3, 3), dtype=F64, device=s.dev)                                                   # [.., n, b, c]
        for l in range(1, s.lm+1):
            A = torch.as_tensor(prod(l, 1), device=s.dev); o, q = s.off[l], s.off[l+1]-3; Ug[o:o+2*l+1] = torch.einsum('mck,knb->mnbc', A, Fg[q:q+2*l+3]); Gk[q:q+2*l+3] += torch.einsum('mck,mnb->knbc', A, g[o:o+2*l+1])
        J = torch.bmm(la.permute(1, 2, 0), Ug.permute(1, 0, 2, 3).reshape(N, nb, 9)); J += torch.bmm(Fl.permute(1, 2, 0), Gk.permute(1, 0, 2, 3).reshape(N, len(ks), 9)); del la, Fl; J = J.view(N, 2, 3, M, 3, 3)          # n, re/im, a, Q, b, c
        e = torch.einsum('maq,mnb,nq->naqb', s.w, g.to(p.dtype), p); e = 1j*e[..., None]*s.q[None, None, :, None, :]; J[:, 0] += e.real; J[:, 1] += e.imag; del e
        J = J+s.wa[:, None, :, None]*(J-J.transpose(2, 4))
        J = torch.einsum('qad,nidqbc->iabqnc', s.W, J[:, :, :, :, s.cols]).reshape(6*len(s.cols)*M, 3*N)
        if s.wr: y = -1j*(p.T[:, :, None]*s.q[:, None, :]).reshape(M, -1)*sqrt(s.wr/N/M); J = torch.cat([J, y.real, y.imag])
        return J
    def value(s, x, qs=None):
        """F with the true effective permittivity, mean over the window"""
        s.res(x); e = float(np.trace(s.eps)/3); es = s.es; s.es = e; s.set_w(); F = float(((s.W.to(s.P.dtype)@s.P).abs()**2).sum()); s.es = es; s.set_w(); return F, e

class Join:
    """conditions of several problems for the same window"""
    def __init__(s, *P): s.P = P; s.N, s.L, s.M, s.dev, s.n_c = P[0].N, P[0].L, P[0].M, P[0].dev, sum(p.n_c for p in P)
    def res(s, x): v = [p.res(x) for p in s.P]; return torch.cat([a for a, _ in v]), [b for _, b in v]
    def jac(s, st): return torch.cat([p.jac(b) for p, b in zip(s.P, st)])
