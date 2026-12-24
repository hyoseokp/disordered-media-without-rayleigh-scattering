"""Static response of rods with any smooth contour in a square periodic cell to two uniform fields (E in the plane), spectral accuracy: boundary integral equation for every rod, multipoles between the rods (lap2.py), GMRES.
F = A <|D(Q) - eps_e E(Q)|^2> / eps_e^2 per unit mean field, mean over both field directions and over 0 < |Q| < KW (the law of long waves is 1/(k l) = k^2 F/8).
python stat2.py FILE.npz r,r,.. [M] [KW] [rows]    media: the stored rods and circles of the same areas at the same places"""
import sys, time, json
from uni import *


class Stat:
    def __init__(s, x, r, L, M=16, per=None):
        """x places (complex), r contours (N, nt)"""
        s.x, s.L, s.M, s.N = x, L, M, len(x); s.nt = nt = r.shape[1]; s.per = per or Per(x, L, M); s.w, dw = contour(r); s.d1 = d1 = dw*nt/2/pi; s.sp = abs(d1); d2 = diff(d1); s.kap = (d1.conj()*d2).imag/s.sp**3; s.nu = -1j*d1/s.sp; s.a = np.sqrt((r**2).mean(1)); s.A = L*L; s.area = pi*s.a**2
        z = s.w[:, :, None]-s.w[:, None, :]; ii = np.arange(nt); z[:, ii, ii] = 1; K = (s.nu[:, :, None].conj()*z).real/abs(z)**2; K[:, ii, ii] = s.kap/2; s.K = K*s.sp[:, None, :]/nt; t = 2*pi*ii/nt; g = 4*np.sin((t[:, None]-t[None])/2)**2; g[ii, ii] = 1; G = np.log(abs(z))-.5*np.log(g); G[:, ii, ii] = np.log(s.sp); s.G = -G*s.sp[:, None, :]/nt
        s.pw = np.stack([(s.w/s.a[:, None])**n for n in range(M+2)], 1); s.nrm = s.a[:, None]**np.arange(M+1)

    def set(s, eps):
        """eps: permittivity of the rods, number or array"""
        s.eps = np.broadcast_to(np.asarray(eps, float), (s.N,)); be = (s.eps-1)/(s.eps+1); M, nt = s.M, s.nt; f = s.pw[:, :M+1]*s.nu[:, None]; R = np.concatenate([f.real, -f.imag], 1); ii = np.arange(nt); X = -s.K; X[:, ii, ii] += (1/(2*be))[:, None]; s.S = np.linalg.solve(X, np.swapaxes(R, 1, 2)); s.S -= (s.S*s.sp[..., None]).mean(1, keepdims=True)/s.sp.mean(1)[:, None, None]          # density for unit local field of order n, real and imaginary part, field scaled by a^n
        q = np.einsum("jmk,jkn->jmn", s.pw[:, :M+1]*s.sp[:, None]*2*pi/nt, s.S); s.T = np.concatenate([q.real, q.imag], 1)          # moments / a^m

    def local(s, q, e):
        """local field coefficients times a^n from scaled moments q (N, M+1) and applied field e"""
        c = q*s.nrm; c[:, 0] = 0; b = s.per.field(c)/2/pi; b[:, 0] += .5*np.conj(c[:, 1].sum()/s.A)+np.conj(e); return b*s.nrm

    def solve(s, e, tol=1e-12, mm=120):
        """GMRES for the scaled moments"""
        M = s.M; ri = lambda z: np.concatenate([z.real, z.imag], 1); co = lambda v: v[:, :M+1]+1j*v[:, M+1:]; ap = lambda l: np.einsum("jmn,jn->jm", s.T, ri(l)); b = ap(np.concatenate([np.full((s.N, 1), np.conj(e)), np.zeros((s.N, M))], 1)); n0 = np.linalg.norm(b); op = lambda v: v-ap(s.local(co(v), 0)); Q = [b/n0]; H = np.zeros((mm+1, mm))
        for j in range(mm):
            v = op(Q[j]);
            for _ in range(2):
                for i in range(j+1): h = (Q[i]*v).sum(); H[i, j] += h; v = v-h*Q[i]
            H[j+1, j] = np.linalg.norm(v); Q.append(v/H[j+1, j]); g = np.zeros(j+2); g[0] = n0; y, *_ = np.linalg.lstsq(H[:j+2, :j+1], g, rcond=None); s.res = np.linalg.norm(H[:j+2, :j+1]@y-g)/n0
            if s.res < tol: break
        s.it = j+1; return co(sum(a*b for a, b in zip(y, Q)))

    def field(s, e, Q):
        """longitudinal and transverse polarisation P_L, P_T at the wave vectors Q and the mean polarisation (complex number)"""
        q = s.solve(e); l = s.local(q.copy(), e); sg = np.einsum("jkn,jn->jk", s.S, np.concatenate([l.real, l.imag], 1)); nt, M = s.nt, s.M; f = np.fft.fft(sg*s.sp); m = abs(np.fft.fftfreq(nt, 1/nt)); m[0] = 1; g = np.fft.ifft(f/m*np.where(np.arange(nt) == 0, 0, .5)).real+np.einsum("jkl,jl->jk", s.G, sg)
        ph = g-(np.einsum("jnk,jn->jk", s.pw[:, 1:]/np.arange(1, M+2)[None, :, None], l)*s.a[:, None]).real; Et = -diff(ph); q_ = np.hypot(*Q.T); o = bsum(s.x, s.w, np.stack([sg*s.sp, Et*(s.eps-1)[:, None]])*2*pi/nt, Q); s.sg, s.ph = sg, ph; P = (q[:, 1]*s.a).sum()/s.A
        return 1j*o[0]/q_/s.A, 1j*o[1]/q_/s.A, P


@nb.njit(parallel=True, fastmath=True, cache=True)
def bsum(x, w, f, Q):
    """sum over the contours of f exp(-iQ.(x+w)) for two real functions f"""
    o = np.zeros((2, len(Q)), np.complex128)
    for k in nb.prange(len(Q)):
        qx, qy = Q[k, 0], Q[k, 1]; a = b = c = d = 0.
        for j in range(len(x)):
            for l in range(w.shape[1]): p = qx*(x[j].real+w[j, l].real)+qy*(x[j].imag+w[j, l].imag); u = np.cos(p); v = np.sin(p); a += f[0, j, l]*u; b -= f[0, j, l]*v; c += f[1, j, l]*u; d -= f[1, j, l]*v
        o[0, k] = a+1j*b; o[1, k] = c+1j*d
    return o


def opacity(s, eps, Q):
    """eps_e, F per wave vector, tensor of the cell, largest residual"""
    s.set(eps); r = [s.field(e, Q) for e in (1, 1j)]; T = np.eye(2)+np.array([[r[0][2].real, r[1][2].real], [r[0][2].imag, r[1][2].imag]]); ee = np.trace(T)/2; F = s.A*sum(abs(ee*a)**2+abs(b)**2 for a, b, _ in r)/2/ee**2; return ee, F, T, s.res


def mg(r, th): return 1+2*th*(r-1)/(r+1-th*(r-1))


if __name__ == "__main__":
    a = sys.argv; z = np.load(a[1]); x, V, r, L = z["x"], z["V"], z["r"], float(z["L"]); rs = [float(eval(v)) for v in a[2].split(",")]; M = int(a[3]) if len(a) > 3 else 16; KW = float(a[4]) if len(a) > 4 else float(z["KW"]); Q = window(L, KW); q = np.hypot(*Q.T); th = V.sum()/L**2; t0 = time.time(); per = Per(x, L, M); nt = r.shape[1]
    S = dict(uniform=Stat(x, r, L, M, per), circles=Stat(x, np.repeat(np.sqrt(V/pi)[:, None], nt, 1), L, M, per))
    for e in rs:
        o = {k: opacity(s, e, Q) for k, s in S.items()}; print("r %.4g: eps %.8f (circles %.5f, Maxwell Garnett %.8f)  F circles %.3e  uniform %.3e  gain %.3g; |Q| < .4 KW: %.3e %.3e; residuals %.0e %.0e  %.0f s" % (e, o["uniform"][0], o["circles"][0], mg(e, th), o["circles"][1].mean(), o["uniform"][1].mean(), o["circles"][1].mean()/o["uniform"][1].mean(), o["circles"][1][q < .4*KW].mean(), o["uniform"][1][q < .4*KW].mean(), o["circles"][3], o["uniform"][3], time.time()-t0), flush=True)
        if len(a) > 5: open(a[5], "a").write(json.dumps(dict(file=a[1], ratio=e, KW=KW, N=len(x), fill=th, M=M, nt=nt, **{k: dict(eps=v[0], F=v[1].mean(), F4=v[1][q < .4*KW].mean(), T=v[2].tolist(), res=v[3]) for k, v in o.items()}))+"\n")
