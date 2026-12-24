"""Second method for the periodic cell: static response (conjugate gradients) and all-order waves (volume integral equation, tm2.py) on a square grid with cut cells averaged along and across the interface; the contours enter only through the area fractions of the cells.
python grid2.py OUT.jsonl MEDIUM.npz n STATIC_RATIOS|- WAVE_RATIOS|- K/KW,..|- [NPAIR] [media]     media: u (stored contours), c (circles, same areas and centroids), e (equal circles at the given places)
waves: exactly on shell, T(k -> k+Q), |k| = |k+Q| = k, NPAIR randomly chosen pairs +-Q with |Q| < 1.985 k; 1/(k l) = (k^2/4) A <|T|^2>"""
import sys, json, time
from rast import *
import tm2
dev = "cuda" if torch.cuda.is_available() and not os.environ.get("CPU") else "cpu"


def mg(r, th): return 1+2*th*(r-1)/(r+1-th*(r-1))


def window(L, KW):
    m = int(KW*L/2/pi)+1; g = np.array([(i, j) for i in range(0, m+1) for j in range(-m, m+1) if i > 0 or j > 0]); return g[2*pi/L*np.hypot(*g.T) < KW-1e-9]


def fractions(z, which, n):
    L = float(z["L"]); x, V = z["x"], z["V"]; x = z["x0"] if which == "e" else x; V = np.full(len(V), V.mean()) if which == "e" else V; r = z["r"] if which == "u" else np.repeat(np.sqrt(V/pi)[:, None], 8, 1); return cover(np.stack([x.real, x.imag], 1), r, (n, n), L/n, dev=dev)


def static(m, r, L, g, tol=1e-10):
    """eps_e and F at the wave vectors g (integers)"""
    n = len(m); nv = normals(m)[None]; ep = 1+(r-1)*m; cc = 1/(1+(1/r-1)*m)-ep; f = torch.fft.fftfreq(n, 1/n, device=dev, dtype=F64); f2 = f[:n//2+1].abs(); k = torch.stack([f[:, None].expand(n, n//2+1), f2[None].expand(n, n//2+1)]); k = k/torch.sqrt((k**2).sum(0)).clamp_min(1e-9); k[:, n//2, :] = 0; k[:, :, n//2] = 0
    mul = lambda v: ep*v+cc*nv*(nv*v).sum(1, keepdim=True)
    def P(v): z = torch.fft.rfft2(v); return torch.fft.irfft2(k*(k*z).sum(1, keepdim=True), s=(n, n))
    e = torch.eye(2, dtype=F64, device=dev)[:, :, None, None]*torch.ones_like(ep); b = -P(mul(e)); y = torch.zeros_like(b); q = b.clone(); p = q.clone(); dot = lambda a, c: (a*c).sum((1, 2, 3), keepdim=True); s = dot(q, q); s0 = s.clone(); it = 0
    while it < 3000 and float((s/s0).max()) > tol**2: w = P(mul(p)); al = s/dot(p, w); y += al*p; q -= al*w; t = dot(q, q); p = q+(t/s)*p; s = t; it += 1
    E = e+y; D = mul(E); T = D.mean((-2, -1)); ee = float((T[0, 0]+T[1, 1])/2); C = torch.fft.fft2(D-ee*E, norm="forward")[:, :, g[:, 0] % n, g[:, 1] % n]; return ee, ((C.abs()**2).sum((0, 1))/2*L*L/ee**2).cpu().numpy(), it


class Med(tm2.Med2):
    def __init__(s, m, r, L): s.L, s.n, s.dev, s.r, s.aniso = L, len(m), dev, r, True; s.s = m; s.et = 1+(r-1)*m; s.nv = normals(m); s.dn = 1/(1+(1/r-1)*m)-s.et


def onshell(med, L, Q, k, e0, nb=4, gap=.2, tol=1e-7):
    """T(Q) for k = -Q/2 + q zxQ/|Q|, coherent field 1; mean effective permittivity; largest residual"""
    T = np.zeros(len(Q), complex); ee = []; h = np.rint(Q*L/2/pi).astype(int); m = np.hypot(*Q.T); nh = np.stack([-Q[:, 1], Q[:, 0]], 1)/m[:, None]; kv = -Q/2+np.sqrt(np.maximum(k*k-m*m/4, 0))[:, None]*nh; res = it = 0; n = med.n
    for i in range(0, len(Q), nb):
        K = kv[i:i+nb]; u = K/k; ev = np.stack([-u[:, 1], u[:, 0]], 1); W = tm2.Wave(med, K, k, .02, False, gap); P = W.solve(e0, ev, tol); ee += list((e0*(1+W.p0(P, ev))).real.cpu().numpy()); res = max(res, W.res); it = max(it, W.nm)
        for b in range(len(K)): kp = (K[b]+Q[i+b])/k; p = P[b][:, h[i+b, 0] % n, h[i+b, 1] % n].cpu().numpy(); T[i+b] = -kp[1]*p[0]+kp[0]*p[1]
    return T, float(np.mean(ee)), res, it


if __name__ == "__main__":
    a = sys.argv; z = np.load(a[2]); n = int(a[3]); fl = lambda s: [float(eval(v)) for v in s.split(",")] if s != "-" else []; rs, rw, ks = fl(a[4]), fl(a[5]), fl(a[6]); npair = int(a[7]) if len(a) > 7 else 48; wh = a[8] if len(a) > 8 else "uc"; L, KW = float(z["L"]), float(z["KW"]); th = float(z["V"].sum()/L**2); N = len(z["V"]); g = window(L, KW); t0 = time.time(); tag = os.path.basename(a[2])[:-4]
    for w in wh:
        m = fractions(z, w, n); base = dict(tag=tag, medium=w, N=N, n=n, fill=th, KW=KW)
        for r in rs:
            ee, F, it = static(m, r, L, g); q = 2*pi/L*np.hypot(*g.T); open(a[1], "a").write(json.dumps(dict(kind="static", ratio=r, eps=ee, F=float(F.mean()), F4=float(F[q < .4*KW].mean()), it=it, **base))+"\n"); print("STATIC %s %s n %d r %.4g: eps %.6f (Maxwell Garnett %.6f) F %.3e, |Q| < .4 KW %.3e, it %d, %.0f s" % (tag, w, n, r, ee, mg(r, th), F.mean(), F[q < .4*KW].mean(), it, time.time()-t0), flush=True)
        for r in rw:
            med = Med(m, r, L); e0 = mg(r, th)
            for kk in ks:
                k = kk*KW; h = window(L, 1.985*k); h = h[np.sort(np.random.default_rng(7).permutation(len(h))[:npair])]; Q = 2*pi/L*h; e1 = onshell(med, L, Q[:4], k, e0, tol=1e-4)[1]; T, ee, res, it = onshell(med, L, Q, k, e1); y = np.hypot(*Q.T)/2/k; f = 1/np.sqrt(1-y*y)/y; I = L*L*abs(T)**2; v = k*k/4*(I*f).sum()/f.sum(); e0 = ee
                open(a[1], "a").write(json.dumps(dict(kind="wave", ratio=r, k_over_KW=kk, k=k, inv_kl=v, eps=ee, res=res, it=it, npair=len(Q), y=y.round(4).tolist(), I=I.tolist(), **base))+"\n"); print("WAVE %s %s n %d r %.4g k/KW %.2f k %.3f: 1/(kl) %.3e, eps %.4f, %d pairs, residual %.0e, it %d, %.0f s" % (tag, w, n, r, kk, k, v, ee, len(Q), res, it, time.time()-t0), flush=True)
