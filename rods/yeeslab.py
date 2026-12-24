"""Finite sample in air, time-domain solver (Yee grid, H along the rods, E in the plane; full inverse-permittivity tensor in cut cells; absorbing layers on four sides), independent of the multipole code clu.py and of the periodic solvers.
python yeeslab.py OUT.jsonl MEDIUM.npz WHICH NAME ratio tan cells_per_spacing T k,k,.. [w] [taper] [waist centre]     one pulse, all frequencies; losses: conductivity with loss tangent tan at omega = 1
Same beam, sample and definitions as clu.py; environment CUT: thickness, one number or one per medium. Empty run subtracted; far field from H on two lines each side of a box."""
import sys, json, time
from clu import *
from rast import cover, normals
F32 = torch.float32


def tensor(x, r, ra, tan, n, X0, nc, dev):
    """inverse permittivity xx at Ex, yy at Ey, xy at the nodes; decay rates of Dx, Dy"""
    h = 1/n; o = np.stack([x.real, x.imag], 1); out = []; dec = []
    for c, (sx, sy) in enumerate(((0, .5), (.5, 0), (.5, .5))):
        m = cover(o, r, nc, h, (X0[0]-sx*h, X0[1]-sy*h), False, dev=dev); nv = normals(m); ea, ih = 1+(ra-1)*m, 1+(1/ra-1)*m; q = nv[c]**2 if c < 2 else nv[0]*nv[1]
        out.append((ih*q+(1-q)/ea if c < 2 else (ih-1/ea)*q).to(F32))
        if c < 2: dec.append((tan*m*(q/ih/ra+(1-q)*ra/ea)).to(F32))
    return out, dec


def run(media, n, T, ks, w, y0, half, dev, tan=0., cour=.6, pml=2., log=None):
    """media: list of (x, r, ratio) or None (empty); returns time series of H on the 8 lines (media, 8, points, times), geometry"""
    h = 1/n; b = int(np.ceil((half+1.5)*n)); s = int(1.5*n); npm = int(pml*n); H = b+s+int(1.*n)+npm; nx = ny = 2*H; X0 = (-H*h, -H*h); dt = cour*h; B = len(media); Z = lambda *q: torch.zeros(B, *q, dtype=F32, device=dev); a = [torch.ones(B, nx, ny, dtype=F32, device=dev), torch.ones(B, nx, ny, dtype=F32, device=dev), Z(nx, ny)]; dec = [Z(nx, ny), Z(nx, ny)] if tan else None
    for i, md in enumerate(media):
        if md is None: continue
        t, d = tensor(*md, tan, n, X0, (nx, ny), dev)
        for c in range(3): a[c][i] = t[c]
        if tan: dec[0][i], dec[1][i] = torch.exp(-d[0]*dt), torch.exp(-d[1]*dt)
    # source: beam with waist w focused at the origin, pulse with spectrum exp(-(om-1)^2/.18), through the plane x = xs at t = 20
    ip = H-b-s; xs = -(b+s)*h; dw = .0125; om = np.arange(.2, 2.4, dw); y = (np.arange(ny)+.5)*h+X0[1]; q = np.linspace(-1, 1, 241)[None]*np.minimum(5.5/w, .95*om)[:, None]; dq = q[:, 1:2]-q[:, :1]; A = np.exp(-q**2*w*w/4)*dq/2/pi*np.exp(-1j*q*y0+1j*np.sqrt(om[:, None]**2-q*q)*xs); te = lambda v: torch.as_tensor(v, device=dev)
    U = torch.stack([te(A[i])@torch.exp(1j*te(q[i])[:, None]*te(y)[None]) for i in range(len(om))]); P = np.exp(-(om-1)**2/.18+1j*om*(20-xs)); ns = int(62/dt); ts = (np.arange(ns)+.5)*dt; S = torch.empty((ns, ny), dtype=F32, device=dev)
    for i in range(0, ns, 2000): S[i:i+2000] = (-2*dw/pi*((torch.exp(-1j*te(ts[i:i+2000])[:, None]*te(om)[None])*te(P))@U).real).to(F32)
    # absorbing layers
    d = lambda p: np.clip((npm-p)/npm, 0, 1); sm = 4*18.4/2/pml; pr = lambda z: (np.exp(-(sm*z**3+.15*(1-z))*dt)*(z > 0), np.where(z > 0, sm*z**3/(sm*z**3+.15*(1-z)+1e-30)*(np.exp(-(sm*z**3+.15*(1-z))*dt)-1), 0)); cf = {}
    for nm, sh in (("e", .5), ("h", 0.)):
        for side in (0, 1): p = np.arange(npm)+sh if side == 0 else npm-1-np.arange(npm)+(1-sh)*1.0-(0 if sh else 0); bb, cc = pr(d(p)); cf[nm, side] = (te(bb.astype(np.float32)), te(cc.astype(np.float32)))
    Ex, Ey, Dx, Dy, Hz = (Z(nx, ny) for _ in range(5)); c = dt/h; sl = [slice(0, npm), slice(nx-npm, nx)]; ps = {(k, i): Z(npm, ny) if k[1] == "x" else Z(nx, npm) for k in ("hx", "hy", "ex", "ey") for i in (0, 1)}
    def layer(key, dif, f, sg):
        ax = key[1]
        for i in (0, 1):
            bb, cc = cf["e" if key[0] == "h" else "h", i]; j = (slice(None), sl[i], slice(None)) if ax == "x" else (slice(None), slice(None), sl[i]); bb, cc = (bb[:, None], cc[:, None]) if ax == "x" else (bb, cc); g = ps[key, i]; g.mul_(bb).add_(dif[j]*cc); f[j] += sg*g
    sk = max(1, int(.35/dt)); nt = int(T/dt); rec = torch.zeros(B, 8, 2*b, nt//sk+1, dtype=F32, device=dev); lo, hi = H-b, H+b; J = slice(lo, hi); X = torch.zeros_like(Hz); Y = torch.zeros_like(Hz); t0 = time.time(); peak = 0
    for i in range(nt):
        X[:, :-1] = Ey[:, 1:]-Ey[:, :-1]; Y[:, :, :-1] = Ex[:, :, 1:]-Ex[:, :, :-1]; Hz.sub_(X, alpha=c).add_(Y, alpha=c); layer("hx", X, Hz, -c); layer("hy", Y, Hz, c)
        X[:, 1:] = Hz[:, 1:]-Hz[:, :-1]; Y[:, :, 1:] = Hz[:, :, 1:]-Hz[:, :, :-1]; X[:, 0] = 0; Y[:, :, 0] = 0
        if tan: Dx.mul_(dec[0]); Dy.mul_(dec[1])
        Dx.add_(Y, alpha=c); Dy.sub_(X, alpha=c); layer("ey", Y, Dx, c); layer("ex", X, Dy, -c)
        if i < ns: Dy[:, ip] -= S[i]/h*dt
        torch.mul(a[0], Dx, out=Ex); torch.mul(a[1], Dy, out=Ey); X[:, :, 1:] = Dy[:, :, 1:]+Dy[:, :, :-1]; X[:, :, 0] = 0; X.mul_(a[2]); Y[:, 1:] = Dx[:, 1:]+Dx[:, :-1]; Y[:, 0] = 0; Y.mul_(a[2])
        Ex[:, :-1].add_(X[:, :-1], alpha=.25).add_(X[:, 1:], alpha=.25); Ey[:, :, :-1].add_(Y[:, :, :-1], alpha=.25).add_(Y[:, :, 1:], alpha=.25)
        if i % sk == 0: rec[:, :, :, i//sk] = torch.stack([Hz[:, lo-1, J], Hz[:, lo, J], Hz[:, hi-1, J], Hz[:, hi, J], Hz[:, J, lo-1], Hz[:, J, lo], Hz[:, J, hi-1], Hz[:, J, hi]], 1)
        if log and i % (nt//4) == nt//4-1: print("    step %d of %d, largest H %s, %.0f s" % (i+1, nt, " ".join("%.1e" % v for v in Hz.abs().amax((1, 2)).tolist()), time.time()-t0), flush=True)
    return rec, dict(h=h, b=b, dt=dt, sk=sk, tr=(np.arange(rec.shape[-1])*sk+.5)*dt)


class Out:
    """gives slab2.beam_s the far field of a time-domain run"""
    def __init__(s, rec, g, k0, w, y0, ref=None, T=None):
        dev = rec.device; ph = np.exp(1j*k0*g["tr"])*g["sk"]*g["dt"]*(g["tr"] < (T or 1e9)); F = (rec.to(torch.float64)@torch.as_tensor(np.stack([ph.real, ph.imag], 1), device=dev)).cpu().numpy(); s.u = F[..., 0]+1j*F[..., 1]; s.g, s.k0, s.w, s.y0 = g, k0, w, np.atleast_1d(y0); q = np.linspace(-1, 1, 161)*min(5.5/w, .95*k0); s.bq, s.bth, s.bA = q, np.arcsin(q/k0), np.exp(-q**2*w*w/4)*(q[1]-q[0])/2/pi
        if ref is None: y = (np.arange(2*g["b"])+.5-g["b"])*g["h"]; an = (s.bA[:, None]*np.exp(1j*q[:, None]*(y-y0)+1j*np.sqrt(k0**2-q*q)[:, None]*g["b"]*g["h"])).sum(0); f = (s.u[2]+s.u[3])/2; s.amp = (an.conj()*f).sum()/(abs(an)**2).sum(); s.err = np.linalg.norm(f/s.amp-an)/np.linalg.norm(an)
        else: s.amp = ref.amp; s.u = (s.u-ref.u)/s.amp
    def far(s, b, th):
        g = s.g; h, B, k0 = g["h"], g["b"]*g["h"], s.k0; p = (np.arange(2*g["b"])+.5-g["b"])*h; c, d = np.cos(th)[:, None], np.sin(th)[:, None]; f = 0
        for l, (nx, ny) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
            u, du = (s.u[2*l]+s.u[2*l+1])/2, (s.u[2*l+1]-s.u[2*l])/h*(1 if nx+ny > 0 else -1); e = np.exp(-1j*k0*((c*nx*B+d*p) if nx else (c*p+d*ny*B))); f = f+(e*(-1j*k0*(c*nx+d*ny)*u-du)).sum(1)*h
        return (.25j*f)[:, None]


if __name__ == "__main__":
    a = sys.argv; dev = "cuda" if torch.cuda.is_available() and not os.environ.get("CPU") else "cpu"; ra, tan, n, T = float(eval(a[5])), float(a[6]), int(a[7]), float(a[8]); ks = [float(v) for v in a[9].split(",")]; w = float(a[10]) if len(a) > 10 else 8.; tp = float(a[11]) if len(a) > 11 else 8.; y0 = float(a[12]) if len(a) > 12 else 0.; t0 = time.time(); fs, ws, nm = a[2].split(","), a[3].split(","), a[4].split(","); med = [None]; X = []
    cuts = [float(v) for v in os.environ.get("CUT", "0").split(",")]
    for i, (f, wh) in enumerate(zip(fs, ws)): x, r, L, fill = medium(f, wh); x, r, _ = sample(x, r, tp, cuts[i % len(cuts)]); med.append((x, r, ra)); X.append((x.real.min(), x.real.max(), len(x), fill))
    rec, g = run(med, n, T, ks, w, y0, float(os.environ.get("HALF", L/2)), dev, tan, log=True)
    for k in ks:
        for i, f in enumerate(nm):
            k0 = k/mg(ra, X[i][3])**.5; ref = Out(rec[0], g, k0, w, y0); v = []
            for tt in (None, .8*T): o = Out(rec[i+1], g, k0, w, y0, ref if tt is None else Out(rec[0], g, k0, w, y0, None, tt), tt); t, rr, ext, sca, side, ph, W = beam_s(o, None, X[i][0], X[i][1]); v.append((1-abs(t[0])**2-rr[0]**2, side[0], abs(t[0])**2, rr[0]**2, ext[0]-sca[0], W[:, 0]))
            open(a[1], "a").write(json.dumps(dict(name=f, which=ws[i], N=X[i][2], ratio=ra, tan=tan, n=n, T_end=T, k=k, k0=k0, w=w, taper=tp, cut=cuts[i % len(cuts)], y0=y0, T=v[0][2], R=v[0][3], loss=v[0][0], side=v[0][1], absorb=v[0][4], loss_early=v[1][0], side_early=v[1][1], ref_err=ref.err, W=v[0][5][::4].tolist()))+"\n")
            print("YEE %s %s ratio %g n %d k %.2f (k0 %.3f): T %.5f R %.1e loss %.5f side %.3e absorbed %.1e; with 80 %% of the time: loss %.5f side %.3e; empty beam off by %.0e, amplitude %.4f, %.0f s" % (f, ws[i], ra, n, k, k0, v[0][2], v[0][3], v[0][0], v[0][1], v[0][4], v[1][0], v[1][1], ref.err, abs(ref.amp)/np.exp(-(k0-1)**2/.18), time.time()-t0), flush=True)
