"""Area fraction of rods with any smooth contour on a square grid (torch), and the inverse permittivity at interfaces.
cover(o, r, n, d, x0, periodic): o centres (N,2), r radii (N,nt) at angles 2 pi k/nt, grid n = (n0,n1) of cells d with corner x0; fraction of every cell, 4 x 4 pieces with a straight interface in each."""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "2")
import numpy as np, torch
if not torch.cuda.is_available() or os.environ.get("CPU"): torch.set_num_threads(int(os.environ.get("TH", 2)))
F64 = torch.float64; pi = np.pi


def cover(o, r, n, d, x0=(0., 0.), periodic=True, sub=4, dev="cpu", K=1024):
    N, nt = r.shape; f = np.fft.rfft(r)/nt; f[:, 1:] *= 2; f = f*(np.arange(f.shape[1]) < nt//2); k = np.arange(f.shape[1]); E = np.exp(2j*pi*np.arange(K)[:, None]*k/K); tab = torch.as_tensor((f@E.T).real, device=dev); dt = torch.as_tensor((f@(1j*k*E).T).real, device=dev); tab = torch.cat((tab, tab[:, :1]), 1); dt = torch.cat((dt, dt[:, :1]), 1)
    m = int(np.ceil(np.sqrt(2)*0+r.max()/d))+2; h = d/sub; g = torch.arange(-m, m, device=dev); S = (torch.arange(sub, device=dev, dtype=F64)+.5)*h; O = torch.as_tensor(np.asarray(o), device=dev, dtype=F64)-torch.as_tensor(x0, device=dev, dtype=F64); c = torch.round(O/d).long(); out = torch.zeros(n[0]*n[1], dtype=F64, device=dev); B = max(1, int((6e7 if dev == "cuda" else 6e6)/((2*m*sub)**2)))
    for s in range(0, N, B):
        i = slice(s, s+B); X = [((c[i, a, None]+g)*d-O[i, a, None])[:, :, None]+S for a in (0, 1)]; X = [v.reshape(len(v), -1) for v in X]; x, y = X[0][:, :, None], X[1][:, None, :]; q = torch.sqrt(x*x+y*y).clamp_min(1e-9); t = torch.atan2(y.expand_as(q), x.expand_as(q))/(2*pi)*K % K; j = t.long().clamp(0, K-1); w = t-j; b = torch.arange(len(q), device=dev)[:, None, None]; R = tab[i][b, j]*(1-w)+tab[i][b, j+1]*w; D = dt[i][b, j]*(1-w)+dt[i][b, j+1]*w
        l = torch.sqrt(R*R+D*D); de = (R-q)*R/l/h; er, et = R/l, -D/l; nx, ny = (er*x-et*y)/q, (er*y+et*x)/q; a, e = nx.abs().clamp_min(1e-6), ny.abs().clamp_min(1e-6); z = de+(a+e)/2; p = lambda v: v.clamp_min(0)**2; F = ((p(z)-p(z-a)-p(z-e)+p(z-a-e))/(2*a*e)).clamp(0, 1); F = F.view(len(q), 2*m, sub, 2*m, sub).mean((2, 4))
        I, J = c[i, 0, None]+g, c[i, 1, None]+g; I, J = I[:, :, None].expand(F.shape), J[:, None, :].expand(F.shape)
        if periodic: out.index_add_(0, ((I % n[0])*n[1]+J % n[1]).reshape(-1), F.reshape(-1))
        else: ok = (I >= 0) & (I < n[0]) & (J >= 0) & (J < n[1]); out.index_add_(0, (I*n[1]+J)[ok], F[ok])
    return out.view(*n).clamp(0, 1)


def normals(m):
    """interface normal from the slightly smoothed map (periodic)"""
    for a in (0, 1): m = (2*m+torch.roll(m, 1, a)+torch.roll(m, -1, a))/4
    g = torch.stack([torch.roll(m, -1, a)-torch.roll(m, 1, a) for a in (0, 1)]); l = torch.sqrt((g**2).sum(0)); return torch.where(l > 1e-9, g/l.clamp_min(1e-300), 0.)


if __name__ == "__main__":
    z = np.load("../media/rods/r500_1.npz"); L = float(z["L"]); o = np.stack([z["x"].real, z["x"].imag], 1)
    for n in (256, 512, 1024):
        m = cover(o, z["r"], (n, n), L/n); Q = 2*pi/L*np.array([[1, 0], [3, 2], [5, -4]]); s = torch.fft.fft2(m, norm="forward")[[1, 3, 5], [0, 2, -4]]*np.prod(np.sinc([[1/n, 0], [3/n, 2/n], [5/n, 4/n]]), 1)**-1
        print(n, "area error %.1e" % (float(m.mean())*L*L/z["V"].sum()-1), "three window components:", " ".join("%.1e" % abs(v) for v in s), "largest component below KW 2.6 A|s|^2 %.1e" % (float((torch.fft.fft2(m, norm="forward")[1:9, 1:9].abs()**2).max())*L*L))
