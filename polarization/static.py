"""Long-wave limit without any wave solver: sample-to-sample fluctuation of the static effective permittivity tensor gives the Rayleigh coefficient
1/(k l) = k^3 V [<t^2> + (10/3) mu] / (6 pi eps^2), t = tr(d eps)/3, mu = <traceless:traceless>/10."""
import argparse, json, time
from tmat import *

class Stat(Lip):
    def __init__(self, med, L):
        self.eps = med; self.L = L; self.scalar = False; self.n = med.et.shape[0]; self.dev = med.et.device
        G = gvec(self.n, L, self.dev); q2 = (G**2).sum(0); q2[0, 0, 0] = 1; self.qh = (G / torch.sqrt(q2))[None]; self.k = torch.zeros((3, 3))
    def G(self, P):
        ax = (-3, -2, -1); F = torch.fft.fftn(P, dim=ax); return torch.fft.ifftn(-self.qh * (self.qh * F).sum(1, keepdim=True), dim=ax)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="shu"); ap.add_argument("--N", type=int, default=1000); ap.add_argument("--tag", default=""); ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--w", type=float, default=1.2); ap.add_argument("--s", default="0:32"); ap.add_argument("--ratios", default="1.25,2,4,12"); ap.add_argument("--iso", action="store_true")
    ap.add_argument("--out", default="static"); ap.add_argument("--dev", default="cuda"); a = ap.parse_args()
    s0, s1 = map(int, a.s.split(":")); fs = files(a.kind, a.N, a.tag)[s0:s1]; T = {}; t0 = time.time(); rr = [float(t) for t in a.ratios.split(",")]
    for f in fs:
        x, L, phi, n2 = load(f); s = indicator(x, L, phi, a.n, a.w * L / a.n, a.dev)
        for r in rr:
            st = Stat(Medium(s, r, L, not a.iso), L); e0 = mg(r, phi); st.ref(e0); P, it, res = st.solve(np.eye(3), 1e-8)
            T.setdefault(r, []).append(e0 * (np.eye(3) + P[:, :, 0, 0, 0].real.cpu().numpy()))
    K = 2 * np.pi / L * np.sqrt((n2 or {1000: 61, 4096: 158}[a.N]) + 1); rows = []
    for r in rr:
        e = np.array(T[r]); e = 0.5 * (e + e.transpose(0, 2, 1)); ns = len(e); m = np.trace(e.mean(0)) / 3; d = e - m * np.eye(3)
        t = np.trace(d, axis1=1, axis2=2) / 3; tl = d - t[:, None, None] * np.eye(3); mu_i = (tl**2).sum((1, 2)) / 10; t2 = (t - t.mean()) ** 2 * ns / (ns - 1)
        per = L**3 * (t2 + 10 / 3 * mu_i) / (6 * np.pi * m**2) * K**3; em = 1 + (r - 1) * phi; s2 = phi * (1 - phi) * ((r - 1) / em) ** 2
        rows.append(dict(kind=a.kind, N=a.N, n=a.n, w=a.w, ratio=r, eeff=m, coef=per.mean(), err=per.std(ddof=1) / np.sqrt(ns), iso_share=float(t2.mean() / (t2.mean() + 10 / 3 * mu_i.mean())), s2=s2))
        print(f"{a.kind} static r={r:5.2f} eps={m:.4f} 1/(kl)/(k/K)^3 = {per.mean():.4e}+-{rows[-1]['err']:.1e}  /s4={per.mean()/s2**2:.4e}+-{rows[-1]['err']/s2**2:.1e} /s2={per.mean()/s2:.4e} isotropic share={rows[-1]['iso_share']:.4f}", flush=True)
    json.dump(rows, open(f"{HERE}/out/{a.out}_{a.kind}{a.N}_n{a.n}.json", "w"), indent=1); print(f"{time.time()-t0:.0f}s it={it} res={res:.0e}")
