"""All-order on-shell scattering of a coherent wave by the actual samples: BiCGStab solution of the volume integral equation (FFT),
coherent component held fixed, effective index self-consistent. 1/l = k^4 V <sum_e'|e'.P(k')|^2>_shell / (4 pi)."""
import sys, json, argparse, time, gc
from med import *

class Lip:
    def __init__(self, eps, L, kv, kon, eta=0.01, scalar=False, gap=0.0):
        """eps: Medium object (vector) or permittivity on the grid (scalar); kv (B,3) incident wavevectors; kon: on-shell wavenumber; reference index set later."""
        self.eps = eps; self.L = L; g0 = eps if scalar else eps.et; self.n = g0.shape[0]; self.dev = g0.device; self.kon = kon; self.eta = eta; self.scalar = scalar
        G = gvec(self.n, L, self.dev); k = torch.as_tensor(kv, device=self.dev, dtype=torch.float64)
        q = G[None] + k[:, :, None, None, None]; self.q2 = (q**2).sum(1); self.qh = q / torch.sqrt(self.q2)[:, None].clamp_min(1e-12)
        g = kon**2 / (self.q2 - kon**2 * (1 + 1j * eta)); g[:, 0, 0, 0] = 0
        if gap: g = torch.where((torch.sqrt(self.q2) - kon).abs() < gap * kon, 0.0, g.real).to(torch.complex128)   # no on-shell intermediate states
        self.g = g
        self.k = k

    def ref(self, e0):
        self.e0 = e0; self.D = (lambda E: (self.eps / e0 - 1) * E) if self.scalar else (lambda E: self.eps.eps_mul(E, e0))

    def G(self, P):
        ax = (-3, -2, -1); F = torch.fft.fftn(P, dim=ax)
        if self.scalar:
            return torch.fft.ifftn(self.g * F, dim=ax)
        lon = self.qh * (self.qh * F).sum(1, keepdim=True)
        return torch.fft.ifftn(self.g[:, None] * (F - lon) - lon, dim=ax)

    def A(self, P):
        return P - self.D(self.G(P))

    def solve(self, ev, tol=1e-7, mmax=400):
        """BiCGStab for P = d E with E_k = e; returns Fourier coefficients of P, the matvec count and the true residual."""
        B = len(self.k); sh = (B, 1, 1, 1) if self.scalar else (B, 3, 1, 1, 1)
        e = torch.ones(sh, dtype=torch.complex128, device=self.dev) if self.scalar else torch.as_tensor(ev, device=self.dev, dtype=torch.complex128).reshape(sh)
        b = self.D(e).to(torch.complex128); ax = tuple(range(1, b.ndim)); one = (-1,) + (1,) * (b.ndim - 1)
        dot = lambda a, c: (a.conj() * c).sum(ax).view(one); nb = torch.sqrt(dot(b, b).real)
        x = torch.zeros_like(b); r = b.clone(); r0 = b.clone(); p = b.clone(); rho = dot(r0, r); nm = 0
        while nm < mmax:
            v = self.A(p); al = rho / dot(r0, v); r -= al * v; x += al * p
            t = self.A(r); om = dot(t, r) / dot(t, t); x += om * r; r -= om * t; nm += 2
            if float((torch.sqrt(dot(r, r).real) / nb).max()) < tol: break
            rn = dot(r0, r); p = r + (rn / rho) * (al / om) * (p - om * v); rho = rn
        del p, v, t, r0
        res = float((torch.sqrt(dot(b - self.A(x), b - self.A(x)).real) / nb).max())
        return torch.fft.fftn(x, dim=(-3, -2, -1), norm="forward"), nm, res

    def pol0(self, P, ev):
        """Real part of the coherent polarisation: eps_eff/eps0 - 1."""
        return P[:, 0, 0, 0] if self.scalar else (P[:, :, 0, 0, 0] * torch.as_tensor(ev, device=self.dev)).sum(1)

    def shell(self, P, h, nb=0):
        """V * shell sum of |amplitude|^2 (weights 1/q^2), its first cosine moment, point count, weight sum; optional angular/polarisation table."""
        V = self.L**3; out = []; tab = []
        for b in range(len(self.k)):
            qa = torch.sqrt(self.q2[b]); m = (qa > self.kon * (1 - h)) & (qa < self.kon * (1 + h)); m[0, 0, 0] = False
            wt = 1 / self.q2[b][m]; kh = self.k[b] / torch.linalg.norm(self.k[b])
            if self.scalar:
                I = P[b][m].abs() ** 2; c = (self.qh[b][:, m] * kh[:, None]).sum(0)
            else:
                qs = self.qh[b][:, m]; p = P[b][:, m]; pt = p - qs * (qs * p).sum(0); I = (pt.abs() ** 2).sum(0); c = (qs * kh[:, None]).sum(0)
            out.append([float(V * (wt * I).sum()), float(V * (wt * I * c).sum()), int(m.sum()), float(wt.sum())])
            if nb and not self.scalar:                                       # components normal / parallel to the scattering plane
                nv = torch.linalg.cross(kh[:, None].expand_as(qs), qs, dim=0); nl = torch.sqrt((nv**2).sum(0)); nv = nv / nl
                pv = (p * nv).sum(0); pp = (p * torch.linalg.cross(nv, qs, dim=0)).sum(0)
                tab.append(torch.stack([c, wt, V * pv.abs() ** 2, V * pp.abs() ** 2, *nv]).cpu().numpy())
        return np.array(out), tab

def mg(r, phi):
    """Maxwell Garnett permittivity of spheres (ratio r, fill phi) in unit matrix."""
    b = (r - 1) / (r + 2); return (1 + 2 * phi * b) / (1 - phi * b)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="shu"); ap.add_argument("--N", type=int, default=1000); ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--w", type=float, default=1.2); ap.add_argument("--k", default="0.4")
    ap.add_argument("--ratios", default="1.25,1.5,2,3,4,6,9,12"); ap.add_argument("--s", default="0:4"); ap.add_argument("--nd", type=int, default=2)
    ap.add_argument("--scalar", action="store_true"); ap.add_argument("--h", type=float, default=0.1); ap.add_argument("--eta", type=float, default=0.02); ap.add_argument("--iso", action="store_true"); ap.add_argument("--gap", type=float, default=0.0); ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--rs", type=int, default=0); ap.add_argument("--out", default="tm"); ap.add_argument("--dev", default="cuda")
    a = ap.parse_args(); s0, s1 = map(int, a.s.split(":")); fs = files(a.kind, a.N, a.tag)[s0:s1]; rows = []
    n2K = {1000: 61, 4096: 158}
    ind = [(load(f), int(f.split("_s")[-1][:-4])) for f in fs]
    S = [indicator(x, L, phi, a.n, a.w * L / a.n, a.dev) for (x, L, phi, n2), _ in ind]
    (x, L, phi, n2), _ = ind[0]; K = 2 * np.pi / L * np.sqrt((n2 or n2K[a.N]) + 1)
    for kk in [float(t) for t in a.k.split(",")]:
        kap = kk * K; h = min(a.h, 0.5 / kk - 1) if a.kind == "shu" and kk < 0.5 else a.h
        for r in [float(t) for t in a.ratios.split(",")]:
            t0 = time.time(); e0 = 1 + (r - 1) * phi if a.scalar else mg(r, phi); R = []; ee = []; it = 0
            for i, s in enumerate(S):
                rng = np.random.default_rng(100 + ind[i][1] + 1000 * a.rs); u = rand_dirs(a.nd, rng); eps = 1 + (r - 1) * s if a.scalar else Medium(s, r, L, not a.iso)
                sets = [(u, None)] if a.scalar else [(u, pol_basis(u)[0]), (u, pol_basis(u)[1])]
                for uu, ev in sets:
                    lp = Lip(eps, L, kap * uu, kap, a.eta, a.scalar, a.gap)
                    if i == 0 and ev is sets[0][1]:                          # self-consistent index from the first sample
                        for _ in range(3):
                            lp.ref(e0); P, it, res = lp.solve(ev, 1e-5); e0 = e0 * (1 + float(lp.pol0(P, ev).real.mean()))
                    lp.ref(e0); P, it, res = lp.solve(ev, a.tol); R.append(lp.shell(P, h)[0]); ee.append((e0 * (1 + lp.pol0(P, ev))).cpu().numpy())
                    lp.D = None; del lp, P; gc.collect()
            R = np.concatenate(R).reshape(len(S), -1, 4).sum(1); ee = np.concatenate(ee); c = kap**3 / (4 * np.pi)
            inv = c * R[:, 0].sum() / R[:, 3].sum(); jk = c * (R[:, 0].sum() - R[:, 0]) / (R[:, 3].sum() - R[:, 3]) if len(S) > 1 else np.array([np.nan])
            er = np.sqrt((len(S) - 1) * ((jk - jk.mean()) ** 2).mean())            # jackknife over samples
            em = 1 + (r - 1) * phi; s2 = phi * (1 - phi) * ((r - 1) / em) ** 2
            rows.append(dict(kind=a.kind, scalar=a.scalar, N=a.N, n=a.n, w=a.w, kK=kk, k=kap, ratio=r, emean=em, eeff=float(ee.real.mean()), imkl=float(ee.imag.mean() / ee.real.mean()),
                             sig2=s2, inv_kl=float(inv), err=float(er), cos=float(R[:, 1].sum() / R[:, 0].sum()), it=it, res=res, nshell=float(R[:, 2].sum()), h=h, eta=a.eta, gap=a.gap))
            q = rows[-1]
            print(f"{a.kind}{'-scalar' if a.scalar else ''} k/K={kk:.2f} r={r:5.2f} eps_eff={q['eeff']:.4f} 1/(kl)={q['inv_kl']:.3e}+-{er:.1e} /s4={q['inv_kl']/s2**2:.3e} /s2={q['inv_kl']/s2:.3e} cos={q['cos']:+.3f} it={it} res={res:.0e} {time.time()-t0:.1f}s", flush=True)
    json.dump(rows, open(f"{HERE}/out/{a.out}.json", "w"), indent=1)
