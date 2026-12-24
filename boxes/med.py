"""Permittivity maps with exact Fourier coefficients and the plane-wave grid used by all solvers."""
import os, glob
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np, torch
torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))

def load(name):
    d = np.load(name if os.path.sep in name or "/" in name else f"{HERE}/data/{name}")
    x = d["x"]; N = len(x)
    return x, N ** (1 / 3), float(d["phi"]), int(d["n2max"])

def files(kind, N, tag=""):
    return sorted(glob.glob(f"{HERE}/data/{kind}_N{N}_{tag}*.npz"), key=lambda s: int(s.split("_s")[-1][:-4]))

def freq(n, dev, dt=torch.float64):
    return torch.fft.fftfreq(n, d=1.0 / n, device=dev, dtype=torch.float64).to(dt)

def rho_grid(x, n, dev):
    """Sum_j exp(-2 pi i G x_j) for every grid vector G (fft order), exact, by one matrix product."""
    x = torch.as_tensor(x, device=dev, dtype=torch.float64); f = freq(n, dev)
    ph = -2 * np.pi * x[:, :, None] * f
    t = torch.complex(torch.cos(ph), torch.sin(ph))                       # (N,3,n)
    xy = (t[:, 0, :, None] * t[:, 1, None, :]).reshape(len(x), -1)          # (N,n*n)
    return (xy.T @ t[:, 2, :]).reshape(n, n, n)

def gvec(n, L, dev):
    f = freq(n, dev) * 2 * np.pi / L
    return torch.stack(torch.meshgrid(f, f, f, indexing="ij"))

def sphere_ff(q, a, w):
    """Fourier transform of a sphere of radius a smoothed with a Gaussian of width w."""
    qa = q * a
    s = torch.where(qa > 1e-3, 4 * np.pi * (torch.sin(qa) - qa * torch.cos(qa)) / torch.where(q > 0, q, torch.ones_like(q)) ** 3,
                    4 * np.pi / 3 * a**3 * (1 - qa**2 / 10))
    return s * torch.exp(-(w * q) ** 2 / 4)

def indicator(x, L, phi, n, w, dev):
    """Smoothed phase indicator on the grid (mean = phi exactly, stealthy to round-off when x is)."""
    a = (3 * phi / (4 * np.pi)) ** (1 / 3)
    G = gvec(n, L, dev); q = torch.sqrt((G**2).sum(0))
    c = rho_grid(x, n, dev) * sphere_ff(q, a, w) / L**3
    if n % 2 == 0:                                                         # unpaired Nyquist planes
        c[n // 2] = 0; c[:, n // 2] = 0; c[:, :, n // 2] = 0
    return torch.fft.ifftn(c, norm="forward").real

def normal(s, L):
    """Unit interface normal grad(s)/|grad(s)| (spectral derivative); zero where the map is flat."""
    n = s.shape[0]; G = gvec(n, L, s.device); f = torch.fft.fftn(s)
    if n % 2 == 0: f[n // 2] = 0; f[:, n // 2] = 0; f[:, :, n // 2] = 0
    g = torch.stack([torch.fft.ifftn(1j * G[c] * f).real for c in range(3)]); a = torch.sqrt((g**2).sum(0))
    return torch.where(a > 1e-9 * a.max(), g / a.clamp_min(1e-300), 0.0)

class Medium:
    """Spheres of permittivity r in vacuum from the smoothed indicator s. aniso: field component along the interface normal sees the
    harmonic mean, the tangential ones the arithmetic mean (second-order accurate towards sharp spheres)."""
    def __init__(self, s, r, L, aniso=True):
        self.r, self.L, self.aniso = r, L, aniso
        self.et = 1 + (r - 1) * s; self.eni = 1 + (1 / r - 1) * s
        self.nv = normal(s, L) if aniso else None

    def eps_mul(self, E, e0):
        """(eps/e0 - 1) E for a batch (B,3,...)."""
        P = (self.et / e0 - 1) * E
        if self.aniso: P = P + ((1 / self.eni - self.et) / e0) * self.nv * (self.nv * E).sum(1, keepdim=True)
        return P

    def eta_mul(self, D):
        """(1/eps) D for a batch (B,3,...)."""
        E = D / self.et
        if self.aniso: E = E + (self.eni - 1 / self.et) * self.nv * (self.nv * D).sum(1, keepdim=True)
        return E

def rand_dirs(m, rng):
    u = rng.normal(size=(m, 3)); return u / np.linalg.norm(u, axis=1, keepdims=True)

def pol_basis(u):
    """Two unit vectors orthogonal to every unit row vector u."""
    a = np.where(np.abs(u[:, :1]) < 0.8, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    e1 = np.cross(u, a); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(u, e1)
