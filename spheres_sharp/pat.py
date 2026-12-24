"""Is a pattern disordered? Structure factor, largest single S(q), distances, bond order with the 12 nearest neighbours, displacement from the start."""
import numpy as np, torch
from math import pi
from scipy.spatial import cKDTree
from mp import harm, mono, F64
def order(x, dev, x0=None, qmax=14.):
    x = np.asarray(x, float) % 1.; x[x >= 1] = 0; N = len(x); L = N**(1/3); X = torch.as_tensor(x, device=dev); nm = int(qmax*L/2/pi); f = torch.arange(-nm, nm+1, device=dev, dtype=F64); a = -2*pi*X[:, :, None]*f; t = torch.complex(torch.cos(a), torch.sin(a)); xy = (t[:, 0, :, None]*t[:, 1, None, :]).reshape(N, -1); S = ((xy.T@t[:, 2, nm:]).abs()**2/N).cpu().numpy().ravel(); del xy, t
    G = np.stack(np.meshgrid(np.arange(-nm, nm+1), np.arange(-nm, nm+1), np.arange(nm+1), indexing='ij'), -1).reshape(-1, 3); n2 = (G**2).sum(1); k = (n2 > 0) & (n2 <= nm*nm) & ((G[:, 2] > 0) | (G[:, 1] > 0) | ((G[:, 1] == 0) & (G[:, 0] > 0))); q = np.sqrt(n2[k])*2*pi/L; S = S[k]; b = (q/.25).astype(int); o = dict(Sq=(np.bincount(b, S)/np.maximum(np.bincount(b), 1)).round(5).tolist(), Smax=float(S.max()), q_Smax=float(q[S.argmax()]), waves=int(k.sum()))
    d, j = cKDTree(x, boxsize=1.).query(x, k=13); v = x[j[:, 1:]]-x[:, None]; v -= np.round(v); v /= np.linalg.norm(v, axis=2)[:, :, None]; o.update(dmin=float(d[:, 1].min()*L), nn=float(d[:, 1].mean()*L), nn12=float(d[:, 1:].mean()*L), nn12_sd=float(d[:, 1:].std()*L))
    for l in (4, 6): Y = np.einsum('mk,kna->mna', harm(l), np.stack([v[..., 0]**i*v[..., 1]**p*v[..., 2]**r for i, p, r in mono(l)])); c = float((Y[:, 0, 0]**2).sum()); o[f'q{l}'] = float(np.sqrt((Y.mean(2)**2).sum(0)/c).mean()); o[f'Q{l}'] = float(np.sqrt((Y.mean((1, 2))**2).sum()/c))
    p = cKDTree(x, boxsize=1.).query_pairs(min(3., .4999*L)/L, output_type='ndarray'); r = x[p[:, 0]]-x[p[:, 1]]; r = np.linalg.norm(r-np.round(r), axis=1)*L; e = np.arange(0, min(3., .4999*L), .05); o['g'] = (np.histogram(r, e)[0]/(N/2*4*pi/3*np.diff(e**3))).round(4).tolist()
    if x0 is not None: u = x-np.asarray(x0); u -= np.round(u); u -= u.mean(0); u = np.linalg.norm(u, axis=1)*L; o.update(moved=float(np.sqrt((u**2).mean())), moved_max=float(u.max()))
    return o
if __name__ == '__main__':
    n = 4; g = np.stack(np.meshgrid(*[np.arange(n)]*3, indexing='ij'), -1).reshape(-1, 3); fcc = np.concatenate([(g+b)/n for b in ([0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5])]); o = order(fcc, 'cpu'); print('fcc: q6, Q6 (.575)', o['q6'], o['Q6'], 'q4 (.191)', o['q4'], 'Smax/N', o['Smax']/len(fcc)); o = order(np.random.default_rng(0).random((500, 3)), 'cpu'); print('random: q6, Q6', o['q6'], o['Q6'], 'mean S', np.mean(o['Sq'][8:]), 'Smax', o['Smax'])
