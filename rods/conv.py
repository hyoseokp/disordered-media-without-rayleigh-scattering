"""Convergence of the 500-rod media: the stored contours (M = 16, nt = 96) are refined with M orders and nt points, tuned again and stored as OUT.
python conv.py IN.npz OUT.npz M nt"""
from uni import *
a = sys.argv; z = np.load(a[1]); M, nt = int(a[3]), int(a[4]); r = z["r"]; n0 = r.shape[1]; f = np.fft.rfft(r)/n0; f[:, -1] = 0; g = np.zeros((len(r), nt//2+1), complex); g[:, :min(f.shape[1], g.shape[1])] = f[:, :g.shape[1]]; r2 = np.fft.irfft(g*nt, nt); L, KW = float(z["L"]), float(z["KW"]); ap = abs(z["V"].std()) > 1e-9
x, V, r3, h, err = tune(z["x0"] if ap else z["x"], z["V"].copy(), L, KW, "apex" if ap else "places", M, nt, .3, 6, 1e-22, start=(z["x"], r2), tol=1e-11); w = np.fft.rfft(r3)/nt; k = min(n0//2, nt//2); w0 = np.fft.rfft(r)/n0
print("change of the contours (rms, largest) %.1e %.1e, of the centroids %.1e, of the areas %.1e" % ((abs(w[:, :k]-w0[:, :k])**2).sum(1).mean()**.5, np.sqrt((abs(w[:, :k]-w0[:, :k])**2).sum(1)).max(), abs(x-z["x"]).max(), abs(V-z["V"]).max()/V.mean())); np.savez(a[2], x=x, V=V, r=r3, L=L, fill=z["fill"], KW=KW, hist=h, err=err, x0=z["x0"])
