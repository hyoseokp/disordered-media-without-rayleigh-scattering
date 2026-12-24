"""Fabrication errors of a uniform-field medium: after the design every particle is scaled about its centre by 1 + v g_i and shifted by a random vector of rms length u; static F and all-order waves against the formulas for independent errors.
python errors.py MEDIUM.npz V/U,V/U,.. RATIOS K/KW,.. DRAWS      MEDIUM.npz stored by exact.py (n and M are read from it)"""
import sys,time
from exact import *
from scipy.ndimage import map_coordinates
t0=time.time();d=np.load(sys.argv[1]);x=d['x'];N=len(x);L=N**(1/3);n=int(d['n']);M=int(d['M']);th=float(d['th']);X=torch.as_tensor(x,device=dev);s0=solve(obst(X,L,n,torch.as_tensor(d['h'],device=dev)),L,th)[1];KW=2*pi/L*min(k for k in (half(4*M)**2).sum(1) if k>M)**.5;c=d['centre']+x
rs,ks=[[float(v) for v in a.split(',')] for a in sys.argv[3:5]];G=np.stack(np.meshgrid(*[np.arange(n)]*3,indexing='ij'),-1).reshape(-1,3)*(L/n);nr=cKDTree(c%L,boxsize=L).query(G)[1];e=G-c[nr];e-=L*np.round(e/L);sn=s0.cpu().numpy();h=half(M)*2*pi/L;base={}
S0=lambda s:float((torch.fft.rfftn(s,norm='forward').abs()**2*window(n,M)).sum()/window(n,M).sum()*L**3);print(f'{sys.argv[1]} N={N} fill {s0.mean():.4f} KW {KW:.3f} density in the window {S0(s0):.1e}',flush=True)
for sd in range(int(sys.argv[5])):
    g=np.random.default_rng(50+sd);a=g.normal(size=N);b=g.normal(size=(N,3))/3**.5
    for vu in ['0/0']*(sd==0)+sys.argv[2].split(','):
        v,u=map(float,vu.split('/'));s=torch.as_tensor(map_coordinates(sn,((c[nr]+(e-u*b[nr])/(1+v*a[nr])[:,None])*n/L).T,order=1,mode='grid-wrap').reshape(n,n,n),device=dev);q=abs(np.exp(-1j*h@c.T)@a)**2/N;p=(abs(np.exp(-1j*h@c.T)*(h@b.T)@np.ones(N))**2/N).mean()
        for r in rs:
            be=(r-1)/(r+2);eg=1+3*th*be/(1-th*be);de=9*th*be/(1-th*be)**2;F=StatA(s,r,L).F(M)[1];base.setdefault(r,F);f=v**2*(de/eg)**2*q.mean()+u**2*(de/3/eg)**2*p;print(f'draw {sd} v={v:g} u={u:g} r={r:g}: static F {F:.2e} added/formula for this draw {(F-base[r])/f if f else 0:.2f} {time.time()-t0:.0f}s',flush=True)
            for k in ks:
                w=wave(s,r,L,th,k*KW,2,.3 if r>8 else 0.);base.setdefault((r,k),w['inv_kl']);kk=k*KW;f=kk**3*v**2*(de/eg)**2/6/pi+kk**5*u**2*(de/3/eg)**2/9/pi;print(f'   wave k/KW={k:g}: 1/(kl) {w["inv_kl"]:.2e} added {w["inv_kl"]-base[r,k]:.2e} formula (average) {f:.2e} residual {w["res"]:.0e} {time.time()-t0:.0f}s',flush=True)
        torch.cuda.empty_cache()
