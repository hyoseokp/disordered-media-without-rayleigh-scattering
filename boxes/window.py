"""Largest window for positions with and without a smallest distance: density of the indicator in the window before and after 40 corrections, 125 particles, on the CPU.
python window.py rsa 5 | free 5 | free 2     rsa: random sequential addition with .83a, free: uncorrelated points; second number: window |n|^2 <= M"""
import os,sys;os.environ['CPU']='1';
import numpy as np,torch;torch.set_num_threads(1)
from exact import tune,half,pi
mode,M=sys.argv[1],int(sys.argv[2])
for sd in (0,1):
    g=np.random.default_rng(sd);L=5.;x=np.zeros((0,3));d=.83 if mode=='rsa' else 0.
    while len(x)<125:
        p=g.random(3)*L;q=x-p;q-=L*np.round(q/L)
        if not len(x) or (q**2).sum(1).min()>=d*d:x=np.r_[x,p[None]]
    K=2*pi/L*min(k for k in (half(4*M)**2).sum(1) if k>M)**.5
    h,s,rec=tune(torch.as_tensor(x),L,60,M,.2,40);print(mode,'seed',sd,'K %.2f'%K,'%.1e -> %.1e'%(rec[0],rec[-1]),flush=True)
