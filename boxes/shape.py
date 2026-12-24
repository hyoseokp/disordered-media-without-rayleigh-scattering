"""Map of the shaped particles of a stored medium on a grid, from the positions x and the heights h (obstacle problem), on the CPU.
python shape.py MEDIUM.npz n OUT.npz      n = cells per edge of the cube; OUT: s = filled share of every cell (periodic, n x n x n), L = edge of the cube"""
import os,sys;os.environ['CPU']='1'
import numpy as np,torch
from exact import obst,solve,window
z=np.load(sys.argv[1]);n=int(sys.argv[2]);x=torch.as_tensor(z['x']);N=len(x);L=N**(1/3);M=int(z['M'])
s=solve(obst(x,L,n,torch.as_tensor(z['h'])),L,float(z['th']))[1];w=window(n,M);S=float((torch.fft.rfftn(s,norm='forward').abs()**2*w).sum()/w.sum()*L**3)
print(f'{N} particles, {n/L:.1f} cells per spacing, filled {float(s.mean()):.5f}, mean of V|s(Q)|^2 in the window {S:.1e} (grid of the file: n = {int(z["n"])})');np.savez_compressed(sys.argv[3],s=s.numpy().astype('f4'),L=L)
