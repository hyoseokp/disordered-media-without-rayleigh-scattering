"""Stealthy positions with the window 3.1/a (the window of the shaped particles) and the least distance .83a, density 1, from random numbers:
python stealthy.py slab H SECONDS         cell 16 x 16 x H, identical spheres of Fig. 4 (H = 800) and of the test of the grid (H = 120); writes pat_ball_sh83_H*.npz
python stealthy.py thin H SECONDS         cell 12 x 12 x H, slabs of 48 and 96 spacings; writes sh83_L12_H*.npy
python stealthy.py box L SECONDS [SEED]   cube of edge L, Figs. 1 and 2 (L = 8 with the seeds 0 and 1, L = 12 with 0); writes N_sh83_SEED.npy
On the CPU, cubes seconds, thin slabs half a minute, 800 spacings about two hours with four threads. run_NAME.npy keeps the last state, from which a new start goes on."""
import os,sys,time
import torch;torch.set_num_threads(4)
from pts import *
kind,L,tmax=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]);sd=int(sys.argv[4]) if len(sys.argv)>4 else 0;B={'slab':(16.,16.,L),'thin':(12.,12.,L),'box':(L,)*3}[kind];N=int(round(np.prod(B)));D=.83;c,s={'slab':(1e-10,1100),'thin':(1e-12,83+int(L)),'box':(1e-24,1100+sd)}[kind];e=Rule(B,N,3.1*(1+1e-9),0,D*1.0005,'cpu',w2=0,skin=.3);t=time.time()
name={'slab':f'pat_ball_sh83_H{L:g}','thin':f'sh83_L12_H{L:g}','box':f'{N}_sh83_{sd}'}[kind];print('N',N,'conditions/3N',2*e.M[0]/3/N,'least distance',D,flush=True)
sv=f'run_{name}.npy';x0=np.load(sv) if os.path.exists(sv) else np.random.default_rng(s).random((N,3))*B
x,n,_=opt(e,x0,B,'cpu',tmax,lambda:e.last[0]<c*e.M[0] and e.last[2]<min(c,1e-12)*N,sv,every=30)
if kind=='slab':np.savez(name+'.npz',x=x,B=B,h=np.zeros(N),rec=np.array([]),phi=.2,w=.1,K2=2.3509,ratio=np.array([12.]),ee=np.array([1.58276]),F=np.array([1.2187e-3 if L==120 else np.nan]))      # ee, F: static solution of the pattern with 120 spacings, 12 cells per spacing (16 cells: 1.57561, 1.1318e-3); F was not calculated for other thicknesses
else:np.save(name+'.npy',np.asarray(x)%B[2] if kind=='box' else x)
print('done',n,e.last,'S mean in window',e.last[0]/e.M[0],'least distance',mind(x,np.array(B)),f'{time.time()-t:.0f}s')
