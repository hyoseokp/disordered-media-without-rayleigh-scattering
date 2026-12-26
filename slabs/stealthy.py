"""Stealthy positions for the identical spheres with a sharp surface in Fig. 4: python stealthy.py H SECONDS      cell 16 x 16 x H, density 1, window 3.1 (the window of the shaped particles), least distance .7256 (diameter of the spheres at volume fraction .2)
On the CPU, 800 spacings two hours with four threads. run_H.npy keeps the last state, from which a new start goes on; writes pat_ball_sh_H*.npz."""
import os,sys,time
import torch;torch.set_num_threads(4)
from pts import *
H=float(sys.argv[1]);B=(16.,16.,H);N=int(round(256*H));D=(6*.2/PI)**(1/3);e=Rule(B,N,3.1*(1+1e-9),0,D*1.0005,'cpu',w2=0,skin=.3);t=time.time()
print('N',N,'conditions/3N',2*e.M[0]/3/N,'diameter',D,flush=True)
sv=f'run_{H:g}.npy';x0=np.load(sv) if os.path.exists(sv) else np.random.default_rng(1100).random((N,3))*B
x,n,_=opt(e,x0,B,'cpu',float(sys.argv[2]),lambda:e.last[0]<1e-10*e.M[0] and e.last[2]<1e-12*N,sv,every=30)
np.savez(f'pat_ball_sh_H{H:g}.npz',x=x,B=B,h=np.zeros(N),rec=np.array([]),phi=.2,w=.1,K2=2.3509,ratio=np.array([12.]),ee=np.array([1.62726555]),F=np.array([0.00730529]))      # ee, F: static solution of the pattern with 800 spacings, 9 cells per spacing
print('done',n,e.last,'S mean in window',e.last[0]/e.M[0],'least distance',mind(x,np.array(B)),f'{time.time()-t:.0f}s')
