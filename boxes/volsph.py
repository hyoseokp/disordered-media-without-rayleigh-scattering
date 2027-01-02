"""Control: spheres (no shaping) at the random positions whose radii remove the window part of the occupied volume; static F as for Table S3, on the CPU.
python volsph.py rsa_0 24 12     pattern, cells per spacing, permittivities -> line in out/adjusted_volumes.jsonl. The folder out/ has to exist."""
import os,sys,json,time;os.environ['CPU']='1';
import numpy as np,torch;torch.set_num_threads(2)
from exact import StatA,half,F64,pi
from scipy.spatial import cKDTree
tag,c=sys.argv[1],int(sys.argv[2]);L=8.;n=c*8;x=np.load(f'../media/boxes/512_{tag}.npy')%L;x[x>=L]=0;N=512;f0=.2;Q=half(14)*2*pi/L;q=np.linalg.norm(Q,axis=1);ph=np.exp(-1j*x@Q.T)
ff=lambda a:4*pi*(np.sin(np.outer(a,q))-np.outer(a,q)*np.cos(np.outer(a,q)))/q**3                 # N x Q, transform of a sphere
df=lambda a:4*pi*a[:,None]*np.sin(np.outer(a,q))/q
a=np.full(N,(3*f0/4/pi)**(1/3))
for it in range(40):
    z=(ff(a)*ph).sum(0);r=np.r_[z.real,z.imag,4/3*pi*(a**3).sum()-f0*N]
    if abs(r).max()<1e-11:break
    J=df(a)*ph;J=np.c_[J.real,J.imag,4*pi*a**2].T;a=a+np.linalg.lstsq(J,-r,rcond=None)[0]
V=a**3;d,j=cKDTree(x,boxsize=L).query(x,k=12);gap=(d[:,1:]-a[:,None]-a[j[:,1:]]).min();S=(abs(z)**2).mean()/N
print(tag,c,'it',it,'pairs',len(Q),'V|s|^2 %.1e'%S,'volume rms %.3f min %.2f max %.2f'%(V.std()/V.mean(),V.min()/V.mean(),V.max()/V.mean()),'smallest gap %.4f'%gap,flush=True)
def mp(a):
    h=L/n;w=.7*h;s=torch.zeros(n**3,dtype=F64);m=int((a.max()+4*w)/h)+2;g=torch.arange(-m,m+1);G=torch.stack(torch.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3);X=torch.as_tensor(x);A=torch.as_tensor(a);C=torch.round(X/h).long()
    for b in range(0,N,64):
        i=C[b:b+64,None]+G[None];v=.5*torch.erfc((torch.sqrt(((i*h-X[b:b+64,None])**2).sum(-1))-A[b:b+64,None])/w);j=i%n;s.index_add_(0,(j[...,0]*n*n+j[...,1]*n+j[...,2]).ravel(),v.ravel())
    return s.reshape(n,n,n).clamp_max(1.)
t=time.time()
for r in [eval(v) for v in sys.argv[3].split(',')]:
    o={k:StatA(mp(b),r,L).F(14)[:2] for k,b in (('equal',np.full(N,(3*f0/4/pi)**(1/3))),('adjusted',a))}
    l=dict(tag=tag,cells=c,ratio=r,equal=o['equal'][1],adjusted=o['adjusted'][1],eps=o['adjusted'][0],rms=V.std()/V.mean(),gap=gap);print(l,'%.0f s'%(time.time()-t),flush=True);open('out/adjusted_volumes.jsonl','a').write(json.dumps(l)+'\n')
