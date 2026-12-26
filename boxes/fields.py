"""Static inner fields of a stored medium of 512 particles (MEDIUM=rsa_0 in the environment: random positions; default shu35_0, stealthy) on the CPU: rebuild from the stored places and heights, check F, keep the field in the particles.
python fields.py build n          indicator maps of the shaped particles (obstacle problem with the stored heights) and of the equal spheres
python fields.py field n KIND DIRS   static solution at ratio 12, applied field along DIRS (012 = all three, needed for F); KIND tuned (shaped particles) | spheres"""
import os;os.environ['CPU']='1'
import sys,time,numpy as np,torch
torch.set_num_threads(4)
from exact import obst,solve,StatA,half,F64,pi
from sph import epsmap
O='../media/boxes/';t0=time.time();n=int(sys.argv[2]);z=np.load(O+f'512_{os.environ.get("MEDIUM","shu35_0")}_n{n}_M14.npz');x=torch.as_tensor(z['x']);h=torch.as_tensor(z['h']);N=len(x);L=N**(1/3);th=float(z['th']);M=int(z['M'])
if sys.argv[1]=='build':
    u=None
    if n%2==0:                                                  # start from the solution on half the grid (same heights), interpolated
        c=n//2;uc,_=solve(obst(x,L,c,h),L,th,None,1e-7,1500);print('coarse',time.time()-t0,flush=True)
        f=torch.fft.rfftn(uc,norm='forward');g=torch.zeros((n,n,n//2+1),dtype=f.dtype);m=c//2;g[:m,:m,:m]=f[:m,:m,:m];g[-m+1:,:m,:m]=f[-m+1:,:m,:m];g[:m,-m+1:,:m]=f[:m,-m+1:,:m];g[-m+1:,-m+1:,:m]=f[-m+1:,-m+1:,:m];u=torch.fft.irfftn(g,s=(n,)*3,norm='forward')
    u,s=solve(obst(x,L,n,h),L,th,u);a=(3*th/4/pi)**(1/3);b=epsmap(x.numpy(),L,a,.7*L/n,n,2.,'cpu')-1;np.savez_compressed(f'map_{n}.npz',tuned=s.numpy(),spheres=b.numpy());print('build',n,'fill',float(s.mean()),float(b.mean()),'range of the indicator',float(s.min()),float(s.max()),f'{time.time()-t0:.0f} s')
else:
    kind,D=sys.argv[3],[int(c) for c in sys.argv[4]];m=torch.as_tensor(np.load(f'map_{n}.npz')[kind]);S=StatA(m,12.,L);r=S.eps
    dev='cpu';e=torch.eye(3,dtype=F64)[D][:,:,None,None,None]*torch.ones_like(S.eps);b=-S.P(S.mul(e));X=torch.zeros_like(b);R=b.clone();p=R.clone();dot=lambda a,c:(a*c).sum((1,2,3,4),keepdim=True);rz=dot(R,R);r0=rz.clone();it=0
    while it<600 and float((rz/r0).max())>1e-7**2:
        q=S.P(S.mul(p));al=rz/dot(p,q);X+=al*p;R-=al*q;t=dot(R,R);p=R+(t/rz)*p;rz=t;it+=1
    E=e+X;print(kind,n,'iterations',it,f'{time.time()-t0:.0f} s',flush=True)
    if len(D)==3:                                                # F as in the program (exact.py, StatA.F)
        Dd=S.mul(E);T=Dd.mean((-3,-2,-1)).numpy();ee=np.trace(T)/3;H=half(M);i=torch.as_tensor(H%n);P=torch.fft.rfftn(Dd-E,dim=S.ax,norm='forward')[...,i[:,0],i[:,1],i[:,2]];U=torch.as_tensor(H/np.linalg.norm(H,axis=1)[:,None],dtype=P.dtype);l=torch.einsum('qa,faq->fq',U,P);C=(L**3*((P.abs()**2).sum((0,1))+(ee**2-1)*(l.abs()**2).sum(0))/3).numpy()/ee**2;print(kind,n,'eps %.6f F %.6e'%(ee,C.mean()),flush=True)
    np.savez_compressed(f'E_{kind}_{n}.npz',E=E.numpy().astype('f4'),dirs=D)
