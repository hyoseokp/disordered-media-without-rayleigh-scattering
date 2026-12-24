"""Dressed stealthy patterns in a box Lx x Ly x Lz (any size): spheres with a Gaussian edge are written straight onto the grid, all Fourier work by FFT.
Medium eps = 1 + (ratio-1) s(r). J = 1/2 sum over 0 < |Q| <= K2 and three uniform applied fields of |D(Q)|^2 + es^2 |E(Q)|^2 (static, all orders in the contrast), exact adjoint gradient.
The same class makes ordinary stealthy patterns (J = 1/2 sum over 0 < |Q| <= K of |s(Q)/f(Q)|^2)."""
import os,sys,json,time,argparse
import numpy as np,torch
from scipy.optimize import minimize
from scipy.spatial import cKDTree
F8=torch.float64;PI=np.pi
def prof(r,a,w):
    """ball of radius a convolved with exp(-r^2/w^2), and its radial derivative"""
    r=r.clamp_min(1e-6);m,p=torch.exp(-((r-a)/w)**2),torch.exp(-((r+a)/w)**2);c=w/(2*PI**.5);s=.5*(torch.erf((a+r)/w)+torch.erf((a-r)/w))-c/r*(m-p);return s,-(a/(w*PI**.5))/r*(m+p)+c/r**2*(m-p)
class Box:
    def __init__(s,B,n,phi,w,dev,shift=(0,0,0)):
        s.B,s.n,s.phi,s.w,s.dev=np.array(B,float),tuple(int(v) for v in n),phi,w,dev;s.a=(3*phi/4/PI)**(1/3);s.dx=s.B/np.array(s.n);s.V=float(s.B.prod());R=int(np.ceil((s.a+2.6*w)/s.dx.min()))+1;o=torch.arange(-R,R+1,device=dev);O=torch.stack(torch.meshgrid(o,o,o,indexing='ij'),-1).reshape(-1,3)
        k=(O.to(F8)*torch.as_tensor(s.dx,device=dev)).norm(dim=1)<s.a+2.6*w+s.dx.max()*.9;s.O=O[k];s.tn=torch.tensor(s.n,device=dev);s.st=torch.tensor([s.n[1]*s.n[2],s.n[2],1],device=dev);s.td=torch.as_tensor(s.dx,device=dev);s.sh=torch.tensor(shift,device=dev,dtype=F8);s.ch=max(1,int((6e7 if dev!='cpu' and torch.cuda.get_device_properties(0).total_memory>5e10 else 6e6)//len(s.O)))
    def _p(s,x):
        b=torch.round(x/s.td-s.sh);g=b[:,None]+s.O;d=(g+s.sh)*s.td-x[:,None];return ((g.long()%s.tn)*s.st).sum(-1),d
    def splat(s,x,dt=F8):
        out=torch.zeros(s.n[0]*s.n[1]*s.n[2],dtype=dt,device=s.dev)
        for q in x.split(s.ch):i,d=s._p(q);out.index_add_(0,i.view(-1),prof(d.norm(dim=-1),s.a,s.w)[0].view(-1).to(dt))
        return out.view(s.n)
    def gather(s,x,h):
        """d/dx_j of sum_r h(r) s(r)"""
        h=h.reshape(-1);o=[]
        for q in x.split(s.ch):i,d=s._p(q);r=d.norm(dim=-1);o.append(-((h[i]*prof(r,s.a,s.w)[1]/r.clamp_min(1e-6))[...,None]*d).sum(1))
        return torch.cat(o)
class Spec(Box):
    """Fourier tools on the half grid"""
    def __init__(s,*a,**k):
        super().__init__(*a,**k);g=[torch.fft.fftfreq(m,1/m,device=s.dev,dtype=F8)*2*PI/b for m,b in zip(s.n[:2],s.B[:2])]+[torch.arange(s.n[2]//2+1,device=s.dev,dtype=F8)*2*PI/s.B[2]]
        for i in range(3):g[i]=torch.where(g[i].abs()>PI/s.dx[i]*(1-1e-9),0.,g[i])
        s.gx,s.gy,s.gz=g[0][:,None,None],g[1][None,:,None],g[2][None,None,:];s.q2=s.gx**2+s.gy**2+s.gz**2;ny=torch.zeros_like(s.q2,dtype=torch.bool)
        for i in range(3):
            if s.n[i]%2==0:ny.index_fill_(i,torch.tensor([s.n[i]//2],device=s.dev),True)
        s.q2=torch.where(ny,1e9,s.q2);s.iq2=torch.where((s.q2>0)&~ny,1/s.q2.clamp_min(1e-30),0.);z=torch.arange(s.n[2]//2+1,device=s.dev);s.wz=torch.where((z==0)|(2*z==s.n[2]),1.,2.).to(F8);s.ax=(-3,-2,-1)
    F=lambda s,a:torch.fft.rfftn(a,dim=s.ax,norm='forward')
    I=lambda s,a:torch.fft.irfftn(a,s=s.n,dim=s.ax,norm='forward')
    def ball(s,K):
        m=(s.q2<=K*K*(1+1e-9))&(s.q2>0);return m,int((m*s.wz).sum())//2
    def core(s,x,D,A=10.):
        X=np.mod(x,s.B);X[X>=s.B]=0;p=cKDTree(X,boxsize=s.B).query_pairs(D,output_type='ndarray');g=np.zeros_like(x)
        if len(p)==0:return 0.,g
        d=X[p[:,0]]-X[p[:,1]];d-=np.round(d/s.B)*s.B;r=np.sqrt((d**2).sum(1))+1e-300;u=1-r/D;f=(-2*u/D/r)[:,None]*d;np.add.at(g,p[:,0],f);np.add.at(g,p[:,1],-f);return A*float((u**2).sum()),A*g
def stealthy(N,B,K,phi,seed,dev,tol=1e-19,maxit=6000,log=print):
    """ordinary stealthy pattern with hard cores, |Q| < K"""
    B=np.array(B,float);h=min(2.2/K,.22);n=[2*int(np.ceil(b/h/2)) for b in B];b=Spec(B,n,phi,1.3*float(max(B/np.array(n))),dev);m,M=b.ball(K*(1-1e-6));ff=b.F(b.splat(torch.zeros(1,3,dtype=F8,device=dev)))*1.;iff=torch.where(m,1/ff.abs().clamp_min(1e-12)**2,0.)/b.V**2*1.;D=(6*phi/PI)**(1/3)*1.0001;t=time.time();nf=[0]
    iff=iff*b.V**2
    def f(v):
        x=torch.as_tensor(v.reshape(-1,3),device=dev);S=b.F(b.splat(x));J=.5*float((S.abs()**2*iff*b.wz).sum())/N;g=b.gather(x,b.I(S*iff))/N/(b.n[0]*b.n[1]*b.n[2]);e,gc=b.core(v.reshape(-1,3),D);nf[0]+=1;return J+e,(g.cpu().numpy()+gc).ravel()
    v=(np.random.default_rng(1000+seed).random((N,3))*B).ravel()
    for _ in range(4):
        r=minimize(f,v,jac=True,method='L-BFGS-B',options=dict(maxiter=maxit,maxfun=2*maxit,maxcor=25,ftol=0,gtol=1e-300,maxls=40));v=r.x
        if r.fun<tol*M:break
    X=np.mod(v.reshape(-1,3),B);log(f'stealthy N={N} box {B} K={K:.3f} chi {M/3/N:.3f} grid {b.n} mean S {r.fun/M:.1e} evaluations {nf[0]} {time.time()-t:.0f}s',flush=True);return X
class Dress(Spec):
    def __init__(s,B,n,phi,w,ratio,K2,dev,tol=1e-8):
        super().__init__(B,n,phi,w,dev);s.ratio,s.tol=ratio,tol;s.m,s.M=s.ball(K2);b=(ratio-1)/(ratio+2);s.es=(1+2*phi*b)/(1-phi*b);s.psi=s.lam=None;s.it=0
    def grad(s,p):return torch.stack([s.I(1j*g*p) for g in (s.gx,s.gy,s.gz)],1)
    def div(s,v):return sum(1j*g*s.F(v[:,i]) for i,g in enumerate((s.gx,s.gy,s.gz)))
    def pcg(s,eps,b,x=None,mmax=300):
        dot=lambda a,c:((a.real*c.real+a.imag*c.imag)*s.wz).sum(s.ax).view(-1,1,1,1);A=lambda p:-s.div(eps*s.grad(p));b0=dot(b,b*s.iq2)
        if x is None:x=torch.zeros_like(b);r=b.clone()
        else:x=x.clone();r=b-A(x)
        z=r*s.iq2;p=z.clone();rz=dot(r,z)
        while s.it<10**9 and mmax and float((rz/b0).max())>s.tol**2:
            q=A(p);al=rz/dot(p,q);x+=al*p;r-=al*q;del q;z=r*s.iq2;t=dot(r,z);p=z+(t/rz)*p;rz=t;s.it+=1;mmax-=1
        return x
    def fields(s,x):
        eps=1+(s.ratio-1)*s.splat(x);e=torch.eye(3,dtype=F8,device=s.dev)[:,:,None,None,None];s.psi=s.pcg(eps,s.div(eps*e),s.psi);E=s.grad(s.psi)
        for i in range(3):E[i,i]+=1
        return eps,E
    def J(s,x,want=True):
        eps,E=s.fields(x);aD,aE=torch.zeros_like(E),torch.zeros_like(E) if want else None;J=0.
        for i in range(3):
            for v,a,c in ((eps*E[i],aD,1.),(E[i],aE,s.es**2)):
                q=s.F(v)*s.m;J+=.5*c*float((q.abs()**2*s.wz).sum())
                if want:a[i]=s.I(q)*(.5*c)
        if not want:return J,s.V*J/s.M/3/s.es**2
        s.lam=s.pcg(eps,s.div(eps*aD+aE),s.lam);h=2*(s.ratio-1)*(E*(aD.add_(s.grad(s.lam)))).sum((0,1));return J,s.gather(x,h)/(s.n[0]*s.n[1]*s.n[2])
    def opacity(s,J):return s.V*J/s.M/3/s.es**2
def dress(B,n,phi,w,ratio,K2,x0,dev,tmax=3600,goal=2e-6,log=print,save=None,cor=25):
    d=Dress(B,n,phi,w,ratio,K2,dev);N=len(x0);D=(6*phi/PI)**(1/3)*1.0001;t=time.time();J0=d.J(torch.as_tensor(x0,device=dev))[0];log(f'dress N={N} box {d.B} grid {d.n} dx {d.dx} w={w} ratio={ratio} K2={K2:.3f} vectors {d.M} conditions/3N {18*d.M/3/N:.2f} start F {d.opacity(J0):.3e} cg {d.it} first evaluation {time.time()-t:.1f}s',flush=True);st=dict(nf=0,v=np.asarray(x0,float).ravel(),j=1.,e=0.)
    class Stop(Exception):pass
    def f(v):
        J,g=d.J(torch.as_tensor(v.reshape(-1,3),device=dev));e,gc=d.core(v.reshape(-1,3),D);st['nf']+=1;st['j'],st['e']=J/J0,e
        if st['nf']%25==0:log(f'  {st["nf"]} evaluations J/J0 {J/J0:.2e} core {e:.1e} cg/ev {d.it/st["nf"]:.0f} {time.time()-t:.0f}s',flush=True)
        return J/J0+e,(g.cpu().numpy()/J0+gc).ravel()
    def cb(v):
        st['v']=v.copy()
        if save and st['nf']%100<2:np.save(save,np.mod(v.reshape(-1,3),d.B))
        if time.time()-t>tmax or (st['j']<goal and st['e']<1e-9):raise Stop
    try:st['v']=minimize(f,st['v'],jac=True,method='L-BFGS-B',callback=cb,options=dict(maxiter=10**5,maxfun=10**6,maxcor=cor,ftol=0,gtol=1e-300,maxls=40)).x
    except Stop:pass
    X=np.mod(st['v'].reshape(-1,3),d.B);J=d.J(torch.as_tensor(X,device=dev),False)[0];X[X>=d.B]=0;dm=cKDTree(X,boxsize=d.B).query(X,k=2)[0][:,1].min();log(f'  end J/J0 {J/J0:.2e} F {d.opacity(J0):.3e} -> {d.opacity(J):.3e} dmin {dm:.4f} (D {D:.4f}) {st["nf"]} evaluations {time.time()-t:.0f}s',flush=True);return X,dict(F0=d.opacity(J0),F=d.opacity(J),dmin=float(dm),nf=st['nf'],sec=time.time()-t)
if __name__=='__main__':
    dev=sys.argv[1];torch.manual_seed(0);B=np.array([4.,4.,6.]);N=96;n=(24,24,36);x=torch.rand(N,3,dtype=F8,device=dev)*torch.as_tensor(B,device=dev);d=Dress(B,n,.2,.25,6.,2.4,dev,tol=1e-12);J,g=d.J(x);u=torch.randn_like(x);h=1e-5;print('J',J,'gradient',float((g*u).sum()),'difference',(d.J(x+h*u,False)[0]-d.J(x-h*u,False)[0])/2/h,flush=True)
    from dressed import Dressed;L=4.;B=[4.]*3;y=torch.rand(64,3,dtype=F8,device=dev);a=Dressed(64,3,.2,6.,.25,32,.7,dev,tol=1e-12);b=Dress(B,(32,)*3,.2,.25,6.,2*PI/L*3**.5,dev,tol=1e-12);print('against the first code: opacity',a.opacity(a.J(y)[0]),b.J(y*4,False)[1],flush=True)
    X=stealthy(96,[4.,4.,6.],3.5,.2,0,dev);X2,i=dress([4.,4.,6.],(24,24,36),.2,.25,6.,2.4,X,dev,tmax=8);print(i)
