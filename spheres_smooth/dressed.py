"""Sphere patterns that answer a uniform field without any Fourier component at 0 < |Q| <= K2, to ALL orders in the contrast (dressed stealthy).
Medium: eps(r) = 1 + (ratio-1) s(r), s = spheres with a Gaussian edge of width w (isotropic, smooth, so the grid solution converges fast).
J = sum over Q and over three applied fields of |D(Q)|^2 + es^2 |E(Q)|^2; both vanish exactly when the long-wave light scattering amplitude vanishes. Gradient by the adjoint field.
python dressed.py --N 1000 --ratio 12 --n 80 --seeds 0:4 --out DIR"""
import os,sys,json,time,argparse
from med import *
from gen_shu import half_ball,pick_shell,Energy,shu
from scipy.optimize import minimize
from scipy.spatial import cKDTree
class Dressed(Energy):
    def __init__(s,N,n2b,phi,ratio,w,n,D,dev,A=10.,tol=1e-9):
        super().__init__(N,n2b,D,A,dev);L=s.L;s.g,s.ratio,s.tol,s.w,s.phi=n,ratio,tol,w,phi;G=gvec(n,L,dev);G=torch.where(G.abs()>np.pi*n/L*(1-1e-9),0.,G);q=torch.sqrt((G**2).sum(0));s.ff=sphere_ff(q,(3*phi/4/np.pi)**(1/3),w)/L**3
        if n%2==0:s.ff[n//2]=0;s.ff[:,n//2]=0;s.ff[:,:,n//2]=0
        s.G3=G;h=n//2+1;s.G=G[...,:h];q2=(s.G**2).sum(0);s.iq2=torch.where(q2>0,1/torch.where(q2>0,q2,1.),0.);z=torch.arange(h,device=dev);s.wz=torch.where((z==0)|(z==n//2),1.,2.).to(torch.float64)
        Q=half_ball(n2b);k=np.where((Q[:,2]<0)|((Q[:,2]==0)&((Q[:,1]<0)|((Q[:,1]==0)&(Q[:,0]<0)))));Q=Q.copy();Q[k]*=-1;s.Q=Q;s.qi=torch.as_tensor((Q%n)@np.array([n*h,h,1]),device=dev);R=Q[Q[:,2]==0];s.ri=torch.as_tensor((-R%n)@np.array([n*h,h,1]),device=dev);s.r0=torch.as_tensor(np.where(Q[:,2]==0)[0],device=dev);s.es=1+(ratio-1)*phi*3/(ratio+2)/(1-phi*(ratio-1)/(ratio+2));s.psi=s.lam=None;s.ax=(-3,-2,-1)
    F=lambda s,a:torch.fft.rfftn(a,dim=s.ax,norm='forward')
    I=lambda s,a:torch.fft.irfftn(a,s=(s.g,)*3,dim=s.ax,norm='forward')
    def sfield(s,x):return torch.fft.ifftn(rho_grid(x,s.g,s.dev)*s.ff,norm='forward').real
    def grad(s,p):return s.I(1j*s.G*p[:,None])
    def div(s,v):return (1j*s.G*s.F(v)).sum(1)
    def pcg(s,eps,b,x=None,mmax=500):
        """-div(eps grad x) = b in Fourier space, preconditioner 1/q^2, batch of right-hand sides"""
        dot=lambda a,c:((a.conj()*c).real*s.wz).sum(s.ax).view(-1,1,1,1);A=lambda p:-s.div(eps*s.grad(p));x=torch.zeros_like(b) if x is None else x.clone();r=b-A(x) if x.abs().max()>0 else b.clone();z=r*s.iq2;p=z.clone();rz=dot(r,z);b0=dot(b,b*s.iq2);n=0
        while n<mmax and float((rz/b0).max())>s.tol**2:
            q=A(p);al=rz/dot(p,q);x+=al*p;r-=al*q;z=r*s.iq2;t=dot(r,z);p=z+(t/rz)*p;rz=t;n+=1
        s.it=n;return x
    def fields(s,x):
        eps=1+(s.ratio-1)*s.sfield(x);e=torch.eye(3,dtype=torch.float64,device=s.dev)[:,:,None,None,None];s.psi=s.pcg(eps,s.div(eps*e),s.psi);E=e+s.grad(s.psi);return eps,E
    def amp(s,x):
        """D(Q), E(Q): arrays (3 fields, 3 components, Q)"""
        eps,E=s.fields(x);return eps,E,s.F(eps*E).reshape(3,3,-1)[:,:,s.qi],s.F(E).reshape(3,3,-1)[:,:,s.qi]
    def J(s,x):
        """objective and gradient with respect to the scaled coordinates x (N,3)"""
        eps,E,Dq,Eq=s.amp(x);J=float((Dq.abs()**2).sum()+s.es**2*(Eq.abs()**2).sum())
        def put(c):
            Z=torch.zeros(3,3,s.g*s.g*(s.g//2+1),dtype=torch.complex128,device=s.dev);Z[:,:,s.qi]=c/2;Z[:,:,s.ri]=c[:,:,s.r0].conj()/2;return s.I(Z.view(3,3,s.g,s.g,s.g//2+1))
        aD,aE=put(Dq),put(s.es**2*Eq);s.lam=s.pcg(eps,s.div(eps*aD+aE),s.lam);h=2*(s.ratio-1)*(E*(aD+s.grad(s.lam))).sum((0,1))
        H=torch.fft.fftn(h,norm='forward')*s.ff;X=x;f=freq(s.g,s.dev);ph=2*np.pi*X[:,:,None]*f;t=torch.complex(torch.cos(ph),torch.sin(ph));g=[]
        for c in range(3):
            B=(1j*s.G3[c]*H)@t[:,2].T;g.append(torch.einsum('abn,nb,na->n',B,t[:,1],t[:,0]).real*s.L)
        return J,torch.stack(g,1)
    def __call__(s,v):
        x=v.reshape(-1,3);J,g=s.J(torch.as_tensor(x,device=s.dev));e,gc=s.core(x);s.last=(J*s.sc,e);return J*s.sc+e,(g.cpu().numpy()*s.sc+gc).ravel()
    def opacity(s,J):
        """mean over Q of V |T|^2 / (3 es^2): the F of the long-wave law 1/(k l) = k^3 F/(6 pi)"""
        return s.L**3*J/len(s.Q)/3/s.es**2
def make(N,n2b,phi,ratio,w,n,seed,dev,x0=None,tmax=600,it=3000,goal=1e-6,log=print,chi=.198):
    D=(6*phi/np.pi)**(1/3)*1.0001;t=time.time()
    if x0 is None:x0=shu(N,pick_shell(N,chi),D,1000+seed,dev)[0]
    en=Dressed(N,n2b,phi,ratio,w,n,D,dev);J0=en.J(torch.as_tensor(x0,device=dev))[0];en.sc=1/J0;hist=[1.];v=np.asarray(x0,float).ravel();log(f'N={N} ratio={ratio} grid {n} w={w:.3f} Q {len(en.Q)} conditions/3N {18*len(en.Q)/3/N:.2f} K2={2*np.pi/en.L*np.sqrt(n2b+1):.3f} start F {en.opacity(J0):.3e} cg {en.it}',flush=True);nf=0
    class Stop(Exception):pass
    def cb(z):
        if time.time()-t>tmax or en.last[0]<goal and en.last[1]<1e-9:raise Stop
    keep=[v]
    def f(z):
        nonlocal nf
        nf+=1;keep[0]=z.copy();r=en(z)
        if nf%50==0:log(f'  {nf} evaluations: J/J0 {en.last[0]:.2e} core {en.last[1]:.1e} cg {en.it} {time.time()-t:.0f}s',flush=True)
        return r
    try:v=minimize(f,v,jac=True,method='L-BFGS-B',callback=cb,options=dict(maxiter=it,maxfun=2*it,maxcor=40,ftol=0,gtol=1e-300,maxls=40)).x
    except Stop:v=keep[0]
    en(v);J=en.last[0];X=v.reshape(-1,3)%1.;X[X>=1]=0;dm=cKDTree(X,boxsize=1.).query(X,k=2)[0][:,1].min()*en.L;log(f'  end: J/J0 {J:.2e} F {en.opacity(J*J0):.3e} core {en.last[1]:.1e} dmin {dm:.4f} (D {D:.4f}) {nf} evaluations {time.time()-t:.0f}s',flush=True)
    return dict(x=X,x0=x0,phi=phi,n2max=n2b,n2b=n2b,ratio=ratio,w=w,n=n,J=J,F0=en.opacity(J0),F=en.opacity(J*J0),dmin=dm,seed=seed,nf=nf,sec=time.time()-t)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--N',type=int,default=1000);ap.add_argument('--phi',type=float,default=.2);ap.add_argument('--ratio',type=float,default=12.);ap.add_argument('--n',type=int,default=80);ap.add_argument('--w',type=float,default=.12);ap.add_argument('--n2b',type=int,default=0);ap.add_argument('--frac',type=float,default=.75);ap.add_argument('--seeds',default='0:1');ap.add_argument('--tmax',type=float,default=600);ap.add_argument('--out',default='data');ap.add_argument('--dev',default='cuda');ap.add_argument('--start',default='');ap.add_argument('--check',action='store_true');a=ap.parse_args()
    n2b=a.n2b or max(m for m in range(1,400) if 18*len(half_ball(m))<=a.frac*3*a.N);os.makedirs(a.out,exist_ok=True)
    if a.check:
        rng=np.random.default_rng(0);x=rng.random((a.N,3));en=Dressed(a.N,n2b,a.phi,a.ratio,a.w,a.n,.7,a.dev,tol=1e-12);T=lambda y:torch.as_tensor(y,device=a.dev);J,g=en.J(T(x));u=rng.normal(size=x.shape);h=1e-5;print('J',J,'gradient',float((g.cpu().numpy()*u).sum()),'difference',(en.J(T(x+h*u))[0]-en.J(T(x-h*u))[0])/2/h,'cg',en.it);sys.exit()
    for sd in range(*map(int,a.seeds.split(':'))):
        x0=np.load(a.start.format(s=sd))['x'] if a.start else None;d=make(a.N,n2b,a.phi,a.ratio,a.w,a.n,sd,a.dev,x0,a.tmax);np.savez(f"{a.out}/dr{a.ratio:g}_N{a.N}_p{int(round(1000*a.phi))}_s{sd}.npz",**d)
