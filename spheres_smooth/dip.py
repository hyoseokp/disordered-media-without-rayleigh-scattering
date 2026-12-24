"""Point dipoles in a periodic cube (unit density): dipole-field tensors t_i = sum_j T(r_i-r_j), dense interaction matrix, patterns made from the rule
S(Q) = 0 for |Q| <= Ka and sum_i t_i exp(-iQ r_i) = 0 for |Q| <= Kb.   T_ab(r) = (3 r_a r_b - r^2 d_ab)/(4 pi r^5), Ewald sums, mean field = applied field."""
from med import *
from gen_shu import *
IJ=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2));MU=(1.,1.,1.,2.,2.,2.)
class Ew:
    """Ewald sum of the periodic dipole tensor"""
    def __init__(s,N,dev='cpu',eps=1e-9):
        s.N,s.L,s.dev=N,N**(1/3),dev;c=np.sqrt(-np.log(eps));s.rc=.48*s.L;s.al=c/s.rc;m=int(np.ceil(2*s.al*c*s.L/2/np.pi));s.ng=2*m+1;s.fr=torch.arange(-m,m+1,device=dev,dtype=torch.float64);g=2*np.pi/s.L*s.fr
        G=torch.stack(torch.meshgrid(g,g,g[m:],indexing='ij'));q2=(G**2).sum(0);z=torch.where(torch.arange(m+1,device=dev)==0,1.,2.);w=torch.where(q2>0,-torch.exp(-q2/4/s.al**2)/torch.where(q2>0,q2,1.),0.)*z/s.L**3;w[q2>4*s.al**2*c**2*1.0001]=0;s.G,s.w,s.m=G,w,m
        s.self=s.al**3/np.pi**1.5/3;s.x0=None
    def pairs(s,x):
        X=x.detach().cpu().numpy();skin=.03*s.L
        if s.x0 is None or np.abs((X-s.x0)-np.round(X-s.x0)).max()*s.L>skin/2/3**.5*.5:
            Y=X%1.;Y[Y>=1]=0;s.p=torch.as_tensor(cKDTree(Y,boxsize=1.).query_pairs(min(s.rc+skin/2,.4999*s.L)/s.L,output_type='ndarray'),device=s.dev);s.x0=X.copy()
        return s.p
    def phase(s,x):
        ph=-2*np.pi*x[:,:,None]*s.fr;return torch.complex(torch.cos(ph),torch.sin(ph))
    def t(s,x):
        """t_i, six components (xx,yy,zz,xy,xz,yz), trace = 1 for every particle"""
        t=s.phase(x);N=len(x);tz=t[:,2,s.m:];xy=(t[:,0,:,None]*t[:,1,None,:]).reshape(N,-1);rho=xy.T@tz;E=[]
        for i,j in IJ:E.append(((xy.conj()@((s.w*s.G[i]*s.G[j]).reshape(-1,s.m+1)*rho))*tz.conj()).sum(1).real+(s.self if i==j else 0.))
        p=s.pairs(x);d=x[p[:,0]]-x[p[:,1]];d=(d-torch.round(d))*s.L;r2=(d**2).sum(1);r=torch.sqrt(r2);a=s.al;e=2*a/np.sqrt(np.pi)*torch.exp(-(a*r)**2);f=torch.erfc(a*r)
        g1=(-f/r-e)/r2/4/np.pi;g2=(3*f/r+3*e+2*a**2*r2*e)/r2**2/4/np.pi;S=torch.stack([g2*d[:,i]*d[:,j]+(g1 if i==j else 0) for i,j in IJ])
        return torch.stack(E).index_add(1,p[:,0],S).index_add(1,p[:,1],S)
    def dense(s,x):
        """T as a matrix (3N,3N), self-image term included"""
        x=torch.as_tensor(x,device=s.dev,dtype=torch.float64);N=len(x);t=s.phase(x);k=s.w.abs()>0;I=k.nonzero();U=t[:,0,I[:,0]]*t[:,1,I[:,1]]*t[:,2,I[:,2]+s.m];w=s.w[k];G=s.G[:,k];T=torch.zeros(N,3,N,3,dtype=torch.float64,device=s.dev);Ur,Ui=U.real,U.imag
        d=x[:,None]-x[None];d=(d-torch.round(d))*s.L;r2=(d**2).sum(-1);r2.fill_diagonal_(1.);r=torch.sqrt(r2);a=s.al;e=2*a/np.sqrt(np.pi)*torch.exp(-(a*r)**2);f=torch.erfc(a*r);g1=(-f/r-e)/r2/4/np.pi;g2=(3*f/r+3*e+2*a**2*r2*e)/r2**2/4/np.pi;g1.fill_diagonal_(0.);g2.fill_diagonal_(0.)
        for i,j in IJ:
            c=w*G[i]*G[j];M=(Ur*c)@Ur.T+(Ui*c)@Ui.T+g2*d[...,i]*d[...,j]
            if i==j:M=M+g1;M.diagonal().add_(s.self)
            T[:,i,:,j]=M;T[:,j,:,i]=M
        return T.reshape(3*N,3*N)
class Rule(Energy):
    """E = sum_{|Q|<=Ka}|rho|^2/N + w2 sum_{|Q|<=Kb}|traceless t(Q)|^2/N + core"""
    def __init__(s,N,n2a,n2b,D,w2=20.,dev='cpu',A=10.,eps=1e-9):
        super().__init__(N,n2a,D,A,dev);s.ew=Ew(N,dev,eps);s.w2=w2;s.Q=torch.as_tensor(half_ball(n2b),device=dev,dtype=torch.float64);s.mu=torch.tensor(MU,device=dev,dtype=torch.float64)[:,None]
    def tq(s,x):
        t=s.ew.t(x);t=t-torch.tensor([1/3]*3+[0.]*3,device=s.dev,dtype=torch.float64)[:,None];ph=-2*np.pi*(x@s.Q.T);return torch.complex(t@torch.cos(ph),t@torch.sin(ph)),t
    def second(s,x):A,t=s.tq(x);return (s.mu*(A.real**2+A.imag**2)).sum()/s.N
    def __call__(s,v):
        X=v.reshape(-1,3);x=torch.tensor(X,device=s.dev);E,g=s.stealth(x);y=x.clone().requires_grad_(True);e2=s.second(y);(s.w2*e2).backward();e2=float(e2.detach());e3,g3=s.core(X);s.last=(E,e2,e3);return E+s.w2*e2+e3,((g+y.grad).cpu().numpy()+g3).ravel()
def make2(N,n2a,n2b,D,seed,x0=None,dev='cpu',w2=20.,tol=1e-20,tmax=600,it=4000,log=print):
    """pattern from the second-order rule; x0 = start (default: random numbers)"""
    t=time.time();en=Rule(N,n2a,n2b,D,w2,dev);x=np.random.default_rng(seed).random((N,3)) if x0 is None else np.asarray(x0,float);v=x.ravel();en(v);e0=en.last;keep=[v];nf=0
    class Stop(Exception):pass
    def cb(z):
        if time.time()-t>tmax or sum(en.last)<tol:raise Stop
    def f(z):
        nonlocal nf
        nf+=1;keep[0]=z.copy();return en(z)
    for r in range(6):
        try:v=minimize(f,v,jac=True,method='L-BFGS-B',callback=cb,options=dict(maxiter=it,maxfun=2*it,maxcor=40,ftol=0,gtol=1e-300,maxls=40)).x
        except Stop:v=keep[0];break
    en(v);X=v.reshape(-1,3)%1.;X[X>=1]=0;dm=cKDTree(X,boxsize=1.).query(X,k=2)[0][:,1].min()*en.L
    log(f'N={N} n2a={n2a} n2b={n2b} conditions/3N {(2*en.M+10*len(en.Q))/3/N:.3f} start {e0[0]:.2e} {e0[1]:.2e} end density {en.last[0]:.2e} tensor {en.last[1]:.2e} core {en.last[2]:.1e} dmin {dm:.4f} (D {D:.4f}) {nf} evaluations {time.time()-t:.0f}s',flush=True)
    return dict(x=X,n2a=n2a,n2b=n2b,E=np.array(en.last),E0=np.array(e0),dmin=dm,nf=nf,sec=time.time()-t)
if __name__=='__main__':
    N=216;x=np.random.default_rng(1).random((N,3));X=torch.tensor(x)
    for e in (1e-7,1e-9,1e-11):
        w=Ew(N,'cpu',e);t0=time.time();t=w.t(X);t1=time.time();T=w.dense(x);print(e,w.ng,'t trace',float((t[:3].sum(0)-1).abs().max()),'t',t[:,0].numpy(),f'{t1-t0:.3f}s dense {time.time()-t1:.3f}s','dense-t',float((T.reshape(N,3,N,3).sum(2)[:,[i for i,j in IJ],[j for i,j in IJ]].T-t).abs().max()))
    en=Rule(N,9,4,.7);v=x.ravel();f,g=en(v);u=np.random.default_rng(0).normal(size=3*N);h=1e-6;print('gradient',(en(v+h*u)[0]-en(v-h*u)[0])/2/h,g@u);t0=time.time();[en(v) for _ in range(5)];print('per evaluation',(time.time()-t0)/5)
