"""Point patterns of 1e5 and more particles at density 1 in a box L x L x H: random, stealthy, and the rule for identical spheres,
sum_i exp(-iQ r_i) = 0 for 0 < |Q| <= Ka and sum_i tau_i exp(-iQ r_i) = 0 for 0 < |Q| <= Kb, tau_i = dipole field tensor of the neighbours."""
import time,numpy as np,torch
from scipy.spatial import cKDTree
F8=torch.float64;PI=np.pi;IJ=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2));MU=(1.,1.,1.,2.,2.,2.)
def rsa(N,B,D,seed):
    """random hard spheres, added at random about N/50 at a time; of two new ones that overlap the later one goes"""
    rng=np.random.default_rng(seed);x=np.empty((0,3));q=1.
    while len(x)<N:
        m=int((N//50+20)/q);y=rng.random((m,3))*B
        if len(x):y=y[np.isinf(cKDTree(x,boxsize=B).query(y,distance_upper_bound=D)[0])]
        p=cKDTree(y,boxsize=B).query_pairs(D,output_type='ndarray') if len(y) else [];y=np.delete(y,np.unique(p.max(1)),0) if len(p) else y;q=max(len(y)/m,.01);x=np.r_[x,y]
    return x[:N]
class Rule:
    """E = (1/N)[sum |rho(Q)|^2 + w2 sum mu_ab |tau_ab(Q)|^2] over +-Q pairs + A sum (1-r/D)^2. Sums over Q are done exactly as matrix products (lateral part) x (z part).
    tau = short-range part of an Ewald sum; the smooth rest is made of rho(G) exp(-G^2/4al^2) with |G| > Ka once the density is silent, and is left out."""
    def __init__(s,B,N,Ka,Kb,D,dev,w2=20.,A=10.,al=.75,rc=4.2,skin=.4):
        s.B,s.N,s.D,s.dev,s.w2,s.A,s.al,s.skin=np.array(B,float),N,D,dev,w2,A,al,skin;s.rc=rc if w2 else D;s.b=torch.as_tensor(s.B,device=dev);s.x0=None;s.mo=[s.modes(K) for K in ([Ka,Kb] if w2 else [Ka])];s.M=[int(round(float(q[0].sum()))) for q in s.mo]
    def modes(s,K):
        m,c=int(K*s.B[0]/2/PI),int(K*s.B[2]/2/PI);a=torch.arange(-m,m+1,device=s.dev,dtype=F8);i,j=torch.meshgrid(a,a,indexing='ij');g=2*PI/s.B[0];k=(i**2+j**2)*g*g<=K*K*(1+1e-9);i,j=i[k],j[k];gz=2*PI/s.B[2]*torch.arange(c+1,device=s.dev,dtype=F8);q2=((i**2+j**2)*g*g)[:,None]+gz**2
        return ((q2<=K*K*(1+1e-9))&(q2>0))*torch.where(gz>0,1.,.5).to(F8),i*g,j*g,gz,(i+m).long(),(j+m).long(),g*a      # weight .5 at Q_z = 0, where both Q and -Q are in the list
    def phase(s,x,q):
        e=lambda p:torch.complex(torch.cos(p),-torch.sin(p));u=e(x[:,:1]*q[6]);v=e(x[:,1:2]*q[6]);return u[:,q[4]]*v[:,q[5]],e(x[:,2:]*q[3])
    def pairs(s,x):
        """pairs closer than rc + skin, found slice by slice along z, kept until a particle has moved skin/2"""
        if s.x0 is None or float((x-s.x0).norm(dim=1).max())>s.skin/2:
            rc=s.rc+s.skin;X=torch.remainder(x,s.b);o=torch.argsort(X[:,2]);y=X[o];h=y[:,2]<rc;y2=torch.cat([y,y[h]+torch.tensor([0,0,s.B[2]],device=s.dev)]);o2=torch.cat([o,o[h]]);z=y2[:,2].contiguous();P=[];n=torch.arange(len(z),device=s.dev);c=512
            for a in range(0,s.N,c):
                e=min(a+c,s.N);f=int(torch.searchsorted(z,z[e-1]+rc));d=y[a:e,None]-y2[None,a:f];d[...,:2]-=torch.round(d[...,:2]/s.b[:2])*s.b[:2];i,j=torch.nonzero(((d**2).sum(-1)<rc*rc)&(n[None,a:f]>n[a:e,None]),as_tuple=True);P.append(torch.stack([o[a+i],o2[a+j]]))
            s.p=torch.cat(P,1);s.x0=x.clone()
        return s.p.split(20000000,1)
    def dist(s,x,p):d=x[p[0]]-x[p[1]];d-=torch.round(d/s.b)*s.b;return d,d.norm(dim=1)
    def tau(s,x):
        t=torch.zeros(s.N,6,dtype=F8,device=s.dev);t[:,:3]=s.al**3/PI**1.5/3-1/3;a=s.al
        for p in s.pairs(x):
            d,r=s.dist(x,p);f=torch.erfc(a*r);e=2*a/PI**.5*torch.exp(-(a*r)**2);g1=(-f/r-e)/r**2/4/PI;g2=(3*f/r+3*e+2*a*a*r*r*e)/r**4/4/PI;S=torch.stack([g2*d[:,i]*d[:,j]+(g1 if i==j else 0) for i,j in IJ],1);t.index_add_(0,p[0],S);t.index_add_(0,p[1],S)
        return t
    def __call__(s,x):
        """energy, gradient; s.last = density, tensor and core parts"""
        N=s.N;q=s.mo[0];U,W=s.phase(x,q);R=U.T@W;M=(2/N)*q[0]*R.conj();e1=float((q[0]*(R.real**2+R.imag**2)).sum())/N;Y=(U*(W@M.T)).imag;g=torch.stack([Y@q[1],Y@q[2],(U*(W@(M*q[3]).T)).imag.sum(1)],1);del U,W,Y;e2=e3=0.
        if s.w2:
            t=s.tau(x);q=s.mo[1];U,W=s.phase(x,q);L=torch.zeros_like(t)
            for m in range(6):
                R=(U*t[:,m:m+1]).T@W;c=MU[m]*s.w2;e2+=MU[m]*float((q[0]*(R.real**2+R.imag**2)).sum())/N;M=(2*c/N)*q[0]*R.conj();Y=U*(W@M.T);L[:,m]=Y.real.sum(1);Y=Y.imag;g+=t[:,m:m+1]*torch.stack([Y@q[1],Y@q[2],(U*(W@(M*q[3]).T)).imag.sum(1)],1)
            del U,W,Y
            for p in s.pairs(x):
                d,r=s.dist(x,p);a=s.al;f=torch.erfc(a*r);e=2*a/PI**.5*torch.exp(-(a*r)**2);g2=(3*f/r+3*e+2*a*a*r*r*e)/r**4/4/PI;g3=(15*f/r**3+15*e/r**2+10*a*a*e+4*a**4*r*r*e)/r**4/4/PI;l=L[p[0]]+L[p[1]]
                m=torch.stack([l[:,0]*d[:,0]+.5*(l[:,3]*d[:,1]+l[:,4]*d[:,2]),l[:,1]*d[:,1]+.5*(l[:,3]*d[:,0]+l[:,5]*d[:,2]),l[:,2]*d[:,2]+.5*(l[:,4]*d[:,0]+l[:,5]*d[:,1])],1);v=(g2*l[:,:3].sum(1)-g3*(m*d).sum(1))[:,None]*d+2*g2[:,None]*m;g.index_add_(0,p[0],v);g.index_add_(0,p[1],-v)
        e3,v=s.core(x);s.last=(e1,e2,e3);return e1+s.w2*e2+e3,g+v
    def core(s,x):
        """A sum (1-r/D)^2 over the pairs closer than D, and its gradient"""
        g=torch.zeros_like(x);E=0.
        for p in s.pairs(x):d,r=s.dist(x,p);k=r<s.D;r=r[k];u=1-r/s.D;E+=s.A*float((u*u).sum());v=(-2*s.A*u/s.D/r)[:,None]*d[k];g.index_add_(0,p[0][k],v);g.index_add_(0,p[1][k],-v)
        return E,g
def mind(x,B):y=np.mod(x,B);y[y>=B]=0;return float(cKDTree(y,boxsize=B).query(y,k=2)[0][:,1].min())
def opt(fun,x0,B,dev,tmax,done,save,log=print,it=20,hist=30,every=120):
    """L-BFGS on the device. fun(x) = energy, gradient; done() ends it; the present pattern is written to save every 'every' seconds, so a cut leaves a usable one"""
    t=ts=time.time();x=torch.as_tensor(np.asarray(x0,float),device=dev).clone();n=0;B=np.array(B,float);o=torch.optim.LBFGS([x],max_iter=it,history_size=hist,tolerance_grad=0,tolerance_change=0,line_search_fn='strong_wolfe')
    def f():nonlocal n;n+=1;E,x.grad=fun(x);return E
    while 1:
        o.step(f);z=time.time()
        if z-ts>every:ts=z;log(f'  {n} evaluations {z-t:.0f}s parts {" ".join(f"{q:.2e}" for q in fun.last)}',flush=True);np.save(save,np.mod(x.cpu().numpy(),B))
        if done() or z-t>tmax:break
    y=np.mod(x.cpu().numpy(),B);y[y>=B]=0;return y,n,time.time()-t
