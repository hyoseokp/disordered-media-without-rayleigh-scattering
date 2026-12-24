"""Point dipoles, own code: stealthy and random patterns, static Ewald tensor, long-wave opacity F, free-space cluster solver.  python dip.py  runs the self-tests."""
import os
os.environ.setdefault("OMP_NUM_THREADS","2");os.environ.setdefault("MKL_NUM_THREADS","2")
import numpy as np,torch,math,time
from scipy.optimize import minimize
from scipy.spatial import cKDTree
torch.set_num_threads(2);pi=math.pi;F64=torch.float64
def alpha(r,phi):
    """static polarisability of a sphere of permittivity ratio r at fill phi, number density 1"""
    return 3*phi*(r-1)/(r+2)
def half(m):
    """integer vectors with 0<|n|^2<=m, one of each +- pair"""
    a=int(m**.5)+1;g=np.arange(-a,a+1);n=np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3);s=(n**2).sum(1);n=n[(s>0)&(s<=m)]
    return n[(n[:,2]>0)|((n[:,2]==0)&((n[:,1]>0)|((n[:,1]==0)&(n[:,0]>0))))]
def shell(N,chi):
    """largest m with number of pairs <= chi*3N"""
    m=1
    while len(half(m+1))<=chi*3*N+1e-9:m+=1
    return m
def core(x,L,D,A):
    """soft repulsion A*sum (1-r/D)^2 below D, value and gradient"""
    y=x%L;y[y>=L]=0;p=cKDTree(y,boxsize=L).query_pairs(D,output_type='ndarray')
    if len(p)==0:return 0.,np.zeros_like(x)
    d=y[p[:,0]]-y[p[:,1]];d-=L*np.round(d/L);r=np.sqrt((d**2).sum(1));u=1-r/D;g=np.zeros_like(x);t=(-2*A*u/D/r)[:,None]*d;np.add.at(g,p[:,0],t);np.add.at(g,p[:,1],-t);return A*(u**2).sum(),g
def shu(N,chi,D,seed,dev='cpu',m=None,it=4000):
    """stealthy pattern: sum_{q in window}|rho_q|^2/N = 0 plus soft core D. Returns x (N,3), m, mean S in the window, min distance"""
    L=N**(1/3);m=m or shell(N,chi);n=torch.as_tensor(half(m)*2*pi/L,dtype=F64,device=dev);rng=np.random.default_rng(seed);bs=max(1,int(4e6//N))
    def f(v):
        x=v.reshape(-1,3);X=torch.as_tensor(x,device=dev);E=0.;g=torch.zeros_like(X)
        for q in n.split(bs):
            ph=X@q.T;c,s=torch.cos(ph),torch.sin(ph);a,b=c.sum(0),s.sum(0);E+=float((a*a+b*b).sum());g+=2*(c*b-s*a)@q
        e,h=core(x,L,D,10.);return E/N+e,(g.cpu().numpy()/N+h).ravel()
    v=minimize(f,rng.random(3*N)*L,jac=True,method='L-BFGS-B',options=dict(maxiter=it,maxfun=2*it,maxcor=20,ftol=0,gtol=1e-13)).x;x=v.reshape(-1,3)%L;x[x>=L]=0
    e=core(x,L,D,10.)[0];S=(f(v)[0]-e)/len(n);dm=cKDTree(x,boxsize=L).query(x,k=2)[0][:,1].min();return x,m,S,dm
def rsa(N,D,seed):
    L=N**(1/3);rng=np.random.default_rng(seed);x=np.zeros((N,3));k=0
    while k<N:
        c=rng.random((256,3))*L
        for y in c:
            d=x[:k]-y;d-=L*np.round(d/L)
            if k==0 or (d**2).sum(1).min()>D*D:x[k]=y;k+=1
            if k==N:break
    return x
def ewald(X,L,tol=9.):
    """T(3N,3N): field at i from unit dipoles at j and all images (no self term), tin-foil: average field excluded. X tensor (N,3)"""
    N=len(X);dev=X.device;c=math.sqrt(tol);eta=2*c/L*1.0;V=L**3;gm=2*eta*c;m=int((gm*L/2/pi)**2);q=torch.as_tensor(half(m)*2*pi/L,dtype=F64,device=dev);q2=(q**2).sum(1);w=-2/V*torch.exp(-q2/4/eta**2)/q2
    ph=X@q.T;C,S=torch.cos(ph),torch.sin(ph);T=torch.zeros(N,3,N,3,dtype=F64,device=dev);out={}
    d=X[:,None]-X[None];d=d-L*torch.round(d/L);r2=(d**2).sum(-1)+torch.eye(N,dtype=F64,device=dev);r=torch.sqrt(r2);ex=torch.exp(-eta**2*r2)*2*eta/math.sqrt(pi);er=torch.erfc(eta*r);off=1-torch.eye(N,dtype=F64,device=dev)
    f1=-(er/r2+ex/r)/4/pi*off;f2=(2*er/r2/r+2*ex/r2+2*eta**2*ex)/4/pi*off;A=(f2-f1/r)/r2;B=f1/r;rows=[]
    for a in range(3):
        for b in range(a,3):
            u=w*q[:,a]*q[:,b];t=(C*u)@C.T+(S*u)@S.T+A*d[...,a]*d[...,b]
            if a==b:t=t+B+torch.eye(N,dtype=F64,device=dev)*eta**3/3/pi**1.5
            out[a,b]=out[b,a]=t
    return torch.cat([torch.cat([out[a,b] for b in range(3)],1) for a in range(3)],0)          # ordering: component first, then particle
def response(X,L,al,tol=9.):
    """dipoles for three unit macroscopic fields: (3 comp, N, 3 fields)"""
    N=len(X);T=ewald(X,L,tol);M=torch.eye(3*N,dtype=F64,device=X.device)/al-T if not torch.is_tensor(al) else torch.diag(1/al.repeat(3))-T;b=torch.zeros(3*N,3,dtype=F64,device=X.device)
    for a in range(3):b[a*N:(a+1)*N,a]=1
    return torch.linalg.solve(M,b).reshape(3,N,3)
def pq(X,L,p,m):
    """P(Q) = sum_j p_j exp(-iQ r_j)/V for the window |n|^2<=m : (3,3 fields,nQ) and the vectors n"""
    n=half(m);Q=torch.as_tensor(n*2*pi/L,dtype=F64,device=X.device);ph=X@Q.T;e=torch.complex(torch.cos(ph),-torch.sin(ph));return torch.einsum('anf,nq->afq',p.to(e.dtype),e)/L**3,n
def stat(x,L,al,m=0,dev='cpu'):
    """eps tensor of the box; opacity from Q=0 is left to the caller; C(Q) of opac() averaged over window shells"""
    X=torch.as_tensor(x,device=dev,dtype=F64);p=response(X,L,al);e=torch.eye(3,dtype=F64,device=dev)+p.sum(1)/L**3;out=[]
    if m:
        P,n=pq(X,L,p,m);c=opac(P,n,L,float(torch.trace(e))/3);s=(n**2).sum(1);out=[(int(k),float(c[s==k].mean())) for k in np.unique(s)]
    return e.cpu().numpy(),out
def opac(P,n,L,eb):
    """C(Q) = V sum over three fields of |D(Q) - eb E(Q)|^2 / 3 = V(|P_T|^2 + eb^2 |P_L|^2)/3, eb = permittivity of the medium around the fluctuation"""
    u=torch.as_tensor(n/np.linalg.norm(n,axis=1)[:,None],device=P.device,dtype=P.dtype);l=torch.einsum('qa,afq->fq',u,P);return (L**3*((P.abs()**2).sum((0,1))+(eb**2-1)*(l.abs()**2).sum(0))/3).cpu().numpy()
def Fbox(E):
    """V*<|d eps.e|^2>/eps^2 without the factor V, split in trace and traceless part, from a list of box tensors"""
    E=np.array(E);m=np.trace(E.mean(0))/3;d=E-m*np.eye(3);t=np.trace(d,axis1=1,axis2=2)/3;q=d-t[:,None,None]*np.eye(3);n=len(E);tr=(t-t.mean())**2*n/(n-1);tl=(q**2).sum((1,2))/3;return m,tr/m**2,tl/m**2
if __name__=='__main__':
    # 1 cubic lattice: Clausius-Mossotti; 2 Ewald independent of the splitting; 3 two dipoles in a large box
    L=4.;g=np.arange(4.);x=np.stack(np.meshgrid(g,g,g),-1).reshape(-1,3);a=.3;e,_=stat(x,L,a);print('sc lattice eps',np.diag(e),'Clausius-Mossotti',1+a/(1-a/3),'off-diagonal',abs(e-np.diag(np.diag(e))).max())
    X=torch.as_tensor(np.random.default_rng(0).random((20,3))*L);print('Ewald, change with splitting',float((ewald(X,L,16.)-ewald(X,L,25.)).abs().max()))
    X=torch.tensor([[0.,0,0],[.5,.3,.2]],dtype=F64);T=ewald(X,40.,30.);d=np.array([.5,.3,.2]);r=np.linalg.norm(d);t=(3*np.outer(d,d)/r**2-np.eye(3))/4/pi/r**3;print('two dipoles in a box of 40: max error',np.abs(np.array([[float(T[a*2,b*2+1]) for b in range(3)] for a in range(3)])-t).max(),'of',np.abs(t).max())
    for chi in (.1,.35):
        t=time.time();x,m,S,dm=shu(216,chi,.83,1);print(f'N=216 chi {chi}: shell {m} mean S {S:.1e} min distance {dm:.3f} {time.time()-t:.1f}s');t=time.time();e,o=stat(x,6.,.3,3);print(' eps',e.round(5).tolist(),'C(Q)',o,f'{time.time()-t:.1f}s')
