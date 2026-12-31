"""Particles whose inner field is uniform and the same in all of them (obstacle problem of Liu, James and Leo), at given places, tuned so that the indicator is stealthy: static response at many permittivity ratios and all-order waves, against equal spheres at the same places.
python exact.py OUT.jsonl PLACES.npy n M FILL STATIC_RATIOS WAVE_RATIOS K/KW,.. [NDIR]        M: window |n|^2 <= M, KW = first wave number outside
python exact.py check NAME       short test against stored numbers (NAME is only printed)
The folder out/ has to exist. CPU=1 in the environment: without a GPU. ONLY=spheres (or tuned, equal_heights): waves for this medium only. STATIC_RATIOS -: no static solution."""
import sys,os,json,time
import numpy as np,torch
from scipy.spatial import cKDTree
from sph import Stat,epsmap,half,F64,pi
from med import Medium
from tmat import Lip,mg,rand_dirs,pol_basis
torch.backends.cuda.matmul.allow_tf32=False;dev='cuda' if torch.cuda.is_available() and not os.environ.get('CPU') else 'cpu';ALL=slice(None)
def obst(x,L,n,h,R=.85):
    """obstacle max_i (h_i - |r-x_i|^2/2)"""
    d=L/n;P=torch.full((n**3,),-1e3,dtype=F64,device=dev);m=int(R/d)+1;g=torch.arange(-m,m+1,device=dev);G=torch.stack(torch.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3);c=torch.round(x/d).long();b_=max(1,int(4e6//len(G)))
    for b in range(0,len(x),b_):
        i=c[b:b+b_,None]+G[None];v=h[b:b+b_,None]-((i*d-x[b:b+b_,None])**2).sum(-1)/2;j=i%n;P.scatter_reduce_(0,(j[...,0]*n*n+j[...,1]*n+j[...,2]).ravel(),v.ravel(),'amax')
    return P.view(n,n,n)
def solve(P,L,th,u=None,tol=1e-9,mm=3000):
    """u >= P, Laplacian <= c0, equality in one of them at every point; returns u and the indicator (c0 - Laplacian u)/(c0+3)"""
    n=P.shape[0];d=L/n;c0=3*th/(1-th);u=P.clamp_min(-.35) if u is None else torch.maximum(u,P);g=torch.arange(n,device=dev);red=((g[:,None,None]+g[None,:,None]+g[None,None,:])%2==0);w=2/(1+2.2*d);nb=lambda u:sum(torch.roll(u,s,a) for a in range(3) for s in (1,-1))
    for i in range(mm):
        o=u if i%25==0 else None
        for c in (red,~red):u=torch.where(c,torch.maximum(u+w*((nb(u)-d*d*c0)/6-u),P),u)
        if o is not None and float((u-o).abs().max())<tol:break
    return u,(c0-(nb(u)-6*u)/d**2)/(c0+3)
def window(n,M):
    f=torch.fft.fftfreq(n,1/n,device=dev,dtype=F64);k=f[:,None,None]**2+f[None,:,None]**2+f[None,None,:n//2+1]**2;return (k>0)&(k<=M+1e-9)
def tune(x,L,n,M,th,it):
    """heights h_i -> h_i - (window part of u at x_i): removes the window part of the indicator, about a factor 2 per step in amplitude"""
    h=torch.zeros(len(x),dtype=F64,device=dev);W=window(n,M);u=None;rec=[];q=torch.round(x/(L/n)).long()%n
    for a in range(it+1):
        u,s=solve(obst(x,L,n,h),L,th,u);C=float((torch.fft.rfftn(s,norm='forward').abs()**2*W).sum()/W.sum()*L**3);rec.append(C)
        if a<it:U=torch.fft.irfftn(torch.fft.rfftn(u)*W,s=(n,)*3);h=h-U[q[:,0],q[:,1],q[:,2]]
    return h,s,rec
def shapes(s,x,L,n):
    """volume and half axes of the ellipsoid with the same second moments, for every particle"""
    i=torch.nonzero(s>1e-6);y=(i*L/n).cpu().numpy();X=x.cpu().numpy();t=cKDTree(X,boxsize=L).query(y%L)[1];w=s[i[:,0],i[:,1],i[:,2]].cpu().numpy();d=y-X[t];d-=L*np.round(d/L);N=len(X);V=np.bincount(t,w,N);c=np.stack([np.bincount(t,w*d[:,a],N) for a in range(3)],1)/V[:,None];e=d-c[t];M2=np.stack([np.bincount(t,w*e[:,a]*e[:,b],N) for a in range(3) for b in range(3)],1).reshape(N,3,3)/V[:,None,None];return V*(L/n)**3,np.sqrt(5*np.linalg.eigvalsh(M2)),c
def normal(m):
    """interface normal from central differences of the slightly smoothed map"""
    for a in range(3):m=(2*m+torch.roll(m,1,a)+torch.roll(m,-1,a))/4
    g=torch.stack([torch.roll(m,-1,a)-torch.roll(m,1,a) for a in range(3)]);l=torch.sqrt((g**2).sum(0));return torch.where(l>1e-9,g/l.clamp_min(1e-300),0.)
class StatA(Stat):
    """static solver with cut cells: harmonic mean of the permittivity along the normal, arithmetic mean across"""
    def __init__(s,m,r,L):super().__init__(1+(r-1)*m,L);s.nv=normal(m)[None];s.c=1/(1+(1/r-1)*m)-s.eps
    def mul(s,v):return s.eps*v+s.c*s.nv*(s.nv*v).sum(1,keepdim=True)
    def solve(s,tol=1e-8,mm=600):
        e=torch.eye(3,dtype=F64,device=dev)[:,:,None,None,None]*torch.ones_like(s.eps);b=-s.P(s.mul(e));x=torch.zeros_like(b);r=b.clone();p=r.clone();dot=lambda a,c:(a*c).sum((1,2,3,4),keepdim=True);rz=dot(r,r);r0=rz.clone();n=0
        while n<mm and float((rz/r0).max())>tol**2:
            q=s.P(s.mul(p));al=rz/dot(p,q);x+=al*p;r-=al*q;t=dot(r,r);p=r+(t/rz)*p;rz=t;n+=1
        s.it=n;return e+x
    def F(s,M):
        """trace/3 of the tensor, mean of F over the window, first shells"""
        E=s.solve();D=s.mul(E);T=D.mean((-3,-2,-1)).cpu().numpy();ee=np.trace(T)/3;h=half(M);i=torch.as_tensor(h%s.n,device=dev);P=torch.fft.rfftn(D-E,dim=s.ax,norm='forward')[...,i[:,0],i[:,1],i[:,2]];u=torch.as_tensor(h/np.linalg.norm(h,axis=1)[:,None],device=dev,dtype=P.dtype);l=torch.einsum('qa,faq->fq',u,P);C=(s.L**3*((P.abs()**2).sum((0,1))+(ee**2-1)*(l.abs()**2).sum(0))/3).cpu().numpy()/ee**2;k=(h**2).sum(1);return float(ee),float(C.mean()),[float(C[k==v].mean()) for v in np.unique(k)]
def wave(m,r,L,th,k,nd,gap,h=.1,eta=.02,tol=1e-8):
    """1/(k l) from the all-order solution, mean over nd directions and both polarisations"""
    med=Medium(m,r,L,True);med.nv=normal(m);u=rand_dirs(nd,np.random.default_rng(100));p=pol_basis(u);R=[];e0=mg(r,th)
    for ev in p:
        lp=Lip(med,L,k*u,k,eta,False,gap)
        if ev is p[0]:
            for _ in range(3):lp.ref(e0);P,it,res=lp.solve(ev,1e-5);e0=e0*(1+float(lp.pol0(P,ev).real.mean()))
        lp.ref(e0);P,it,res=lp.solve(ev,tol);R.append(lp.shell(P,h)[0]);del lp,P;torch.cuda.empty_cache()
    R=np.concatenate(R);w=R[:,3].sum();return dict(k=float(k),inv_kl=float(k**3/4/np.pi*R[:,0].sum()/w) if w>0 else None,eps=float(e0),it=it,res=res,states=float(w))
def media(x,L,n,M,th,it=30):
    N=len(x);h0,s0,_=tune(x,L,n,M,th,0);h,s,rec=tune(x,L,n,M,th,it);a=(3*th/4/pi)**(1/3);ball=epsmap(x.cpu().numpy(),L,a,.7*L/n,n,2.,dev)-1
    return dict(spheres=ball,equal_heights=s0,tuned=s),h,rec
if __name__=='__main__':
    t0=time.time()
    if sys.argv[1]=='check':
        d=np.load('data/64_0_0.8_3.npy');L=4.;X=torch.as_tensor(d%L,device=dev);D,h,rec=media(X,L,64,4,.2,24);v=[StatA(D[a],4.,L).F(4)[1] for a in('spheres','tuned')];w=wave(D['tuned'],4.,L,.2,1.2,1,0.);ref=(9.416e-3,6.336e-8);ok=abs(v[0]/ref[0]-1)<.01 and abs(v[1]/ref[1]-1)<.1 and w['res']<1e-6
        print(f'{sys.argv[2]}: F spheres {v[0]:.4e} (stored {ref[0]:.4e}), tuned {v[1]:.3e} (stored {ref[1]:.3e}), wave residual {w["res"]:.0e}',f'{time.time()-t0:.0f}s','OK' if ok else 'WRONG',flush=True);sys.exit(0 if ok else 1)
    O,f,n,M,th=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]);rs,rw,ks=[[float(v) for v in a.split(',')] if a!='-' else [] for a in sys.argv[6:9]];nd=int(sys.argv[9]) if len(sys.argv)>9 else 2;x=np.load(f);N=len(x);L=N**(1/3);x=x%L;x[x>=L]=0;X=torch.as_tensor(x,device=dev);KW=2*pi/L*min(k for k in (half(4*M)**2).sum(1) if k>M)**.5;name=os.path.basename(f)[:-4]
    D,h,rec=media(X,L,n,M,th);V,ax,c=shapes(D['tuned'],X,L,n);q=ax/ax.mean(1)[:,None]-1;tag=f'{name}_n{n}_M{M}';np.savez_compressed(f'out/{tag}.npz',x=x,h=h.cpu().numpy(),V=V,axes=ax,centre=c,rec=rec,M=M,th=th,n=n)
    print(f'MEDIUM {tag} N={N} fill {float(D["tuned"].mean()):.5f} KW {KW:.3f} pairs {len(half(M))}: density of the indicator in the window {rec[0]:.2e} -> {rec[-1]:.2e}; volumes rms {V.std()/V.mean():.3f} ({V.min()/V.mean():.2f}-{V.max()/V.mean():.2f}), half axes rms {np.sqrt((q**2).mean()):.4f} max {abs(q).max():.3f} {time.time()-t0:.0f}s',flush=True)
    S=lambda **a:open(O,'a').write(json.dumps(dict(tag=tag,N=N,n=n,M=M,KW=KW,fill=th,**a))+'\n')
    for r in rs:
        o={}
        for a,m in D.items():e,F,sh=StatA(m,r,L).F(M);o[a]=F;S(kind='static',medium=a,ratio=r,eps=e,F=F,shells=sh);torch.cuda.empty_cache()
        print(f'STATIC {tag} r={r:g} Maxwell Garnett {1+3*th*(r-1)/(r+2-th*(r-1)):.5f} eps {e:.5f} F spheres {o["spheres"]:.3e} equal heights {o["equal_heights"]:.3e} tuned {o["tuned"]:.3e} gain {o["spheres"]/o["tuned"]:.3g} {time.time()-t0:.0f}s',flush=True)
    for r in rw:
        for k in ks:
            o={}
            for a,m in ((a,m) for a,m in D.items() if a in os.environ.get('ONLY',a)):w=wave(m,r,L,th,k*KW,nd,.3 if r>8 else 0.);o[a]=w;S(kind='wave',medium=a,ratio=r,k_over_KW=k,**w)
            print(f'WAVE {tag} r={r:g} k/KW={k:g} 1/(kl)',' '.join(f"{a} {w['inv_kl'] or 0:.3e}({w['res']:.0e})" for a,w in o.items()),f'{time.time()-t0:.0f}s',flush=True)
