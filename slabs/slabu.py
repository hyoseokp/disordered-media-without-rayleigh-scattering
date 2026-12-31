"""One thick slab (no repetition along z) of particles with a uniform inner field at random or stealthy places, full Maxwell in the time domain at several permittivity ratios, against equal spheres at the same places.
python slabu.py OUT.jsonl PLACES LX H CELLS TAPER KC RATIO,.. SEED      PLACES rsa | shu35 | sh83 (stored, ../media/slabs/sh83_L*_H*.npy); window |Q| < KC; CELLS per spacing in the time domain (the map has twice as many)"""
import sys,os,json,time
import numpy as np,torch
import slab5
from slab5 import analyse,grid,cp,stealthy,tocp
from yee2 import Yee2
from scipy.spatial import cKDTree
torch.backends.cuda.matmul.allow_tf32=False;dev='cuda';F64=torch.float64;pi=np.pi
def rsa(B,N,D,seed):
    """random sequential addition"""
    g=np.random.default_rng(seed);x=np.zeros((0,3))
    while len(x)<N:
        y=g.random((2*N,3))*B;y=y[cKDTree(x,boxsize=B).query(y)[0]>D] if len(x) else y;t=cKDTree(y,boxsize=B);k=np.ones(len(y),bool)
        for i,j in sorted(map(tuple,t.query_pairs(D,output_type='ndarray'))):k[j]&=not k[i]
        x=np.concatenate([x,y[k]])[:N]
    return x
def spread(x,n,d,R,fun,start,mode):
    """fun(particle numbers, squared distances) written on the grid around every particle"""
    P=torch.full((n[0]*n[1]*n[2],),start,dtype=F64,device=dev);m=int(R/d)+1;g=torch.arange(-m,m+1,device=dev);G=torch.stack(torch.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3);c=torch.round(x/d).long();nt=torch.tensor(n,device=dev);st=torch.tensor([n[1]*n[2],n[2],1],device=dev);q=torch.arange(len(x),device=dev)
    for b in q.split(max(1,int(4e6//len(G)))):i=c[b][:,None]+G[None];P.scatter_reduce_(0,((i%nt)*st).sum(-1).ravel(),fun(b,((i*d-x[b][:,None])**2).sum(-1)).ravel(),mode)
    return P.view(*n)
def solve(P,d,th,u=None,tol=1e-8,mm=3000):
    """u >= P, Laplacian <= c0, equality in one of them (successive over-relaxation, red and black)"""
    c0=3*th/(1-th);u=P.clamp_min(-.35) if u is None else torch.maximum(u,P);r=[torch.arange(k,device=dev) for k in P.shape];red=((r[0][:,None,None]+r[1][None,:,None]+r[2][None,None,:])%2==0);w=2/(1+2.2*d);nb=lambda u:sum(torch.roll(u,s,a) for a in range(3) for s in (1,-1))
    for i in range(mm):
        o=u if i%25==0 else None
        for c in (red,~red):u=torch.where(c,torch.maximum(u+w*((nb(u)-d*d*c0)/6-u),P),u)
        if o is not None and float((u-o).abs().max())<tol:break
    return u,(c0-(nb(u)-6*u)/d**2)/(c0+3),i
def medium(x,B,n,d,th,KC,it=22):
    """heights tuned until the indicator has no component at 0 < |Q| < KC"""
    X=torch.as_tensor(x,device=dev);N=len(x);h=torch.zeros(N,dtype=F64,device=dev);k=[torch.fft.fftfreq(n[a],d,device=dev,dtype=F64)*2*pi for a in(0,1)]+[torch.fft.rfftfreq(n[2],d,device=dev,dtype=F64)*2*pi];k2=k[0][:,None,None]**2+k[1][None,:,None]**2+k[2][None,None,:]**2;W=(k2>0)&(k2<KC**2);del k2;u=None;rec=[];q=torch.round(X/d).long()%torch.tensor(n,device=dev);ob=lambda h:spread(X,n,d,.85,lambda b,r2:h[b][:,None]-r2/2,-1e3,'amax')
    for a in range(it+1):
        u,s,i=solve(ob(h),d,th,u);C=float((torch.fft.rfftn(s,norm='forward').abs()**2*W).sum()/W.sum()*B.prod());rec.append(C);print(f'step {a} density in the window {C:.2e} sweeps {i} {time.time()-t0:.0f}s',flush=True) if a%5==0 else None
        if a<it:U=torch.fft.irfftn(torch.fft.rfftn(u)*W,s=n);h=h-U[q[:,0],q[:,1],q[:,2]];del U
    return s,rec
def balls(x,n,d,th):
    X=torch.as_tensor(x,device=dev);a=(3*th/4/pi)**(1/3);w=.7*d;pr=lambda r:.5*(torch.erf((r+a)/w)-torch.erf((r-a)/w))-w/(2*pi**.5*r)*(torch.exp(-((r-a)/w)**2)-torch.exp(-((r+a)/w)**2))
    return spread(X,n,d,a+3*w+d,lambda b,r2:pr(r2.sqrt().clamp_min(1e-6)),0.,'sum')
def maps(s,r,eo):
    """inverse permittivity tensor on the time-domain grid: harmonic mean along the interface normal, arithmetic across; both phases go over into the outside medium at the faces"""
    g=[torch.roll(s,-1,a)-torch.roll(s,1,a) for a in range(3)];l=torch.sqrt(g[0]**2+g[1]**2+g[2]**2);A=[]
    for sh,a,b in(((1,0,0),0,0),((0,1,0),1,1),((0,0,1),2,2),((0,0,0),0,1),((0,0,0),0,2),((0,0,0),1,2)):
        ix=[(2*torch.arange(k,device=dev)+v-(z0 if c==2 else 0))%n[c] for c,(k,v) in enumerate(zip(shape,sh))];pick=lambda y:y[ix[0]][:,ix[1]][:,:,ix[2]];q=pick(s);y=(2*torch.arange(shape[2],device=dev)+sh[2]-z0)*d;u=(torch.minimum(y,H-y)/lt).clamp(0,1) if lt>0 else ((y>=0)&(y<=H)).float();t=(u**3*(10-15*u+6*u*u)).float();e1,e2=eo+t*(1-eo),eo+t*(r-eo);hi,lo=(1-q)/e1+q/e2,1/((1-q)*e1+q*e2);w=pick(g[a])*pick(g[b])/pick(l).clamp_min(1e-9)**2
        A.append(tocp((w*(hi-lo)+(lo if a==b else 0)).float().contiguous()));del q,hi,lo,w
    return A
def run(A,eo,pol):
    """order-resolved plane spectra in front of and behind the slab, as in slab5.py"""
    nx=shape[0] if A is not None else 4;nz=shape[2];y=Yee2((nx,nx,nz),dx,18);one=lambda v:cp.full((nx,nx,nz),v,cp.float32);y.set_eps(A if A is not None else [one(1/eo)]*3+[one(0)]*3);nr=eo**.5;fr=cp.asarray(slab5.KK*KC/nr);nf=len(fr);S=cp.zeros((2,4,nf,nx,nx),cp.complex64);w0=.5*KC/nr;tau=3.03/(.35*KC/nr);T1=8*tau+(H+8)*nr;Tm=8*tau+H*nr*14+8;kf,kb=18+2*m,nz-18-2*m;q=0;t0=time.time()
    while True:
        t=(q+1)*y.dt
        if t>Tm or (t>T1 and q%400==0 and float(max(abs(v[::2,::2]).max() for v in y.F[:2]))<3e-4):break
        y.step([(pol,20,eo*np.exp(-((t-4*tau)/tau)**2)*np.sin(w0*(t-4*tau)))] if t<8*tau else ())
        if q%4==0:
            e=cp.exp(1j*fr*t).astype(cp.complex64)[:,None,None];h=cp.exp(1j*fr*(t-.5*y.dt)).astype(cp.complex64)[:,None,None]
            for a,k in enumerate((kf,kb)):S[a,0]+=e*y.F[0][:,:,k];S[a,1]+=e*y.F[1][:,:,k];S[a,2]+=h*(.5*(y.F[3][:,:,k]+y.F[3][:,:,k-1]));S[a,3]+=h*(.5*(y.F[4][:,:,k]+y.F[4][:,:,k-1]))
        q+=1
    left=float(max(abs(v).max() for v in y.F[:3]));return S,dict(steps=q,cells=nx*nx*nz,rate=nx*nx*nz*q/(time.time()-t0),left=left)
O,places,Lx,H,m,taper,KC=sys.argv[1:8];Lx,H,KC=map(float,(Lx,H,KC));m=int(m);rs=[float(v) for v in sys.argv[8].split(',')];sd=int(sys.argv[9]);lt=float(taper);th=.2;t0=time.time();B=np.array([Lx,Lx,H]);N=int(round(B.prod()));n=[int(round(2*m*b)) for b in B];d=1/(2*m);z0=2*(18+4*m);dx=1/m;shape=(int(round(Lx*m)),)*2+(int(round((H+8)*m))+36,)
x=rsa(B,N,.83,700+sd) if places=='rsa' else np.load(f'../media/slabs/sh83_L{Lx:g}_H{H:g}.npy') if places=='sh83' else stealthy(N,tuple(B),(36*pi**2*.35)**(1/3),th,sd,dev);x=x%B;tag=f'{places}_L{Lx:g}_H{H:g}_m{m}_s{sd}';D=cKDTree(x,boxsize=B).query(x,2)[0][:,1];print(f'{tag} N={N} map {n} pairs in the window/(N/2) {B.prod()*KC**3/(6*pi**2)/N:.2f} nearest pair {D.min():.3f} {time.time()-t0:.0f}s',flush=True)
slab5.KK=grid(KC,Lx)
for which in('uniform','spheres'):
    s,rec=medium(x,B,n,d,th,KC) if which=='uniform' else (balls(x,n,d,th),[]);s=s.float();torch.cuda.empty_cache();fl=float(s.mean())
    for a in range(3):s=(2*s+torch.roll(s,1,a)+torch.roll(s,-1,a))/4
    for r in rs:
        eo=1.03*(1+3*th*(r-1)/(r+2-th*(r-1)));Ref=[run(None,eo,q)[0] for q in (0,1)]
        for pol in (0,1):
            S,i=run(maps(s,r,eo),eo,pol);q=analyse(S,Ref[pol],pol);del S;T,Tc,R,Rc=[np.array(q[c]) for c in('T','Tc','R','Rc')];sc=T-Tc+R-Rc;KK=slab5.KK
            open(O,'a').write(json.dumps(dict(tag=tag,places=places,medium=which,H=H,ratio=r,cells=m,taper=float(taper),eout=eo,pol=pol,N=N,fill=fl,KC=KC,rec=rec,k_over_KC=KK.tolist(),scattered=sc.tolist(),run=i,**q))+'\n')
            v=[(a,b,float(sc[(KK>=a)&(KK<b)].mean())) for a,b in((.18,.26),(.26,.34),(.34,.42),(.42,.48),(.52,.6),(.65,.8))];print(f"RESULT {tag} {which} fill {fl:.4f} r={r:g} taper {taper} outside {eo:.4f} pol {pol} scattered share, mean over k/KC {' '.join(f'{a}-{b}:{c:.2e}' for a,b,c in v)} T+R-1 mean {np.abs(T+R-1).mean():.1e} left {i['left']:.1e} {i['rate']:.1e} cells/s {time.time()-t0:.0f}s",flush=True);cp.get_default_memory_pool().free_all_blocks()
