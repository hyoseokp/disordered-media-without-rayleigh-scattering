"""Particles with one and the same uniform inner field (E-inclusions: contact set of an obstacle problem) at random places, one height per particle tuned until the indicator has no component at 0 < |Q| < KC,
and equal sharp spheres at the same places. Same medium and parameters as slabu.py, written for maps of 1e9 points: relaxation in slices along z, sums over the window as matrix products.
python einc.py OUT KIND L H RATIO/FACE/CUTS/PASSES ..      KIND einc | ball, einc@12 = 12 cells per spacing instead of 9; the map has twice as many points, so that every field point is a map point"""
import sys,os,json,time
from pts import *
from floor import *
FILL,DM,KC=.2,.83,3.1
class Tune:
    def __init__(s,x,B,m,th,KC,dev):
        s.x=torch.as_tensor(x,device=dev);s.B,s.th,s.dev,s.m=np.array(B,float),th,dev,m;s.n=[int(round(2*m*b)) for b in B];s.d=1/(2*m);s.c0=3*th/(1-th);s.h=torch.zeros(len(x),dtype=F8,device=dev);r=Rule(B,len(x),KC*(1-1e-9),0,1.,dev,w2=0);s.r,s.q=r,r.mo[0];s.u=None;s.sl=[(a,min(a+1200,s.n[2])) for a in range(0,s.n[2],1200)]
        s.p=torch.round(s.x/s.d).long();s.U,s.W=r.phase(s.p*s.d,s.q);e=[r.phase(torch.stack([torch.arange(k,device=dev,dtype=F8)*s.d*(a==c) for c in range(3)],1),s.q) for a,k in enumerate(s.n)];g=s.q[6];ex=lambda k:torch.exp(-1j*torch.arange(k,device=dev,dtype=F8)[:,None]*s.d*g);s.ex,s.ey,s.ez=ex(s.n[0]),ex(s.n[1]),e[2][1]
    def spread(s,R,fun,start,mode):
        """fun(particle numbers, squared distances) written on the grid around every particle"""
        n,d=s.n,s.d;P=torch.full((n[0]*n[1]*n[2],),start,dtype=F8,device=s.dev);k=int(R/d)+1;g=torch.arange(-k,k+1,device=s.dev);G=torch.stack(torch.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3);N=torch.tensor(n,device=s.dev);st=torch.tensor([n[1]*n[2],n[2],1],device=s.dev)
        for b in torch.arange(len(s.x),device=s.dev).split(max(1,int(2e7//len(G)))):i=s.p[b][:,None]+G[None];P.scatter_reduce_(0,((i%N)*st).sum(-1).ravel(),fun(b,((i*d-s.x[b][:,None])**2).sum(-1)).ravel(),mode)
        return P.view(*n)
    def nb(s,u,a,b):
        """sum of the six neighbours in the slices a..b"""
        v=u[:,:,a:b];q=torch.roll(v,1,0)+torch.roll(v,-1,0);q+=torch.roll(v,1,1);q+=torch.roll(v,-1,1);q[:,:,:-1]+=v[:,:,1:];q[:,:,1:]+=v[:,:,:-1];q[:,:,0]+=u[:,:,a-1];q[:,:,-1]+=u[:,:,b%s.n[2]];return q
    def solve(s,tol=1e-8,mm=3000):
        """u >= P, Laplacian <= c0, equality in one of them (successive over-relaxation, red and black points in turn)"""
        P=s.spread(.85,lambda b,r2:s.h[b][:,None]-r2/2,-1e3,'amax');u=s.u=P.clamp_min(-.35) if s.u is None else torch.maximum(s.u,P,out=s.u);r=[torch.arange(k,device=s.dev) for k in s.n];w=2/(1+2.2*s.d);xy=(r[0][:,None]+r[1])[:,:,None]
        for i in range(mm):
            c=0.
            for k in (0,1):
                for a,b in s.sl:
                    v=u[:,:,a:b];q=s.nb(u,a,b);q=torch.maximum(v+w*((q-s.d**2*s.c0)/6-v),P[:,:,a:b]);q=torch.where((xy+r[2][a:b])%2==k,q,v)
                    if i%25==0:c=max(c,float((q-v).abs().max()))
                    v.copy_(q)
            if i%25==0 and c<tol:break
        return i
    def ind(s,a,b):return (s.c0-(s.nb(s.u,a,b)-6*s.u[:,:,a:b])/s.d**2)/(s.c0+3)
    def win(s,f):
        """components of the map f(a,b) in the window"""
        o=torch.cat([torch.einsum('xyz,xa,yb->abz',f(a,b).to(torch.complex128),s.ex,s.ey) if s.dev=='cpu' else torch.einsum('ayz,yb->abz',torch.einsum('xyz,xa->ayz',f(a,b).to(torch.complex128),s.ex),s.ey) for a,b in s.sl],2);return o[s.q[4],s.q[5]]@s.ez/np.prod(s.n)
    def run(s,it=20,log=print):
        t=time.time();s.rec=[]
        for a in range(it+1):
            i=s.solve();w=s.win(s.ind);s.rec.append(float((s.q[0]*w.abs()**2).sum()/s.q[0].sum()*s.B.prod()))
            if a%4==0 or a==it:log(f'  step {a} density in the window {s.rec[-1]:.2e} sweeps {i} {time.time()-t:.0f}s',flush=True)
            if a<it:M=s.q[0]*s.win(lambda a,b:s.u[:,:,a:b]).conj();s.h-=2*(s.U*(s.W@M.T)).real.sum(1)
        S=torch.empty(s.n,dtype=torch.float32,device=s.dev)
        for a,b in s.sl:S[:,:,a:b]=s.ind(a,b).float()
        s.u=None;return S
    def balls(s):
        a=(3*s.th/4/PI)**(1/3);w=.7*s.d;return s.spread(a+3*w+s.d,lambda b,r2:prof(r2.sqrt(),a,w)[0],0.,'sum').float()
def smooth(S):
    """mean over one cell of the wave grid"""
    for a in range(3):S=(2*S+torch.roll(S,1,a)+torch.roll(S,-1,a))/4
    return S
def at(S,j):
    """share of the particle and squared components of the interface normal at the map points j (three index lists)"""
    f=lambda a,k:S[(j[0]+k*(a==0))%S.shape[0]][:,(j[1]+k*(a==1))%S.shape[1]][:,:,(j[2]+k*(a==2))%S.shape[2]];g=torch.stack([f(a,1)-f(a,-1) for a in range(3)]);l=(g**2).sum(0);return f(0,0),torch.where(l>1e-12,g/l.clamp_min(1e-12).sqrt(),0.)
def build(kind,L,H,m=9,seed=0,dev=DEV,it=15,rs=(1.25,1.5,2.,3.,4.,6.,8.,12.)):
    """map, static floor and effective permittivity"""
    from pat import K2
    t=time.time();B=(L,L,H);f=f'data/rsa_{L:g}_{H:g}.npy';x=np.load(f).astype(float)%np.array(B) if os.path.exists(f) else rsa(int(round(L*L*H)),np.array(B,float),DM,700+seed);T=Tune(x,B,m,FILL,KC,dev);print(kind,f'N {len(x)} map {T.n} conditions/N {2*T.r.M[0]/len(x):.2f} least distance {mind(x,np.array(B,float)):.3f} {time.time()-t:.0f}s',flush=True);S=T.run(it) if kind=='einc' else T.balls();h,rec=T.h.cpu().numpy(),getattr(T,'rec',[]);del T;t1=time.time();fl=float(S.mean(dtype=F8));S=smooth(S)
    s=Stat(B,m,FILL,.1,K2,dev,tol=1e-6);j=[2*torch.arange(k,device=dev) for k in s.n];q=at(S,j);F={r:s.floor(q,r) for r in rs};del s,q
    if dev!='cpu':torch.cuda.empty_cache()
    print(f'PATTERN {kind} N {len(x)} box {B} fill {fl:.5f} density in the window {rec[-1] if rec else -1:.1e} F at r=12 {F[12.][0]:.2e} at r=4 {F[4.][0]:.2e} eps_eff {F[12.][1]:.4f} {F[4.][1]:.4f} (Maxwell Garnett {1+3*FILL*11/(14-FILL*11):.4f} {1+3*FILL*3/(6-FILL*3):.4f}); map {t1-t:.0f}s, F {time.time()-t1:.0f}s',flush=True)
    return dict(map=S,full=kind=='einc',x=x,h=h,rec=rec,B=np.array(B,float),phi=FILL,w=.1,K2=K2,ratio=np.array(rs),ee=np.array([F[r][1] for r in rs]),F=np.array([F[r][0] for r in rs]))
if __name__=='__main__':
    from wave import slab,report,PL,pic
    O,kind,L,H=sys.argv[1:5];k,_,m=kind.partition('@');m=int(m or 9);P=build(k,float(L),float(H),m);np.savez(f'out/pat_{kind}_H{H}.npz',**{k:v for k,v in P.items() if k!='map'});t0=time.time()
    for a in sys.argv[5:]:
        r,face,cuts,ps=a.split('/')
        for c in cuts.split(','):H=float(c.strip('xy'));report(O,kind,slab(P,H,0.,float(r),face,float(ps),m=m,pols=PL.get(c[-1],(0,1)),pic=pic(kind,H,float(r),face)),t0)
