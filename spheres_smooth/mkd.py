"""All-order silent patterns (exact static solution at one ratio) with an exclusion diameter chosen apart from the sphere fill; start = ordinary stealthy pattern with the same window.
python mkd.py N n2b RATIO PHI PHIC W n SEEDS TMAX [START]     START: s (stealthy, same window), r2 (pattern of the second-order rule); a final R adds the density condition S(Q) = 0"""
import sys
from dressed import *
from dip import make2
class DR(Dressed):
    """adds the density condition S(Q) = 0 in the same window, weight wr"""
    wr=0.
    def __call__(s,v):
        f,g=super().__call__(v)
        if s.wr:
            E,h=s.stealth(torch.as_tensor(v.reshape(-1,3),device=s.dev));f+=s.wr*E;g=g+s.wr*h.cpu().numpy().ravel();s.rho=E
        return f,g
def design(N,n2b,phi,phic,ratio,w,n,seed,x0,dev='cuda',tmax=500,goal=1e-7,it=4000,log=print,wr=0.):
    D=(6*phic/np.pi)**(1/3)*1.0001;t=time.time();en=DR(N,n2b,phi,ratio,w,n,D,dev);en.wr=wr;en.rho=0.;J0=en.J(torch.as_tensor(x0,device=dev))[0];en.sc=1/J0;v=np.asarray(x0,float).ravel();nf=0;keep=[v];h=[]
    class Stop(Exception):pass
    def cb(z):
        if time.time()-t>tmax or en.last[0]<goal and en.last[1]<1e-9:raise Stop
    def f(z):
        nonlocal nf
        nf+=1;keep[0]=z.copy();r=en(z)
        if nf%100==0:h.append((nf,en.last[0]));log(f'  {nf}: J/J0 {en.last[0]:.2e} core {en.last[1]:.1e} cg {en.it} {time.time()-t:.0f}s',flush=True)
        return r
    try:v=minimize(f,v,jac=True,method='L-BFGS-B',callback=cb,options=dict(maxiter=it,maxfun=2*it,maxcor=40,ftol=0,gtol=1e-300,maxls=40)).x
    except Stop:v=keep[0]
    en(v);J=en.last[0];X=v.reshape(-1,3)%1.;X[X>=1]=0;dm=cKDTree(X,boxsize=1.).query(X,k=2)[0][:,1].min()*en.L
    log(f'N={N} n2b={n2b} r={ratio} phi={phi} phic={phic} w={w} n={n} seed {seed}: conditions/3N {18*len(en.Q)/3/N:.3f} F {en.opacity(J0):.3e} -> {en.opacity(J*J0):.3e} core {en.last[1]:.1e} density {en.rho:.1e} dmin {dm:.4f} (D {D:.4f}) {nf} evaluations {time.time()-t:.0f}s',flush=True)
    return dict(x=X,x0=x0,phi=phi,phic=phic,n2max=n2b,n2b=n2b,ratio=ratio,w=w,n=n,J=J,F0=en.opacity(J0),F=en.opacity(J*J0),dmin=dm,seed=seed,nf=nf,hist=np.array(h))
if __name__=='__main__':
    N,m=int(sys.argv[1]),int(sys.argv[2]);r,phi,phic,w=map(float,sys.argv[3:7]);n=int(sys.argv[7]);D=(6*phic/np.pi)**(1/3)*1.0001;st=sys.argv[10] if len(sys.argv)>10 else 's'
    for s in range(*map(int,sys.argv[8].split(':'))):
        x0=shu(N,m,D,1000+s,'cpu')[0]
        if st[:2]=='r2':x0=make2(N,m,m,D,s,x0)['x']
        d=design(N,m,phi,phic,r,w,n,s,x0,tmax=float(sys.argv[9]),wr=30. if st[-1]=='R' else 0.);np.savez(f'pat/ao{r:g}_N{N}_m{m}_p{int(round(1000*phi))}_c{int(round(1000*phic))}{"_"+st if st!="s" else ""}_s{s}.npz',**d)
