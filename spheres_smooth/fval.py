"""Exact static opacity F (1/(k l) = k^3 F/(6 pi)) of patterns at several permittivity ratios. python fval.py OUT.jsonl PHI W n RATIOS FILE [FILE..]
F[m] = mean over the wave vectors with |Q|^2 = m (units 2 pi/L) of V sum_ab |d eps_ab|^2/(3 eps_eff^2)"""
import sys,glob
from dressed import *
def fval(x,phi,w,n,rs,n2=9,dev='cuda',tol=1e-9):
    N=len(x);R={};X=torch.as_tensor(x,device=dev)
    for r in rs:
        en=Dressed(N,n2,phi,r,w,n,.5,dev,tol=tol);eps,E,Dq,Eq=en.amp(X);e=(eps*E).mean((-3,-2,-1)).cpu().numpy();ee=np.trace(e)/3;a=((Dq.abs()**2).sum((0,1))+ee**2*(Eq.abs()**2).sum((0,1))).cpu().numpy();q=(en.Q**2).sum(1)
        R[r]=dict(ee=float(ee),F={int(m):float(N*a[q==m].mean()/3/ee**2) for m in np.unique(q)},it=en.it);del en
    return R
def low(F,m):v=[(k,x) for k,x in F.items() if int(k)<=m];c={int(k):len(half_ball(int(k)))-(len(half_ball(int(k)-1)) if int(k)>1 else 0) for k,_ in v};return sum(c[int(k)]*x for k,x in v)/sum(c.values())
if __name__=='__main__':
    O,phi,w,n=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]);rs=[float(t) for t in sys.argv[5].split(',')]
    for f in sorted(sum([glob.glob(g) for g in sys.argv[6:]],[])):
        d=np.load(f);m=int(d['n2b']) if 'n2b' in d else 4;t=time.time();dev='cuda'
        for key in ('x','x0'):
            if key in d:
                R=fval(d[key],phi,w,n,rs,dev=dev);open(O,'a').write(json.dumps(dict(file=os.path.basename(f),key=key,N=len(d[key]),phi=phi,w=w,n=n,m=m,R=R))+'\n');print(os.path.basename(f),key,' '.join(f'r={r:g}: {low(v["F"],m):.2e} (ee {v["ee"]:.3f})' for r,v in R.items()),f'{time.time()-t:.0f}s',flush=True)
