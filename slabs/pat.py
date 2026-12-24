"""Pattern for the slabs: python pat.py KIND L H SECONDS [SEED]     KIND rsa | sh35 | sh20 | rule | relax
Writes pat_KIND.npz in out/: x, box, F and effective permittivity at the ratios used, table of the effective permittivity against the ratio. rule starts from sh20, relax from rule."""
import sys,os,time
from pts import *
from floor import *
PHI,W,M,K2=.1,.12,9,2.3509;D=(6*.2/PI)**(1/3)*1.0001;RT=(1.25,1.5,2.,3.,4.,6.,8.,12.)
Kc=lambda c:(36*PI**2*c)**(1/3)                                             # window edge for chi = constrained fraction of the degrees of freedom
def wait(f,limit=900):
    """waits for a pattern made by another process; gives up at once if its maker failed, and after 15 min in any case, so that no GPU stands idle for long"""
    t=time.time()
    while not os.path.exists(f):
        if os.path.exists(f.replace('pat_','fail_')) or time.time()-t>limit:raise SystemExit(f'no file {f}')
        time.sleep(3)
    return f
def store(f,**k):np.savez(f'{f}.tmp.npz',**k);os.replace(f'{f}.tmp.npz',f)
def make(kind,L,H,tmax,seed=0,dev=DEV,out='out',m=M):
    t0=time.time();B=(L,L,H);N=int(round(L*L*H));log=lambda *a,**k:print(kind,*a,flush=True);sv=f'{out}/run_{kind}.npy';n=0;ld=lambda k:np.load(wait(f'{out}/pat_{k}.npz'))['x'];p=();go=lambda x:np.load(sv) if os.path.exists(sv) and np.load(sv).shape==(N,3) else x      # go: a cut run continues
    if kind=='rsa':x=rsa(N,np.array(B,float),D,7000+seed)
    elif kind in ('sh35','sh20'):
        e=Rule(B,N,Kc(.35 if kind=='sh35' else .2),0,D,dev,w2=0,skin=.3);x,n,_=opt(e,go(np.random.default_rng(1000+seed).random((N,3))*B),B,dev,tmax,lambda:e.last[0]<1e-10*e.M[0] and e.last[2]<1e-10*N,sv,log);p=e.last;log('window',Kc(.35 if kind=='sh35' else .2),'pairs/N',e.M[0]/N)
    elif kind=='rule':
        e=Rule(B,N,Kc(.2),K2,D,dev);x,n,_=opt(e,go(ld('sh20')),B,dev,tmax,lambda:e.last[0]<1e-9*e.M[0] and e.last[1]<1e-7*N and e.last[2]<1e-10*N,sv,log);p=e.last;log('conditions/3N',(2*e.M[0]+10*e.M[1])/3/N)
    s=Stat(B,m,PHI,W,K2,dev)
    if kind=='relax':x=ld('rule');e=Relax(s,Rule(B,N,K2,0,D,dev,w2=0,skin=.3),torch.as_tensor(x,device=dev));log('conditions/3N',18*s.M/3/N,f'first evaluation {time.time()-t0:.0f}s');x,n,_=opt(e,go(x),B,dev,tmax,lambda:e.last[0]<1e-5 and e.last[1]<1e-10,sv,log);p=e.last;s.tol=1e-6
    t1=time.time();X=torch.as_tensor(x,device=dev);F={r:s.floor(X,r) for r in RT};store(f'{out}/pat_{kind}.npz',x=x,B=B,phi=PHI,w=W,K2=K2,ratio=RT,ee=[F[r][1] for r in RT],F=[F[r][0] for r in RT],parts=p,nf=n)
    print(f'PATTERN {kind} N {N} box {B} evaluations {n} parts {" ".join(f"{q:.1e}" for q in p)} least distance {mind(x,np.array(B,float)):.4f} (D {D:.4f}) F at r=12 {F[12.][0]:.2e} at r=4 {F[4.][0]:.2e} eps_eff {F[12.][1]:.4f} {F[4.][1]:.4f}; pattern {t1-t0:.0f}s, F {time.time()-t1:.0f}s',flush=True)
if __name__=='__main__':
    os.makedirs('out',exist_ok=True);k=sys.argv[1];bad=[f'out/fail_{q}.npz' for q in dict(sh20=('sh20','rule','relax'),rule=('rule','relax')).get(k,(k,))];[os.remove(f) for f in bad if os.path.exists(f)]
    try:make(k,float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]) if len(sys.argv)>5 else 0)
    except BaseException:
        for f in bad:open(f,'w').close()
        raise
