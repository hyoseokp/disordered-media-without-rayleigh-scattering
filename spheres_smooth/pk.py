"""Patterns of identical spheres with a smooth edge (N = 1000): search, static F at many permittivity ratios and all-order waves. The article uses the mode univ.
python pk.py univ  START.npz M R0 PHI W n SEED TMAX     pattern silent at ratio R0 plus S(Q) = 0 for |Q|^2 <= M; many ratios, other sphere sizes, sharper edges, wave solver, position errors
python pk.py shape N CHI R0 PHI W n SEED CYCLES         ordinary stealthy points, spheres against deformed particles (local rule, then equal dipoles at R0)"""
import sys,json,time,os
from eqd import *
from mkd import design
from fval import fval,low
from c4 import wave
from tmat import Lip,mg,rand_dirs,pol_basis
RS=[1/12,.25,.5,1.05,1.5,2.5,4,6.5,9,10.5,11.5,12,12.5,13.5,16,24,50];QK=bool(os.environ.get('QUICK'))   # QUICK=1: short test of every step
def wavem(sf,N,phi,r,kv,dev,seed,nd=4,h=.1,eta=.02,tol=1e-7):
    """1/(k l) of a given map (as c4.wave, which builds the map from sphere centres)"""
    nd=1 if QK else nd;kv=kv[-1:] if QK else kv;L=N**(1/3);med=Medium(sf,r,L,False);out=[];e0=mg(r,phi)
    for k in kv:
        rng=np.random.default_rng(100+seed);u=rand_dirs(nd,rng);p=pol_basis(u);R=[];ee=[]
        for ev in p:
            lp=Lip(med,L,k*u,k,eta,False,.1)
            if ev is p[0]:
                for _ in range(3):lp.ref(e0);P,it,res=lp.solve(ev,1e-5);e0=e0*(1+float(lp.pol0(P,ev).real.mean()))
            lp.ref(e0);P,it,res=lp.solve(ev,tol);R.append(lp.shell(P,h)[0]);ee.append((e0*(1+lp.pol0(P,ev))).cpu().numpy())
        R=np.concatenate(R);ee=np.concatenate(ee);out.append(dict(k=float(k),inv_kl=float(k**3/4/np.pi*R[:,0].sum()/max(R[:,3].sum(),1e-300)),npt=float(R[:,2].sum()),eeff=float(ee.real.mean()),it=it,res=res))
    return out
def gap(x,A):
    """smallest distance between the surfaces of neighbours along the line of centres"""
    N=len(x);L=N**(1/3);y=x%1.;y[y>=1]=0;p=cKDTree(y,boxsize=1.).query_pairs(1.3/L,output_type='ndarray');d=y[p[:,0]]-y[p[:,1]];d-=np.round(d);r=np.linalg.norm(d,axis=1);u=d/r[:,None];h=lambda i:1/np.linalg.norm(np.einsum('nij,nj->ni',np.linalg.inv(A[i]),u),axis=1);return float((r*L-h(p[:,0])-h(p[:,1])).min())
torch.backends.cuda.matmul.allow_tf32=False;t0=time.time();dev='cuda' if torch.cuda.is_available() and not os.environ.get('CPU') else 'cpu';mode=sys.argv[1];out={};os.makedirs('out',exist_ok=True)
def wave_(x,N,phi,r,w,n,kv,dev,seed,nd=4):return wave(x,N,phi,r,w,n,kv[-1:] if QK else kv,dev,seed,1 if QK else nd,gap=.1,tol=1e-7)
def say(*a):print(*a,f'{time.time()-t0:.0f}s',flush=True)
def wv(tag,q,kk,r):out.setdefault('wave',{})[f'{tag} r={r:g}']=q;say(f'WAVE {tag} r={r:g}',' '.join(f"{a:.2f}:{b['inv_kl']:.2e}" for a,b in zip(kk[-len(q):],q)),f"ee {q[0]['eeff']:.4f} it {q[-1]['it']} res {q[-1]['res']:.0e}")
if mode=='univ':
    f,m,r0,phi,w,n,sd,tm=sys.argv[2:10];m,n,sd=int(m),int(n),int(sd);r0,phi,w,tm=map(float,(r0,phi,w,tm));x0=np.load(f)['x'];N=len(x0);tag=f'univ_N{N}_m{m}_r{r0:g}_p{int(round(1000*phi))}_w{int(round(1000*w))}_s{sd}';K2=2*np.pi/N**(1/3)*np.sqrt(m+1);xs=shu(N,42 if N>=1000 else m,.7256*1.0001,1000+sd,dev)[0]
    d=design(N,m,phi,.2,r0,w,n,sd,x0,dev,tm,wr=30.);np.savez(f'out/{tag}.npz',xs=xs,**d);X=dict(silent=d['x'],rule=x0,stealthy=xs);out.update(tag=tag,N=N,m=m,r0=r0,phi=phi,w=w,n=n,K2=K2,F=d['F'],dmin=d['dmin'],nf=d['nf'],static={});say('design done')
    def st(lab,phi,w,n,rs):
        for a,x in X.items():R=fval(x,phi,w,n,rs,m,dev);out['static'][f'{a} {lab}']=R;say(f'STATIC {a} {lab}',' '.join(f'{r:g}:{low(v["F"],m):.2e}({v["ee"]:.3f})' for r,v in R.items()))
    st('main',phi,w,n,RS);st('small spheres phi .05',.05,w,n,[1.5,4,12,50]);st('large spheres phi .15',.15,w,n,[1.5,4,12,50]);q=int(np.ceil(1.6*n/16)*16);big=n>100
    if not big:st('sharp edge',phi,w/2,q,[1.5,4,12,50])
    kk=np.array([.2,.3,.4,.5] if big else [.15,.2,.25,.3,.35,.4,.45,.5,.6])
    for r in (4.,) if QK else (4.,12.) if big else (1.5,4.,12.,30.):
        for a in X:wv(a,wave_(X[a],N,phi,r,w,n,K2*kk,dev,sd),kk,r)
    kk=np.array([.25,.4])
    for r in (4.,) if QK else (4.,12.):
        for a in () if big else ('silent','stealthy'):wv(a+' sharp edge',wave_(X[a],N,phi,r,w/2,q,K2*kk,dev,sd,2),kk,r)
        for u in (.003,.01,.03):
            for a in ('silent','stealthy'):wv(f'{a} moved {u}',wave_(X[a]+u*np.random.default_rng(sd).normal(size=x0.shape)/3**.5/N**(1/3),N,phi,r,w,n,K2*kk,dev,sd),kk,r)
else:
    N,chi,r0,phi,w,n,sd,cyc=sys.argv[2:10];N,n,sd,cyc=int(N),int(n),int(sd),int(cyc);chi,r0,phi,w=map(float,(chi,r0,phi,w));m=pick_shell(N,chi);a=(3*phi/4/np.pi)**(1/3);wa=w/a;K=2*np.pi/N**(1/3)*np.sqrt(m+1);x0=shu(N,m,.7256*1.0001,1000+sd,dev)[0];tag=f'shape_N{N}_c{int(round(100*chi))}_r{r0:g}_p{int(round(1000*phi))}_s{sd}';D=.7256;Z=np.zeros((N,3,3));say(tag,'K',K)
    S=dict(spheres=(x0,np.tile(np.eye(3)*a,(N,1,1))));A,ax=mats(x0,phi,wa,Z);S['rule']=(x0,A);x,C,z=x0.copy(),Z,1/(r0-1)
    for c in range(cyc):
        for _ in range(6):
            A,ax=mats(x,phi,wa,C);y,E,nf=restealth(x,A,m,wa,D);u=np.sqrt(((y-x)**2).sum(1).mean())*N**(1/3);x=y
            if u<1e-9:break
        A,ax=mats(x,phi,wa,C);p,e=pdip(x,phi,w,n,r0,dev,field(x,A,n,w,dev,phi));pb,s0,tr,an=stats(p);sy=(p+p.transpose(0,2,1))/2/pb-np.eye(3);sy-=np.trace(sy,axis1=1,axis2=2)[:,None,None]/3*np.eye(3)
        say(f'cycle {c}: moved {np.sqrt((((x-x0)-np.round(x-x0))**2).sum(1).mean())*N**(1/3):.4f} first-order sum {E:.1e}; dipoles: traceless {s0:.2e} trace {tr:.2e} antisym {an:.2e}; deformation rms {np.sqrt(((ax-1)**2).mean()):.4f} max {np.abs(ax-1).max():.3f} smallest gap {gap(x,A):.3f}')
        if c==0:S['rule+position']=(x.copy(),A)
        if c<cyc-1:C=C+(z+1/3)*sy/soft(wa)**.5
    S['equal dipoles']=(x,A);np.savez(f'out/{tag}.npz',x0=x0,n2b=m,phi=phi,w=w,n=n,r0=r0,**{f'{k}_{q}':v for k in S for q,v in zip('xA',S[k])});out.update(tag=tag,N=N,chi=chi,m=m,K=K,r0=r0,phi=phi,w=w,n=n,static={})
    M={k:field(*S[k],n,w,dev,phi) for k in S}
    for k in S:
        R=F_map(M[k],N,phi,w,n,[1.5,4,12,30],m,dev);out['static'][k]=R
        for r,(ee,F) in R.items():say(f'STATIC {k} r={r:g} ee {ee:.4f} F by shell',' '.join(f'{v:.1e}' for v in list(F.values())[::3]))
    kk=np.array([.1,.15,.2,.25,.3,.35,.4,.45,.5])
    for r in (4.,) if QK else (1.5,4.,12.):
        for k in ('spheres','rule+position','equal dipoles'):kr=kk[kk<.36] if r>4 else kk;wv(k,wavem(M[k],N,phi,r,K*kr,dev,sd),kr,r)
    q=int(np.ceil(1.5*n/16)*16);kk=np.array([.15,.3])
    for k in ('spheres','equal dipoles'):sf=field(*S[k],q,w,dev,phi);wv(k+' fine grid',wavem(sf,N,phi,12.,K*kk,dev,sd,2),kk,12.)
out['sec']=time.time()-t0;json.dump(out,open(f"out/{out['tag']}.json",'w'));say('RESULT',out['tag'])
