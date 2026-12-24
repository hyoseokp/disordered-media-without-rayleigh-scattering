"""Shape cure with refinement: (1) L_i - 1/3 = v (t_i-1/3)/soft + C_i, (2) positions moved so that the first-order sum with the real form factors vanishes in the whole window,
(3) C_i updated until all particles carry the same dipole in the exact static solution at ratio R0.
python eqd.py FILE PHI W n R0 CYCLES RATIOS OUT.npz"""
import sys
from ell import *
from pfield import pdip,stats
def ff(A,Qp,wa,grad=False):
    """form factors f_i(Q) of soft ellipsoids (N,nQ)"""
    s=np.linalg.norm(np.einsum('nij,qj->nqi',A,Qp),axis=-1);return np.where(s>1e-3,3*(np.sin(s)-s*np.cos(s))/np.maximum(s,1e-9)**3,1-s**2/10)*np.exp(-(wa*s)**2/4)
def restealth(x,A,m,wa,D,tol=1e-22,dev=None):
    """move the points until sum_i f_i(Q) exp(-iQ r_i) = 0 for 0<|Q|^2<=m, shapes fixed"""
    dev=dev or ('cuda' if torch.cuda.is_available() else 'cpu');N=len(x);L=N**(1/3);Q=half_ball(m).astype(float);f=torch.as_tensor(ff(A,Q*2*np.pi/L,wa),device=dev);q=torch.as_tensor(Q,device=dev);en=Energy(N,1,D,10.,'cpu')
    def fun(v):
        y=v.reshape(-1,3);ph=2*np.pi*(torch.as_tensor(y,device=dev)@q.T);c,s=f*torch.cos(ph),f*torch.sin(ph);C,S=c.sum(0),s.sum(0);E=float(C@C+S@S)/N;g=(((c*S-s*C)@q)*4*np.pi/N).cpu().numpy();e,gc=en.core(y);return E+e,(g+gc).ravel()
    r=minimize(fun,x.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=3000,maxfun=6000,maxcor=30,ftol=0,gtol=1e-13,maxls=40));return r.x.reshape(-1,3),r.fun,r.nfev
def vecs(M):w,V=np.linalg.eigh(M);return w,V
def mats(x,phi,wa,C):
    """particle matrices for the local rule plus the correction C (N,3,3, traceless symmetric)"""
    a=(3*phi/4/np.pi)**(1/3);w,V=vecs(phi*(tens(x)-np.eye(3)/3)/soft(wa)+C);ax,err=axes(1/3+w);return a*np.einsum('nij,nj,nkj->nik',V,ax,V),ax
if __name__=='__main__':
    d=np.load(sys.argv[1]);x0=d['x'];phi,w,n,r0,cyc=float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]);rs=[float(t) for t in sys.argv[7].split(',')];N=len(x0);m=int(d['n2b']);wa=w/(3*phi/4/np.pi)**(1/3);D=float(d['dmin'])*.98 if 'dmin' in d else .7256;x=x0.copy();C=np.zeros((N,3,3));z=1/(r0-1);t0=time.time();dev='cuda'
    def show(tag,x,A):
        R=F_map(field(x,A,n,w,dev,phi),N,phi,w,n,rs,m,dev)
        for r,(ee,F) in R.items():print(f'  {tag} r={r:g} ee {ee:.4f} F by shell:',' '.join(f'{v:.1e}' for v in F.values()),flush=True)
        return R
    out={};out['sphere']=show('spheres      ',x,np.tile(np.eye(3)*(3*phi/4/np.pi)**(1/3),(N,1,1)));A,ax=mats(x,phi,wa,C);out['rule']=show('local rule   ',x,A)
    for c in range(cyc):
        for k in range(6):
            A,ax=mats(x,phi,wa,C);y,E,nf=restealth(x,A,m,wa,D);u=np.sqrt(((y-x)**2).sum(1).mean())*N**(1/3);x=y
            if u<1e-9:break
        A,ax=mats(x,phi,wa,C);p,e=pdip(x,phi,w,n,r0,dev,field(x,A,n,w,dev,phi));pb,s0,tr,an=stats(p);sy=(p+p.transpose(0,2,1))/2/pb-np.eye(3);sy-=np.trace(sy,axis1=1,axis2=2)[:,None,None]/3*np.eye(3)
        print(f'cycle {c}: moved {np.sqrt((((x-x0)-np.round(x-x0))**2).sum(1).mean())*N**(1/3):.4f} last step {u:.1e} first-order sum {E:.1e}; dipoles at r0: traceless {s0:.2e} trace {tr:.2e} antisym {an:.2e}; deformation rms {np.sqrt(((ax-1)**2).mean()):.4f} max {np.abs(ax-1).max():.3f} {time.time()-t0:.0f}s',flush=True)
        if c==0:out['rule+pos']=show('rule+position',x,A)
        if c<cyc-1:C=C+(z+1/3)*sy/soft(wa)**.5
    if cyc:out['equal']=show('equal dipoles',x,A)
    np.savez(sys.argv[8],x=x,x0=x0,A=A,ax=ax,C=C,phi=phi,w=w,n=n,r0=r0,n2b=m,F=json.dumps({k:{str(r):v for r,v in R.items()} for k,R in out.items()}))
