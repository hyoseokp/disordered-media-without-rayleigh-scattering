"""Dipole moment of every particle from the exact static solution (cells = nearest particle) and its statistics.
python pfield.py PHI W n RATIO KEY:FILE [..]"""
import sys
from ell import *
def pdip(x,phi,w,n,r,dev='cuda',sf=None,tol=1e-9):
    """p[i,a,b] = moment along a of particle i in a unit mean field along b (times density 1), effective tensor"""
    N=len(x);L=N**(1/3);sf=indicator(torch.as_tensor(x),L,phi,n,w,dev) if sf is None else sf;en=Map(N,4,phi,r,w,n,dev,sf,tol=tol);eps,E=en.fields(None);g=np.stack(np.meshgrid(*[np.arange(n)/n]*3,indexing='ij'),-1).reshape(-1,3);y=x%1.;y[y>=1]=0;own=torch.as_tensor(cKDTree(y,boxsize=1.).query(g)[1],device=dev)
    P=((eps-1)*E).reshape(3,3,-1);p=torch.zeros(3,3,N,dtype=torch.float64,device=dev);p.index_add_(2,own,P);p=(p*(L/n)**3).cpu().numpy();e=(eps*E).mean((-3,-2,-1)).cpu().numpy();return p.transpose(2,1,0),e
def stats(p):
    """rms of the traceless symmetric, trace and antisymmetric parts of p_i/<p> - 1 (sum of squares over components)"""
    pb=np.trace(p.mean(0))/3;d=p/pb-np.eye(3);s=(d+d.transpose(0,2,1))/2;a=(d-d.transpose(0,2,1))/2;t=np.trace(s,axis1=1,axis2=2)/3;s0=s-t[:,None,None]*np.eye(3);return pb,(s0**2).sum((1,2)).mean()**.5,(3*t**2).mean()**.5,(a**2).sum((1,2)).mean()**.5
def spec(p,x,m):
    """long-wave spectral density per particle of p_i/<p>-1: |sum d_i exp(-iQr)|^2/N, averaged over |Q|^2<=m, traceless, trace, antisymmetric"""
    pb=np.trace(p.mean(0))/3;d=p/pb;ph=np.exp(-2j*np.pi*(x@half_ball(m).T));A=np.einsum('nab,nq->abq',d,ph);s=(A+A.transpose(1,0,2))/2;a=(A-A.transpose(1,0,2))/2;t=np.einsum('aaq->q',s)/3;s0=s-t*np.eye(3)[:,:,None];N=len(x);return [(np.abs(v)**2).sum()/N/ph.shape[1] for v in (s0,np.sqrt(3)*t,a)]
if __name__=='__main__':
    phi,w,n,r=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4])
    for kf in sys.argv[5:]:
        k,f=kf.split(':',1);d=np.load(f);x=d[k];p,e=pdip(x,phi,w,n,r);t=tens(x)-np.eye(3)/3;pb,s0,tr,an=stats(p);sy=(p+p.transpose(0,2,1))/2/pb-np.eye(3);sy-=np.trace(sy,axis1=1,axis2=2)[:,None,None]/3*np.eye(3);c=(sy*t).sum()/np.sqrt((sy**2).sum()*(t**2).sum());sl=(sy*t).sum()/(t**2).sum();sp=spec(p,x,int(d['n2b']))
        print(f'{os.path.basename(f)} {k} r={r}: mean dipole {pb:.4f} (eps_eff-1 {np.trace(e)/3-1:.4f}); rms deviation: traceless {s0:.4f} trace {tr:.4f} antisym {an:.4f}; correlation with tau_i {c:.3f}, slope {sl:.3f}; long-wave spectral density traceless {sp[0]:.2e} trace {sp[1]:.2e} antisym {sp[2]:.2e}',flush=True)
