"""Cure by particle shape: the points stay an ordinary stealthy pattern, every sphere becomes a slightly deformed ellipsoid whose depolarisation tensor cancels the
dipole field of its neighbours:  L_i - 1/3 = v (t_i - 1/3),  t_i = sum_j T(r_i-r_j).  Volume of every particle unchanged.
python ell.py KIND_FILE PHI W n RATIOS [SCALE,..]"""
import sys
from dressed import *
from dip import Ew,IJ
from scipy.special import elliprd
def tens(x):
    t=Ew(len(x)).t(torch.as_tensor(x)).numpy();T=np.zeros((len(x),3,3))
    for k,(i,j) in enumerate(IJ):T[:,i,j]=T[:,j,i]=t[k]
    return T
def Lfac(ax):
    """depolarisation factors of an ellipsoid with semi-axes ax (..,3)"""
    a,b,c=ax[...,0],ax[...,1],ax[...,2];f=a*b*c/3;return np.stack([f*elliprd(b*b,c*c,a*a),f*elliprd(a*a,c*c,b*b),f*elliprd(a*a,b*b,c*c)],-1)
def axes(L,it=60):
    """semi-axes (product 1) with depolarisation factors L (..,3), sum 1"""
    e=-(L-1/3)*2.5
    for _ in range(it):
        ax=np.exp(e-e.mean(-1,keepdims=True));d=L-Lfac(ax);e=np.log(ax)-2.5*d
        if np.abs(d).max()<1e-13:break
    return np.exp(e-e.mean(-1,keepdims=True)),np.abs(d).max()
def soft(wa):
    """int s^2 / int s of a soft sphere: factor of its second-order self term"""
    q=np.linspace(1e-4,400,400001);f=3*(np.sin(q)-q*np.cos(q))/q**3;return float((f**2*q*q*np.exp(-(wa*q)**2/2)).sum()/(f**2*q*q).sum())
def shape(x,phi,scale=1.):
    """matrices A_i (N,3,3): particle i = {A_i u, |u|<1}"""
    T=tens(x);v=phi;a=(3*phi/4/np.pi)**(1/3);w,V=np.linalg.eigh(T-np.eye(3)/3);ax,err=axes(1/3+scale*v*w);return a*np.einsum('nij,nj,nkj->nik',V,ax,V),ax,w
def field(x,A,n,w,dev,phi):
    """indicator of the ellipsoids on the grid (exact Fourier coefficients); the soft edge is deformed together with the particle"""
    N=len(x);L=N**(1/3);G=gvec(n,L,dev);h=n//2+1;g=G[...,:h].reshape(3,-1);q2=(g**2).sum(0);gs=phi/L**3;wa=w/(3*phi/4/np.pi)**(1/3);f=freq(n,dev);X=torch.as_tensor(x,device=dev);B=torch.as_tensor(A,device=dev);c=torch.zeros(g.shape[1],dtype=torch.complex128,device=dev);ph=-2*np.pi*X[:,:,None]*f;t=torch.complex(torch.cos(ph),torch.sin(ph))
    for i in range(N):
        s=torch.sqrt(((B[i]@g)**2).sum(0));F=torch.where(s>1e-3,3*(torch.sin(s)-s*torch.cos(s))/torch.where(s>0,s,1.)**3,1-s**2/10)*torch.exp(-(wa*s)**2/4)*float(np.linalg.det(A[i])/(3*phi/4/np.pi));c+=F*(t[i,0][:,None,None]*t[i,1][None,:,None]*t[i,2][None,None,:h]).reshape(-1)
    c=(c*gs).view(n,n,h)
    if n%2==0:c[n//2]=0;c[:,n//2]=0;c[:,:,n//2]=0
    return torch.fft.irfftn(c,s=(n,n,n),norm='forward')
class Map(Dressed):
    """static solver on a given map"""
    def __init__(s,N,n2,phi,r,w,n,dev,sf,tol=1e-9):super().__init__(N,n2,phi,r,w,n,.5,dev,tol=tol);s.sf=sf
    def sfield(s,x):return s.sf
def F_map(sf,N,phi,w,n,rs,n2,dev):
    R={}
    for r in rs:
        en=Map(N,n2,phi,r,w,n,dev,sf);eps,E,Dq,Eq=en.amp(None);e=(eps*E).mean((-3,-2,-1)).cpu().numpy();ee=np.trace(e)/3;a=((Dq.abs()**2).sum((0,1))+ee**2*(Eq.abs()**2).sum((0,1))).cpu().numpy();q=(en.Q**2).sum(1);R[r]=(float(ee),{int(m):float(N*a[q==m].mean()/3/ee**2) for m in np.unique(q)});del en
    return R
if __name__=='__main__':
    from fval import low
    d=np.load(sys.argv[1]);key='x0' if len(sys.argv)>7 and sys.argv[7]=='x0' else 'x';x=d[key];phi,w,n=float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]);rs=[float(t) for t in sys.argv[5].split(',')];N=len(x)
    for sc in [float(t) for t in sys.argv[6].split(',')]:
        A,ax,ev=shape(x,phi,sc/soft(w/(3*phi/4/np.pi)**(1/3)));sf=field(x,A,n,w,'cuda',phi);R=F_map(sf,N,phi,w,n,rs,13,'cuda');print(f'scale {sc}: rms deformation {np.sqrt(((ax-1)**2).mean()):.4f} max {np.abs(ax-1).max():.3f} rms tau {np.sqrt((ev**2).mean()):.4f}',' '.join(f'r={r:g} F(<=4) {low(F,4):.2e} F(<=13) {low(F,13):.2e}' for r,(ee,F) in R.items()),flush=True)
