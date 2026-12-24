"""Static fields of a periodic slab pattern in single precision, all orders in the contrast: scattering floor F, effective permittivity, relaxation at one permittivity ratio.
1/(k l) = k^3 F/(6 pi); F = V <|D(Q)|^2 + ee^2 |E(Q)|^2>/(3 ee^2), mean over 0 < |Q| <= K2 and three applied fields, ee = effective permittivity / matrix permittivity."""
from dbox import *
DEV='cpu' if os.environ.get('CPU') else 'cuda'                                  # CPU=1: tests without a GPU
torch.backends.cuda.matmul.allow_tf32=False
class Cut:
    """permittivity with cut cells, share q of the particle and interface normal n: harmonic mean along n, arithmetic mean across; acts on (field, component, grid)"""
    def __init__(s,q,n,r):s.e=1+(r-1)*q;s.c=1/(1+(1/r-1)*q)-s.e;s.n=n
    def __mul__(s,v):return s.e*v+s.c*s.n*(s.n*v).sum(1,keepdim=True)
class Stat(Dress):
    """Dress of dbox.py with single precision fields; positions stay double. x = positions, or a map (q, n) of Cut"""
    def __init__(s,B,m,phi,w,K2,dev,ratio=12.,tol=1e-5):
        super().__init__(B,[2*int(round(b*m/2)) for b in B],phi,w,ratio,K2,dev,tol)
        for n in ('gx','gy','gz','iq2','wz'):setattr(s,n,getattr(s,n).float())
    def splat(s,x):return super().splat(x,torch.float32)
    def fields(s,x):
        if isinstance(x,tuple):eps=Cut(*x,s.ratio);b=s.div(eps*torch.eye(3,device=s.dev)[:,:,None,None,None].expand(3,3,*s.n))
        else:eps=1+(s.ratio-1)*s.splat(x);b=s.F(eps);b=torch.stack([1j*g*b for g in (s.gx,s.gy,s.gz)])
        s.psi=s.pcg(eps,b,s.psi);del b;E=s.grad(s.psi)
        for i in range(3):E[i,i]+=1
        return eps,E
    def floor(s,x,ratio):
        """F and effective permittivity"""
        s.ratio,s.psi=ratio,None;eps,E=s.fields(x);D=eps*E;del eps;ee=sum(float(D[i,i].mean(dtype=F8)) for i in range(3))/3;t=lambda v:sum(.5*float((((s.F(v[i])*s.m).abs()**2).double()*s.wz).sum()) for i in range(3));s.psi=None;return s.V*(t(D)+ee**2*t(E))/s.M/3/ee**2,ee
class Relax:
    """J/J0 + core: all orders of the static scattering at one ratio, |Q| <= K2; core = object with the hard-core part (Rule of pts.py)"""
    def __init__(s,st,core,x0):s.st,s.c=st,core;st.psi=st.lam=None;s.J0=None;s(x0)
    def __call__(s,x):J,g=s.st.J(x);s.J0=s.J0 or J;e,v=s.c.core(x);s.last=(J/s.J0,e);return J/s.J0+e,g/s.J0+v
