"""Static response of real spheres (own grid solver, projection scheme on the electric field): eps tensor and long-wave opacity F of patterns made by dip.py, with the edge width going to zero.
python sph.py OUT RATIO CELLS EDGE N CHI D SEEDS [DEV]   CELLS per unit length, EDGE = width of the erfc profile in units of the cell"""
import sys,json,os;from dip import *
def epsmap(x,L,a,w,n,r,dev):
    """1+(r-1) sum_i erfc((|x-x_i|-a)/w)/2 on the grid, non-overlapping spheres"""
    h=L/n;s=torch.zeros(n**3,dtype=F64,device=dev);m=int((a+4*w)/h)+2;g=torch.arange(-m,m+1,device=dev);G=torch.stack(torch.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3);X=torch.as_tensor(x,device=dev);c=torch.round(X/h).long()
    for b in range(0,len(X),64):
        i=(c[b:b+64,None]+G[None]);d=i*h-X[b:b+64,None];v=.5*torch.erfc((torch.sqrt((d**2).sum(-1))-a)/w);j=i%n;s.index_add_(0,(j[...,0]*n*n+j[...,1]*n+j[...,2]).ravel(),v.ravel())
    return 1+(r-1)*s.reshape(n,n,n)
class Stat:
    def __init__(s,eps,L):
        s.eps=eps;s.n=n=eps.shape[0];s.L=L;f=torch.fft.fftfreq(n,1/n,device=eps.device,dtype=F64);k=torch.stack(torch.meshgrid(f,f,f[:n//2+1].abs(),indexing='ij'));k=torch.where(k.abs()==n/2,0.,k);q=torch.sqrt((k**2).sum(0));q[q==0]=1;s.u=k/q;s.ax=(-3,-2,-1)
    def P(s,v):
        """projection on curl-free fields with zero mean"""
        F=torch.fft.rfftn(v,dim=s.ax);F=s.u*(s.u*F).sum(1,keepdim=True);F[...,0,0,0]=0;return torch.fft.irfftn(F,s=(s.n,)*3,dim=s.ax)
    def solve(s,tol=1e-7,mm=400):
        e=torch.eye(3,dtype=F64,device=s.eps.device)[:,:,None,None,None];b=-s.P(s.eps*e);x=torch.zeros_like(b);r=b.clone();p=r.clone();dot=lambda a,c:(a*c).sum((1,2,3,4),keepdim=True);rz=dot(r,r);r0=rz.clone();n=0
        while n<mm and float((rz/r0).max())>tol**2:
            q=s.P(s.eps*p);al=rz/dot(p,q);x+=al*p;r-=al*q;t=dot(r,r);p=r+(t/rz)*p;rz=t;n+=1
        s.it=n;return e+x
    def out(s,m,wl=None):
        """tensor and C(Q) = V(|D|^2+eps^2|E|^2)/3 per shell; wl = other weight of |E|^2 (reuses the last solution)"""
        E=s.E=s.solve() if wl is None else s.E;D=s.eps*E;T=D.mean((-3,-2,-1)).cpu().numpy();ee=np.trace(T)/3;h=half(m);F=torch.fft.rfftn(D,dim=s.ax,norm='forward');G=torch.fft.rfftn(E,dim=s.ax,norm='forward');i=torch.as_tensor(h%s.n,device=s.eps.device);C=s.L**3*(F[...,i[:,0],i[:,1],i[:,2]].abs()**2+(ee**2 if wl is None else wl)*G[...,i[:,0],i[:,1],i[:,2]].abs()**2).sum((0,1))/3;k=(h**2).sum(1);return T,[(int(v),float(C.cpu().numpy()[k==v].mean())) for v in np.unique(k)]
if __name__=='__main__':
    O,r,c,ed,N,chi,D=sys.argv[1],*map(float,sys.argv[2:8]);N=int(N);sd=range(*map(int,sys.argv[8].split(':')));dev=sys.argv[9] if len(sys.argv)>9 else 'cuda';L=N**(1/3);n=int(round(c*L/8))*8;w=ed*L/n;a=(3*.2/4/pi)**(1/3);T=[];C=[];t0=time.time()
    for s in sd:
        f=f'pts/{N}_{chi:g}_{D:g}_{s}.npy'
        if not os.path.exists(f):continue
        S=Stat(epsmap(np.load(f),L,a,w,n,r,dev),L);t,o=S.out(3);T.append(t);C.append(np.mean([v for _,v in o]))
    m,tr,tl=Fbox(T);v=np.array(C)/m**2;k=len(v);q=dict(ratio=r,n=n,w=w,N=N,chi=chi,D=D,seeds=k,eps=m,F=v.mean(),err=v.std(ddof=1)/k**.5,F_trace=N*tr.mean(),F_traceless=N*tl.mean(),it=S.it);open(O,'a').write(json.dumps(q)+'\n');print(f"spheres r={r:g} chi={chi:g} D={D:g} grid {n} ({.7256*n/L:.1f} cells per diameter) edge {w:.4f}: eps {m:.4f}  F(window) {v.mean():.3e}+-{q['err']:.1e}  F(box) trace {q['F_trace']:.1e} traceless {q['F_traceless']:.2e}+-{N*tl.std(ddof=1)/k**.5:.0e}  it {S.it} {time.time()-t0:.0f}s",flush=True)
