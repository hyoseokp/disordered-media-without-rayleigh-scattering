"""A broadband pulse through a slab cut from a pattern, full Maxwell on the Yee grid.  python wave.py OUT KIND RATIO FACE CUTS [PASSES [EPOS ERAD]]
KIND = pattern out/pat_KIND.npz (waits for it); FACE soft = contrast switched on over 10 spacings, matrix permittivity adjusted so that the local effective permittivity is constant, sharp = plane cut through the spheres;
CUTS = H,H,.. (thickness, cut from the start of the pattern; a letter x or y behind the number = that polarisation only); PASSES = length of the record in transit times; EPOS, ERAD = rms errors of position (three components together, in spacings) and radius (relative)"""
import sys,os,json,time
from floor import *
from scipy.special import erf as erf0
from scipy.interpolate import CubicSpline
if os.environ.get('CPU'):from cpuyee import Yee,Yee2
else:
    import cupy as cp
    from yee import Yee as Yee0
    from yee2 import Yee2 as Yee20
    def tocp(t):return cp.from_dlpack(torch.utils.dlpack.to_dlpack(t.contiguous()))
    def own(C):
        """the tested kernels with fields and permittivity allocated by torch"""
        class Y(C):
            def __init__(s,shape,dx,npml):
                super().__init__(shape,dx,npml);s.t=[torch.zeros(shape,device='cuda') for _ in range(6)];s.F=[tocp(v) for v in s.t]
                if C is Yee20:s.d=[torch.zeros(shape,device='cuda') for _ in range(3)];s.D=[tocp(v) for v in s.d]
            def set_eps(s,a):s.ta=a;s.a=[tocp(v) for v in a]
        return Y
    Yee,Yee2=own(Yee0),own(Yee20)
PL={'x':(0,),'y':(1,)}
NPML,PAD,A=18,4.,6                                                        # absorber cells, empty space on both sides, lateral orders -A..A
def onsets(L,K2):return np.unique([(a*a+b*b)**.5 for a in range(12) for b in range(12)])[1:]*2*PI/L/K2
def medium(P,H,z0,r,face,eo,m,dev,err=(0.,0.),seed=0,back=PAD):
    """1/eps at the three electric field points of the Yee grid; with P['full'] (particles from a map) also xy, xz, yz of the inverse tensor at the cell corners, for yee2.py"""
    x,B,phi,w=P['x'],P['B'],float(P['phi']),float(P['w']);S=P.get('map');a=(3*phi/4/PI)**(1/3);g=np.random.default_rng(500+seed);x=x+err[0]/3**.5*g.normal(size=x.shape);rad=a*(1+err[1]*g.normal(size=len(x)));dx=1/m;nx=int(round(B[0]*m));nz=int(round((H+PAD+back)*m))+2*NPML;zs=NPML*dx+PAD;q=[];c=[]
    for s in (-B[2],0,B[2]):
        z=x[:,2]+s-z0;k=(z>-1)&(z<H+1) if face!='old' else (z>=0)&(z<H)&(s==0);q.append(np.c_[x[k,:2],z[k]+zs]);c.append(rad[k])
    q,c=torch.as_tensor(np.concatenate(q),device=dev),torch.as_tensor(np.concatenate(c),device=dev);t=lambda R:(R-1)/(R+2);f=CubicSpline(np.r_[0,t(P['ratio'])],np.r_[1,P['ee']]) if face=='soft' else None;out=[]
    for i,(j1,j2) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))[:6 if P.get('full') else 3]):
        sh=[.5*(l==i) for l in range(3)]
        if S is None:
            b=Box((B[0],B[0],nz*dx),(nx,nx,nz),phi,w,dev,sh);s=torch.zeros(nx*nx*nz,device=dev)
            for y,d in zip(q.split(b.ch),c.split(b.ch)):j,e=b._p(y);s.index_add_(0,j.view(-1),prof(e.norm(dim=-1),d[:,None],w)[0].view(-1).float())
            s=s.view(nx,nx,nz);E=lambda R:1+(R-1)*s
        else:
            from einc import at
            s,n=at(S,[2*torch.arange(k,device=dev)+(l==i)+(l==2)*2*int(round((z0-zs)*m)) for l,k in enumerate((nx,nx,nz))]);v2=n[j1]*n[j2];del n;E=None
        z=(np.arange(nz)+sh[2])*dx-zs;u=np.clip(np.minimum(z,H-z)/10,0,1);v=u**3*(10-15*u+6*u*u);T=lambda n:torch.as_tensor(n,device=dev,dtype=torch.float32)
        R=1+(r-1)*v if face=='soft' else r;v=v if face=='old' else .25*(1+erf0(z/w))*(1-erf0((z-H)/w));g=eo/f(t(R)) if face=='soft' else 0
        if E:out.append(1/(T(g)*E(T(R))) if face=='soft' else 1/(eo+T(v)*(E(r)-eo)))
        else:                                                                 # e1, e2 = matrix and particle at this height; harmonic mean along the interface normal, arithmetic mean across
            e1,e2=(T(g),T(g*R)) if face=='soft' else (T(eo+v*(1-eo)),T(eo+v*(r-eo)));lo=1/((1-s)*e1+s*e2);out.append(v2*((1-s)/e1+s/e2-lo)+(lo if i<3 else 0));del lo,v2
        del s
    return positive(out) if len(out)>3 else out
def positive(o,lim=.95):
    """keeps the discrete tensor positive, so that the fields stay bounded over any number of steps: with h = harmonic mean of the two neighbouring values of xx, yy, zz the 3 x 3 matrix at every corner must be positive; its off-diagonal terms are made smaller where it is not"""
    h=[((1/c+1/torch.roll(c,1,a))/2).sqrt() for a,c in enumerate(o[:3])];a,b,c=o[3]*h[0]*h[1],o[4]*h[0]*h[2],o[5]*h[1]*h[2];del h;S=((a*a+b*b+c*c)/3).clamp_min(1e-20).sqrt();v=-2*S*torch.cos(torch.acos((a*b*c/S**3).clamp(-1,1))/3+2*PI/3);del a,b,c,S;k=(lim/v.clamp_min(1e-9)).clamp(max=1.)
    print(f'  tensor: largest off-diagonal part {float(v.max()):.3f} of the limit 1, corners made smaller {int((k<1).sum())} of {k.numel()}',flush=True)
    for q in o[3:]:q*=k
    return o
def run(eps,nx,nz,m,H,eo,K2,ks,pol,passes,dec=12,win=.3,stop=1e-5,dev=DEV,cut=None):
    """complex amplitudes [plane in front, plane behind][Ex,Ey,Hx,Hy][k][order x][order y]; ks = k inside (= sqrt(eo) w) in units of K2; win = part of the record that is faded out; cut = k at which the field along the slab is kept (plane y = L/2)"""
    dx=1/m;gap=(nz-2*NPML)/m-H;full=len(eps)>3;y=(Yee2 if full else Yee)((nx,nx,nz),dx,NPML);y.set_eps(eps);F=y.t;n0=eo**.5;w0=.5*K2/n0;tau=3.03/(.35*K2/n0);kf,kb=NPML+int(.5*PAD*m),nz-NPML-int(.5*PAD*m);N=int((8*tau+H*n0*passes+gap)/y.dt);o=torch.arange(-A,A+1,device=dev);X=torch.exp(-2j*PI/nx*o[:,None]*torch.arange(nx,device=dev)[None]).to(torch.complex64)/nx;rec=torch.zeros((N+dec-1)//dec,2,4,2*A+1,2*A+1,dtype=torch.complex64,device=dev);t0=time.time();q1=int((8*tau+(H+gap)*n0)/y.dt);Z=torch.zeros(nx,nz,dtype=torch.complex64,device=dev) if cut else None
    for q in range(N):
        if q>q1 and q%500==0:
            a=float(max(v[::2,::2].abs().max() for v in F[:2]))
            if not a<1e3:raise SystemExit(f'fields grow: {a} at step {q}')
            if a<stop:N=q;break
        y.step();t=q*y.dt
        if t<8*tau:
            a=float(np.exp(-((t-4*tau)/tau)**2)*np.sin(w0*(t-4*tau)));F[pol][:,:,NPML+2]+=a
            if full:y.d[pol][:,:,NPML+2]+=a*eo
        if q%dec==0:f=torch.stack([c for k in (kf,kb) for c in (F[0][:,:,k],F[1][:,:,k],.5*(F[3][:,:,k]+F[3][:,:,k-1]),.5*(F[4][:,:,k]+F[4][:,:,k-1]))]);rec[q//dec]=(X@f.to(torch.complex64)@X.T).view(2,4,2*A+1,2*A+1)
        if cut and q%dec==0:Z+=complex(np.cos(PI/2*np.clip((q/N-1+win)/win,0,1))**2*np.exp(1j*cut*K2/n0*t))*F[pol][:,nx//2]
    left=float(max(v.abs().max() for v in F[:3]));sec=time.time()-t0;n=(N+dec-1)//dec;t=torch.arange(n,device=dev,dtype=F8)*dec*y.dt;w=torch.as_tensor(np.asarray(ks)*K2/n0,device=dev);del y,F
    def spec(frac):
        """spectra of the first part of the record"""
        k=int(n*frac);u=((t[:k]/t[k-1]-1+win)/win).clamp(0,1) if win else torch.zeros(k,device=dev,dtype=F8);e=torch.cos(PI/2*u)**2*torch.exp(1j*w[:,None]*t[:k]);S=(e.to(torch.complex64)@rec[:k].reshape(k,-1)).view(len(w),2,4,2*A+1,2*A+1);S[:,:,2:]*=torch.exp(-.5j*w*(y_dt)).to(torch.complex64)[:,None,None,None,None];return S.movedim(0,2)
    y_dt=t[1]/dec;return spec,dict(steps=N,cells=nx*nx*nz,rate=nx*nx*nz*N/sec,sec=sec,left=left),Z
def shares(S,S0,pol):
    """zero-order transmission and reflection, side orders forward and backward, complex transmission; S0 = empty reference"""
    fl=lambda E1,E2,H1,H2:(E1*H2.conj()-E2*H1.conj()).real.double();I=fl(*S0[1])[:,A,A];f=S[0].clone();f[:,:,A,A]-=S0[0][:,:,A,A];Fb,Ff=fl(*S[1])/I[:,None,None],-fl(*f)/I[:,None,None];T,R=Fb[:,A,A].clone(),Ff[:,A,A].clone();Fb[:,A,A]=0;Ff[:,A,A]=0;return T,R,Fb.sum((1,2)),Ff.sum((1,2)),S[1,pol,:,A,A]/S0[1,pol,:,A,A]
def slab(P,H,z0,r,face,passes=6.,err=(0.,0.),seed=0,m=9,eo=None,ks=np.linspace(.13,.76,190),dec=12,win=.3,stop=1e-5,dev=DEV,pols=(0,1),pic=None):
    """one slab, both polarisations; list of results. pic = file for the field along the slab at k = .57 K2: E_y/incident amplitude and permittivity in the plane y = L/2, with 20 spacings of empty space behind the slab"""
    back=20. if pic else PAD;K2=float(P['K2']);eo=eo or float(P['ee'][list(P['ratio']).index(r)]);nx=int(round(P['B'][0]*m));nz=int(round((H+PAD+back)*m))+2*NPML;t0=time.time();e=medium(P,H,z0,r,face,eo,m,dev,err,seed,back);t1=time.time();O=[]
    for pol in pols:
        S0,_,_=run([torch.full((4,4,nz),v,device=dev) for v in (1/eo,1/eo,1/eo,0.,0.,0.)[:len(e)]],4,nz,m,H,eo,K2,ks,pol,passes if not win else 1.6,dec,0,0.,dev);S0=S0(1.);j=int(np.argmin(np.abs(ks-.57)));S,i,Z=run(e,nx,nz,m,H,eo,K2,ks,pol,passes,dec,win,stop,dev,float(ks[j]) if pic and pol else None);q=[shares(S(f),S0,pol) for f in (1.,.7)];g=lambda v:[float(f'{c:.5g}') for c in v.cpu().numpy()];T,R,B,Fr,t=q[0]
        O.append(dict(H=H,z0=z0,ratio=r,face=face,err=list(err),pol=pol,m=m,eo=eo,K2=K2,passes=passes,k=np.round(ks,5).tolist(),T=g(T),R=g(R),fwd=g(B),bwd=g(Fr),early=g(q[1][2]+q[1][3]),t_re=g(t.real),t_im=g(t.imag),run=i))
        if Z is not None:np.savez_compressed(pic,E=(Z/S0[0,pol,j,A,A]).cpu().numpy(),eps=(1/e[pol][:,nx//2]).cpu().numpy(),k=ks[j],K2=K2,eo=eo,dx=1/m,z=np.arange(nz)/m-NPML/m-PAD,H=H)
        del S,q,Z
    return O
PIC=('ball','sh20','einc')                                                 # media whose field along the slab is kept, ratio 12, soft faces, thickness 200 and 400
def pic(kind,H,r,face,err=(0.,0.)):return f'out/cut_{kind}_H{H:g}.npz' if kind in PIC and r==12 and face=='soft' and H in (200,400) and not any(err) else None
def report(O,kind,rows,t0):
    for q in rows:
        q=dict(kind=kind,**q);open(f'{O}_{os.environ.get("CUDA_VISIBLE_DEVICES","")}_{os.getpid()}.jsonl','a').write(json.dumps(q)+'\n');k,s=np.array(q['k']),np.array(q['fwd'])+np.array(q['bwd']);b=[(k>a-.03)&(k<a+.03) for a in (.2,.3,.4,.5,.6,.7)];i=q['run'];g=lambda v:' '.join(f'{np.asarray(v)[j].mean():.2e}' for j in b)
        print(f"RESULT {kind} r={q['ratio']:g} {q['face']} H={q['H']:g} z0={q['z0']:g} err {q['err']} pol {q['pol']} k/K2 .2-.7 scattered {g(s)} lost from the beam {g(1-np.array(q['T'])-np.array(q['R']))} record cut to .7 {g(q['early'])} steps {i['steps']} left {i['left']:.1e} {i['rate']:.2e} cells/s {time.time()-t0:.0f}s",flush=True)
if __name__=='__main__':
    from pat import wait
    O,kind,r,face,cuts=sys.argv[1:6];ps=float(sys.argv[6]) if len(sys.argv)>6 else 6.;err=tuple(map(float,sys.argv[7:9])) if len(sys.argv)>8 else (0.,0.);d=np.load(wait(f'out/pat_{kind}.npz'));P={k:d[k] for k in ('x','B','phi','w','K2','ratio','ee')};t0=time.time()
    for c in cuts.split(','):H=float(c.strip('xy'));report(O,kind,slab(P,H,0.,float(r),face,ps,err,pols=PL.get(c[-1],(0,1)),pic=pic(kind,H,float(r),face,err)),t0)
