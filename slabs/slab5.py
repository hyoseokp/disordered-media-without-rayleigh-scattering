"""Transmission of a thick slab of index-3.46 (or other) spheres, full Maxwell in the time domain: dressed stealthy pattern against ordinary stealthy and random ones, same spheres, same fill.
python slab5.py OUT.jsonl KIND LX H SEED RATIO CELLS TMAX [CUTS]     KIND dress | shu20 | shu35 | rsa; CELLS per unit length; CUTS = thicknesses taken from the same sample"""
import sys,os,json,time
from dbox import *
import cupy as cp
from yee import Yee,make_slab
def tocp(t):return cp.from_dlpack(torch.utils.dlpack.to_dlpack(t.contiguous())) if t.is_cuda else cp.asarray(t.numpy())
def grid(K2=2.4554,L=16,m=36):
    """k outside in units of K2, away from the onsets of the lateral diffraction orders of the period L, where light leaves the slab along its surface and takes very long"""
    o=np.unique([(a*a+b*b)**.5 for a in range(9) for b in range(9)])[1:]*2*PI/L/K2;v=np.linspace(.15,.85,150);d=np.abs(v[:,None]-o).min(1);c=[]
    for q in np.array_split(np.arange(150),m):c.append(v[q[np.argmax(d[q])]])
    return np.array(c)
KK=grid()
def run(pos,Lx,H,phi,w,r,m,eo,K2,pol=0,npml=18,pad=4.,passes=14.,dec=4,stop=3e-4):
    """pos None = empty reference on a narrow grid. Returns complex plane spectra: order-resolved flux behind and in front"""
    dx=1/m;nx=int(round(Lx*m)) if pos is not None else 4;nz=int(round((H+2*pad)*m))+2*npml;z0=(npml*dx+pad);y=Yee((nx,nx,nz),dx,npml);lx=nx*dx;nref=eo**.5;freqs=KK*K2/nref;w0=.5*K2/nref;tau=3.03/(.35*K2/nref)      # outside the slab: permittivity eo, a little above the effective one of the slab, so there are no guided modes and almost no surface reflection; frequencies are given by k outside = .15 to .85 K2
    if pos is None:y.set_eps([cp.full((nx,nx,nz),1/eo,cp.float32) for _ in range(3)])
    else:
        p=torch.as_tensor(pos+np.array([0,0,z0]),device='cuda');A=[]
        for c in range(3):sh=[0.,0.,0.];sh[c]=.5;b=Box((lx,lx,nz*dx),(nx,nx,nz),phi,w,'cuda',sh);z=(torch.arange(nz,device='cuda',dtype=torch.float32)+sh[2])*dx-z0;q=.25*(1+torch.erf(z/w))*(1-torch.erf((z-H)/w));lt=float(os.environ.get('TAPER','10'));u=((torch.minimum(z,H-z))/max(lt,1e-6)).clamp(0,1);g=u*u*u*(10-15*u+6*u*u) if lt>0 else q;f=b.splat(p,torch.float32);A.append(tocp(1/(eo+g*(1+(r-1)*f-eo))));del b,f      # the contrast is switched on over a length lt at both faces
        y.set_eps(A);torch.cuda.empty_cache()
    ks=npml+2;kf=npml+int(.5*pad*m);kb=nz-npml-int(.5*pad*m);fq=cp.asarray(freqs,cp.float64);nf=len(freqs);S=cp.zeros((2,4,nf,nx,nx),cp.complex64);T=8*tau+H*nref*passes+2*pad;n=int(T/y.dt);iE=pol;t0=time.time();q1=int((8*tau+(H+2*pad)*nref)/y.dt)
    for q in range(n):
        if q>q1 and q%400==0 and float(max(abs(v[::2,::2]).max() for v in y.F[:2]))<stop:n=q;break
        y.step();t=q*y.dt
        if t<8*tau:y.F[iE][:,:,ks]+=cp.float32(np.exp(-((t-4*tau)/tau)**2)*np.sin(w0*(t-4*tau)))
        if q%dec==0:
            e=cp.exp(1j*fq*t).astype(cp.complex64)[:,None,None];h=cp.exp(1j*fq*(t-.5*y.dt)).astype(cp.complex64)[:,None,None]
            for a,k in enumerate((kf,kb)):
                S[a,0]+=e*y.F[0][:,:,k];S[a,1]+=e*y.F[1][:,:,k];S[a,2]+=h*(.5*(y.F[3][:,:,k]+y.F[3][:,:,k-1]));S[a,3]+=h*(.5*(y.F[4][:,:,k]+y.F[4][:,:,k-1]))
    left=float(max(abs(v).max() for v in y.F[:3]));cp.cuda.Device().synchronize();return S,dict(steps=n,cells=nx*nx*nz,rate=nx*nx*nz*n/(time.time()-t0),left=left)
def flux(E1,E2,H1,H2):return cp.asnumpy((E1*H2.conj()-E2*H1.conj()).real.mean((-2,-1)))
def analyse(S,S0,pol):
    """total and zero-order transmission and reflection"""
    m=lambda q:q.mean((-2,-1),keepdims=True);i=S0[1].mean((-2,-1),keepdims=True);I=flux(*S0[1]);b=S[1];T=flux(*b)/I;Tc=flux(*[m(q) for q in b])/I;inc=S0[0].mean((-2,-1),keepdims=True);f=S[0]-inc;R=-flux(*f)/I;Rc=-flux(*[m(q) for q in f])/I
    e=pol;t=cp.asnumpy((m(b[e])/i[e])[:,0,0]);return dict(T=T.round(7).tolist(),Tc=Tc.round(7).tolist(),R=R.round(7).tolist(),Rc=Rc.round(7).tolist(),t_re=t.real.round(6).tolist(),t_im=t.imag.round(6).tolist())
if __name__=='__main__':
    O,kind,Lx,H,sd,r,m,tm=sys.argv[1:9];Lx,H,r,m,tm=map(float,(Lx,H,r,m,tm));sd=int(sd);cuts=[float(c) for c in sys.argv[9].split(',')] if len(sys.argv)>9 else [H];phi,w=.2,float(os.environ.get('W','.12'));N=int(round(Lx*Lx*H));B=(Lx,Lx,H);dev='cuda';K=lambda c:(36*PI**2*c)**(1/3);K2=(12*PI**2*float(os.environ.get('FRAC','.75'))/6)**(1/3);tag=f'{kind}_L{Lx:g}_H{H:g}_r{r:g}_s{sd}';os.makedirs('pat',exist_ok=True);info={};t0=time.time();f=f'pat/{tag}.npz'
    if os.path.exists(f):x=np.load(f)['x']
    else:
        if kind=='rsa':x=make_slab(int(Lx),H,0,phi,sd,dev,'rsa')[0]
        else:x=stealthy(N,B,K(.35 if kind=='shu35' else .2),phi,sd,dev)
        if kind=='dress':
            n=[2*int(round(b*m/2)) for b in B];x0=x;x,info=dress(B,n,phi,w,r,K2,x0,dev,tmax=tm,save=f'pat/{tag}_run.npy')
        np.savez(f,x=x,**info)
    torch.cuda.empty_cache();rr=float(os.environ.get('RR',r))                                          # RR = permittivity ratio of the spheres in the run, if not the one of the design
    d=Dress(B,[2*int(round(b*m/2)) for b in B],phi,w,rr,K2,dev);eps,E=d.fields(torch.as_tensor(x,device=dev));ee=[float((eps*E[i,i]).mean()) for i in range(3)];del d,eps,E;torch.cuda.empty_cache();eo=float(os.environ.get('EOUT','0')) or 1.03*float(np.mean(ee[:2]));print(f'effective permittivity {np.round(ee,4).tolist()} outside {eo:.4f}',flush=True)
    for h in cuts:
        S0=run(None,Lx,h,phi,w,rr,m,eo,K2)[0]
        for pol in (0,1):
            c=x[x[:,2]<h];S,i=run(c,Lx,h,phi,w,rr,m,eo,K2,pol=pol);R0=S0 if pol==0 else run(None,Lx,h,phi,w,rr,m,eo,K2,pol=1)[0];a=analyse(S,R0,pol);del S;q=dict(tag=tag,kind=kind,Lx=Lx,H=h,Hfull=H,taper=float(os.environ.get('TAPER','10')),seed=sd,ratio=r,run_ratio=rr,eps_eff=ee,eout=eo,m=m,w=w,phi=phi,K2=K2,N=len(c),pol=pol,k_over_K2=KK.tolist(),info=info,run=i,**a);open(O,'a').write(json.dumps(q)+'\n')
            T,Tc,R=map(np.array,(a['T'],a['Tc'],a['R']));j=[2,7,12,16,20,28];print(f"RESULT {tag} H={h:g} run ratio {rr:g} taper {q['taper']:g} outside {q['eout']:g} pol {pol} k/K2 {[round(float(KK[k]),2) for k in j]} lost from the beam {[f'{v:.2e}' for v in (1-Tc-np.array(a['Rc']))[j]]} scattered {[f'{v:.2e}' for v in (T-Tc+R-np.array(a['Rc']))[j]]} T+R-1 max {np.abs(T+R-1).max():.1e} mean {np.abs(T+R-1).mean():.1e} left {i['left']:.1e} {i['rate']:.2e} cells/s {time.time()-t0:.0f}s",flush=True);cp.get_default_memory_pool().free_all_blocks()
