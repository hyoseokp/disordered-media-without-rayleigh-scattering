"""Slabs of Fig. 4 (identical spheres and shaped particles at the same random positions) with TorchFDTD.
TorchFDTD: time stepping of E and H with the inverse permittivity tensor, absorbing layers, source sheet, frequency monitors. Everything goes through its project interface (Simulation, Metric, FieldMonitor).
Not TorchFDTD: the inverse permittivity on the grid. It is made by medium() of wave.py from the stored positions and heights and handed over as an external Metric: diagonal terms on the electric edges, off-diagonal terms on the nodes.
Units: mean spacing a = 1 um in the solver, c = 1 outside of it."""
import json,math,os,sys,time,warnings
H0=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H0);warnings.filterwarnings('ignore',category=SyntaxWarning)
import numpy as np,torch
import torchfdtd as tf
from torchfdtd.hodge import GENERAL,Metric
from wave import medium,shares,PAD,A                                           # medium, power shares, empty space on both sides (4), lateral orders -A..A
C0=299792458e6;NPML=18;KS=np.linspace(.13,.76,190);DEC=12;PI=np.pi              # um/s; absorber cells; k in units of K2; steps between samples of the record
def metric(e):
    """TorchFDTD metric (edges and nodes, order z y x) from the arrays of medium() (order x y z). Every node value is shared by four pairs of edges"""
    top=lambda v:torch.cat([v,v[-1:]])[None].contiguous();z=lambda v:v.permute(2,1,0);s=(top(z(e[0]).sqrt()),top(z(e[1]).sqrt()),z(e[2]).sqrt()[None].contiguous())
    if len(e)==3:return Metric(index=12**.5,scales=s)
    n=e[0].shape;o=torch.empty((1,n[2]+1,12,n[1],n[0]),device=e[0].device,dtype=e[0].dtype)
    for q in range(3):o[0,:-1,4*q:4*q+4]=(z(e[3+q])/4)[:,None];o[0,-1,4*q:4*q+4]=o[0,-2,4*q:4*q+4]
    return Metric(index=12**.5,scales=s,pairs=o)
def admit(cells,dev):
    """memory check with the measured need. The check of TorchFDTD counts the metric, which is on the card already, once more. Measured peak with the full tensor: 208 bytes per cell, 60 of them the metric (45.9 GB for 2.2e8 cells); 160 bytes per cell must therefore be free"""
    if dev!='cuda':return
    from torchfdtd import cuda_memory as c
    torch.cuda.empty_cache();free,total=torch.cuda.mem_get_info();print(f'  memory: free {free/1e9:.1f} of {total/1e9:.1f} GB, needed {160*cells/1e9:.1f}',flush=True)
    assert 160*cells<.95*free,'not enough memory'
    c.cuda_mem_info=lambda device=None:(10**13,10**13)
def certify(e):
    """TorchFDTD accepts an external tensor only if every diagonal value exceeds the sum of the off-diagonal values that act on the same edge (a sufficient condition for stability). At the few nodes next to an edge that fails, the off-diagonal terms are made smaller until it holds. Returns the share of the nodes changed and the smallest factor"""
    p=[v.abs() for v in e[3:]];S=[p[0]+p[1],p[0]+p[2],p[1]+p[2]];f=torch.ones_like(e[0])
    for a in range(3):r=(S[a]+torch.roll(S[a],-1,a))/2;c=(.999*e[a]/r.clamp_min(1e-30)).clamp(max=1.);c[r<.999*e[a]]=1.;f=torch.minimum(f,torch.minimum(c,torch.roll(c,1,a)))
    for v in e[3:]:v*=f
    return dict(nodes=int((f<1).sum()),share=float((f<1).double().mean()),least=float(f.min()))
def orders(p,n,m,off=A):
    """amplitudes [Ex,Ey,Hx,Hy][k][order x][order y] of a frequency plane. The monitor takes means of two neighbours where a component is not stored at the sample point; that factor cos(k_t dx/2) is divided out"""
    x=p['points_um'].reshape(*p['shape'][:2],3);f=p['fields'].reshape(-1,*x.shape[:2],4);X=[(x[:,0,0]+n/m/2)*m,(x[0,:,1]+n/m/2)*m];o=np.arange(-off,off+1);r=[]
    for c,h in enumerate(((.5,0),(0,.5),(0,.5),(.5,0))):
        w=[]
        for a in (0,1):
            on=abs((X[a][0]-h[a])%1-.5)>.25;w.append(np.exp(-2j*PI/n*np.outer(o,X[a]))/len(X[a])/(1 if on else np.where(abs(np.cos(PI*o/n))>.1,np.cos(PI*o/n),1)[:,None]))
        r.append(w[0]@f[...,c]@w[1].T)
    return np.stack(r)
def run(M,n,nz,m,H,eo,K2,pol,passes,cf,dev='cuda',cut=None,win=.3,alpha=.05,sig=1.52,ks=KS,ds=0):
    """one pulse; amplitudes at the plane in front and the plane behind for the whole record and for its first 70 %, information, field in the plane y = L/2 at k = cut"""
    if dev=='cuda':torch.cuda.reset_peak_memory_stats()
    t0=time.time();dx=1/m;n0=eo**.5;w0=.5*K2/n0;tau=3.03/(.35*K2/n0);gap=(nz-2*NPML)/m-H;dt=cf*dx;N=int((8*tau+H*n0*passes+gap)/dt);L=n*dx;Z=nz*dx;T=N*dt;S=(L,L,Z);z=lambda i:i*dx-Z/2;kf,kb=NPML+int(.5*PAD*m),nz-NPML-int(.5*PAD*m)
    face={x+s:dict(kind='periodic') for x in 'xy' for s in ('_min','_max')};face.update({'z'+s:dict(kind='pml',layers=NPML,alpha=alpha/m,alpha_polynomial=1,polynomial=3,sigma_scale=sig) for s in ('_min','_max')})
    r=tf.Region(dimension='3d',size=S,mesh=dx,steps=N,backend=dev,precision='float32',material_sampling='yee',courant_factor=cf*3**.5,boundaries=face,memory_mode='resident',execution_mode='resident',cuda_kernel='fused' if dev=='cuda' else 'torch',run_control=dict(divergence_check=False))
    assert tuple(r.shape)==(n,n,nz) and abs(r.time_step*C0/dt-1)<1e-9
    src=[tf.Source(kind='plane',normal='z',name='s',center=(0,0,z(NPML+2)),size=(L,L,0),component=('Ex','Ey')[pol],wavelength=2*PI/w0,pulse='gaussian',time_definition='standard',pulse_length=2*math.sqrt(math.log(2))*tau/2**.5/C0,pulse_offset=4*tau/C0)]
    def sp(k,part):                                                             # window 1, then a Gaussian fall over the last 30 % of the part of the record that is used
        q=dict(sampling='custom',custom_frequencies_hz=[float(v)*K2/n0/2/PI*C0 for v in k]);q.update(dict(apodization='end',apodization_center=(1-win)*part*T/C0,apodization_time_width=.17/.3*win*part*T/C0) if win else dict(apodization='none'));return q
    ds=ds or next((v for v in (3,4) if n%v==0 and n//v>2*A+4),1);pl=lambda a,i,part:tf.FieldMonitor(name=a,normal='z',size=(L,L,0),center=(0,0,z(i)),spectrum=sp(ks,part),record_poynting=(),record_flux=False,record_fields=('Ex','Ey','Hx','Hy'),downsample=ds,time_downsample=DEC)
    mon=[pl('F',kf,1.),pl('B',kb,1.)]+([pl('F7',kf,.7),pl('B7',kb,.7)] if win else [])
    if cut:mon.append(tf.FieldMonitor(name='cut',normal='y',size=(L,0,(nz-2*NPML)*dx),center=(0,(n//2+.5*(pol==1))*dx-L/2,0),spectrum=sp([cut],1.),record_poynting=(),record_flux=False,record_fields=(('Ex','Ey')[pol],),time_downsample=DEC))
    x=tf.Simulation(tf.Project(name='slab',region=r,sources=src,monitors=mon),operator='hodge',fit=GENERAL.local(r.rectangular_courant),metric=M);admit(n*n*nz,dev);y=x.run(monitors_only=True);g=y.summary
    o=[torch.as_tensor(np.stack([orders(y.field_monitor(a+b),n,m) for a in 'FB'])) for b in (('','7') if win else ('',))];c=None
    if cut:p=y.field_monitor('cut');c=p['fields'].reshape(p['shape'][0],p['shape'][2]),p['points_um'].reshape(p['shape'][0],p['shape'][2],3)[0,:,2]+Z/2-NPML*dx-PAD
    return o,dict(steps=N,cells=n*n*nz,rate=n*n*nz*N/g['seconds'],sec=g['seconds'],setup=g['setup_seconds'],total=time.time()-t0,kernel=g['cuda_kernel'],peak_gb=torch.cuda.max_memory_allocated()/1e9 if dev=='cuda' else 0,courant=cf),c
def slab(P,H,r=12.,face='soft',passes=6.,m=9,pols=(0,),pic=None,eo=None,dev='cuda',cf=None,save=None,**k):
    """slab of thickness H cut from the pattern P, every polarisation; records in the form of wave.py. pic = file for the field along the slab (plane y = L/2, 20 spacings of empty space behind)"""
    back=20. if pic else PAD;K2=float(P['K2']);eo=eo or float(P['ee'][list(P['ratio']).index(r)]);cf=cf or (.5 if P.get('full') else .55);n=int(round(P['B'][0]*m));nz=int(round((H+PAD+back)*m))+2*NPML;O=[]
    if P.get("map") is not None:P["map"]=P["map"].to(dev)
    e=medium(P,H,0.,r,face,eo,m,dev,back=back);ce=certify(e) if len(e)>3 else None;M=metric(e);del e
    if dev=='cuda':P['map']=P['map'].cpu() if P.get('map') is not None else None;torch.cuda.empty_cache()
    for pol in pols:
        S0,_,_=run(metric([torch.full((6,6,nz),v,device=dev) for v in (1/eo,)*3]),6,nz,m,H,eo,K2,pol,1.6,cf,dev,win=0,ks=k.get('ks',KS),**{a:b for a,b in k.items() if a in ('alpha','sig')})
        j=int(np.argmin(abs(KS-.57)));S,i,c=run(M,n,nz,m,H,eo,K2,pol,passes,cf,dev,KS[j] if pic and pol else None,**k);q=[shares(s,pad0(S0[0]),pol) for s in S];g=lambda v:[float(f'{c:.6g}') for c in v.cpu().numpy()];T,R,B,Fr,t=q[0]
        O.append(dict(H=H,z0=0.,ratio=r,face=face,err=[0.,0.],pol=pol,m=m,eo=eo,K2=K2,passes=passes,k=np.round(k.get('ks',KS),5).tolist(),T=g(T),R=g(R),fwd=g(B),bwd=g(Fr),early=g(q[1][2]+q[1][3]) if len(q)>1 else None,t_re=g(t.real),t_im=g(t.imag),run=dict(i,certify=ce)))
        if c is not None:np.savez_compressed(pic,E=(c[0]/S0[0][0,pol,j,A,A].item()).astype(np.complex64),z=c[1],k=KS[j],K2=K2,eo=eo,dx=1/m,H=H)
        if save:save(O[-1])
        del S,q
    return O
def pad0(S):
    """the empty slab is 6 cells wide: only its zeroth order has a meaning"""
    Z=torch.zeros_like(S);Z[...,A,A]=S[...,A,A];return Z
