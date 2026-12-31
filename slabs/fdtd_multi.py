"""Slabs with 16 cells per spacing on several GPUs, one process per GPU (torch.distributed).
torchrun --nproc_per_node 4 fdtd_multi.py KIND PATTERN EE M TUNE H[/PASSES] ..      KIND = name in the records; PATTERN = ../media/slabs/pat_PATTERN.npz; EE = effective permittivity on this grid, or the pattern file that holds it; M = cells per spacing;
TUNE = steps of the height adjustment; H = thickness. Without torchrun one process; CPU=1 in the environment: without a GPU.
Map: the obstacle problem of einc.py on slices of z, one row of neighbours exchanged after every colour. Fields: every process runs TorchFDTD (unchanged) on its own planes and W more on inner sides, closed there by a
perfect conductor; a wrong value moves by at most two planes per step, so replacing the W = 2 KS + 6 outer planes of E and H every KS steps by those of the neighbour gives the fields of the undivided box."""
import os,sys,json,time,inspect
import fdtd_slab as s,wave,einc
from fdtd_slab import *
import torch.distributed as dist
F8=torch.float64;KX=8;W=2*KX+6;PADZ=4                                          # steps between exchanges, planes shared with a neighbour, margin for the coefficients
class Net:
    """neighbours along z"""
    def __init__(s):
        s.r,s.w=int(os.environ.get('RANK',0)),int(os.environ.get('WORLD_SIZE',1));s.cuda=torch.cuda.is_available()and not os.environ.get('CPU')
        if s.cuda:torch.cuda.set_device(int(os.environ.get('LOCAL_RANK',0)))
        s.dev='cuda' if s.cuda else 'cpu';s.sec=0.
        if s.w>1:dist.init_process_group('nccl' if s.cuda else 'gloo')
    def sum(s,v):
        if s.w>1:
            q=torch.view_as_real(v).contiguous() if v.is_complex() else v
            dist.all_reduce(q);v=torch.view_as_complex(q) if v.is_complex() else q
        return v
    def max(s,v):
        t=torch.tensor(float(v),device=s.dev,dtype=F8)
        if s.w>1:dist.all_reduce(t,op=dist.ReduceOp.MAX)
        return float(t)
    def swap(s,down,up,ring):
        """sends 'down' to the process below and 'up' to the one above; returns what comes from below and from above (None at an open end)"""
        lo,hi=s.r-1,s.r+1
        if ring:lo,hi=lo%s.w,hi%s.w
        if s.w==1:return (up.clone(),down.clone()) if ring else (None,None)
        a=torch.empty_like(up) if lo>=0 else None;b=torch.empty_like(down) if hi<s.w else None;I,R=dist.isend,dist.irecv
        if s.w==2 and ring:                                                     # both neighbours are the same process: two separate rounds
            for snd,rcv,to,fr in ((up,a,hi,lo),(down,b,lo,hi)):s.go([(I,snd,to),(R,rcv,fr)])
        else:s.go(([(I,up,hi)] if hi<s.w else [])+([(R,a,lo)] if lo>=0 else [])+([(I,down,lo)] if lo>=0 else [])+([(R,b,hi)] if hi<s.w else []))
        return a,b
    def go(s,o):
        if s.cuda:
            for q in dist.batch_isend_irecv([dist.P2POp(*v) for v in o]):q.wait()
        else:
            for q in [f(t,p) for f,t,p in o]:q.wait()
class DTune(einc.Tune):
    """einc.Tune with the map points a0..a1 (z) in this process; arrays carry one more slice on both sides"""
    def __init__(s,net,a0,a1,*a):super().__init__(*a);s.net,s.a0,s.a1,s.L=net,a0,a1,a1-a0;s.sl=[(a,min(a+600,a1)) for a in range(a0,a1,600)];s.loc=s.p[:,2]
    def halo(s,u):a,b=s.net.swap(u[:,:,1:2].contiguous(),u[:,:,-2:-1].contiguous(),True);u[:,:,:1]=a;u[:,:,-1:]=b
    def spread(s,R,fun,start,mode):
        n,d,L=s.n,s.d,s.L+2;P=torch.full((n[0]*n[1]*L,),start,dtype=F8,device=s.dev);k=int(R/d)+1;g=torch.arange(-k,k+1,device=s.dev);G=torch.stack(torch.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3);z=(s.p[:,2]-s.a0+1+k)%n[2];near=torch.nonzero(z<L+2*k+1)[:,0]
        for b in near.split(max(1,int(2e7//len(G)))):
            i=s.p[b][:,None]+G[None];v=fun(b,((i*d-s.x[b][:,None])**2).sum(-1));q=(i[...,2]-s.a0+1)%n[2]
            for t in ((q,q+n[2]) if L>n[2] else (q,)):m=t<L;P.scatter_reduce_(0,(((i[...,0]%n[0])*n[1]+i[...,1]%n[1])*L+t)[m],v[m],mode)
        return P.view(n[0],n[1],L)
    def nb(s,u,a,b):a,b=a-s.a0+1,b-s.a0+1;v=u[:,:,a:b];q=torch.roll(v,1,0)+torch.roll(v,-1,0);q+=torch.roll(v,1,1);q+=torch.roll(v,-1,1);q+=u[:,:,a-1:b-1];q+=u[:,:,a+1:b+1];return q
    def solve(s,tol=1e-8,mm=3000):
        P=s.spread(.85,lambda b,r2:s.h[b][:,None]-r2/2,-1e3,'amax');u=s.u=P.clamp_min(-.35) if s.u is None else torch.maximum(s.u,P,out=s.u);r=[torch.arange(k,device=s.dev) for k in s.n];w=2/(1+2.2*s.d);xy=(r[0][:,None]+r[1])[:,:,None]
        for i in range(mm):
            c=0.
            for k in (0,1):
                for a,b in s.sl:
                    A,B=a-s.a0+1,b-s.a0+1;v=u[:,:,A:B];q=s.nb(u,a,b);q=torch.maximum(v+w*((q-s.d**2*s.c0)/6-v),P[:,:,A:B]);q=torch.where((xy+r[2][a:b])%2==k,q,v)
                    if i%25==0:c=max(c,float((q-v).abs().max()))
                    v.copy_(q)
                s.halo(u)
            if i%25==0 and s.net.max(c)<tol:break
        return i
    def own(s,a,b):return s.u[:,:,a-s.a0+1:b-s.a0+1]
    def ind(s,a,b):return (s.c0-(s.nb(s.u,a,b)-6*s.own(a,b))/s.d**2)/(s.c0+3)
    def win(s,f):
        t=0
        for a,b in s.sl:t=t+torch.einsum('ayz,yb->abz',torch.einsum('xyz,xa->ayz',f(a,b).to(torch.complex128),s.ex),s.ey)[s.q[4],s.q[5]]@s.ez[a:b]
        return s.net.sum(t)/np.prod(s.n)
    def run(s,it,log=print):
        t=time.time();s.rec=[]
        for a in range(it+1):
            i=s.solve();w=s.win(s.ind);s.rec.append(float((s.q[0]*w.abs()**2).sum()/s.q[0].sum()*s.B.prod()))
            if s.net.r==0:log(f'  step {a} density in the window {s.rec[-1]:.2e} sweeps {i} {time.time()-t:.0f}s',flush=True)
            if a<it:
                M=s.q[0]*s.win(s.own).conj();s.h-=2*(s.U*(s.W@M.T)).real.sum(1)
                if s.net.w>1:dist.broadcast(s.h,0)
        S=torch.empty((s.n[0],s.n[1],s.L),dtype=torch.float32,device=s.dev)
        for a,b in s.sl:S[:,:,a-s.a0:b-s.a0]=s.ind(a,b).float()
        s.u=None;return S
def coefficients(P,Swin,first,H,r,eo,m,dev,ka,kb):
    """medium() of wave.py, soft faces, planes ka..kb only. Swin = map from slice 'first' on"""
    src=inspect.getsource(wave.medium)
    def sub(a,b):
        nonlocal src;assert src.count(a)==1,a;src=src.replace(a,b)
    sub('z=(np.arange(nz)+sh[2])*dx-zs','z=(np.arange(KA,KB)+sh[2])*dx-zs')
    sub("(l==2)*2*int(round((z0-zs)*m)) for l,k in enumerate((nx,nx,nz))","(l==2)*(2*int(round((z0-zs)*m))+2*KA-FIRST) for l,k in enumerate((nx,nx,KB-KA))")
    ns=dict(vars(wave),KA=ka,KB=kb,FIRST=first);exec(src,ns);return ns['medium'](dict(P,map=Swin),H,0.,r,'soft',eo,m,dev)
class Halo:
    """replaces the outer planes of E and H after every KX steps"""
    def __init__(s,net,lo,hi):
        s.net,s.lo,s.hi,s.g=net,lo,hi,None;import torchfdtd.solver as v,torchfdtd.cuda_graph as c;s.old=(v.YeeGrid,c.observation_schedule);h=s
        class G(v.YeeGrid):
            def __init__(g,*a,**k):super().__init__(*a,**k);h.g=g
        def plan(steps,width,barriers=()):
            for done,n in h.old[1](steps,width,barriers):
                yield done,n                                                   # the solver makes the step(s) before it asks for the next entry
                if done%KX==0 and done<steps:h.move()
                if done in (400,4000):                                          # speed; the run stops itself if it cannot finish in the time of the job
                    if net.cuda:torch.cuda.synchronize()
                    if done==400:h.t=time.time()
                    else:
                        q=(time.time()-h.t)/3600;left=net.max(q*(steps-done));end=float(os.environ.get('JOB_END',0))
                        if net.r==0:print(f'  {1e3*q:.2f} ms per step, {left/60:.1f} min left',flush=True)
                        if end and time.time()+left+60>end:raise SystemExit('not enough time left in the job')
        v.YeeGrid,c.observation_schedule=G,plan;s.v,s.c=v,c
    def move(s):
        F=[torch.as_tensor(s.g.E),torch.as_tensor(s.g.H)];n=F[0].shape[2];t=lambda a,b:torch.cat([f[:,:,a:b] for f in F],3).contiguous()
        d=t(s.lo,s.lo+W);u=t(n-s.hi-W,n-s.hi)
        if s.net.cuda:torch.cuda.synchronize()
        a,b=s.net.swap(d,u,False)
        for q,i in ((a,0),(b,n-W)):
            if q is not None:
                for f,c in zip(F,(0,3)):f[:,:,i:i+W]=q[...,c:c+3]
        if s.net.cuda:torch.cuda.synchronize()
    def close(s):s.v.YeeGrid,s.c.observation_schedule=s.old;s.g=None
def field(net,M,n,nz,k0,k1,ka,kb,m,H,eo,K2,passes,cf,ks=KS):
    """run() of fdtd_slab.py for the planes ka..kb of nz; amplitudes at the front plane (first process) and the back plane (last one)"""
    dev=net.dev;dx=1/m;n0=eo**.5;w0=.5*K2/n0;tau=3.03/(.35*K2/n0);gap=(nz-2*NPML)/m-H;dt=cf*dx;N=int((8*tau+H*n0*passes+gap)/dt);L=n*dx;nl=kb-ka;Z=nl*dx;T=N*dt;z=lambda i:(i-ka)*dx-Z/2;kf,kr=NPML+int(.5*PAD*m),nz-NPML-int(.5*PAD*m);ends=(ka==0,kb==nz);win=.3
    P=dict(kind='pml',layers=NPML,alpha=.05/m,alpha_polynomial=1,polynomial=3,sigma_scale=1.52);face={x+q:dict(kind='periodic') for x in 'xy' for q in ('_min','_max')};face.update({'z'+q:P if e else dict(kind='pec') for q,e in zip(('_min','_max'),ends)})
    r=tf.Region(dimension='3d',size=(L,L,Z),mesh=dx,steps=N,backend=dev,precision='float32',material_sampling='yee',courant_factor=cf*3**.5,boundaries=face,memory_mode='resident',execution_mode='resident',cuda_kernel='fused' if net.cuda else 'torch',run_control=dict(divergence_check=False));assert tuple(r.shape)==(n,n,nl) and abs(r.time_step*C0/dt-1)<1e-9
    src=[tf.Source(kind='plane',normal='z',name='s',center=(0,0,z(NPML+2)),size=(L,L,0),component='Ex',wavelength=2*PI/w0,pulse='gaussian',time_definition='standard',pulse_length=2*math.sqrt(math.log(2))*tau/2**.5/C0,pulse_offset=4*tau/C0)] if ka<=NPML+2 else []
    sp=lambda part:dict(sampling='custom',custom_frequencies_hz=[float(v)*K2/n0/2/PI*C0 for v in ks],apodization='end',apodization_center=(1-win)*part*T/C0,apodization_time_width=.17/.3*win*part*T/C0);ds=next((v for v in (3,4) if n%v==0 and n//v>2*A+4),1)
    pl=lambda a,i,part:tf.FieldMonitor(name=a,normal='z',size=(L,L,0),center=(0,0,z(i)),spectrum=sp(part),record_poynting=(),record_flux=False,record_fields=('Ex','Ey','Hx','Hy'),downsample=ds,time_downsample=DEC)
    here=[(a,i) for a,i in (('F',kf),('B',kr)) if k0<=i<k1];mon=[pl(a+t,i,p) for a,i in here for t,p in (('',1.),('7',.7))] or [tf.Monitor(name='none',center=(0,0,z((k0+k1)//2)),component='Ex')]
    x=tf.Simulation(tf.Project(name='slab',region=r,sources=src,monitors=mon),operator='hodge',fit=GENERAL.local(r.rectangular_courant),metric=M);s.admit(n*n*nl,dev) if net.cuda else None
    if net.cuda:torch.cuda.reset_peak_memory_stats()
    h=Halo(net,0 if ends[0] else W,0 if ends[1] else W)
    try:y=x.run(monitors_only=True)
    finally:h.close()
    return {a+t:orders(y.field_monitor(a+t),n,m) for a,_ in here for t in ('','7')},dict(steps=N,cells=n*n*nz,sec=y.summary['seconds'],rate=n*n*nz*N/y.summary['seconds'],peak_gb=torch.cuda.max_memory_allocated()/1e9 if net.cuda else 0,kernel=y.summary['cuda_kernel'],gpus=net.w,courant=cf)
def main(kind,name,ee,m,tune,*jobs):
    net=Net();t0=time.time();m,tune=int(m),int(tune);say=lambda *a:print(*a,flush=True) if net.r==0 else None;G=os.path.join(H0,'../media/slabs/');d=dict(np.load(f'{G}pat_{name}.npz'));q=dict(ratio=np.array([12.]),ee=np.array([float(ee)]),F=np.array([np.nan])) if ee.replace('.','').isdigit() else np.load(f'{G}pat_{ee}.npz');B=d['B'];r=12.;eo=float(q['ee'][-1]);assert q['ratio'][-1]==r;K2=float(d['K2']);cf=.5;n=int(round(B[0]*m));n2=int(round(2*m*B[2]));dev=net.dev
    # map: equal shares, then the piece that the planes of each slab need, taken from all processes in turn (main memory of one node is far larger than the map)
    cut=[round(n2*i/net.w) for i in range(net.w+1)];T=DTune(net,cut[net.r],cut[net.r+1],d['x'],B,m,einc.FILL,einc.KC,dev);T.h=torch.as_tensor(d['h'],device=dev).double();S,rec=(T.balls()[:,:,1:-1].clone(),[-1.]) if name.startswith('ball') else (T.run(tune),0);rec=rec or T.rec;hh=T.h.cpu().numpy();del T
    if net.cuda:torch.cuda.empty_cache()
    say(f'map {name} m {m} density in the window {rec[-1]:.2e} {time.time()-t0:.0f} s, {net.w} processes');os.makedirs('out',exist_ok=True)
    if tune and net.r==0:np.savez(f'out/pat_{kind}_H{B[2]:g}.npz',**dict(d,h=hh,rec=np.array(rec),ee=q['ee'],F=q['F'],ratio=q['ratio']))
    P=dict(full=True,x=d['x'],B=B,phi=einc.FILL,w=.1,K2=K2,ratio=q['ratio'],ee=q['ee'])
    for j in jobs:
        H,_,ps=j.partition('/');H=float(H);ps=float(ps or 6);t1=time.time();nz=int(round((H+2*PAD)*m))+2*NPML;off=NPML+int(round(PAD*m));e=[round(nz*i/net.w) for i in range(net.w+1)];k0,k1=e[net.r],e[net.r+1];assert net.w==1 or k1-k0>2*W;ka,kb=k0-W if net.r else 0,k1+W if net.r<net.w-1 else nz;a,b=max(0,ka-PADZ),min(nz,kb+PADZ);ma,mb=2*(a-off)-6,2*(b-off)+8
        win=torch.zeros((S.shape[0],S.shape[1],mb-ma),dtype=torch.float32,device=dev);ranges=[None]*net.w
        if net.w>1:dist.all_gather_object(ranges,(ma,mb))
        else:ranges=[(ma,mb)]
        for o in range(net.w):                                                  # who has slices cut[o]..cut[o+1] sends to everyone who needs some of them
            for t,(x0,x1) in enumerate(ranges):
                for sh in range((x0-cut[o+1])//n2,(x1-cut[o])//n2+2):
                    p,q1=max(x0,cut[o]+sh*n2),min(x1,cut[o+1]+sh*n2)
                    if p>=q1:continue
                    v=S[:,:,p-sh*n2-cut[o]:q1-sh*n2-cut[o]].contiguous() if net.r==o else None
                    if o==t:
                        if net.r==o:win[:,:,p-ma:q1-ma]=v
                    elif net.r==o:dist.send(v,t)
                    elif net.r==t:v=torch.empty((S.shape[0],S.shape[1],q1-p),device=dev);dist.recv(v,o);win[:,:,p-ma:q1-ma]=v
        w=einc.smooth(win);c=coefficients(P,w,ma,H,r,eo,m,dev,a,b);del win,w;ce=certify(c);c=[v[:,:,ka-a:kb-a].clone() for v in c]
        for v in c[3:]:                                                         # no coupling in the planes next to an inner end, so that the stability condition holds there
            if ka:v[:,:,:2]=0
            if kb<nz:v[:,:,-2:]=0
        M=metric(c);del c
        if net.cuda:
            f=lambda v:v.cpu();sc,pr,ix=[f(v) for v in M.scales],f(M.pairs),M.index;del M;torch.cuda.empty_cache();M=Metric(index=ix,scales=tuple(v.to(dev) for v in sc),pairs=pr.to(dev));del sc,pr
        say(f'  H {H:g}: planes {nz}, {k1-k0} per process, coefficients {time.time()-t1:.0f} s')
        S0=run(metric([torch.full((6,6,nz),v,device=dev) for v in (1/eo,)*3]),6,nz,m,H,eo,K2,0,1.6,cf,dev,win=0)[0][0] if net.r in (0,net.w-1) else None
        o,i=field(net,M,n,nz,k0,k1,ka,kb,m,H,eo,K2,ps,cf);del M;z=[None]*net.w
        if net.w>1:dist.all_gather_object(z,(o,ce,i['peak_gb']))
        else:z=[(o,ce,i['peak_gb'])]
        if net.r==0:
            o={k:v for y in z for k,v in y[0].items()};R=[shares(torch.as_tensor(np.stack([o['F'+t],o['B'+t]])),pad0(S0),0) for t in ('','7')];g=lambda v:[float(f'{c:.6g}') for c in v.cpu().numpy()];T_,Re,Bk,Fr,t=R[0];i=dict(i,peak_gb=max(y[2] for y in z),changed=sum(y[1]['nodes'] for y in z))
            u=dict(kind=kind,H=H,z0=0.,ratio=r,face='soft',err=[0.,0.],pol=0,m=m,eo=eo,K2=K2,passes=ps,k=np.round(KS,5).tolist(),T=g(T_),R=g(Re),fwd=g(Bk),bwd=g(Fr),early=g(R[1][2]+R[1][3]),t_re=g(t.real),t_im=g(t.imag),run=i);open(f'out/res_{kind}_{m}_w{net.w}.jsonl','a').write(json.dumps(u)+'\n')
            sc=np.array(u['fwd'])+np.array(u['bwd']);k=np.array(u['k'])*K2;say(f"RESULT {kind} m {m} H {H:g} scattered",' '.join(f'{sc[(k>a)&(k<b)].mean():.3e}' for a,b in ((.41,.556),(.58,.785),(.82,.878),(.91,1.112),(1.29,1.418),(1.47,1.571))),f"T {np.array(u['T'])[(k>.92)&(k<1.1)].mean():.5f} {i['rate']:.2e} cells/s on {net.w}, {i['sec']:.0f} s, peak {i['peak_gb']:.0f} GB, total {time.time()-t0:.0f} s")
        if net.w>1:dist.barrier()
    if net.w>1:dist.destroy_process_group()
if __name__=='__main__':torch.backends.cuda.matmul.allow_tf32=False;main(*sys.argv[1:])
