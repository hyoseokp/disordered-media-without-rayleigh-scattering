"""Test of the slab programs on one GPU, about a minute: python chk.py. Leaves with an error if a known number is missed."""
import sys,time
t0=time.time()
from wave import *
from pat import *
bad=0;dev=DEV
def ok(name,v,lo,hi):
    global bad
    g=lo<=v<=hi;bad+=not g;print(f'{"ok    " if g else "FAILED"} {name}: {v:.5g} (allowed {lo:.5g} to {hi:.5g}) {time.time()-t0:.0f}s',flush=True)
d=np.load('data/n1000.npz');s=Stat((10.,)*3,M,PHI,W,K2,dev);e=Rule((10.,)*3,1000,2.31,2.31,D,dev)
for k,F0,e0 in (('xs',2.380e-3,1.5780),('x0',3.843e-5,1.5744)):F,ee=s.floor(torch.as_tensor(d[k],device=dev),12.);ok(f'static F of stored pattern {k}',F,.98*F0,1.02*F0);ok(f'effective permittivity {k}',ee,e0-5e-4,e0+5e-4);e(torch.as_tensor(d[k],device=dev));ok(f'rule sum of {k}',e.last[1],15.6 if k=='xs' else 0,15.8 if k=='xs' else 1e-5)
q=np.load('data/old50.npz');P={k:q[k] for k in ('x','B','phi','w','K2')};P0=dict(P,x=np.zeros((0,3)),ratio=np.array([2.,4.,12.]),ee=np.array([1.,1.,1.]))
for f in ('sharp','soft'):
    a=slab(P0,50.,0.,12.,f,2.,eo=1. if f=='sharp' else 2.,pols=(0,))[0];g=lambda n:np.array(a[n]);ok(f'empty slab ({f} faces) |1-T| at most',np.abs(1-g('T')).max(),0,1e-4);ok('   side orders at most',np.abs(g('fwd')+g('bwd')).max(),0,1e-6)
import einc
b=einc.build('einc',4.,8.,it=7);ok('uniform-field particles, density in the window',b['rec'][-1],0,2e-7);ok('   static F at r = 12',b['F'][-1],4.29e-6,4.57e-6);ok('   static F at r = 4',b['F'][4],1.91e-7,2.05e-7)
v=np.load('data/small.npz');a=slab(b,4.,0.,12.,'sharp',1.5,pols=(0,))[0];g=lambda n:np.array(a[n]);k=g('k');j=(k>.7)&(k<.74);ok('   thin slab of them, tensor kernel: transmission, largest difference from the CPU version',np.abs(g('t_re')+1j*g('t_im')-v['t'])[k<.66].max(),0,3e-3);ok('   side orders, largest relative difference',np.abs((g('fwd')+g('bwd'))/v['s']-1)[j].max(),0,.03)
a=slab(P,50.,0.,12.,'old',14.,eo=float(q['eo']),ks=q['k'],dec=4,win=0,stop=3e-4,pols=(0,))[0];g=lambda n:np.array(a[n]);sc=g('fwd')+g('bwd');s0=q['T']-q['Tc']+q['R']-q['Rc'];print('run',a['run']);ok('old slab run: zero-order transmission, largest difference',np.abs(g('T')-q['Tc']).max(),0,2e-3);j=s0>1e-3;ok('old slab run: scattered share, largest relative difference',np.abs(sc/s0-1)[j].max(),0,.03);ok('speed, cells per second',a['run']['rate'],1.2e10,1e12)
n=144;_,i,_=run([torch.full((n,n,558),v,device=dev) for v in (.6,.6,.6,0.,0.,0.)],n,558,9,50.,1.6,K2,[.5],0,1.5,dev=dev);ok('speed of the tensor kernel',i['rate'],8e9,1e12)
del s,e;torch.cuda.empty_cache();B=(16.,16.,800.);s=Stat(B,M,PHI,W,K2,dev);x=torch.rand(204800,3,dtype=F8,device=dev)*torch.as_tensor(B,device=dev);t=time.time()
try:s.J(x);torch.cuda.synchronize();print(f'one evaluation of the largest relaxation {time.time()-t:.1f} s (expected 2 to 6), {torch.cuda.max_memory_allocated()/1e9:.0f} GB (expected 62 to 75)')
except torch.OutOfMemoryError:print('WARNING the largest relaxation does not fit into the memory: pat.py relax cannot be run at the full size')
print('CHECK',sys.argv[1:],'FAILED' if bad else 'OK',f'{time.time()-t0:.0f}s',flush=True);sys.exit(bad>0)
