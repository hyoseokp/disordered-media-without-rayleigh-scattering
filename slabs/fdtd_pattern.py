"""Particle maps. The stored positions and heights (media/slabs/pat_*.npz) are kept; only the map is made again, with one solution of the obstacle problem instead of the whole tuning."""
import os,time
from fdtd_slab import *
import einc
def stored(name,m=9,dev='cuda',tune=0,log=print,first=None):
    """map of a stored pattern with m cells per spacing (2 m map points). name = einc_H800, ball_H800, einc@12_H200 .. ; tune = further steps of the height tuning, for a grid on which the pattern was not made"""
    t=time.time();d=np.load(os.path.join(H0,'../media/slabs',f'pat_{name}.npz'));d={k:d[k] for k in d.files};B=d['B']
    if name in ('rsa','sh20'):log(f'pattern {name}: smooth edge, profile taken at the field points',flush=True);return dict(d,full=False)
    if first:                                                                   # spheres only: the piece from -10 to first + 10 of the pattern, for short tests
        q=d['x'][:,2];b=np.array([B[0],B[1],first+20.]);d['x']=np.r_[d['x'][q<first+10],d['x'][q>=B[2]-10]-[0,0,B[2]-b[2]]];B=b
    T=einc.Tune(d['x'],B,m,einc.FILL,einc.KC,dev);full=name[:4]=='einc'
    if full:T.h=torch.as_tensor(d['h'],device=dev).double();S=T.run(tune,log=log)
    else:S=T.balls()
    rec=getattr(T,'rec',[]);fl=float(S.mean(dtype=torch.float64));h=T.h.cpu().numpy();del T
    if dev=='cuda':torch.cuda.empty_cache()
    S=einc.smooth(S);log(f'map {name} m {m} fill {fl:.5f} density in the window {rec[-1] if rec else -1:.2e} (stored {d["rec"][-1] if len(d["rec"]) else -1:.2e}) {time.time()-t:.0f} s',flush=True)
    ee,F=d['ee'],d['F']
    if tune and B[2]>400:                                                       # the static solver does not fit in memory for this map: effective permittivities of the shorter pattern of the same kind on the same grid
        e=np.load(os.path.join(H0,'../media/slabs',f'pat_einc@{m}_H200.npz'));ee,F=e['ee'],e['F'];log(f'  effective permittivity of the pattern of 200 spacings {ee[-1]:.4f}',flush=True)
    elif tune:                                                                  # new grid: static values of the new map at all ratios of the table
        q=[static(dict(map=S,B=B,K2=d['K2']),m,dev,float(r)) for r in d['ratio']];F,ee=np.array(q).T;log(f'  F at 12 {F[-1]:.2e}, effective permittivity {ee[-1]:.4f} {time.time()-t:.0f} s',flush=True)
    return dict(map=S,full=True,x=d['x'],h=h,rec=rec,B=B,phi=einc.FILL,w=.1,K2=float(d['K2']),ratio=d['ratio'],ee=ee,F=F)
def static(P,m,dev='cuda',r=12.):
    """static scattering coefficient F and effective permittivity of the map (program floor.py)"""
    s=einc.Stat(tuple(P['B']),m,einc.FILL,.1,float(P['K2']),dev,tol=1e-6);S=P['map'].to(dev);q=einc.at(S,[2*torch.arange(k,device=dev) for k in s.n]);del S;o=s.floor(q,r);del s,q
    if dev=='cuda':torch.cuda.empty_cache()
    return o
