"""Static F of the stored sharp-sphere patterns at more permittivity ratios (CPU, 4 threads), with the multipole program mp.py.
python ev.py check          stored F at 1.5, 4, 12 must come back (order 2, and order 3 at 12)
python ev.py order          order 1-4 at r = 1/12, 12, 24, 50 for one pattern of each kind
nine ratios at order 3 for all patterns: order3.py"""
import sys,json,time,numpy as np,torch
torch.set_num_threads(4)
from mp import Sphere
O='../media/spheres_sharp/';S=[s for f in ('rule','all') for s in map(json.loads,open(f'../data/search/scan_{f}.jsonl')) if s['N']<560];t0=time.time()
def pick(kind,f=.98):q=[s for s in S if s['kind']==kind and abs(s['f']-f)<.006];return sorted(q,key=lambda s:s['seed'])
def F(x,N,m,rs,lm):
    o={}
    for r in rs:V=Sphere(N,m,'cpu',.1,r,lm);o[r]=V.value(torch.as_tensor(x))[0]
    return o
def pat(s):z=np.load(O+f"{s['kind']}_{s['N']}_{s['m']}_{s['seed']}.npz");return z['x0'],z['x']
if __name__=='__main__':
    P={k:pick(k) for k in ('rule','all')}
    if sys.argv[1]=='check':
        for k,q in P.items():
            for s in q:
                x0,x=pat(s);a=F(x0,s['N'],s['m'],(1.5,4.,12.),2);b=F(x,s['N'],s['m'],(1.5,4.,12.),2);print(k,s['N'],s['m'],s['seed'],'K2 %.3f f %.4f residual %.0e'%(s['K2'],s['f'],s['res']),'| start, here/stored',' '.join('%.6f'%(a[r]/s['F0'][f'{r:g}']) for r in a),'| result, here',' '.join('%.3e'%b[r] for r in b),'stored',' '.join('%.3e'%s['F'][f'{r:g}'] for r in b),f'{time.time()-t0:.0f} s',flush=True)
    if sys.argv[1]=='order':
        for k,q in P.items():
            s=q[0];x0,x=pat(s)
            for nm,y in (('start',x0),(k,x)):
                T={l:F(y,s['N'],s['m'],(1/12,12.,24.,50.),l) for l in ((1,2,3,4) if len(sys.argv)<3 else map(int,sys.argv[2].split(',')))};print(k,nm,' || '.join('r=%.3g: '%r+' '.join('%.3e'%T[l][r] for l in T) for r in T[2]),f'{time.time()-t0:.0f} s',flush=True)
