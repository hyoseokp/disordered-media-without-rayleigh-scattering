"""F of the equal spheres of Fig. 2(a) (volume fraction .2, sharp surfaces, 512 particles, the stored patterns of the static calculation) without a grid: multipoles up to ORDER.
python fig2a.py PATTERN ORDER r1,r2,..   -> one line per ratio appended to fig2a.jsonl (PATTERN rsa_0 | rsa_1 | shu35_0 | shu35_1; printed beside it: the same F from the grid, cells per spacing:F(eps))"""
import sys,time,json,numpy as np,torch
torch.set_num_threads(4)
from mp import Sphere
O='../media/boxes/'
tag,lm,rs=sys.argv[1],int(sys.argv[2]),[eval(r) for r in sys.argv[3].split(',')];z=np.load(O+f'512_{tag}_n192_M14.npz');t=time.time()
if len(sys.argv)>4:print({k:z[k].shape for k in z.files})
L=8.;x=torch.as_tensor(np.asarray(z['x'],float)%1. if z['x'].max()<=1.0001 else np.asarray(z['x'],float)/L%1.);x=x if x.shape[1]==3 else x.T
S=[json.loads(l) for l in open('../data/boxes/exact.jsonl')];H=None
for r in rs:
    V=Sphere(512,14,'cpu',.2,r,lm)
    if H is None:H=V.g.tab(x,range(2,2*lm+1))
    V.g.tab=lambda a,b,H=H:H;F,e=V.value(x);g=[(round(d['n']/8),d['F'],d['eps']) for d in S if d['kind']=='static' and d['medium']=='spheres' and d['tag'].startswith(f'512_{tag}_') and abs(d['ratio']/r-1)<1e-3]
    print(tag,'order',lm,'r=%.4g F=%.4e eps=%.5f'%(r,F,e),'grid',' '.join('%d:%.3e(%.5f)'%q for q in sorted(g)),f'{time.time()-t:.0f} s',flush=True)
    open('fig2a.jsonl','a').write(json.dumps(dict(pattern=tag,order=lm,ratio=r,F=F,eps=e))+'\n')
