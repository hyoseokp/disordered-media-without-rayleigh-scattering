"""F at order 3 for all three patterns of a kind, nine ratios; geometry tables once per pattern.  python order3.py KIND start|result      KIND rule | all; writes F3_KIND_start.json or F3_KIND_result.json"""
import sys,time
from ev import *
R=(1/12,.25,1.5,2.5,4.,6.5,12.,24.,50.);kind,w=sys.argv[1:3];t=time.time();out=[]
for s in pick(kind):
    x0,x=pat(s);y=torch.as_tensor(x0 if w=='start' else x);H=None;o={}
    for r in R:
        V=Sphere(s['N'],s['m'],'cpu',.1,r,3)
        if H is None:H=V.g.tab(y,range(2,7))
        V.g.tab=lambda x,L,H=H:H;o['%.4g'%r]=V.value(y)
    out.append(dict(kind=kind,what=w,N=s['N'],m=s['m'],seed=s['seed'],K2=s['K2'],f=s['f'],res=s['res'],F={k:v[0] for k,v in o.items()},eps={k:v[1] for k,v in o.items()},stored_l3=s.get('F_l3' if w=='result' else 'F0_l3')));print(kind,w,s['seed'],' '.join('%s:%.3e'%(k,v[0]) for k,v in o.items()),'| stored at order 3, r = 12: %.3e'%out[-1]['stored_l3'],f'{time.time()-t:.0f} s',flush=True)
json.dump(out,open(f'F3_{kind}_{w}.json','w'))
