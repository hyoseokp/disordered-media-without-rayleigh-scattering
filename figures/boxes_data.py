"""a/l against ka at ratio 12, fill .2: periodic boxes (integral equation), spheres and shaped particles."""
import json,os,collections,numpy as np
gm=lambda v:float(np.exp(np.mean(np.log(v))))
def boxes(ratio,places,medium):
    g=collections.defaultdict(list)
    for j in ('exact','exact_18_cells'):
        for l in open(os.path.dirname(os.path.abspath(__file__))+f'/../data/boxes/{j}.jsonl'):
            d=json.loads(l)
            if d['kind']=='wave' and round(d['ratio'],3)==ratio and d['tag'].split('_')[1]==places and d['medium']==medium and d['res']<1e-4:g[d['N'],round(d['k'],4)].append((round(d['n']/d['N']**(1/3)),d['inv_kl']*d['k'],d['tag'],d['states']))
    o=[]
    for (N,k),v in sorted(g.items()):c=max(a[0] for a in v if a[0]<=24);w=[a for a in v if a[0]==c];o.append((N,k,c,len(w),gm([a[1] for a in w]),sum(a[3] for a in w)))
    return o
