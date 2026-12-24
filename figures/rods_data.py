"""Rods in air, field in the plane across the rods, ratio 10, sharp faces, exact multiple scattering (clu) and time domain (yee): share sent to the side (34-146 degrees)."""
import json,os,numpy as np
O=os.path.dirname(os.path.abspath(__file__))+'/../data/rods/'
def rd(p):
    return [json.loads(l) for l in open(O+p)]
A,Y=rd('multiple_scattering.jsonl'),rd('time_domain.jsonl');GH=299.792458/(2*np.pi*4.5)
def cur(name,key='side',ratio=10.,tan=1e-4,mean=True,res=1e-4):
    q={round(l['k'],3):l for l in A if l['name']==name and l['ratio']==ratio and l['tan']==tan and l['res']<res and not any(l[s] for s in ('SC','SP','SE','SA','SO')) and l.get('taper',0)==0};return {k:(np.mean(q[k][key]),q[k]['k0']*GH,q[k]['N']) for k in sorted(q)}
