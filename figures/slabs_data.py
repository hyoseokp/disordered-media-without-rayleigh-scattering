"""Thick slabs: transmission through 800 spacings and rates per spacing from the growth of the scattered share with thickness.  rec(...) returns the transmitted, reflected and scattered share of the incident power, near marks wave numbers close to the opening of a new order of the periodic cell."""
import json,os,numpy as np
R=[json.loads(l) for l in open(os.path.dirname(os.path.abspath(__file__))+'/../data/slabs/slabs_800.jsonl')];K2=R[0]['K2'];x=np.array(R[0]['k']);k=x*K2;L=16.
g=2*np.pi/L*np.stack(np.meshgrid(np.arange(-9,10),np.arange(-9,10)),-1).reshape(-1,2);g2=(g**2).sum(1);g2=g2[g2>0];on=np.unique(g2**.5)
near=np.array([((v>on*.995)&(v<on*1.05)).any() for v in k]);share=np.array([(1/np.sqrt(np.maximum(1-g2/a**2,1e-9))*(g2<a*a)).sum()*2*np.pi/(L*a)**2 for a in k])
D={(r['kind'],r['ratio'],r['face'],r['H'],r['pol'],tuple(r['err'])):r for r in R}
def rec(kind,ratio,face,H,err=(0.,0.),pols=(0,1)):
    v=[D[kind,ratio,face,H,p,err] for p in pols if (kind,ratio,face,H,p,err) in D];a=lambda n:np.mean([np.array(c[n]) for c in v],0);T,Rr=a('T'),a('R');s=a('fwd')+a('bwd');l=1-T-Rr;return T,Rr,np.where(s<.02,s,np.maximum(s,l))
T4={(r['kind'],r['m'],r['H'],r['pol']):r for r in map(json.loads,open(os.path.dirname(os.path.abspath(__file__))+'/../data/slabs/slabs_torchfdtd.jsonl'))}
def rect(kind,H,m=12,pol=0):
    """the same shares for the slabs calculated with TorchFDTD, m cells per spacing (Fig. 4); kinds ball, ball_sh83, einc, and ball_sh83_H120 for the test of the grid"""
    q=T4[kind,m,H,pol];T,Rr=np.array(q['T']),np.array(q['R']);s=np.array(q['fwd'])+np.array(q['bwd']);return T,Rr,np.where(s<.02,s,np.maximum(s,1-T-Rr))
BIN=[(.175,.235),(.25,.33),(.39,.47),(.55,.6)]
def b(v,lo,hi):j=(x>lo)&(x<hi)&~near;j=j if j.sum()>1 else (x>lo)&(x<hi);return v[j]
