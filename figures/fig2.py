"""Fig. 2 (one column, shaped particles at both kinds of positions): static scattering coefficient F (mean over the window) against the permittivity ratio. Spheres: multipoles up to order 4, no grid; shaped particles: 24 cells per spacing. Line: Eq. (5) with S_tau of the two stealthy patterns (boxes/stau.py)."""
import json,sys
from style import *
gm=lambda v:float(np.exp(np.mean(np.log(v))));mg=lambda r,f:1+3*f*(r-1)/(r+2-f*(r-1));law=lambda r,f,S:(mg(r,f)-1)**4*S/3/mg(r,f)**2
R=[json.loads(l) for l in open(DATA+'boxes/exact.jsonl')]
def st(p,m,c):
    q={}
    for d in R:
        if d['kind']=='static' and d['N']==512 and round(d['n']/8)==c and d['medium']==m and d['tag'].split('_')[1]==p:q.setdefault(d['ratio'],[]).append(d['F'])
    r=sorted(q);return np.array(r),np.array([gm(q[a]) for a in r])
FW,FH=3.375,2.3;fig=plt.figure(figsize=(FW,FH));a=fig.add_axes([.47/FW,.35/FH,2.87/FW,1.9/FH]);x=np.sort(np.r_[np.geomspace(1/16,.985,300),1.,np.geomspace(1.015,70,300)])
c=a;c.set_xscale('log');c.set_yscale('log');c.set_xlim(1/16,70);c.set_ylim(2e-11,2e-1);c.set_xticks([.1,1,10]);c.set_xticklabels(['0.1','1','10']);c.set_yticks([1e-9,1e-7,1e-5,1e-3,1e-1]);c.set_xlabel('Permittivity ratio $\\epsilon_p$',labelpad=1);c.set_ylabel('Static scattering coefficient $F$',labelpad=1)
Sa=np.mean([d['S_tau'] for d in map(json.loads,open(DATA+'boxes/stau.jsonl')) if d['pattern'][:8]=='512_sh83']);a.plot(x,law(x,.2,Sa),color=B,lw=1.1,zorder=2);M={}
for l in open(DATA+'spheres_sharp/fig2a.jsonl'):
    d=json.loads(l)
    if d['order']==4:M.setdefault((d['pattern'].split('_')[0],round(d['ratio'],4)),{})[d['pattern']]=d['F']
for p,col,z in (('rsa',GR,2),('sh83',B,4)):
    r=np.array(sorted(q[1] for q in M if q[0]==p));assert len(r)==9 and all(len(M[p,q])==2 for q in r);a.plot(r,[gm(list(M[p,q].values())) for q in r],'o',color=col,ms=4.2,mew=0,zorder=z)
for p,mf in (('rsa',O),('sh83','none')):r,F=st(p,'tuned',24);assert len(r)==9;a.plot(r,F,'o' if mf==O else 's',color=O if mf==O else INK,mfc=mf,ms=3.4 if mf==O else 6,mew=0 if mf==O else .8,zorder=5 if mf==O else 4);print(p,['%.1e'%v for v in F])
a.text(5.5,3.4e-2,'Spheres, random',color=GR,ha='center',va='bottom');a.text(18,5e-5,'Spheres, stealthy',color=B,ha='center',va='center')
a.plot([.085],[2.2e-10],'s',color=INK,mfc='none',ms=6,mew=.8);a.text(.105,2.2e-10,'Shaped, stealthy',color=INK,va='center');a.plot([.085],[1.1e-9],'o',color=O,ms=3.4,mew=0);a.text(.105,1.1e-9,'Shaped, random',color=O,va='center')
fig.savefig(HERE+'fig2.pdf');fig.savefig(HERE+'fig2.png',dpi=600)
