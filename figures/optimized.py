"""Not in the article: identical spheres at optimized positions (the stealthy positions of (a) belong to the test of Eq. (5) in the article, tables.py law). (a) static coefficient F, f = .1, sharp surfaces; (b) scattered fraction of slabs of 800 spacings, smooth edge."""
import json
from style import *
gm=lambda v:float(np.exp(np.mean(np.log(v))));mg=lambda r,f:1+3*f*(r-1)/(r+2-f*(r-1));law=lambda r,f,S:(mg(r,f)-1)**4*S/3/mg(r,f)**2
from slabs_data import rec,k,near,K2
FW,FH=7.,2.4;fig=plt.figure(figsize=(FW,FH));y0,h=.35/FH,1.85/FH;b=fig.add_axes([.47/FW,y0,2.95/FW,h]);e=fig.add_axes([4.02/FW,y0,2.95/FW,h]);x=np.sort(np.r_[np.geomspace(1/16,.985,300),1.,np.geomspace(1.015,70,300)])
c=b;c.set_xscale('log');c.set_yscale('log');c.set_xlim(1/16,70);c.set_ylim(2e-11,2e-1);c.set_xticks([.1,1,10]);c.set_xticklabels(['0.1','1','10']);c.set_yticks([1e-9,1e-7,1e-5,1e-3,1e-1]);c.set_xlabel('Permittivity ratio $\\epsilon_p$',labelpad=1);c.set_ylabel('Static scattering coefficient $F$',labelpad=1)
T={(p,w):json.load(open(DATA+f'spheres_sharp/F3_{p}_{w}.json')) for p,w in (('rule','start'),('rule','result'),('all','result'))}
S=[json.loads(l) for l in open(DATA+'search/scan_rule.jsonl')];Sb=np.mean([s['Stau0'] for s in S if s['N']==511 and s['m']==14]);print('S_tau %.4f'%Sb);b.plot(x,law(x,.1,Sb),color=B,lw=1.1,zorder=2)
for kk,col,mf in ((('rule','start'),B,B),(('rule','result'),G,G),(('all','result'),INK,'white')):
    v=T[kk];r=np.array([float(q) for q in v[0]['F']]);y=np.array([[p['F'][q] for q in p['F']] for p in v]);g=np.exp(np.log(y).mean(0));b.plot(r,g,'o',color=col,mfc=mf,ms=4.2,mew=.8 if mf=='white' else 0,zorder=4)
    if col!=B:
        for s in (r<1,r>1):b.plot(r[s],g[s],'-',color=col,lw=.8,zorder=3)
b.text(8,1.4e-3,'Stealthy',color=B,ha='center',va='bottom');b.text(14,5.5e-6,'Dipoles optimized',color=G,ha='center',va='bottom');b.text(9.5,1.1e-9,'Dipoles and quadrupoles\noptimized at $\\epsilon_p=12$',color=INK,ha='center',va='center',linespacing=1.1)
I=((.41,.556),(.58,.785),(.82,.878),(.91,1.112),(1.29,1.418),(1.47,1.571))
for n,col,m in (('rsa',GR,e),('sh35',B,e),('rule',G,e),('relax',INK,e)):
    S=rec(n,12.,'soft',800.,pols=(0,))[2];u=np.array([(k[q].mean(),np.exp(np.log(S[q]).mean())) for lo,hi in I for q in [(k>lo)&(k<hi)&~near]]).T;m.plot(*u,'-',color=col,lw=1.1,zorder=3);m.plot(*u,'o',color=col,ms=3.6,mew=.8 if n=='relax' else 0,mfc='white' if n=='relax' else col,zorder=4);print(n,' '.join('%.2f:%.1e'%tuple(t) for t in u.T))
m=e;m.axvline(K2/2,color=LG,lw=.7,ls=(0,(4,2)),zorder=0);m.set_yscale('log');m.set_xlim(.4,1.68);m.set_ylim(4e-7,8);m.set_xticks([.4,.8,1.2,1.6]);m.set_yticks([1e-6,1e-4,1e-2,1]);m.set_xlabel('Wave number $ka$',labelpad=1);m.set_ylabel('Scattered fraction',labelpad=0)
e.text(.43,.36,'Random',color=GR,va='bottom')
for y,s,col in ((1.6e-3,'Stealthy',B),(2.6e-4,'Dipoles optimized',G),(1.2e-5,'Dipoles and\nquadrupoles\noptimized at $\\epsilon_p=12$',INK)):e.text(1.2,y,s,color=col,va='center',fontsize=7,linespacing=1.1)
e.text(1.165,7e-7,'$K/2$',color=GR,ha='right',va='bottom')
for s,t,x0 in (('(a)','Static, sharp surfaces',.47),('(b)','Slabs, smooth edge, $\\epsilon_p=12$',4.02)):fig.text((x0-.4)/FW,1-.085/FH,s,va='center');fig.text((x0+2.95/2)/FW,1-.085/FH,t,va='center',ha='center')
fig.savefig(HERE+'optimized.pdf');fig.savefig(HERE+'optimized.png',dpi=600)
