"""Rods (not in the article; one column): rods in air, ratio 10, area share .35, spacing 4.5 mm.
(a) piece of the sample at the face where the beam enters or leaves: shaped rods (filled) and circular rods of the same area at the same centres (lines). (b) share of the power sent to the side, 34 to 146 degrees on both sides, mean of three beam positions."""
from style import *
from rods_data import cur
FW,FH=3.375,1.72;fig=plt.figure(figsize=(FW,FH));h=1.22;y0=.33;a=fig.add_axes([.32/FW,y0/FH,h*1.03/FW,h/FH]);b=fig.add_axes([2.09/FW,y0/FH,1.265/FW,h/FH])
z=np.load(HERE+'../media/rods/f1265_0.npz');x,r=z['x'],z['r'];R=(r**2).mean()**.5;t=2*np.pi*np.arange(97)/96;s=4.5;x=x-1j*31.6;n=0
for p,q in zip(x,r):
    if p.real<9 and abs(p.imag)<5:q=np.r_[q,q[:1]];w=(p+q*np.exp(1j*t))*s;a.fill(w.real,w.imag,fc='#f7b5b8',ec=O,lw=.8);w=(p+R*np.exp(1j*t))*s;a.plot(w.real,w.imag,color=B,lw=.7);n+=1
a.set_xlim(2,20.54);a.set_ylim(-9,9);a.set_xticks([5,10,15,20]);a.set_yticks([-5,0,5]);a.set_yticklabels(['−5','0','5']);a.set_xlabel('Depth (mm)',labelpad=1);a.set_ylabel('Width (mm)',labelpad=-3)
b.set_yscale('log')
for name,col in (('thinrc',GR),('thinc',B),('thin',O)):q=cur(name);k=[v for v in q if .95<v<1.85];b.plot([q[v][1] for v in k],[q[v][0] for v in k],'o-',color=col,lw=1,ms=2.8,mew=0);print(name,' '.join('%.1f:%.1e'%(q[v][1],q[v][0]) for v in k))
b.set_xlim(7.5,14.6);b.set_ylim(5e-5,1.5);b.set_xticks([8,10,12,14]);b.set_yticks([1e-4,1e-3,1e-2,1e-1,1]);b.set_xlabel('Frequency (GHz)',labelpad=1);b.set_ylabel('Scattered sideways',labelpad=0)
b.text(7.8,.24,'Circular, random',color=GR,va='bottom');b.text(7.8,1.3e-2,'Circular, stealthy',color=B,va='top');b.text(11.4,1.7e-4,'Shaped',color=O,va='center')
for x0,l in ((.03,'(a)'),(1.72,'(b)')):fig.text(x0/FW,1-.085/FH,l,va='center')
print('rods drawn',n,'faces: smallest and largest depth of the outlines %.2f %.2f mm'%tuple(s*f((x[:,None]+r*np.exp(1j*t[:-1])).real) for f in (np.min,np.max)));fig.savefig(HERE+'rods.pdf');fig.savefig(HERE+'rods.png',dpi=600)
