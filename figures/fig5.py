"""Fig. 5: transmission without deflection of the slabs of 800 spacings in Fig. 4 against the wavelength in the host. All calculated wave numbers, one sample of each kind, one polarization.
The records give k in the medium. lambda = 2 pi sqrt(eo)/k with the effective permittivity eo of each slab."""
from style import *
from slabs_data import T4,k
FW,FH=3.375,2.3;fig=plt.figure(figsize=(FW,FH));a=fig.add_axes([.42/FW,.35/FH,2.89/FW,1.88/FH])
for kd,c,z in (('ball',GR,2),('ball_sh',B,3),('einc',O,4)):
    q=T4[kd,12,800.,0];T=np.array(q['T']);l=2*np.pi*q['eo']**.5/k;a.plot(l,T,'o-',color=c,lw=.6,ms=1.9,mew=0,zorder=z)
    print(kd,len(k),'points, lambda/a %.2f to %.2f'%(l.min(),l.max()),'| T > .99 from %.2f, T > .999 from %.2f'%tuple(min(l[l>max(l[T<=t],default=0)],default=np.nan) for t in (.99,.999)))
    if kd=='einc':a.axvline(2*np.pi*q['eo']**.5/1.55,color=LG,lw=.7,ls=(0,(4,2)),zorder=0)
a.set_xlim(4,26.5);a.set_ylim(0,1.08);a.set_xticks([5,10,15,20,25]);a.set_yticks([0,.5,1]);a.set_yticklabels(['0','0.5','1'])
a.set_xlabel('Wavelength in the host $\\lambda/a$',labelpad=1);a.set_ylabel('Transmission',labelpad=2)
for y,t,c in ((.42,'Shaped, random',O),(.31,'Spheres, stealthy',B),(.20,'Spheres, random',GR)):a.plot([14.6,16.2],[y,y],'o-',color=c,lw=.6,ms=1.9,mew=0);a.text(16.8,y,t,color=c,va='center')
fig.savefig(HERE+'fig5.pdf');fig.savefig(HERE+'fig5.png',dpi=600)
