"""Fig. S2: transmission of the slabs of 800 spacings in Fig. 4 against the wavelength in the host. Points: single wave numbers. Lines: average over ln k with a Gaussian weight of standard deviation .03."""
from style import *
from slabs_data import rect,k
n=1.62727**.5;fig=plt.figure(figsize=(3.4,2.35));a=fig.add_axes([.125,.155,.845,.70]);l=2*np.pi*n/k      # n: refractive index of the medium relative to the host
for kd,c in(('ball',GR),('ball_sh',B),('einc',O)):
    T=rect(kd,800.)[0];g=np.geomspace(k.min(),k.max(),300);W=np.exp(-(np.log(g[:,None]/k)/.03)**2/2);m=(W*T).sum(1)/W.sum(1)
    a.plot(l,T,'o',color=c,ms=1.8,mew=0,alpha=.35);a.plot(2*np.pi*n/g,m,'-',color=c,lw=1.3);print(kd,'smallest T from 5.8 to 26:',round(T[l>5.8].min(),4),' from 7.5:',round(T[l>7.5].min(),4))
[(a.text(11.2,y,t,color=c,va='center'),a.plot([10.4,11],[y,y],color=c,lw=1.3)) for y,t,c in((.40,'Shaped, random',O),(.30,'Spheres, stealthy',B),(.20,'Spheres, random',GR))];a.axvline(2*np.pi*n/1.55,color=LG,lw=.7,ls=(0,(4,2)),zorder=0)
a.set_xlim(4.4,16);a.set_ylim(0,1.06);a.set_xticks([6,8,10,12,14,16]);a.set_yticks([0,.5,1]);a.set_yticklabels(['0','0.5','1']);a.set_xlabel(r'Wavelength in the host $\lambda/a$',labelpad=1);a.set_ylabel('Transmission',labelpad=2)
t=a.twiny();t.set_xlim(a.get_xlim());v=[1.6,1.2,1.,.8,.6,.5];t.set_xticks([2*np.pi*n/x for x in v]);t.set_xticklabels(['%g'%x for x in v]);t.set_xlabel(r'Wave number $ka$',labelpad=3);a.tick_params(top=False)
fig.savefig(HERE+'figS2.pdf');fig.savefig(HERE+'figS2.png',dpi=600)
