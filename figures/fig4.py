"""Fig. 4: slabs at ratio 12, TorchFDTD, 12 cells per spacing, 16 x 16 spacings wide (periodic), soft ends, in a medium of their own effective permittivity.
(a-c) real part of the field perpendicular to the plane, relative to the incident amplitude, first and last part of slabs of 400 spacings, ka = 1.34, equal spheres at random and at stealthy places and shaped particles at the random places of (a), fill .2.
(d) share of the power transmitted without deflection against the thickness, arithmetic mean over ka = .92-1.10 (one polarisation), the same three media.  (e) share scattered by 800 spacings, geometric means over intervals of k."""
from style import *
import warnings;warnings.filterwarnings('ignore')
from matplotlib.colors import LinearSegmentedColormap
from slabs_data import rect,k,near,K2
P=DATA+'slabs/';cm=LinearSegmentedColormap.from_list('bwo',[B,'#ffffff',O]);FW,FH,v=7.,4.075,1.5;fig=plt.figure(figsize=(FW,FH));W1=(-3.,93.);W2=(320.,416.);xl,gp=.36,.06;w=(6.12-gp)/2;hs=w*16/96;yb=2.05
for i,(n,t) in enumerate((('ball','Identical spheres, random positions'),('ball_sh','Identical spheres, stealthy positions'),('einc','Shaped particles, random positions'))):
    d=np.load(P+f'cut_{n}_H400.npz');E,zz=d['E'],d['z'];j=(zz>330)&(zz<390);ph=np.angle((E[:,j].mean(0)*np.exp(-1j*float(d['k'])*float(d['K2'])*zz[j])).mean());E=(E*np.exp(-1j*ph)).real;y0=yb+(2-i)*(hs+.17)
    for s,(p,q) in enumerate((W1,W2)):
        a=fig.add_axes([(xl+s*(w+gp))/FW,y0/FH,w/FW,hs/FH]);j=(zz>=p-1)&(zz<=q+1);z=zz[j];im=a.imshow(E[:,j],extent=(z[0]-1/24,z[-1]+1/24,0,16),origin='lower',cmap=cm,vmin=-v,vmax=v,interpolation='bicubic',aspect='auto');a.set_xlim(p,q);a.set_ylim(0,16);a.set_yticks([0,8,16]);a.set_xticks([0,20,40,60,80] if s==0 else [340,360,380,400]);a.tick_params(labelbottom=i==2,labelleft=s==0,left=s==0,right=s==1,top=False);a.axvline((0,400)[s],color=INK,lw=.7,ls=(0,(3,2)))
        a.spines['right' if s==0 else 'left'].set_visible(False);u=1 if s==0 else 0
        a.plot([u,u],[0,1],transform=a.transAxes,marker=[(-.5,-1),(.5,1)],ms=6,ls='none',color=INK,mew=.7,clip_on=False)
    fig.text(.065/FW,(y0+hs/2-.045)/FH,'Width / $a$',rotation=90,ha='center',va='center',fontsize=7.5);fig.text(.02/FW,(y0+hs+.085)/FH,'('+'abc'[i]+')',va='center');fig.text((xl+w+gp/2)/FW,(y0+hs+.085)/FH,t,va='center',ha='center')
fig.text((xl+w+gp/2)/FW,(yb-.235)/FH,'Depth / $a$',va='center',ha='center');
c=fig.add_axes([(xl+2*w+gp+.05)/FW,yb/FH,.07/FW,(3*hs+.34)/FH]);cb=fig.colorbar(im,cax=c,ticks=[-1,0,1],extend='both',extendfrac=.04);c.tick_params(length=2,pad=2,direction='out');c.set_yticklabels(['−1','0','1']);cb.outline.set_linewidth(.6);c.set_ylabel('Field / incident field',labelpad=3)
y0,h,wp=.32,1.28,2.34;XX=(.75,4.12);ax=[fig.add_axes([x/FW,y0/FH,wp/FW,h/FH]) for x in XX];a,b=ax;D=(0,(4,1.5));q=(k>.92)&(k<1.10)&~near;H=[100.,200.,400.,800.]
for n,col in (('ball',GR),('ball_sh',B),('einc',O)):y=[rect(n,z)[0][q].mean() for z in H];a.plot([0]+H,[1]+y,'-',color=col,lw=1.1);a.plot(H,y,'o',color=col,ms=3.8,mew=0,zorder=4,clip_on=False);print(n,'T',np.round(y,4))
a.set_xlim(0,830);a.set_ylim(0,1.16);a.set_xticks([0,200,400,600,800]);a.set_yticks([0,.5,1]);a.set_yticklabels(['0','0.5','1']);a.set_xlabel('Thickness / $a$',labelpad=1);a.set_ylabel('Transmission',labelpad=2);a.text(20,1.085,'Shaped, random',color=O,va='center');a.text(800,.925,'Spheres, stealthy',color=B,ha='right',va='center');a.text(470,.6,'Spheres, random',color=GR,ha='right',va='center')
I=((.41,.556),(.58,.785),(.82,.878),(.91,1.112),(1.29,1.418),(1.47,1.571))
for n,col,m in (('ball',GR,b),('ball_sh',B,b),('einc',O,b)):
    S=rect(n,800.)[2];u=np.array([(k[q].mean(),np.exp(np.log(S[q]).mean())) for lo,hi in I for q in [(k>lo)&(k<hi)&~near]]).T;m.plot(*u,'-',color=col,lw=1.1,zorder=3);m.plot(*u,'o',color=col,ms=3.6,mew=.8 if n=='relax' else 0,mfc='white' if n=='relax' else col,zorder=4);print(n,' '.join('%.2f:%.1e'%tuple(t) for t in u.T))
for m,x in ((b,1.55),):m.set_yscale('log');m.set_xlim(.4,1.68);m.set_ylim(4e-7,8);m.set_xticks([.4,.8,1.2,1.6]);m.set_yticks([1e-6,1e-4,1e-2,1]);m.axvline(x,color=LG,lw=.7,ls=(0,(4,2)),zorder=0);m.set_xlabel('Wave number $ka$',labelpad=1);m.set_ylabel('Scattered fraction',labelpad=0)
b.text(.43,.36,'Spheres, random',color=GR,va='bottom');b.text(.62,7e-3,'Spheres, stealthy',color=B,va='center');b.text(.97,7e-5,'Shaped, random',color=O,va='center');b.text(1.53,7e-7,'$K/2$',color=GR,ha='right',va='bottom')
for x,s,t in zip(XX,'de',('$ka\\approx1$','Thickness $800a$')):fig.text((x-.36)/FW,(y0+h+.09)/FH,'('+s+')',va='center');fig.text((x+wp/2)/FW,(y0+h+.09)/FH,t,va='center',ha='center')
fig.savefig(HERE+'fig4.pdf',dpi=800);fig.savefig(HERE+'fig4.png',dpi=600)
