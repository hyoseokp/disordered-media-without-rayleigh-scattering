"""Fig. 4: slabs at ratio 12, TorchFDTD, 16 x 16 spacings wide (periodic), soft ends, in a medium of their own effective permittivity. 12 cells per spacing; the stealthy spheres in (d-f) and the shaped particles in (e, f) have 16.
(a-c) real part of the field perpendicular to the plane, relative to the incident amplitude, first and last part of slabs of 400 spacings, ka = 1.34, equal spheres at random and at stealthy places and shaped particles at the random places of (a), fill .2.
(d) share of the power transmitted without deflection against the thickness, arithmetic mean over ka = .92-1.10 (one polarisation), the same three media.  (e) share scattered by 800 spacings, geometric means over intervals of k; dashed = k^8 through the points at ka = .68 to 1.36.
(f) transmission of the slabs of 800 spacings against the wavelength in the host, lambda = 2 pi sqrt(eo)/k with the effective permittivity eo of each slab, all calculated wave numbers. Lines: exp(-A k^4) for spheres, exp(-B k^8) for shaped particles, one constant each = mean of ln(-ln T) - n ln k over ka = .68-1.36, drawn for k < K/2.
Inset: 1 - T; points with T >= 1 (see tables.py balance) cannot be drawn there."""
from style import *
import warnings;warnings.filterwarnings('ignore')
from matplotlib.colors import LinearSegmentedColormap
from slabs_data import rect,k,near,T4
P=DATA+'slabs/';cm=LinearSegmentedColormap.from_list('bwo',[B,'#ffffff',O]);FW,FH,v=7.,3.95,1.5;fig=plt.figure(figsize=(FW,FH));W1=(-3.,10.);W2=(379.,406.);ww=(1.28*.65,1.28*1.35);xl,gp=.36,.06;xs=(xl,xl+ww[0]+gp);w=(2.62-gp)/2;yb=.36;hs=(FH-.36-.18-.34)/3
for i,(n,t) in enumerate((('ball','Spheres, random'),('ball_sh83','Spheres, stealthy'),('einc','Shaped, random'))):
    d=np.load(P+f'cut_{n}_H400.npz');E,zz=d['E'],d['z'];j=(zz>330)&(zz<390);ph=np.angle((E[:,j].mean(0)*np.exp(-1j*float(d['k'])*float(d['K2'])*zz[j])).mean());E=(E*np.exp(-1j*ph)).real;y0=yb+(2-i)*(hs+.17)
    for s,(p,q) in enumerate((W1,W2)):
        a=fig.add_axes([xs[s]/FW,y0/FH,ww[s]/FW,hs/FH]);j=(zz>=p-1)&(zz<=q+1);z=zz[j];im=a.imshow(E[:,j],extent=(z[0]-1/24,z[-1]+1/24,0,16),origin='lower',cmap=cm,vmin=-v,vmax=v,interpolation='bicubic',aspect='auto');a.set_xlim(p,q);a.set_ylim(0,16);a.set_yticks([0,8,16]);a.set_xticks([0,5] if s==0 else [380,385,390,395,400,405]);a.tick_params(labelbottom=i==2,labelleft=s==0,left=s==0,right=s==1,top=False);a.axvline((0,400)[s],color=INK,lw=.7,ls=(0,(3,2)))
        a.spines['right' if s==0 else 'left'].set_visible(False);u=1 if s==0 else 0
        a.plot([u,u],[0,1],transform=a.transAxes,marker=[(-.5,-1),(.5,1)],ms=6,ls='none',color=INK,mew=.7,clip_on=False)
    fig.text(.065/FW,(y0+hs/2-.045)/FH,'Width / $a$',rotation=90,ha='center',va='center',fontsize=8);fig.text(.02/FW,(y0+hs+.085)/FH,'('+'abc'[i]+')',va='center');fig.text((xl+w+gp/2)/FW,(y0+hs+.085)/FH,t,va='center',ha='center')
fig.text((xl+w+gp/2)/FW,(yb-.235)/FH,'Depth / $a$',va='center',ha='center')
c=fig.add_axes([(xl+2*w+gp+.05)/FW,yb/FH,.07/FW,(3*hs+.34)/FH]);cb=fig.colorbar(im,cax=c,ticks=[-1,0,1],extend='both',extendfrac=.04);c.tick_params(length=2,pad=2,direction='out');c.set_yticklabels(['−1','0','1']);cb.outline.set_linewidth(.6);c.set_ylabel('Field / incident field',labelpad=3)
y0,h,wp=2.37,1.4,1.26;XX=(3.95,5.7);a,b=[fig.add_axes([x/FW,y0/FH,wp/FW,h/FH]) for x in XX];q=(k>.92)&(k<1.10)&~near;H=[100.,200.,400.,800.]
for n,m,col in (('ball',12,GR),('ball_sh83',16,B),('einc',12,O)):y=[rect(n,z,m)[0][q].mean() for z in H];a.plot([0]+H,[1]+y,'-',color=col,lw=1.1);a.plot(H,y,'o',color=col,ms=3.8,mew=0,zorder=4,clip_on=False);print(n,m,'T',np.round(y,4))
a.set_xlim(0,830);a.set_ylim(.5,1.07);a.set_xticks([0,400,800]);a.set_yticks([.5,.6,.7,.8,.9,1]);a.set_yticklabels(['0.5','0.6','0.7','0.8','0.9','1']);a.set_xlabel('Thickness / $a$',labelpad=1);a.set_ylabel('Transmission',labelpad=2);a.text(20,1.036,'Shaped, random',color=O,va='center');a.text(810,.885,'Spheres, stealthy',color=B,ha='right',va='center');a.text(30,.58,'Spheres,\nrandom',color=GR,ha='left',va='center')
I=((.41,.556),(.58,.785),(.82,.878),(.91,1.112),(1.29,1.418),(1.47,1.571))
for n,m,col in (('ball',12,GR),('ball_sh83',16,B),('einc',16,O)):
    S=rect(n,800.,m)[2];u=np.array([(k[q].mean(),np.exp(np.log(S[q]).mean())) for lo,hi in I for q in [(k>lo)&(k<hi)&~near]]).T
    if n!='einc':b.plot(*u,'-',color=col,lw=1.1,zorder=3)
    else:A=np.exp(np.log(u[1][1:5]/u[0][1:5]**8).mean());x=np.linspace(.45,1.6,80);b.plot(x,A*x**8,color=O,lw=1.1,ls=(0,(4,1.5)),zorder=2);print('k^8: A %.2e, data/line'%A,np.round(u[1]/(A*u[0]**8),2),'power %.2f'%np.polyfit(np.log(u[0][1:5]),np.log(u[1][1:5]),1)[0])
    b.plot(*u,'o',color=col,ms=3.6,mew=0,zorder=4);print(n,m,' '.join('%.2f:%.1e'%tuple(t) for t in u.T))
b.set_yscale('log');b.set_xscale('log');b.set_xlim(.42,1.75);b.set_ylim(4e-7,8);b.set_xticks([.5,1,1.5]);b.set_xticklabels(['0.5','1','1.5']);b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter());b.set_yticks([1e-6,1e-4,1e-2,1]);b.axvline(1.55,color=LG,lw=.7,ls=(0,(4,2)),zorder=0);b.set_xlabel('Wave number $ka$',labelpad=1);b.set_ylabel('Scattered fraction',labelpad=0)
b.text(.45,1.1,'Spheres, random',color=GR,va='bottom');b.text(.45,3.2e-4,'Spheres,\nstealthy',color=B,va='center',ha='left');b.text(1.5,2.5e-5,'Shaped,\nrandom',color=O,va='center',ha='right');b.text(.6,3.5e-6,'$k^8$',ha='left',va='top');b.text(1.53,7e-7,'$K/2$',color=GR,ha='right',va='bottom')
for x,s,t in zip(XX,'de',('$ka\\approx1$','Thickness $800a$')):fig.text((x-.36)/FW,(y0+h+.09)/FH,'('+s+')',va='center');fig.text((x+wp/2)/FW,(y0+h+.09)/FH,t,va='center',ha='center')
a=fig.add_axes([3.95/FW,.36/FH,3.01/FW,1.5/FH]);b=fig.add_axes([5.32/FW,.63/FH,1.56/FW,.6/FH])
for kd,m,n,c,z in (('ball',12,4,GR,2),('ball_sh83',16,4,B,3),('einc',16,8,O,4)):
    q=T4[kd,m,800.,0];T,s=np.array(q['T']),2*np.pi*q['eo']**.5;kk=np.array(q['k'])*q['K2'];l=s/kk;a.plot(l,T,'o',color=c,ms=1.3,mew=0,zorder=z);b.plot(l,np.where(T<1,1-T,np.nan),'o',color=c,ms=1.,mew=0,zorder=z)
    j=(kk>.68)&(kk<1.36)&(T<1);A=np.exp((np.log(-np.log(T[j]))-n*np.log(kk[j])).mean());x=np.linspace(s/1.55,26.5,600);f=A*(s/x)**n;a.plot(x,np.exp(-f),'-',color=c,lw=1.2,zorder=z+5);b.plot(x,-np.expm1(-f),'-',color=c,lw=1.,zorder=z+5)
    print(kd,m,len(k),'points, lambda/a %.2f to %.2f'%(l.min(),l.max()),'| T >= 1:',(T>=1).sum(),'| T > .99 from %.2f, T > .999 from %.2f'%tuple(min(l[l>max(l[T<=t],default=0)],default=np.nan) for t in (.99,.999)),'| fit k^%d: %.3e'%(n,A))
    if kd=='einc':a.axvline(s/1.55,color=LG,lw=.7,ls=(0,(4,2)),zorder=0)
a.set_xlim(4,26.5);a.set_ylim(0,1.08);a.set_xticks([5,10,15,20,25]);a.set_yticks([0,.5,1]);a.set_yticklabels(['0','0.5','1']);a.set_xlabel('Wavelength in the host $\\lambda/a$',labelpad=1);a.set_ylabel('Transmission',labelpad=2)
b.set_yscale('log');b.set_xlim(4,26.5);b.set_ylim(5e-7,3);b.set_xticks([5,10,15,20,25]);b.set_yticks([1e-6,1e-3,1]);b.yaxis.set_minor_locator(matplotlib.ticker.NullLocator());b.tick_params(labelsize=7,pad=1.5);b.set_ylabel('1 − Transmission',fontsize=7,labelpad=1)
fig.text(3.59/FW,(.36+1.5+.09)/FH,'(f)',va='center');fig.text((3.95+3.01/2)/FW,(.36+1.5+.09)/FH,'Thickness $800a$',va='center',ha='center')
fig.savefig(HERE+'fig4.pdf',dpi=800);fig.savefig(HERE+'fig4.png',dpi=600)
