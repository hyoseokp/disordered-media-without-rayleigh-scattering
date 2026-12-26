"""Fig. 1: (a-c) cubes of 5 spacings out of periodic boxes of 512 (boxes/render_box.py), equal spheres at random and stealthy places, shaped particles at the stealthy places, ratio 12; (d) a/l against ka, ratio 12, fill .2: filled symbols N = 512 (two patterns), open symbols N = 1728; lines for spheres = k^4 <F>/(6 pi) from the static solution of the same boxes, no free parameter; dashed = k^8 through the points below K/2."""
import sys,json
from style import *
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from PIL import Image
import warnings;warnings.filterwarnings('ignore')
import boxes_data as D
FW,FH=7.,2.02;fig=plt.figure(figsize=(FW,FH));co=json.load(open(DATA+'figures/box_spheres.json'));q=np.array(list(co.values()));p0=q.min(0)-12;p1=q.max(0)+12;w=1.43;h=w*(p1[1]-p0[1])/(p1[0]-p0[0]);yb=FH-.2-h
for i,(f,t) in enumerate((('box_random.png','Spheres, random'),('box_spheres.png','Spheres, stealthy'),('box_shaped.png','Shaped, stealthy'))):
    a=fig.add_axes([(.01+i*(w+.06))/FW,yb/FH,w/FW,h/FH]);a.imshow(np.asarray(Image.open(DATA+'figures/'+f)),interpolation='none',extent=(0,2000,2000,0));a.set_xlim(p0[0],p1[0]);a.set_ylim(p1[1],p0[1]);a.axis('off');a.set_clip_on(False)
    N=max(co,key=lambda k:0);bits=[(u,v) for u in co for v in co if u<v and sum(x!=y for x,y in zip(u,v))==1]
    for u,v in bits:                                                                  # hidden corner: far (1), bottom (0), left (0)
        if '100' in (u,v):continue
        a.plot(*np.array([co[u],co[v]]).T,color='#8a8a8a',lw=.45,zorder=3)
    A,Bq=np.array(co['000']),np.array(co['001']);n=np.array([-(Bq-A)[1],(Bq-A)[0]]);n=n/np.linalg.norm(n)*70;m=(A+Bq)/2+n;d=(Bq-A)*(.22 if i==0 else .5)
    if i<2:a.annotate('',xy=m+d,xytext=m-d,arrowprops=dict(arrowstyle='-|>' if i==0 else '<->',lw=.7,color=INK,shrinkA=0,shrinkB=0,mutation_scale=7),annotation_clip=False);e=m+n*1.45;i<2 and a.text(*e,'$E$' if i==0 else '$5a$',ha='center',va='center',clip_on=False)
    fig.text((.02+i*(w+.06))/FW,1-.085/FH,'('+'abc'[i]+')',va='center');fig.text((.06+i*(w+.06)+w/2)/FW,1-.085/FH,t,va='center',ha='center')
y0,hh=.33,1.5;cm=LinearSegmentedColormap.from_list('b',['#1f4fe0','#f1f1f3','#e3171f']);c=fig.add_axes([4.5/FW,(y0+.1)/FH,.07/FW,(hh-.2)/FH]);cb=fig.colorbar(ScalarMappable(plt.Normalize(-10,10),cm),cax=c,ticks=[-10,-5,0,5,10],extend='both',extendfrac=.05);c.tick_params(length=2,pad=2,direction='out');c.set_yticklabels(['−10','−5','0','5','10']);cb.outline.set_linewidth(.6);c.set_ylabel('Field deviation (%)',labelpad=2)
b=fig.add_axes([5.38/FW,y0/FH,1.59/FW,hh/FH]);b.set_xscale('log');b.set_yscale('log')
def law(places,ratio,k):
    R=[json.loads(l) for l in open(DATA+'boxes/exact.jsonl')];q,F,r=[],[],range(-6,7);c={}
    for a in r:
        for d in r:
            for e in r:c[a*a+d*d+e*e]=c.get(a*a+d*d+e*e,0)+1
    s=[m for m in sorted(c) if m]
    for d in R:
        if d['kind']=='static' and round(d['n']/d['N']**(1/3))==24 and d['medium']=='spheres' and d['ratio']==ratio and d['tag'].split('_')[1]==places:
            for m,f in zip(s,d['shells']):q+=[2*np.pi*m**.5/d['N']**(1/3)]*c[m];F+=[f]*c[m]
    q,F=np.array(q),np.array(F);return np.array([a**4*np.average(F[q<=2*a*1.001] if (q<=2*a*1.001).any() else F[q==q.min()],weights=1/(q[q<=2*a*1.001] if (q<=2*a*1.001).any() else q[q==q.min()])) for a in k])/6/np.pi
x=np.geomspace(.53,1.5,40)
for p,m,col in (('rsa','spheres',GR),('shu35','spheres',B),('shu35','tuned',O)):
    q=D.boxes(12.0,p,m);N,k,y=(np.array([t[i] for t in q]) for i in (0,1,4))
    for s,mf in ((N==512,col),(N==1728,'none')):b.plot(k[s],y[s],'o',color=col,mfc=mf,ms=3.4 if mf==col else 6,mew=0 if mf==col else .8,zorder=4)
    if m=='spheres':b.plot(x,law(p,12.0,x),color=col,lw=1.2,zorder=3)
    else:j=k<1.5;A=np.exp(np.log(y[j]/k[j]**8).mean());b.plot(x,A*x**8,color=col,lw=1.2,ls=(0,(4,1.5)),zorder=3);print('k^8 amplitude %.2e'%A)
    print(p,m,[(int(a),round(float(c),2),'%.1e'%d) for a,c,d in zip(N,k,y)])
b.set_xlim(.5,2.2);b.set_ylim(1e-9,1e-1);b.set_xticks([.5,1,2]);b.set_xticklabels(['0.5','1','2']);b.xaxis.set_minor_formatter(plt.NullFormatter());b.axvline(np.pi/2,color=LG,lw=.7,ls=(0,(4,2)),zorder=0);b.set_xlabel('Wave number $ka$',labelpad=1);b.set_ylabel('$a/\\ell$',labelpad=0);b.set_yticks([1e-9,1e-7,1e-5,1e-3,1e-1])
b.text(.53,7e-4,'Spheres,\nrandom',color=GR,va='bottom',linespacing=1.05);b.text(.53,3.5e-6,'Spheres,\nstealthy',color=B,va='top',linespacing=1.05);b.text(.97,3e-8,'Shaped,\nstealthy',color=O,va='center',linespacing=1.05);b.text(1.61,1.5e-9,'$K/2$',color=GR,va='bottom')
g=np.array([1.,1.45]);b.plot(g,9e-3*(g/1.)**4,color=INK,lw=.7);b.text(1.17,1.5e-2,'$k^4$',ha='right',va='bottom');b.text(.76,1.2e-8,'$k^8$',ha='left',va='top')
fig.text(5.05/FW,1-.085/FH,'(d)',va='center');fig.savefig(HERE+'fig1.pdf',dpi=800);fig.savefig(HERE+'fig1.png',dpi=600)
