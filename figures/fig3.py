"""Fig. 3: construction of the particle shapes: membrane resting on equal paraboloids at random positions (two dimensions, equal heights, f = 0.2); solution of the obstacle problem, calculated here in about a minute.
(b) from top to bottom: charge density in units of that of the particles, height u, its second derivative along the section."""
from style import *
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
f=.2;L=5;n=400;h=L/n;c=2*f/(1-f);rng=np.random.default_rng(11);P=[]
while len(P)<L*L:
    p=rng.random(2)*L
    if all(np.linalg.norm((p-q+L/2)%L-L/2)>.72 for q in P):P.append(p)
P=np.array(P);x=(np.arange(n)+.5)*h;X,Y=np.meshgrid(x,x,indexing='ij')
d=cKDTree(P,boxsize=L).query(np.c_[X.ravel(),Y.ravel()])[0].reshape(n,n);psi=-d**2/2
def solve(psi,u,h,it):
    m=psi.shape[0];I,J=np.indices(psi.shape);w=2/(1+np.sin(np.pi/m*3))
    for k in range(it):
        for col in(0,1):
            a=(np.roll(u,1,0)+np.roll(u,-1,0)+np.roll(u,1,1)+np.roll(u,-1,1)-c*h*h)/4;M=(I+J)%2==col;u[M]=np.maximum(psi,u+w*(a-u))[M]
    return u
u=np.zeros((n//4,n//4))
for s in(4,2,1):
    q=psi[s//2::s,s//2::s];u=solve(q,u if u.shape==q.shape else np.kron(u,np.ones((2,2))),h*s,500)
T=u-psi<1e-7;print('particles',len(P),'filled %.4f (given %.2f)'%(T.mean(),f),'range of u %.3f'%(u.max()-u.min()))
fig=plt.figure(figsize=(7.,2.35));W,H=7.,2.35
a=fig.add_axes([-.03,-.1,.47,1.2],projection='3d');z=6;k=1
from scipy.ndimage import gaussian_filter as gf;S=np.clip((gf(T.astype(float),2.2,mode='wrap')-.5)*2.2+.5,0,1);rgb=(1-S[...,None])*np.array([.62,.74,.97])+S[...,None]*np.array([.86,.12,.14]);sh=LightSource(315,40).shade_rgb(rgb,u*z,dx=h,dy=h,blend_mode='soft',vert_exag=1.4)
a.plot_surface(X,Y,u*z,facecolors=sh,rstride=k,cstride=k,linewidth=0,antialiased=False,shade=False,rasterized=True)
a.set_box_aspect((L,L,1.6));a.view_init(38,-60);a.set_axis_off();a.set_zlim(z*u.min(),z*u.max()+.1)
# section along the row that crosses most contact regions
best=max(range(n),key=lambda j:((T[:,j]&~np.roll(T[:,j],1)).sum(),T[:,j].sum()));t=T[:,best];X0,BW=.475,.245;uxx=((np.roll(u,-1,0)+np.roll(u,1,0)-2*u)/h**2)[:,best];ti=t&np.roll(t,1)&np.roll(t,-1);print('second derivative in contact',uxx[ti].min(),uxx[ti].max())
A=[fig.add_axes([X0,y,BW,q]) for y,q in((.725,.145),(.375,.33),(.17,.185))]
for q,y,yl,yt,l in zip(A,(np.where(t,1.,-f/(1-f)),u[:,best],uxx),((-.6,1.4),(-.125,.015),(-1.6,1.9)),([0,1],[-.1,-.05,0],[-1,0,1]),('Charge','$u/a^2$','$\\partial_x^2u$')):
    q.fill_between(x,0,1,where=t,color='#fbd9da',lw=0,transform=q.get_xaxis_transform(),zorder=0);q.plot(x,y,color=B,lw=1.1);q.plot(x,np.where(t if q is A[1] else ti,y,np.nan),color=O,lw=2.1,solid_capstyle='butt')
    q.set_xlim(0,L);q.set_ylim(*yl);q.set_yticks(yt);q.set_ylabel(l);q.yaxis.set_label_coords(-.20,.5)
    if q is not A[2]:q.set_xticklabels([])
for p in P:
    for sx in(-L,0,L):
        dy=(p[1]-x[best]+L/2)%L-L/2;v=-((x-p[0]-sx)**2+dy**2)/2;ok=v>-.125;A[1].plot(np.where(ok,x,np.nan),np.where(ok,v,np.nan),color='.62',lw=.7,zorder=1)
A[2].set_xlabel('Position / $a$',labelpad=1)
g=fig.add_axes([.758,.17,.70*H/W,.70]);g.contourf(x,x,gf(T.astype(float),1.5,mode='wrap').T,levels=[.5,1.5],colors=[O]);g.plot(P[:,0],P[:,1],'k.',ms=2.2,mew=0);g.axhline(x[best],color=B,lw=.7,ls='--');g.set_xlim(0,L);g.set_ylim(0,L);g.set_aspect('equal');g.set_xlabel('Position / $a$',labelpad=1)
for q,s,tt in((.012,'(a)','Membrane on paraboloids'),(.425,'(b)','Section'),(.738,'(c)','Particles')):fig.text(q,.93,s+'  '+tt)
fig.savefig(HERE+'fig3.png',dpi=300);fig.savefig(HERE+'fig3.pdf',dpi=600)
