"""Do equal inner fields alone exclude long-wave fluctuations of the volume? Obstacle problem in two dimensions, random places, equal heights against heights h(r)=A cos(Q1 x) that vary slowly.
u >= max_i(h_i-|r-r_i|^2/2), lap u <= 2f/(1-f); identity s(Q)=(1-f)Q^2 u(Q)/2; prediction for slow heights: s(Q1)=(1-f)Q1^2 A/4 (Fourier component of A cos is A/2)"""
import numpy as np,time
rng=np.random.default_rng(5);L=24.;f=.3;n=16;M=int(L*n);dx=1/n;t0=time.time()
P=[]
while len(P)<int(L*L):                                                                   # random sequential addition, smallest distance .62
    p=rng.random(2)*L
    if not P or (((lambda d:d-L*np.round(d/L))(np.array(P)-p)**2).sum(1)>.62**2).all():P.append(p)
P=np.array(P);x=(np.arange(M)+.5)*dx;X,Y=np.meshgrid(x,x,indexing='ij')
def obstacle(h):
    o=np.full((M,M),-1e9);w=int(3*n)
    for (a,b),q in zip(P,h):
        i=(np.arange(-w,w+1)+int(a/dx))%M;j=(np.arange(-w,w+1)+int(b/dx))%M;dX=x[i]-a;dX-=L*np.round(dX/L);dY=x[j]-b;dY-=L*np.round(dY/L);o[np.ix_(i,j)]=np.maximum(o[np.ix_(i,j)],q-(dX[:,None]**2+dY[None]**2)/2)
    return o
ch=(np.add.outer(np.arange(M),np.arange(M))%2).astype(bool)
def solve(h,it=6000,om=1.96):
    o=obstacle(h);u=o.copy();r=2*f/(1-f)*dx*dx
    for k in range(it):
        v=u.copy() if k%200==0 else None
        for c in (ch,~ch):
            g=(np.roll(u,1,0)+np.roll(u,-1,0)+np.roll(u,1,1)+np.roll(u,-1,1)-r)/4;u=np.where(c,np.maximum(o,u+om*(g-u)),u)
        if v is not None and abs(u-v).max()<1e-8:break
    lap=(np.roll(u,1,0)+np.roll(u,-1,0)+np.roll(u,1,1)+np.roll(u,-1,1)-4*u)/dx**2;return u,(2*f/(1-f)-lap)*(1-f)/2,k      # s = f-(1-f) lap/2 ... = (2f/(1-f)-lap)(1-f)/2
F=lambda a:np.fft.fft2(a)/M**2;q=np.arange(1,7)*2*np.pi/L
def spec(s):                                                                              # mean of V|s(Q)|^2 over shells, small Q
    S=abs(F(s))**2*L*L;k=np.fft.fftfreq(M,1/M);m=np.rint(np.hypot(*np.meshgrid(k,k,indexing='ij'))).astype(int);return [S[m==i].mean() for i in (1,2,3,4,6)]
base=None
for name,A,m in (('equal heights',0.,1),('slow heights, m=1, A=.3',.3,1),('slow heights, m=2, A=.15',.15,2),('independent heights, sd .02',None,1)):
    h=rng.normal(0,.02,len(P)) if A is None else A*np.cos(2*np.pi*m*P[:,0]/L)
    u,s,k=solve(h);Q=2*np.pi*m/L;c=F(s)[m,0]*np.exp(1j*0)
    if A is not None:c*=np.exp(-1j*Q*dx/2)
    if name=='equal heights':base={1:F(s)[1,0]*np.exp(-1j*2*np.pi/L*dx/2),2:F(s)[2,0]*np.exp(-1j*4*np.pi/L*dx/2)}
    print(f'{name}: sweeps {k}, volume {s.mean():.4f}, s range {s.min():.3f} {s.max():.3f}; V|s|^2 at shells 1,2,3,4,6: '+' '.join('%.1e'%v for v in spec(s)),end='')
    if A:print(' | s(Q1) %.3e%+.1ej minus equal heights %.3e, predicted %.3e'%(c.real,c.imag,(c-base[m]).real,(1-f)*Q*Q*A/4),end='')
    print(' %.0f s'%(time.time()-t0),flush=True)
