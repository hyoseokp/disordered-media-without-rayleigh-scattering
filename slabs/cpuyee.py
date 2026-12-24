"""the kernels of yee.py and yee2.py in torch, for tests on the CPU; same interface"""
import numpy as np,torch
class Yee:
    def __init__(s,shape,dx,npml=0,cour=.55):
        s.shape,s.dx,s.np,s.dt=shape,dx,npml,cour*dx;nx,ny,nz=shape;s.t=[torch.zeros(shape) for _ in range(6)];s.psi=[torch.zeros(shape) for _ in range(4)]
        def prof(sh):
            z=np.arange(nz)+sh;dep=np.maximum(np.maximum(npml-z,z-(nz-1-npml)),0)/max(npml,1);sg=.8*4/dx*dep**3;al=.05*(1-dep);bb=np.exp(-(sg+al)*s.dt);return torch.tensor(np.where(dep>0,bb,0),dtype=torch.float32),torch.tensor(np.where(dep>0,sg/(sg+al+1e-30)*(bb-1),0),dtype=torch.float32)
        s.pH,s.pE=prof(.5),prof(0.)
    def set_eps(s,a):s.a=a
    def step(s):s.go(s.t[:3],s.a)
    def go(s,D,a):
        """H from E, then D (= E for a scalar permittivity) from H with the factors a"""
        Ex,Ey,Ez,Hx,Hy,Hz=s.t;c=s.dt/s.dx;q=s.np;z=[slice(0,q),slice(-q,None)]
        up=lambda f:torch.cat([f[:,:,1:],torch.zeros_like(f[:,:,:1])],2)-f;dn=lambda f:f-torch.cat([torch.zeros_like(f[:,:,:1]),f[:,:,:-1]],2);xp=lambda f:torch.roll(f,-1,0)-f;yp=lambda f:torch.roll(f,-1,1)-f;xm=lambda f:f-torch.roll(f,1,0);ym=lambda f:f-torch.roll(f,1,1)
        dy,dx=up(Ey),up(Ex)
        for k in z:s.psi[0][:,:,k]=s.pH[0][k]*s.psi[0][:,:,k]+s.pH[1][k]*dy[:,:,k];s.psi[1][:,:,k]=s.pH[0][k]*s.psi[1][:,:,k]+s.pH[1][k]*dx[:,:,k];dy[:,:,k]+=s.psi[0][:,:,k];dx[:,:,k]+=s.psi[1][:,:,k]
        Hx+=c*(dy-yp(Ez));Hy+=c*(xp(Ez)-dx);Hz+=c*(yp(Ex)-xp(Ey));dy,dx=dn(Hy),dn(Hx)
        for k in z:s.psi[2][:,:,k]=s.pE[0][k]*s.psi[2][:,:,k]+s.pE[1][k]*dy[:,:,k];s.psi[3][:,:,k]=s.pE[0][k]*s.psi[3][:,:,k]+s.pE[1][k]*dx[:,:,k];dy[:,:,k]+=s.psi[2][:,:,k];dx[:,:,k]+=s.psi[3][:,:,k]
        D[0]+=c*a[0]*(ym(Hz)-dy);D[1]+=c*a[1]*(dx-xm(Hz));D[2]+=c*a[2]*(xm(Hy)-ym(Hx))
class Yee2(Yee):
    def __init__(s,shape,dx,npml=0):super().__init__(shape,dx,npml,.5);s.d=[torch.zeros(shape) for _ in range(3)]
    def step(s):
        s.go(s.d,(1.,1.,1.));X,Y,Z=s.d;p,q,r=s.a[3:];im,jm=(lambda f:torch.roll(f,1,0)),(lambda f:torch.roll(f,1,1));km=lambda f:torch.cat([f[:,:,:1],f[:,:,:-1]],2);kp=lambda f:torch.cat([f[:,:,1:],f[:,:,-1:]],2)
        a=p*(Y+jm(Y))+q*(Z+km(Z));s.t[0].copy_(s.a[0]*X+.25*(a+torch.roll(a,-1,0)));a=p*(X+im(X))+r*(Z+km(Z));s.t[1].copy_(s.a[1]*Y+.25*(a+torch.roll(a,-1,1)));a=q*(X+im(X))+r*(Y+jm(Y));s.t[2].copy_(s.a[2]*Z+.25*(a+kp(a)))
