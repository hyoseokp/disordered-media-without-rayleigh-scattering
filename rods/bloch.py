"""Static response of rods to a field with a small Bloch vector k (field in the plane, permittivity ratio 10): does the amplitude of scattering from k into k' = k + G vanish as k k' ?
S(k',k) = A |e'.D(k')|^2 / eps^2 for a unit field e perpendicular to k at wave vector k, e' perpendicular to k', all other field components static (curl-free), A = area of the cell.
Media: s500_0 (stealthy places, window 4.48) and r500_1 (random places, window 2.60), N = 500; grid 1024 x 1024 (46 cells per spacing), cut cells averaged along and across the interface.
python bloch.py MEDIUM(s500_0|r500_1) u|c ANGLE,ANGLE.. K,K.. [OUT.jsonl]      u shaped rods, c circles of the same areas at the same centres; K = 0 gives the floor of the grid; rows are appended to OUT.jsonl (default rows.jsonl)"""
import sys,os,json,time
os.environ['CPU']='1'
import numpy as np,torch
torch.set_num_threads(4)
from rast import *
C=torch.complex128;n=1024;r=10.
def load(f,which):
    z=np.load(f'../media/rods/{f}.npz');L=float(z['L']);x,V=z['x'],z['V'];q=z['r'] if which=='u' else np.repeat(np.sqrt(V/np.pi)[:,None],8,1);return cover(np.stack([x.real,x.imag],1),q,(n,n),L/n,dev='cpu'),L,float(z['KW'])
def solve(m,L,k,e,tol=1e-9):
    """D and the wave vectors q = k + G for the applied unit field e at the wave vector k"""
    f=torch.fft.fftfreq(n,1/n,dtype=torch.float64)*2*np.pi/L;q=torch.stack([k[0]+f[:,None].expand(n,n),k[1]+f[None].expand(n,n)]);a=torch.sqrt((q**2).sum(0));u=(q/a.clamp_min(1e-12)).clone();u[:,0,0]=0;u[:,n//2,:]=0;u[:,:,n//2]=0;nv=normals(m);ep=1+(r-1)*m;cc=1/(1+(1/r-1)*m)-ep
    mul=lambda v:ep*v+cc*nv*(nv*v).sum(0,keepdim=True)
    def P(v):z=torch.fft.fft2(v);return torch.fft.ifft2(u*(u*z).sum(0,keepdim=True))
    e0=torch.as_tensor(e,dtype=C)[:,None,None]*torch.ones(2,n,n,dtype=C);b=-P(mul(e0));y=torch.zeros_like(b);w=b.clone();p=w.clone();dot=lambda a,c:float((a.conj()*c).sum().real);s=dot(w,w);s0=s;it=0
    while it<600 and s/s0>tol**2:
        t=P(mul(p));al=s/dot(p,t);y+=al*p;w-=al*t;s1=dot(w,w);p=w+(s1/s)*p;s=s1;it+=1
    return torch.fft.fft2(mul(e0+y),norm='forward').numpy(),q.numpy(),a.numpy(),it,(s/s0)**.5
if __name__=='__main__':
    f,which=sys.argv[1:3];t0=time.time();m,L,KW=load(f,which);th=float(m.mean());eps=1+2*th*(r-1)/(r+1-th*(r-1));out=open(sys.argv[5] if len(sys.argv)>5 else 'rows.jsonl','a')
    for an in map(float,sys.argv[3].split(',')):
        for kk in map(float,sys.argv[4].split(',')):
            c,s=np.cos(an*np.pi/180),np.sin(an*np.pi/180);D,q,a,it,res=solve(m,L,(kk*c,kk*s),(-s,c));T=(-q[1]*D[0]+q[0]*D[1])/np.maximum(a,1e-12);S=L*L*abs(T)**2/eps**2;G=np.hypot(q[0]-kk*c,q[1]-kk*s);j=(G>1e-9)&(a<3.2)&(G<KW-1e-9);row=dict(medium=f,which=which,angle=an,k=kk,n=n,L=L,KW=KW,fill=th,eps=eps,it=it,res=res,qx=q[0][j].round(6).tolist(),qy=q[1][j].round(6).tolist(),S=[float('%.4e'%v) for v in S[j]]);out.write(json.dumps(row)+'\n');out.flush();print(f'{f} {which} angle {an:g} k {kk:g}: states {j.sum()} mean S {S[j].mean():.2e} it {it} res {res:.0e} {time.time()-t0:.0f}s',flush=True)
