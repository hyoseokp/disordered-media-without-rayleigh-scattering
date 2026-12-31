"""S_tau of Eq. (5) from the positions alone (no grid): python stau.py PATTERN.npy|PATTERN.npz QMAX [OUT.jsonl]      .npy: cube of edge N^(1/3); .npz: positions x and box B (media/slabs)
Short-range part of the Ewald sum of the dipole fields with alpha = .7. The rest is damped by exp(-Q^2/4 alpha^2) and has no components in the window of stealthy positions.
Output: S_tau = plain mean over 0 < |Q| < QMAX, q and weighted = mean over |Q| <= q with the weight 1/Q (as in the static law k^4 F/6 pi with q = 2k); slab of 800 spacings up to 2.25: a minute on the CPU"""
import sys,os,json,numpy as np,torch
from scipy.spatial import cKDTree
from scipy.special import erfc
from math import pi
torch.set_num_threads(4)
def tensors(x,B,al=.7,rc=5.5):
    """traceless dipole field tensor at every point: xx yy zz xy xz yz"""
    t=np.zeros((len(x),6));T=cKDTree(x,boxsize=B)
    for a in range(0,len(x),4000):
        p=T.query_ball_point(x[a:a+4000],rc);n=np.array([len(v) for v in p]);i=np.repeat(np.arange(len(p)),n);j=np.concatenate(p).astype(int);m=j!=i+a;i,j=i[m],j[m]
        d=x[i+a]-x[j];d-=B*np.round(d/B);r=np.sqrt((d**2).sum(1));e=erfc(al*r)/r**3;g=2*al/pi**.5*np.exp(-(al*r)**2);A=(3*e+g*(3/r**2+2*al**2))/4/pi/r**2;b=-(e+g/r**2)/4/pi
        for c,(u,v) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):t[a:a+4000,c]+=np.bincount(i,A*d[:,u]*d[:,v]+(b if u==v else 0),minlength=len(p))
    t[:,:3]-=t[:,:3].mean(1)[:,None];return t
def stau(x,B,Q):
    """|Q| and S_tau(Q) for one of every pair +Q, -Q of wave vectors of the box"""
    g=[np.arange(-int(Q*b/2/pi),int(Q*b/2/pi)+1) for b in B];q=np.stack(np.meshgrid(*g,indexing='ij'),-1).reshape(-1,3)*2*pi/B;q=q[(q[:,2]>0)|((q[:,2]==0)&((q[:,1]>0)|((q[:,1]==0)&(q[:,0]>0))))];k=np.linalg.norm(q,axis=1);q,k=q[k<Q],k[k<Q];X,T=torch.as_tensor(x),torch.as_tensor(tensors(x,B));w=np.array([1,1,1,2,2,2.]);v=[]
    for a in range(0,len(q),16):p=torch.as_tensor(q[a:a+16])@X.T;v+=list((((torch.cos(p)@T)**2+(torch.sin(p)@T)**2).numpy()@w)/len(x))
    return k,np.array(v)
if __name__=='__main__':
    f,Q=sys.argv[1],float(sys.argv[2]);z=np.load(f);B=z['B'] if f.endswith('.npz') else np.array([len(z)**(1/3)]*3);x=(z['x'] if f.endswith('.npz') else z)%B;x[x>=B]=0
    k,v=stau(x,B,Q);q=np.arange(np.ceil(k.min()*20)/20,Q+1e-9,.05) if len(k)<5000 else np.arange(.8,Q+1e-9,.05);o=dict(pattern=os.path.splitext(os.path.basename(f))[0],Qmax=Q,vectors=2*len(k),S_tau=round(float(v.mean()),5),q=np.round(q,3).tolist(),weighted=[round(float(np.average(v[k<=a],weights=1/k[k<=a])),5) for a in q])
    print(json.dumps(o));len(sys.argv)>3 and open(sys.argv[3],'a').write(json.dumps(o)+'\n')
