"""Data of Fig. 1(a, b): a cube of 5 x 5 x 5 spacings out of the periodic box of 512 particles (stealthy places, ratio 12, 24 cells per spacing), equal spheres or shaped particles, drawn with parallel rays from the stored maps map_192.npz and E_KIND_192.npz of fields.py (in this folder).
Colour: static field inside the particles along the applied field, relative to its mean over all particles, averaged over one cell (cells next to the surface left out, their colour taken from the nearest cell inside).
python render_box.py spheres|tuned OUT.png [PX]"""
import sys,json,time,numpy as np
from scipy.ndimage import distance_transform_edt as edt,gaussian_filter as gf,map_coordinates
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
kind,O=sys.argv[1:3];W=int(sys.argv[3]) if len(sys.argv)>3 else 1500;SS=2;t0=time.time();I='';n=192;c=24.;V=10.
s=np.load(I+'map_192.npz')[kind];w=np.load(I+f'E_{kind}_192.npz')['E'][2,2].astype(float);d=edt(np.pad(s>.999,6,'wrap'))[6:-6,6:-6,6:-6];ok=d>1.5;M=w[ok].mean();q=np.where(ok,w/M-1,0.);g=gf(q,1.,mode='wrap')/np.maximum(gf(ok.astype(float),1.,mode='wrap'),1e-9);print(kind,'rms %.4f, share of cells beyond the colour scale %.4f'%(np.sqrt((g[ok]**2).mean()),(abs(g[ok])>V/100).mean()))
P=12;j=edt(~np.pad(ok,P,'wrap'),return_distances=False,return_indices=True);G=np.pad(g,P,'wrap')[tuple(j)][P:-P,P:-P,P:-P].astype('f4')      # field continued to the surface
S=gf(s,.7,mode='wrap').astype('f4')-.5;D=[(np.roll(S,-1,a)-np.roll(S,1,a))/2 for a in range(3)]
smp=lambda F,p:map_coordinates(F,(p*c).T,order=1,mode='grid-wrap')
o=np.array([4.,.6,2.4]);B=5.;A=np.array([0,1,2]);f=o+B/2                                                                       # axes: 0 into the page, 1 up, 2 to the right
v=np.array([1.,-.52,-.62]);v/=np.linalg.norm(v);up=np.array([0,1.,0]);r=np.cross(up,v);r/=np.linalg.norm(r);r=r if r[2]>0 else -r;u=np.cross(v,r);u=u if u[1]>0 else -u;R=.82*B;N=W*SS
x=(np.arange(N)+.5)/N*2*R-R;C=np.ones((N,N,3),'f4');cm=LinearSegmentedColormap.from_list('b',['#1f4fe0','#f1f1f3','#e3171f']);lt=np.array([-.62,.70,-.30]);lt/=np.linalg.norm(lt);hv=lt-v;hv/=np.linalg.norm(hv);FC=np.array([1.,1.04,.90])
col=lambda p:cm(np.clip(smp(G,p)*100/V/2+.5,0,1))[:,:3]
for b in np.array_split(np.arange(N),24):
    X,Y=np.meshgrid(x,-x[b]);Q=f+X.reshape(-1,1)*r+Y.reshape(-1,1)*u-3*B*v;a1,a2=(o-Q)/v,(o+B-Q)/v;lo,hi=np.minimum(a1,a2),np.maximum(a1,a2);t1,t2=lo.max(1),hi.min(1);on=np.nonzero(t2>t1+1e-6)[0]
    if not len(on):continue
    ax=lo.argmax(1)[on];t=t1[on]+1e-5;e=t2[on];Z=np.ones((len(on),3),'f4');p=Q[on]+t[:,None]*v;h=smp(S,p);k=h>0
    if k.any():
        z=col(p[k])*np.minimum(FC[ax[k]],1.)[:,None]
        gr=np.sqrt(sum(smp(D[a],p[k])**2*(a!=ax[k]) for a in range(3)));z[h[k]/np.maximum(gr,1e-3)<.62]=.10;Z[k]=z                      # flat cut, dark rim of .6 cell
    i=np.nonzero(~k)[0];tt,last=t[i],h[i];st=.03
    while len(i):
        tt=tt+st;m=tt<e[i];i,tt,last=i[m],tt[m],last[m]
        if not len(i):break
        p=Q[on[i]]+tt[:,None]*v;h=smp(S,p);m=h>0
        if m.any():
            a=tt[m]-st*h[m]/(h[m]-last[m]);p=Q[on[i[m]]]+a[:,None]*v;nn=-np.stack([smp(z,p) for z in D],1);nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-9);di=np.clip(nn@lt,0,1);fr=np.clip(-(nn@v),0,1);sp=np.clip(nn@hv,0,1)**40;dep=a-t1[on[i[m]]];fog=np.exp(-.16*dep)[:,None];z=col(p)*((.34+.62*di)*(.55+.45*fr))[:,None]*1.12+.16*sp[:,None];Z[i[m]]=np.clip(z,0,1)*fog+(1-fog)*np.array([.97,.97,.985])
        i,tt,last=i[~m],tt[~m],h[~m]
    C[b[0]:b[-1]+1].reshape(-1,3)[on]=Z
C=C.reshape(W,SS,W,SS,3).mean((1,3));Image.fromarray((np.clip(C,0,1)*255+.5).astype('u1')).save(O)
co={''.join(map(str,z)):[float(((o+B*np.array(z)-f)@r+R)/2/R*W),float((R-(o+B*np.array(z)-f)@u)/2/R*W)] for z in np.ndindex(2,2,2)};json.dump(co,open(O.replace('.png','.json'),'w'));print('%.0f s'%(time.time()-t0))
