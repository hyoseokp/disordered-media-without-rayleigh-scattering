"""Time-domain Maxwell solver of yee.py with the full inverse-permittivity tensor at interfaces (off-diagonal terms at the cell corners, symmetric averaging), so that curved interfaces are second-order accurate."""
import cupy as cp
from yee import Yee,SRC
A2=SRC[SRC.index('extern "C" __global__ void updE'):].replace("updE","updD").replace("float* Ex,float* Ey,float* Ez,","float* Dx,float* Dy,float* Dz,").replace("const float* ax,const float* ay,const float* az,","").replace("Ex[id]+=s*ax[id]*","Dx[id]+=s*").replace("Ey[id]+=s*ay[id]*","Dy[id]+=s*").replace("Ez[id]+=s*az[id]*","Dz[id]+=s*")+r'''
#define I(a,b,c) (((long)(a)*ny+(b))*nz+(c))
extern "C" __global__ void updT(float* Ex,float* Ey,float* Ez,const float* X,const float* Y,const float* Z,const float* ax,const float* ay,const float* az,const float* p,const float* q,const float* r,int nx,int ny,int nz){
 long id=(long)blockIdx.x*blockDim.x+threadIdx.x; if(id>=(long)nx*ny*nz) return;
 int k=id%nz, j=(id/nz)%ny, i=id/((long)ny*nz), ip=(i+1)%nx, im=(i+nx-1)%nx, jp=(j+1)%ny, jm=(j+ny-1)%ny, kp=k+1<nz?k+1:k, km=k>0?k-1:k; long a=I(ip,j,k), b=I(i,jp,k), c=I(i,j,kp);
 Ex[id]=ax[id]*X[id]+.25f*(p[id]*(Y[id]+Y[I(i,jm,k)])+p[a]*(Y[a]+Y[I(ip,jm,k)])+q[id]*(Z[id]+Z[I(i,j,km)])+q[a]*(Z[a]+Z[I(ip,j,km)]));
 Ey[id]=ay[id]*Y[id]+.25f*(p[id]*(X[id]+X[I(im,j,k)])+p[b]*(X[b]+X[I(im,jp,k)])+r[id]*(Z[id]+Z[I(i,j,km)])+r[b]*(Z[b]+Z[I(i,jp,km)]));
 Ez[id]=az[id]*Z[id]+.25f*(q[id]*(X[id]+X[I(im,j,k)])+q[c]*(X[c]+X[I(im,j,kp)])+r[id]*(Y[id]+Y[I(i,jm,k)])+r[c]*(Y[c]+Y[I(i,jm,kp)])); }
'''
class Yee2(Yee):
    """set_eps takes six arrays: xx, yy, zz of the inverse permittivity at the places of the three field components, xy, xz, yz at the cell corners"""
    def __init__(s,shape,dx,npml=0,cour=.5):super().__init__(shape,dx,npml,cour);m=cp.RawModule(code=A2);s.kD,s.kT=m.get_function("updD"),m.get_function("updT");s.D=[cp.zeros(shape,dtype=cp.float32) for _ in range(3)]
    def step(s,src=()):
        """src: list of (component, plane, value) added to D"""
        nx,ny,nz=s.shape;E,H=s.F[:3],s.F[3:];c=cp.float32(s.dt/s.dx);i=cp.int32;n=(i(nx),i(ny),i(nz));b=(s.blk,);s.kH(s.grid,b,(*H,*E,s.psi[0],s.psi[1],*s.pH,*n,i(s.np),c));s.kD(s.grid,b,(*s.D,*H,s.psi[2],s.psi[3],*s.pE,*n,i(s.np),c))
        for a,k,v in src:s.D[a][:,:,k]+=cp.float32(v)
        s.kT(s.grid,b,(*E,*s.D,*s.a,*n))
