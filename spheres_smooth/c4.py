"""One task: design a dressed stealthy pattern, then test design and controls with the static tensor (detuned ratios) and the all-order wave solver.
python c4.py OUT.jsonl N ratio n w phi frac seed TMAX [DEV]"""
import sys,json,time,os
from dressed import *
from tmat import Lip,mg,rand_dirs,pol_basis
def wave(x,N,phi,r,w,n,kv,dev,seed,nd=4,h=.1,eta=.02,gap=0.,tol=1e-8):
    L=N**(1/3);med=Medium(indicator(torch.as_tensor(x),L,phi,n,w,dev),r,L,False);out=[];e0=mg(r,phi)
    for k in kv:
        rng=np.random.default_rng(100+seed);u=rand_dirs(nd,rng);p=pol_basis(u);R=[];ee=[]
        for ev in p:
            lp=Lip(med,L,k*u,k,eta,False,gap)
            if ev is p[0]:
                for _ in range(3):lp.ref(e0);P,it,res=lp.solve(ev,1e-5);e0=e0*(1+float(lp.pol0(P,ev).real.mean()))
            lp.ref(e0);P,it,res=lp.solve(ev,tol);R.append(lp.shell(P,h)[0]);ee.append((e0*(1+lp.pol0(P,ev))).cpu().numpy())
        R=np.concatenate(R);ee=np.concatenate(ee);out.append(dict(k=float(k),num=float(R[:,0].sum()),wt=float(R[:,3].sum()),npt=float(R[:,2].sum()),inv_kl=float(k**3/4/np.pi*R[:,0].sum()/max(R[:,3].sum(),1e-300)),eeff=float(ee.real.mean()),im=float(ee.imag.mean()),it=it,res=res))
    return out
if __name__=='__main__':
    O,N,r,n,w,phi,frac,sd,tm=sys.argv[1:10];N,n,sd=int(N),int(n),int(sd);r,w,phi,frac,tm=map(float,(r,w,phi,frac,tm));dev=sys.argv[10] if len(sys.argv)>10 else 'cuda';t0=time.time();torch.backends.cuda.matmul.allow_tf32=False
    n2b=max(m for m in range(1,900) if 18*len(half_ball(m))<=frac*3*N);D=(6*phi/np.pi)**(1/3)*1.0001;ctl={}
    for chi in (.198,.35):ctl[chi]=shu(N,pick_shell(N,chi),D,1000+sd,dev)[0]
    print('controls',f'{time.time()-t0:.0f}s',flush=True);d=make(N,n2b,phi,r,w,n,sd,dev,ctl[.198],tm);tag=f'r{r:g}_N{N}_w{w:g}_f{frac:g}_p{phi:g}_s{sd}';os.makedirs('pat',exist_ok=True);np.savez(f'pat/{tag}.npz',x35=ctl[.35],frac=frac,**d)
    L=N**(1/3);K2=2*np.pi/L*np.sqrt(n2b+1);X=dict(design=d['x'],shu20=ctl[.198],shu35=ctl[.35]);row=dict(tag=tag,N=N,ratio=r,n=n,w=w,phi=phi,frac=frac,seed=sd,K2=K2,K35=2*np.pi/L*np.sqrt(pick_shell(N,.35)+1),J=d['J'],F0=d['F0'],F=d['F'],dmin=d['dmin'],nf=d['nf'],sec=d['sec'],static={},wave={})
    for q in (.5,.8,.9,.95,.98,1.,1.02,1.05,1.1,1.25,1.5):
        rr=1+(r-1)*q;en=Dressed(N,n2b,phi,rr,w,n,D,dev);row['static'][f'{rr:.4f}']={a:en.opacity(float((lambda A:(A[2].abs()**2).sum()+en.es**2*(A[3].abs()**2).sum())(en.amp(torch.as_tensor(x,device=dev))))) for a,x in X.items()};del en
    print('static',json.dumps(row['static']),f'{time.time()-t0:.0f}s',flush=True);kv=K2*np.array([.1,.15,.2,.25,.3,.35,.4,.45,.5,.6,.8])
    for a,x in X.items():
        row['wave'][a]=wave(x,N,phi,r,w,n,kv,dev,sd);print(a,[f"{q['k']/K2:.2f}:{q['inv_kl']:.2e}" for q in row['wave'][a]],f'{time.time()-t0:.0f}s',flush=True)
    m=int(np.ceil(1.5*n/8)*8)
    for a in ('design','shu20'):row['wave'][a+'_fine']=wave(X[a],N,phi,r,w,m,kv[2:9:3],dev,sd);print(a,'fine',m,[f"{q['k']/K2:.2f}:{q['inv_kl']:.2e}" for q in row['wave'][a+'_fine']],f'{time.time()-t0:.0f}s',flush=True)
    row['wave']['design_gap']=wave(X['design'],N,phi,r,w,n,kv[2:9:3],dev,sd,gap=.3);row['t']=time.time()-t0;open(O,'a').write(json.dumps(row)+'\n');print('RESULT',tag,f"F {d['F0']:.2e} -> {d['F']:.2e}, 1/(kl) at .25 K2: design {row['wave']['design'][3]['inv_kl']:.2e} shu {row['wave']['shu20'][3]['inv_kl']:.2e} {row['wave']['shu35'][3]['inv_kl']:.2e} ({row['t']:.0f}s)",flush=True)
