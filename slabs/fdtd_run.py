"""python fdtd_run.py KIND PATTERN M TUNE CUT ..     one map, then its slabs, ratio 12, soft faces
KIND = name in the records; PATTERN = ../media/slabs/pat_PATTERN.npz; M = cells per spacing; TUNE = steps of the height tuning on a new grid; spheres on finer grids, and KIND .._part: only the piece of the pattern that is needed; CUT = thickness and polarisations: 800x, 400xy. PATTERN rsa, sh20: spheres with a smooth edge. EE=1.57561 in the environment: effective permittivity on this grid in place of the one in the file"""
from fdtd_pattern import *
torch.backends.cuda.matmul.allow_tf32=False
def main(kind,name,m,tune,*cuts):
    t0=time.time();m,tune=int(m),int(tune);HM=max(float(c.strip('xy')) for c in cuts);P=stored(name,m,tune=tune,first=HM if kind.endswith('_part') or (m>9 and name[:4]=='ball' and HM<800) else None);f=f'out/res_{kind}_{m}_{os.getpid()}.jsonl'
    if os.environ.get('EE'):P['ratio'],P['ee']=np.array([12.]),np.array([float(os.environ['EE'])])
    if tune and HM==800:np.savez(f'out/pat_{kind}_{name.split("_")[1]}.npz',**{k:v for k,v in P.items() if k!='map'})
    def save(q):
        open(f,'a').write(json.dumps(dict(kind=kind,**q))+'\n');s=np.array(q['fwd'])+np.array(q['bwd']);k=np.array(q['k'])*K2;i=q['run'];print(f"RESULT {kind} m {m} H {q['H']:g} pol {q['pol']} scattered",' '.join(f'{s[(k>a)&(k<b)].mean():.2e}' for a,b in ((.41,.556),(.58,.785),(.82,.878),(.91,1.112),(1.29,1.418),(1.47,1.571))),f"T {np.array(q['T'])[(k>.92)&(k<1.1)].mean():.5f} {i['rate']:.2e} cells/s, peak {i['peak_gb']:.0f} GB, tensor changed {i['certify']} {time.time()-t0:.0f} s",flush=True)
    K2=float(P['K2'])
    for c in cuts:
        H=float(c.strip('xy'));p=tuple('xy'.index(v) for v in c if v in 'xy');slab(P,H,m=m,pols=p,save=save,pic=f'out/cut_{kind}_H{H:g}.npz' if H==400 and 1 in p else None)
if __name__=='__main__':os.makedirs('out',exist_ok=True);main(*sys.argv[1:])
