"""python fdtd_run800.py map | run      shaped particles, 800 spacings, 12 cells per spacing, in two processes: 'map' solves the obstacle problem once with the stored heights and keeps the map in out/, 'run' starts with an empty card"""
import sys
from fdtd_pattern import *
def compact(M):
    """the metric once to the main memory and back, so that the blocks of the card in which it was built become free"""
    f=lambda v:None if v is None else v.cpu()
    s,o=[f(v) for v in M.scales],f(M.pairs);i=M.index;d=M.scales[0].device;M.__dict__.clear();del M;show('built');torch.cuda.empty_cache();show('emptied');return Metric(index=i,scales=tuple(v.to(d) for v in s),pairs=None if o is None else o.to(d))
def show(t):print(f'  {t}: tensors {torch.cuda.memory_allocated()/1e9:.1f} GB, kept by torch {torch.cuda.memory_reserved()/1e9:.1f} GB, free {torch.cuda.mem_get_info()[0]/1e9:.1f} GB',flush=True) if torch.cuda.is_available() else None
if __name__=='__main__':
    os.makedirs('out',exist_ok=True)
    if sys.argv[1]=='map':torch.save(stored('einc@12_H800',12),'out/map.pt')
    else:
        import fdtd_slab as s,fdtd_run as task
        P=torch.load('out/map.pt',map_location='cpu',weights_only=False);m0=s.metric;s.metric=lambda e:compact(m0(e)) if len(e)>3 else m0(e);torch.backends.cuda.matmul.allow_tf32=False;show('start')
        task.stored=lambda *a,**k:P;task.main('einc','einc_H800',12,0,'800x')
