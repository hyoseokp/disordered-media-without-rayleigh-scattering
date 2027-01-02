"""Numbers of the tables of the Supplemental Material from the stored records in data/ and media/.
python tables.py [NAME ..]     NAME: heights static cells powers decay errors (Tables S2 to S7), volumes (text on spheres with adjusted volumes), law statics2d slabs balance shapes waves (numbers in the text), bloch polarization search sharp smooth slabs96 rods (not in the article); without a name all of them."""
import sys,os,json,glob,re,collections,warnings,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))+'/';DATA=HERE+'data/';MEDIA=HERE+'media/';sys.path.insert(0,HERE+'figures')
warnings.filterwarnings('ignore',category=RuntimeWarning)
rows=lambda f:[json.loads(l) for l in open(DATA+f)]
gm=lambda v:float(np.exp(np.mean(np.log(v))))
P={'rsa':'random','sh83':'stealthy'};MED={'spheres':'spheres','tuned':'shaped'}
fmt=lambda v:' '.join('%8.1e'%x for x in v)
def boxes(kind):
    g=collections.defaultdict(list)
    for d in rows('boxes/exact.jsonl')+rows('boxes/exact_18_cells.jsonl'):
        if d['kind']==kind and d['medium'] in MED:g[d['tag'].split('_')[1],d['medium'],d['N'],round(d['n']/d['N']**(1/3)),round(d['ratio'],3)].append(d)
    return g
def bloch():
    """Not in the article: rods, exponents of the static response in k and k', fit to 3 x 3 mean values"""
    R=rows('rods/bloch.jsonl');B={'s500_0':((.4,.63),(.63,1.),(1.,1.58)),'r500_1':((.4,.6),(.6,.9),(.9,1.35))}
    for f,name in (('s500_0','stealthy'),('r500_1','random')):
        for w in 'uc':
            q=[(r['k'],r['angle'],np.hypot(r['qx'],r['qy']),np.array(r['S'])) for r in R if r['medium']==f and r['which']==w and r['k']>0];ks=sorted({r[0] for r in q});X,y,s=[],[],[]
            for k in ks:
                a=np.concatenate([r[2] for r in q if r[0]==k]);S=np.concatenate([r[3] for r in q if r[0]==k])
                for lo,hi in B[f]:j=(a>=lo)&(a<hi);X.append([1,np.log(k),np.log(a[j].mean())]);y.append(np.log(S[j].mean()));s.append(j.sum()**.5)
            X,y,s=np.array(X),np.array(y),np.array(s);Y=X*s[:,None];C=np.linalg.inv(Y.T@Y);c=C@Y.T@(y*s);e=np.diag(C)**.5;t=''
            if w=='u':
                p=[np.concatenate([S[j]/(k*a[j])**2 for k,b,a,S in q if b==an for j in [(a>=B[f][0][0])&(a<B[f][2][1])]]).mean() for an in sorted({r[1] for r in q})];t='  prefactors, largest/smallest %.2f'%(max(p)/min(p))
            print({'u':'shaped  ','c':'circular'}[w],f'{name:9s}','mu %.2f +- %.2f  nu %.2f +- %.2f'%(c[1],e[1],c[2],e[2])+t)
def polarization():
    """Not in the article: F at the smallest wave vectors and its parallel (VV) and crossed (VH) parts"""
    G={}
    for f in glob.glob(DATA+'polarization/fq_h*.npz'):m=re.search(r'fq_h([RS])(\d+)_r([\d.]+)_n(\d+)_',f);z=np.load(f);G[float(m[3]),int(m[2]),int(m[4]),m[1]]=z['E'],z['T'],float(z['V'])
    def parts(E,T,V):
        t=T/(np.trace(E,axis1=1,axis2=2)/3)[:,None,None,None];tr=np.trace(t,axis1=2,axis2=3)/3;s=(t+t.transpose(0,1,3,2))/2-tr[...,None,None]*np.eye(3);w=(t-t.transpose(0,1,3,2))/2
        a,d,w=V*(abs(tr)**2).mean(1),V*(abs(s)**2).sum((2,3)).mean(1),V*(abs(w)**2).sum((2,3)).mean(1);return (a+d/3+w/3).mean(),a+d*2/15,d/10
    q=lambda u,v:'%.3g(%.1g)'%(u.mean()/v.mean(),u.mean()/v.mean()*np.hypot(u.std(ddof=1)/u.mean()/len(u)**.5,v.std(ddof=1)/v.mean()/len(v)**.5))
    for r,N,n,k in sorted(G):
        if k=='S':a,b=parts(*G[r,N,n,'R']),parts(*G[r,N,n,'S']);print(f'eps_p {r:<4g} N {N} grid {n} | F random {a[0]:.1e} stealthy {b[0]:.1e} | VV random/stealthy {q(a[1],b[1])} | VH stealthy/random {q(b[2],a[2])} | VH/VV stealthy {b[2].mean()/b[1].mean():.2f} random {a[2].mean()/a[1].mean():.3f}')
def shapes():
    """Text on the shapes: volumes and axes of the shaped particles, all boxes and grids"""
    for f in sorted(glob.glob(MEDIA+'boxes/*_M[13]*.npz')):
        z=np.load(f);V=z['V']/z['V'].mean();a=np.sort(z['axes'],1);q=a[:,2]/a[:,0];R=V**(1/3);print(f'{os.path.basename(f)[:-4]:24s} volume rms {V.std():.3f} extremes {V.min():.2f} {V.max():.2f} | radius rms {R.std()/R.mean():.3f} | longest axis mean {q.mean():.2f} largest {q.max():.2f} | centroid rms {(z["centre"]**2).sum(1).mean()**.5:.3f}')
def heights():
    """Table S2: a/l of shaped particles with equal and with adjusted heights, random positions, permittivity 12, 24 cells per spacing"""
    D=rows('boxes/exact.jsonl')
    for k in sorted({round(d['k'],3) for d in D if d['kind']=='wave' and d['tag'].startswith('512_rsa_') and '_n192_' in d['tag'] and d['ratio']==12 and d['k']<1.55}):
        print('ka %.2f'%k,' '.join(f'| {m} '+' '.join('%.1e'%(d['inv_kl']*d['k']) for p in (0,1) for d in D if d['kind']=='wave' and d['tag']==f'512_rsa_{p}_n192_M14' and d['medium']==m and d['ratio']==12 and round(d['k'],3)==k) for m in ('equal_heights','tuned')))
def volumes():
    """Text on the static solution: F of spheres at random positions whose volumes alone are adjusted, and of identical spheres on the same grid, permittivity 12"""
    for d in rows('boxes/adjusted_volumes.jsonl'):print(d['tag'],d['cells'],'cells | adjusted %.2e'%d['adjusted'],'| identical','%.2e'%d['equal'] if d['equal'] else '-','| volume rms %.3f'%d['rms'])
def static():
    """Table S3: static F, geometric mean of two patterns of 512 particles; spheres without a grid, shaped particles at 24 cells per spacing"""
    M=collections.defaultdict(list);g=boxes('static')
    for d in rows('spheres_sharp/fig2a.jsonl'):
        if d['order']==4:M[d['pattern'].split('_')[0],round(d['ratio'],3)].append(d['F'])
    print('eps_p  random: spheres  shaped    stealthy: spheres  shaped')
    for r in sorted({k[1] for k in M}):print(f'{r:<6g}',*('%14.1e%10.1e'%(gm(M[p,r]),gm([d['F'] for d in g[p,'tuned',512,24,r]])) for p in P))
def cells():
    """Table S4: static F of shaped particles against the number of cells per spacing"""
    g=boxes('static')
    for p,r in (('sh83',4),('sh83',12),('sh83',50),('rsa',12)):print(f'{P[p]:9s} eps_p {r:<3d}','  '.join(f'{c} cells: '+'%.1e'%gm([d['F'] for d in g[p,'tuned',512,c,r]]) for c in (16,24,32)))
def waves():
    """Fig. 1(d): a/l from waves, eps_p = 12, 24 cells per spacing, two patterns of 512 particles; then the text on the static law: 1/l of the spheres for k < K/2 (512 and 1728 particles, eps_p = 12 and 4) divided by k^4 F/6 pi, F of the grid averaged over |Q| <= 2k with the weight 1/Q as for the lines of Fig. 1(d)"""
    g=boxes('wave');T=[('rsa','spheres'),('sh83','spheres'),('rsa','tuned'),('sh83','tuned')];print('ka    ',' '.join(f'{P[p]+", "+MED[m]:>18s}' for p,m in T))
    for k in sorted({round(d['k'],3) for d in g['rsa','spheres',512,24,12]}):print(f'{k:<6.2f}',' '.join('%18.1e'%gm([d['inv_kl']*d['k'] for d in g[p,m,512,24,12] if round(d['k'],3)==k]) for p,m in T))
    import boxes_data as D
    n2=collections.Counter(a*a+b*b+c*c for a in range(-6,7) for b in range(-6,7) for c in range(-6,7));s=[m for m in sorted(n2) if m]
    def F(p,r,k):
        q,f,w=np.array([(2*np.pi*m**.5/d['N']**(1/3),x,n2[m]) for (a,m_,N,c,e),v in boxes('static').items() if (a,m_,c,e)==(p,'spheres',24,r) for d in v for m,x in zip(s,d['shells'])]).T;j=q<=2*k*1.001;return np.average(f[j],weights=w[j]/q[j])
    for p in P:v=[y/(k**4*F(p,r,k)/6/np.pi) for r in (12,4) for N,k,c,n,y,o in D.boxes(float(r),p,'spheres') if k<1.55];print(f'{P[p]:9s} waves / static law %.2f to %.2f'%(min(v),max(v)))
def law():
    """Text on Eq. (5): static F of identical stealthy spheres divided by Eq. (5)"""
    G=lambda e,S:(e-1)**4*S/3/e**2;E=lambda r,f,S:G(1+3*f*(r-1)/(r+2-f*(r-1)),S);A=rows('search/law.jsonl')
    print('f = 0.1,',len(A),'patterns, N',min(s['N'] for s in A),'to',max(s['N'] for s in A),'| window %.2f/a to %.2f/a'%(min(s['K2'] for s in A),max(s['K2'] for s in A)))
    for r in ('1.5','4','12'):v=[s['F0'][r]/E(float(r),s['fill'],s['Stau0']) for s in A];print(f'   eps_p {r:>3s}, eps from Maxwell Garnett: mean %.3f, %.3f to %.3f'%(np.mean(v),min(v),max(v)))
    S={s['pattern']:s['Stau0'] for s in A};T=[(f,t['eps'][r],1/12 if r.startswith('0.08') else float(r),S['rule_%d_%d_%d'%(t['N'],t['m'],t['seed'])]) for t in json.load(open(DATA+'spheres_sharp/F3_rule_start.json')) for r,f in t['F'].items()]
    for n,v in (('eps of the static solution',[f/G(e,s) for f,e,r,s in T]),('eps from Maxwell Garnett',[f/E(r,.1,s) for f,e,r,s in T])):print(f'f = 0.1, three patterns, eps_p 1/12 to 50, {n}: %.3f to %.3f'%(min(v),max(v)))
    S={s['pattern']:s['S_tau'] for s in rows('boxes/stau.jsonl')};v=[d['F']/E(d['ratio'],.2,S['512_'+d['pattern']]) for d in rows('spheres_sharp/fig2a.jsonl') if d['order']==4 and d['pattern'].startswith('sh83')];print('f = 0.2, two patterns of 512, eps_p 1/12 to 50, eps from Maxwell Garnett: %.2f to %.2f'%(min(v),max(v)))
def statics2d():
    """Text on the static solution in two dimensions: F of 500 rods, area fraction 0.35, 24 multipole orders (rods/stat2.py)"""
    print('positions  eps_p   circular   shaped')
    for d in rows('rods/static.jsonl'):print('%-9s %6.4g %10.1e %8.1e'%({'r':'random','s':'stealthy'}[os.path.basename(d['file'])[0]],d['ratio'],d['circles']['F'],d['uniform']['F']))
def powers():
    """Table S5: exponents of 1/l for k < K/2 (number of wave numbers in parentheses)"""
    g=boxes('wave')
    for m in ('tuned','spheres'):
        for N,c in ((512,16),(512,24),(512,32),(1728,18),(1728,24)):
            t=f'{MED[m]:8s} N {N:4d} {c} cells'
            for r in (12,4):
                for p in ('sh83','rsa'):
                    q=collections.defaultdict(list)
                    for d in g.get((p,m,N,c,r),[]):
                        if d['k_over_KW']<.5 and d['res']<1e-4:q[round(d['k'],4)].append(d['inv_kl']*d['k'])
                    if len(q)>1:t+=f' | eps_p {r} {P[p]} %.1f ({len(q)})'%np.polyfit(np.log(sorted(q)),[np.log(gm(q[k])) for k in sorted(q)],1)[0]
            print(t)
def search():
    """Not in the article (only the starting positions are, see law): searches whose sum of squares fell below 1e-12 of its initial value, against conditions/coordinates"""
    for k,name in (('rule','dipole condition (random dipole fields)'),('all','dipoles and quadrupoles at eps_p = 12')):
        S=rows(f'search/scan_{k}.jsonl');print(name,'| N',min(s['N'] for s in S),'to',max(s['N'] for s in S),'|',', '.join(f'{a:g} to {b:g}: {sum(s["res"]<1e-12 for s in S if a<s["f"]<=b)} of {sum(a<s["f"]<=b for s in S)}' for a,b in ((0,.985),(.985,1),(1,9))))
def sharp():
    """F of identical spheres with sharp surfaces, geometric mean of three patterns. Only the stealthy starting positions belong to the article (test of Eq. (5), see law), the optimized ones do not"""
    T={k:json.load(open(DATA+f'spheres_sharp/F3_{k}.json')) for k in ('rule_start','rule_result','all_result')};R=list(T['rule_start'][0]['F']);m={k:np.array([gm([p['F'][r] for p in v]) for r in R]) for k,v in T.items()};print('eps_p         ',' '.join('%8s'%r for r in R));print('stealthy      ',fmt(m['rule_start']));print('dipole rule   ',fmt(m['rule_result']));print('gain          ',' '.join('%8.0f'%v for v in m['rule_start']/m['rule_result']));print('solved for 12 ',fmt(m['all_result']))
def smooth():
    """Not in the article: ratio of F at the stealthy starting positions to F after the search, spheres with a smooth edge"""
    v=range(-4,5);c=collections.Counter(a*a+b*b+d*d for a in v for b in v for d in v);c={q:n for q,n in c.items() if 0<q<=13};W=sum(c.values());U=[1/12,1.5,4,12,50]
    def F(f,kind):
        s={round(float(r),3):sum(x['F'][str(q)]*n for q,n in c.items())/W for r,x in json.load(open(DATA+f'spheres_smooth/univ_N1000_{f}.json'))['static'][kind+' main'].items()};return np.array([s[round(r,3)] for r in U])
    out=lambda n,v:print(f'{n:14s}',' '.join('%9.3g'%x for x in v));out('eps_p',U)
    g=np.array([F(f,'stealthy')/F(f,'rule') for f in [f'm13_r12_p100_w120_s{s}' for s in range(4)]+['m16_r12_p100_w120_s4','m16_r4_p100_w120_s5']]);out('dipole rule',np.exp(np.log(g).mean(0)));out('smallest',g.min(0));out('largest',g.max(0))
    st=[F(f'm13_r{r}_p100_w120_s{s}','stealthy') for r in (12,4) for s in range(4)]
    for r in (4,12):out(f'solved for {r}',np.exp(np.log(st).mean(0)-np.mean([np.log(F(f'm13_r{r}_p100_w120_s{s}','silent')) for s in range(4)],0)))
def slabs():
    """Text on Fig. 4 and on the resolution: slabs of 800 spacings, soft faces, mean over ka = 0.92 to 1.10; the spheres with a smooth edge are not in the article"""
    from slabs_data import rec,rect,b
    for k,n in (('rsa','random, smooth edge'),('sh20','stealthy, 4.1/a, smooth edge'),('sh35','stealthy, 5.0/a, smooth edge'),('rule','dipole rule, smooth edge'),('relax','solved for 12, smooth edge')):
        t=f'{n:32s}'
        for r in (12.,4.):T,R,S=rec(k,r,'soft',800.,pols=(0,));t+=f' | eps_p {r:g}: transmitted {b(T,.39,.47).mean():.4f} scattered {b(S,.39,.47).mean():.1e}'
        print(t)
    print('sharp surfaces, f = 0.2, eps_p 12, TorchFDTD (Fig. 4)')
    for k,m,n in (('ball',12,'spheres, random'),('ball_sh83',16,'spheres, stealthy, 3.1/a'),('einc',12,'shaped, random'),('einc',16,'shaped, random')):T,R,S=rect(k,800.,m);print(f'{n:25s} {m} cells | transmitted {b(T,.39,.47).mean():.4f} scattered {b(S,.39,.47).mean():.1e}')
    print('transmission with other grids (cells per spacing, thickness)')
    for k,m,H in (('ball',12,200.),('ball',16,200.),('ball',12,300.),('ball',16,300.),('ball_sh83_H120',12,100.),('ball_sh83_H120',16,100.),('ball_sh83_H120',20,100.),('einc',12,200.),('einc',16,200.),('einc',12,800.),('einc',16,800.),('rsa',9,200.),('rsa',12,200.),('rsa',16,200.)):print(f'{k:14s} {m:3d} {H:4.0f}  {b(rect(k,H,m)[0],.39,.47).mean():.4f}')
    from slabs_data import k,near;o=[]
    for lo,hi in ((.41,.556),(.58,.785),(.82,.878),(.91,1.112)):q=(k>lo)&(k<hi)&~near;o.append('ka %.2f: %.0f %%'%(k[q].mean(),100*(1-np.exp((np.log(rect('einc',800.,16)[2][q])-np.log(rect('einc',800.,12)[2][q])).mean()))))
    print('share scattered by the shaped particles at 800 spacings, decrease from 12 to 16 cells:',', '.join(o))
def balance():
    """Text on Fig. 4(f): power in all diffraction orders minus incident power for the slabs of 800 spacings: smallest and largest value and median of the magnitude"""
    from slabs_data import T4,k
    for kd,m in (('ball',12),('ball_sh83',16),('einc',16)):
        q=T4[kd,m,800.,0];l=2*np.pi*q['eo']**.5/k;T=np.array(q['T']);b=sum(np.array(q[n]) for n in ('T','R','fwd','bwd'))-1
        print(kd,'largest T %.5f, T > 1 at'%T.max(),(T>1).sum(),'wave numbers')
        for n,j in (('.92<ka<1.10',(k>.92)&(k<1.1)),('lambda>=7.3a',l>7.25),('lambda>=5.7a',l>5.65),('all',l>0)):print('   %-13s %8.1e %8.1e %8.1e'%(n,b[j].min(),b[j].max(),np.median(abs(b[j]))))
def decay():
    """Table S6: decay rate of the transmission of Fig. 4(d) with thickness (units of 1/a) and static law k^4 F/6 pi with F of the same positions: static solution for the random ones (9 cells per spacing), Eq. (5) with S_tau averaged over |Q| <= 2k for the stealthy ones (boxes/stau.py)"""
    from slabs_data import T4,k,near,share
    s={d['pattern']:d for d in rows('boxes/stau.jsonl')}['pat_ball_sh83_H800'];e=1+3*.2*11/(14-.2*11);F5=lambda k:(e-1)**4*np.interp(2*k,s['q'],s['weighted'])/3/e**2
    H=np.array([100.,200.,400.,800.]);print('ka     random: slabs, law      stealthy: slabs, law')
    for lo,hi in ((.41,.556),(.58,.785),(.82,.878),(.92,1.10)):
        q=(k>lo)&(k<hi)&~near;o='%.2f'%k[q].mean()
        for kd,m,F in (('ball',12,1.74e-2),('ball_sh83',16,F5(k[q]))):y=[-np.log(np.array(T4[kd,m,h,0]['T'])[q]).mean() for h in H];o+='   %.1e %.1e'%(np.polyfit(H,y,1)[0]/share[q].mean(),(k[q]**4*F).mean()/6/np.pi)
        print(o+'   F of the stealthy positions %.1e'%F5(k[q].mean()))
def slabs96():
    """Not in the article: slabs of 96 and 48 spacings at stealthy places (taper 0: plane faces): scattered share of identical spheres divided by that of the shaped particles, both polarizations"""
    A=[r for r in rows('slabs/slabs_96.jsonl') if r['places']=='sh83'];I=((.18,.26),(.26,.34),(.34,.42),(.42,.48));print('thickness taper cells eps_p | ka =',', '.join(f'{3.1*a:.2f} to {3.1*b:.2f}' for a,b in I))
    for H,t,c,r in sorted({(q['H'],q['taper'],q['cells'],q['ratio']) for q in A}):
        s={};R=[q for q in A if (q['H'],q['taper'],q['cells'])==(H,t,c)]
        for m in ('spheres','uniform'):v=[q for q in R if q['ratio']==r and q['medium']==m];x=np.array(v[0]['k_over_KC']);y=np.mean([q['scattered'] for q in v],0);s[m]=np.array([y[(x>=a)&(x<=b)].mean() for a,b in I])
        print(f'{H:<9g} {t:<5g} {c:<5d} {r:<5g}',' '.join('%14.3g'%v for v in s['spheres']/s['uniform']))
def errors():
    """Table S7: shaped particles with random errors; 1/l of identical spheres without errors divided by that of the shaped particles, k = 0.4 K, K = 3.312/a"""
    W=collections.defaultdict(list);k=.4*3.312
    for l in open(DATA+'boxes/errors.txt'):
        m=re.match(r'draw \d v=(\S+) u=(\S+) r=(\d+): static',l);c=(int(m[3]),float(m[1]),float(m[2])) if m else c if not l.startswith('../') else None;m=re.match(r'\s+wave k/KW=0.4: 1/\(kl\) (\S+)',l)
        if m:W[c].append(float(m[1]))
    ref={4:3.360e-05,12:k**3*1.136e-3/6/np.pi}      # identical spheres at the same places: wave solver (eps_p = 4), static law with F = 1.136e-3 of the same box (12)
    for v,u in ((0,0),(.003,0),(.01,0),(0,.01),(.01,.01)):print(f'size {100*v:g} %, displacement {u:g} a',' '.join(f'| eps_p {r}: %.2g'%(ref[r]/np.mean(W[r,v,u])) for r in (4,12)))
def rods():
    """Not in the article: power sent to the side by the rods of figures/rods.py, relative to the incident power"""
    from rods_data import cur
    a,b,c=cur('thin'),cur('thinc'),cur('thinrc');print('GHz    shaped  circular, same positions  circular, random (%d rods)'%c[1.][2])
    for k in sorted(a):
        if .95<k<1.65:print('%-5.1f %8.1e %15.1e %22.1e'%(a[k][1],a[k][0],b[k][0],c[k][0]))
ALL=[heights,volumes,static,cells,powers,decay,errors,law,statics2d,shapes,waves,slabs,balance,bloch,polarization,search,sharp,smooth,slabs96,rods]
for f in ALL:
    if len(sys.argv)<2 or f.__name__ in sys.argv[1:]:print('\n'+f.__name__+' - '+f.__doc__);f()
