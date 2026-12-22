"""Separate nearest same-orientation distances from the number of intervening Alus."""
from pathlib import Path
import sys, os, subprocess, tempfile, ctypes as ct
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
from common import *
import fit
DEST=DIR/os.environ.get('SPLIT_DIR','run')
cfg=read(OUT/'features.json')
ref=fit.specifications(cfg)['full']
dist=COMP[:4]
count=COMP[4:]
sd=['sh_'+c for c in dist]
sc=['sh_'+c for c in count]
new={'distance':dist,'count':count,'sh_distance':sd,'sh_count':sc,
     'real_distance_sh_count':dist+sc,'sh_distance_real_count':sd+count}
old={'full':[],'competition':COMP}
tests={
 'distance_only':('distance','full'),
 'distance_vs_shuffle':('distance','sh_distance'),
 'count_only':('count','full'),
 'count_vs_shuffle':('count','sh_count'),
 'distance_given_count':('competition','count'),
 'distance_given_count_vs_shuffle':('competition','sh_distance_real_count'),
 'count_given_distance':('competition','distance'),
 'count_given_distance_vs_shuffle':('competition','real_distance_sh_count')}

def preflight():
    check(read(OUT/'decision.json')['carry']=='full' and len(ref)==37,'previous selection')
    check(read(OUT/'verification.json')['rows_per_arm']==79135,'roster')
    paths=[OUT/f for f in ('manifest.json','verification.json','draws.npz','donors.parquet','decision.json','features.json','metrics.csv')]
    for p,h in read(OUT/'manifest.json')['scripts'].items():
        if Path(p).name in ['common.py','metrics.c','fit.py','gap_stage.py','hierarchical_gate.py','residual.py']:
            check(sha256(Path(p))==h,p,'changed recipe')
    bank=np.load(OUT/'draws.npz')
    check(bank['weights'].shape==(NS,705) and (bank['weights'].sum(1)==705).all(),'paired draws')
    donors=pd.read_parquet(OUT/'donors.parquet').query("unit=='pair_id'")
    coverage=[]
    for t in CONTEXTS:
        base=OUT/t
        paths+=[base/'features.parquet']+[base/f'base_{k}.parquet' for k in FOLDS]
        d=pd.read_parquet(base/'features.parquet')
        check((len(d),d.pair_id.nunique())==SIZE[t] and d.example_id.is_unique,t)
        cr.check_development(d)
        cr.check_pair_folds(d)
        for arm,add in old.items():
            paths.extend(base/arm/n for n in ('oof.parquet','result.json','bootstrap.npy','models.json'))
            check(all(m['raw']==ref+add for m in read(base/arm/'models.json')),arm,'columns')
            check(pd.read_parquet(base/arm/'oof.parquet',columns=ID).equals(d[ID]),t,arm,'sites')
        for k in FOLDS:
            g=d[d.development_fold.eq(k)]
            z=donors[(donors.context==t)&(donors.fold==k)]
            donor=dict(zip(z.recipient.astype(int),z.donor.astype(int)))
            check(len(z)==len(donor) and set(donor)==set(g.pair_id)==set(donor.values()),'assignment')
            pairs=g.drop_duplicates('pair_id').set_index('pair_id')
            first=g.genomic_position_0based.between(g.start1,g.end1,inclusive='left')
            second=g.genomic_position_0based.between(g.start2,g.end2,inclusive='left')
            check((first^second).all() and g.groupby('pair_id')[ARM].nunique().max().max()==1,'arm')
            for pre,ids in [('',g.pair_id),('sh_',g.pair_id.map(donor))]:
                v=pairs.loc[ids,ARM].to_numpy(float)
                a,b=np.log1p(v[:,:2]).T
                expected=np.column_stack([np.where(first,a,b),np.where(first,b,a),np.minimum(a,b),np.maximum(a,b),v[:,2]])
                error(g[[pre+c for c in COMP]],expected)
            coverage.append(dict(context=t,fold=k,rows=len(g),pairs=len(z),same_donor=sum(i==j for i,j in donor.items())))
    pd.DataFrame(coverage).to_csv(DEST/'coverage.csv',index=False)
    save(DEST/'design.json',dict(base=ref,additions={**old,**new},tests=tests,draws=NS))
    save(DEST/'inputs.json',{str(p):sha256(p) for p in paths})
    print('Checked all development keys, component definitions, paired draws and donor assignments.',flush=True)

def endpoint(t):
    root=OUT/t
    x=pd.read_parquet(root/'features.parquet')
    bases=[pd.read_parquet(root/f'base_{k}.parquet') for k in FOLDS]
    for b in bases:
        check(b[ID].equals(x[ID]),t,'fold table')
        error(b.gap,x[GAP])
    bank=dict(np.load(OUT/'draws.npz'))
    for arm in old:
        p=pd.read_parquet(root/arm/'oof.parquet')
        result=read(root/arm/'result.json')
        boot,dev=fit.bootstrap(p,bank)
        error(boot[0],[result[m] for m in fit.METRICS])
        error(boot[1:],np.load(root/arm/'bootstrap.npy'))
    print(t,'both references reproduced',flush=True)
    for arm,extra in new.items():
        start=time.monotonic()
        folder=DEST/t/arm
        folder.mkdir(parents=True,exist_ok=False)
        folds,params=zip(*[fit.fit_one(t,k,b,x,ref+extra,cfg) for k,b in enumerate(bases)])
        pred=align(pd.concat(folds),x.example_id)
        check(pred[ID].equals(x[ID]),t,arm,'alignment')
        boot,dev=fit.bootstrap(pred,bank)
        pred.to_parquet(folder/'oof.parquet',index=False)
        save(folder/'models.json',params)
        np.save(folder/'bootstrap.npy',boot[1:])
        save(folder/'result.json',dict(context=t,arm=arm,n=len(x),pairs=x.pair_id.nunique(),inputs=len(ref+extra),
             sklearn_max_error=dev,elapsed=time.monotonic()-start,**dict(zip(fit.METRICS,boot[0]))))
        print(t,arm,round(time.monotonic()-start,2),'seconds',flush=True)
    return t

if __name__=='__main__':
    start=time.monotonic()
    preflight()
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        so=Path(tmp)/'metrics.so'
        subprocess.run(['gcc','-Wall','-Werror','-O3','-shared','-fPIC',str(HERE/'metrics.c'),'-o',str(so)],check=True)
        fit.evaluate=ct.CDLL(str(so)).evaluate
        fit.evaluate.restype=None
        fit.evaluate.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
        check(pool(endpoint,CONTEXTS)==list(CONTEXTS),'endpoints')
    save(DEST/'timing.json',dict(seconds=time.monotonic()-start))
