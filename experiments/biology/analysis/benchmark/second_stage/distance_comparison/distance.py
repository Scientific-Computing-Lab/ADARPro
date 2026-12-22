"""Compare the retained gain of two types of distances in the logistic stage."""
from pathlib import Path
import sys, os, tempfile, subprocess, ctypes as ct
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
from common import *
import fit
from scipy.stats import rankdata
from scipy.special import expit
dest=DIR/os.environ.get('DIST_DIR','run')
split=HERE/'competition_split/run'
cfg=read(OUT/'features.json')
cols={'A':fit.SCORES,'S':fit.BASE,'B':fit.BASE+COMP[:4],'C':fit.specifications(cfg)['full']+COMP[:4]}
keys={'A':'scores','S':'picture','C':'distance'}
def preflight():
    paths=[OUT/'manifest.json',OUT/'verification.json',split/'inputs.json',split/'scripts.json',split/'summary.json']
    check(read(split/'summary.json')['shared_rows']==79135,'comparison')
    for src in [read(split/'inputs.json'),read(split/'scripts.json'),read(OUT/'manifest.json')['scripts']]:
        for name,v in src.items():
            check(v==sha256(Path(name)),name)
    check(len(cols['B'])==8 and set(cols['B'])<set(cols['C']) and len(cols['C'])==41,'spec')
    for t in CONTEXTS:
        for a,k in keys.items():
            root=(split if a=='C' else OUT)/t/k
            paths.extend([root/n for n in ('oof.parquet','result.json','bootstrap.npy','models.json')])
            check(all(m['raw']==cols[a] for m in read(root/'models.json')),a,t)
    save(dest/'pins.json',{str(p):sha256(p) for p in paths})
    save(dest/'columns.json',cols)
    print('Input hashes, original model columns and scripts verified.',flush=True)

def partition(p,bank,pooled):
    # Weight each positive-negative comparison equally. Repeated draws of a duplex
    # share its ID, so same-ID comparisons have multiplicity squared.
    z=np.zeros((len(bank['ids']),3))
    for pid,g in p.groupby('pair_id'):
        y=g.label.to_numpy()
        n=int(y.sum())
        u=rankdata(g.probability)[y==1].sum()-n*(n+1)/2
        z[np.searchsorted(bank['ids'],pid)]=[n,len(y)-n,u]
    w=np.vstack([np.ones(len(z)),bank['weights']])
    pos,neg,u=z.T
    total=(w@pos)*(w@neg)
    same_n=(w*w)@(pos*neg)
    same_u=(w*w)@u
    check((same_n>0).all() and (total>same_n).all(),'comparisons')
    overall=rankdata(p.probability)[p.label==1].sum()-pos.sum()*(pos.sum()+1)/2
    error([overall/total[0]],[pooled[0]])
    return np.column_stack([same_u/same_n,(pooled*total-same_u)/(total-same_n)]),[same_n[0],total[0]-same_n[0]]

def endpoint(t):
    folder=dest/t
    folder.mkdir()
    root=OUT/t
    bank=dict(np.load(OUT/'draws.npz'))
    x=pd.read_parquet(root/'features.parquet')
    cr.check_development(x)
    cr.check_pair_folds(x)
    check((len(x),x.pair_id.nunique())==SIZE[t] and x.example_id.is_unique,t)
    bases=[pd.read_parquet(root/f'base_{k}.parquet') for k in FOLDS]
    for b in bases:
        check(b[ID].equals(x[ID]),t,'scores')
        error(b.gap,x[GAP])
        error(b.gap,np.log1p(x.start2-x.end1))
    first=x.genomic_position_0based.between(x.start1,x.end1,inclusive='left')
    other=x.genomic_position_0based.between(x.start2,x.end2,inclusive='left')
    check((first^other).all(),'arm')
    a,b=np.log1p(x.arm1_same),np.log1p(x.arm2_same)
    error(x[COMP[:4]],np.column_stack([np.where(first,a,b),np.where(first,b,a),np.minimum(a,b),np.maximum(a,b)]))
    arrays={}
    checks=[]
    for label in ['A','S','C','B']:
        if label=='B':
            folds,models=zip(*[fit.fit_one(t,k,b,x,cols[label],cfg) for k,b in enumerate(bases)])
            p=align(pd.concat(folds),x.example_id)
            save(folder/'models.json',models)
            p.to_parquet(folder/'oof.parquet',index=False)
        else:
            src=(split if label=='C' else OUT)/t/keys[label]
            p=pd.read_parquet(src/'oof.parquet')
            models=read(src/'models.json')
        check(p[ID].equals(x[ID]),'roster',label,t)
        replay=0.
        for k,m in enumerate(models):
            train=~x.development_fold.isin([k,(k+1)%5])
            test=x.development_fold==k
            check(m['outer_fold']==k and m['inner_fold']==(k+1)%5 and m['train_rows']==train.sum(),'roles')
            mat=[(bases[k] if c in bases[k] else x)[c].to_numpy(float) for c in cols[label] if c not in m['vocabulary']]
            for c,v in m['vocabulary'].items():
                check(sorted(x.loc[train,c].unique())==v,'vocabulary')
                val=x[c].to_numpy()
                mat.extend((val==k0).astype(float) for k0 in v)
            mat=np.column_stack(mat)
            check(np.allclose(mat[train].mean(0),m['mean'],atol=1e-10,rtol=1e-10),'mean')
            std=mat[train].std(0)
            check(np.allclose(np.where(std<1e-12,1,std),m['scale'],atol=1e-10,rtol=1e-10),'scale')
            prob=expit(((mat[test]-m['mean'])/m['scale'])@m['coef']+m['intercept'])
            replay=max(replay,error(prob,p.probability[test]))
            check(same(prob>=m['threshold'],p.prediction[test]) and (p.threshold[test]==m['threshold']).all(),'calls')
        boot,dev=fit.bootstrap(p,bank)
        delta=0
        if label!='B':
            orig=read(src/'result.json')
            delta=max(error(boot[0],[orig[m] for m in fit.METRICS]),error(boot[1:],np.load(src/'bootstrap.npy')))
        part,counts=partition(p,bank,boot[:,0])
        arrays[label]=np.column_stack([boot,part])
        checks.append(dict(context=t,stage=label,rows=len(x),duplexes=x.pair_id.nunique(),within=int(counts[0]),across=int(counts[1]),
                           probability_error=replay,sklearn_error=dev,reference_error=delta))
    np.savez_compressed(folder/'metrics.npz',**arrays)
    pd.DataFrame(checks).to_csv(folder/'checks.csv',index=False)
    print(t,'complete',flush=True)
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
        check(pool(endpoint,CONTEXTS)==list(CONTEXTS),'rosters')
    save(dest/'timing.json',dict(seconds=time.monotonic()-start))
