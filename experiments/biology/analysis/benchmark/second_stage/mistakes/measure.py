"""Verify saved fold fits, pool predictions, estimate paired uncertainty."""
from train import *
import tempfile,subprocess,ctypes as ct
def verify(t,scope,k,x):
    folder=R/t/f'{scope}{k}'
    done=read(folder/'complete.json')
    trans=read(folder/'transform.json')
    pred=pd.read_parquet(folder/'predictions.parquet')
    sel=read(folder/'selection.json')
    with gzip.open(folder/'fits.json.gz','rt') as f:fits=json.load(f)
    b=pd.read_parquet(OUT/t/f'base_{k}.parquet').set_index('example_id').loc[x.example_id].reset_index()
    check(b[ID].equals(x[ID]),'role keys')
    te=x.development_fold==k;tr=~x.development_fold.isin([k,(k+1)%5])
    check(pred[ID].equals(x.loc[te,ID].reset_index(drop=True)),t,k)
    blocks=[]
    for c,m in trans['metadata'].items():
        s=b[c] if c in B and c in b else x[c]
        if 'levels' in m:
            check(sorted(s[tr].unique())==m['levels'],'categories')
            blocks.extend([s.eq(v).to_numpy(float) for v in m['levels']])
        elif 'median' in m:
            error(m['median'],s[tr].median())
            blocks.extend([s.fillna(m['median']).to_numpy(float),s.isna().to_numpy(float)])
        else:
            error(m['default'],s[tr].mean())
            blocks.append(s.fillna(m['default']).to_numpy(float))
    # Metadata uses original insertion order, numeric columns precede one-hot columns on disk.
    matrix=np.empty((len(x),len(blocks)))
    matrix[:,sum((trans['columns'][c] for c in trans['metadata']),[])]=np.column_stack(blocks)
    check(np.allclose(matrix[tr].mean(0),trans['mean'],atol=1e-9,rtol=1e-10),'training mean')
    std=matrix[tr].std(0)
    check(np.allclose(np.where(std<1e-10,1,std),trans['scale'],atol=1e-9,rtol=1e-10),'training scale')
    z=(matrix[te]-trans['mean'])/trans['scale']
    models={tuple(m['inputs']):m for m in fits['models']}
    keys=list(fits['named'])
    weights=np.zeros((z.shape[1],len(keys)));intercepts=[];thresholds={}
    for j,n in enumerate(keys):
        m=models[tuple(fits['named'][n])]
        check(set(m['idx'])==set(sum([trans['columns'][c] for c in m['inputs']],[])),'columns')
        if n in sel:
            s=sel[n]
            count=next(i for i,v in enumerate(s['scores']) if v>=max(s['scores'])-.0001)
            check(s['kept']==s['order'][:count] and sorted(s['removal_auroc'])==s['removal_auroc'],'selection')
            check(set(c.removeprefix('sh_') for c in m['inputs'])==set(B+sum([families[f] for f in s['kept']],[])),'selected inputs')
        else:check(m['inputs']==arms()[n],'fixed')
        weights[m['idx'],j]=m['coef'];intercepts.append(m['intercept']);thresholds[n]=m['threshold']
    dev=error(expit(z@weights+intercepts),pred[keys].to_numpy())
    check(len(keys)==done['variants'] and len(models)==done['distinct'],'receipts')
    return pred,pd.DataFrame(thresholds,index=pred.index),dict(**done,max_error=dev),sel
def measure(t):
    bank=dict(np.load(OUT/'draws.npz'))
    weights=np.vstack([np.ones(len(bank['ids'])),bank['weights']])
    w2=weights**2
    x=base(t)
    extra=pd.read_parquet(R/t/'new.parquet')
    x=pd.concat([x,extra[new+['sh_'+c for c in new]+['exclude']]],axis=1)
    checks=[];changes=[];selections=[]
    for scope in ['primary','sensitivity']:
        if scope=='sensitivity':x=x[~x.exclude].reset_index(drop=True)
        parts,ths,audits,choices=zip(*[verify(t,scope,k,x) for k in FOLDS])
        checks.extend(audits)
        for k,choice in enumerate(choices):
            for n,s in choice.items():
                for f in families:
                    selections.append(dict(scope=scope,context=t,k=k,model=n,family=f,kept=int(f in s['kept']),rank=s['order'].index(f)+1))
        pred=pd.concat(parts,ignore_index=True)
        thresholds=pd.concat(ths,ignore_index=True)
        y=pred.label.to_numpy()
        calls=pred[thresholds.columns]>=thresholds
        check(len(pred)==len(x) and pred.example_id.is_unique,'size')
        if scope=='primary':
            for a in ['B','C']:
                q=align(loadref(t,a),pred.example_id)
                check(same(q.prediction,calls[a]) and same(q.threshold,thresholds[a]),'call replay')
        idx=np.searchsorted(bank['ids'],pred.pair_id)
        pos=np.bincount(idx,weights=y,minlength=w2.shape[1])
        neg=np.bincount(idx,weights=1-y,minlength=w2.shape[1])
        den=w2@(pos*neg)
        row_n=weights@(pos+neg)
        ranks=pred[thresholds.columns].groupby(pred.pair_id).rank()
        metrics={};maxdev=0
        for n in thresholds:
            p=pred[ID].assign(probability=pred[n],prediction=calls[n].astype(int))
            boot,dev=fit.bootstrap(p,bank)
            maxdev=max(maxdev,dev)
            numerator=np.bincount(idx,weights=y*ranks[n],minlength=len(pos))-pos*(pos+1)*.5
            within=(w2@numerator)/den
            mistakes=(y!=calls[n].to_numpy())
            rate=(weights@np.bincount(idx,weights=mistakes,minlength=len(pos)))/row_n
            error(rate[0],mistakes.mean())
            metrics[n]=np.column_stack([boot,within,rate])
            if n=='C_all':
                ref,_=dist.partition(p,bank,boot[:,0])
                error(within,ref[:,0])
            for ref in ('B','C'):
                for label,side in [(1,'FN'),(0,'FP')]:
                    ok=(y==label)
                    bad=(calls[ref]!=y)&ok;now=(calls[n]!=y)&ok
                    changes.append(dict(scope=scope,context=t,arm=n,reference=ref,side=side,before=bad.sum(),after=now.sum(),
                                        fixed=(bad&~now).sum(),introduced=(~bad&now).sum()))
        np.savez_compressed(R/t/f'{scope}_metrics.npz',**metrics)
        print(t,scope,len(metrics),maxdev,flush=True)
    for n,rows in [('checks',checks),('changes',changes),('selection',selections)]:
        pd.DataFrame(rows).to_csv(R/t/(n+'.csv'),index=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        so=Path(tmp)/'metrics.so'
        subprocess.run(['gcc','-Wall','-Werror','-O3','-shared','-fPIC',str(HERE/'metrics.c'),'-o',str(so)],check=True)
        fit.evaluate=ct.CDLL(str(so)).evaluate
        fit.evaluate.restype=None
        fit.evaluate.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
        pool(measure,CONTEXTS)
