"""Reproduce saved validation predictions for each original final model."""
from lib import *
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
sys.path.insert(0,str(A/'src'))
from adarpro.models import final_gap_stage as fg, gap_stage as gap

def run(t):
    x=canonical(t)
    scores=x[ID].copy()
    cropped=IN/f'{t}_canonical.parquet'
    pin(cropped,read(IN/'geometry.json')['files'][cropped.name])
    w=pd.read_parquet(cropped)
    w=w.set_index('example_id',verify_integrity=True).loc[x.example_id].reset_index()
    match(x,w,ID)
    w=w[['sequence','structure','local_position','example_id','label']].copy()
    cache=IN/f'{t}_base.parquet'
    pin(cache,read(IN/f'{t}_replay.json')['sha256'])
    prior=pd.read_parquet(cache)
    match(x,prior,ID)
    v=x.source_split.eq('valid')
    receipts=[]
    device=torch.device('cpu')
    for name,mode in zip(('graph','cnn'),spec['graph_local_modes']):
        examples=(fg.build_graphs(x,fg.upstream_modules(A)) if name=='graph' else fg.canonical_window_examples(x,partner_lane='opposite'))
        isolated=(fg.build_graphs(w,fg.upstream_modules(A)) if name=='graph' else fg.canonical_window_examples(w,partner_lane='opposite'))
        all_p=[]; windows=[]
        for seed in spec['graph_local_seeds']:
            folder=A/f'models/final_v2/seed{seed}'/t/mode
            for file in ['best.pth','validation_predictions.parquet','config.json','summary.json']:frozen(folder/file)
            fg.load_final(folder,mode,t,device)
            p,y=fg.score_all_rows(folder/'best.pth',mode,examples,256,device)
            check(np.array_equal(x.label,y) and np.isfinite(p).all(),seed)
            saved=pd.read_parquet(folder/'validation_predictions.parquet').set_index('example_id').loc[x.loc[v,'example_id']]
            err=np.abs(p[v]-saved.probability.to_numpy())
            diff=(p[v]>=read(folder/'summary.json')['threshold'])!=saved.prediction.to_numpy()
            check(err.max()<=1e-5 and not diff.any(),(t,name,seed,err.max(),diff.sum()))
            scores[f'{name}_{seed}']=p
            check(np.max(np.abs(prior[f'{name}_{seed}'].to_numpy()-p))<=1e-5,'whole replay')
            q,obs=fg.score_all_rows(folder/'best.pth',mode,isolated,256,device)
            check(np.array_equal(w.label,obs) and np.isfinite(q).all() and q.min()>=0 and q.max()<=1,'short inference')
            scores[f'{name}_window_{seed}']=q
            windows.append(q)
            all_p.append(p)
            receipts.append(dict(mode=mode,seed=seed,rows=len(y),validation=len(saved),max_abs=float(err.max()),changes=int(diff.sum())))
            print(t,receipts[-1],flush=True)
        scores[name+'_logit']=gap.logit(gap.average_probabilities(all_p))
        scores[name+'_window_logit']=gap.logit(gap.average_probabilities(windows))
        del examples,isolated
    out=B/'models'/f'{t}_base.parquet'
    frame(out,scores)
    save(B/'models'/f'{t}_replay.json',dict(checks=receipts,sha256=sha(out)))
if __name__=='__main__':run(sys.argv[1])
