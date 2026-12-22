"""Screen previous final short graphs on named training and validation sources only."""
from replay import *
from multiprocessing import Pool
old=SC/'oof_snap/reg2'
raw=SC/'final_locked/raw_clean/development_raw_individual_tissue_sites_cropped.CLEAN.parquet'
master=SC/'s3_out/site_master_cropped_foldfix.parquet'
def one(arg):
    t,eligible=arg
    file=IN/f'{t}_canonical.parquet'
    pin(file,read(IN/'geometry.json')['files'][file.name])
    data=pd.read_parquet(file)
    examples=fg.build_graphs(data[['sequence','structure','local_position','example_id','label']],fg.upstream_modules(A))
    rows=[]
    for r in eligible:
        folder=old/r['output_dir']/t/r['mode']
        cfg=read(folder/'config.json')
        stat=read(folder/'summary.json')
        f=folder/'best.pth'
        digest=pin(f,stat['checkpoint_sha256'])
        check(cfg['seed']==int(r['seed']) and cfg['epochs']==1000 and cfg['batch_size']==256 and not cfg['canonical_test_access'],r['run_id'])
        check(stat['train_raw_rows']==spec['endpoints'][t]['raw_train'] and stat['train_pairs']==spec['endpoints'][t]['raw_pairs'],t)
        p,y=fg.score_all_rows(f,r['mode'],examples,256,torch.device('cpu'))
        v=data.source_split.eq('valid')
        saved=pd.read_parquet(folder/'validation_predictions.parquet').set_index('example_id').loc[data.loc[v,'example_id']]
        check(np.array_equal(data.label,y) and np.isfinite(p).all() and np.array_equal(saved.label,data.loc[v,'label']),t)
        err=float(abs(saved.probability.to_numpy()-p[v]).max())
        changes=int(np.sum((p[v]>=stat['threshold'])!=saved.prediction.to_numpy()))
        rec=dict(context=t,seed=cfg['seed'],checkpoint=str(f.relative_to(ROOT)),sha256=digest,replay_error=err,changes=changes,
                 matched=err<=1e-5 and changes==0)
        if rec['matched']:
            dest=B/'models'/f"candidate_{t}_{cfg['seed']}.parquet"
            frame(dest,data[ID].assign(probability=p))
            rec.update(scores=dest.name,score_hash=sha(dest))
        rows.append(rec)
        print(rec,flush=True)
    return rows
if __name__=='__main__':
    hist=list(csv.DictReader((SC/'s16_retrain/fin_ref_job_manifest.csv').open()))
    rows=[r for r in hist if r['mode']==spec['graph_local_modes'][0] and int(r['seed']) in spec['graph_local_seeds']]
    check(len(rows)==8,'candidate inventory')
    ids={r['run_id'] for r in rows}
    with (old/'experiments/experiments.csv').open() as f:
        proofs={r['run_id']:json.loads(r['input_hashes']) for r in csv.DictReader(f) if r['run_id'] in ids}
    check(set(proofs)==ids and all(q==dict(raw_development_sites=sha(raw),site_master=sha(master)) for q in proofs.values()),'inputs')
    for t in T[:-1]:
        x=pd.read_parquet(raw,filters=[('context','=',t)])
        y=pd.read_parquet(IN/f'{t}_raw.parquet')
        keep=y.source_split.eq('train')&y.binary_label.isin([0,1])
        i=x.pair_id.isin(y.loc[keep,'pair_id']) & x.binary_label.isin([0,1])
        match(x.loc[i],y.loc[keep],['sequence','structure','local_position','editing_index','pair_id','site_id','binary_label'])
        print('Identical training rows',t,int(i.sum()),flush=True)
    with Pool(4) as pool:
        results=pool.map(one,[(t,[r for r in rows if r['context']==t]) for t in T[:-1]])
    save(LOG/'candidates.json',[z for group in results for z in group])
