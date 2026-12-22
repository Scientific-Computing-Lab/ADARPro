"""Apply long development weights to independent window sequences on CPU."""
from replay import *
from multiprocessing import Pool
from pathlib import Path
reuse=R/'checks/s7_dev_reuse.csv'
pin(reuse,'7041b4f7a4b1900a2f57d60449a460bf85f285a8420b74b01b453e97817f6e99')
manifest=pd.read_csv(reuse)
root=B/'models/long_on_windows'
def score(args):
    t,kind,seed=args
    dest=root/f'{t}_{kind}_{seed}'
    dest.mkdir(exist_ok=True)
    if (dest/'done.json').exists():
        for name,digest in read(dest/'done.json').items():pin(dest/name,digest)
        return
    file=IN/f'{t}_canonical.parquet'
    pin(file,read(IN/'geometry.json')['files'][file.name])
    df=pd.read_parquet(file)
    frozen_inputs=read(IN/'rna.json')
    check(frozen_inputs['checked']==93919,t)
    cols=['sequence','structure','local_position','label','example_id']
    isolated=df[cols].copy()
    examples=(fg.build_graphs(isolated,fg.upstream_modules(A)) if kind=='graph'
              else fg.canonical_window_examples(isolated,partner_lane='opposite'))
    mode=spec['graph_local_modes'][int(kind=='cnn')]
    key=manifest[(manifest.tissue==t)&(manifest.reader==kind)&(manifest.seed==seed)]
    check(sorted(key.outer)==list(range(5)),args)
    receipts={}
    for r in key.itertuples():
        path=ROOT/r.checkpoint
        pin(path,r.sha256)
        pin(path.parent/'config.json',r.config_sha256)
        out=dest/f'fold_{r.outer}.parquet'
        if out.exists() and (dest/f'fold_{r.outer}.json').exists():
            receipts[out.name]=pin(out,read(dest/f'fold_{r.outer}.json')['sha256'])
            continue
        p,y=fg.score_all_rows(path,mode,examples,256,torch.device('cpu'))
        check(np.isfinite(p).all() and np.array_equal(y,df.label),args)
        # Construct a second batch from the complete table to check any parent dependence.
        full=df.iloc[:256]
        orig=(fg.build_graphs(full,fg.upstream_modules(A)) if kind=='graph'
              else fg.canonical_window_examples(full,partner_lane='opposite'))
        reference,_=fg.score_all_rows(path,mode,orig,256,torch.device('cpu'))
        check(np.array_equal(p[:256],reference),'parent dependence')
        frame(out,df[ID].assign(probability=p))
        receipts[out.name]=sha(out)
        save(dest/f'fold_{r.outer}.json',dict(sha256=receipts[out.name],checkpoint=r.sha256,parent_check=256))
        print(t,kind,seed,r.outer,len(p),flush=True)
    save(dest/'done.json',receipts)
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    with Pool(6) as pool:
        for _ in pool.imap_unordered(score,[(t,k,s) for t in T for k in ('graph','cnn') for s in spec['graph_local_seeds']]):pass
    save(root/'complete.json',dict(receipts={f.parent.name:sha(f) for f in sorted(root.glob('*/done.json'))}))
