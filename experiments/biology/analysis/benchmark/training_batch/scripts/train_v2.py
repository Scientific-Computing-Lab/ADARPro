"""Train one network configuration. Reuse the original samplers, trainers and score functions."""
from lib import *
import shutil,time,resource,tempfile
import torch

def install(task):
    pic='picture' in task['arm']
    tree=PIC/'c_code' if pic else A
    sys.path.insert(0,str(tree/'src'))
    from adarpro.models import multitask_oof as m
    check(Path(m.__file__).resolve().is_relative_to(tree.resolve()),'trainer path')
    frozen(tree/'src/adarpro/models/multitask_oof.py')
    if pic:
        from adarpro.models import arch_spec as arch
        if 'puzzler_eterna' not in arch.PICTURE_INPUTS:arch.PICTURE_INPUTS+=('puzzler_eterna',)
        d=spec['picture_spec'].copy()
        if task['arm']!='final_picture':d['gap_route']='none'
        mode=arch.ArchSpec.from_dict(d)
        mode.validate()
        if task['arm']=='final_picture':check(mode.sha256()==spec['picture_spec_sha256'],'picture spec')
        check(mode.picture_input=='puzzler_eterna' and mode.local_only,'picture mode')
    else: mode=spec['graph_local_modes'][int(task['arm']=='short_local')]
    baseline=m.upstream_modules(PIC/'c_tree' if pic else A)
    return m,mode,baseline

def inputs(task,scratch,smoke):
    t,arm=task['tissue'],task['arm']
    final=arm=='final_picture'
    geometry=read(IN/'geometry.json')
    sources={}
    def stage(f,p):
        staged=scratch/f.name
        if not smoke:shutil.copyfile(f,staged)
        else:staged=f
        sources[f.name]=pin(staged,p)
        return staged
    def get(name):
        f=IN/f'{t}_{name}.parquet'
        return pd.read_parquet(stage(f,geometry['files'][f.name]))
    x,raw=get('canonical'),get('raw')
    check(set(x.source_split)==set(raw.source_split)=={'train','valid'},'roles')
    if final:
        select=x.source_split.eq('valid')
        fit=x.source_split.eq('train')
        pool=raw.source_split.eq('train')
        k=None
    else:
        k=int(task['outer'])
        h=(k+1)%5
        check(h==int(task['select']),'selection fold')
        select=x.development_fold.eq(h)
        fit=~x.development_fold.isin([k,h])
        pool=~raw.development_fold.isin([k,h])
    train=raw[pool & raw.binary_label.isin([0,1])].reset_index(drop=True)
    excluded=set(x.loc[~fit,'pair_id'])
    check(not excluded & (set(train.pair_id)|set(x.loc[fit,'pair_id'])),'pair leakage')
    if not final:check(not set(x.loc[select,'pair_id'])&set(x.loc[~(fit|select),'pair_id']),'selection overlaps assessment')
    check(fit.sum()==int(task['draws_per_epoch']) and select.sum()==int(task['selection_rows']),'slot counts')
    if final:check(len(train)==spec['endpoints'][t]['raw_train'],'expanded fit')
    if smoke:
        train=train.groupby('binary_label').head(64).reset_index(drop=True)
        x=x.groupby(['development_fold','source_split','label']).head(3)
        select=select.loc[x.index]
        x=x.reset_index(drop=True)
    parent,window=None,None
    if 'picture' in arm:
        if not arm.startswith('short'):
            b=geometry['bank']
            parent=np.load(stage(J/b['path'],b['sha256']),mmap_mode='r')
        if not final:
            window=np.load(stage(IN/'window_pictures.npy',read(IN/'render.json')['sha256']),mmap_mode='r')
    print('roles',t,arm,len(train),len(x),int(select.sum()),'sources',sources,flush=True)
    return x,train,np.flatnonzero(select.to_numpy()),parent,window,sources

def build(m,mode,baseline,task,df,bank=None,raw=False):
    # Only the three isolated-window fields feed the biology of a gap-free example.
    cols=['sequence','structure','local_position','example_id']+(['editing_index'] if raw else ['label'])
    data=df[cols].copy()
    if bank is None and task['arm']=='short_local':
        if raw:return m.make_training_graphs(data,baseline,include_local=True,partner_lane='opposite',include_graph=False)
        return m.canonical_window_examples(data,partner_lane='opposite')
    graphs=m.make_training_graphs(data,baseline,include_local=False) if raw else m.build_graphs(data,baseline)
    if bank is not None:
        attach(task,graphs,df,bank)
    return graphs

def attach(task,graphs,df,bank):
    for g,i in zip(graphs,df.site_index):
        g.picture=torch.from_numpy(np.array(bank[i],dtype=np.uint8))[None]
    if task['arm']=='final_picture':
        for g,v in zip(graphs,df.gap_log1p):
            g.gap_context=torch.tensor([[v]],dtype=torch.float32)

def run(task,work,dest,smoke):
    start=time.time()
    m,mode,baseline=install(task)
    t,arm=task['tissue'],task['arm']
    pic='picture' in arm
    final=arm=='final_picture'
    seed=int(task['seed'])
    outer=None if final else int(task['outer'])
    actual=seed if final else seed+1000*m.CONTEXTS.index(t)+outer
    if not smoke:
        check(torch.cuda.is_available() and torch.cuda.device_count()==1 and '1080 Ti' in torch.cuda.get_device_name(0),'GPU')
    device=torch.device('cpu' if smoke else 'cuda')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1 if smoke else 8)
    x,raw,idx,parent,window,sources=inputs(task,work,smoke)
    bank=parent if parent is not None else window
    graphs=build(m,mode,baseline,task,x,bank)
    examples=build(m,mode,baseline,task,raw,bank,raw=True)
    select=[graphs[i] for i in idx]
    cfg=dict(task=task,seed=seed,mode=spec['picture_mode'] if final else (arm if pic else mode),
             context=t,outer_fold=outer,actual_seed=actual,canonical_test_access=False,inputs=sources,
             selection='published validation canonical rows' if final else 'inner fold canonical rows',
             per_epoch_samples=int(task['draws_per_epoch']),training_raw_rows=len(raw),training_raw_pairs=raw.pair_id.nunique(),
             epochs=int(task['epochs']),batch_size=256,precision='float32',torch=str(torch.__version__))
    options={}
    if pic:
        from adarpro.models import arch_spec as arch
        stats=m.s16_feature_stats(mode,examples,np.arange(len(examples)))
        if final:
            z=raw.gap_log1p.to_numpy(dtype=np.float64)
            check(np.allclose([z.mean(),z.std()],[stats['gap_context'][c][0] for c in ('mean','std')],rtol=1e-6),'gap stats')
        else:check(stats is None and not hasattr(examples[0],'gap_context'),'no gap')
        module_seed=actual+7000000
        cfg.update(arch.arm_config_fields(mode,seed=seed,fold_seed=None if final else actual,module_seed=module_seed,feature_stats=stats))
        options=dict(feature_stats=stats,module_seed=module_seed)
    elif arm=='short_local':cfg['partner_lane']='opposite'
    cfg=json.loads(json.dumps(cfg,default=lambda v:v.tolist()))
    out=work/'out'
    out.mkdir()
    save(out/'config.json',cfg)
    m.configure(actual,threads=1 if smoke else 8)
    model,opt=m.create_model(device,mode,**options)
    init=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    sample_rng=np.random.default_rng(actual+700000)
    states={2*i:np.flatnonzero(raw.binary_label.eq(i).to_numpy()) for i in (0,1)}
    def loader(g):return m.DataLoader(g,batch_size=256,shuffle=False)
    validation=loader(select)
    best={'f1':-1.0}
    draws=[]
    elapsed=[]
    epochs=1 if smoke else int(task['epochs'])
    samples=64 if smoke else int(task['draws_per_epoch'])
    print('ready',cfg['mode'],len(raw),len(select),round(time.time()-start,2),flush=True)
    first=1
    if not smoke and (dest/'verified.json').exists():
        from recover import load_state
        meta=read(dest/'verified.json')
        check(meta['slot']==int(task['slot']),'recovery slot')
        for name,h in meta['source'].items():
            shutil.copyfile(dest/'recovery'/name,out/name)
            pin(out/name,h)
        last,prior=load_state(out,cfg,model,opt,sample_rng,m,device)
        best=last['best']
        first=last['epoch']+1
        check(meta['epoch']==last['epoch'] and meta['best']==best,'resume')
        model.load_state_dict(prior['model_state'])
        z,l=m.predict_binary(model,validation,device)
        old=np.load(out/'selection.npy')
        h=best['threshold']
        check(np.array_equal(l,x.label.to_numpy()[idx]) and np.max(np.abs(z-old))<=1e-5
              and np.array_equal(z>=h,old>=h),'resume validation')
        model.load_state_dict(last['model_state'])
        m.restore_rng_state(last['rng_state'])
        print('RESUMING',first,'validation error',float(np.max(np.abs(z-old))),flush=True)
    for epoch in range(first,epochs+1):
        stamp=time.time()
        ix=m.sample_epoch_indices(states,samples,mode,sample_rng,pair_values=raw.pair_id.to_numpy())
        check(len(ix)==samples and int(raw.binary_label.to_numpy()[ix].sum())==samples//2,'sampling')
        draws.append(hashlib.sha256(ix.tobytes()).hexdigest())
        losses=m.train_epoch(model,loader([examples[i] for i in ix]),opt,mode,device)
        p,y=m.predict_binary(model,validation,device)
        check(np.isfinite(p).all() and np.array_equal(y,x.label.to_numpy()[idx]) and np.isfinite(losses['loss']),'fit')
        threshold,f1=m.choose_threshold(y,p)
        if f1>best['f1']+1e-6:
            best=dict(f1=float(f1),threshold=float(threshold),epoch=epoch)
            m.atomic_save(dict(model_state=model.state_dict(),best=best,config=cfg),out/'best.pth')
            np.save(out/'selection.npy',p)
        elapsed.append(time.time()-stamp)
        m.append_history(out/'history.csv',dict(epoch=epoch,loss=losses['loss'],selection_f1=f1,
            selection_threshold=threshold,best_epoch=best['epoch'],elapsed_sec=elapsed[-1],draws=draws[-1]))
        if epoch%25==0 or epoch==epochs:
            m.atomic_save(dict(model_state=model.state_dict(),optimizer_state=opt.state_dict(),epoch=epoch,best=best,config=cfg,
              rng_state=m.rng_state(),sample_rng_state=sample_rng.bit_generator.state),out/'last.pth')
            if not smoke:
                # Never overwrite shared files. A snapshot is valid only with a manifest.
                folder=dest/'snapshots'/f'epoch_{epoch:04d}'
                folder.mkdir()
                digest={}
                for f in out.iterdir():
                    shutil.copyfile(f,folder/f.name)
                    digest[f.name]=pin(folder/f.name,sha(f))
                with (folder/'verified.json').open('x') as stream:json.dump(digest,stream)
        if epoch in [first,first+2] or epoch%25==0:
            metrics=dict(epoch=epoch,loss=losses['loss'],best=best,elapsed=time.time()-start,
                         epoch_seconds=float(np.median(elapsed[-10:])),rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                         gpu_gib=0 if smoke else torch.cuda.max_memory_reserved()/2**30)
            print(json.dumps(metrics),flush=True)
            if not smoke:
                with (dest/'updates'/f'{epoch:04d}.json').open('x') as stream:json.dump(metrics,stream)
    saved=torch.load(out/'best.pth',map_location=device,weights_only=True)
    model.load_state_dict(saved['model_state'])
    replay,_=m.predict_binary(model,validation,device)
    prior=np.load(out/'selection.npy')
    err=float(np.max(np.abs(replay-prior)))
    check(err<=1e-5 and np.array_equal(replay>=best['threshold'],prior>=best['threshold']),'selected replay')
    scores=x[ID].copy()
    for name in (['probability','window_probability'] if arm=='long_picture_no_gap' else ['probability']):
        if name=='window_probability':attach(task,graphs,x,window)
        p,y=m.predict_binary(model,loader(graphs),device)
        check(np.array_equal(y,x.label) and np.isfinite(p).all(),name)
        if name=='probability':check(np.max(np.abs(p[idx]-prior))<=1e-5,'all-row replay')
        scores[name]=p
    frame(out/'scores.parquet',scores)
    check(len(pd.read_csv(out/'history.csv'))==epochs,'history')
    receipt=dict(first_epoch=first,task=task,device=str(device) if smoke else torch.cuda.get_device_name(0),seconds=time.time()-start,
                 selection_replay=err,rows=len(x),epochs=epochs,initial=init,best=best,source=sha(Path(__file__)),
                 hashes={p.name:sha(p) for p in out.iterdir()})
    save(out/'receipt.json',receipt)
    if not smoke:
        tmp=dest/'result'
        shutil.copytree(out,tmp,copy_function=shutil.copyfile)
        for name,h in receipt['hashes'].items():pin(tmp/name,h)
        print('Result hashes verified',flush=True)
    print('PASS',task['slot'],best,err,flush=True)
if __name__=='__main__':
    task=tasks[int(sys.argv[1])]
    smoke=sys.argv[2]=='smoke'
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='s7-slot-') as d:run(task,Path(d),Path(sys.argv[2]),smoke)
