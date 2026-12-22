"""Fixed development paths only. Verify every stage, input, seed score and checkpoint."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
import sklearn
import evaluation as e

HERE = e.HERE
R = HERE.parent
ROOT = R.parents[1]
WHOLE = R/'training_batch'
MATCHED = R/'final_matched_windows'
S7 = R/'checks/s7_freeze.json'
PIN = '3e5d8b5067afcda1bfb37ff0b89701833aeba85510ee99348ece1ea0d36e4169'
KEYS = e.ID+['development_fold','source_split']
require = e.require

def digest(f):
    h = hashlib.sha256()
    with f.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):
            h.update(block)
    return h.hexdigest()

def read(f):
    return json.loads(f.read_text())

def pinned(path,expected):
    require(digest(path)==expected,str(path))
    return path

def dump(f,v):
    f.write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')

def stages(t,spec,registry):
    frames,models,calls = {},{},{}
    for folder,names in [(WHOLE/'models/final'/t,['human','transfer'] if t=='Artery' else ['human']),
                         (MATCHED/'models'/t,list('ABC'))]:
        proof = read(folder/'complete.json')
        for name,h in proof['hashes'].items():
            require(name in {k+suffix for k in names for suffix in ('.json','_inputs.parquet','_scores.parquet')}|{'inputs.parquet'},'unexpected export')
            pinned(folder/name,h)
        for name in names:
            whole = name in ['human','transfer']
            source = 'inputs.parquet' if whole else name+'_inputs.parquet'
            require({source,name+'.json',name+'_scores.parquet'}<=set(proof['hashes']),'missing export')
            x = pd.read_parquet(folder/source)
            if frames:
                x = e.align(frames['human'],x,KEYS)
            require(set(x.source_split)=={'train','valid'} and x.context.eq(t).all(),'allowed roles')
            for role in ['train','valid']:
                require(x.source_split.eq(role).sum()==spec['endpoints'][t][role],'split sizes')
            require(x.groupby('pair_id').source_split.nunique().max()==1,'split overlap')
            d = read(folder/(name+'.json'))
            schema = {'human':'human','transfer':'proposed_artery_transfer'}.get(name,'proposed_shared_no_gap')
            require(d['raw']==spec['columns'][schema] and d['threshold'] in e.GRID,'model schema')
            if whole:
                require(d['design'] in (PIN,'b98a63ca0694d95e98fff90d13783b665197bb909a4c2e8b6db278011d395a78') and d['tissue']==t,'wrong model')
            y = e.align(x,pd.read_parquet(folder/(name+'_scores.parquet')),KEYS)
            require(y.threshold.eq(d['threshold']).all(),'saved threshold')
            e.validate(y,t)
            p = e.predict(d,x)
            np.testing.assert_allclose(y.probability,p,atol=1e-12,rtol=0)
            require(np.array_equal(y.prediction,p>=d['threshold']),'replay calls')
            v = x.source_split.eq('valid')
            f = e.f1_score(x.label[v],y.prediction[v])
            require(abs(f-d['selection_f1'])<1e-12,'selection F1')
            frames[name],models[name],calls[name] = x,d,y.loc[v].reset_index(drop=True)
            registry[name] = dict(file=str((folder/(name+'.json')).relative_to(ROOT)),
                                  sha256=proof['hashes'][name+'.json'],threshold=d['threshold'],
                                  export_receipt=digest(folder/'complete.json'))
    def weights(n):
        return {k:v for k,v in models[n].items() if k not in ['threshold','selection_f1']}
    require(weights('A')==weights('B'),'A/B parameters')
    for n in 'BC':
        cols = models['A']['raw'][3:]
        require(frames['A'][cols].equals(frames[n][cols]),'window annotations')
    return frames,models,calls,proof['slots']

def readers(t,spec,frames,models,slots,registry,accounts):
    base = frames['human']
    arrays = {}
    info = read(MATCHED/'models'/f'{t}_replay.json')
    replay = e.align(base,pd.read_parquet(pinned(MATCHED/'models'/f'{t}_base.parquet',info['sha256'])),KEYS)
    require(len(info['checks'])==10 and all(z['max_abs']<=1e-5 and z['changes']==0 for z in info['checks']),'replay')
    for key in spec['endpoints'][t]['reusable_final']:
        require(key.startswith('upstream/models/final_v2/') and key.endswith('/best.pth'),'whole model path')
        pinned(ROOT/key,spec['sha256'][key])
        registry[key] = spec['sha256'][key]
    for c in ('graph','cnn'):
        for suffix,arms in [('',('human','A')),('_window',('B',))]:
            seed_values = np.stack([replay[f'{c}{suffix}_{s}'] for s in spec['graph_local_seeds']])
            z = e.combine(seed_values)
            for n in arms:
                arrays[n,c+'_logit'] = seed_values
                np.testing.assert_allclose(frames[n][c+'_logit'],z,atol=1e-12,rtol=0)
    reuse = read(MATCHED/'logs/preflight.json')['reused']
    slots = {**slots,'final_picture':models['human']['picture_slots']}
    assignment = {'short_graph':{'C':'graph_logit'}, 'short_local':{'C':'cnn_logit'},
                  'final_picture':{'human':'real_picture'},'long_picture_no_gap':{'A':'real_picture','B':'real_picture'},
                  'short_picture_no_gap':{'C':'real_picture'}}
    require(set(slots)==set(assignment),'arm inventory')
    for arm,ids in slots.items():
        parent = WHOLE if arm=='final_picture' else MATCHED
        seeds = spec['picture_seeds' if 'picture' in arm else 'graph_local_seeds']
        require(len(ids)==len(set(ids))==len(seeds)==5,'seed count')
        scores = []
        for slot,seed in zip(ids,seeds):
            require(str(int(slot))==slot,'slot')
            if parent==MATCHED and slot in reuse:
                item = reuse[slot]
                require(arm=='short_graph' and t==item['context'] and seed==item['seed'],'reuse')
                checkpoint = item['checkpoint']
                require(checkpoint.startswith('adarpro/short_context/oof_snap/reg2/') and checkpoint.endswith('/best.pth'),'reuse path')
                sha = item['sha256']
                path = pinned(MATCHED/'models'/item['scores'],item['score_hash'])
            else:
                folder = parent/'jobs'/slot/'result'
                receipt = read(pinned(folder/'receipt.json',accounts[parent].loc[int(slot),'receipt']))
                task = receipt['task']
                require((task['tissue'],task['arm'],int(task['seed']),task['outer'],task['slot'])==
                        (t,arm,seed,'published',slot),'slot identity')
                require(receipt['selection_replay']<=1e-5 and receipt['epochs']==int(task['epochs']),'fit completion')
                checkpoint = str((folder/'best.pth').relative_to(ROOT))
                sha = receipt['hashes']['best.pth']
                path = pinned(folder/'scores.parquet',receipt['hashes']['scores.parquet'])
                config = pinned(folder/'config.json',receipt['hashes']['config.json'])
                registry[str(config.relative_to(ROOT))] = receipt['hashes']['config.json']
            pinned(ROOT/checkpoint,sha)
            registry[checkpoint] = sha
            scores.append(e.align(base,pd.read_parquet(path),KEYS))
        for n,c in assignment[arm].items():
            arrays[n,c] = np.stack([z['window_probability' if n=='B' else 'probability'] for z in scores])
            p = e.combine(arrays[n,c])
            np.testing.assert_allclose(frames[n][c],p,atol=1e-12,rtol=0)

    return arrays

def check_assembly(t,inventory,frames,arrays,calls):
    import assemble
    mask = frames['human'].source_split.eq('valid').to_numpy()
    v = frames['human'].loc[mask].reset_index(drop=True)
    streams = []
    for picture in (False,True):
        outputs = {key:p[:,mask] for key,p in arrays.items() if (key[1]=='real_picture')==picture}
        streams.append(assemble.seed_frame(v,outputs))
    features = {n:x.loc[mask].drop(columns=['label',*e.READERS]).reset_index(drop=True) for n,x in frames.items() if n in ('human','A')}
    predicted = assemble.predict(inventory,t,features,streams[0],streams[1].iloc[::-1])
    observed = assemble.labeled(inventory,predicted,v[e.ID],{'AdarEdit':calls['equal3'].iloc[::-1]})
    for name,y in observed.items():
        np.testing.assert_allclose(y.probability,calls[name].probability,atol=1e-12,rtol=0)
        require(np.array_equal(y.prediction,calls[name].prediction),'assembled calls')
    return observed

def development(out):
    root = WHOLE/'models/length'
    expected = read(root/'complete.json')
    summary = pd.read_csv(pinned(root/'metrics.csv',expected['metrics.csv'])).set_index(['context','arm'])
    by_arm = {n:[] for n in 'ABC'}
    for t in e.HUMAN:
        ref = None
        for n in by_arm:
            f = root/t/n
            proof = read(f/'result.json')
            x = pd.read_parquet(pinned(f/'oof.parquet',proof['hashes']['oof.parquet']))
            if ref is None:
                ref = x
            x = e.align(ref,x,KEYS)
            require(set(x.source_split)=={'train','valid'} and x.context.eq(t).all(),'development only')
            require(np.array_equal(x.prediction,x.probability>=x.threshold),'fold thresholds')
            row = summary.loc[t,n]
            np.testing.assert_allclose(e.standard(x.label,x.probability,x.prediction),row[e.METRICS],atol=1e-12,rtol=0)
            require(row.errors==x.prediction.ne(x.label).sum() and len(x)==row.n,'counts')
            by_arm[n].append(x)
    rows = []
    for n,tables in by_arm.items():
        x = pd.concat(tables,ignore_index=True)
        require(len(x)==79135 and x.example_id.is_unique and x.pair_id.nunique()==705,'development roster')
        means = summary.xs(n,level='arm')[e.METRICS].mean()
        pooled = e.standard(x.label,x.probability,x.prediction)
        for kind,v in [('endpoint_mean',means),('pooled_for_context_only',pooled)]:
            rows.append(dict(arm=n,aggregation=kind,observations=len(x),total_errors=int(x.prediction.ne(x.label).sum()),
                             **dict(zip(e.METRICS,v))))
    report = pd.DataFrame(rows)
    report.to_csv(out/'development_check.csv',index=False)
    print(report.to_string(index=False),flush=True)

def prepare(out):
    spec = read(pinned(S7,PIN))
    state = read(MATCHED/'status.json')
    require(state['counts']=={'VERIFIED':92} and state['reused_short_graphs']==8 and not state['active'],'jobs')
    accounts = {p:pd.read_csv(p/'logs/accounting.csv').set_index('slot',verify_integrity=True) for p in [WHOLE,MATCHED]}
    require(len(accounts[MATCHED])==92 and accounts[MATCHED].state.eq('VERIFIED').all(),'job receipts')
    inventory = dict(s7=PIN,checkpoints_and_configs={},stages={},scope='development model inventory')
    summaries,groups = [],{}
    train,valid = set(),set()
    for t in e.HUMAN:
        reg = inventory['stages'][t] = {}
        frames,models,calls,slots = stages(t,spec,reg)
        arrays = readers(t,spec,frames,models,slots,inventory['checkpoints_and_configs'],accounts)
        x = frames['human']
        v = x.loc[x.source_split.eq('valid')].reset_index(drop=True)
        train.update(x.pair_id[x.source_split.eq('train')])
        valid.update(v.pair_id)
        p = e.equal3(v)
        h = float(e.GRID[np.argmax([e.f1_score(v.label,p>=q) for q in e.GRID])])
        reg['equal3'] = {'threshold':h,'inputs':e.READERS}
        calls['equal3'] = e.scored(v,p,h)
        for n,y in calls.items():
            summaries.append(dict(context=t,model=n,validation_n=len(y),threshold=y.threshold.iat[0],
                                  **dict(zip(e.METRICS,e.standard(y.label,y.probability,y.prediction)))))
        # Copy the control for a deliberately identical comparator in this dry run only.
        calls.pop('transfer',None)
        calls['AdarEdit'] = calls['equal3'].copy()
        groups[t] = check_assembly(t,inventory,frames,arrays,calls)
        print(t,'reproduced all stages and five-seed reader inputs',flush=True)
    require(not train & valid and len(train|valid)==705,'cross-tissue roles')
    require(sum(k.endswith('/best.pth') for k in inventory['checkpoints_and_configs'])==175,'175 checkpoints')
    dump(out/'candidate.json',inventory)
    pd.DataFrame(summaries).to_csv(out/'validation_only.csv',index=False)
    summary,paired,tables = e.analyse(groups,dry=True)
    for t in [*e.HUMAN,'mean']:
        np.testing.assert_array_equal(tables[t,'AdarEdit'],tables[t,'equal3'])
    print('Validation-only resampling passed. Synthetic reference excluded from saved comparisons.')
    paired[paired.reference.isin(['A','B'])].to_csv(out/'validation_windows_only.csv',index=False)
    print(summary.query("context=='mean' and model in ['A','B','C']")[['model',*e.METRICS]].to_string(index=False))
    development(out)

if __name__=='__main__':
    require(len(sys.argv)==2 and sys.argv[1].isidentifier(),'local output directory name')
    dest = HERE/sys.argv[1]
    dest.mkdir()
    prepare(dest)
    hashes = {f.name:digest(f) for f in [*HERE.glob('*.py'),e.C_SOURCE,*dest.iterdir()]}
    dump(dest/'receipt.json',dict(hashes=hashes,python=sys.version,numpy=np.__version__,pandas=pd.__version__,
                                  sklearn=sklearn.__version__,scope='dry run only'))
    print('PASS',dest.name)
