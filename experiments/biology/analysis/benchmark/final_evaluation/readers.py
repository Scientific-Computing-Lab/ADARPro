"""CPU inference on supplied rows. Run sequence and image code in separate interpreters."""
import sys
import numpy as np
import pandas as pd
import torch
from prepare import ROOT,WHOLE,MATCHED,S7,PIN,read,pinned,require
import evaluation as e

CLONE = ROOT/'upstream'
PIC = ROOT/'adarpro/short_context/ideas/I8_fold_accessibility/C_picture_cnn'
CPU = torch.device('cpu')

def install(picture,spec):
    tree = PIC/'c_code' if picture else CLONE
    sys.path.insert(0,str(tree/'src'))
    from adarpro.models import multitask_oof as m
    code = tree/'src/adarpro/models/multitask_oof.py'
    require(code.resolve()==Path(m.__file__).resolve(),'separate picture and sequence processes')
    pinned(code,spec['sha256'][str(code.relative_to(ROOT))])
    return m,m.upstream_modules(PIC/'c_tree' if picture else CLONE)

def paths(inventory,spec,t):
    hashes = inventory['checkpoints_and_configs']
    def verify(f):
        return pinned(f,hashes[str(f.relative_to(ROOT))])
    result = {}
    for j,arm in enumerate(['graph','cnn']):
        result[arm] = [verify(CLONE/f'models/final_v2/seed{s}'/t/spec['graph_local_modes'][j]/'best.pth')
                       for s in spec['graph_local_seeds']]
    # Check the independent slot-to-seed mapping even for the eight prior runs.
    reused = read(MATCHED/'logs/preflight.json')['reused']
    for parent,task_file in [(MATCHED,MATCHED/'tasks.csv'),(WHOLE,WHOLE.parent/'checks/s7_batch_proposal.csv')]:
        tasks = pd.read_csv(task_file,dtype=str)
        tasks = tasks[tasks.tissue.eq(t)&tasks.outer.eq('published')]
        for arm,g in tasks.groupby('arm'):
            seeds = spec['picture_seeds' if 'picture' in arm else 'graph_local_seeds']
            files = []
            for s in seeds:
                slot = g.slot[g.seed.eq(str(s))].item()
                if parent==MATCHED and slot in reused:
                    item = reused[slot]
                    require(item['context']==t and item['seed']==s and arm=='short_graph','reuse mapping')
                    f = ROOT/item['checkpoint']
                else:
                    f = parent/'jobs'/slot/'result/best.pth'
                    cfg = read(verify(f.parent/'config.json'))
                    require((cfg['context'],cfg['seed'],cfg['task']['arm'])==(t,s,arm),'wrong seed')
                files.append(verify(f))
            result[arm] = files
    require(len(result)==7 and len({f for files in result.values() for f in files})==35,'reader count')
    return result

def data(x):
    # Inference never takes observed outcomes. Legacy graph builders require a dummy y.
    return x[['sequence','structure','local_position','example_id']].assign(label=0).reset_index(drop=True)

def sequence(x,files,j,m,baseline,spec):
    from adarpro.models.gap_stage import score_all_rows
    z = data(x)
    graphs = m.build_graphs(z,baseline) if j==0 else m.canonical_window_examples(z,partner_lane='opposite')
    ps = []
    for f in files:
        p,y = score_all_rows(f,spec['graph_local_modes'][j],graphs,256,CPU)
        require(len(p)==len(x) and not y.any(),'sequence count')
        ps.append(p)
    return np.stack(ps)

def pictures(x,bank,files,arm,m,baseline,spec):
    from adarpro.models import arch_spec as arch
    if 'puzzler_eterna' not in arch.PICTURE_INPUTS:
        arch.PICTURE_INPUTS += ('puzzler_eterna',)
    has_gap = arm=='final_picture'
    a = dict(spec['picture_spec'])
    if not has_gap:
        a['gap_route'] = 'none'
    mode = arch.ArchSpec.from_dict(a)
    mode.validate()
    idx = x.site_index.to_numpy()
    require(np.issubdtype(idx.dtype,np.integer) and idx.min()>=0 and idx.max()<len(bank),'image indices')
    require(bank.shape[1:]==(7,160,20) and bank.dtype==np.uint8,'image format')
    if has_gap:
        require(np.isfinite(x.gap_log1p).all() and (x.gap_log1p>=0).all(),'picture gap')
    graphs = m.build_graphs(data(x),baseline)
    for i,g in enumerate(graphs):
        g.picture = torch.from_numpy(np.array(bank[idx[i]],copy=True))[None]
        if has_gap:
            g.gap_context = torch.tensor([[x.gap_log1p.iloc[i]]],dtype=torch.float32)
    ps = []
    for f in files:
        saved = torch.load(f,map_location=CPU,weights_only=True)
        cfg = saved['config']
        expected_mode = spec['picture_mode'] if has_gap else arm
        require(cfg['arch_spec_sha256']==mode.sha256() and cfg['mode']==expected_mode
                and cfg['task']['arm']==arm,'picture architecture')
        require((cfg['feature_stats'] is not None)==has_gap,'gap transform')
        model,_ = m.create_model(CPU,mode,feature_stats=cfg['feature_stats'],module_seed=cfg['module_seed'])
        model.load_state_dict(saved['model_state'],strict=True)
        p,y = m.predict_binary(model,m.DataLoader(graphs,batch_size=256,shuffle=False),CPU)
        require(len(p)==len(x) and not y.any(),'picture count')
        ps.append(p)
    return np.stack(ps)

def score(t,whole,window,inventory,banks=None):
    """Return per-seed arrays keyed by input condition and reader. Use Artery for transfer."""
    spec = read(pinned(S7,PIN))
    require(inventory['s7']==PIN and t in e.HUMAN,'design')
    if window is not None:
        require(np.array_equal(whole.example_id,window.example_id),'input alignment')
    require(whole.example_id.is_unique,'example identifiers')
    files = paths(inventory,spec,t)
    m,baseline = install(banks is not None,spec)
    out = {}
    if banks is None:
        for j,arm in enumerate(['graph','cnn']):
            out['human',arm+'_logit'] = sequence(whole,files[arm],j,m,baseline,spec)
            if window is not None:
                out['A',arm+'_logit'] = out['human',arm+'_logit']
                out['B',arm+'_logit'] = sequence(window,files[arm],j,m,baseline,spec)
                key = 'short_graph' if j==0 else 'short_local'
                out['C',arm+'_logit'] = sequence(window,files[key],j,m,baseline,spec)
    else:
        plans = [('human',whole,0,'final_picture')]
        if window is not None:
            plans.extend([('A',whole,0,'long_picture_no_gap'),('B',window,1,'long_picture_no_gap'),
                          ('C',window,1,'short_picture_no_gap')])
        for n,frame,i,arm in plans:
            out[n,'real_picture'] = pictures(frame,banks[i],files[arm],arm,m,baseline,spec)
    return out
