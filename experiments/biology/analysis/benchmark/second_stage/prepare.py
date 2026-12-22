"""Materialize the full development roster, archived feature definitions and deterministic controls."""
from common import *
import ast,types,subprocess
sys.path.insert(0,str(PNAS/'src'))
from adarpro.features.genomic_context import pair_intrinsic_features
inputs_used={}
sources=[]
def pin(p):
    inputs_used[str(p)]=sha256(p)
    return p
def load(p,cols,producer,pop):
    x=pd.read_parquet(pin(p),columns=cols)
    sources.append(dict(path=str(p),rows=len(x),fields=','.join(cols),source=producer,population=pop))
    return x

def functions(path,names,constants=(),**kwargs):
    # Only the named, label-free definitions. Never import an archived job's entry point.
    tree=ast.parse(pin(path).read_text())
    tree.body=[n for n in tree.body if
               (isinstance(n,ast.FunctionDef) and n.name in names) or
               (isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None) in constants)]
    check(len(tree.body)==len(names)+len(constants),path)
    env=dict(np=np,pd=pd,Path=Path,**kwargs)
    exec(compile(tree,str(path),'exec'),env)
    return types.SimpleNamespace(**{k:env[k] for k in (*names,*constants)})

def definitions():
    tracks=read(pin(S16/'results/LOCKED_TEST_ARMS.json'))['tracks']
    full,window=tracks['full']['K'],tracks['window']['K']
    motifs=[x for x in full if x.startswith('mp_')]
    check(len(full)==len(set(full))==34 and len(window)==24 and set(window)<set(full) and GAP not in window and len(motifs)==6,'tracks')
    fam={}
    for r in pd.read_csv(pin(S15/'results/S3_families.csv')).itertuples():
        keep=[c for c in full if c in r.variables.split(';')]
        if keep: fam[r.family]=keep
    fam['motif']=motifs
    check(sorted(sum(fam.values(),[]))==sorted(full) and fam['I1_genomic_gap']==[GAP],'family partition')
    cfg=dict(full=full,window=window,families=fam,categorical=['vis_nn_3p','vis_nn_5p']+motifs)
    save(OUT/'features.json',cfg)
    return [c for c in full if c not in motifs],motifs

def competition(pairs):
    s=functions(S14/'scripts/02b_same_orient.py',['load_alu','best_repeat','interval_distance','nearest'],
                ['RMSK_COLUMNS','RMSK_USECOLS'])
    c=functions(S16/'scripts/e5_precompute.py',['pair_competition'],S02B=s)
    path=pin(SHORT.parent/'data/references/rmsk_hg38.txt.gz')
    check(inputs_used[str(path)]=='db60e6aa7ac175f8f5465cd01b48b550e67e1fb0fd828608d8343481867bb276','hg38')
    alu=s.load_alu(path)
    sources.append(dict(path=str(path),rows=len(alu),fields=','.join(s.RMSK_COLUMNS),source='external hg38 RepeatMasker',population='SINE/Alu records after filtering'))
    bychr=dict(iter(alu.groupby('chromosome',observed=True)))
    out=[]
    for p in pairs.itertuples():
        q=c.pair_competition(bychr[p.chr1],p.start1,p.end1,p.start2,p.end2)
        check({q['strand1'],q['strand2']}=={'+','-'} and p.chr1==p.chr2,p.pair_id)
        out.append(dict(pair_id=p.pair_id,**{k:q[k] for k in ARM}))
    return pd.DataFrame(out)

def project(d):
    pos=d.genomic_position_0based
    a=(pos>=d.start1)&(pos<d.end1)
    b=(pos>=d.start2)&(pos<d.end2)
    check((a^b).all(),'arm')
    first=d.local_position<np.where(d.strand=='+',d.end1-d.start1+1,d.end2-d.start2+1)
    check(same(first,a==(d.strand=='+')),'arm from parent position')
    u,v=np.log1p(d.arm1_same),np.log1p(d.arm2_same)
    return pd.DataFrame(dict(zip(COMP,[np.where(a,u,v),np.where(a,v,u),np.minimum(u,v),np.maximum(u,v),d.between_n])))

def prepare():
    raw,motifs=definitions()
    coord=['chr1','start1','end1','chr2','start2','end2','strand','genomic_position_0based']
    seq=['sequence','structure','local_position']
    arch=S14/'results'
    x=load(MASTER,ID+coord+seq+['source_split'],'PNAS site master','train and valid, all endpoints')
    cr.check_development(x)
    cr.check_pair_folds(x)
    check(len(x)==79135 and x.pair_id.nunique()==705 and set(x.context)==set(CONTEXTS),'master')
    for t,g in x.groupby('context'):
        check((len(g),g.pair_id.nunique())==SIZE[t],t)
    b=align(load(arch/'s14_master.parquet',ID+coord+seq+['parent_local_position','structure_refolded'],
                 's14/01_build_master.py','development crops, all endpoints'),x.example_id)
    for key in ID[:-1]+coord:
        check(same(x[key],b[key]),key)
    check(same(x.local_position,b.parent_local_position) and same(b.structure,b.structure_refolded),'crop positions')
    changed=x.development_fold!=b.development_fold
    check(changed.sum()==13 and set(x[changed].context)=={'Combined'} and set(x[changed].pair_id)=={610},'historical folds')
    x.loc[changed,ID].assign(archive_fold=b.development_fold[changed]).to_csv(OUT/'fold_overrides.csv',index=False)
    for frame in [x,b]:
        check(all(len(s)==len(st) and s[p]=='A' for s,st,p in zip(*[frame[k] for k in seq])),'target')
    uid=x.pair_id.astype(str)+':'+x.local_position.astype(str)
    check(same(uid,x.pair_local_key),'crop keys')
    crops=b[['pair_local_key']+seq].drop_duplicates().set_index('pair_local_key',verify_integrity=True)
    check(len(crops)==46133,'unique sites')
    f=functions(S15/'scripts/p1m_motif_features.py',['motif','pair_map','opposite'],['WC','GU'])
    mp=pd.DataFrame([f.motif(*r) for r in crops.itertuples(index=False,name=None)],index=crops.index)
    old=load(S15/'results/P1_motif_features.parquet',['crop_uid']+motifs,'s15/p1m_motif_features.py','unique four-tissue crops').set_index('crop_uid',verify_integrity=True)
    check(len(old)==39190 and same(mp.loc[old.index,motifs],old[motifs]),'motif parity')
    new=(x.context.eq('Combined')&~uid.isin(old.index)).sum()
    check(new==6943 and uid[x.context!='Combined'].isin(old.index).all(),'motif coverage')
    extra='inv_nearest_same_orient_distance'
    fields=align(load(arch/'s14_features_full.parquet',['example_id']+raw+[extra],'s14/02d_assemble.py','development, all endpoints'),x.example_id)
    oldx=load(S15/'results/S1_addin_table.parquet',['example_id','crop_uid']+raw,'s15/01_assemble.py','individual development tissues')
    four=x.context!='Combined'
    oldx=align(oldx,x.example_id[four])
    check(same(oldx.crop_uid,uid[four]),'four tissue site order')
    for k in raw:
        check(same(fields.loc[four,k],oldx[k]),k,'archive parity')
    pairs=x[['pair_id','sequence','structure']+coord[:-1]].drop_duplicates()
    check(len(pairs)==705,'unique pair inputs')
    intrinsic=pd.DataFrame([dict(pair_id=r.pair_id,**pair_intrinsic_features(pd.Series(r._asdict()))) for r in pairs.itertuples(index=False)])
    z=x[['pair_id']].merge(intrinsic,on='pair_id',validate='many_to_one',how='left')
    gap_error=error(z.geometry__genomic_gap_log1p,fields[GAP])
    error(z[DUP[-2:]],fields[CONSTANT[-2:]])
    print('Roster, 28 fields, positions, 39190 archived motifs and spacing verified',flush=True)
    pair_comp=competition(pairs)
    d=pd.concat([x.drop(columns=['sequence','structure']),fields[raw],z[DUP],mp.loc[uid,motifs].reset_index(drop=True)],axis=1)
    d=d.merge(pair_comp,on='pair_id',how='left',validate='many_to_one')
    check(same(d.example_id,x.example_id),'row order')
    comp=project(d)
    comp_delta=error(comp.comp_target_same,fields[extra])
    oldc=align(load(S15/'results/S5c_competition_features.parquet',['example_id']+COMP,'s15/05c_competition.py','individual development tissues'),x.example_id[four])
    c_delta=error(comp.loc[four,COMP],oldc[COMP])
    check(same(comp.loc[four,'comp_between_n'],oldc.comp_between_n),'between count')
    d=pd.concat([d,comp],axis=1)
    check(not d.isna().any().any() and np.isfinite(d.select_dtypes('number')).all().all(),'missingness')
    check(d.groupby('pair_id')[DUP+CONSTANT+[GAP]+ARM].nunique().max().max()==1,'duplex constancy')
    save(OUT/'parity.json',dict(rows=len(d),unique_sites=len(crops),old_motifs=len(old),new_combined=new,matched_four_tissue_rows=len(oldc),
         gap_error=gap_error,comp_error=c_delta,target_distance_error=comp_delta,changed_historical_folds=changed.sum(),duplexes=len(pairs)))
    print(read(OUT/'parity.json'),flush=True)
    return d,raw+motifs

def permute(d,features):
    rng=np.random.default_rng(20261119)
    records=[]
    mapping=[]
    for (ctx,k),g in d.groupby(['context','development_fold'],sort=True):
        for unit,cols in [('pair_id',CONSTANT+DUP+ARM),('example_id',[c for c in features if c not in CONSTANT+[GAP]])]:
            src=g.sort_values(unit).drop_duplicates(unit).set_index(unit)
            idx=src.index.to_numpy()
            perm=rng.permutation(len(src))
            donors=idx[perm]
            check(same(np.sort(donors),idx),'permutation')
            shuffled=src[cols].iloc[perm].set_axis(idx)
            # Restore original order to check the complete joint multiset at the permutation unit.
            check(shuffled.iloc[np.argsort(perm)].reset_index(drop=True).equals(src[cols].reset_index(drop=True)),'joint parity')
            names=['sh_'+c for c in cols]
            d.loc[g.index,names]=shuffled.loc[g[unit]].to_numpy()
            check(same(d.loc[g.index,names],shuffled.loc[g[unit]]),'assignment')
            records.append(dict(context=ctx,fold=k,unit=unit,n=len(src),changed=np.mean(idx!=donors),
                sha256=hashlib.sha256(json.dumps(donors.tolist()).encode()).hexdigest(),exact_joint_marginals=True))
            mapping.extend((ctx,k,unit,str(i),str(j)) for i,j in zip(idx,donors))
    d[['sh_'+c for c in COMP]]=project(d.assign(**{c:d['sh_'+c] for c in ARM})).to_numpy()
    check(not d.isna().any().any(),'shuffles')
    pd.DataFrame(records).to_csv(OUT/'permutations.csv',index=False)
    pd.DataFrame(mapping,columns=['context','fold','unit','recipient','donor']).to_parquet(OUT/'donors.parquet',index=False)
    return d

if __name__=='__main__':
    d,features=prepare()
    d=permute(d,features)
    keys=['context','development_fold']
    d.groupby(keys).agg(rows=('example_id','size'),duplexes=('pair_id','nunique'),positives=('label','sum')).to_csv(OUT/'coverage.csv')
    d.isna().groupby([d[c] for c in keys]).sum().to_csv(OUT/'missing.csv')
    for t,g in d.groupby('context'):
        (OUT/t).mkdir(exist_ok=True)
        g.to_parquet(OUT/t/'features.parquet',index=False)
    ids=np.array(sorted(d.pair_id.unique()))
    rng=np.random.default_rng(20264821)
    weights=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=NS)
    check(same(weights.sum(1),np.full(NS,705)),'bootstrap')
    np.savez_compressed(OUT/'draws.npz',ids=ids,weights=weights.astype('int32'))
    save(OUT/'inputs.json',inputs_used)
    pd.DataFrame(sources).to_csv(OUT/'sources.csv',index=False)
    print('Feature checks complete',flush=True)
