"""Reconcile the original benchmark, archived crop geometry and image indices."""
from lib import *
def main():
    prior={a[2]:a[1] for a in (l.split(maxsplit=2) for l in (I/'reuse_check.stdout').read_text().splitlines() if l.startswith('SHA256 '))}
    manifest=read(J/'manifest.json')
    frozen(J/'manifest.json')
    bank=manifest['banks']['puzzler_eterna']
    pin(J/bank['path'],bank['sha256'])
    pin(J/'s1_sites.parquet',manifest['files_sha256']['s1_sites.parquet'])
    index=pd.read_parquet(J/'s1_sites.parquet')
    check(np.array_equal(index.site_index,np.arange(len(index))) and len(index)==bank['shape'][0],'index')
    index['pair_local_key']=index.pair_id.astype(str)+':'+index.parent_local_position.astype(str)
    index=index.set_index('pair_local_key',verify_integrity=True)
    master=A/'data/derived/site_master.parquet'
    splits=pd.read_parquet(master,columns=['pair_id','source_split','development_fold']).drop_duplicates().set_index('pair_id',verify_integrity=True)
    files=[('canonical',master,SC/'s3_out/site_master_cropped_foldfix.parquet'),
           ('individual',A/'data/derived/cross_tissue/development_raw_individual_tissue_sites.parquet',SC/'s2_out/development_raw_individual_tissue_sites_cropped.parquet'),
           ('combined',A/'data/derived/cross_tissue/development_raw_combined_sites.parquet',SC/'s3_out/development_raw_combined_sites_cropped_foldfix.parquet')]
    checks={'bank':bank,'files':{},'sources':{},'roles':{}}
    anchors=[]
    for kind,p,c in files:
        for f in [p,c]:
            key=str(f.relative_to(ROOT))
            checks['sources'][key]=pin(f,prior[key])
        x=pd.read_parquet(p)
        y=pd.read_parquet(c)
        keys=['context','pair_id','local_position','site_id'] if kind!='canonical' else ['example_id']
        y=y.rename(columns={'local_position':'window_pos','parent_local_position':'local_position'})
        y=y.set_index(keys,verify_integrity=True).loc[x.set_index(keys,verify_integrity=True).index].reset_index()
        check(len(x)==len(y) and y.kept.all(),kind)
        cols=['context','pair_id','pair_local_key','site_id','local_position','start1','end1','start2','end2','strand','editing_index']
        match(x,y,cols)
        roles=splits.loc[x.pair_id].reset_index()
        match(x,roles,['development_fold','pair_id'])
        match(y,roles,['source_split','pair_id'])
        if kind=='canonical':match(x,y,['label','source_split'])
        else:
            check(np.array_equal(x.binary_label.fillna(-1),y.binary_label.fillna(-1)),kind)
            check(np.array_equal(x.binary_label.fillna(-1),np.where(x.editing_index.lt(1),0,np.where(x.editing_index.ge(15),1,-1))),kind)
        check(y.structure.eq(y.structure_refolded).all() and y.structure.str.len().eq(y.sequence.str.len()).all(),'fold')
        check(y.target_arm_len.le(61).all() and y.a1.sub(y.a0).add(1).eq(y.target_arm_len).all(),'arm')
        for s,a,b,u,v,first,seq,t,off in zip(x.sequence,y.a0,y.a1,y.b0,y.b1,y.first_arm,y.sequence,x.local_position,y.window_pos):
            own=s[a:b+1]
            other=s[u:v+1] if u>=0 else ''
            prefix=other+'N'*10 if first=='partner' else ''
            suffix='N'*10+other if first=='target' and other else ''
            check(seq==prefix+own+suffix and t-a+len(prefix)==off and seq[off]=='A' and s[t]=='A', (kind,t,a,b,u,v,first,off))
        mapped=index.loc[x.pair_local_key].reset_index()
        match(mapped,x,['pair_id','site_id','pair_local_key'])
        check(np.array_equal(mapped.parent_local_position,x.local_position),'index position')
        print(kind,len(x),'corrected fold rows',int(y.development_fold.ne(x.development_fold).sum()),flush=True)
        y['parent_local_position']=y.local_position
        y['local_position']=y.window_pos
        y['site_index']=mapped.site_index
        y['development_fold']=x.development_fold
        y['gap_log1p']=np.log1p(x.start2-x.end1).astype(np.float32)
        check(np.isfinite(y.gap_log1p).all() and y.gap_log1p.ge(0).all(),'gap')
        anchor=y[['site_index','pair_local_key','pair_id','parent_local_position','sequence','structure','local_position','structure_carried','a0','a1','b0','b1']].copy()
        anchor['parent_sequence']=x.sequence
        anchor['parent_structure']=x.structure
        anchors.append(anchor)
        for t,group in y.groupby('context',sort=False):
            name='canonical' if kind=='canonical' else 'raw'
            cfg=spec['endpoints'][t]
            train=group.source_split.eq('train')
            if name=='canonical':
                check((int(train.sum()),int((~train).sum()))==(cfg['train'],cfg['valid']),t)
                check(group.groupby('development_fold').size().tolist()==cfg['fold_sizes'],t)
                check(group.label.eq(group.editing_index.ge(15).astype(int)).all(),'labels')
            else:
                active=group[train & group.binary_label.isin([0,1])]
                check((len(active),active.pair_id.nunique())==(cfg['raw_train'],cfg['raw_pairs']),t)
            out=IN/f'{t}_{name}.parquet'
            frame(out,group.reset_index(drop=True))
            checks['files'][out.name]=sha(out)
            checks['roles'][out.name]=dict(rows=len(group),train=int(train.sum()),pairs=group.pair_id.nunique())
    unique=pd.concat(anchors,ignore_index=True).drop_duplicates().sort_values('site_index').reset_index(drop=True)
    check(len(unique)==len(index) and unique.site_index.is_unique,('window coverage',len(unique)))
    frame(IN/'windows.parquet',unique)
    checks['files']['windows.parquet']=sha(IN/'windows.parquet')
    save(IN/'geometry.json',checks)
    print('ALL MATCH',len(unique),checks['roles'])
if __name__=='__main__': main()
