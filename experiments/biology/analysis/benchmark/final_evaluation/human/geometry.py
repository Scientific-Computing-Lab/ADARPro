from base import *
from multiprocessing import Pool
import RNA
sys.path.insert(0,str(B/'scripts'))
from windows import crop
import window_fields
def parent_fold(s):
    return RNA.fold_compound(s).mfe()[0]
def resolve(arg):
    pair,seq,ss,g=arg
    missing=g.parent_local_position.isna()
    pos=set(g.parent_local_position.dropna().astype(int))
    for r in g[missing].itertuples():
        a=r.sequence.rfind('N'*10,0,r.local_position)+10 if 'N'*10 in r.sequence[:r.local_position] else 0
        b=r.sequence.find('N'*10,r.local_position)
        part=r.sequence[a:None if b<0 else b]
        i=seq.find(part)
        while i>=0:
            pos.add(i+r.local_position-a)
            i=seq.find(part,i+1)
    rows=crop.crop_one_pair(pair,seq,ss,sorted(pos))
    mapping={}
    for z in rows:
        if not z['kept']:continue
        key=tuple(z[k] for k in ['crop_sequence','structure_refolded','structure_carried','crop_local_position'])
        mapping.setdefault(key,[]).append(z)
    ans=[]
    for r in g.itertuples():
        key=(r.sequence,r.structure,r.structure_carried,r.local_position)
        hit=mapping.get(key,[])
        check(len(hit)==1,('window mismatch',pair,r.context,r.row_index,len(hit)))
        z=hit[0]
        if pd.notna(r.parent_local_position):
            check(z['local_position']==r.parent_local_position,'parent offset')
        ans.append(dict(context=r.context,row_index=r.row_index,pair_id=pair,parent_local_position=z['local_position'],
                        sequence=r.sequence,structure=r.structure,local_position=r.local_position,
                        a0=z['a0'],a1=z['a1'],inv_refold_recovery=z['refold_recovery']))
    return ans
def main():
    proof=read(D/'projection.json')
    p=pd.read_parquet(pin(D/'parents.parquet',proof['parent_table']))
    x=pd.read_parquet(pin(D/'isolated.parquet',proof['windows']))
    source=read(B/'inputs/rna.json')
    check(source['vienna']==RNA.__version__ and sha(Path(crop.__file__))==source['crop_code'] and
          sha(Path(crop.cc.__file__))==source['core'],'cropper')
    with Pool(10) as pool:
        folds=pool.map(parent_fold,p.sequence)
        print('Known parents reproduced',sum(p.structure==folds),'of',p.structure.notna().sum(),flush=True)
        check(((p.structure==folds)|p.structure.isna()).all(),'Vienna convention')
        p['structure']=folds
        groups=dict(tuple(x.groupby('pair_id')))
        ans=pool.map(resolve,[(r.pair_id,r.sequence,r.structure,groups[r.pair_id]) for r in p.itertuples()])
        y=pd.DataFrame([item for a in ans for item in a])
        y['pair_local_key']=y.pair_id.astype(str)+':'+y.parent_local_position.astype(str)
        y['example_id']=y.context+':canonical:'+y.row_index.astype(str)
        check(y.example_id.is_unique and not y.duplicated(['context','pair_local_key']).any(),'duplicates')
        check(len(y)==19797 and not y.isna().any().any(),'complete')
        sites=y.drop(columns=['context','row_index','example_id']).drop_duplicates().sort_values(['pair_id','parent_local_position']).reset_index(drop=True)
        check(sites.pair_local_key.is_unique,'site match')
        sites['site_index']=np.arange(len(sites))
        roster=y[['context','row_index','example_id','pair_id','pair_local_key']].merge(sites[['pair_local_key','site_index']],validate='many_to_one')
        print('Verified observations',len(roster),'unique sites',len(sites),flush=True)
        proof={'whole':save('whole.parquet',p),'sites':save('sites.parquet',sites),'roster':save('roster.parquet',roster)}
        write(D/'geometry.json',proof)
        fields=pd.DataFrame(pool.map(window_fields.compute,sites[['sequence','structure','local_position']].itertuples(index=False,name=None),chunksize=24))
        check(not fields.isna().any().any() and fields.shape==(len(sites),24),'features')
        fields['site_index']=sites.site_index
        write(D/'local.json',dict(features=save('local.parquet',fields),sources=window_fields.sources))
        print('Verified 24 local annotations',len(fields))
if __name__=='__main__':main()
