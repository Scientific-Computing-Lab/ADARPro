"""Label-free, keyed feature assembly for both human comparisons."""
from base import *
sys.path.insert(0,str(E))
import evaluation as ev
KEYS=ev.ID[:-1]
def load_inputs():
    g=read(D/'geometry.json')
    p,u,y=(pd.read_parquet(pin(D/(k+'.parquet'),g[k])) for k in ['whole','sites','roster'])
    fields=[]
    for name in ('local','genomic'):
        f=pd.read_parquet(pin(D/(name+'.parquet'),read(D/(name+'.json'))['features']))
        check(np.array_equal(u.site_index,f.site_index),'index')
        fields.append(f)
    check(read(D/'local.json')['sources']==read(B/'inputs/shared.json')['sources'],'local producers')
    z=fields[0].merge(fields[1],on='site_index',validate='one_to_one')
    np.testing.assert_array_equal(u.inv_refold_recovery,z.inv_refold_recovery)
    z=z.drop(columns=['inv_refold_recovery'])
    y=y.merge(u,on=['site_index','pair_id','pair_local_key'],validate='many_to_one',how='left')
    y=y.merge(z,on='site_index',validate='many_to_one',how='left')
    y=y.merge(p.rename(columns={'sequence':'parent_sequence','structure':'parent_structure'}),on='pair_id',how='left',validate='many_to_one')
    check(len(y)==19797 and y.site_index.nunique()==len(u) and y.example_id.is_unique and
          not y.isna().any().any() and np.isfinite(y.select_dtypes(include='number')).all().all(),'completeness')
    check(set(y.context)==set(T) and y.pair_id.nunique()==179 and len(u)==11285,'population')
    check(not {'label','prediction','editing_index','probability','yes_no'}&set(y),'unwanted fields')
    dev=pd.read_parquet(permitted(MASTER),columns=['pair_id','sequence','bed_row'])
    for key,old in [('pair_id','pair_id'),('parent_sequence','sequence'),('bed_row','bed_row')]:
        check(not set(y[key])&set(dev[old]),'overlap '+key)
    a=pd.read_parquet(permitted(BED)).set_index('bed_row').loc[y.bed_row]
    check(np.array_equal(a.sequence,y.parent_sequence),'coordinate sequence')
    np.testing.assert_allclose(np.log1p(a.start2-a.end1),y.gap,atol=1e-12,rtol=0)
    for seq,struct,pos in [('sequence','structure','local_position'),('parent_sequence','parent_structure','parent_local_position')]:
        check(all(len(s)==len(f) and s[i]=='A' for s,f,i in zip(y[seq],y[struct],y[pos])),'target base')
    return y
def endpoint(y,t):
    x=y[y.context.eq(t)].sort_values('row_index').reset_index(drop=True)
    check((len(x),x.pair_id.nunique())==T[t] and np.array_equal(x.row_index,np.arange(len(x))),'endpoint roster')
    check(np.array_equal(t+':canonical:'+x.row_index.astype(str),x.example_id),'canonical IDs')
    base=x[KEYS+['row_index','site_index']]
    whole=base.assign(sequence=x.parent_sequence,structure=x.parent_structure,local_position=x.parent_local_position,gap_log1p=x.gap)
    window=base.assign(sequence=x.sequence,structure=x.structure,local_position=x.local_position)
    features={}
    for name in ['human','A','B','C']:
        ref=inv['stages'][t][name]
        m=read(pin(ROOT/ref['file'],ref['sha256']))
        cols=[c for c in m['raw'] if c not in ev.READERS]
        check(len(cols)==(38 if name=='human' else 24),'annotation count')
        f=x[KEYS+cols]
        if name in ('human','A'):features[name]=f
        else:check(f.equals(features['A']),'spacing-free feature agreement')
        check(('gap' in f)==(name=='human'),'spacing')
    return whole,window,features
def check_images(y):
    receipt=read(D/'images.json')
    check(receipt['sites']==y.site_index.nunique(),'picture sites')
    for name in ['whole','window']:
        bank=np.load(pin(D/(name+'.npy'),receipt['hashes'][name]),mmap_mode='r')
        check(bank.shape==(receipt['sites'],7,160,20) and bank.dtype==np.uint8,'images')
        check(all((bank[:,c,80,10]&128).all() for c in [2,6]),'centering')
    return receipt
def anchor():
    a=pd.read_csv(permitted(MET),float_precision='round_trip')
    a=a[a.model=='published_baseline_reproduced'].set_index('context',verify_integrity=True)
    check(set(a.index)==set(T),'published baseline')
    for t,(n,k) in T.items():
        r=a.loc[t]
        check((r.n,r.pair_count)==(n,k) and r.tp+r.fp+r.tn+r.fn==n,'published support')
    return a
if __name__=='__main__':
    y=load_inputs()
    a=anchor()
    rows=[]
    for t in T:
        whole,window,f=endpoint(y,t)
        rows.append(dict(context=t,rows=len(whole),duplexes=whole.pair_id.nunique(),sites=whole.site_index.nunique(),
                         human_fields=len(f['human'].columns)-len(KEYS),matched_fields=len(f['A'].columns)-len(KEYS)))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    print('Combined roster',len(y),'distinct sites',y.site_index.nunique(),'duplexes',y.pair_id.nunique(),flush=True)
    img=check_images(y)
    print('Verified two complete banks of',img['sites'],'drawings')
    write(D/'coverage.json',dict(cases=rows,images=img,overlap_pairs=0,overlap_sequences=0))
