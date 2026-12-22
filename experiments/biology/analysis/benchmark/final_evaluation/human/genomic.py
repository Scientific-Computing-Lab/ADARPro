"""Repeat and transcript annotations, with independent development anchors and X/Y checks."""
from base import *
import ast, types
sys.path[:0]=[str(C/'src'),str(SC/'lib')]
from adarpro.features import genomic_context as gc
from adarpro.mapping import reconstruct as rc
from crop_core import build_pair_map,find_n_linkers
REF=SC.parent/'data/references'
S14=SC/'s14_mistakes/scripts'
def selected(path,names,**extra):
    tree=ast.parse(path.read_text())
    tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in names]
    check(len(tree.body)==len(names),names)
    scope=dict(np=np,pd=pd,**extra)
    exec(compile(tree,str(path),'exec'),scope)
    return types.SimpleNamespace(**{k:scope[k] for k in names})
bio=selected(S14/'02_build_features.py',['parent_features','_runs_and_nearest','unpaired_runs'])
spacer=selected(S14/'02b_same_orient.py',['nearest','interval_distance','best_repeat'])
comp=selected(SC/'s16_retrain/scripts/e5_precompute.py',['pair_competition'],S02B=spacer)
KEYS={'gap':'geometry__genomic_gap_log1p','inv_whole_paired_fraction':'intrinsic__paired_fraction',
      'inv_whole_stem_opening_runs':'intrinsic__stem_opening_run_count','inv_divergence_mean':'repeat__divergence_mean',
      'inv_neighbor_alu_density_w1000':'repeat__neighbor_alu_density_per_kb_w1000'}
VARS=['inv_dist_nearest_arm_end','inv_n_loops_beyond_crop_linker','inv_nearest_beyond_crop_loop_dist']
def run():
    source=read(C/'data/derived/features/genomic_context.summary.json')['input_hashes']
    rms=pin(REF/'rmsk_hg38.txt.gz',source['repeatmasker'])
    gtf=pin(REF/'gencode.v46.annotation.gtf.gz',source['gencode_gtf'])
    proof=read(D/'geometry.json')
    p=pd.read_parquet(pin(D/'whole.parquet',proof['whole']))
    x=pd.read_parquet(pin(D/'sites.parquet',proof['sites']))
    master=pd.read_parquet(permitted(MASTER),columns=['pair_id','sequence','structure','bed_row','example_id','local_position','genomic_position_0based'])
    bed=pd.read_parquet(permitted(BED))
    g=p.merge(bed,on='sequence',how='left',validate='one_to_many')
    check(not g.isna().any().any() and not set(g.bed_row)&set(master.bed_row),'mapping')
    for _,sub in g.groupby('pair_id'):
        check(len(sub)==1 or (len(sub)==2 and set(sub.chr1)=={'chrX','chrY'}),'ambiguous')
    print('Mapping verified',len(p),'duplexes',len(g)-len(p),'X/Y copies')
    # Select development anchors independently of context, expression or labels.
    a=pd.read_parquet(B/'inputs/Combined_canonical.parquet').drop_duplicates('pair_id').iloc[::12].reset_index(drop=True)
    expected=pd.read_parquet(B/'models/final/Combined/inputs.parquet').set_index('example_id').loc[a.example_id].reset_index()
    ref=master.set_index('example_id').loc[a.example_id].reset_index()
    dev=ref[['pair_id','bed_row','sequence','structure']].merge(bed,on=['bed_row','sequence'],validate='one_to_one')
    check(len(dev)==len(a),'anchor count')
    g=pd.concat([dev,g],ignore_index=True)
    v=a[['pair_id','parent_local_position','a0','a1','refold_recovery']].rename(columns={'refold_recovery':'inv_refold_recovery'})
    v['site_index']=-1-np.arange(len(v))
    combined=pd.concat([v,x],ignore_index=True)
    lookup=dict(tuple(combined.groupby('pair_id')))
    alu=gc.load_alu_repeats(rms)
    bychr=dict(tuple(alu.groupby('chromosome',observed=True)))
    print('Repeat annotations loaded',len(alu),flush=True)
    tr,tf=gc.read_gtf_transcripts(gtf,g)
    chrom={}
    for tid,md in tr.items(): chrom.setdefault(md['chromosome'],[]).append(tid)
    print('Transcripts loaded',len(tr),flush=True)
    out=[]
    for _,r in g.iterrows():
        reps=bychr[r.chr1]
        q=comp.pair_competition(reps,r.start1,r.end1,r.start2,r.end2)
        check({q['strand1'],q['strand2']}=={'+','-'},('orientation',r.bed_row))
        u,w=np.log1p(q['arm1_same']),np.log1p(q['arm2_same'])
        values=gc.pair_intrinsic_features(r)
        values.update(gc.pair_repeat_features(r,reps.sort_values('start')))
        pair={k:values[z] for k,z in KEYS.items()}
        check(abs(pair['gap']-r.gap)<1e-12,'gap')
        _,compatible,fallback=gc.transcript_pair_features(r,tr,tf,chrom)
        pm,ok=build_pair_map(r.structure)
        (ls,le),=find_n_linkers(r.sequence,10)
        check(ok,'fold')
        for site in lookup[r.pair_id].itertuples():
            pos=int(site.parent_local_position)
            bp=rc.expected_genomic_zero_based(pd.Series(dict(local_position=pos,example_id=site.site_index,
                strand=r.strand,start1=r.start1,start2=r.start2,end1=r.end1,end2=r.end2)))
            first=r.start1<=bp<r.end1
            second=r.start2<=bp<r.end2
            check((first^second) and first==((pos<ls)==(r.strand=='+')),'arm')
            inside=gc.site_transcript_features(pd.Series(dict(genomic_position_0based=bp)),compatible,fallback,tr,tf)['site__intronic_fraction']
            z=bio.parent_features(pm,pos,ls,le,len(r.sequence),int(site.a0),int(site.a1))
            out.append(dict(site_index=site.site_index,bed_row=r.bed_row,genomic_position_0based=bp,chr1=r.chr1,
                site__intronic_fraction=inside,comp_target_same=u if first else w,comp_partner_same=w if first else u,
                comp_either_same=min(u,w),comp_both_same=max(u,w),inv_refold_recovery=site.inv_refold_recovery,
                **pair,**{k:z[k] for k in VARS}))
    y=pd.DataFrame(out)
    cols=[k for k in y if k not in ['site_index','bed_row','genomic_position_0based','chr1']]
    check(len(cols)==14 and not y.isna().any().any(),'nonlocal fields')
    anchors=y[y.site_index<0].set_index('site_index').loc[v.site_index]
    np.testing.assert_array_equal(anchors.genomic_position_0based,ref.genomic_position_0based)
    np.testing.assert_allclose(anchors[cols].to_numpy(float),expected[cols].to_numpy(float),rtol=0,atol=1e-12)
    print('Matched 14 nonlocal fields on',len(anchors),'development sites',flush=True)
    y=y[y.site_index>=0]
    twins=y[y.site_index.duplicated(keep=False)]
    if len(twins):
        m=twins.groupby('site_index')[cols].nunique()
        print('X/Y twin differences',m.gt(1).sum().to_dict(),flush=True)
        check(m.eq(1).all().all(),'X/Y discrepancy')
    y=y.sort_values('chr1').drop_duplicates('site_index').sort_values('site_index')
    check(np.array_equal(y.site_index,x.site_index),'coverage')
    write(D/'genomic.json',dict(hashes=source,features=save('genomic.parquet',y),anchors=len(anchors),twins=len(twins)//2))
    print('Verified all',len(y),'locations')
if __name__=='__main__':run()
