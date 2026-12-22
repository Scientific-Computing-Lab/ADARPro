"""Stage A2. Reconcile the fixed eligible roster and the precomputed annotation bank."""
from common import *
COMPLETE=dict(Octopus=1645,Ptychodera=1634,Strongylocentrotus=1492)
def load(path,cols):
    y=pd.read_parquet(path,columns=KEY+cols,filters=[('split','=','test')])
    counts(y,FULL)
    return y.sort_values(KEY).reset_index(drop=True)
def main():
    cov=read(D/'coverage.json')
    check(cov['status']=='STOP_UNSUPPORTED' and cov['unsupported']==1,'original scope')
    verify(cov['sources'])
    meta=read(D/'artery.json')
    d=read(pinned(ROOT/meta['model']['file'],meta['model']['sha256']))
    ann=[c for c in d['raw'] if c not in ev.READERS]
    check(len(ann)==31 and d['raw']==meta['inputs'],'annotation schema')
    roster=load(OLD/'results/s1_animal_rows.parquet',['region_id','molecule_key','local_position','sequence','structure','gap_bp','gap'])
    covrows=pd.read_csv(D/'coverage.csv')
    counts(covrows,FULL)
    same(roster,covrows,KEY+['region_id','local_position'])
    roster['site_index']=covrows.site_index
    roster['example_id']=roster.species+':test:'+roster.line_no.astype(str)
    for sp,n in FULL.items():check(np.array_equal(roster.loc[roster.species==sp,'line_no'],np.arange(n)),sp)
    ok=covrows.window_available
    check(ok.dtype==bool and (~ok).sum()==1 and roster.example_id.is_unique,'eligibility')
    check(roster.loc[~ok,'example_id'].item()=='Octopus:test:1478' and covrows.loc[~ok,'drop_reason'].item()=='arm_too_short','exclusion')
    eligible=roster[ID].assign(eligible=ok,reason=covrows.drop_reason.fillna('included'))
    counts(eligible[ok],MATCH)
    previous=pd.read_parquet(D/'eligibility.parquet')
    same(eligible,previous,ID+['eligible','reason'])
    print('PASS original keys and coverage exclusion',eligible.loc[~ok,['example_id','reason']].to_dict('records'),flush=True)
    src=XS/'results/s03_K_inputs.parquet'
    pinned(src,'ed363e9af732d3f7efc483d29f271d71d0ef36124217c74f2b0cd89fb6538fa7')
    inputs=load(src,['kept','molecule_key','H','inv_genomic_gap_log1p']+[c for c in ann if c!='gap'])
    same(roster,inputs,KEY+['molecule_key'])
    check(np.array_equal(inputs.kept,ok),'saved eligibility')
    crop=load(XS/'results/s03_crops.parquet',['H','refold_recovery','kept'])
    local=meta['window_fields']
    context=['inv_dist_nearest_arm_end','inv_n_loops_beyond_crop_linker','inv_nearest_beyond_crop_loop_dist','inv_refold_recovery']
    kw=load(XS/'results/s03_K_window.parquet',['H','kept']+context+['K_'+c for c in local])
    kw=kw.rename(columns={'K_'+c:c for c in local})
    distance='inv_nearest_beyond_crop_loop_dist'
    absent=ok & inputs[distance].isna()
    check(np.array_equal(absent,ok & kw[distance].isna()),'missingness')
    check(inputs.loc[absent].groupby('species').size().to_dict()=={'Octopus':32,'Strongylocentrotus':1},'authorized cases')
    check(inputs.loc[ok,[c for c in ann if c!='gap']].isna().sum().sum()==33,'other missing field')
    ok=ok & ~absent
    eligible.loc[absent,'eligible']=False
    eligible.loc[absent,'reason']='no_unpaired_stretch_outside_target_window'
    counts(eligible[ok],COMPLETE)
    same(inputs[ok],kw[ok],KEY+['H','kept']+context+local)
    same(inputs[ok],crop[ok],KEY+['H','kept'])
    np.testing.assert_array_equal(crop.refold_recovery[ok],inputs.inv_refold_recovery[ok])
    np.testing.assert_allclose(roster.gap,inputs.inv_genomic_gap_log1p,atol=1e-12,rtol=0)
    np.testing.assert_allclose(roster.gap,np.log1p(roster.gap_bp),atol=1e-12,rtol=0)
    x=roster.loc[ok].copy()
    x['gap']=np.log1p(x.gap_bp-1)
    x['gap_log1p']=x.gap
    gapcheck(x)
    for c in ann:
        if c!='gap':x[c]=inputs.loc[ok,c]
    counts(x,COMPLETE)
    check(x.site_index.is_unique and x.example_id.is_unique and not x.isna().any().any(),('missing',x.isna().sum().loc[lambda z:z>0].to_dict()))
    check(np.isfinite(x.select_dtypes(include='number')).all().all(),'finite annotations')
    check(x.structure.str.fullmatch(r'[.()]+').all(),'structure symbols')
    np.testing.assert_array_equal(x.inv_whole_paired_fraction,x.structure.map(lambda s:(len(s)-s.count('.'))/len(s)))
    np.testing.assert_array_equal(x.inv_whole_stem_opening_runs,x.structure.map(lambda s:s.count('(')-sum(a==b=='(' for a,b in zip(s,s[1:]))))
    unknown={c:int((~x[c].isin(words)).sum()) for c,words in d['vocabulary'].items()}
    print('Category counts outside training vocabulary',unknown)
    check(all(seq[t]=='A' and len(seq)==len(st) for seq,st,t in zip(x.sequence,x.structure,x.local_position)),'targets')
    check(x.groupby('species').region_id.nunique().to_dict()==dict(Octopus=185,Ptychodera=72,Strongylocentrotus=131),'regions')
    check((~eligible.eligible).sum()==34,'excluded')
    parquet(D/'complete_eligibility.parquet',eligible)
    parquet(D/'inputs.parquet',x)
    out=dict(eligible=COMPLETE,regions=x.groupby('species').region_id.nunique().to_dict(),fields=ann,unknown=unknown,
         gap='log1p(gap_bp - 1) once from inclusive coordinates, shared by picture and fitted stage',
         sources={**cov['sources'],**hashes([src,D/'coverage.json',D/'eligibility.parquet',D/'inputs.parquet',D/'complete_eligibility.parquet',D/'complete_inputs.py',D/'explain_stop.py',D/'explain_stop.log',D/'common.py',OLD/'scripts/s5b_gap_convention.py'])})
    store(D/'inputs.json',out)
    print('PASS',len(x),'sites, 31 complete annotations, shared corrected gap, regions',out['regions'])
if __name__=='__main__':main()
