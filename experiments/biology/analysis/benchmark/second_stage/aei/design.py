"""Release 2026-12-20. Current four-tissue logistic stage on the AEI-eligible development roster."""
from pathlib import Path
import sys,os
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
from common import *
import fit, gzip
import distance_comparison.distance as dist
from scipy.special import expit
PILOT=SHORT/'ideas/pair_residual'
sys.path.insert(0,str(PILOT))
import check_l2 as l2
M=HERE/'mistakes/run'
R=DIR/os.getenv('AEI_DIR','run')
TISSUES=list(CONTEXTS[:-1])
check(set(TISSUES)==set(l2.source.CONTEXTS),'tissues')
MODELS=['reference','aei']+['shuffle'+str(j) for j in range(1,5)]
FIELDS=['target_AEI','partner_AEI']
C=dist.cols['C']
check(len(C)==41 and len(set(C))==41,'C')
def prep():
    pins={}
    def pin(p,digest=None):
        pins[str(p)]=sha256(p)
        if digest is not None:check(pins[str(p)]==digest,p)
        return p
    old=read(pin(PILOT/'l2_stdout.json'))
    site=read(pin(PILOT/'l3_stdout.json'))
    check(old['script_sha256']=='a590536028b9a71926f6722c644705a38929d28abab03d712a1077f448b67eb8','original source')
    pin(PILOT/'check_l2.py','aa5e8a01bb135a825f1545724495a29867d78a12496690514e09260ed85f517a')
    check(old['l1_script_sha256']=='4164f5ca9f2d25151a4565d600ee159826a4bf31b7c57beee07f6ecb2fbf83ef','original source')
    pin(PILOT/'check_l1.py','1ae0a0d5b89e48e782191f4972b33d2a899e385ae10b27c35abcfa2a809c4d04')
    check(site['script_sha256']=='be527edabcfe1d743135c0a19cfd06624cac5f36bb1a74903a5c7e82393b6b95','original source')
    pin(PILOT/'check_l3.py','7b95d5c4b841fafc83d87d860833a855df1654c23579776e1bc907a1079cb628')
    check(l2.HERE==PILOT and old['status']==site['status']=='completed','pilot')
    a=pd.read_parquet(pin(PILOT/'l2_arm_predictions.parquet',old['score_record']['sha256']))
    zcols=['example_id','crop_uid','pair_id','tissue','fold','label','linked_match_weight_unit','target_arm','predicted_aei_target_arm_percent','predicted_aei_partner_arm_percent']
    z=pd.read_parquet(pin(PILOT/'l3_scores.parquet',site['score_record']['sha256']),columns=zcols)
    check(len(z)==58516 and z.example_id.is_unique and z.pair_id.nunique()==643 and len(a)==4510 and a[l2.OBSERVED].count()==4336,'roster')
    check(z.groupby('pair_id').linked_match_weight_unit.nunique().eq(1).all() and z.groupby('linked_match_weight_unit').fold.nunique().eq(1).all(),'unit')
    match=z.drop_duplicates('pair_id').set_index('pair_id').linked_match_weight_unit
    for key in ['linkage_group_id','element_key','pair_id']:
        check(a.groupby(key).development_fold.nunique().eq(1).all() and a.pair_id.map(match).groupby(a[key]).nunique().eq(1).all(),key)
    file=pin(PILOT/'g1_arms.csv',l2.source.LOCAL_PINS['g1_arms.csv'])
    acc={}
    arm=l2.add_features(a[[*l2.IDENTITY,l2.OBSERVED]],{file.name:file.read_bytes()},acc)
    check(acc['reference']['used_arm_slice_sha256']==old['reference']['used_arm_slice_sha256'],'reference')
    replay=l2.fit_and_score(arm,acc)
    acc['pilot_max_error']=error(replay[[l2.PREDICTED,l2.AVERAGE]],a[[l2.PREDICTED,l2.AVERAGE]])
    print('Replayed original arm predictions',acc['pooled_metrics'],flush=True)
    man=read(pin(M/'manifest.json'))
    groups=pd.read_csv(pin(M/'groups.csv',man['run/groups.csv']))
    original=read(pin(HERE/'competition_split/run/inputs.json'))
    design=read(pin(OUT/'features.json'))
    check(design==dist.cfg,'features')
    for t in TISSUES:
        for name in ['features.parquet']+[f'base_{k}.parquet' for k in FOLDS]:
            p=OUT/t/name
            pin(p,original.get(str(p)))
        for k in FOLDS:
            for n in ['predictions.parquet','fits.json.gz']:
                p=M/t/f'sensitivity{k}'/n
                pin(p,man[str(p.relative_to(M.parent))])
        x=pd.read_parquet(OUT/t/'features.parquet')
        cr.check_development(x);cr.check_pair_folds(x)
        retained=x[~x.pair_id.isin(groups.loc[groups.exclude,'pair_id'])].reset_index(drop=True)
        y=align(z[z.tissue==t],retained.example_id)
        for c,v in [('label','label'),('development_fold','fold'),('pair_local_key','crop_uid'),('pair_id','pair_id')]:
            check(same(retained[c],y[v]),t,c)
        first=retained.genomic_position_0based.between(retained.start1,retained.end1,inclusive='left')
        second=retained.genomic_position_0based.between(retained.start2,retained.end2,inclusive='left')
        check((first^second).all() and same(np.where(first,1,2),y.target_arm),'arm identity',t)
        q=a[a.context==t].set_index(['pair_id','arm'],verify_integrity=True)
        for name,num in [('target',y.target_arm),('partner',3-y.target_arm)]:
            v=q.loc[pd.MultiIndex.from_arrays([y.pair_id,num])]
            check(same(v.development_fold,y.fold),'arm folds')
            error(v[l2.PREDICTED],y['predicted_aei_'+name+'_arm_percent'])
        (R/t).mkdir(exist_ok=True)
        y[['example_id','target_arm','linked_match_weight_unit']].to_parquet(R/t/'keys.parquet',index=False)
        print(t,len(y),'keys and arms verified',flush=True)
    # For every outer split, train the arm regressor without either assessment or tuning loci.
    # Each training row also excludes its own fold, across all tissues.
    records=[];results=[]
    for k in FOLDS:
        folds=set(FOLDS)-{k,(k+1)%5}
        for f in FOLDS:
            train=arm[arm.development_fold.isin(folds-{f})&arm[l2.OBSERVED].notna()]
            predict=arm[arm.development_fold==f]
            forbid=arm[arm.development_fold.isin({f,k,(k+1)%5})]
            for key in ['linkage_group_id','element_key','pair_id']:
                check(set(train[key]).isdisjoint(forbid[key]),key,k,f)
            check(set(train.pair_id.map(match)).isdisjoint(forbid.pair_id.map(match)),'linked',k,f)
            vals,avg=l2.fit_fold_model(train,predict.drop(columns=l2.OBSERVED))
            results.append(predict[list(l2.IDENTITY)].assign(outer=k,predicted=vals))
            records.append(dict(outer=k,inner=(k+1)%5,predict=f,fit=sorted(folds-{f}),n_fit=len(train),n_pred=len(vals),overlap=0))
    o=pd.concat(results,ignore_index=True)
    check(len(o)==22550 and not o.duplicated(['outer','context','pair_id','arm']).any(),'nested')
    o.to_parquet(R/'arm_features.parquet',index=False)
    pd.DataFrame(records).to_csv(R/'arm_splits.csv',index=False)
    units=np.sort(match.unique())
    check(len(units)==568,'units')
    w=np.random.default_rng(20261220).multinomial(len(units),np.ones(len(units))/len(units),size=5000).astype(np.int32)
    np.savez_compressed(R/'draws.npz',ids=units.astype(str),weights=w)
    save(R/'inputs.json',pins)
    save(R/'replay.json',acc)
    print(len(units),'linked resampling units. Nested inputs ready.',flush=True)
if __name__=='__main__':prep()
