from pathlib import Path
import os,sys
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
from common import *
import fit
import distance_comparison.distance as dist
R=DIR/os.getenv('S6A','run')
D=HERE/'distance_comparison/run'
B,C=dist.cols['B'],dist.cols['C']
cfg=dist.cfg
old=[c for c in C if c not in B]
newfam={'competition':['alt_target','alt_other','margin_pair','margin_local'],
        'contacts':['within_arm','longest_cross','support_asymmetry'],
        'refolding':['partner','flank_switch','cross_distance_change'],
        'adenosines':['other_AC','nearest_cross_A'],
        'splicing':['earlier_intron','to_splice']}
new=sum(newfam.values(),[])
families={f:v for f,v in cfg['families'].items() if GAP not in v}|newfam
check(len(old)==33 and sorted(old+new)==sorted(sum(families.values(),[])),'partition')
def path(t,a):
    return (D/t if a=='B' else dist.split/t/'distance')
def loadref(t,a):
    return pd.read_parquet(path(t,a)/'oof.parquet')
def base(t):
    return pd.read_parquet(OUT/t/'features.parquet')
def scores(t):
    return [pd.read_parquet(OUT/t/f'base_{k}.parquet') for k in FOLDS]
def replay(t):
    x=base(t)
    cr.check_development(x)
    cr.check_pair_folds(x)
    check((len(x),x.pair_id.nunique())==SIZE[t],t)
    bs=scores(t)
    for b in bs:
        check(b[ID].equals(x[ID]),t,'keys')
        error(b.gap,x[GAP])
    records=[]
    for a,raw in [('B',B),('C',C)]:
        ref=loadref(t,a)
        folds,models=zip(*[fit.fit_one(t,k,b,x,raw,cfg) for k,b in enumerate(bs)])
        p=align(pd.concat(folds),x.example_id)
        check(ref[ID].equals(x[ID]) and p[ID].equals(ref[ID]) and same(p.prediction,ref.prediction),t,a)
        d=error(p.probability,ref.probability)
        error(p.threshold,ref.threshold)
        for k,(m,r) in enumerate(zip(models,read(path(t,a)/'models.json'))):
            check(m['outer_fold']==k and m['inner_fold']==(k+1)%5 and m['C']==r['C'] and m['raw']==r['raw'],'role')
        records.append(dict(context=t,model=a,rows=len(p),probability_error=d,call_changes=0))
        print(records[-1],flush=True)
    return records
if __name__=='__main__':
    pins=read(D/'pins.json')
    for t in CONTEXTS:
        for name in ['models.json','oof.parquet']:
            p=path(t,'B')/name
            pins[str(p)]=sha256(p)
    for p,h in pins.items(): check(sha256(Path(p))==h,p)
    save(R/'pins.json',pins)
    pd.DataFrame(sum(pool(replay,CONTEXTS),[])).to_csv(R/'replay.csv',index=False)
