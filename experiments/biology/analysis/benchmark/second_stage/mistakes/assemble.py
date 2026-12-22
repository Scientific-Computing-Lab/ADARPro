from design import *
from collections import defaultdict
pair_cols=['alt0','alt1','margin_pair','within_arm','longest_cross','earlier_intron','to_splice']
site_cols=[c for c in new if c not in pair_cols+['alt_target','alt_other']]
def assemble():
    v=pd.read_parquet(R/'candidates.parquet').merge(pd.read_csv(R/'alternatives.csv')[['pair_id','alt0','alt1']],on='pair_id',validate='many_to_one')
    check(v.groupby('pair_id')[pair_cols].nunique(dropna=False).max().max()==1,'pair columns')
    l=pd.read_csv(R/'groups.csv')
    info=[]
    for n,t in enumerate(CONTEXTS):
        prior=base(t)
        x=base(t)[ID].merge(v,on=['pair_local_key','pair_id'],how='left',validate='many_to_one').merge(l,on=['pair_id','development_fold'],how='left',validate='many_to_one')
        check(x[ID].equals(base(t)[ID]) and not x[['arm','exclude','partner']].isna().any().any(),'join')
        rng=np.random.default_rng(20261220+n)
        sh=[]
        for k,g in x.groupby('development_fold'):
            record=pd.DataFrame(index=g.index)
            for key,cs in [('pair_id',pair_cols),('example_id',site_cols)]:
                origin=g.drop_duplicates(key).set_index(key)[cs]
                donor=origin.index.to_numpy()[rng.permutation(len(origin))]
                check(same(np.sort(donor),np.sort(origin.index)),key)
                own=g[key].map(dict(zip(origin.index,donor)))
                block=origin.loc[own].set_axis(g.index).add_prefix('sh_')
                record['donor_'+key]=own
                record=pd.concat([record,block],axis=1)
            sh.append(record)
        x=pd.concat([x,pd.concat(sh).sort_index()],axis=1)
        for prefix in ['','sh_']:
            a,b=x[prefix+'alt0'],x[prefix+'alt1']
            for j,name in enumerate(['alt_target','alt_other']):
                v0=np.where(x.arm==j,a,b)
                if prefix=='':check(np.allclose(v0,x[name],equal_nan=True),'arm value')
                x[prefix+name]=v0
        for c in new:
            info.append(dict(context=t,feature=c,rows=len(x),missing=x[c].isna().sum(),distinct=x[c].nunique(),sensitivity_rows=(~x.exclude).sum(),
                       duplicate=','.join(z for z in new+old if z!=c and x[c].equals(x[z] if z in new else prior[z]))))
        (R/t).mkdir(exist_ok=True)
        x.to_parquet(R/t/'new.parquet',index=False)
    df=pd.DataFrame(info)
    df.to_csv(R/'coverage.csv',index=False)
    print(df.groupby('feature').agg({'distinct':'min','missing':'sum'}))
    print(df[df.duplicate!=''])
    check(df.distinct.min()>1 and df.duplicate.eq('').all(),'constant/duplicate')
if __name__=='__main__':assemble()
