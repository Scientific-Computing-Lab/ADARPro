"""Verify cause of undefined distances. Summarize possible coverage without changing any roster."""
from assemble_inputs import *
f='inv_nearest_beyond_crop_loop_dist'
x=load(XS/'results/s03_K_inputs.parquet',['kept',f])
c=load(XS/'results/s03_crops.parquet',['kept','a0','a1','target_idx','linker_source'])
r=load(OLD/'results/s1_animal_rows.parquet',['region_id','sequence','structure','local_position'])
same(x,c,KEY+['kept'])
same(x,r,KEY)
bad=x.kept & x[f].isna()
reason=[]
import re
for j in x.index[bad]:
    s=r.sequence[j]
    st=r.structure[j]
    t=int(r.local_position[j])
    a,b=int(c.a0[j]),int(c.a1[j])
    check(t==c.target_idx[j] and a<=t<=b,'geometry')
    links=list(re.finditer('N{10,}',s))
    check(len(links)==1,'linker')
    lo,hi=(0,links[0].start()) if t<links[0].start() else (links[0].end(),len(s))
    check(lo<=a<=b<hi,'bounds')
    ext=st[lo:a]+st[b+1:hi]
    check(set(ext)<=set('()'),'unpaired outside crop')
    reason.append('fully paired' if ext else 'no bases outside')
print('Reason for undefined distances',pd.Series(reason).value_counts().to_dict())
z=r[['species','region_id']].assign(no_window=~x.kept,no_distance=bad,complete=x.kept & x[f].notna())
print(z.groupby('species').agg(original=('species','size'),no_window=('no_window','sum'),no_distance=('no_distance','sum'),complete=('complete','sum')))
print('Complete cases',z.complete.sum(),'of',len(z),'retention %',round(100*z.complete.mean(),2))
print('All sites',z.groupby('species').region_id.nunique().to_dict(),'regions with complete cases',z[z.complete].groupby('species').region_id.nunique().to_dict())
