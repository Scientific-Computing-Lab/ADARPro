"""Prepare only label-free site keys, archived images and missing renders for animal transfer."""
from pathlib import Path
import sys, json, logging, hashlib, os
import numpy as np, pandas as pd
import RNA, PIL
here=Path(__file__).resolve().parent
out=here/sys.argv[1]
sc=here.parents[3]/'adarpro/short_context'
xs=sc/'cross_species'
archive=xs/'data/pictures_eterna'
pic=sc/'ideas/I8_fold_accessibility/C_picture_cnn'
sys.path.insert(0,str(pic/'scripts'))
import s11_01_render as R

def check(cond,*args):
    if not cond: raise ValueError(args)
def digest(path):
    return R.sha256(path)
def save(name,o):
    (out/name).write_text(json.dumps(o,indent=2,default=lambda x:x.item())+'\n')

log=logging.getLogger('species')
logging.basicConfig(level=logging.INFO)
roster=here.parents[2]/'species_transfer/results/s1_animal_rows.parquet'
folds=xs/'data/s04_species_structures_eterna.parquet'
pins=xs/'logs/s04_pictures_sha256.txt'
hashes={}
for line in pins.read_text().splitlines():
    h,rel=line.split()
    check((xs/rel).parent==archive,rel)
    check(digest(xs/rel)==h,'bank hash',rel)
    hashes[str(xs/rel)]=h
for p in [roster,folds,pins,here/'prepare.py',Path(R.__file__),Path(R.s3.__file__),Path(R.fr.__file__),Path(R.fe.__file__)]:
    hashes[str(p)]=digest(p)
save('sources.json',hashes)
fields=['species','split','line_no','sequence','local_position','molecule_key']
sites=pd.read_parquet(roster,columns=fields)
parents=pd.read_parquet(folds,columns=['pair_id','parent_sequence','parent_structure'])
keys=['species','split','line_no']
check(not sites.duplicated(keys).any() and len(sites)==8528,'roster')
check(parents.parent_sequence.is_unique and parents.pair_id.is_unique and len(parents)==2024,'parents')
check((parents.parent_sequence.str.len()==parents.parent_structure.str.len()).all(),'lengths')
check(all(s[t]=='A' for s,t in zip(sites.sequence,sites.local_position)),'target')
x=sites.merge(parents[['pair_id','parent_sequence']],left_on='sequence',right_on='parent_sequence',how='left',validate='many_to_one')
check(x.pair_id.notna().all() and x[keys].equals(sites[keys]),'parent lookup')
x=x.rename(columns={'local_position':'parent_local_position'}).drop(columns=['sequence','parent_sequence'])
idx=pd.read_parquet(archive/'s1_sites.parquet').rename(columns={'site_index':'original_index'})
identity=['pair_id','parent_local_position']
check(idx.original_index.is_unique and idx.scramble_index.is_unique and len(idx)==22977,'old lookup')
x=x.merge(idx,on=identity,how='left',validate='many_to_one')
x['new_image']=x.original_index.isna()
bank=x.drop_duplicates(identity)[identity+['original_index','scramble_index','new_image']].sort_values(identity).reset_index(drop=True)
bank['site_index']=np.arange(len(bank))
bank.loc[bank.new_image,'scramble_index']=int(idx.scramble_index.max())+1+np.arange(bank.new_image.sum())
bank['scramble_index']=bank.scramble_index.astype('int64')
check(bank.scramble_index.is_unique,'scramble index')
x=x.drop(columns=['scramble_index']).merge(bank[identity+['site_index','scramble_index']],on=identity,how='left',validate='many_to_one')
check(x[keys].equals(sites[keys]) and x.site_index.notna().all(),'mapping')
summary=x.groupby(['species','split']).agg(rows=('line_no','size'),old=('original_index','count'),new=('new_image','sum'),unique_images=('site_index','nunique')).reset_index()
print(summary.to_string(index=False),flush=True)
summary.to_csv(out/'coverage.csv',index=False)
x.to_parquet(out/'site_map.parquet',index=False)
bank.to_parquet(out/'index_audit.parquet',index=False)
check(summary[summary.split=='test'].rows.sum()==4805,'test')
# Regenerate all matched images for a bitwise check. The final banks take matched
# bytes from the pinned files, and new bytes only for previously absent keys.
st=bank[identity+['scramble_index']].rename(columns={'scramble_index':'site_index'})
render=R.render('puzzler',parents,st,st.site_index.to_numpy(),True,4,log)
order=np.searchsorted(render['rows'],st.site_index.to_numpy())
check(np.array_equal(render['rows'][order],st.site_index.to_numpy()) and render['filled'].all(),'render order')
geo=render['geo'].iloc[order].reset_index(drop=True)
check(render['census'].ok.all() and geo.centre_A.eq(1).all() and geo.centre_target.eq(1).all()
      and geo.neighbour_letters_ok.all() and np.array_equal(geo.site_index,st.site_index),'geometry')
geo.rename(columns={'site_index':'scramble_index'}).assign(site_index=bank.site_index).to_parquet(out/'geometry.parquet',index=False)
render['census'].to_csv(out/'layout_checks.csv',index=False)
reuse=bank[~bank.new_image]
new=bank[bank.new_image]
check(geo.iloc[new.index].strand_left_to_right.all() and geo.iloc[new.index].letter_off_backbone_1px.eq(0).all(),'new geometry')
save('environment.json',dict(numpy=np.__version__,pillow=PIL.__version__,vienna=RNA.__version__,dispatch=os.getenv('NPY_DISABLE_CPU_FEATURES')))
outputs={}
for suffix,kind in [('','pics'),('_scrambled','scr')]:
    name='pictures_puzzler_eterna'+suffix+'.npy'
    old=np.load(archive/name,mmap_mode='r',allow_pickle=False)
    check(old.dtype==np.uint8 and old.shape==(len(idx),7,160,20),'input',name)
    rows=reuse.original_index.to_numpy(int)
    diffs=np.any(old[rows]!=render[kind][order[reuse.index]],axis=(1,2,3))
    print(name,'replayed',len(rows),'different',int(diffs.sum()),flush=True)
    check(not diffs.any(),'replay',name)
    final=np.empty((len(bank),7,160,20),np.uint8)
    final[reuse.index]=old[rows]
    final[new.index]=render[kind][order[new.index]]
    np.save(out/name,final)
    reloaded=np.load(out/name,mmap_mode='r',allow_pickle=False)
    check(np.array_equal(reloaded,render[kind][order]),'final replay',name)
    outputs[name]=digest(out/name)
bank[['site_index',*identity,'scramble_index']].to_parquet(out/'s1_sites.parquet',index=False)
for name in ['s1_sites.parquet','site_map.parquet','index_audit.parquet','coverage.csv','geometry.parquet','layout_checks.csv']:
    outputs[name]=digest(out/name)
save('manifest.json',dict(scope='label-free inputs only, no scoring',rows=len(x),test_rows=int((x.split=='test').sum()),
   valid_rows=int((x.split=='valid').sum()),unique_images=len(bank),new_images=len(new),reused=len(reuse),
   new_test_rows=int(x.loc[x.split=='test','new_image'].sum()),replay_differences=0,outputs=outputs))
print('Verified both banks and site lookup',flush=True)
