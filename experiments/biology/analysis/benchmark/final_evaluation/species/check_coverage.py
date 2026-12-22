"""Label-free §9 coverage gate. No species predictions. Exit 2 on unsupported rows."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import RNA
here=Path(__file__).resolve().parent
reframe=here.parents[1]
root=reframe.parents[1]
sc=root/'adarpro/short_context'
xs=sc/'cross_species'
ready=reframe/'picture_addin/species/ready'
sys.path.insert(0,str(sc/'scripts'))
import s2_crop as crop
def check(condition,why):
    if not condition: raise ValueError(why)
def read(f): return json.loads(f.read_text())
sources={}
def pin(f,expected=None):
    h=hashlib.sha256()
    with f.open('rb') as s:
        for block in iter(lambda:s.read(1048576),b''): h.update(block)
    if expected: check(h.hexdigest()==expected,str(f))
    sources[str(f.relative_to(root))]=h.hexdigest()
    return f
check(RNA.__version__=='2.7.2','ViennaRNA version')
for f in (__file__,crop.__file__,crop.cc.__file__): pin(Path(f).resolve())
model=read(pin(here/'artery.json'))
check(len(model['window_fields'])==24 and set(model['window_fields'])<=set(model['inputs']),'model fields')
meta=read(pin(ready/'manifest.json'))['outputs']
refs=read(pin(ready/'sources.json'))
def bankfile(name): return pin(ready/name,meta[name])
def source(f): return pin(f,refs[str(f)])
keys=['species','split','line_no']
expected={'Octopus':1678,'Ptychodera':1634,'Strongylocentrotus':1493}
def test(f,fields):
    d=pd.read_parquet(f,columns=keys+fields,filters=[('split','=','test')])
    check(not d.duplicated(keys).any() and d.groupby('species').size().to_dict()==expected,'keys '+str(f))
    return d.sort_values(keys).reset_index(drop=True)
r=test(source(reframe.parent/'species_transfer/results/s1_animal_rows.parquet'),
       ['region_id','molecule_key','sequence','structure','local_position'])
m=test(bankfile('site_map.parquet'),['molecule_key','parent_local_position','pair_id','site_index','new_image'])
check(r[keys].equals(m[keys]) and r.molecule_key.equals(m.molecule_key),'site map alignment')
check(not r.isna().any().any() and (r.sequence.str.len()==r.structure.str.len()).all(),'roster')
check(np.array_equal(r.local_position,m.parent_local_position) and all(s[t]=='A' for s,t in zip(r.sequence,r.local_position)),'target')
check(not r.duplicated(['species','region_id','molecule_key','local_position']).any(),'duplicate site')
par=pd.read_parquet(source(xs/'data/s04_species_structures_eterna.parquet'),
                columns=['pair_id','parent_sequence','parent_structure']).set_index('pair_id',verify_integrity=True)
check(np.array_equal(par.loc[m.pair_id,'parent_sequence'],r.sequence),'parent sequence')
check((par.parent_sequence.str.len()==par.parent_structure.str.len()).all(),'parent lengths')
idx=pd.read_parquet(bankfile('s1_sites.parquet')).set_index('site_index',verify_integrity=True)
check(len(idx)==8527 and m.site_index.is_unique and np.array_equal(idx.index,np.arange(len(idx))),'index')
for c in ['pair_id','parent_local_position']: check(np.array_equal(idx.loc[m.site_index,c],m[c]),c)
bank=np.load(bankfile('pictures_puzzler_eterna.npy'),mmap_mode='r',allow_pickle=False)
check(bank.shape==(len(idx),7,160,20) and bank.dtype==np.uint8,'bank')
check(np.all((bank[m.site_index][:,[2,6],80,10]&128)==128),'centers')
print('PASS 4805 keys, regions, target positions, parent sequences, bank digest, image indices and centers',flush=True)
c=test(pin(xs/'results/s03_crops.parquet'),['target_idx','kept','drop_reason','crop_sequence','structure_refolded','crop_local_position','H'])
fields=['K_'+k for k in model['window_fields']]
k=test(pin(xs/'results/s03_K_window.parquet'),['H','kept']+fields)
check(c[keys].equals(r[keys]) and k[keys].equals(r[keys]) and np.array_equal(c.target_idx,r.local_position),'crop rows')
check(c.kept.equals(k.kept) and c.H.equals(k.H),'crop references')
# Recreate every crop directly from the label-free roster, including any absent from the archive.
report=r[keys+['region_id','local_position']].copy()
report['site_index']=m.site_index
report['new_image']=m.new_image
report['missing_window_fields']=k[fields].isna().sum(axis=1)
reasons=[]
lengths=[]
for j,row in enumerate(r.itertuples()):
    seq,t=row.sequence,int(row.local_position)
    rec=crop.crop_one_pair(int(m.pair_id.iloc[j]),seq,row.structure,[t])[0]
    check(rec['kept']==bool(c.kept.iloc[j]),('kept',j))
    if rec['kept']:
        for field in ['crop_sequence','structure_refolded','crop_local_position']:
            check(rec[field]==c[field].iloc[j],(field,j))
        lengths.append(None)
    else:
        check(rec['drop_reason']==c.drop_reason.iloc[j],('reason',j))
        links=crop.cc.find_n_linkers(seq,crop.CFG.linker)
        left=max([0]+[b+1 for a,b in links if b<t])
        right=min([len(seq)]+[a for a,b in links if a>t])
        lengths.append(right-left)
    reasons.append(rec['drop_reason'])
report['drop_reason']=reasons
report['available_segment_nt_if_dropped']=pd.array(lengths,dtype='Int64')
report['window_available']=report.drop_reason.isna() & report.missing_window_fields.eq(0)
counts=report.groupby('species').agg(sites=('line_no','size'),images=('site_index','nunique'),windows=('window_available','sum'))
print(counts.to_string())
bad=report[~report.window_available]
print(bad.to_string(index=False))
report.to_csv(here/'coverage.csv',index=False)
pin(here/'coverage.csv')
out=dict(status='STOP_UNSUPPORTED' if len(bad) else 'WINDOW_GATE_PASSED',sites=len(r),available=int(report.window_available.sum()),
         unsupported=len(bad),window_nt=2*crop.CFG.window+1,counts=counts.to_dict('index'),sources=sources,
         vienna=RNA.__version__,animal_labels_read=False,predictions_made=False)
(here/'coverage.json').write_text(json.dumps(out,indent=2)+'\n')
print(out['status'],flush=True)
sys.exit(2 if len(bad) else 0)
