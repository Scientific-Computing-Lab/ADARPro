"""Recalculate the 24 fields using only isolated sequences, folds and target offsets."""
from lib import *
import ast, RNA, time
from multiprocessing import Pool
sys.path.insert(0,str(SC/'lib'))
from crop_core import build_pair_map, is_complement
sources={}
def definitions(f,names,constants=()):
    tree=ast.parse(f.read_text())
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names
               or isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None) in constants]
    sources[str(f.relative_to(ROOT))]=sha(f)
    check(len(tree.body)==len(names)+len(constants),f)
    exec(compile(tree,str(f),'exec'),globals())
s14=SC/'s14_mistakes/scripts'
definitions(s14/'02_build_features.py',['crop_features','local_base_content','stem_length_at','unpaired_runs'])
definitions(s14/'02d_assemble.py',['topology'])
definitions(s14/'02c_thermo.py',['thermo'])
definitions(SC/'s15_addin/scripts/p1m_motif_features.py',['pair_map','opposite','motif'],['WC','GU'])
fields=spec['columns']['proposed_shared_no_gap'][3:]
def compute(row):
    seq,ss,pos=row
    check(seq[pos]=='A' and len(ss)==len(seq),'isolated input')
    d=crop_features(seq,ss,pos)
    d.update(topology(ss,seq))
    d.update(motif(seq,ss,pos))
    left=seq.rfind('N'*10,0,pos)
    right=seq.find('N'*10,pos)
    d['inv_dist_to_crop_boundary']=min(pos-(left+10 if left>=0 else 0),(right if right>=0 else len(seq))-pos-1)
    d['inv_target_pair_prob'],d['inv_target_entropy'],d['inv_mean_ensemble_entropy'],_,d['inv_ensemble_free_energy']=thermo(seq,pos)
    # Mirror the original 02c_thermo CSV serialization before comparing or fitting.
    for c in ["inv_target_pair_prob","inv_target_entropy","inv_mean_ensemble_entropy","inv_ensemble_free_energy"]:
        d[c]=float(format(d[c],".4f" if c=="inv_ensemble_free_energy" else ".6f"))
    return {k:d[k] for k in fields}

def main():
    start=time.time()
    frames=[]
    for t in T:
        f=IN/f'{t}_canonical.parquet'
        pin(f,read(IN/'geometry.json')['files'][f.name])
        frames.append(pd.read_parquet(f,columns=['site_index','sequence','structure','local_position']))
    x=pd.concat(frames).drop_duplicates().sort_values('site_index').reset_index(drop=True)
    check(x.site_index.is_unique and len(x)==46133,'unique canonical')
    triples=list(x[['sequence','structure','local_position']].itertuples(index=False,name=None))
    with Pool(6) as pool:
        records=[]
        for d in pool.imap(compute,triples,chunksize=60):
            records.append(d)
            if len(records)%5000==0: print(len(records),time.time()-start,flush=True)
    result=pd.DataFrame(records,index=x.site_index)
    check(result.notna().all().all(),'missing field')
    worst={}
    for t,g in zip(T,frames):
        a=pd.read_parquet(IN/f'{t}_canonical.parquet',columns=ID)
        path=S/'run'/t/'features.parquet'
        frozen(path)
        b=pd.read_parquet(path,columns=ID+fields).set_index('example_id').loc[a.example_id].reset_index()
        match(a,b,ID)
        vals=result.loc[g.site_index].reset_index(drop=True)
        for c in fields:
            if c in spec['columns']['categorical']:match(vals,b,[c])
            else:
                delta=np.max(np.abs(b[c].to_numpy()-vals[c].to_numpy()))
                check(delta<1e-6,(t,c,delta))
                worst[c]=max(worst.get(c,0.),float(delta))
    dest=IN/'shared.parquet'
    frame(dest,result.reset_index())
    save(IN/'shared.json',dict(sha256=sha(dest),features=fields,rows=len(x),max_abs=worst,
                               sources=sources,vienna=RNA.__version__,seconds=time.time()-start))
    print('isolated field parity',worst)
if __name__=='__main__': main()
