"""EternaFold and RNApuzzler reconstruction for both lengths. No model execution."""
from base import *
from multiprocessing import Pool
sys.path.insert(0,str(B/'scripts'))
import windows as w
import time,tempfile,shutil
def run():
    t=time.time()
    src=read(B/'inputs/eterna.json')
    pin(w.FA.EB/'eternafold',src['engine'])
    pin(w.FA.ETERNA_PARAMS,src['parameter'])
    proof=read(D/'projection.json')
    allseq=pd.concat([pd.read_parquet(pin(D/name,proof[key])).sequence for name,key in
                      [('parents.parquet','parent_table'),('isolated.parquet','windows')]],ignore_index=True)
    seq=allseq.str.replace('T','U',regex=False).unique().tolist()
    refs=pd.read_parquet(w.PIC/'data/s11_structures_eterna.parquet').head(12)
    anchors=refs.parent_sequence.str.replace('T','U',regex=False).tolist()
    path=D/'folds.parquet'
    if not path.exists():
        folds=[]
        for i in range(0,len(seq),4000):
            part=seq[i:i+4000]
            ss=w.fold_eterna((anchors if i==0 else [])+part)
            if i==0:
                check(ss[:len(anchors)]==refs.parent_structure.tolist(),'fold anchors')
                ss=ss[len(anchors):]
            folds.extend(ss)
            print('Folded',len(folds),'of',len(seq),'elapsed',round(time.time()-t),flush=True)
        write(D/'folds.json',dict(sha256=save(path.name,pd.DataFrame(dict(sequence=seq,fold=folds))),n=len(seq)))
    fs=pd.read_parquet(pin(path,read(D/'folds.json')['sha256']))
    check(fs.sequence.tolist()==seq,'sequences')
    lookup=dict(zip(fs.sequence,fs.fold))
    g=read(D/'geometry.json')
    parent=pd.read_parquet(pin(D/'whole.parquet',g['whole'])).set_index('pair_id')
    u=pd.read_parquet(pin(D/'sites.parquet',g['sites']))
    check(np.array_equal(u.site_index,np.arange(len(u))),'site order')
    dev=pd.read_parquet(B/'inputs/windows.parquet').iloc[::3000]
    bank=np.load(w.J/read(B/'inputs/geometry.json')['bank']['path'],mmap_mode='r')
    devref=pd.read_parquet(w.PIC/'data/s11_structures_eterna.parquet').set_index('pair_id')
    for r in dev.itertuples():
        _,p=w.picture((r.site_index,r.parent_sequence,r.parent_local_position,devref.loc[r.pair_id,'parent_structure']))
        check(np.array_equal(p,bank[r.site_index]),'development drawing')
    output={}
    for name,s,pos in [('window',u.sequence,u.local_position),('whole',u.pair_id.map(parent.sequence),u.parent_local_position)]:
        jobs=[(i,v,int(j),lookup[v.replace('T','U')]) for i,(v,j) in enumerate(zip(s,pos))]
        target=D/(name+'.npy')
        check(not target.exists(),target)
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            dest=Path(tmp)/target.name
            a=np.lib.format.open_memmap(dest,mode='w+',dtype=np.uint8,shape=(len(jobs),7,160,20))
            seen=set()
            with Pool(10) as pool:
                for i,arr in pool.imap_unordered(w.picture,jobs,chunksize=16):
                    check(i not in seen,i)
                    a[i]=arr
                    seen.add(i)
            check(len(seen)==len(jobs),'image coverage')
            a.flush()
            shutil.copyfile(dest,target)
            output[name]=sha(dest)
            pin(target,output[name])
            print(name,len(seen),'verified',round(time.time()-t),flush=True)
    write(D/'images.json',dict(hashes=output,sites=len(u),anchors=len(dev)))
if __name__=='__main__':run()
