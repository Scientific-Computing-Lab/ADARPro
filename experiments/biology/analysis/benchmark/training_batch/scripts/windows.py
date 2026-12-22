"""Verify the published development crops and fold only the isolated input strings."""
from lib import *
from multiprocessing import Pool
import RNA, tempfile, subprocess, time
sys.path[:0]=[str(SC/'scripts'),str(PIC/'scripts')]
import s2_crop as crop
import s11_01_fold_all as FA
import s11_01_render as render

def crop_check(row):
    pair,seq,ss,positions=row
    return crop.crop_one_pair(pair,seq,ss,positions)

def fold_eterna(sequences):
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='s7-ef-') as tmp:
        work=Path(tmp)
        (work/'fasta').mkdir()
        files=[]
        for idx,seq in enumerate(sequences):
            f=f'fasta/c{idx}.fa'
            (work/f).write_text('>crop\n'+seq+'\n')
            files.append(f)
        (work/'inputs').write_text('\n'.join(files)+'\n')
        cmd=[FA.EB/'mpirun','-np','6','--oversubscribe','--host','localhost',FA.EB/'eternafold','predict',
             '--examplefile','inputs','--params',FA.ETERNA_PARAMS,'--parens','hard']
        r=subprocess.run(cmd,cwd=work,env=FA.tool_env(tmp),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=1800)
        check(r.returncode==0 and r.stdout.count('Predicting using MEA estimator.')==len(files),r.stdout[-1200:])
        out=[]
        for seq,f in zip(sequences,files):
            txt=(work/'hard'/Path(f).name).read_text()
            check(seq in txt.splitlines(),f)
            structure=FA.last_db_line(txt,len(seq))[0]
            FA.db_pairs(structure)
            out.append(structure)
        return out

def picture(row):
    i,seq,t,ss=row
    xy=render.fr.layout_coords(seq,ss,'puzzler')
    step=float(np.median(np.linalg.norm(np.diff(xy,axis=0),axis=1)))
    check(np.isfinite(xy).all() and step>0 and seq[t]=='A',i)
    arr,P=render.s3.draw_site(seq,xy,render.fe.pair_table(ss),t,step)
    c=render.s3.C0
    check(arr[6,c,c] and arr[2,c,c] and arr.shape==(7,160,160),i)
    return i,np.packbits(arr,axis=-1)

def main(action):
    start=time.time()
    path=IN/'windows.parquet'
    pin(path,read(IN/'geometry.json')['files'][path.name])
    x=pd.read_parquet(path)
    print(action,len(x),RNA.__version__,flush=True)
    if action=='rna':
        args=[(pid,g.parent_sequence.iloc[0],g.parent_structure.iloc[0],g.parent_local_position.tolist()) for pid,g in x.groupby('pair_id')]
        with Pool(6) as pool:
            res=pd.DataFrame([row for group in pool.imap_unordered(crop_check,args) for row in group])
        res=res.set_index(['pair_id','local_position'],verify_integrity=True).loc[x.set_index(['pair_id','parent_local_position']).index].reset_index(drop=True)
        check(res.kept.all(),'dropped')
        match(x,res.rename(columns={'crop_sequence':'sequence','structure_refolded':'structure','crop_local_position':'local_position'}),['sequence','structure','local_position','structure_carried','a0','a1','b0','b1'])
        out=IN/'rna.json'
        receipt=dict(checked=len(x),crop_code=sha(Path(crop.__file__)),core=sha(Path(crop.cc.__file__)),vienna=RNA.__version__,geometry=sha(path))
    elif action=='eterna':
        pin(FA.EB/'eternafold','5fa45cdec41bdc118706e25d0592d366f8f00e4b59b8105117e32a4143c17409')
        pin(FA.ETERNA_PARAMS,'1421e89cc8df24b53a320eff6c72b8acfdb2771faba29ab9c798f7bdfc853a8a')
        # Anchor the batched hard-fold path to the archived parent structures.
        parents=pd.read_parquet(PIC/'data/s11_structures_eterna.parquet').head(12)
        ref=fold_eterna([s.upper().replace('T','U') for s in parents.parent_sequence])
        check(ref==parents.parent_structure.tolist(),'EternaFold parent anchor')
        sequences=x.sequence.str.replace('T','U',regex=False)
        unique=sequences.unique().tolist()
        print('EternaFold reference matched',len(ref),'unique windows',len(unique),flush=True)
        structures={}
        for i in range(0,len(unique),5000):
            part=unique[i:i+5000]
            structures.update(zip(part,fold_eterna(part)))
            print('folded',len(structures),round(time.time()-start,1),flush=True)
        folded=x[['site_index','local_position','sequence']].assign(fold=sequences.map(structures))
        check(folded.fold.str.len().eq(folded.sequence.str.len()).all(),'all fitted')
        f=IN/'window_folds.parquet'
        frame(f,folded)
        out=IN/'eterna.json'
        receipt=dict(anchors=len(ref),sequences=len(unique),sha256=sha(f),engine=sha(FA.EB/'eternafold'),parameter=sha(FA.ETERNA_PARAMS))
    elif action=='render':
        f=IN/'window_folds.parquet'
        pin(f,read(IN/'eterna.json')['sha256'])
        z=pd.read_parquet(f)
        match(z,x,['site_index','local_position','sequence'])
        bank=np.load(J/read(IN/'geometry.json')['bank']['path'],mmap_mode='r')
        refs=pd.read_parquet(PIC/'data/s11_structures_eterna.parquet').set_index('pair_id')
        for row in x.iloc[::1800].itertuples():
            i,arr=picture((row.site_index,row.parent_sequence,row.parent_local_position,refs.loc[row.pair_id,'parent_structure']))
            check(np.array_equal(arr,bank[i]),('parent image replay',i))
        print('parent image replay passed',flush=True)
        dest=IN/'window_pictures.npy'
        temp=IN/'window_pictures.partial'
        images=np.lib.format.open_memmap(temp,mode='w+',dtype=np.uint8,shape=(len(z),7,160,20))
        seen=set()
        jobs=list(z[['site_index','sequence','local_position','fold']].itertuples(index=False,name=None))
        with Pool(6) as pool:
            for i,arr in pool.imap_unordered(picture,jobs,chunksize=24):
                check(i not in seen,i)
                images[i]=arr
                seen.add(i)
                if len(seen)%10000==0: print(len(seen),time.time()-start,flush=True)
        check(len(seen)==len(z),'missing image')
        images.flush()
        del images
        temp.replace(dest)
        out=IN/'render.json'
        receipt=dict(count=len(z),bytes=dest.stat().st_size,sha256=sha(dest),source=sha(f),renderer=sha(Path(render.s3.__file__)))
    else: raise ValueError(action)
    receipt['seconds']=time.time()-start
    save(out,receipt)
    print(receipt,flush=True)
if __name__=='__main__': main(sys.argv[1])
