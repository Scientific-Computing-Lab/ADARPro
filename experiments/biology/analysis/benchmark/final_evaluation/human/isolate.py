"""Read only specified input column pages. Never pass the archive itself to Arrow."""
from base import *
import io,struct,pyarrow.parquet as pq
FIELDS=['context','pair_id','sequence','structure','structure_carried','local_position']
PARENT=['tissue','row_in_ctx','pair_id','parent_sequence','parent_structure','parent_local_position']
def projection(file,columns):
    # PyArrow normally fetches the last 64 KiB, which could contain payload.
    # Read only the footer, then transfer allowlisted column chunks to a zero-filled copy.
    n=file.stat().st_size
    with file.open('rb',buffering=0) as f:
        f.seek(-8,2)
        size,magic=struct.unpack('<I4s',f.read(8))
        start=n-size-8
        check(magic==b'PAR1' and 4<start<n and n<2**30,'footer')
        f.seek(start)
        buf=bytearray(n)
        buf[:4]=magic
        buf[start:]=f.read(size+8)
        meta=pq.read_metadata(io.BytesIO(buf))
        check(len(set(meta.schema.names))==meta.num_columns and set(columns)<=set(meta.schema.names),'schema')
        regions=[]
        for i in range(meta.num_row_groups):
            for j in range(meta.num_columns):
                z=meta.row_group(i).column(j)
                lo=z.dictionary_page_offset if z.has_dictionary_page else z.data_page_offset
                hi=lo+z.total_compressed_size
                check(4<=lo<hi<=start and not z.file_path,'external column or bounds')
                regions.append((lo,hi,z.path_in_schema))
        regions.sort()
        check(all(a[1]<=b[0] for a,b in zip(regions,regions[1:])),'overlap')
        chunks=[]
        for lo,hi,key in regions:
            if key in columns:
                f.seek(lo)
                raw=f.read(hi-lo)
                check(len(raw)==hi-lo,'short read')
                buf[lo:hi]=raw
                chunks.append([key,lo,hi,hashlib.sha256(raw).hexdigest()])
        check(len(chunks)==len(columns)*meta.num_row_groups,'missing input')
    tbl=pq.ParquetFile(io.BytesIO(buf)).read(columns=columns,use_threads=False)
    x=tbl.to_pandas(ignore_metadata=True)
    check(list(x)==columns and not x.isna().any().any(),'input fields')
    return x,dict(file=str(file.relative_to(ROOT)),columns=columns,pages=chunks)
if __name__=='__main__':
    data=[]; receipt={}
    for t,(n,k) in T.items():
        x,receipt[t]=projection(SC/f'final_locked/test_short_refold/{t}.parquet',FIELDS)
        check(len(x)==n and x.pair_id.nunique()==k and x.context.eq(t).all(),t)
        x['row_index']=np.arange(n)
        data.append(x)
    x=pd.concat(data,ignore_index=True)
    u,receipt['parents']=projection(SC/'s15_addin/results/C1a_test_sites.parquet',PARENT)
    u=u.rename(columns={'tissue':'context','row_in_ctx':'row_index'})
    check(len(u)==14933 and not u.duplicated(['context','row_index']).any(),'parent count')
    x=x.merge(u,on=['context','row_index','pair_id'],how='left',validate='one_to_one')
    check(x.parent_sequence.isna().eq(x.context.eq('Combined')).all(),'parent match')
    dev=pd.read_parquet(permitted(MASTER),columns=['pair_id','sequence','structure','source_split'])
    check(set(dev.source_split)=={'train','valid'} and dev.pair_id.nunique()==705,'development')
    check(set(x.pair_id)==set(x[x.context=='Combined'].pair_id) and not set(dev.pair_id)&set(x.pair_id),'pair split')
    bed=pd.read_parquet(permitted(BED))
    check(len(bed)==905,'BED')
    lookup=bed[~bed.sequence.isin(dev.sequence)].drop_duplicates('sequence').sequence.tolist()
    check(set(u.parent_sequence)<=set(lookup),'sequence exclusion')
    check(u.groupby('pair_id').parent_sequence.nunique().eq(1).all(),'parent sequence')
    check(u.groupby('pair_id').parent_structure.nunique().eq(1).all(),'parent structure')
    known=u.drop_duplicates('pair_id').set_index('pair_id')
    parents=[]
    for pair,g in x.groupby('pair_id'):
        if pair in known.index:
            s=known.loc[pair,'parent_sequence']
            st=known.loc[pair,'parent_structure']
        else:
            parts={a for seq in g.sequence for a in seq.split('N'*10) if len(a)>=25}
            matches=[s for s in lookup if all(a in s for a in parts)]
            check(len(matches)==1,('parent candidates',pair,len(matches)))
            s=matches[0]; st=None
        parents.append(dict(pair_id=pair,sequence=s,structure=st))
    z=pd.DataFrame(parents)
    check(z.sequence.is_unique and len(z)==179,'parent uniqueness')
    print('Input-only observations',len(x),'parents',len(z),'known folds',z.structure.notna().sum())
    receipt.update(windows=save('isolated.parquet',x),parent_table=save('parents.parquet',z))
    write(D/'projection.json',receipt)
