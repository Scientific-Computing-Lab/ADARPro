"""Transcript-order, inclusive arm ends. All calculations use half-open genomic intervals internally."""
from design import *
import gzip,re,bisect
from collections import defaultdict
gtf=SHORT.parent/'data/references/gencode.v46.annotation.gtf.gz'
def extract():
    pairs=base('Combined').drop_duplicates('pair_id')
    groups=defaultdict(list)
    for r in pairs.itertuples():
        groups[r.chr1,r.strand].append((r.start1,r.end1+1,r.start2,r.end2+1,r.pair_id))
    for g in groups.values(): g.sort()
    starts={k:[a[0] for a in v] for k,v in groups.items()}
    use={}
    exons=defaultdict(list)
    n=0
    with gzip.open(gtf,'rt') as f:
        for line in f:
            if line.startswith('#'):continue
            n+=1
            c,_,kind,l,u,_,strand,_,attr=line.rstrip().split('\t',8)
            key=c,strand
            if kind not in ('transcript','exon') or key not in groups:continue
            tid=attr.split('transcript_id "',1)[1].split('"')[0]
            if kind=='transcript':
                a,b=int(l)-1,int(u)
                left=bisect.bisect_left(starts[key],a)
                z=[t for t in groups[key][left:bisect.bisect_right(starts[key],b)] if t[3]<=b]
                if z:use[tid]=(strand,z)
            elif tid in use: exons[tid].append((int(l)-1,int(u)))
    check(set(use)==set(exons),'GTF order')
    records=[]
    for tid,(s,items) in use.items():
        e=sorted(exons[tid])
        for a,b,c,d,p in items:
            for (_,i),(j,_) in zip(e,e[1:]):
                if (s=='+' and i<=a and b<=j) or (s=='-' and i<=c and d<=j):
                    early=j<=c if s=='+' else i>=b
                    dist=(j-d if s=='+' else a-i) if i<=a and d<=j else np.nan
                    records.append((p,tid,s,i,j,float(early),dist))
                    break
    v=pd.DataFrame(records,columns=['pair_id','transcript','strand','intron_start','intron_stop','earlier_intron','to_splice'])
    check(not v.duplicated(['pair_id','transcript']).any() and (v.to_splice.dropna()>=0).all(),'introns')
    v.to_csv(R/'transcripts.csv',index=False)
    h=v.groupby('pair_id').agg(earlier_intron=('earlier_intron','mean'),to_splice=('to_splice','median'),eligible=('transcript','size'),shared=('to_splice','count'))
    h.to_csv(R/'splicing.csv')
    save(R/'gtf.json',dict(path=str(gtf),sha256=sha256(gtf),records=n,spanning_transcripts=len(use),eligible_pair_transcripts=len(v),fields='chromosome type start end strand transcript_id',filter='same strand, spans both arms, first arm fully intronic'))
    print(h.describe())
if __name__=='__main__':extract()
