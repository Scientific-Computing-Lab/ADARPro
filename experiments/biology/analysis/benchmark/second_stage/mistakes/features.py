"""Create 14 annotation candidates from development sequence, structures and genomic annotations."""
from design import *
import prepare as src,pysam
from collections import defaultdict
from scipy.cluster.hierarchy import DisjointSet
from itertools import combinations
fa=Path(os.environ['HG38_FASTA'])
rev=lambda s:s.translate(str.maketrans('ACGT','TGCA'))[::-1]
s=src.functions(S14/'scripts/02b_same_orient.py',['load_alu','best_repeat'],['RMSK_COLUMNS','RMSK_USECOLS'])
mot=src.functions(S15/'scripts/p1m_motif_features.py',['pair_map','opposite'])
def matches(query,partner,others):
    words=[query[i:i+8] for i in range(len(query)-7)]
    check(all(set(w)<=set('ACGT') for w in words),'noncanonical')
    def hits(seq):
        v=rev(seq)
        return np.cumsum([0]+[int(w in v) for w in words])
    a=hits(partner)
    alt=np.stack([hits(w) for w in others]) if others else None
    def score(lo,hi):
        if alt is None or hi-lo<8:return np.nan,np.nan
        j=hi-7
        best=(alt[:,j]-alt[:,lo]).max()
        return best/(j-lo), (a[j]-a[lo]-best)/(j-lo)
    return score

def process(pair,group,reps,genome,links):
    p=pair.pair_id
    bounds=[(pair.start1,pair.end1+1),(pair.start2,pair.end2+1)]
    minus=pair.strand=='-'
    if minus:bounds.reverse()
    def seq(a,b):
        raw=genome.fetch(pair.chr1,a,b).upper()
        return rev(raw) if minus else raw
    arms=[seq(*g) for g in bounds]
    u=pair.sequence
    check('NNNNNNNNNN'.join(arms)==u,p,'hg38')
    left=len(arms[0]);right=left+10
    starts=[0,right]
    own=[s.best_repeat(reps,a,b-1) for a,b in bounds]
    check({z[0].strand for z in own}=={'+','-'},p)
    idx={i for r,i in own}
    scores=[];alts=[];margins=[];numbers=[]
    for j,(a,b) in enumerate(bounds):
        cand=reps[(reps.start<=b+5000)&(reps.end>=a-5000)&(reps.strand!=own[j][0].strand)&~reps.index.isin(idx)]
        others=[seq(r.start,r.end) for r in cand.itertuples()]
        for key in [own[j][1],*cand.index]:links[int(key)].add(p)
        sc=matches(arms[j],arms[1-j],others)
        strength,margin=sc(0,len(arms[j]))
        scores.append(sc);alts.append(strength);margins.append(margin);numbers.append(len(cand))
    mp=mot.pair_map(pair.structure)
    def side(i):return 0 if i<left else 1 if i>=right else -1
    check(all(side(i)>=0 for i in mp),'linker')
    cross={i for i,q in mp.items() if side(i)!=side(q)}
    frac=(len(mp)-len(cross))/len(mp) if mp else np.nan
    longest=current=0
    for i in range(left):
        current=(current+1 if i-1 in cross and mp[i-1]==mp[i]+1 else 1) if i in cross else 0
        longest=max(longest,current)
    ac=[[],[]];aa=[[],[]];contacts=[[],[]]
    for i,nt in enumerate(u):
        if i in cross:contacts[side(i)].append(i)
        if nt!='A':continue
        if i in cross:aa[side(i)].append(i)
        q,_=mot.opposite(i,mp,len(u))
        if q is not None and side(q)==1-side(i) and u[q]=='C':ac[side(i)].append(i)
    vals=[]
    for r in group.itertuples():
        t=r.parent_local_position
        j=side(t);offset=t-starts[j]
        check(t==r.fullpos and u[t]=='A' and r.coord==(bounds[j][1]-1-offset if minus else bounds[j][0]+offset),p,t)
        a=list(range(r.a0,r.a1+1))
        if r.b0>=0:
            b=list(range(r.b0,r.b1+1))
            order=[a,b] if r.first_arm=='target' else [b,a]
            indices=order[0]+[None]*10+order[1]
        else:indices=a
        check(''.join('N' if i is None else u[i] for i in indices)==r.sequence and indices[r.local_position]==t,p,t,'map')
        pm=mot.pair_map(r.structure)
        small={indices[i]:indices[q] for i,q in pm.items()}
        check(None not in small,p,'linker')
        before,after=mp.get(t),small.get(t)
        state=('absent' if before is None else 'lost') if after is None else ('gained' if before is None else 'retained' if before==after else 'changed')
        flank=[i for i in a if 0<abs(i-t)<=10 and side(i)==j]
        switches=np.mean([mp.get(i)!=small.get(i) for i in flank])
        def dist(l):return min((abs(t-i) for i in l),default=np.nan)
        diff=dist([i for i,q in small.items() if side(i)==j and side(q)==1-j])-dist(contacts[j])
        asym=sum(i in cross and side(i)==j for i in range(t-15,t))-sum(i in cross and side(i)==j for i in range(t+1,t+16))
        local=scores[j](max(0,offset-20),min(len(arms[j]),offset+21))[1]
        vals.append([r.pair_local_key,p,j,alts[j],alts[1-j],np.min(margins),local,frac,longest,asym,state,switches,diff,
                     sum(0<abs(t-i)<=30 for i in ac[j]),dist(i for i in aa[j] if i!=t)])
    return vals,[p,*alts,*numbers,*margins]

def build():
    check(len(pd.read_csv(R/'replay.csv'))==10,'replay')
    fields=['chr1','start1','end1','start2','end2','strand','sequence','structure']
    x=src.load(MASTER,ID+fields+['local_position','genomic_position_0based','source_split'],'PNAS site master','train and valid only')
    cr.check_development(x);cr.check_pair_folds(x)
    f=src.load(S14/'results/s14_master.parquet',['example_id','pair_local_key','parent_local_position','sequence','structure','local_position','a0','a1','b0','b1','first_arm','arm_order','editing_index'],'S14 01_build_master.py','all development crops')
    f=align(f,x.example_id)
    check(same(f.pair_local_key,x.pair_local_key),'keys')
    f[['example_id','editing_index','arm_order']].to_parquet(R/'diagnostic.parquet',index=False)
    f=f.drop(columns=['editing_index','arm_order','example_id']).assign(pair_id=x.pair_id,fullpos=x.local_position,coord=x.genomic_position_0based).drop_duplicates()
    check(len(f)==46133 and f.pair_local_key.is_unique,'sites')
    pairs=x[['pair_id','development_fold']+fields].drop_duplicates()
    check(len(pairs)==705,'pairs')
    g=f.groupby('pair_id')
    rmsk=src.pin(SHORT.parent/'data/references/rmsk_hg38.txt.gz')
    alu=s.load_alu(rmsk)
    reps=dict(iter(alu.groupby('chromosome',observed=True)))
    src.sources.append(dict(path=str(rmsk),rows=len(alu),fields=','.join(s.RMSK_COLUMNS),source='RepeatMasker',population='hg38 SINE/Alu'))
    genome=pysam.FastaFile(str(fa))
    src.sources.append(dict(path=str(fa),rows=len(genome.references),fields='chromosome,start,stop,sequence',source='indexed hg38 FASTA',population='reference contigs, development arms and alternatives only'))
    src.pin(Path(str(fa)+'.fai'))
    links=defaultdict(set)
    vals=[];pairvalues=[]
    for pair in pairs.itertuples():
        v,w=process(pair,g.get_group(pair.pair_id),reps[pair.chr1],genome,links)
        vals+=v;pairvalues.append(w)
    pd.DataFrame(pairvalues,columns=['pair_id','alt0','alt1','count0','count1','margin0','margin1']).to_csv(R/'alternatives.csv',index=False)
    tab=pd.DataFrame(vals,columns=['pair_local_key','pair_id','arm']+new[:12])
    tab=tab.merge(pd.read_csv(R/'splicing.csv'),on='pair_id',how='left',validate='many_to_one')
    check(len(tab)==46133 and tab.pair_local_key.is_unique,'coverage')
    tab.to_parquet(R/'candidates.parquet',index=False)
    groups=DisjointSet(pairs.pair_id)
    for v in links.values():
        for a,b in combinations(sorted(v),2):groups.merge(a,b)
    # Include previously documented physical/competitor links as well.
    hist=src.pin(SHORT/'ideas/pair_residual/g1_support_pairs.csv')
    h=pd.read_csv(hist,usecols=['pair_id','linkage_group_id'])
    src.sources.append(dict(path=str(hist),rows=len(h),fields='pair_id,linkage_group_id',source='check_g1_support.py',population='four tissue development pairs, linkage only'))
    for _,v in h.groupby('linkage_group_id'):
        for a,b in combinations(v.pair_id,2):groups.merge(a,b)
    l=pairs[['pair_id','development_fold']].copy()
    l['group']=l.pair_id.map(lambda i:min(groups.subset(i)))
    l['exclude']=l.groupby('group').development_fold.transform('nunique')>1
    l.to_csv(R/'groups.csv',index=False)
    print('cross-fold groups and pairs',l[l.exclude].group.nunique(),l.exclude.sum())
    pd.DataFrame(src.sources).to_csv(R/'sources.csv',index=False)
    save(R/'source_pins.json',src.inputs_used)
    print(tab[new].describe(include='all').T.to_string())
if __name__=='__main__':build()
