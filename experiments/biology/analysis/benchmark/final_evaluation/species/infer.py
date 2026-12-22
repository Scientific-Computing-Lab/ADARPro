"""One CPU run per reader on the complete-case roster. No animal outcomes."""
from common import *
from complete_inputs import COMPLETE
from datetime import datetime,timezone
import torch,readers
def run(kind):
    check(kind in ['sequence','picture'],'reader selection')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    design=read(D/'DESIGN.json')
    verify(design['sources'])
    check(design['counts']==COMPLETE and not design['opened_animal_outcomes'],'design')
    spec=read(pinned(S7,PIN))
    x=pd.read_parquet(D/'inputs.parquet')
    counts(x,COMPLETE)
    gapcheck(x)
    output=x[ID].copy()
    pic=kind=='picture'
    m,baseline=readers.install(pic,spec)
    fit=read(ROOT/design['model']['file'])
    def checked(path):
        return pinned(path,design['first_stage'][relative(path)])
    arms={}
    if pic:
        bank=np.load(BANK,mmap_mode='r',allow_pickle=False)
        for seed,slot in zip(spec['picture_seeds'],fit['picture_slots'],strict=True):
            p=R/'training_batch/jobs'/slot/'result'
            cfg=read(checked(p/'config.json'))
            check((cfg['seed'],cfg['context'],cfg['task']['outer'],cfg['task']['arm'])==(seed,'Artery','published','final_picture'),'slot')
            arms.setdefault('real_picture',[]).append((seed,checked(p/'best.pth')))
    else:
        for j,name in enumerate(ev.READERS[:2]):
            arms[name]=[(seed,checked(readers.CLONE/f'models/final_v2/seed{seed}/Artery'/spec['graph_local_modes'][j]/'best.pth')) for seed in spec['graph_local_seeds']]
    check(all(len(j)==5 for j in arms.values()),'seed counts')
    code=digest(D/'DESIGN.json')
    store(D/(kind+'.start.json'),dict(utc=datetime.now(timezone.utc).isoformat(),design=code,arms=list(arms)))
    for i,(name,items) in enumerate(arms.items()):
        files=[p for s,p in items]
        print('Start',name,datetime.now(timezone.utc).isoformat(),flush=True)
        if pic:
            scores=readers.pictures(x,bank,files,'final_picture',m,baseline,spec)
        else:
            scores=readers.sequence(x,files,i,m,baseline,spec)
        check(scores.shape==(5,len(x)) and np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1,'scores')
        part=x[ID].copy()
        for (seed,path),p in zip(items,scores,strict=True):part[f'{name}_{seed}']=p
        part[name]=ev.combine(scores)
        check(np.isfinite(part[name]).all(),'aggregate')
        same(output,part,ID)
        dst=D/(name+'.parquet')
        parquet(dst,part)
        store(D/(name+'.json'),dict(design=code,rows=len(x),file=dst.name,sha256=digest(dst),seeds=[s for s,_ in items],
                                     checkpoints=[relative(p) for _,p in items]))
        print('PASS',name,len(x),'rows, 5 seeds',datetime.now(timezone.utc).isoformat(),flush=True)
if __name__=='__main__':run(sys.argv[1])
