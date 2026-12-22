"""Replay the original Artery outer-fold reader on its entire assessment fold."""
from lib import *
import torch,runpy
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
sys.path.insert(0,str(I))
import score_tissues as st
d=runpy.run_path(str(st.DIAGNOSTIC))
sys.path.insert(0,str(PIC/'c_code/src'))
from adarpro.models import arch_spec as arch, multitask_oof as m
arch.PICTURE_INPUTS+=tuple(k for k in st.ARMS.values() if k not in arch.PICTURE_INPUTS)
arm=spec['picture_mode']
x,bank,gaps=st.load_inputs('Artery',arm,d)
with torch.inference_mode():
    model,digest,ref=st.model_for_fold('Artery',arm,0,1,x,d,m,arch)
    model.to(memory_format=torch.channels_last)
    idx=np.flatnonzero(x.development_fold.eq(0).to_numpy())
    p=st.score_positions(model,bank,gaps,idx,d,m,128)
    err,changes=st.check_replay(p,ref)
    check(changes==0 and err<=1e-5, (err,changes))
    print(len(idx),digest,err,changes)
    save(IN/'picture_replay.json',dict(rows=len(idx),sha256=digest,max_abs=float(err),changes=int(changes)))
