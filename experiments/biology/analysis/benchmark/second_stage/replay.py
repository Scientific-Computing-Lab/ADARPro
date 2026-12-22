"""Recreate both published development references before evaluating any additions."""
from common import *
import fit_tissues as ft
from fit_tissues import gap

def replay(t):
    start=time.monotonic()
    ft.OUTPUT=inputs(t)
    dest=OUT/t
    dest.mkdir(exist_ok=True)
    prev=ft.OUTPUT/'fits'/t
    frozen=read(prev/'provenance.json')['input_sha256']
    canonical,gaps,scores,hashes=ft.baseline_inputs(t)
    cr.check_pair_folds(canonical)
    check((len(canonical),canonical.pair_id.nunique())==SIZE[t],t)
    path=PNAS/f'experiments/runs/step11/seed_curve/{t}/all_runs/predictor/oof_predictions.parquet'
    hashes[str(path.relative_to(PNAS))]=sha256(path)
    expected={'baseline':pd.read_parquet(path),'picture':pd.read_parquet(prev/'oof_predictions.parquet').query("arm=='real_picture'")}
    arm=next(iter(cr.ARMS))
    receipts={}
    pred={k:[] for k in expected}
    for k in FOLDS:
        tab=ft.make_stage_table(canonical,gaps,scores,t,k)
        tab['real_picture'],hashes[f'{arm}/fold_{k}']=ft.picture_score(canonical,t,arm,k)
        receipt=ft.OUTPUT/f'picture_scores/{t}/{arm}/fold_{k}_receipt.json'
        receipts[str(receipt)]=sha256(receipt)
        tab.to_parquet(dest/f'base_{k}.parquet',index=False)
        for ref in expected:
            cols=gap.ARMS['gap']+(['real_picture'] if ref=='picture' else [])
            p,_=gap.fit_arm(tab,cols,k,PNAS_SEEDS[0])
            pred[ref].append(p)
    for key,digest in hashes.items():
        check(digest==frozen[key],key,'hash')
    replay={ref:ft.check_reference(pd.concat(pred[ref]),expected[ref]) for ref in expected}
    receipts.update({str(prev/n):sha256(prev/n) for n in ['oof_predictions.parquet','provenance.json','metrics.csv']})
    receipts.update({str(PNAS/key if not key.startswith(arm) else ft.OUTPUT/f'picture_scores/{t}/{key}.parquet'):v for key,v in hashes.items()})
    save(dest/'input_hashes.json',receipts)
    print(t,replay,flush=True)
    return dict(context=t,rows=len(canonical),pairs=len(gaps),seconds=time.monotonic()-start,**replay)
if __name__=='__main__':
    table=pd.DataFrame(pool(replay,CONTEXTS))
    table.to_csv(OUT/'replay.csv',index=False)
