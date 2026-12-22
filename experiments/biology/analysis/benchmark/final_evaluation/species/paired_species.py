"""Paired readout from supplied frames. No access to outcome files."""
from common import *
from complete_inputs import COMPLETE
def matched(elig,pred,observed,refs,design):
    counts(elig,FULL)
    check(elig.eligible.dtype==bool and elig.example_id.is_unique,'eligibility')
    sub=elig[elig.eligible].reset_index(drop=True)
    counts(sub,COMPLETE)
    counts(pred,COMPLETE)
    same(sub,pred,ID)
    check(pred.probability.between(0,1).all(),'prediction range')
    check(pred.threshold.eq(design['threshold']).all() and np.array_equal(pred.prediction,pred.probability>=pred.threshold),'threshold or call')
    counts(observed,FULL)
    same(elig,observed,KEY+['region_id','molecule_key','local_position'])
    check(set(observed.label)=={0,1},'classes')
    same(elig,refs,['species','line_no'])
    out={}
    for sp,n in COMPLETE.items():
        rows=elig.species.eq(sp)&elig.eligible
        y=observed.loc[rows,'label'].to_numpy()
        t=pred[pred.species.eq(sp)].reset_index(drop=True)
        base=pd.DataFrame(dict(example_id=t.example_id,context=sp,pair_id=t.region_id,pair_local_key=t.line_no,label=y))
        models={'transfer':ev.scored(base,t.probability,design['threshold'])}
        for k in ['artery_reference','own_reference']:
            q=design['comparators'][sp][k]
            models[k]=ev.scored(base,refs.loc[rows,q['column']].to_numpy(),q['threshold'])
        check(len(base)==n and base.pair_id.nunique()==design['regions'][sp],'matched regions')
        out[sp]=models
    return out

def analyse(groups):
    # The original evaluation module expects full historical sizes. Supply the
    # approved matched counts to an isolated module instance, leaving files intact.
    import importlib.util
    spec=importlib.util.spec_from_file_location('matched_evaluation',E/'evaluation.py')
    engine=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    check(engine.ANIMAL==FULL and engine.TRANSFER==[('transfer','artery_reference'),('transfer','own_reference')],'protocol')
    engine.ANIMAL=dict(COMPLETE)
    return engine.analyse(groups,animal=True)
