"""Independent preflight on canonical validation-only batches, separate from all-row score caches."""
from replay import *
from multiprocessing import Pool

def one(specification):
    t,name,mode,seed=specification
    x=canonical(t)
    x=x[x.source_split.eq('valid')].reset_index(drop=True)
    folder=A/f'models/final_v2/seed{seed}'/t/mode
    saved=pd.read_parquet(folder/'validation_predictions.parquet').set_index('example_id').loc[x.example_id].reset_index()
    match(x,saved,ID)
    saved_model=fg.load_final(folder,mode,t,torch.device('cpu'))
    examples=(fg.build_graphs(x,fg.upstream_modules(A)) if name=='graph' else fg.canonical_window_examples(x,partner_lane='opposite'))
    model=gap.model_for_mode(mode,torch.device('cpu'))
    model.load_state_dict(saved_model['model_state'])
    prob,y=gap.predict_binary(model,gap.DataLoader(examples,batch_size=256,shuffle=False),torch.device('cpu'))
    check(np.array_equal(y,x.label),'valid labels')
    error=float(np.max(np.abs(saved.probability.to_numpy()-prob)))
    changes=int(np.sum((prob>=saved_model['best']['threshold'])!=saved.prediction.to_numpy()))
    check(error<=1e-5 and not changes,(specification,error,changes))
    result=dict(context=t,mode=mode,seed=seed,n=len(x),error=error,changes=changes)
    print(result,flush=True)
    return result
if __name__=='__main__':
    with Pool(12) as pool:
        data=pool.map(one,[(t,n,m,s) for t in T for n,m in zip(['graph','cnn'],spec['graph_local_modes']) for s in spec['graph_local_seeds']],chunksize=1)
    save(IN/'validation.json',data)
