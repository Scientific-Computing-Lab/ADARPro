"""Synthetic experiments only. No fixtures on disk."""
import unittest
import numpy as np
import pandas as pd
import evaluation as e

def synthetic(t):
    ids = np.arange(120)
    x = pd.DataFrame(dict(context=t,example_id=ids,pair_id=ids//6,pair_local_key=ids,label=ids%2))
    return e.scored(x,np.tile([.1,.2,.5,.5,.8,.9],20),.5)

class Tests(unittest.TestCase):
    def test_alignment(self):
        a = synthetic('X')
        self.assertTrue(e.align(a,a.iloc[::-1]).equals(a))
        for b in (a.iloc[:-1],a.assign(label=1-a.label),a.assign(pair_id=1),a.assign(example_id=1),
                  a.assign(pair_local_key=np.nan)):
            with self.assertRaises(ValueError):
                e.align(a,b)

    def test_scores(self):
        a = synthetic('X')
        self.assertTrue(a.prediction[a.probability.eq(.5)].eq(1).all())
        for b in (a.assign(threshold=.7),a.assign(probability=np.nan),a.assign(prediction=0),
                  a.assign(probability=1.01),a.assign(label=1)):
            with self.assertRaises(ValueError):
                e.validate(b,'X')
        with self.assertRaises(ValueError):
            e.combine(np.zeros((4,10)))

    def test_cluster_weights_and_ties(self):
        a = synthetic('X')
        a.loc[:5,'probability'] = .5
        a.loc[:5,'prediction'] = 1
        ids = np.unique(a.pair_id)
        fn = e.engine()
        w = e.resamples(ids,15,np.random.default_rng(98))
        v = e.metrics(fn,a,ids,w)
        for i,weights in enumerate(w):
            z = a.loc[a.index.repeat(weights[a.pair_id])]
            np.testing.assert_allclose(v[i],e.standard(z.label,z.probability,z.prediction),atol=1e-12,rtol=0)
        w[2,2] += 1
        with self.assertRaises(ValueError):
            e.metrics(fn,a,ids,w)

    def test_complete_cases(self):
        for animal,design,contrasts in [(True,e.ANIMAL,e.TRANSFER),(False,e.HUMAN,e.CONTRASTS)]:
            groups = {t:{m:synthetic(t) for c in contrasts for m in c} for t in design}
            with self.assertRaises(ValueError):
                e.analyse(groups,animal)
            _,paired,_ = e.analyse(groups,animal,dry=True)
            self.assertTrue((paired[['lo','hi','difference']]==0).all().all())
            groups[next(iter(groups))].pop(contrasts[0][0])
            with self.assertRaises(ValueError):
                e.analyse(groups,animal,dry=True,n=5)

if __name__=='__main__':
    unittest.main(verbosity=2)
