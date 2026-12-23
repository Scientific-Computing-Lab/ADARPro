"""Synthetic tests of within-duplex ranking, weighting and paired intervals."""
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import within_auc as a

CONTEXTS = {"Artery": (4792, 151), "Brain": (4566, 148), "Liver": (4150, 130),
            "MuscleSkeletal": (1425, 140), "Combined": (4864, 179)}
UNION = 179


def fixture(groups, t="Artery"):
    rows = []
    for i, (y, p) in enumerate(groups):
        for j, (label, score) in enumerate(zip(y, p, strict=True)):
            rows.append((f"{i}-{j}", t, f"d{i}", f"key{j}", label, score))
    return pd.DataFrame(rows, columns=a.COLUMNS)


def expected(x):
    return dict(n=len(x), clusters=x.pair_id.nunique(), positives=int(x.label.sum()),
                auroc=roc_auc_score(x.label, x.probability))


def merged(items):
    x = fixture(items)
    return a.match(x, x.assign(probability=1-x.probability))


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.x = fixture([([1,0],[1.,0.]), ([1,1,1,0,0],[0.,0.,0.,1.,1.])])
        self.ref = expected(self.x)

    def test_correct_reversed_tied(self):
        y = np.array([0,1,0,1])
        for p, truth in ((y,1.), (1-y,0.), (y*0,.5)):
            self.assertEqual(a.auc(y,p), truth)

    def test_exhaustive_pairs(self):
        rng = np.random.default_rng(42)
        for n in range(2,18):
            y = rng.permutation(np.arange(n)%2)
            s = rng.integers(0,4,n)
            brute = [float(h > l) + .5*(h == l) for h in s[y==1] for l in s[y==0]]
            self.assertAlmostEqual(a.auc(y,s), np.mean(brute))

    def test_strong_pooled_chance_within(self):
        x = merged([([1]+[0]*9,[.1]*10), ([0]+[1]*9,[.9]*10)])
        self.assertAlmostEqual(roc_auc_score(x.label,x.human), .9)
        g,_ = a.summarize(x,"Artery")
        np.testing.assert_equal(g.human.to_numpy(), [.5,.5])

    def test_single_class_coverage(self):
        x = merged([([1,1],[.1,.2]), ([0],[.9]), ([0,1],[.1,.2])])
        _,c = a.summarize(x,"Artery")
        self.assertEqual([c[k] for k in ("eligible","high_only","low_only","excluded_high",
                                         "excluded_low","included_high","included_low","comparisons")],
                         [1,1,1,2,1,1,1,1])
        with self.assertRaisesRegex(ValueError,"no eligible"):
            a.summarize(x.iloc[:3],"Artery")

    def test_matching_and_reordering(self):
        z = a.match(self.x, self.x.iloc[::-1])
        np.testing.assert_equal(z.human.to_numpy(),z.AdarEdit.to_numpy())
        for col in a.KEYS:
            b = self.x.copy()
            b.loc[0,col] = 0 if col == "label" else "other"
            with self.subTest(col=col), self.assertRaises(ValueError):
                a.match(self.x,b)
        with self.assertRaises(ValueError):
            a.match(self.x,self.x.iloc[1:])

    def test_bad_records(self):
        for col, bad in [("example_id","0-1"),("context","Brain"),("label",2),("label",None),
                         ("pair_id",None),("pair_local_key",None),("probability",np.nan),
                         ("probability",np.inf),("probability",-.01),("probability",1.001)]:
            b = self.x.copy()
            b.loc[0,col] = bad
            with self.subTest(col=col,bad=bad), self.assertRaises(ValueError):
                a.validate(b,"Artery",self.ref)

    def test_reference_mismatch(self):
        for col in self.ref:
            with self.subTest(col=col), self.assertRaises(ValueError):
                a.validate(self.x,"Artery",dict(self.ref, **{col:self.ref[col]+1e-7 if col=="auroc" else 0}))

    def test_weights_and_multiplicity(self):
        g,c = a.summarize(a.match(self.x,self.x),"Artery")
        self.assertEqual(c["comparisons"], 7)
        for scheme,truth in zip(a.SCHEMES, ([.5,2/3],[1/7,2/8])):
            z = a.estimate(g,["d0","d1","d2"],np.array([[1,1,1],[2,1,0]]),scheme)
            np.testing.assert_allclose(z[:,0],truth)
            with self.assertRaisesRegex(ValueError,"empty bootstrap"):
                a.estimate(g,["d0","d1","d2"],np.array([[0,0,3]]),scheme)

    def test_same_draws(self):
        w = a.draws(3,4,42)
        direct = np.random.default_rng(42).integers(3,size=(4,3))
        np.testing.assert_array_equal(w[0],np.ones(3))
        np.testing.assert_array_equal(w[1:],[np.bincount(v,minlength=3) for v in direct])

    def test_paired_percentiles_without_point(self):
        z = np.array([[0,1,-1],[.3,.1,.2],[.6,.2,.4]])
        r = a.row("equal_duplex","Artery",z)
        np.testing.assert_allclose([r["delta_pp"],r["lower95_pp"],r["upper95_pp"]],[-100,20.5,39.5])
        z[0,2] = 1
        with self.assertRaises(ValueError):
            a.row("equal_duplex","Artery",z)

    def test_shared_draws_and_id_order(self):
        # Opposite contrasts cancel on every draw only when IDs and draws match.
        tables = {}
        for i, t in enumerate(CONTEXTS):
            x = fixture([([1,0],[1,0]),([1,0],[0,1]),([1,0],[.5,.5])],t)
            if i % 2:
                x = x.iloc[::-1].assign(probability=lambda v: 1-v.probability)
            if t == "Combined":
                x = x.assign(probability=.5)
            tables[t] = a.match(x,x.assign(probability=1-x.probability))
        _, results = a.compare(tables,3)
        for r in results:
            if r["context"].startswith("mean"):
                np.testing.assert_allclose([r["delta_pp"],r["lower95_pp"],r["upper95_pp"]],0,atol=1e-12)
            elif r["context"] != "Combined":
                self.assertLess(r["lower95_pp"],0)
                self.assertGreater(r["upper95_pp"],0)

    def test_full_design(self):
        tables = {}
        for t,(_,k) in CONTEXTS.items():
            x = fixture([([1,0],[0,1] if t=="Combined" else [1,0])]*k,t)
            tables[t] = a.match(x,x.assign(probability=1-x.probability))
        with self.assertRaisesRegex(ValueError,"union size"):
            a.compare(tables, UNION-1)
        coverage,rows = a.compare(tables, UNION)
        self.assertEqual((len(coverage),len(rows)),(5,14))
        self.assertEqual({r["context"] for r in rows}, set(CONTEXTS) | {"mean4","mean5"})
        for row in rows:
            delta = {"mean5":60,"Combined":-100}.get(row["context"],100)
            np.testing.assert_allclose([row[k] for k in ("delta_pp","lower95_pp","upper95_pp")],delta)


if __name__ == "__main__":
    unittest.main()
