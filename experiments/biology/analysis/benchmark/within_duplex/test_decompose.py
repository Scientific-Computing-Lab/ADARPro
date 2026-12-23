"""Direct enumeration on synthetic scores only."""
import random
import unittest
from fractions import Fraction as F
from decompose import KINDS, count, partition, unique


def enumerate_pairs(groups):
    # One list of high scores and one list of low scores per duplex.
    pairs = {k:[] for k in KINDS}
    for i,(high,_) in enumerate(groups):
        for j,(_,low) in enumerate(groups):
            for h in high:
                for l in low:
                    credit = 2 if h>l else 1 if h==l else 0
                    pairs["within" if i==j else "between"].append(credit)
                    pairs["pooled"].append(credit)
    return pairs


class Synthetic(unittest.TestCase):
    def exact(self, groups):
        pairs = enumerate_pairs(groups)
        expected = {k:F(sum(v),2*len(v)) for k,v in pairs.items()}
        # Imitate CSV storage as binary64 round-trip text.
        x = partition(len(pairs["pooled"]), len(pairs["within"]),
                      str(float(expected["pooled"])), str(float(expected["within"])))
        self.assertEqual(x[0], expected)
        self.assertEqual(x[1], {k:sum(v) for k,v in pairs.items()})
        return expected

    def test_reversed(self):
        r = self.exact([([0],[2]), ([1],[3,4])])
        self.assertEqual(set(r.values()), {0})

    def test_tied(self):
        r = self.exact([([2,2],[2]), ([2],[2])])
        self.assertEqual(set(r.values()), {F(1,2)})

    def test_unequal_weights(self):
        r = self.exact([([1],[0]), ([0,0,0],[1,1])])
        self.assertEqual(r["within"], F(1,7))
        self.assertEqual(r["between"], F(1,2))

    def test_single_class_groups(self):
        r = self.exact([([1],[0]), ([0],[]), ([],[1])])
        self.assertEqual(r["within"], 1)
        self.assertEqual(r["between"], F(1,3))

    def test_random_mixed(self):
        rng = random.Random(125)
        for _ in range(100):
            groups = [([3],[4]), ([5],[0])]
            for i in range(8):
                groups.append((rng.choices(range(6), k=rng.randrange(6)),
                               rng.choices(range(6), k=rng.randrange(6))))
            self.exact(groups)

    def test_reject_wrong_denominators_or_precision(self):
        for args in [(4,4,1,1), (4,0,1,1), (10,3,"0.3333","0.5"), (10,4,"0.1",1),
                     (10,1,1,"0.5"), (10,5,"0.6","0.6667")]:
            with self.subTest(case=args), self.assertRaises(ValueError):
                partition(*args)

    def test_bad_rows(self):
        for rows in [[],[dict(context="A")]*2]:
            with self.assertRaises(ValueError):
                unique(rows, context="A")
        for v in ("2.01","-1"):
            with self.assertRaises(ValueError):
                count(v)


if __name__ == "__main__":
    unittest.main(verbosity=2)
