"""Check the released branch with aggregate tables and synthetic scores only."""
import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
CODE = HERE / 'analysis/benchmark'
sys.path.insert(0, str(CODE / 'final_evaluation'))
import evaluation as ev


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    for path in HERE.rglob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
    spec = CODE / 'checks/s7_freeze.json'
    registry = json.loads((CODE / 'final_evaluation/checked/candidate.json').read_text())
    ev.require(registry['s7'] == digest(spec), 'configuration mismatch')
    config = json.loads(spec.read_text())
    results = pd.read_csv(HERE / 'tables/human.csv')
    transfer = pd.read_csv(HERE / 'tables/species.csv')
    ev.require(set(registry['stages']) == set(ev.HUMAN), 'dataset roster')
    n = 0
    for t, stages in registry['stages'].items():
        expected = {'human','equal3','A','B','C'}
        if t == 'Artery':
            expected.add('transfer')
        ev.require(set(stages) == expected, t)
        for name, meta in stages.items():
            if name == 'transfer':
                target = transfer.loc[transfer.model == name]
            else:
                target = results.loc[(results.model == name) & (results.context == t)]
            ev.require(len(target) == (3 if name == 'transfer' else 1), name)
            np.testing.assert_allclose(target.threshold, meta['threshold'], atol=1e-14, rtol=0)
            if name == 'equal3':
                ev.require(meta['inputs'] == ev.READERS, name)
                continue
            path = HERE / meta['file']
            ev.require(digest(path) == meta['sha256'], str(path))
            d = json.loads(path.read_text())
            ev.require(d['threshold'] == meta['threshold'], name)
            if name == 'human':
                ev.require(d['raw'] == config['columns']['human'], 'input order')
            ev.require(len(d['raw']) == {'human':41, 'transfer':34}.get(name,27), name)
            # An unseen categorical value encodes as zeros for the entire family.
            # Build a separate reference matrix with both known and unknown values.
            x = {}
            vectors = []
            for col in d['raw']:
                if col not in d['vocabulary']:
                    x[col] = np.array([-0.25,0.0,0.25])
                    vectors.append(x[col])
            for col, options in d['vocabulary'].items():
                x[col] = [options[-1], options[0], '__unknown__']
                vectors.extend([[int(a == v) for a in x[col]] for v in options])
            z = (np.asarray(vectors).T - d['mean']) / d['scale']
            truth = expit(np.sum(z * d['coef'], axis=1) + d['intercept'])
            np.testing.assert_allclose(ev.predict(d, pd.DataFrame(x)), truth, atol=1e-12, rtol=0)
            n += 1
    ev.require(n == 21, 'fit count')
    print('Checked 21 fitted regressions and five equal-weight controls.')


if __name__ == '__main__':
    verify()
