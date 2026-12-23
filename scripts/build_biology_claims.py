"""Generate the current article's numerical results using aggregate tables only."""
import argparse
import csv
import io
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper'
EXPERIMENT = ROOT / 'experiments/biology'
TABLES = EXPERIMENT / 'tables'
claims = {}
contexts = ('Artery', 'Brain', 'Liver', 'MuscleSkeletal', 'Combined')
species = ('Octopus', 'Ptychodera', 'Strongylocentrotus')
scores = ('auroc', 'f1')


def load(name):
    with (TABLES / (name + '.csv')).open() as stream:
        return list(csv.DictReader(stream))


def one(table, **where):
    row, = [r for r in load(table) if all(r[k] == v for k, v in where.items())]
    return row


def add(key, value, source, selector, fmt='.2f'):
    if key in claims or not key.isalpha():
        raise ValueError(key)
    claims[key] = (value, format(value, fmt), source, selector)


def limits(prefix, values, source, selector, fmt='.2f'):
    if len(values) != len(contexts):
        raise ValueError(prefix)
    for fn in (min, max):
        add(prefix + fn.__name__.title(), fn(values), source, selector + ' ' + fn.__name__, fmt)


def contrast(prefix, table, **where):
    row = one(table, **where)
    fields = ('change', 'lower', 'upper') if table == 'distances' else ('difference', 'lo', 'hi')
    for suffix, field in zip(('', 'Low', 'High'), fields):
        add(prefix + suffix, 100 * float(row[field]), table, f'{where} {field} x100')


def benchmark():
    for role in ('development', 'test'):
        r = one('benchmark', split=role)
        for field, suffix in [('distinct_sites', 'Sites'), ('duplexes', 'Pairs'), ('observations', 'Rows')]:
            add(role.title() + suffix, int(r[field]), 'benchmark', role + ' ' + field, ',d')
    for t in contexts:
        row = one('training', Dataset=t)
        for k in ('train', 'validation', 'test', 'benchmark_total', 'eligible_neural_training'):
            add(t + k.title().replace('_', ''), int(row[k]), 'training', t + ' ' + k, ',d')
        if sum(int(row[k]) for k in ('train','validation','test')) != int(row['benchmark_total']):
            raise ValueError(t)
    for name, col in [('AllObservations', 'benchmark_total'), ('Eligible', 'eligible_neural_training')]:
        add(name, sum(int(r[col]) for r in load('training')), 'training', 'sum ' + col, ',d')


def development():
    for m in scores:
        label = 'AUROC' if m == 'auroc' else 'FOne'
        values = []
        for t in contexts:
            path = ROOT / 'experiments/runs/step11/seed_curve' / t / 'd_avg.csv'
            with path.open() as f:
                r, = [r for r in csv.DictReader(f) if r['model'] == 'predictor' and r['metric'] == m]
            values.append(100 * float(r['median']))
        limits('Seeds' + label, values, 'experiments/runs/step11/seed_curve/*/d_avg.csv', m + ' median x100')
        for ref, prefix in [('baseline', 'Picture'), ('shuffled_picture', 'Spatial')]:
            rows = [one('picture_combined' if t == 'Combined' else 'picture_tissues',
                        tissue=t, reference=ref, metric=m) for t in contexts]
            if min(float(r['lower']) for r in rows) <= 0:
                raise ValueError('Check picture interval claims')
            limits(prefix + label, [100 * float(r['difference']) for r in rows],
                   'picture_tissues + picture_combined', ref + ' ' + m + ' difference x100')
        for name, group in [('Spacing','spacing'), ('Neighbor','neighbor_after_spacing'),
                            ('Features','other_annotations')]:
            contrast(name + label, 'distances', endpoint='mean', metric=m, contrast=group)
    contrast('Within', 'distances', endpoint='mean', metric='within_auc', contrast='neighbor_after_spacing')
    for call in ('FP','TN'):
        rows = [one('patterns', context=t, kind='all', call=call) for t in contexts]
        add('Upstream' + call, 100 * sum(int(r['previous_UA']) for r in rows) / sum(int(r['n']) for r in rows),
            'patterns', call + ' pooled preceding UA percent', '.1f')


def human():
    for m, label in zip(scores, ('AUROC','FOne')):
        for model, name in [('AdarEdit','Reference'),('human','Final')]:
            values = [float(one('human', context=t, model=model)[m]) for t in contexts]
            limits(name + label, values, 'human', model + ' ' + m, '.4f')
        for ref, name in [('AdarEdit','Gain'), ('equal3','Fitted')]:
            contrast(name + label, 'human_paired', context='mean', metric=m, model='human', reference=ref)
        for model in 'ABC':
            value = float(one('human', context='mean', model=model)[m])
            add('Window' + model + label, value, 'human', model + ' mean ' + m, '.4f')
        r = one('human_paired', context='mean', metric=m, model='C', reference='A')
        add('Deficit' + label, -100 * float(r['difference']), 'human_paired', 'A minus C ' + m + ' x100')

    def total(model, column='errors'):
        return sum(int(float(one('human', context=t, model=model)[column])) for t in contexts)

    a, b = total('AdarEdit'), total('human')
    if total('human', 'n') != claims['TestRows'][0]:
        raise ValueError('Human coverage')
    for name, value, label in [('BaseErrors', a, 'AdarEdit'), ('FinalErrors', b, 'human'),
                               ('Recovered', total('B') - total('C'), 'B minus C'),
                               ('Extra', total('B') - total('A'), 'B minus A')]:
        add(name, value, 'human', label + ' total errors', ',d')
    for kind in ('fp','fn'):
        add('Fewer' + kind.upper(), total('AdarEdit', kind) - total('human', kind), 'human',
            'AdarEdit minus human ' + kind, ',d')
    for name, fmt in [('Decrease', '.1f'), ('Headline', '.0f')]:
        add(name, 100 * (a - b) / a, 'human', 'relative reduction in total errors x100', fmt)


def transfer():
    for t in species:
        r = one('species', context=t, model='transfer')
        for col in ('n','clusters'):
            add(t + col.title(), int(r[col]), 'species', t + ' ' + col, ',d')
        for model, label in [('transfer','Final'),('artery_reference','Artery'),('own_reference','Own')]:
            row = one('species', context=t, model=model)
            if row['n'] != r['n'] or row['clusters'] != r['clusters']:
                raise ValueError('Species coverage')
            add(t + label, float(row['auroc']), 'species', t + ' ' + model + ' auroc', '.4f')
            if model != 'transfer':
                contrast(t + label + 'Gain', 'species_paired', context=t, model='transfer',
                         reference=model, metric='auroc')
    add('Matched', sum(claims[t + 'N'][0] for t in species), 'species', 'total matched sites', ',d')


def within_duplex():
    """Keep final model comparisons separate from the development BioWithin contrast."""
    coverage = load('within_duplex_coverage')
    if sorted(r['context'] for r in coverage) != sorted(contexts):
        raise ValueError('Within-duplex coverage roster')
    for row in coverage:
        t = row['context']
        c = {k: int(v) for k, v in row.items() if k != 'context'}
        if (min(c.values()) < 0 or c['eligible'] == 0
                or c['eligible'] + c['high_only'] + c['low_only'] != c['duplexes']
                or c['comparisons'] < max(c['included_high'], c['included_low'])):
            raise ValueError('Within-duplex counts ' + t)
        high = c['included_high'] + c['excluded_high']
        low = c['included_low'] + c['excluded_low']
        for model in ('AdarEdit', 'human'):
            ref = one('human', context=t, model=model)
            if (high + low != c['sites'] or c['sites'] != float(ref['n'])
                    or high != float(ref['positives']) or c['duplexes'] != float(ref['clusters'])):
                raise ValueError('Within-duplex coverage ' + t + ' ' + model)
        for k, v in c.items():
            add('Duplex' + t + k.title().replace('_', ''), v, 'within_duplex_coverage', t + ' ' + k, ',d')

    rows = load('within_auc')
    schemes = {'equal_duplex': '', 'comparison_weighted': 'Weighted'}
    groups = {**{t: t for t in contexts}, 'mean5': '', 'mean4': 'Tissues'}
    index = {(r['weighting'], r['context']): r for r in rows}
    if len(index) != len(rows) or set(index) != {(s, t) for s in schemes for t in groups}:
        raise ValueError('Within-duplex AUROC roster')
    fields = {'AdarEdit': 'Reference', 'ADARpro': 'Final', 'delta_pp': 'Gain',
              'lower95_pp': 'GainLow', 'upper95_pp': 'GainHigh'}
    for scheme, weight in schemes.items():
        for t, label in groups.items():
            r = index[scheme, t]
            v = {k: float(r[k]) for k in fields}
            if (not 0 <= v['AdarEdit'] <= 1 or not 0 <= v['ADARpro'] <= 1
                    or not -100 <= v['lower95_pp'] <= v['upper95_pp'] <= 100
                    or not math.isclose(v['delta_pp'], 100 * (v['ADARpro'] - v['AdarEdit']),
                                        rel_tol=0, abs_tol=1e-10)):
                raise ValueError('Within-duplex contrast ' + scheme + ' ' + t)
            if t in ('mean4', 'mean5'):
                members = contexts if t == 'mean5' else contexts[:-1]
                for field in ('AdarEdit', 'ADARpro', 'delta_pp'):
                    mean = sum(float(index[scheme, m][field]) for m in members) / len(members)
                    if not math.isclose(v[field], mean, rel_tol=0, abs_tol=1e-10):
                        raise ValueError('Within-duplex mean ' + scheme + ' ' + t + ' ' + field)
            for field, suffix in fields.items():
                add('Duplex' + weight + label + suffix, v[field], 'within_auc',
                    f'{scheme} {t} {field}', '.2f' if field.endswith('_pp') else '.4f')


def duplex_decomposition():
    """Report means of dataset-specific partitions. Gains and gaps are already in points."""
    for context, prefix in (('mean5', 'Partition'), ('mean4', 'PartitionTissues')):
        parts = {k: one('duplex_decomposition', context=context, comparison=k)
                 for k in ('within', 'between', 'pooled')}
        gaps = one('duplex_gaps', context=context)
        if not math.isclose(sum(float(parts[k]['share_pct']) for k in ('within', 'between')),
                            100, rel_tol=0, abs_tol=1e-10):
            raise ValueError('Comparison shares ' + context)
        for kind, row in parts.items():
            name = prefix + kind.title()
            fields = [('AdarEdit_auc', 'Reference', '.5f'), ('ADARpro_auc', 'Final', '.5f'),
                      ('gain_pp', 'Gain', '.2f'), ('AdarEdit_ranking_error_pct', 'ReferenceError', '.2f'),
                      ('ADARpro_ranking_error_pct', 'FinalError', '.2f')]
            if kind != 'pooled':
                fields.append(('share_pct', 'Share', '.2f'))
            for field, label, fmt in fields:
                add(name + label, float(row[field]), 'duplex_decomposition',
                    f'{context} {kind} {field}', fmt)
        for model, label in (('AdarEdit', 'Reference'), ('ADARpro', 'Final')):
            field = model + '_gap_pp'
            gap = float(gaps[field])
            difference = float(parts['within'][model + '_auc']) - float(parts['between'][model + '_auc'])
            if not math.isclose(gap, 100 * difference, rel_tol=0, abs_tol=1e-10):
                raise ValueError('Within-minus-between gap ' + context + ' ' + model)
            add(prefix + label + 'Gap', gap, 'duplex_gaps', f'{context} {field}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    benchmark()
    development()
    human()
    transfer()
    within_duplex()
    duplex_decomposition()

    out = io.StringIO()
    ledger = csv.writer(out, lineterminator='\n')
    ledger.writerow(['macro','value','display','source','selector'])
    lines = ['% Generated by scripts/build_biology_claims.py']
    for name, row in claims.items():
        ledger.writerow(['Bio' + name, *row])
        lines.append(r'\newcommand{\Bio' + name + '}{' + row[1] + '}')
    for name, text in [('biology_claims.csv', out.getvalue()), ('biology_claims.tex', '\n'.join(lines)+'\n')]:
        path = PAPER / name
        if args.check:
            if text != path.read_text():
                raise ValueError('Stale ' + name)
        else:
            path.write_text(text)
    print(len(claims), 'aggregate values verified')


if __name__ == '__main__':
    main()
