"""Check aggregate ROC geometry and agreement with the original AUC measure.

Run: python aggregate_roc_test.py "path/to/Divya_FA (1).xlsx"
"""
import sys
import numpy as np
import pandas as pd
from analytics import TARGETS, load_banks, train_models
from model_inspection import aggregate_roc
from chart_insights import aggregate_roc as caption


def area(x, y):
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))


def check_curve(curve, expected):
    x, y = curve
    np.testing.assert_allclose([x[0], y[0], x[-1], y[-1]], [0, 0, 1, 1])
    assert np.all(np.diff(x) >= -1e-12)
    assert np.all(np.diff(y) >= -1e-12)
    np.testing.assert_allclose(area(x, y), expected, atol=1e-12, rtol=0)


perfect = ([0, 0, 1], [0, 1, 1])
chance = ([0, 1], [0, 1])
check_curve(aggregate_roc({1: perfect}, {1: 4}), 1.)
check_curve(aggregate_roc({1: chance}, {1: 4}), .5)
curve = aggregate_roc({1: perfect, 2: chance}, {1: 3, 2: 1})
check_curve(curve, .875)
np.testing.assert_allclose(curve, [[0, 0, 1], [0, .75, 1]])
# Nonmatching FPR knots, vertical jumps at interior/end positions and
# diagonal segments caused by tied scores.
a = ([0, .25, .25, 1, 1], [0, .2, .8, .9, 1])
b = ([0, 0, .5, .75, 1], [0, .3, .5, .9, 1])
check_curve(aggregate_roc({1: a, 2: b}, {1: 7, 2: 9}),
            (7*area(*map(np.asarray,a)) + 9*area(*map(np.asarray,b)))/16)
assert aggregate_roc({}, {}) is None
assert aggregate_roc({1: perfect}, {1: 0}) is None
check_curve(aggregate_roc({1: perfect, 2: chance}, {1: 0, 2: 4}), .5)
assert 'Joint highest' in caption(pd.DataFrame({'AUC':[.8,.8]},index=['A','B']),2,10)
assert 'No defined' in caption(pd.DataFrame({'AUC':[np.nan]}),0,0)
print('PASS: aggregate ROC edges, ties, interpolation, weighting and captions.')

if len(sys.argv)>1:
    banks = load_banks(sys.argv[1])
    for target in TARGETS:
        fit = train_models(banks, target)
        for name, result in fit['results'].items():
            counts = fit['yearly_metrics'].query('Model == @name').set_index('Year')['Pairs'].to_dict()
            curve = aggregate_roc(result['roc_by_year'], counts)
            # Independent comparison directly from held-out score pairs.
            wins, n = 0., 0
            for _, g in fit['oof'].groupby('Year'):
                pos = g.loc[g['Actual class']==1,name].to_numpy()
                neg = g.loc[g['Actual class']==0,name].to_numpy()
                wins += sum(float(a>b)+.5*float(a==b) for a in pos for b in neg)
                n += len(pos)*len(neg)
            expected = wins/n
            assert n == fit['auc_pairs']
            check_curve(curve, expected)
            np.testing.assert_allclose(area(*curve), fit['metrics'].loc[name,'AUC'], atol=1e-12,rtol=0)
            print(f'PASS {target} | {name}: area={area(*curve):.6f}, table AUC={expected:.6f}, pairs={n}')
    print('PASS: all nine aggregate curves agree with the original data and independently counted pairs.')
