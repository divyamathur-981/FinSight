"""Short descriptive captions derived from the data currently plotted.

These are presentation-only summaries; no model, portfolio or trading
calculation is changed. Undefined or unavailable comparisons are explicit.
"""
import numpy as np
import pandas as pd


def _finite(values):
    s = pd.Series(values, dtype=float)
    return s[np.isfinite(s)]


def _leaders(s, largest=True):
    s = _finite(s)
    if s.empty:
        return '', np.nan
    value = s.max() if largest else s.min()
    names = [str(n) for n in s.index[np.isclose(s, value, rtol=1e-9, atol=1e-12)]]
    label = ', '.join(names[:3]) + (f' and {len(names)-3} more' if len(names)>3 else '')
    return label, float(value)


def _difference(v, fmt):
    if np.isclose(v, 0, rtol=0, atol=1e-12):
        return 'was unchanged'
    return f'{"rose" if v>0 else "fell"} by {fmt(abs(v))}'


def bank_trend(plot, metric, percent):
    changes, endpoints = {}, {}
    for bank, group in plot.sort_values('Year').groupby('Bank'):
        g = group.loc[np.isfinite(group[metric])]
        if len(g)>=2 and g.Year.iloc[0]!=g.Year.iloc[-1]:
            changes[bank] = float(g[metric].iloc[-1]-g[metric].iloc[0])
            endpoints[bank] = (g['Fiscal Year'].iloc[0],g['Fiscal Year'].iloc[-1])
    if not changes:
        return 'Not enough observations to compare a bank’s first and last available years.'
    bank = max(changes, key=lambda b:abs(changes[b]))
    n_tied = sum(np.isclose(abs(v),abs(changes[bank]),rtol=1e-9,atol=1e-12) for v in changes.values())
    start,end = endpoints[bank]
    fmt = (lambda x:f'{x:,.2f} percentage points') if percent else (lambda x:f'{x:,.2f}')
    if all(np.isclose(v,0,rtol=0,atol=1e-12) for v in changes.values()):
        return 'Each bank with at least two observations has the same first and last reported value; intervening fluctuations may still occur.'
    leader = 'one of the largest absolute changes' if n_tied>1 else 'the largest absolute change'
    return f'{bank} recorded {leader} between its first and last plotted years: {metric} {_difference(changes[bank],fmt)} ({start} to {end}).'


def bank_latest(latest, metric, percent):
    s = _finite(latest.set_index('Bank')[metric])
    if s.empty:
        return 'No reported values for this indicator in the latest selected year.'
    high,h = _leaders(s); low,l = _leaders(s,False)
    fmt = (lambda x:f'{x:,.2f}%') if percent else (lambda x:f'{x:,.2f}')
    if len(s)==1:
        return f'{high} reports {fmt(h)}; there is no other available bank for comparison this year.'
    if np.isclose(h,l):
        return f'All {len(s)} banks with reported values are at {fmt(h)}.'
    return f'Highest: {high} ({fmt(h)}); lowest: {low} ({fmt(l)}). Higher is not necessarily better for every indicator.'


def correlation(matrix):
    pairs = [(str(matrix.index[i]),str(matrix.columns[j]),float(matrix.iloc[i,j]))
             for i in range(len(matrix.index)) for j in range(i+1,len(matrix.columns))
             if np.isfinite(matrix.iloc[i,j])]
    if not pairs:
        return 'No finite off-diagonal correlations are available.'
    a,b,v = max(pairs,key=lambda x:abs(x[2]))
    if np.isclose(v,0,atol=1e-12):
        return 'All available off-diagonal correlations are approximately zero; this does not rule out nonlinear relationships.'
    tied = sum(np.isclose(abs(x[2]),abs(v),rtol=1e-9,atol=1e-12) for x in pairs)>1
    phrase = 'One of the strongest absolute correlations is' if tied else 'The strongest absolute correlation is'
    return f'{phrase} between {a} and {b} ({v:+.2f}); they tend to move {"in the same direction" if v>0 else "in opposite directions"}. Correlation does not establish causation.'


def roc(yearly, year):
    s = _finite(yearly.loc[yearly.Year==year].set_index('Model')['AUC'])
    if s.empty:
        return 'There are no defined AUC values for this year.'
    names,value = _leaders(s)
    tied = int(np.isclose(s,value,rtol=1e-9,atol=1e-12).sum())>1
    return f'{"Joint highest AUC:" if tied else "Highest AUC:"} {names} ({value:.3f}) in this year. The small held-out sample makes this ranking uncertain.'


def aggregate_roc(metrics, years, pairs):
    scores = _finite(metrics['AUC'])
    if scores.empty:
        return 'No defined aggregate AUC values are available.'
    names,value = _leaders(scores)
    tied = int(np.isclose(scores,value,rtol=1e-9,atol=1e-12).sum())>1
    return f'{"Joint highest" if tied else "Highest"} aggregate AUC: {names} ({value:.3f}) across {years} held-out years and {pairs} same-year positive/negative pairs. This describes observed ranking ability, not a proven best model.'


def confusion(cm):
    tn,fp,fn,tp = map(int,np.asarray(cm).ravel())
    total = tn+fp+fn+tp
    if total==0:
        return 'No held-out classifications are available.'
    return f'{tn+tp} of {total} classifications are correct ({(tn+tp)/total:.1%}). {fp} below-average/equal cases were classified as above-average; {fn} above-average cases were missed.'


def feature(ranks, model):
    if ranks.empty or ranks['Ranking magnitude'].max()<=0:
        return 'The fitted model shows no nonzero feature importance.'
    top = ranks.iloc[0]; name = top['Feature']
    ties = int(np.isclose(ranks['Ranking magnitude'],top['Ranking magnitude'],rtol=1e-9,atol=1e-12).sum())
    qualifier = 'One of the strongest features' if ties>1 else 'The strongest feature'
    if model=='Logistic Regression':
        coef=float(top['Standardised coefficient'])
        return f'{qualifier}, {name}, has a coefficient of {coef:+.3f}: higher values are associated with {"higher" if coef>0 else "lower"} model odds of class 1, other inputs held constant.'
    return f'{qualifier}, {name}, accounts for {top["Impurity importance"]:.1%} of the normalised impurity reduction. This is model importance, not a causal effect.'


def tree(nodes):
    root = nodes.loc[nodes.Node==0].iloc[0]
    if root['Leaf']:
        return f'The fitted tree makes no splits and predicts class {int(root["Class at cutoff"])} at the current cutoff.'
    name = str(root['Feature']); unit = '%' if name.endswith('(%)') else ''
    return f'The tree first splits on {name} at {root["Threshold"]:.5g}{unit}. This is the root decision; the full fitted tree has {int(nodes.Leaf.sum())} terminal groups.'


def cumulative(data):
    if data.empty:
        return 'No cumulative return history is available.'
    high,h = _leaders(data.iloc[-1]); low,l = _leaders(data.iloc[-1],False)
    if not np.isfinite(h):
        return 'No finite ending cumulative returns are available.'
    if np.isclose(h,l):
        return f'All available ending cumulative returns are {h:.1%} over the selected period.'
    return f'Over the selected period, {high} had the highest cumulative return ({h:.1%}), compared with the lowest, {low} ({l:.1%}). This is historical performance.'


def drawdown(data):
    s = _finite(data.min())
    if s.empty:
        return 'No finite drawdowns are available.'
    names,v = _leaders(s,False)
    if np.isclose(v,0,atol=1e-12):
        return 'No selected stock recorded a drawdown at the plotted monthly observations.'
    return f'The deepest observed drawdown was {abs(v):.1%} below its running peak (or starting value), for {names}. Larger drawdowns indicate larger historical losses from a peak.'


def frontier(opt):
    sharpe=float(opt['sharpe']); equal=float(opt['comparison'].loc['Equal weight','Sharpe ratio'])
    if not np.isfinite(sharpe) or not np.isfinite(equal):
        return 'The star identifies the selected maximum-Sharpe allocation; risk-adjusted comparison is unavailable.'
    delta=sharpe-equal
    if np.isclose(delta,0,rtol=0,atol=1e-6):
        return f'The selected portfolio and equal-weight benchmark have approximately the same historical estimated Sharpe ratio ({sharpe:.3f}).'
    return f'The star marks the selected maximum-Sharpe portfolio ({sharpe:.3f}, versus {equal:.3f} for equal weighting). This compares estimated excess return per unit of volatility, not future performance.'


def allocation(weights):
    s = _finite(weights)
    if s.empty:
        return 'No finite portfolio weights are available.'
    names,value = _leaders(s)
    active=int((s>=.001).sum())
    return f'Largest allocation: {names} ({value:.1%}). {active} of {len(s)} stocks have weights of at least 0.1%, indicating how broadly the portfolio is invested.'


def alternatives(allocations):
    a = _finite(allocations['Minimum variance']); b = _finite(allocations['Maximum return'])
    if a.empty or b.empty:
        return 'Allocation comparison is unavailable.'
    return f'Minimum variance places at most {a.max():.1%} in any one stock, versus {b.max():.1%} for maximum return. Equal weighting spreads capital evenly; each portfolio optimises a different objective.'


def ardl_fit(fitted,target):
    e=_finite(fitted['Actual']-fitted['Fitted'])
    if e.empty:
        return 'No finite fitted-versus-actual differences are available.'
    rmse=float(np.sqrt(np.mean(e**2)))
    error=f'{rmse*100:.2f} percentage points' if target.endswith('(%)') else f'{rmse:,.4g} in the indicator’s units'
    return f'The in-sample root mean squared fit error is {error}. A close historical fit does not establish future predictive accuracy.'


def ardl_residual(fitted,target):
    e=_finite(fitted['Residual'])
    if e.empty:
        return 'No finite residuals are available.'
    year=e.abs().idxmax(); value=float(e.loc[year])
    fmt=f'{abs(value)*100:.2f} percentage points' if target.endswith('(%)') else f'{abs(value):,.4g} in the indicator’s units'
    if np.isclose(value,0,atol=1e-12):
        return 'Residuals are approximately zero in the fitted sample; this does not confirm model validity.'
    return f'The largest absolute residual occurred in FY {int(year)}–{str(int(year)+1)[-2:]}: actual was {fmt} {"above" if value>0 else "below"} fitted. Small samples limit diagnostic conclusions.'


def indicators(data,ledger):
    signals=int((data['Signal']!=0).sum())
    buys=int((ledger.Action=='BUY').sum()); sells=int((ledger.Action=='SELL').sum())
    return f'{signals} filtered crossover signals occurred during the selected history, with {buys} executed buys and {sells} executed sells. Not every signal becomes a trade; execution uses the next open and exits can include risk triggers.'


def trading_equity(data,initial):
    if data.empty or not np.isfinite(initial) or initial<=0:
        return 'No comparable ending equity values are available.'
    strategy=float(data['Strategy equity'].iloc[-1]/initial-1)
    hold=float(data['Buy & hold'].iloc[-1]/initial-1)
    if not np.isfinite([strategy,hold]).all():
        return 'No finite comparative returns are available.'
    delta=strategy-hold
    if np.isclose(delta,0,atol=1e-9):
        return f'Both approaches ended with approximately the same return ({strategy:.1%}) in this backtest.'
    return f'The strategy returned {strategy:.1%} versus buy-and-hold at {hold:.1%}, {"outperforming" if delta>0 else "underperforming"} by {abs(delta)*100:.1f} percentage points in this historical backtest.'
