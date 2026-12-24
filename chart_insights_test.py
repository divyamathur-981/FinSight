"""Test presentation-only interpretations, including missing/tied data."""
import ast
from pathlib import Path
import numpy as np
import pandas as pd
import chart_insights as ci
from analytics import load_banks, load_returns, wealth_drawdown, optimise, train_models, TARGETS
from model_inspection import ranked_features, tree_nodes
from trading import backtest


def check(text,*parts):
    assert isinstance(text,str) and text.strip()
    for part in parts:
        assert part in text,(text,part)
    return text


# Unit/edge cases; no real project values changed.
plot = pd.DataFrame({'Bank':['A','A','B','B'],'Year':[2020,2021,2020,2021],
                     'Fiscal Year':['2020-21','2021-22']*2,'ROA (%)':[1.,3.,2.,1.]})
check(ci.bank_trend(plot,'ROA (%)',True),'A','2.00 percentage points')
check(ci.bank_latest(plot.query('Year==2021'),'ROA (%)',True),'A (3.00%)','B (1.00%)')
check(ci.bank_trend(plot.query('Year==2021'),'ROA (%)',True),'Not enough')
check(ci.bank_latest(plot.iloc[:0],'ROA (%)',True),'No reported')
check(ci.correlation(pd.DataFrame([[1.,-.7],[-.7,1.]],index=['A','B'],columns=['A','B'])),'-0.70','opposite')
check(ci.correlation(pd.DataFrame([[1.]],index=['A'],columns=['A'])),'No finite')
check(ci.confusion([[4,2],[1,5]]),'9 of 12','75.0%','2 below','1 above')
check(ci.confusion([[0,0],[0,0]]),'No held-out')
check(ci.roc(pd.DataFrame({'Year':[2024,2024],'Model':['A','B'],'AUC':[.8,.8]}),2024),'Joint highest','0.800')
check(ci.cumulative(pd.DataFrame({'A':[.1,.2],'B':[.3,-.1]})),'A','20.0%','B','-10.0%')
check(ci.drawdown(pd.DataFrame({'A':[0,-.32],'B':[0,-.1]})),'32.0%','A')
check(ci.allocation(pd.Series({'A':.8,'B':.2,'C':0})),'80.0%','2 of 3')
fitted=pd.DataFrame({'Actual':[.03,.01],'Fitted':[.02,.03],'Residual':[.01,-.02]},index=[2024,2025])
check(ci.ardl_fit(fitted,'ROA (%)'),'1.58 percentage points')
check(ci.ardl_residual(fitted,'ROA (%)'),'2025–26','2.00 percentage points below')
check(ci.ardl_fit(fitted.iloc[:0],'ROA (%)'),'No finite')
check(ci.trading_equity(pd.DataFrame({'Strategy equity':[100,110],'Buy & hold':[100,120]}),100),'10.0%','20.0%','underperforming')

# Verify all chart() calls include a caption, including heatmap helper.
source=ast.parse(Path(__file__).with_name('app.py').read_text())
charts=[n for n in ast.walk(source) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='chart']
assert len(charts)==15 and all(len(n.args)>=2 or any(k.arg=='interpretation' for k in n.keywords) for n in charts),len(charts)

# Original data checks when available: generate the actual captions for each target.
import sys
if len(sys.argv)>2:
    banks=load_banks(sys.argv[1])
    returns,_=load_returns(sys.argv[2])
    for target in TARGETS:
        plot=banks.copy(); plot[target]*=100
        check(ci.bank_trend(plot,target,True))
        check(ci.bank_latest(plot[plot.Year==plot.Year.max()],target,True))
        fit=train_models(banks,target,trees=50)
        for year in fit['yearly_metrics'].Year.unique():
            check(ci.roc(fit['yearly_metrics'],year))
        for name,result in fit['results'].items():
            check(ci.confusion(result['cm']))
            check(ci.feature(ranked_features(result['importance'],name),name))
            if name=='Decision Tree':
                check(ci.tree(tree_nodes(result['model'],fit['features'])))
    wealth,dd=wealth_drawdown(returns)
    for txt in [ci.cumulative(wealth),ci.drawdown(dd),ci.correlation(returns.corr())]: print(check(txt))
    opt=optimise(returns,simulations=500)
    for txt in [ci.frontier(opt),ci.allocation(opt['weights']),ci.alternatives(opt['allocations'])]: print(check(txt))

# Synthetic daily history exercises backtest captions without Yahoo/network.
rng=np.random.default_rng(21); close=100*np.cumprod(1+rng.normal(.001,.025,160))
daily=pd.DataFrame({'Open':close,'Close':close,'Volume':rng.integers(500,2000,len(close))},index=pd.bdate_range('2024-01-01',periods=len(close)))
d,ledger=backtest(daily,volume_factor=0)
check(ci.indicators(d,ledger),f'{len(ledger[ledger.Action=="BUY"])} executed buys')
check(ci.trading_equity(d,100000))
print('PASS: chart-caption calculations, edge cases, and all chart call sites.')
