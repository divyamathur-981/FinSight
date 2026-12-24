"""Synthetic regression checks. No synthetic values are shipped as project data."""
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from analytics import FEATURES, TARGETS, load_banks, load_returns, train_models, optimise, risk_stats, wealth_drawdown

rng = np.random.default_rng(42)
d = pd.DataFrame([{'Bank': f'Bank {b}', 'Fiscal Year': f'FY{y}-{str(y+1)[-2:]}', 'Year': y,
                   **{c: float(rng.normal(.05,.015)) for c in FEATURES}}
                  for b in range(6) for y in range(2016,2026)])
r = pd.DataFrame(rng.normal(.012,.045,(58,9)), columns=list('ABCDEFGHI'),
                 index=pd.date_range('2021-10-01',periods=58,freq='MS'))
with TemporaryDirectory() as td:
    p = Path(td)
    d.drop(columns='Year').to_excel(p/'banks.xlsx', index=False, startrow=1, engine='openpyxl')
    d2 = load_banks(p/'banks.xlsx')
    assert len(d2)==60 and d2.Bank.nunique()==6 and d2.Year.nunique()==10
    r2 = pd.concat([r, pd.DataFrame([np.zeros(9)],columns=r.columns,index=[pd.Timestamp('2026-07-30')])])
    r2.rename_axis('Date').to_csv(p/'returns.csv', date_format='%d-%m-%Y')
    r3, excluded = load_returns(p/'returns.csv')
    assert len(r3)==58 and len(excluded)==1 and np.allclose(r3,r)
    for target in TARGETS:
        m = train_models(d2,target)
        assert m['metrics'].shape==(3,8)
        assert m['train_n']==54 and m['test_n']==36
        assert all(v['cm'].sum()==36 for v in m['results'].values())
        assert np.allclose(m['annual_benchmarks'].iloc[:,0],d2.groupby('Year')[target].mean())
        for result in m['results'].values():
            sample = pd.DataFrame([m['defaults']],columns=m['features'])
            prob = result['model'].predict_proba(sample)[0,1]
            assert 0<=prob<=1
    o=optimise(r3)
    assert np.isclose(o['weights'].sum(),1) and (o['weights']>=-1e-8).all()
    assert len(o['frontier'])>=45 and len(o['simulation'])==2000
    assert o['sharpe']>=o['simulation']['Sharpe'].max()-1e-8
    assert risk_stats(r3).shape==(9,6)
    assert wealth_drawdown(r3)[1].max().max()<=1e-10
print('PASS: workbook and CSV loaders, all nine classifiers, prediction probabilities, risk measures, and portfolio optimisation (synthetic data).')

# Peer-relative labels do not collapse when industry profitability rises.
drift = d.copy()
for target in TARGETS:
    drift[target] = np.where(drift.Bank.isin(['Bank 0','Bank 1','Bank 2']), -.02, .02) + (drift.Year-2016)*.01
    fit = train_models(drift,target,trees=50)
    assert fit['test_classes']=={0:18,1:18}
    assert fit['metrics'][['AUC','Specificity']].notna().all().all()
    assert fit['test_n']==36 and not fit['oof'].duplicated(['Bank','Year']).any()
    for _, fold in fit['folds'].iterrows():
        yr = fold['Test year']
        assert np.isclose(fold['Peer mean (actual)'],drift.loc[drift.Year==yr,target].mean())
        assert fold['Training rows']==6*(yr-2017)
        assert fold['Test class 0']==3 and fold['Test class 1']==3
    # Changing future data must not affect earlier held-out forecasts or labels,
    # or the forecast for that changed year itself.
    altered = drift.copy(); altered.loc[(altered.Year==2025)&altered.Bank.eq('Bank 0'),target] += .10
    other = train_models(altered,target,trees=50)
    pd.testing.assert_frame_equal(fit['oof'].query('Year < 2025').reset_index(drop=True),
                                  other['oof'].query('Year < 2025').reset_index(drop=True))
    np.testing.assert_allclose(fit['oof'][list(fit['results'])],other['oof'][list(fit['results'])])
# If every held-out peer is exactly equal, every actual class is 0, and
# sensitivity and AUC must remain undefined.
equal = d.copy()
for target in TARGETS:
    equal.loc[equal.Year>=2020,target]=.03
    fit=train_models(equal,target,trees=50)
    assert fit['test_classes']=={0:36,1:0}
    assert fit['metrics'][['AUC','Sensitivity']].isna().all().all()
    assert all(not v['roc_by_year'] for v in fit['results'].values())
print('PASS: temporal drift regression, exact peer mean labels, future isolation, genuine undefined metrics.')

# Version 2.0: alternate portfolios, model settings, goal programming, live-price
# transformation, Excel reports and Plotly layout (without a Streamlit runtime).
from analytics import portfolio_metrics, goal_programming, monthly_from_prices
from exports import excel_report
from io import BytesIO
from openpyxl import load_workbook
import ast
import importlib.util
if importlib.util.find_spec("plotly"):
    import plotly.graph_objects as go

for target in TARGETS:
    fit=train_models(d,target,probability_threshold=.7,depth=2,leaf=2,trees=50,regularisation=.1)
    assert fit['threshold']==.7 and fit['metrics'].shape==(3,8)
    assert all(v['cm'].sum()==fit['test_n'] for v in fit['results'].values())
assert np.allclose(o['allocations'].sum(),1)
assert o['comparison'].loc['Minimum variance','Annual volatility'] <= o['comparison']['Annual volatility'].min()+1e-6
assert o['comparison'].loc['Maximum return','Expected annual return'] >= o['comparison']['Expected annual return'].max()-1e-7
for name,w in o['allocations'].items():
    result=portfolio_metrics(r,w)
    assert np.isclose(result['Expected annual return'],o['comparison'].loc[name,'Expected annual return'])
    assert np.isclose(result['Annual volatility'],o['comparison'].loc[name,'Annual volatility'])
for priority in [0,.5,1]:
    g=goal_programming(r,.15,.035,priority,.25)
    assert np.isclose(g['weights'].sum(),1) and g['weights'].max()<=.25+1e-8
    assert np.isclose(g['return_shortfall'],max(0,.15-g['annual_return']))
    assert np.isclose(g['mad_excess'],max(0,g['monthly_mad']-.035))
    assert np.isclose(g['monthly_mad'],np.abs((r-r.mean())@g['weights']).mean())
try: goal_programming(r,.15,.035,.5,.01); raise AssertionError('Infeasible cap accepted')
except ValueError: pass
prices=pd.DataFrame(np.arange(1,17)[:,None]*np.array([[2.,3.]]),columns=['A','B'],index=pd.date_range('2024-01-01',periods=16,freq='MS'))
monthly=monthly_from_prices(prices,'2025-04-01')
assert len(monthly)==14 and np.isclose(monthly.iloc[0,0],1.)
assert monthly.index.max()==pd.Timestamp('2025-03-01')
wb=load_workbook(BytesIO(excel_report({'Summary':o['comparison'],'Literal':pd.DataFrame({'Example':['=1+1']})})))
assert wb.sheetnames==['Summary','Literal'] and wb['Literal']['B2'].data_type=='s'
# Extract only the pure chart function from app.py, avoiding Streamlit import.
if importlib.util.find_spec('plotly'):
    node=next(n for n in ast.parse(Path(__file__).with_name('app.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='efficient_frontier_chart')
    namespace={'go':go}; exec(compile(ast.Module(body=[node],type_ignores=[]),'chart','exec'),namespace)
    fig=namespace['efficient_frontier_chart'](o)
    assert fig.layout.legend.orientation=='h' and fig.layout.legend.y>1
    assert fig.data[0].marker.colorbar.x>1 and fig.data[-1].marker.symbol=='star'
    assert np.isclose(fig.data[-1].x[0],o['risk']) and np.isclose(fig.data[-1].y[0],o['expected'])
    assert len(fig.layout.annotations)==1 and 'Optimal portfolio' in fig.layout.annotations[0].text
    assert np.min(np.abs(o['frontier']['Return']-o['expected']))<1e-7
else:
    print('SKIP: Plotly frontier layout check (Plotly not installed).')
print('PASS: advanced settings, alternative portfolios, custom weights, goal programming, monthly price conversion, Excel export, and chart configuration.')
