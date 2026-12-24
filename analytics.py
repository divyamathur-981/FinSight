"""Data loading and reproducible analytics for the classroom MVP."""
from decimal import Decimal
import numpy as np
import pandas as pd
from scipy.optimize import minimize, linprog
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

TARGETS = ['ROA (%)', 'ROE (%)', 'NIM (%)']
FEATURES = ['ROA (%)', 'ROE (%)', 'NIM (%)', 'Cost-to-Income (%)', 'GNPA (%)', 'NNPA (%)', 'CRAR (%)', 'CET1 (%)', 'Loan-to-Deposit (%)', 'LCR (%)']

def load_banks(path):
    required = {'Bank', 'Fiscal Year', *TARGETS}
    raw = pd.read_excel(path, header=None, engine='openpyxl')
    headers = [i for i in range(min(5,len(raw))) if required.issubset(set(raw.iloc[i].astype(str).str.strip()))]
    if not headers: raise ValueError('Expected Bank, Fiscal Year, ROA (%), ROE (%), NIM (%) in one of the first five rows.')
    header = headers[0]; d = raw.iloc[header+1:].copy(); d.columns = raw.iloc[header].astype(str).str.strip()
    d = d.loc[:,~d.columns.isin(['nan','None',''])]
    if d.columns.duplicated().any(): raise ValueError('Duplicate workbook column names.')
    missing = sorted(required - set(d.columns))
    if missing:
        raise ValueError(f'Missing bank workbook columns: {missing}. Expected headers on row 2.')
    d = d.dropna(subset=['Bank', 'Fiscal Year']).copy()
    if d.empty:
        raise ValueError('No bank-year observations found.')
    d['Bank'] = d.Bank.astype(str).str.strip()
    d['Fiscal Year'] = d['Fiscal Year'].astype(str).str.strip()
    d['Year'] = pd.to_numeric(d['Fiscal Year'].str.extract(r'(\d{4})')[0], errors='raise').astype(int)
    if d.duplicated(['Bank', 'Year']).any():
        raise ValueError('Duplicate bank-year rows found.')
    for c in d.columns.difference(['Bank','Fiscal Year','Year','Source Checked?','Notes']):
        if not c.startswith('Unnamed'):
            d[c] = pd.to_numeric(d[c], errors='coerce')
    d = d.replace([np.inf,-np.inf],np.nan)
    return d.sort_values(['Bank','Year']).reset_index(drop=True)

def train_models(d, target, probability_threshold=.5, depth=3, leaf=3, trees=200, regularisation=1.0):
    """Forecast next-year performance relative to the six-bank target-year mean.

    Labels use the complete target-year cohort, retrospectively. Earlier
    features and labels alone enter each fit; future peer averages are never
    included as predictors or known at forecast time. ROC comparisons are
    within each held-out year (pair-count-weighted AUC across years).
    """
    if not 0 < probability_threshold < 1:
        raise ValueError('Probability threshold must be between zero and one.')
    if target not in TARGETS or target not in d:
        raise ValueError('Unknown profitability target.')
    d = d.sort_values(['Bank', 'Year']).reset_index(drop=True).replace([np.inf,-np.inf],np.nan)
    if d.duplicated(['Bank','Year']).any() or d.Bank.nunique()!=6:
        raise ValueError('The peer benchmark requires exactly six distinct banks and unique bank-year observations.')
    candidates = [c for c in FEATURES if c in d]
    if not candidates:
        raise ValueError('No prior-year predictor columns found.')
    # The observed peer mean is a label definition, not a predictor. It is
    # calculated from all six actual outcomes even if a bank lacks predictors.
    complete = d.groupby('Year')[target].count().eq(6)
    valid_years = complete.index[complete]
    # Compare decimal workbook values to the exact sum, avoiding binary
    # floating-point rounding when an outcome equals the peer mean.
    means = {}
    labels = pd.Series(np.nan,index=d.index)
    for year, group in d.loc[d.Year.isin(valid_years)].groupby('Year'):
        values = [Decimal(str(v)) for v in group[target]]
        total = sum(values)
        means[year] = float(total/6)
        labels.loc[group.index] = [int(6*v>total) for v in values]
    annual_mean = pd.Series(means,dtype=float).rename_axis('Year')
    benchmark = d.Year.map(annual_mean)
    prev = d.groupby('Bank')[candidates].shift(1)
    consecutive = d.groupby('Bank')['Year'].diff().eq(1)
    prior_label = labels.groupby(d.Bank).shift(1).where(consecutive)
    mask = consecutive & labels.notna() & prev.notna().any(axis=1)
    x = prev.loc[mask]
    y = labels.loc[mask].astype(int)
    actual, years, banks = d.loc[mask,target], d.loc[mask,'Year'], d.loc[mask,'Bank']
    unique = sorted(years.unique())
    if len(unique) < 4:
        raise ValueError('At least four usable target years with a complete six-bank peer benchmark are required.')
    initial_years = 3
    names = ['Logistic Regression', 'Decision Tree', 'Random Forest']
    def pipelines():
        models = [LogisticRegression(max_iter=2000, random_state=42, C=regularisation),
                  DecisionTreeClassifier(criterion='gini', max_depth=depth, min_samples_leaf=leaf, random_state=42),
                  RandomForestClassifier(n_estimators=trees, criterion='gini', max_features='sqrt',bootstrap=True,
                                         max_depth=depth, min_samples_leaf=leaf, random_state=42)]
        return {name: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), estimator)
                for name, estimator in zip(names, models)}
    def div(a,b):
        return a/b if b else np.nan

    fold_rows, prediction_frames = [], []
    for test_year in unique[initial_years:]:
        tr, te = years < test_year, years == test_year
        feats = [c for c in candidates if x.loc[tr,c].notna().any()]
        train_counts = y[tr].value_counts()
        test_counts = y[te].value_counts()
        fold = {'Test year':int(test_year), 'Peer mean (actual)':float(annual_mean.loc[test_year]),
                'Training rows':int(tr.sum()), 'Test rows':int(te.sum()),
                'Train class 0':int(train_counts.get(0,0)), 'Train class 1':int(train_counts.get(1,0)),
                'Test class 0':int(test_counts.get(0,0)), 'Test class 1':int(test_counts.get(1,0))}
        fold['AUC pairs'] = fold['Test class 0']*fold['Test class 1']
        if len(train_counts) != 2 or not feats:
            fold['Status'] = 'Skipped: training has one class or no usable predictors'
            fold_rows.append(fold)
            continue
        fold['Status'] = 'Evaluated'
        # Deterministic conservative tie rule, regardless of input row ordering.
        majority = int(train_counts.get(1,0) > train_counts.get(0,0))
        fold['Majority baseline class'] = majority
        fold_rows.append(fold)
        frame = pd.DataFrame({'Bank':banks[te], 'Year':years[te], 'Actual value':actual[te],
                              'Peer mean (actual)':benchmark[mask][te], 'Actual class':y[te],
                              'Majority baseline':majority, 'Previous year class':prior_label.loc[mask][te]})
        for name, pipe in pipelines().items():
            pipe.fit(x.loc[tr,feats], y[tr])
            frame[name] = pipe.predict_proba(x.loc[te,feats])[:,1]
        prediction_frames.append(frame)
    folds = pd.DataFrame(fold_rows)
    oof = (pd.concat(prediction_frames, ignore_index=True) if prediction_frames else
           pd.DataFrame(columns=['Bank','Year','Actual value','Peer mean (actual)','Actual class',
                                 'Majority baseline','Previous year class',*names]))
    truth = oof['Actual class'].to_numpy(dtype=int)
    test_classes = {i:int((truth==i).sum()) for i in (0,1)}
    feats = [c for c in candidates if x[c].notna().any()]
    if not feats:
        raise ValueError('No usable prior-year predictors in the training sample.')
    if y.nunique() != 2:
        raise ValueError('Final training sample has only one class under the annual peer benchmark. Binary prediction cannot be fitted.')
    results, metrics, yearly = {}, [], []
    for name, pipe in pipelines().items():
        pipe.fit(x[feats], y)
        p = oof[name].to_numpy(dtype=float)
        pred = (p>=probability_threshold).astype(int)
        cm = confusion_matrix(truth,pred,labels=[0,1]); tn,fp,fn,tp = cm.ravel()
        sensitivity, specificity = div(tp,tp+fn), div(tn,tn+fp)
        weighted_auc, pairs, rocs = 0., 0, {}
        for year, group in oof.groupby('Year',sort=True):
            t = group['Actual class'].to_numpy(dtype=int)
            score = group[name].to_numpy(dtype=float)
            n0,n1 = int((t==0).sum()),int((t==1).sum())
            n_pairs = n0*n1
            auc = roc_auc_score(t,score) if n_pairs else np.nan
            if n_pairs:
                weighted_auc += auc*n_pairs
                pairs += n_pairs
                rocs[int(year)] = roc_curve(t,score,drop_intermediate=False)[:2]
            year_cm = confusion_matrix(t,(score>=probability_threshold).astype(int),labels=[0,1])
            a,b,c,e = year_cm.ravel()
            yearly.append({'Year':int(year),'Model':name,'Class 0':n0,'Class 1':n1,
                           'Pairs':n_pairs,'AUC':auc,'TN':a,'FP':b,'FN':c,'TP':e,
                           'Accuracy':div(a+e,a+b+c+e),
                           'Sensitivity':div(e,e+c),'Specificity':div(a,a+b)})
        metrics.append({'Model':name,'Sensitivity':sensitivity,'Specificity':specificity,
                        'Precision':div(tp,tp+fp),'Accuracy':div(tp+tn,cm.sum()),
                        'F1-score':div(2*tp,2*tp+fp+fn),'Balanced accuracy':(sensitivity+specificity)/2,
                        'Youden J':sensitivity+specificity-1,'AUC':div(weighted_auc,pairs)})
        estimator = pipe.steps[-1][1]
        importance = estimator.coef_[0] if name=='Logistic Regression' else estimator.feature_importances_
        results[name] = {'model':pipe,'cm':cm,'roc_by_year':rocs,'importance':pd.Series(importance,index=feats)}
        oof[name+' class'] = pred
    baseline_accuracy = float((truth == oof['Majority baseline'].to_numpy(dtype=int)).mean()) if len(truth) else np.nan
    persistence_rows = oof['Previous year class'].notna()
    persistence_accuracy = float((oof.loc[persistence_rows,'Actual class'] == oof.loc[persistence_rows,'Previous year class']).mean()) if persistence_rows.any() else np.nan
    return dict(results=results, metrics=pd.DataFrame(metrics).set_index('Model'), features=feats,
                annual_benchmarks=annual_mean.rename('Peer mean (actual)').to_frame(),
                incomplete_years=[int(v) for v in complete.index[~complete]],
                train_n=len(y), test_n=len(oof), split=int(unique[initial_years]),
                defaults=x[feats].median(), test_classes=test_classes, threshold=probability_threshold,
                folds=folds, oof=oof, baseline_accuracy=baseline_accuracy,
                persistence_accuracy=persistence_accuracy, persistence_n=int(persistence_rows.sum()),
                yearly_metrics=pd.DataFrame(yearly,columns=['Year','Model','Class 0','Class 1','Pairs','AUC','TN','FP','FN','TP','Accuracy','Sensitivity','Specificity']),
                auc_pairs=int(folds.loc[folds.Status.eq('Evaluated'),'AUC pairs'].sum()),
                auc_years=int((folds.Status.eq('Evaluated') & folds['AUC pairs'].gt(0)).sum()))

def load_returns(path):
    d=pd.read_csv(path); d.columns=d.columns.str.strip()
    if d.columns.duplicated().any(): raise ValueError('Duplicate stock column names.')
    if 'Date' not in d or len(d.columns)<3:
        raise ValueError('Expected a Date column and at least two stock-return columns.')
    d['Date']=pd.to_datetime(d['Date'],dayfirst=True,errors='raise')
    d=d.sort_values('Date').set_index('Date')
    if d.index.duplicated().any(): raise ValueError('Duplicate dates in returns file.')
    # Class file is labelled at the first of each month; do not mix an extra partial-period row into monthly statistics.
    excluded=d.loc[d.index.day!=1].copy()
    d=d.loc[d.index.day==1].apply(pd.to_numeric,errors='coerce')
    if not np.isfinite(d.to_numpy()).all() or (d<=-1).any().any(): raise ValueError('Missing or invalid monthly decimal returns.')
    if len(d)<12: raise ValueError('At least 12 monthly observations required.')
    if not d.index.to_period('M').equals(pd.period_range(d.index[0],d.index[-1],freq='M')): raise ValueError('Monthly observations must be consecutive.')
    return d,excluded

def risk_stats(r):
    q=r.quantile(.05)
    return pd.DataFrame({'Mean monthly return':r.mean(),'Annualised volatility':r.std()*np.sqrt(12), 'Monthly semi-deviation':np.sqrt(r.clip(upper=0).pow(2).mean()), 'Historical VaR 95% (loss)':-q, 'Historical CVaR 95% (loss)':pd.Series({c:-r.loc[r[c]<=q[c],c].mean() for c in r}), 'Cumulative return':(1+r).prod()-1})

def wealth_drawdown(r):
    wealth=(1+r).cumprod(); dd=wealth/wealth.cummax().clip(lower=1)-1
    return wealth-1,dd

def optimise(r, rf=0.0, simulations=2000):
    mu=r.mean().to_numpy()*12; cov=r.cov().to_numpy()*12; n=len(mu)
    if n<2: raise ValueError('Select at least two stocks.')
    if not np.isfinite(mu).all() or not np.isfinite(cov).all() or (np.diag(cov)<=1e-16).any(): raise ValueError('Optimisation needs finite, non-constant return series for each stock.')
    def risk(w): return np.sqrt(max(float(w@cov@w),0))
    def sharpe(w): return (float(w@mu)-rf)/max(risk(w),1e-12)
    rng=np.random.default_rng(42); ws=rng.dirichlet(np.ones(n),size=simulations)
    rets=ws@mu; vols=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',ws,cov,ws),0))
    scores=(rets-rf)/np.maximum(vols,1e-12); start=ws[np.argmax(scores)]
    eq={'type':'eq','fun':lambda w:w.sum()-1}; bounds=[(0,1)]*n
    def solve(fun, x0, cons):
        sol=minimize(fun,x0,bounds=bounds,constraints=cons,method='SLSQP',options={'ftol':1e-11,'maxiter':500})
        return sol.x if sol.success and abs(sol.x.sum()-1)<1e-6 else None
    candidates=[start,*np.eye(n)]
    if (mu>rf).any():
        for s in [start,np.ones(n)/n,*np.eye(n)]:
            v=solve(lambda w:-sharpe(w),s,[eq]);
            if v is not None: candidates.append(v)
    best=max(candidates,key=sharpe)
    mv=solve(lambda w:w@cov@w,np.ones(n)/n,[eq]); frontier=[]
    if mv is None: raise ValueError('Minimum variance optimisation failed.')
    maxw=np.eye(n)[np.argmax(mu)]; minret=float(mv@mu); maxret=float(maxw@mu)
    targets = [minret] if np.isclose(minret,maxret,atol=1e-12,rtol=0) else np.linspace(minret,maxret,50)
    # Include the optimum's exact expected return in the frontier grid. This
    # does not change the selected portfolio or force a non-efficient point
    # (possible with negative excess returns) onto the efficient frontier.
    best_return=float(best@mu)
    if minret <= best_return <= maxret:
        targets=np.unique(np.append(targets,best_return))
    for t in targets:
        frac=(t-minret)/max(maxret-minret,1e-12); init=(1-frac)*mv+frac*maxw
        v=solve(lambda w:w@cov@w,init,[eq,{'type':'eq','fun':lambda w,t=t:float(w@mu)-t}])
        if v is not None and abs(v@mu-t)<1e-6: frontier.append((risk(v),float(v@mu)))
    alternatives = {'Maximum Sharpe': best, 'Minimum variance': mv, 'Maximum return': maxw, 'Equal weight': np.ones(n)/n}
    comparison = pd.DataFrame([{'Portfolio': name, 'Expected annual return': float(w@mu), 'Annual volatility': risk(w), 'Sharpe ratio': sharpe(w)} for name,w in alternatives.items()]).set_index('Portfolio')
    allocations = pd.DataFrame(alternatives, index=r.columns)
    return dict(comparison=comparison, allocations=allocations, weights=pd.Series(best,index=r.columns), expected=float(best@mu), risk=risk(best), sharpe=sharpe(best), simulation=pd.DataFrame({'Risk':vols,'Return':rets,'Sharpe':scores}), frontier=pd.DataFrame(frontier,columns=['Risk','Return']), simulation_weights=pd.Series(start,index=r.columns))


def portfolio_metrics(r, weights, rf=0.0):
    """Weights are proportions, long-only and fully invested."""
    w = np.asarray(weights, dtype=float)
    if len(w)!=r.shape[1] or not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1):
        raise ValueError('Weights must be nonnegative and sum to 100%.')
    monthly = r @ w
    ret = float(monthly.mean()*12)
    vol = float(monthly.std()*np.sqrt(12))
    return {'Expected annual return': ret, 'Annual volatility': vol, 'Sharpe ratio': (ret-rf)/vol if vol>1e-12 else np.nan,
            'Cumulative return (monthly rebalanced)': float((1+monthly).prod()-1)}


def goal_programming(r, return_goal, mad_goal, return_priority=.5, max_weight=1.0):
    """Weighted non-preemptive goal programming using annual mean return and monthly MAD.

    x = [weights, absolute deviations per month, return shortfall, MAD excess].
    Minimise normalised unwanted goal deviations; no penalty for exceeding return
    goal or achieving lower risk. MAD is not annualised volatility.
    """
    values=r.to_numpy(dtype=float); t,n=values.shape
    if n<2 or t<2 or not 0<=return_priority<=1 or not 0<max_weight<=1 or n*max_weight<1-1e-10 or mad_goal<0:
        raise ValueError('Invalid goals or infeasible maximum stock weight.')
    mu=values.mean(axis=0); centered=values-mu
    size=n+t+2; short=n+t; excess=short+1
    # The tiny MAD tie-breaker forces deviation variables to their true minima.
    c=np.zeros(size); c[n:n+t]=1e-8/t
    c[short]=return_priority/max(abs(return_goal),.01)
    c[excess]=(1-return_priority)/max(mad_goal,.005)
    A=np.zeros((2*t+2,size)); b=np.zeros(2*t+2)
    A[:t,:n]=centered; A[t:2*t,:n]=-centered
    A[:t,n:n+t]=-np.eye(t); A[t:2*t,n:n+t]=-np.eye(t)
    A[-2,:n]=-12*mu; A[-2,short]=-1; b[-2]=-return_goal
    A[-1,n:n+t]=1/t; A[-1,excess]=-1; b[-1]=mad_goal
    eq=np.zeros((1,size)); eq[0,:n]=1
    sol=linprog(c,A_ub=A,b_ub=b,A_eq=eq,b_eq=[1],bounds=[(0,max_weight)]*n+[(0,None)]*(t+2),method='highs')
    if not sol.success: raise ValueError('Goal programming failed: '+sol.message)
    w=sol.x[:n]; ret=float(w@mu*12); mad=float(np.abs(centered@w).mean())
    return {'weights':pd.Series(w,index=r.columns),'annual_return':ret,'monthly_mad':mad,
            'return_shortfall':max(0.,return_goal-ret),'mad_excess':max(0.,mad-mad_goal)}


def monthly_from_prices(prices, end):
    """Month-end adjusted prices to month-start-labelled complete monthly returns."""
    prices=prices.sort_index().copy()
    prices.index=pd.DatetimeIndex(prices.index).tz_localize(None)
    end=pd.Timestamp(end).to_period('M')
    prices=prices.loc[prices.index.to_period('M')<end]
    monthly=prices.groupby(prices.index.to_period('M')).last()
    expected=pd.period_range(monthly.index.min(),monthly.index.max(),freq='M') if len(monthly) else []
    if not len(monthly) or not monthly.index.equals(expected) or not np.isfinite(monthly.to_numpy()).all() or (monthly<=0).any().any():
        raise ValueError('Missing or invalid month-end prices; choose another ticker or date range.')
    r=monthly.pct_change(fill_method=None).iloc[1:]
    if len(r)<12: raise ValueError('At least 12 complete monthly returns are needed.')
    r.index=r.index.to_timestamp(); r.index.name='Date'
    return r
