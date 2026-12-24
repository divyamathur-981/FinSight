"""Small-sample, single-bank dynamic regression. No pooling or imputation."""
import itertools
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.stattools import durbin_watson


def estimate(data, target, predictors, p=1, q=1, automatic=False):
    d=data[[target,*predictors]].astype(float).replace([np.inf,-np.inf],np.nan)
    if d.isna().any().any(): raise ValueError('Selected series contain missing values; choose complete indicators.')
    if not np.all(np.diff(d.index.astype(int))==1): raise ValueError('Consecutive annual observations are required.')
    def design(a,b):
        x=pd.DataFrame(index=d.index)
        for j in range(1,a+1): x[f'Y.L{j}']=d[target].shift(j)
        for i,c in enumerate(predictors):
            for j in range(b+1): x[f'X{i}.L{j}']=d[c].shift(j)
        return sm.add_constant(x,has_constant='add')
    candidates=[]
    for a,b in (itertools.product(range(1,p+1),range(q+1)) if automatic else [(p,q)]):
        x=design(a,b).iloc[max(p,q):]; y=d[target].loc[x.index]
        if len(x)-x.shape[1]<3 or np.linalg.matrix_rank(x)<x.shape[1]: continue
        fit=sm.OLS(y,x).fit(); candidates.append((fit.bic,a,b,fit))
    if not candidates: raise ValueError('Insufficient residual degrees of freedom or collinear predictors. Reduce lags or predictors.')
    _,p,q,fit=min(candidates,key=lambda z:z[0]); coef=fit.params
    denom=1-sum(coef[f'Y.L{j}'] for j in range(1,p+1))
    roots=np.roots([1]+[-coef[f'Y.L{j}'] for j in range(1,p+1)])
    stable=bool(np.all(np.abs(roots)<1))
    effects=[]
    for i,c in enumerate(predictors):
        b=np.array([coef[f'X{i}.L{j}'] for j in range(q+1)])
        total=b.sum(); lag=np.dot(np.arange(q+1),b)/total if abs(total)>1e-10 and (np.all(b>=0) or np.all(b<=0)) else np.nan
        arlag=sum(j*coef[f'Y.L{j}'] for j in range(1,p+1))/denom if stable and abs(denom)>1e-10 else np.nan
        effects.append({'Predictor':c,'Immediate effect':b[0],'Long-run multiplier':total/denom if stable and abs(denom)>1e-10 else np.nan,'Distributed mean lag (years)':lag,'Dynamic mean lag (years)':lag+arlag if np.isfinite(lag) and np.all([coef[f'Y.L{j}']>=0 for j in range(1,p+1)]) else np.nan})
    adf=[]; granger=[]
    for c in d:
        for kind,s in [('Level',d[c]),('First difference',d[c].diff().dropna())]:
            try:
                a=adfuller(s,maxlag=0,autolag=None); adf.append([c,kind,a[0],a[1]])
            except ValueError: adf.append([c,kind,np.nan,np.nan])
    for c in predictors:
        # Pairwise predictive Granger test in first differences; one lag.
        z=d[[target,c]].diff().dropna(); y=z[target].iloc[1:]; x=pd.DataFrame({'own':z[target].shift(1),'other':z[c].shift(1)}).iloc[1:]; x=sm.add_constant(x,has_constant='add')
        if len(x)-3>=3 and np.linalg.matrix_rank(x)==3:
            f=sm.OLS(y,x).fit().f_test('other = 0'); granger.append([c,float(f.fvalue),float(f.pvalue)])
        else: granger.append([c,np.nan,np.nan])
    return dict(p=p,q=q,coefficients=pd.DataFrame({'Coefficient':coef,'Std error':fit.bse,'p-value':fit.pvalues}),effects=pd.DataFrame(effects),adf=pd.DataFrame(adf,columns=['Variable','Series','ADF','p-value']),granger=pd.DataFrame(granger,columns=['Predictor','F statistic','p-value']),fitted=pd.DataFrame({'Actual':fit.model.endog,'Fitted':fit.fittedvalues,'Residual':fit.resid},index=fit.fittedvalues.index),diagnostics={'Observations':int(fit.nobs),'Residual df':int(fit.df_resid),'R squared':fit.rsquared,'BIC':fit.bic,'Durbin-Watson':durbin_watson(fit.resid),'Stable AR':stable})
