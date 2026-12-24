"""Reproduce ML calculations independently on the original data.

Run: python ml_audit_test.py 'path/to/Divya_FA (1).xlsx'
No data is altered or generated in the workbook.
"""
import sys
from pathlib import Path
from decimal import Decimal
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from analytics import FEATURES, TARGETS, load_banks, train_models
from model_inspection import compare_models, tree_nodes, ranked_features
from exports import excel_report
from openpyxl import load_workbook
from io import BytesIO


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def ratio(a,b):
    return a/b if b else np.nan


def counts(y,p):
    return np.array([[sum((y==i)&(p==j)) for j in [0,1]] for i in [0,1]])


def metric_values(y,p):
    tn,fp,fn,tp = counts(y,p).ravel()
    se,sp = ratio(tp,tp+fn),ratio(tn,tn+fp)
    return [se,sp,ratio(tp,tp+fp),ratio(tn+tp,len(y)),ratio(2*tp,2*tp+fp+fn),
            (se+sp)/2,se+sp-1]


def independent_pairs(y,score):
    pos,neg = score[y==1],score[y==0]
    wins = sum(1 if a>b else .5 if a==b else 0 for a in pos for b in neg)
    return wins,len(pos)*len(neg)


def models():
    return {
        'Logistic Regression':LogisticRegression(max_iter=2000,random_state=42,C=1.),
        'Decision Tree':DecisionTreeClassifier(criterion='gini',max_depth=3,min_samples_leaf=3,random_state=42),
        'Random Forest':RandomForestClassifier(n_estimators=200,criterion='gini',max_features='sqrt',bootstrap=True,max_depth=3,min_samples_leaf=3,random_state=42)
    }


def independent_fit(train, holdout, features, target):
    # Independently prepare arrays for the unchanged, complete workbook.
    x=train[features].to_numpy()
    mu=x.mean(axis=0)
    sigma=x.std(axis=0)
    sigma=np.where(sigma==0,1,sigma)
    train_x=(x-mu)/sigma
    test_x=(holdout[features].to_numpy()-mu)/sigma
    actual=train['label'].to_numpy(dtype=int)
    out={}
    for name,m in models().items():
        m.fit(train_x,actual)
        out[name]=(m,m.predict_proba(test_x)[:,1])
    return out


def audit(d):
    check(d.Bank.nunique()==6 and len(d)==60,'Expected original six-bank, ten-year workbook.')
    check(not d[FEATURES].isna().any().any(),'Audit expects the original complete ratios.')
    check(not d.duplicated(['Bank','Year']).any(),'Unique bank-years required.')
    summaries=[]
    for target in TARGETS:
        result=train_models(d,target)
        original=d[['Bank','Year',target]].copy()
        # Independent target calculation from exact decimal source values.
        for year,group in original.groupby('Year'):
            vals=[Decimal(str(v)) for v in group[target]]
            total=sum(vals)
            original.loc[group.index,'label']=[int(6*v>total) for v in vals]
            original.loc[group.index,'mean']=float(total/6)
        lag=d[['Bank','Year',*FEATURES]].copy()
        lag['Year']+=1
        # Keep target actuals separate from lagged feature with the same name.
        original=original.rename(columns={target:'actual'})
        data=original.merge(lag,on=['Bank','Year'],how='inner',validate='one_to_one').sort_values(['Bank','Year'])
        check(len(data)==result['train_n']==54,'All 54 lagged rows used.')
        expected_counts={'ROA (%)':{0:16,1:20},'ROE (%)':{0:16,1:20},'NIM (%)':{0:19,1:17}}
        check(result['test_classes']==expected_counts[target],'Actual class support changed.')
        oof=result['oof'].sort_values(['Year','Bank']).reset_index(drop=True)
        check(len(oof)==36,'Expected 36 evaluated observations.')
        for year in sorted(oof.Year.unique()):
            train=data.loc[data.Year<year]
            test=data.loc[data.Year==year].sort_values('Bank')
            observed=oof.loc[oof.Year==year]
            np.testing.assert_array_equal(test.Bank,observed.Bank)
            np.testing.assert_array_equal(test.label,observed['Actual class'])
            np.testing.assert_allclose(test['mean'],observed['Peer mean (actual)'])
            np.testing.assert_allclose(test.actual,observed['Actual value'])
            majority=int((train.label==1).sum()>(train.label==0).sum())
            np.testing.assert_array_equal(observed['Majority baseline'],np.repeat(majority,len(test)))
            prior=original.set_index(['Bank','Year']).label
            np.testing.assert_array_equal(observed['Previous year class'],[prior.loc[(b,year-1)] for b in test.Bank])
            for name,(_,p) in independent_fit(train,test,FEATURES,target).items():
                np.testing.assert_allclose(p,observed[name],rtol=1e-8,atol=1e-9)
        y=oof['Actual class'].to_numpy()
        np.testing.assert_allclose(result['baseline_accuracy'],np.mean(y==oof['Majority baseline']))
        np.testing.assert_allclose(result['persistence_accuracy'],np.mean(y==oof['Previous year class']))
        final_est=independent_fit(data,data,FEATURES,target)
        for name, details in result['results'].items():
            p=oof[name].to_numpy(); pred=(p>=.5).astype(int)
            np.testing.assert_array_equal(pred,oof[name+' class'])
            np.testing.assert_array_equal(counts(y,pred),details['cm'])
            np.testing.assert_allclose(metric_values(y,pred),result['metrics'].loc[name,['Sensitivity','Specificity','Precision','Accuracy','F1-score','Balanced accuracy','Youden J']])
            wins,pairs=0.,0
            for year,group in oof.groupby('Year'):
                w,n=independent_pairs(group['Actual class'].to_numpy(),group[name].to_numpy())
                wins+=w; pairs+=n
                if n:
                    fpr,tpr=details['roc_by_year'][year]
                    area=np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2)
                    np.testing.assert_allclose(area,w/n)
                    np.testing.assert_allclose(area,result['yearly_metrics'].query('Year==@year and Model==@name')['AUC'].iloc[0])
            np.testing.assert_allclose(result['metrics'].loc[name,'AUC'],wins/pairs)
            check(pairs==result['auc_pairs'],'Wrong AUC pair count.')
            estimator,probs=final_est[name]
            np.testing.assert_allclose(probs,details['model'].predict_proba(data[FEATURES])[:,1],rtol=1e-8,atol=1e-9)
            importance=estimator.coef_[0] if name=='Logistic Regression' else estimator.feature_importances_
            np.testing.assert_allclose(importance,details['importance'],rtol=1e-8,atol=1e-9)
            ranked=ranked_features(details['importance'],name)
            check(ranked['Ranking magnitude'].is_monotonic_decreasing,'Feature ranking order.')
            if name=='Logistic Regression':
                np.testing.assert_allclose(ranked['Odds ratio per 1 SD'],np.exp(ranked['Standardised coefficient']))
            if name=='Decision Tree':
                nodes=tree_nodes(details['model'],FEATURES).set_index('Node')
                for _,row in data.iterrows():
                    n=0
                    while not nodes.loc[n,'Leaf']:
                        nd=nodes.loc[n]
                        branch='Yes' if row[nd.Feature]*100<=nd.Threshold else 'No'
                        n=int(nodes[(nodes.Parent==n)&(nodes.Branch==branch)].index[0])
                    prob=details['model'].predict_proba(pd.DataFrame([row[FEATURES]],columns=FEATURES))[0,1]
                    np.testing.assert_allclose(nodes.loc[n,'Class 1 probability'],prob)
        for metric in ('AUC','Youden J'):
            _,leaders=compare_models(result,metric)
            check(leaders==result['metrics'].index[np.isclose(result['metrics'][metric],result['metrics'][metric].max())].tolist(),'Wrong model ranking.')
        # Export round-trip: exact numeric results rather than rounded display strings.
        wb=load_workbook(BytesIO(excel_report({'Model metrics':result['metrics'],'Annual peer means':result['annual_benchmarks'],'Predictions':result['oof'],'Yearly model metrics':result['yearly_metrics']})),data_only=True)
        check(wb['Predictions'].max_row==37,'Export row count.')
        check(wb['Model metrics'].max_row==4,'Export metric count.')
        changed=train_models(d,target,probability_threshold=.7)
        np.testing.assert_array_equal(result['metrics']['AUC'],changed['metrics']['AUC'])
        for name in result['results']:
            np.testing.assert_allclose(result['oof'][name],changed['oof'][name])
            np.testing.assert_array_equal(changed['oof'][name+' class'],(changed['oof'][name]>=.7).astype(int))
        # Shuffle inputs: labels and deterministic tie policy are row-order invariant.
        shuffled=train_models(d.sample(frac=1,random_state=10),target,trees=50)
        reference=train_models(d,target,trees=50)
        pd.testing.assert_frame_equal(shuffled['oof'],reference['oof'])
        # No future target values can affect forecasts through that target year.
        altered=d.copy()
        altered.loc[(altered.Year==2025)&altered.Bank.eq(d.Bank.iloc[0]),target]+=1
        other=train_models(altered,target,trees=50)
        np.testing.assert_allclose(reference['oof'][list(reference['results'])],other['oof'][list(reference['results'])])
        pd.testing.assert_frame_equal(reference['oof'].query('Year<2025'),other['oof'].query('Year<2025'))
        # With one missing actual, the year's benchmark must never use just five peers.
        incomplete=d.copy()
        incomplete.loc[(incomplete.Year==2025)&incomplete.Bank.eq(d.Bank.iloc[0]),target]=np.nan
        missing=train_models(incomplete,target,trees=50)
        check(2025 in missing['incomplete_years'] and 2025 not in missing['oof'].Year.values,'Incomplete peer year must be excluded.')
        print(f'PASS {target}: {result["test_classes"]}; AUC pairs={result["auc_pairs"]}; prior-year baseline={result["persistence_accuracy"]:.3f}')
        print(result['metrics'].round(4).to_string())
        summaries.append(result)
    return summaries


if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'data'/'Divya_FA (1).xlsx'
    audit(load_banks(path))
    print('PASS: all nine models independently checked against the actual project workbook.')
