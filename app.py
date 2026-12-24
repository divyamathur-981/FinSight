from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from analytics import load_banks, load_returns, train_models, risk_stats, wealth_drawdown, optimise, portfolio_metrics, goal_programming, TARGETS
from market_data import TICKERS, fetch_monthly
from exports import excel_report
import chart_insights as insight
from model_inspection import (ranked_features, top_features, compare_models,
                              tree_nodes, decision_tree_figure, confusion_figure, feature_figure, aggregate_roc)

st.set_page_config(page_title='FinSight',page_icon='📊',layout='wide')
ROOT=Path(__file__).resolve().parent
st.sidebar.title('FinSight')
st.sidebar.caption('Banking, portfolio & quantitative analytics')
page = st.sidebar.radio('Navigation', ['Banking Analytics', 'ML & Prediction', 'Stock Portfolio', 'ARDL & Dynamic Models', 'Algorithmic Trading'])
st.sidebar.divider()
with st.sidebar.expander('Appearance'):
    chart_style = st.selectbox('Chart theme', ['Dark', 'Light', 'Streamlit default'])
    brand = st.text_input('Workspace name', value='FinSight', max_chars=60)
    st.caption('Full app theme: use Streamlit Settings. The repository defaults to dark.')
st.sidebar.markdown('**How to use**')
st.sidebar.caption('1. Explore the six banks.\n\n2. Compare models and predict performance.\n\n3. Analyse and optimise the nine-stock portfolio.\n\n4. Explore dynamic bank relationships.\n\n5. Backtest trading strategies.')
st.title(page)
st.caption(f'{brand} | Academic application')

@st.cache_data
def bank_data(path, modified): return load_banks(path)
@st.cache_data
def return_data(path, modified): return load_returns(path)
@st.cache_resource
def fitted(d,target,settings): return train_models(d,target,**settings)
@st.cache_data
def portfolio(d,rf,simulations): return optimise(d,rf,simulations)
@st.cache_data(ttl=1800, show_spinner=False)
def live_monthly(tickers,start,end): return fetch_monthly(tickers,start,end)

def local_file(name, alternate):
    for p in [ROOT/'data'/name, ROOT/'data'/alternate, ROOT/name,ROOT/alternate]:
        if p.exists(): return p
    return None

bp=local_file('bank_fundamentals.xlsx','Divya_FA (1).xlsx')
rp=local_file('portfolio_returns.csv','Divya Mathur.csv')
banks=None; returns=None; excluded=None
# Uploads override local files for this session and are never written to disk.
with st.sidebar.expander('Project data files', expanded=not (bp and rp)):
    bank_upload = st.file_uploader('Bank fundamentals workbook', type=['xlsx'], key='bank_file')
    return_upload = st.file_uploader('Stock returns CSV', type=['csv'], key='return_file')
    st.caption('Upload to override the local file. Use the documented column names and decimal ratios / returns. Clear the upload to restore the original.')
    if bp: st.success('Local bank workbook found')
    if rp: st.success('Local stock returns found')
st.sidebar.divider()
st.sidebar.caption('Developed by')
st.sidebar.caption('Divya Mathur')
if bank_upload is not None:
    try: banks=load_banks(BytesIO(bank_upload.getvalue()))
    except Exception as e: st.error(f'Bank data error: {e}')
elif bp:
    try: banks=bank_data(str(bp),bp.stat().st_mtime_ns)
    except Exception as e: st.error(f'Bank data error: {e}')
if return_upload is not None:
    try: returns,excluded=load_returns(BytesIO(return_upload.getvalue()))
    except Exception as e: st.error(f'Portfolio data error: {e}')
elif rp:
    try: returns,excluded=return_data(str(rp),rp.stat().st_mtime_ns)
    except Exception as e: st.error(f'Portfolio data error: {e}')


def chart(fig, interpretation=None, **kwargs):
    if chart_style == 'Streamlit default':
        st.plotly_chart(fig, use_container_width=True, **kwargs)
    else:
        fig.update_layout(template='plotly_dark' if chart_style=='Dark' else 'plotly_white')
        st.plotly_chart(fig, theme=None, use_container_width=True, **kwargs)
    if interpretation:
        st.caption('**Interpretation:** '+interpretation)


def export_button(sheets, name):
    st.download_button('Download Excel report', data=excel_report(sheets), file_name=name+'.xlsx',
                       mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', key='export_'+name, on_click='ignore')


def notes(**items):
    return pd.DataFrame({'Value':list(items.values())}, index=list(items))

def heatmap(d):
    fig=go.Figure(go.Heatmap(z=d.to_numpy(),x=d.columns,y=d.index,zmin=-1,zmax=1,colorscale='RdBu',reversescale=True,hovertemplate='%{x} / %{y}: %{z:.2f}<extra></extra>'))
    fig.update_layout(height=max(400,len(d)*28),margin=dict(l=10,r=10,t=15,b=10))
    chart(fig, insight.correlation(d))

def efficient_frontier_chart(opt):
    """Keep the legend separate from the colour scale and label the optimum."""
    sim = opt['simulation']
    frontier = opt['frontier']
    x, y = opt['risk'], opt['expected']
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sim['Risk'], y=sim['Return'], mode='markers',
        name='Simulated portfolios',
        marker=dict(size=6, opacity=.65, color=sim['Sharpe'], colorscale='Blues',
                    reversescale=True, showscale=True,
                    colorbar=dict(title=dict(text='Sharpe ratio', side='top'),
                                  x=1.03, xanchor='left', y=.43, len=.72,
                                  thickness=14, outlinewidth=0)),
        customdata=sim[['Sharpe']].to_numpy(),
        hovertemplate='Volatility: %{x:.2%}<br>Return: %{y:.2%}<br>Sharpe: %{customdata[0]:.3f}<extra>Simulation</extra>'))
    fig.add_trace(go.Scatter(
        x=frontier['Risk'], y=frontier['Return'], mode='lines',
        name='Efficient frontier', line=dict(color='#60A5FA', width=3),
        hovertemplate='Volatility: %{x:.2%}<br>Return: %{y:.2%}<extra>Efficient frontier</extra>'))
    # Draw the optimum last, above the simulation cloud and frontier.
    fig.add_trace(go.Scatter(
        x=[x], y=[y], mode='markers', name='Maximum Sharpe',
        marker=dict(size=25, symbol='star', color='#FBBF24',
                    line=dict(color='#FFFFFF', width=2)),
        hovertemplate=f'Optimal portfolio<br>Volatility: {x:.2%}<br>Return: {y:.2%}<br>Sharpe: {opt["sharpe"]:.3f}<extra></extra>'))
    xmin = min(sim['Risk'].min(), frontier['Risk'].min(), x)
    xmax = max(sim['Risk'].max(), frontier['Risk'].max(), x)
    ymin = min(sim['Return'].min(), frontier['Return'].min(), y)
    ymax = max(sim['Return'].max(), frontier['Return'].max(), y)
    dx, dy = max(xmax-xmin, .01), max(ymax-ymin, .01)
    # Put the callout towards the interior when the point is near an edge.
    ax = -82 if x > xmin + .55*dx else 82
    ay = 48 if y > ymin + .65*dy else -48
    fig.add_annotation(x=x, y=y, ax=ax, ay=ay, text='<b>Optimal portfolio</b>',
                       showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=1.5,
                       arrowcolor='#FBBF24', font=dict(color='#FBBF24', size=13),
                       bgcolor='#10151D', bordercolor='#FBBF24', borderpad=5)
    fig.update_layout(
        title=dict(text=f'{len(sim):,} simulated portfolios and efficient frontier', x=0),
        legend=dict(orientation='h', x=0, xanchor='left', y=1.10, yanchor='bottom',
                    font=dict(size=12)),
        margin=dict(l=60, r=125, t=145, b=65), height=580,
        hovermode='closest')
    fig.update_xaxes(title_text='Annualised volatility', tickformat='.0%',
                     range=[max(0, xmin-.12*dx), xmax+.15*dx])
    fig.update_yaxes(title_text='Estimated annual return', tickformat='.0%',
                     range=[ymin-.12*dy, ymax+.15*dy])
    return fig

if page == 'Banking Analytics':
    if banks is None: st.info('Place Divya_FA (1).xlsx in the data folder, or supply it under Project data files in the sidebar.')
    else:
        a,b,c=st.columns(3); a.metric('Banks',banks.Bank.nunique()); b.metric('Financial years',banks.Year.nunique()); c.metric('Bank-year observations',len(banks))
        selected=st.multiselect('Banks',sorted(banks.Bank.unique()),default=sorted(banks.Bank.unique()))
        years=sorted(banks.Year.unique())
        yr=st.select_slider('Financial year range',options=years,value=(int(banks.Year.min()),int(banks.Year.max())),format_func=lambda y:f'FY{y}-{str(y+1)[-2:]}') if len(years)>1 else (years[0],years[0])
        d=banks[banks.Bank.isin(selected)&banks.Year.between(*yr)]
        cols=[c for c in banks.select_dtypes('number') if c!='Year' and banks[c].notna().any() and not c.startswith('Unnamed')]
        if not d.empty and cols:
            metric=st.selectbox('Financial indicator',cols,index=cols.index('ROA (%)') if 'ROA (%)' in cols else 0)
            plot=d.copy(); percent=metric.endswith('(%)'); plot[metric]=plot[metric]*(100 if percent else 1)
            chart(px.line(plot,x='Fiscal Year',y=metric,color='Bank',markers=True), insight.bank_trend(plot,metric,percent))
            latest=plot[plot.Year==plot.Year.max()]; chart(px.bar(latest,x='Bank',y=metric,color='Bank',title='Latest selected year'), insight.bank_latest(latest,metric,percent))
            display=d[['Bank','Fiscal Year',*cols]].copy(); pcols=[c for c in cols if c.endswith('(%)')]; display[pcols]=display[pcols]*100
            st.dataframe(display,use_container_width=True,hide_index=True)
            st.subheader('Correlation heatmap'); corr=d[cols].corr(); heatmap(corr)
            st.caption('Ratios shown as percentages; correlations describe associations, not causation. Data values have not been independently audited.')
            st.subheader('Descriptive statistics & insights')
            summary=display[cols].describe().T
            st.dataframe(summary.round(4))
            with st.expander('Download results'):
                export_button({'Filtered bank data':display,'Descriptive statistics':summary,'Correlation':corr,
                               'Methodology':notes(Source='Uploaded workbook' if bank_upload else str(bp.name), Units='Ratios displayed as percentage points; correlations dimensionless', Years=str(yr), Indicator=metric)},'bank_analytics')
        else: st.info('Select at least one bank with available financial indicators.')
elif page == 'ML & Prediction':
    if banks is None: st.info('Supply the bank workbook under Project data files in the sidebar or in the data folder.')
    else:
        st.header('Bank performance classification')
        target=st.radio('Profitability target',TARGETS,horizontal=True)
        with st.expander('Advanced model settings (optional)'):
            threshold=st.slider('Probability cut-off for class 1',.05,.95,.50,.05, key='threshold')
            a,b,c,d=st.columns(4)
            depth=a.slider('Tree max depth',1,8,3); leaf=b.slider('Min leaf samples',1,8,3)
            trees=c.slider('Forest trees',50,500,200,50); regularisation=d.selectbox('Logistic C',[.01,.1,1.,10.,100.],index=2)
            st.caption('Defaults are conservative for the small dataset. Changing settings after inspecting validation results can overfit the evaluation. The ROC curve itself does not depend on the probability cut-off.')
        settings=dict(probability_threshold=threshold,depth=depth,leaf=leaf,trees=trees,regularisation=regularisation)
        try:
            fit=fitted(banks,target,settings) if bp and bank_upload is None else train_models(banks,target,**settings)
        except Exception as e:
            st.error(f'Unable to train models: {e}'); fit=None
        if fit:
            a,b,c=st.columns(3)
            a.metric('Peer group','6 banks')
            b.metric('Final training rows',fit['train_n'])
            c.metric('Validated rows',fit['test_n'])
            st.caption(f'Predict next-year {target} from prior-year ratios. Class 1 = above the six-bank average in that future fiscal year; class 0 = at or below it. The future average is unknown at prediction time.')
            st.subheader('Model evaluation')
            counts=fit['test_classes']; evaluated=int(fit['folds']['Status'].eq('Evaluated').sum())
            st.caption(f'Expanding-window validation: {evaluated} year(s) evaluated after three initial training years. Actual class 0: {counts[0]} | Actual class 1: {counts[1]}. Probability cut-off: {threshold:.0%}.')
            if fit['incomplete_years']:
                st.warning('Years excluded because a complete six-bank target-year mean could not be computed: '+', '.join(map(str,fit['incomplete_years'])))
            if evaluated<len(fit['folds']):
                st.warning('Some years could not be evaluated because the earlier training sample had only one class or no usable predictors. See validation details.')
            display_metrics=fit['metrics'].apply(lambda col: col.map(lambda v: f'{v:.3f}' if pd.notna(v) else 'N/A'))
            st.dataframe(display_metrics,use_container_width=True)
            st.caption('Sensitivity = true positive rate; specificity = true negative rate; precision = positive predictive value; F1 = harmonic mean of precision and sensitivity. Balanced accuracy = (sensitivity + specificity)/2; Youden J = sensitivity + specificity − 1. Confusion-matrix metrics combine all held-out rows. AUC compares positive/negative pairs within the same year and weights each year by its number of pairs. N/A means undefined.')
            if np.isfinite(fit['baseline_accuracy']):
                st.caption(f'Training-majority baseline accuracy: {fit["baseline_accuracy"]:.1%} (ties predict class 0).')
            if np.isfinite(fit['persistence_accuracy']):
                st.caption(f'Previous-year peer class baseline: {fit["persistence_accuracy"]:.1%} accuracy on {fit["persistence_n"]} comparable rows.')
                if fit['persistence_n']==fit['test_n'] and fit['persistence_accuracy']>=fit['metrics']['Accuracy'].max():
                    st.warning('The simple previous-year class baseline matches or exceeds every ML model’s validation accuracy. Do not assume a more complex model improves prediction.')
            with st.expander('Validation details and annual peer benchmarks'):
                fold_display=fit['folds'].copy()
                fold_display['Peer mean (actual)']=fold_display['Peer mean (actual)'].map(lambda v:f'{v:.2%}')
                st.dataframe(fold_display,hide_index=True,use_container_width=True)
                st.caption('The actual peer mean is used only to label outcomes after the year ends. Each fold trains only on earlier years, including its imputation/scaling. Test years with only one class still contribute to confusion-matrix metrics but not to AUC.')
                st.dataframe(fit['annual_benchmarks'].apply(lambda c:c.map(lambda v:f'{v:.2%}')),use_container_width=True)
                st.dataframe(fit['yearly_metrics'].round(4),hide_index=True,use_container_width=True)
            roc_years=sorted({y for v in fit['results'].values() for y in v['roc_by_year']})
            aggregate_curves={}
            for model_name,res in fit['results'].items():
                model_years=fit['yearly_metrics'].loc[fit['yearly_metrics'].Model==model_name]
                pair_counts=model_years.set_index('Year')['Pairs'].to_dict()
                curve=aggregate_roc(res['roc_by_year'],pair_counts)
                if curve is not None:
                    aggregate_curves[model_name]=curve
            if roc_years:
                st.subheader('ROC comparison')
                st.caption(f'Aggregate AUC uses {fit["auc_pairs"]} same-year positive/negative pairs across {fit["auc_years"]} years. Choose the aggregate view or an individual held-out fiscal year.')
                yr=st.selectbox('ROC validation period',['Aggregate',*roc_years],index=0,format_func=lambda y:'Aggregate — all validation years' if y=='Aggregate' else f'FY {y}–{str(y+1)[-2:]}')
                fig=go.Figure()
                fig.add_scatter(x=[0,1],y=[0,1],name='Chance',line=dict(dash='dash',color='gray'),mode='lines')
                if yr=='Aggregate':
                    for model_name,(fpr,tpr) in aggregate_curves.items():
                        auc=fit['metrics'].loc[model_name,'AUC']
                        fig.add_scatter(x=fpr,y=tpr,mode='lines+markers',name=f'{model_name} (AUC {auc:.3f})')
                    title='Aggregate out-of-sample ROC (pair-weighted)'
                    caption=insight.aggregate_roc(fit['metrics'],fit['auc_years'],fit['auc_pairs'])
                else:
                    for model_name,res in fit['results'].items():
                        if yr in res['roc_by_year']:
                            fpr,tpr=res['roc_by_year'][yr]
                            row=fit['yearly_metrics'].query('Year == @yr and Model == @model_name').iloc[0]
                            fig.add_scatter(x=fpr,y=tpr,mode='lines+markers',name=f'{model_name} (AUC {row["AUC"]:.3f})')
                    title=f'Out-of-sample ROC — FY {yr}–{str(yr+1)[-2:]}'
                    caption=insight.roc(fit['yearly_metrics'],yr)
                fig.update_layout(title=title,xaxis_title='False positive rate (1 − specificity)',yaxis_title='Sensitivity',height=420,xaxis=dict(range=[0,1]),yaxis=dict(range=[0,1]))
                chart(fig, caption)
                if yr=='Aggregate':
                    st.caption('Each yearly ROC is weighted by its number of positive/negative pairs at common false-positive rates. The area matches the aggregate AUC in the model table; the averaged curve does not represent one common probability cutoff across years.')
                else:
                    st.caption('Each curve is for six or fewer banks in a single year; perfect individual-year AUCs can occur with such small samples.')
            else:
                st.warning('AUC/ROC is undefined: no evaluated year has both actual classes.')
            st.subheader('Model comparison')
            ranking_label=st.radio('Compare models by',['Within-year AUC','Youden index (at selected cut-off)'],horizontal=True)
            ranking_metric='AUC' if ranking_label=='Within-year AUC' else 'Youden J'
            comparison, leaders=compare_models(fit,ranking_metric)
            if len(leaders)==1:
                st.info(f'Highest observed {ranking_label}: {leaders[0]} ({comparison.loc[leaders[0],ranking_metric]:.3f}). This is a descriptive leader, not a proven best model.')
            elif leaders:
                st.info(f'No unique leader by {ranking_label}: equal highest scores for '+', '.join(leaders)+'.')
            else:
                st.warning('No model can be ranked by the selected metric.')
            _, auc_leaders=compare_models(fit,'AUC')
            _, youden_leaders=compare_models(fit,'Youden J')
            if set(auc_leaders)!=set(youden_leaders) and auc_leaders and youden_leaders:
                st.caption('Ranking and classification performance differ: highest AUC — '+', '.join(auc_leaders)+'; highest Youden index — '+', '.join(youden_leaders)+'. Choose the metric that matches the decision objective.')
            if min(counts.values())<5:
                st.warning('Very few observations in at least one validation class. Even a perfect score is weak evidence of reliability.')
            st.caption('Small sample: model rankings can change with the fiscal years, probability cut-off or hyperparameters. The same validation results are used for comparison, so the leader has not been independently confirmed.')
            comparison_display=comparison.copy()
            for column in ['AUC','Youden J','Balanced accuracy','Accuracy','F1-score']:
                comparison_display[column]=comparison_display[column].map(lambda v:f'{v:.3f}' if pd.notna(v) else 'N/A')
            st.dataframe(comparison_display,use_container_width=True)
            st.subheader('Inspect model')
            name=st.selectbox('Inspect model',list(fit['results']),label_visibility='collapsed'); res=fit['results'][name]
            ranks=ranked_features(res['importance'],name)
            strongest=top_features(res['importance'],name)
            st.markdown('**Most important feature(s):** '+(', '.join(strongest) if strongest else 'No nonzero importance'))
            st.caption('Final refitted model on all eligible historical data. '+('Ranked by absolute standardised coefficient; the sign indicates the direction of association with class 1. Odds ratios (in the feature table) describe a one-standard-deviation increase, holding other predictors constant.' if name=='Logistic Regression' else 'Ranked by total normalised impurity reduction; zero means the feature contributed no split improvement.')+' Gold identifies the strongest feature(s).')
            left,right=st.columns(2)
            with left:
                chart(confusion_figure(res['cm']), insight.confusion(res['cm']))
            with right:
                chart(feature_figure(ranks,name), insight.feature(ranks,name))
            with st.expander('Feature ranking — '+name):
                st.dataframe(ranks.round(5),hide_index=True,use_container_width=True)
            if name=='Decision Tree':
                st.subheader('Decision tree structure')
                nodes=tree_nodes(res['model'],fit['features'],threshold)
                actual_depth=int(nodes.Depth.max())
                st.caption(f'Final fitted tree: {len(nodes)} nodes, depth {actual_depth}. Each split uses a prior-year indicator in original units. Yes means ≤ threshold; No means > threshold. Leaves show class at the selected probability cut-off; n is the training sample count at that node.')
                if actual_depth>1:
                    shown=st.slider('Tree depth to display',1,actual_depth,min(3,actual_depth),help='Zoom or pan the diagram to read dense branches. All nodes are available in the table below.')
                else:
                    shown=actual_depth
                chart(decision_tree_figure(nodes,shown), insight.tree(nodes))
                if shown<actual_depth:
                    st.caption('Some deeper branches are collapsed. Increase the displayed depth or inspect the complete node table.')
                with st.expander('Complete decision tree nodes'):
                    table=nodes.copy()
                    table['Threshold']=table['Threshold'].round(6)
                    table['Class 1 probability']=table['Class 1 probability'].map(lambda v:f'{v:.1%}')
                    st.dataframe(table,hide_index=True,use_container_width=True)
            st.subheader('Predict next-year performance')
            st.caption(f'Final models trained on all {fit["train_n"]} eligible rows. Class 1 means above the future six-bank peer average, not a fixed numeric threshold. The actual future average is unknown.')
            with st.form('prediction'):
                inputs={}; boxes=st.columns(3)
                for i,f in enumerate(fit['features']):
                    with boxes[i%3]: inputs[f]=st.number_input(f,value=float(fit['defaults'][f]*100),format='%.3f',key=f'{target}-{f}')/100
                submitted=st.form_submit_button('Predict with all three models')
            prediction_report=None
            if submitted:
                x=pd.DataFrame([inputs],columns=fit['features']); rows=[]
                for n,res in fit['results'].items():
                    prob=float(res['model'].predict_proba(x)[0,1]); rows.append({'Model':n,'Probability of class 1':f'{prob:.1%}','Class':int(prob>=threshold),'Interpretation':'Above next-year peer mean' if prob>=threshold else 'At or below next-year peer mean'})
                prediction_report=pd.DataFrame(rows)
                st.dataframe(prediction_report,hide_index=True)
                st.caption('Illustrative model probabilities, not calibrated forecasts. Inputs are prior-year percentages.')
            with st.expander('Download results'):
                sheets={'Model metrics':fit['metrics'],'Model comparison':comparison,'Decision tree nodes':tree_nodes(fit['results']['Decision Tree']['model'],fit['features'],threshold),'Feature interpretation':pd.DataFrame({n:v['importance'] for n,v in fit['results'].items()}),
                        'Validation by year':fit['folds'],'Annual peer means':fit['annual_benchmarks'],'Yearly model metrics':fit['yearly_metrics'],'Out-of-sample predictions':fit['oof'],
                        'Methodology':notes(Target=target,Benchmark_type='Complete six-bank actual mean in the target year; future mean unknown at prediction',Probability_cutoff=threshold,Validation='Expanding window; three initial years; train only on preceding target years',First_validation_year=fit['split'],Final_training_rows=fit['train_n'],Validated_rows=fit['test_n'],Majority_baseline_accuracy=fit['baseline_accuracy'],Majority_tie='Class 0',Persistence_baseline_accuracy=fit['persistence_accuracy'],Persistence_rows=fit['persistence_n'],AUC_method='Within-year positive-negative pair weighted AUC',AUC_pairs=fit['auc_pairs'],AUC_years=fit['auc_years'],Comparison_metric=ranking_metric,Settings=str(settings),Limitation='Small sample; validation leader not independently confirmed; probabilities are not calibrated.')}
                for i,(n,v) in enumerate(fit['results'].items(),1):
                    sheets[f'{i} Feature ranking']=ranked_features(v['importance'],n)
                    sheets[f'{i} Confusion matrix']=pd.DataFrame(v['cm'],index=['Actual 0','Actual 1'],columns=['Predicted 0','Predicted 1'])
                    if v['roc_by_year']:
                        sheets[f'{i} ROC by year']=pd.concat([pd.DataFrame({'Year':y,'False positive rate':curve[0],'Sensitivity':curve[1]}) for y,curve in v['roc_by_year'].items()],ignore_index=True)
                    if n in aggregate_curves:
                        fpr,tpr=aggregate_curves[n]
                        sheets[f'{i} Aggregate ROC']=pd.DataFrame({'False positive rate':fpr,'Sensitivity':tpr})
                if prediction_report is not None: sheets['Prediction']=prediction_report; sheets['Prediction inputs']=x
                export_button(sheets,'bank_ml_'+target.split()[0])
elif page == 'Stock Portfolio':
    st.header('Stock portfolio analytics')
    source=st.radio('Data source',['Project CSV / uploaded CSV','Yahoo Finance (optional)'],horizontal=True)
    source_label='Project CSV' if return_upload is None else 'Uploaded CSV'
    if source.startswith('Yahoo'):
        st.caption('Fetch adjusted daily prices on demand and calculate complete monthly returns. Not real-time quotes. This separate dataset never replaces or appends to your class CSV.')
        with st.form('market_request'):
            tickers=st.multiselect('NSE tickers',TICKERS,default=['SBIN.NS','BEL.NS','NTPC.NS','ITC.NS'])
            col1,col2=st.columns(2)
            start=col1.date_input('First return month',value=pd.Timestamp('2021-10-01').date())
            end=col2.date_input('End month (exclusive)',value=pd.Timestamp.now().to_period('M').start_time.date())
            fetch=st.form_submit_button('Fetch market data')
        if fetch:
            st.session_state.pop('market_returns',None)
            try:
                with st.spinner('Fetching Yahoo Finance history...'):
                    st.session_state['market_returns']=live_monthly(tuple(tickers),str(start),str(end))
            except Exception as e: st.error(f'Market data unavailable: {e}. Check your connection, tickers, or use the class CSV.')
        returns=st.session_state.get('market_returns'); excluded=pd.DataFrame(); source_label='Yahoo Finance adjusted close, complete monthly returns'
        if returns is not None: st.caption('Loaded stocks: '+', '.join(returns.columns))
    if returns is None: st.info('Place Divya Mathur.csv in the data folder, upload a CSV in the sidebar, or fetch Yahoo Finance data above.')
    else:
        st.caption(f'{source_label} | {len(returns)} monthly decimal-return rows | {returns.index.min():%b %Y} to {returns.index.max():%b %Y} | {len(excluded)} non-month-start observation(s) excluded.')
        assets=st.multiselect('Stocks',list(returns.columns),default=list(returns.columns),key='assets_'+source+'|'+','.join(returns.columns))
        rf=st.number_input('Annual risk-free rate (%)',value=0.0,step=.25,help='Annual risk-free rate used to calculate excess return and Sharpe ratio.')/100
        if len(assets)<2: st.info('Select at least two stocks.')
        else:
            with st.expander('Portfolio settings (optional)'):
                investment=st.number_input('Investment amount (INR)',min_value=1.0,value=100000.0,step=10000.0)
                simulations=st.select_slider('Monte Carlo simulations',[500,1000,2000,5000,10000],value=2000)
                use_range=st.checkbox('Restrict analysis to selected dates')
                if use_range:
                    dates=list(returns.index.to_pydatetime()); period=st.select_slider('Monthly date range',options=dates,value=(dates[0],dates[-1]),format_func=lambda d:d.strftime('%b %Y'))
            r=returns[assets]
            if use_range: r=r.loc[period[0]:period[1]]
            if len(r)<12: st.warning('Select at least 12 complete monthly returns.'); st.stop()
            wealth,dd=wealth_drawdown(r)
            for title,data in [('Cumulative returns',wealth),('Drawdowns',dd)]:
                fig=px.line(data,title=title); fig.update_yaxes(tickformat='.0%'); chart(fig, insight.cumulative(data) if title=='Cumulative returns' else insight.drawdown(data))
            stats=risk_stats(r)
            st.subheader('Return and risk statistics'); st.dataframe(stats.style.format('{:.2%}'))
            with st.expander('Additional descriptive statistics'):
                desc=pd.DataFrame({'Variance (monthly decimal returns)':r.var(),'Skewness':r.skew(),'Excess kurtosis':r.kurt(),'Maximum drawdown':dd.min()})
                st.dataframe(desc.style.format({'Variance (monthly decimal returns)':'{:.6f}','Skewness':'{:.3f}','Excess kurtosis':'{:.3f}','Maximum drawdown':'{:.2%}'}))
            st.subheader('Stock correlation'); heatmap(r.corr())
            try: opt=portfolio(r,rf,simulations) if source_label!='Uploaded CSV' else optimise(r,rf,simulations)
            except Exception as e: st.error(f'Optimisation error: {e}'); opt=None
            if opt:
                st.subheader('Maximum-Sharpe portfolio'); a,b,c=st.columns(3); a.metric('Estimated annual return',f'{opt["expected"]:.2%}'); b.metric('Annual volatility',f'{opt["risk"]:.2%}'); c.metric('Sharpe ratio',f'{opt["sharpe"]:.2f}')
                chart(efficient_frontier_chart(opt), insight.frontier(opt))
                if rf>=r.mean().max()*12:
                    st.warning('All estimated excess returns are non-positive. Maximum Sharpe may lie off the mean-variance efficient frontier; the star shows the actual optimum, not a forced frontier point.')
                weights=opt['weights']; chart(px.bar(weights,x=weights.index,y=weights.values,labels={'x':'Stock','y':'Weight'},title='Optimised long-only weights').update_yaxes(tickformat='.0%'), insight.allocation(weights))
                allocation=pd.DataFrame({'Optimised weight':weights,'Best simulated weight':opt['simulation_weights'],'Allocation (INR)':weights*investment})
                st.dataframe(allocation.style.format({'Optimised weight':'{:.2%}','Best simulated weight':'{:.2%}','Allocation (INR)':'{:,.2f}'}))
                st.caption('Historical arithmetic monthly means × 12 and covariance × 12; long-only, fully invested; SciPy constrained optimisation. Estimates are in-sample, not future guarantees. No transaction costs included.')
                st.subheader('Compare alternative portfolios')
                comparison=opt['comparison'].copy(); allocations=opt['allocations'].copy()
                st.dataframe(comparison.style.format({'Expected annual return':'{:.2%}','Annual volatility':'{:.2%}','Sharpe ratio':'{:.3f}'}))
                chart(px.bar(allocations.T, barmode='stack',title='Allocation by portfolio').update_yaxes(tickformat='.0%'), insight.alternatives(allocations))
                st.info(f'Maximum Sharpe is {opt["sharpe"]:.3f} at the selected risk-free rate. Minimum variance has annual volatility {comparison.loc["Minimum variance","Annual volatility"]:.2%}. Maximum return concentrates in the stock with the highest historical mean; equal weight is a transparent benchmark.')
                custom_weights=None; custom_stats=None
                with st.expander('Custom portfolio (optional)'):
                    st.caption('Enter weights in percentage points. The portfolio is assumed to rebalance monthly.')
                    with st.form('custom_weights'):
                        columns=st.columns(min(3,len(assets))); raw={}
                        for i,asset in enumerate(assets):
                            raw[asset]=columns[i%len(columns)].number_input(asset+' (%)',min_value=0.,max_value=100.,value=100/len(assets),step=1.,key='w_'+asset)
                        normalise=st.checkbox('Normalise weights to 100%',value=True)
                        st.form_submit_button('Calculate custom portfolio')
                    total=sum(raw.values()); st.caption(f'Entered weight total: {total:.4f}%')
                    if total>0 and (normalise or np.isclose(total,100,atol=1e-5)):
                        custom_weights=pd.Series(raw)/total
                        custom_stats=pd.DataFrame([portfolio_metrics(r,custom_weights.reindex(r.columns),rf)],index=['Custom portfolio'])
                        st.dataframe(custom_stats.style.format({c:'{:.3f}' if c=='Sharpe ratio' else '{:.2%}' for c in custom_stats}))
                        st.dataframe(pd.DataFrame({'Weight':custom_weights,'Allocation (INR)':custom_weights*investment}).style.format({'Weight':'{:.2%}','Allocation (INR)':'{:,.2f}'}))
                    else: st.warning('Weights must be positive in total and sum to 100%, or enable normalisation.')
                goal=None
                with st.expander('Goal programming (optional)'):
                    st.caption('Non-preemptive weighted goal programming: minimise annual return shortfall and excess monthly mean absolute deviation (MAD). MAD is a different risk measure from volatility.')
                    a,b=st.columns(2)
                    return_goal=a.number_input('Annual return goal (%)',value=15.,step=1.)/100
                    mad_goal=b.number_input('Monthly MAD limit (%)',min_value=0.,value=4.,step=.5)/100
                    priority=st.slider('Return goal priority (%)',0,100,50,5)/100
                    max_weight=st.slider('Maximum allocation per stock (%)',min_value=int(np.ceil(100/len(assets))),max_value=100,value=100)/100
                    try:
                        goal=goal_programming(r,return_goal,mad_goal,priority,max_weight)
                        a,b=st.columns(2); a.metric('Achieved annual return',f'{goal["annual_return"]:.2%}'); b.metric('Achieved monthly MAD',f'{goal["monthly_mad"]:.2%}')
                        a,b=st.columns(2); a.metric('Return shortfall',f'{goal["return_shortfall"]:.2%}'); b.metric('MAD excess',f'{goal["mad_excess"]:.2%}')
                        st.dataframe(pd.DataFrame({'Goal-programming weight':goal['weights'],'Allocation (INR)':goal['weights']*investment}).style.format({'Goal-programming weight':'{:.2%}','Allocation (INR)':'{:,.2f}'}))
                        st.caption('Unmet soft goals are permitted; the stock cap, nonnegative weights and full investment are hard constraints.')
                    except Exception as e: st.warning(f'Goal programming: {e}')
                with st.expander('Download results'):
                    sheets={'Monthly returns':r,'Risk statistics':stats,'Descriptive statistics':desc,'Correlation':r.corr(),'Cumulative returns':wealth,'Drawdowns':dd,'Optimal allocation':allocation,'Portfolio comparison':comparison,'Alternative weights':allocations,'Efficient frontier':opt['frontier'],'Methodology':notes(Source=source_label,Start=str(r.index.min()),End=str(r.index.max()),Annual_risk_free_rate=rf,Investment_INR=investment,Simulations=simulations,Goal_return=return_goal,Goal_monthly_MAD=mad_goal,Goal_return_priority=priority,Goal_max_stock_weight=max_weight,Assumptions='Monthly returns; arithmetic annualisation; long-only; no trading costs; historical estimates')}
                    if custom_stats is not None: sheets['Custom metrics']=custom_stats; sheets['Custom weights']=custom_weights.to_frame('Weight')
                    if goal is not None:
                        sheets['Goal weights']=goal['weights'].to_frame('Weight'); sheets['Goal results']=pd.DataFrame({'Value':{k:v for k,v in goal.items() if k!='weights'}})
                    export_button(sheets,'portfolio_analytics')

elif page == 'ARDL & Dynamic Models':
    from dynamic_models import estimate
    if banks is None:
        st.info('Supply the original bank workbook in the sidebar.')
    else:
        bank=st.selectbox('Bank',sorted(banks.Bank.unique()),key='ardl_bank')
        d=banks[banks.Bank==bank].set_index('Year').sort_index()
        cols=[c for c in d.select_dtypes(include='number') if d[c].notna().all() and d[c].nunique()>1]
        if len(cols)<2: st.warning('Not enough complete numeric indicators.')
        else:
            target=st.selectbox('Dependent variable',cols,index=cols.index(TARGETS[0]) if TARGETS[0] in cols else 0)
            options=[c for c in cols if c!=target]
            predictors=st.multiselect('Independent variables',options,default=options[:1],max_selections=2)
            automatic=st.checkbox('Automatic lag selection (BIC)',value=True)
            p=st.slider('Dependent lag / maximum lag',1,2,1); q=st.slider('Predictor lag / maximum lag',0,2,1)
            if predictors:
                try:
                    result=estimate(d,target,predictors,p,q,automatic)
                    st.subheader(f'ARDL({result["p"]}, {", ".join([str(result["q"])]*len(predictors))})')
                    st.caption('Contemporaneous and lagged predictors; explanatory model, not a future forecast. X0, X1 correspond to selected predictors in order: '+', '.join(predictors))
                    st.dataframe(result['coefficients']); st.dataframe(pd.DataFrame([result['diagnostics']]))
                    chart(px.line(result['fitted'][['Actual','Fitted']],labels={'index':'Fiscal year','value':target}), insight.ardl_fit(result['fitted'],target))
                    st.subheader('Short-run, long-run and mean lag'); st.dataframe(result['effects'],hide_index=True)
                    st.caption('Mean lag is omitted for mixed-sign distributed weights; dynamic mean lag also requires nonnegative stable AR weights. Long-run effects are conditional on stability and are not evidence of cointegration.')
                    st.subheader('ADF stationarity tests'); st.dataframe(result['adf'],hide_index=True)
                    st.caption('Fixed zero augmentation lags due to sample size; failure to reject does not prove a unit root.')
                    st.subheader('Granger causality'); st.dataframe(result['granger'],hide_index=True)
                    st.caption('Pairwise one-lag tests in first differences, predictor to dependent variable; predictive association, not structural causation. Bounds testing and error-correction inference are withheld because the sample is too small.')
                    chart(px.line(result['fitted'],y='Residual',labels={'index':'Fiscal year'}), insight.ardl_residual(result['fitted'],target))
                    export_button({k:v for k,v in result.items() if isinstance(v,pd.DataFrame)}|{'Diagnostics':pd.DataFrame([result['diagnostics']])},'ardl_analysis')
                except (ValueError,ArithmeticError) as e: st.warning(str(e))

    st.warning('Exploratory classroom analysis: only about ten annual observations per bank. Estimates, stationarity tests and p-values have very low power. No pooling or synthetic observations. Long-run multipliers do not establish cointegration.')

elif page == 'Algorithmic Trading':
    from trading import fetch_daily, backtest
    from plotly.subplots import make_subplots
    from datetime import date,timedelta
    st.caption('Historical simulation only. No broker connection or real orders.')
    @st.cache_data(ttl=1800,show_spinner=False)
    def daily(ticker,start,end): return fetch_daily(ticker,start,end)
    with st.form('trading_settings'):
        tickers=st.multiselect('Stocks',TICKERS,default=['FEDERALBNK.NS'])
        custom=st.text_input('Custom Yahoo Finance tickers (comma separated)')
        a,b=st.columns(2); start=a.date_input('Start',date.today()-timedelta(days=365)); end=b.date_input('End',date.today()-timedelta(days=1),max_value=date.today()-timedelta(days=1))
        mode=st.radio('Crossover strategy',['MA crossover','Price vs slow MA'],horizontal=True)
        a,b,c=st.columns(3); capital=a.number_input('Initial capital per ticker (local currency)',min_value=1.,value=100000.); cost=b.number_input('Transaction cost per side (%)',0.,10.,.1); stop=c.number_input('Stop loss (%) — 0 disables',0.,99.,5.); take=a.number_input('Take profit (%) — 0 disables',0.,1000.,10.)
        with st.expander('Indicator settings'):
            a,b,c=st.columns(3); fast=a.number_input('Fast MA',1,200,12); slow=b.number_input('Slow MA',2,300,26); mf=a.number_input('MACD fast',1,100,12); ms=b.number_input('MACD slow',2,200,26); sig=c.number_input('MACD signal',1,100,9); rsi=a.number_input('RSI period',2,100,14); buy=b.number_input('Buy RSI below',1,100,70); sell=c.number_input('Sell RSI above',0,99,30); vp=a.number_input('Volume MA',1,100,20); vf=b.number_input('Volume multiplier',0.,5.,.7)
        run=st.form_submit_button('Run backtest')
    if run:
        selected=list(dict.fromkeys(tickers+[x.strip().upper() for x in custom.split(',') if x.strip()]))
        results={}; errors=[]
        if not selected or len(selected)>15 or start>=end: errors.append('Select 1–15 tickers and a valid date range.')
        else:
            with st.spinner('Fetching daily history and simulating trades...'):
                for ticker in selected:
                    try: results[ticker]=backtest(daily(ticker,start,end),mode,fast,slow,mf,ms,sig,rsi,buy,sell,vp,vf,capital,cost/100,stop/100,take/100)
                    except Exception as e: errors.append(f'{ticker}: {e}')
        st.session_state['trading_results']=(results,errors,capital,buy,sell)
    if 'trading_results' in st.session_state:
        results,errors,initial,buy_level,sell_level=st.session_state['trading_results']
        for error in errors: st.warning(error)
        summary=[]
        for ticker,(d,ledger) in results.items():
            e=d['Strategy equity']; h=d['Buy & hold']; summary.append({'Ticker':ticker,'Strategy return (%)':100*(e.iloc[-1]/initial-1),'Buy & hold (%)':100*(h.iloc[-1]/initial-1),'Max drawdown (%)':100*(e/e.cummax()-1).min(),'Daily volatility (%)':100*e.pct_change().std(),'Executed trades':len(ledger),'Fees':ledger.Fee.sum()})
        if summary:
            st.dataframe(pd.DataFrame(summary),hide_index=True)
            st.caption('Independent local-currency simulations, fractional shares, no leverage. Signals and risk triggers use closing prices; execution is at the next available open. Stops are not guaranteed prices. Both strategies include entry fees; open positions are marked to market, not forcibly liquidated. No taxes or slippage beyond the entered cost.')
            ticker=st.selectbox('Inspect ticker',list(results)); d,ledger=results[ticker]
            fig=make_subplots(rows=4,cols=1,shared_xaxes=True,row_heights=[.45,.2,.18,.17],vertical_spacing=.04)
            for c in ['Close','Fast MA','Slow MA']: fig.add_trace(go.Scatter(x=d.index,y=d[c],name=c),row=1,col=1)
            for action,symbol,color in [('BUY','triangle-up','#22c55e'),('SELL','triangle-down','#ef4444')]:
                z=ledger[ledger.Action==action]; fig.add_trace(go.Scatter(x=z.Date,y=z['Execution price'],mode='markers',name=action+' execution',marker=dict(symbol=symbol,color=color,size=12)),row=1,col=1)
            for c in ['MACD','MACD signal']: fig.add_trace(go.Scatter(x=d.index,y=d[c],name=c),row=2,col=1)
            fig.add_trace(go.Bar(x=d.index,y=d.MACD-d['MACD signal'],name='MACD histogram'),row=2,col=1)
            fig.add_trace(go.Scatter(x=d.index,y=d.RSI,name='RSI'),row=3,col=1); fig.add_hline(y=buy_level,row=3,col=1,line_dash='dot'); fig.add_hline(y=sell_level,row=3,col=1,line_dash='dot')
            fig.add_trace(go.Bar(x=d.index,y=d.Volume,name='Volume'),row=4,col=1); fig.add_trace(go.Scatter(x=d.index,y=d['Volume MA'],name='Volume MA'),row=4,col=1); fig.update_layout(height=850,legend=dict(orientation='h',y=1.08)); chart(fig, insight.indicators(d,ledger))
            chart(px.line(d[['Strategy equity','Buy & hold']],labels={'value':'Equity (local currency)'}), insight.trading_equity(d,initial)); st.subheader('Execution ledger'); st.dataframe(ledger,hide_index=True)
            st.subheader('Raw crossover signals'); st.dataframe(d.loc[d.Signal!=0,['Close','Signal','RSI','MACD','Volume']],use_container_width=True)
            export_button({'Summary':pd.DataFrame(summary),'Daily indicators':d,'Executions':ledger},'trading_analysis')
