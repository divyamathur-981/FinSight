"""Interpret fitted classifiers without changing training or validation."""
import numpy as np
import pandas as pd


def ranked_features(importance, model_name):
    """Rank LR by absolute standardised coefficient, trees by impurity reduction."""
    values = pd.Series(importance, dtype=float).dropna()
    values = values[np.isfinite(values)]
    basis = 'Standardised coefficient' if model_name == 'Logistic Regression' else 'Impurity importance'
    frame = pd.DataFrame({'Feature': values.index, basis: values.to_numpy(),
                          'Ranking magnitude': values.abs().to_numpy()})
    if model_name == 'Logistic Regression':
        frame['Odds ratio per 1 SD'] = np.exp(frame[basis])
    frame = frame.sort_values('Ranking magnitude', ascending=False, kind='stable').reset_index(drop=True)
    frame.insert(0, 'Rank', frame['Ranking magnitude'].rank(method='min', ascending=False).astype(int))
    return frame


def top_features(importance, model_name):
    ranks = ranked_features(importance, model_name)
    if ranks.empty or ranks['Ranking magnitude'].iloc[0] <= 0:
        return []
    magnitude = ranks['Ranking magnitude'].iloc[0]
    return ranks.loc[np.isclose(ranks['Ranking magnitude'], magnitude, rtol=1e-9, atol=1e-12), 'Feature'].tolist()


def compare_models(fit, metric='AUC'):
    """Descriptive leaders only; a tie is not evidence of a unique winner."""
    scores = fit['metrics'].copy()
    if 'Balanced accuracy' not in scores:
        scores['Balanced accuracy'] = (scores['Sensitivity'] + scores['Specificity']) / 2
    if 'Youden J' not in scores:
        scores['Youden J'] = scores['Sensitivity'] + scores['Specificity'] - 1
    if metric not in ('AUC', 'Youden J'):
        raise ValueError('Model comparison metric must be AUC or Youden J.')
    valid = scores[metric][np.isfinite(scores[metric])]
    counts = fit.get('test_classes', {})
    both = counts.get(0, 0) > 0 and counts.get(1, 0) > 0
    leaders = valid.index[np.isclose(valid, valid.max(), rtol=1e-9, atol=1e-12)].tolist() if both and len(valid) else []
    summary = scores[['AUC', 'Youden J', 'Balanced accuracy', 'Accuracy', 'F1-score']].copy()
    summary['Top feature(s)'] = [
        ', '.join(top_features(fit['results'][name]['importance'], name)) or 'No nonzero importance'
        for name in summary.index
    ]
    # Do not badge every model as best when several models tie.
    summary['Comparison'] = [
        ('Joint highest' if len(leaders)>1 else 'Highest observed') if name in leaders
        else ('Not rankable' if not leaders or not np.isfinite(summary.loc[name, metric]) else 'Lower score')
        for name in summary.index
    ]
    return summary, leaders


def aggregate_roc(roc_by_year, pair_counts):
    """Pair-weighted mean ROC on the union of the year's FPR knots.

    A vertical jump has a distinct left and right TPR at the same FPR.
    Preserve both limits so trapezoidal area equals the weighted average
    of the individual ROC areas, rather than overstating area through
    ordinary interpolation of duplicate FPR values. This curve summarizes
    within-year discrimination, not a single shared probability cutoff.
    """
    curves = []
    for year, (fpr, tpr) in roc_by_year.items():
        weight = float(pair_counts.get(year, 0))
        if not np.isfinite(weight) or weight <= 0:
            continue
        fpr = np.asarray(fpr, dtype=float)
        tpr = np.asarray(tpr, dtype=float)
        knots, first, counts = np.unique(fpr, return_index=True, return_counts=True)
        left, right = tpr[first], tpr[first + counts - 1]
        curves.append((knots, left, right, weight))
    if not curves:
        return None
    grid = np.unique(np.concatenate([c[0] for c in curves]))
    total = sum(c[3] for c in curves)
    out_x, out_y = [], []
    for x in grid:
        y_left, y_right = 0., 0.
        for knots, left, right, weight in curves:
            k = int(np.searchsorted(knots, x))
            if k<len(knots) and knots[k]==x:
                lo,hi = left[k],right[k]
            elif k==0:
                lo=hi=left[0]
            elif k==len(knots):
                lo=hi=right[-1]
            else:
                frac = (x-knots[k-1])/(knots[k]-knots[k-1])
                lo=hi=right[k-1]+frac*(left[k]-right[k-1])
            y_left += weight*lo
            y_right += weight*hi
        out_x.append(float(x)); out_y.append(y_left/total)
        if y_right != y_left:
            out_x.append(float(x)); out_y.append(y_right/total)
    return np.asarray(out_x),np.asarray(out_y)


def tree_nodes(pipe, features, threshold=.5):
    """Recover the tree's original-unit split thresholds and training node counts."""
    estimator = pipe.steps[-1][1]
    scaler = next(step for _, step in pipe.steps if hasattr(step, 'mean_') and hasattr(step, 'scale_'))
    tree = estimator.tree_
    pos_index = list(estimator.classes_).index(1)
    rows = []
    def visit(node, parent, direction, depth):
        leaf = tree.children_left[node] == tree.children_right[node]
        feature = None if leaf else features[tree.feature[node]]
        raw = None if leaf else float(tree.threshold[node] * scaler.scale_[tree.feature[node]] + scaler.mean_[tree.feature[node]])
        converted = None if leaf else raw * (100 if feature.endswith('(%)') else 1)
        distribution = tree.value[node][0]
        prob = float(distribution[pos_index] / distribution.sum())
        rows.append({'Node': node, 'Parent': parent, 'Branch': direction, 'Depth': depth,
                     'Feature': feature, 'Threshold': converted, 'Leaf': leaf,
                     'Samples': int(tree.n_node_samples[node]), 'Class 1 probability': prob,
                     'Class at cutoff': int(prob >= threshold), 'Gini': float(tree.impurity[node])})
        if not leaf:
            visit(int(tree.children_left[node]), node, 'Yes', depth+1)
            visit(int(tree.children_right[node]), node, 'No', depth+1)
    visit(0, None, 'Root', 0)
    return pd.DataFrame(rows)


def confusion_figure(cm):
    """Keep all four matrix values legible even with strong class imbalance."""
    import plotly.graph_objects as go
    cm = np.asarray(cm)
    x = ['Predicted 0', 'Predicted 1']; y = ['Actual 0', 'Actual 1']
    fig = go.Figure(go.Heatmap(z=cm, x=x, y=y, colorscale='Blues', zmin=0,
                               zmax=max(1, int(cm.max())), showscale=False,
                               hovertemplate='%{y}<br>%{x}<br>Count: %{z}<extra></extra>'))
    for i in range(2):
        for j in range(2):
            fig.add_annotation(x=x[j], y=y[i], text=str(cm[i,j]), showarrow=False,
                               font=dict(size=18, color='#FFFFFF' if cm[i,j] > .55*max(1, cm.max()) else '#12233D'))
    fig.update_layout(title='Validation confusion matrix', height=340,
                      margin=dict(l=45,r=15,t=60,b=35))
    fig.update_yaxes(autorange='reversed')
    return fig


def feature_figure(ranked, model_name):
    import plotly.graph_objects as go
    basis = 'Standardised coefficient' if model_name=='Logistic Regression' else 'Impurity importance'
    d = ranked.iloc[::-1]
    strongest = ranked['Ranking magnitude'].max()
    colors = ['#F59E0B' if strongest>0 and np.isclose(x,strongest,rtol=1e-9,atol=1e-12)
              else '#60A5FA' if v>=0 else '#F87171' for x,v in zip(d['Ranking magnitude'],d[basis])]
    fig = go.Figure(go.Bar(x=d[basis], y=d['Feature'], orientation='h', marker_color=colors,
                           text=[f'{v:+.3f}' if model_name=='Logistic Regression' else f'{v:.3f}' for v in d[basis]],
                           textposition='outside', cliponaxis=False,
                           hovertemplate='%{y}<br>'+basis+': %{x:.4f}<extra></extra>'))
    fig.update_layout(title='Ranked feature importance', height=max(340, 32*len(d)+100),
                      xaxis_title=basis, margin=dict(l=12,r=55,t=60,b=45))
    fig.update_yaxes(automargin=True, categoryorder='array', categoryarray=d['Feature'].tolist())
    scale=max(float(np.abs(d[basis]).max()), .01)
    fig.update_xaxes(range=[min(0,float(d[basis].min()))-.2*scale,max(0,float(d[basis].max()))+.25*scale])
    return fig


def tree_layout(nodes, max_depth):
    """Layout a visible tree, allocating equal space to visible terminal nodes."""
    rows = nodes[nodes['Depth'] <= max_depth].copy()
    lookup = {int(row['Node']): row for _, row in rows.iterrows()}
    children = {n: [] for n in lookup}
    for n,row in lookup.items():
        if pd.notna(row['Parent']):
            children[int(row['Parent'])].append(n)
    positions = {}
    next_x = 0
    def place(n):
        nonlocal next_x
        if children[n]:
            xs = [place(c) for c in children[n]]
            x = float(np.mean(xs))
        else:
            x = float(next_x); next_x += 1
        positions[n] = (x, -float(lookup[n]['Depth']))
        return x
    place(0)
    return lookup, children, positions, next_x


def decision_tree_figure(nodes, max_depth=3):
    """Actual fitted splits and leaves, with a depth control for large trees."""
    import plotly.graph_objects as go
    lookup, children, positions, width = tree_layout(nodes, max_depth)
    fig = go.Figure()
    for n,row in lookup.items():
        x,y = positions[n]
        if pd.notna(row['Parent']):
            px,py = positions[int(row['Parent'])]
            fig.add_trace(go.Scatter(x=[px,x],y=[py,y],mode='lines',
                                     line=dict(color='#94A3B8', width=1.6),
                                     hoverinfo='skip',showlegend=False))
            fig.add_annotation(x=(px+x)/2,y=(py+y)/2,text=row['Branch'],showarrow=False,
                               bgcolor='#334155',font=dict(color='#FFFFFF',size=10),borderpad=2)
    for n,row in lookup.items():
        x,y=positions[n]
        leaf=bool(row['Leaf']); cutoff=int(row['Class at cutoff'])
        pct='%' if str(row['Feature']).endswith('(%)') else ''
        feature=str(row['Feature']).replace(' (%)','')
        if leaf:
            title=f'<b>Leaf · Class {cutoff}</b>'
        else:
            title=f'<b>{feature}</b><br>≤ {row["Threshold"]:.5g}{pct}'
        if not leaf and not children[n]: title += '<br>More splits ↓'
        label=title+f'<br>n = {row["Samples"]} · P(1) {row["Class 1 probability"]:.0%}'
        color=('#14532D' if cutoff else '#7C2D12') if leaf else '#1E3A5F'
        fig.add_annotation(x=x,y=y,text=label,showarrow=False,align='center',
                           bgcolor=color,bordercolor='#94A3B8',borderwidth=1,borderpad=6,
                           font=dict(color='#FFFFFF',size=12))
    shown_depth=int(max(row['Depth'] for row in lookup.values()))
    fig.update_layout(height=max(280, 150*(shown_depth+1)),showlegend=False,
                      margin=dict(l=15,r=15,t=20,b=20),hovermode='closest',
                      dragmode='pan')
    fig.update_xaxes(visible=False,range=[-.63,max(0,width-1)+.63])
    fig.update_yaxes(visible=False,range=[-shown_depth-.51,.51])
    return fig
