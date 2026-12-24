"""Regression checks for the new model inspector; no real data required."""
import unittest
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from model_inspection import (ranked_features, top_features, compare_models, tree_nodes,
                              tree_layout, confusion_figure, feature_figure, decision_tree_figure)


class ModelInspectionTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.features=['ROA (%)','CET1 (%)','GNPA (%)']
        self.x=pd.DataFrame(rng.uniform(.01,.20,(60,3)),columns=self.features)
        self.y=((self.x.iloc[:,0]>.08)&(self.x.iloc[:,1]>.04)|(self.x.iloc[:,2]>.18)).astype(int)
        self.pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
                                DecisionTreeClassifier(max_depth=3,min_samples_leaf=2,random_state=42))
        self.pipe.fit(self.x,self.y)
        self.nodes=tree_nodes(self.pipe,self.features,.65)

    def test_original_thresholds_and_leaf_predictions(self):
        nodes=self.nodes.set_index('Node')
        self.assertEqual(len(nodes),self.pipe[-1].tree_.node_count)
        self.assertEqual(nodes.loc[0,'Samples'],len(self.x))
        for _, row in self.x.iterrows():
            node=0
            while not nodes.loc[node,'Leaf']:
                n=nodes.loc[node]
                branch='Yes' if row[n['Feature']]*100<=n['Threshold'] else 'No'
                node=int(nodes[(nodes.Parent==node)&(nodes.Branch==branch)].index[0])
            x=pd.DataFrame([row],columns=self.features)
            prob=self.pipe.predict_proba(x)[0,1]
            self.assertAlmostEqual(nodes.loc[node,'Class 1 probability'],prob)
            self.assertEqual(nodes.loc[node,'Class at cutoff'],int(prob>=.65))
        for _,n in self.nodes[~self.nodes.Leaf].iterrows():
            self.assertEqual(self.nodes.loc[self.nodes.Parent==n.Node,'Samples'].sum(),n.Samples)

    def test_depth_layout(self):
        for depth in range(int(self.nodes.Depth.max())+1):
            lookup, children, positions, width=tree_layout(self.nodes,depth)
            self.assertEqual(len(lookup),len(self.nodes[self.nodes.Depth<=depth]))
            self.assertEqual(set(lookup),set(positions))
            for n, cs in children.items():
                for c in cs:
                    self.assertEqual(positions[c][1],positions[n][1]-1)
            self.assertEqual(width,sum(not cs for cs in children.values()))

    def test_feature_rank(self):
        r=pd.Series({'a':-.9,'b':.5,'c':0.,'d':.9})
        ranked=ranked_features(r,'Logistic Regression')
        self.assertEqual(ranked.Feature.tolist(),['a','d','b','c'])
        self.assertEqual(ranked.Rank.tolist(),[1,1,3,4])
        self.assertEqual(top_features(r,'Logistic Regression'),['a','d'])
        self.assertEqual(top_features(pd.Series({'a':0,'b':0}),'Decision Tree'),[])

    def test_model_comparison(self):
        names=['Logistic Regression','Decision Tree','Random Forest']
        metrics=pd.DataFrame({'AUC':[.8,.9,.9],'Sensitivity':[.9,1.,.8],'Specificity':[.5,.6,.7],'Accuracy':[.8,.8,.8],'F1-score':[.8,.9,.8]},index=names)
        fit={'metrics':metrics,'test_classes':{0:4,1:32},
             'results':{n:{'importance':pd.Series({'a':.2,'b':.8})} for n in names}}
        summary, leaders=compare_models(fit)
        self.assertEqual(leaders,names[1:])
        self.assertAlmostEqual(summary.loc[names[1],'Balanced accuracy'],.8)
        self.assertEqual(summary.loc[names[1],'Top feature(s)'],'b')
        fit['metrics']=metrics.assign(AUC=[.8,.9,.7])
        self.assertEqual(compare_models(fit)[1],['Decision Tree'])
        fit['test_classes']={0:0,1:36}
        fit['metrics']=metrics.assign(AUC=np.nan)
        self.assertEqual(compare_models(fit)[1],[])

    @unittest.skipUnless(importlib.util.find_spec('plotly'),'Plotly unavailable')
    def test_chart_objects(self):
        fig=confusion_figure([[1,0],[0,35]])
        self.assertEqual(len(fig.layout.annotations),4)
        self.assertEqual(fig.layout.annotations[0].font.color,'#12233D')
        self.assertEqual(fig.layout.annotations[-1].font.color,'#FFFFFF')
        fig=feature_figure(ranked_features(pd.Series({'a':-.8,'b':.2}),'Logistic Regression'),'Logistic Regression')
        self.assertIn('#F59E0B',fig.data[0].marker.color)
        fig=decision_tree_figure(self.nodes,int(self.nodes.Depth.max()))
        self.assertEqual(len(fig.data),len(self.nodes)-1)
        self.assertTrue(any('Leaf' in a.text for a in fig.layout.annotations))
        for f in [fig,confusion_figure([[0,0],[0,1]])]:
            f.to_json()

    def test_ui_changes(self):
        source=Path(__file__).with_name('app.py').read_text()
        self.assertIn("page_title='FinSight'",source)
        self.assertIn("st.sidebar.title('FinSight')",source)
        self.assertIn("st.text_input('Workspace name', value='FinSight'",source)
        self.assertIn("st.sidebar.caption('Developed by')\nst.sidebar.caption('Divya Mathur')",source)
        readme=Path(__file__).with_name('README.md').read_text()
        self.assertTrue(readme.startswith('# FinSight\n'))
        self.assertIn('Developed by Divya Mathur.\n',readme)
        ardl=source.split("elif page == 'ARDL & Dynamic Models':")[1].split("elif page == 'Algorithmic Trading':")[0]
        self.assertGreater(ardl.index('Exploratory classroom analysis'),ardl.index("export_button"))
        self.assertIn("if name=='Decision Tree':",source)

if __name__=='__main__':
    unittest.main(verbosity=2)
