import json
import argparse
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, brier_score_loss
from pathlib import Path
parser=argparse.ArgumentParser(description='Train the Retenza demo model')
parser.add_argument('dataset', type=Path, help='Path to IBM Telco Customer Churn CSV')
parser.add_argument('--output', type=Path, default=Path('retenza-model.json'))
args=parser.parse_args()
p=args.dataset
d=pd.read_csv(p)
features=['tenure','MonthlyCharges','Contract','InternetService']
X=d[features]; y=(d.Churn=='Yes').astype(int)
train,test=train_test_split(np.arange(len(d)),test_size=.2,random_state=42,stratify=y)
pre=ColumnTransformer([('num',StandardScaler(),features[:2]),('cat',OneHotEncoder(handle_unknown='error',sparse_output=False),features[2:])])
pipe=Pipeline([('pre',pre),('model',LogisticRegression(max_iter=1000,random_state=42))]);pipe.fit(X.iloc[train],y.iloc[train]); pred=pipe.predict_proba(X.iloc[test])[:,1]
z=pre.transform(X.iloc[train]); clf=pipe.named_steps['model']; categories=[x.tolist() for x in pre.named_transformers_['cat'].categories_]; scale=pre.named_transformers_['num'].scale_.tolist(); mean=pre.named_transformers_['num'].mean_.tolist()
metrics={'auc':roc_auc_score(y.iloc[test],pred),'precision':precision_score(y.iloc[test],pred>=.5),'recall':recall_score(y.iloc[test],pred>=.5),'f1':f1_score(y.iloc[test],pred>=.5),'brier':brier_score_loss(y.iloc[test],pred),'ntrain':len(train),'ntest':len(test),'baseline':float(y.iloc[train].mean())}
# Held-out historical benchmark records, anonymized by their existing sample IDs.
sample=d.iloc[test[:180]][['customerID']+features+['Churn']].copy();sample.columns=['customerID','tenure','MonthlyCharges','Contract','InternetService','Churn']
obj={'model':{'coefficients':clf.coef_[0].tolist(),'intercept':float(clf.intercept_[0]),'means':mean,'scales':scale,'categories':categories,'background':z.mean(axis=0).tolist(),'featureNames':['tenure','MonthlyCharges']+['Contract: '+x for x in categories[0]]+['InternetService: '+x for x in categories[1]]},'metrics':metrics,'sample':sample.to_dict(orient='records')}
args.output.write_text(json.dumps(obj,separators=(',',':')))
print(metrics)
