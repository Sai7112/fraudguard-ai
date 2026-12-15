import argparse
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

FEATURES = ['Time'] + [f'V{i}' for i in range(1,29)] + ['Amount']

def choose_threshold(y, scores, min_precision=.8):
    p, r, t = precision_recall_curve(y, scores)
    eligible = np.flatnonzero(p[:-1] >= min_precision)
    if len(eligible):
        return float(t[eligible[np.argmax(r[eligible])]])
    f = 2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1], 1e-12)
    return float(t[np.argmax(f)])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/creditcard.csv')
    args = parser.parse_args()
    df = pd.read_csv(args.data).drop_duplicates()
    X, y = df[FEATURES], df['Class']
    if not np.isfinite(X.to_numpy()).all() or set(y.unique()) != {0,1}:
        raise ValueError('Expected finite numeric features and binary labels 0/1')
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    Xtr, Xv, ytr, yv = train_test_split(Xtr,ytr,test_size=.25,stratify=ytr,random_state=42)
    ratio = (ytr==0).sum()/(ytr==1).sum()
    rf = RandomForestClassifier(n_estimators=150,class_weight='balanced_subsample',n_jobs=-1,random_state=42)
    xgb = XGBClassifier(n_estimators=150,max_depth=4,learning_rate=.1,scale_pos_weight=ratio,random_state=42,n_jobs=4,eval_metric='logloss')
    lgb = LGBMClassifier(n_estimators=150,class_weight='balanced',random_state=42,n_jobs=4,verbosity=-1)
    models = {'Logistic regression':Pipeline([('scale',StandardScaler()),('model',LogisticRegression(class_weight='balanced',max_iter=1000))]), 'SMOTE logistic':Pipeline([('scale',StandardScaler()),('smote',SMOTE(sampling_strategy=.1,random_state=42)),('model',LogisticRegression(max_iter=1000))]), 'Random forest':rf,'XGBoost':xgb,'LightGBM':lgb,'Soft voting':VotingClassifier([('rf',rf),('xgb',xgb),('lgb',lgb)],voting='soft')}
    results=[]
    for name, model in models.items():
        model.fit(Xtr,ytr)
        s=model.predict_proba(Xv)[:,1]
        results.append({'model':name,'validation_ap':average_precision_score(yv,s),'threshold':choose_threshold(yv,s)})
    results.sort(key=lambda x:x['validation_ap'],reverse=True)
    best=results[0]; model=models[best['model']]
    scores=model.predict_proba(Xte)[:,1]; pred=(scores>=best['threshold']).astype(int)
    metrics={'selected_model':best['model'],'threshold':best['threshold'],'test_average_precision':average_precision_score(yte,scores),'test_roc_auc':roc_auc_score(yte,scores),'test_precision':precision_score(yte,pred,zero_division=0),'test_recall':recall_score(yte,pred),'test_f1':f1_score(yte,pred),'confusion_matrix':confusion_matrix(yte,pred).tolist(),'split_sizes':[len(Xtr),len(Xv),len(Xte)]}
    Path('models').mkdir(exist_ok=True); Path('reports').mkdir(exist_ok=True)
    joblib.dump({'model':model,'threshold':best['threshold'],'features':FEATURES},'models/fraud.joblib')
    pd.DataFrame(results).to_csv('reports/validation_comparison.csv',index=False)
    Path('reports/test_metrics.json').write_text(json.dumps(metrics,indent=2))
    p,r,_=precision_recall_curve(yte,scores); plt.plot(r,p,label=best['model']); plt.axhline(yte.mean(),linestyle='--',label='No skill'); plt.xlabel('Recall'); plt.ylabel('Precision'); plt.legend(); plt.tight_layout(); plt.savefig('reports/pr_curve.png'); plt.close()
    print(json.dumps(metrics,indent=2))

if __name__=='__main__': main()
