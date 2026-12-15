"""Independent V3 experiment; never overwrites V2 artifacts."""
import argparse, json, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve, roc_curve, confusion_matrix, precision_score, recall_score, f1_score, brier_score_loss)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

FEATURES = ['Time'] + [f'V{i}' for i in range(1,29)] + ['Amount']

def cost_threshold(y, scores, fp_cost, fn_cost):
    p, r, thresholds = precision_recall_curve(y, scores)
    tp = r[:-1] * np.sum(y == 1)
    fp = np.maximum(0, tp / np.maximum(p[:-1], 1e-15) - tp)
    costs = fp_cost * fp + fn_cost * (np.sum(y == 1) - tp)
    thresholds = np.append(thresholds, np.nextafter(scores.max(), np.inf))
    costs = np.append(costs, fn_cost * np.sum(y == 1))
    return float(thresholds[np.argmin(costs)])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/creditcard.csv')
    parser.add_argument('--iterations', type=int, default=3)
    parser.add_argument('--fp-cost', type=float, default=1)
    parser.add_argument('--fn-cost', type=float, default=10)
    args = parser.parse_args()
    if min(args.fp_cost,args.fn_cost) <= 0 or args.iterations < 1: parser.error('Use positive costs and iterations')
    out = Path('reports_v3'); out.mkdir(exist_ok=True)
    models = Path('models_v3'); models.mkdir(exist_ok=True)
    df = pd.read_csv(args.data); original = len(df); df = df.drop_duplicates()
    X, y = df[FEATURES], df.Class
    if not np.isfinite(X.to_numpy()).all() or set(y.unique()) != {0,1}: raise ValueError('Invalid features or labels')
    Xdev, Xt, ydev, yt = train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    Xtr, Xv, ytr, yv = train_test_split(Xdev,ydev,test_size=.25,stratify=ydev,random_state=42)
    # Calibration and threshold/weight selection use disjoint validation subsets.
    Xcal, Xsel, ycal, ysel = train_test_split(Xv,yv,test_size=.5,stratify=yv,random_state=42)
    pd.DataFrame({'count':ytr.value_counts()}).to_csv(out/'class_counts.csv')
    Xtr.describe().to_csv(out/'feature_summary.csv')
    (out/'eda.json').write_text(json.dumps({'rows':original,'duplicates_removed':original-len(df),'training_fraud_rate':float(ytr.mean())},indent=2))
    ytr.value_counts().sort_index().plot.bar(logy=True); plt.ylabel('Training count (log scale)'); plt.tight_layout(); plt.savefig(out/'class_distribution.png'); plt.close()
    cv = StratifiedKFold(5,shuffle=True,random_state=42)
    ratio = (ytr==0).sum()/(ytr==1).sum()
    configs = [
      ('rf',RandomForestClassifier(class_weight='balanced_subsample',n_jobs=2,random_state=42),{'n_estimators':[80,120,150],'max_depth':[8,16,None],'min_samples_leaf':[1,2,4]}),
      ('xgb',XGBClassifier(scale_pos_weight=ratio,n_jobs=2,random_state=42,eval_metric='logloss'),{'n_estimators':[80,120,150],'max_depth':[3,4,6],'learning_rate':[.03,.1,.2]}),
      ('lgb',LGBMClassifier(class_weight='balanced',n_jobs=2,random_state=42,verbosity=-1),{'n_estimators':[80,120,150],'num_leaves':[15,31,63],'learning_rate':[.03,.1,.2]})]
    fitted=[]; rows=[]
    for name, estimator, params in configs:
        print('Tuning',name,flush=True); start=time.perf_counter()
        search=RandomizedSearchCV(estimator,params,n_iter=args.iterations,scoring='average_precision',cv=cv,n_jobs=1,random_state=42,verbose=2,error_score='raise')
        search.fit(Xtr,ytr); fitted.append((name,search.best_estimator_))
        rows.append({'model':name,'cv_ap':search.best_score_,'cv_std':search.cv_results_['std_test_score'][search.best_index_],'parameters':str(search.best_params_),'seconds':time.perf_counter()-start})
    pd.DataFrame(rows).to_csv(out/'cv_comparison.csv',index=False)
    # Weights derived only from training CV, not the test set.
    weights=[r['cv_ap'] for r in rows]
    ensemble=VotingClassifier(fitted,voting='soft',weights=weights,n_jobs=1).fit(Xtr,ytr)
    # Prefit calibration is supported by the project's sklearn range (1.4–1.7).
    try:
        from sklearn.frozen import FrozenEstimator
        calibrated=CalibratedClassifierCV(FrozenEstimator(ensemble),method='sigmoid')
    except ImportError:
        calibrated=CalibratedClassifierCV(ensemble,method='sigmoid',cv='prefit')
    calibrated.fit(Xcal,ycal)
    candidates=[('Weighted voting',ensemble),('Calibrated weighted voting',calibrated)]
    comparison=[]
    for name,m in candidates:
        s=m.predict_proba(Xsel)[:,1]; comparison.append({'model':name,'validation_ap':average_precision_score(ysel,s),'brier':brier_score_loss(ysel,s),'threshold':cost_threshold(ysel.to_numpy(),s,args.fp_cost,args.fn_cost)})
    # Choose calibration by Brier score; AP is reported separately.
    idx=int(np.argmin([r['brier'] for r in comparison])); name,model=candidates[idx]; threshold=comparison[idx]['threshold']
    pd.DataFrame(comparison).to_csv(out/'validation_comparison.csv',index=False)
    s=model.predict_proba(Xt)[:,1]; pred=s>=threshold; cm=confusion_matrix(yt,pred,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
    metrics={'selected_model':name,'threshold':threshold,'test_average_precision':average_precision_score(yt,s),'test_roc_auc':roc_auc_score(yt,s),'test_precision':precision_score(yt,pred,zero_division=0),'test_recall':recall_score(yt,pred),'test_f1':f1_score(yt,pred),'test_brier':brier_score_loss(yt,s),'confusion_matrix':cm.tolist(),'split_sizes':[len(Xtr),len(Xv),len(Xt)],'illustrative_cost':float(fp*args.fp_cost+fn*args.fn_cost),'fp_cost':args.fp_cost,'fn_cost':args.fn_cost,'weights':weights}
    (out/'test_metrics.json').write_text(json.dumps(metrics,indent=2)); joblib.dump({'model':model,'features':FEATURES,'threshold':threshold},models/'fraud.joblib')
    p,r,_=precision_recall_curve(yt,s); plt.plot(r,p,label=name); plt.axhline(yt.mean(),ls='--',label='No skill'); plt.xlabel('Recall'); plt.ylabel('Precision'); plt.legend(); plt.tight_layout(); plt.savefig(out/'pr_curve.png'); plt.close()
    fpr,tpr,_=roc_curve(yt,s); plt.plot(fpr,tpr); plt.plot([0,1],[0,1],'--'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.tight_layout(); plt.savefig(out/'roc_curve.png'); plt.close()
    Xtr.sample(30,random_state=42).to_csv(out/'shap_reference.csv',index=False)
    # Global importance on a stratified validation subset, not test data.
    Xi,_,yi,_=train_test_split(Xsel,ysel,train_size=5000,stratify=ysel,random_state=42)
    imp=permutation_importance(model,Xi,yi,scoring='average_precision',n_repeats=2,n_jobs=1,random_state=42)
    pd.DataFrame({'feature':FEATURES,'importance':imp.importances_mean}).sort_values('importance',ascending=False).to_csv(out/'global_importance.csv',index=False)
    print(json.dumps(metrics,indent=2))

if __name__=='__main__': main()
