from pathlib import Path
import json
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from fraud_core import prepare, decisions, cost
from logger_config import get_logger

logger = get_logger()
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='FraudGuard AI V4.1',page_icon='🛡️',layout='wide')
st.markdown('''<style>[data-testid="stMetric"]{border:1px solid #64748b55;border-radius:14px;padding:16px;border-top:3px solid #2563eb;} .block-container{padding-top:2rem;max-width:1500px;} [data-testid="stSidebar"]{border-right:1px solid #64748b55;}</style>''',unsafe_allow_html=True)
VERSIONS={'V2 • Baseline':('models','reports'),'V3 • Calibrated ensemble':('models_v3','reports_v3')}
@st.cache_resource
def load(path, stamp):

    logger.info(
        "Loading model from %s",
        Path(path).parent.name
    )

    try:
        bundle = joblib.load(path)

        logger.info("Model loaded successfully")

        return bundle

    except Exception as exc:

        logger.error(
            "Model loading failed: %s",
            type(exc).__name__
        )

        raise
def report(folder,name):
    p=ROOT/folder/name
    return json.loads(p.read_text()) if p.exists() else {}
def table(folder,name):
    p=ROOT/folder/name
    if p.exists(): st.dataframe(pd.read_csv(p),width="stretch")
def picture(folder,name):
    p=ROOT/folder/name
    if p.exists(): st.image(str(p))
    else: st.caption(name+' unavailable')
st.sidebar.title('🛡️ FraudGuard AI')
st.sidebar.caption('V4.1 / Analytics workspace')
version=st.sidebar.selectbox('Active model',list(VERSIONS))
page=st.sidebar.radio('Workspace',['Overview','Screen transactions','Model comparison','Cost analysis','Explainability','Data analytics','About'])
model_dir,folder=VERSIONS[version]; path=ROOT/model_dir/'fraud.joblib'
if not path.exists(): st.error(f'Missing {path.name} in {model_dir}'); st.stop()
try: bundle=load(str(path),path.stat().st_mtime_ns)
except Exception as exc: st.error(f'Model loading failed: {exc}'); st.stop()
model,features,default=bundle['model'],bundle['features'],float(bundle['threshold'])
m=report(folder,'test_metrics.json')
st.title(page); st.caption(version+' | Historical dataset • Research and portfolio use only')
keys={'AP':'test_average_precision','ROC-AUC':'test_roc_auc','Precision':'test_precision','Recall':'test_recall','F1':'test_f1'}
if page=='Overview':
    st.subheader(m.get('selected_model',version))
    for col,(label,key) in zip(st.columns(5),keys.items()): col.metric(label,f'{m[key]:.2%}' if key in m else 'N/A')
    st.metric('Saved threshold',f'{default:.6f}')
    st.info('Screen anonymized transactions or compare the two saved models. Metrics shown are historical test results.')
    st.caption('V2 scores are uncalibrated; V3 uses sigmoid calibration, which is not a guarantee of reliable real-world probabilities.')
elif page=='Screen transactions':
    source=st.radio('Input',['Synthetic Demo','Upload CSV','Single transaction'],horizontal=True)
    st.download_button('CSV template',pd.DataFrame(columns=features).to_csv(index=False),'template.csv')
    threshold=st.slider('Review threshold',0.,1.,min(1.,max(0.,default)),step=.000001,format='%.6f',key='threshold_'+version)
    st.caption('Priority bands are relative to the selected threshold, not validated risk categories.')
    frame=None
    try:
        if source=='Synthetic Demo':
            p=ROOT/'synthetic_demo.csv'
            if p.exists(): frame=pd.read_csv(p)
            else: st.info('Demo CSV not found; upload a CSV instead.')
        elif source=='Upload CSV':
            f=st.file_uploader('Anonymized transactions',type='csv')
            if f: frame=pd.read_csv(f)
        else:
            demo_path=ROOT/'synthetic_demo.csv'
            preset=st.selectbox('Input preset',['Manual']+(['Demo row 1','Demo row 2'] if demo_path.exists() else []))
            initial={f:0. for f in features}
            if preset!='Manual':
                demo=prepare(pd.read_csv(demo_path),features)
                initial=demo.iloc[min(int(preset[-1])-1,len(demo)-1)].to_dict()
            with st.form('single_transaction_form'):
                values={}
                cols=st.columns(2)
                for i,f in enumerate([f for f in features if f in ('Time','Amount')]):
                    values[f]=cols[i%2].number_input(f,value=float(initial[f]),format='%.6f',key=f'{version}_{preset}_{f}')
                with st.expander('Advanced PCA features',expanded=preset=='Manual'):
                    cols=st.columns(3)
                    for i,f in enumerate([f for f in features if f not in ('Time','Amount')]):
                        values[f]=cols[i%3].number_input(f,value=float(initial[f]),format='%.6f',key=f'{version}_{preset}_{f}')
                submitted = st.form_submit_button('Screen')
            if submitted:
                st.session_state['single_transaction_data'] = (version,preset,values.copy())
            saved = st.session_state.get('single_transaction_data')
            if saved is not None and saved[:2]==(version,preset):
                frame = pd.DataFrame([saved[2]])
            else:
                st.info('Enter transaction features and click Screen to generate a prediction.')
        if frame is not None:
            X=prepare(frame,features); start=perf_counter(); scores=model.predict_proba(X)[:,1]; elapsed=perf_counter()-start
            result=decisions(scores,threshold); st.session_state['screened']=(version,X)
            n=int((result.decision=='Review').sum())
            logger.info(
                "Screening completed | Model=%s | "
                "Transactions=%d | Inference=%.4fs",
                version,
                len(X),
                elapsed
            )
            if source == 'Single transaction':
                st.subheader('Single transaction result')
                st.metric('Fraud score', f'{scores[0]:.8f}')
                if n: st.warning('Review required — score meets or exceeds the threshold.')
                else: st.success('Not flagged — score is below the threshold.')
                st.caption('Result uses the last submitted feature values. Not proof of fraud or legitimacy.')
            for col,label,value in zip(st.columns(4),['Transactions','Review','Not flagged','Inference'],[len(X),n,len(X)-n,f'{elapsed:.3f} s']): col.metric(label,value)
            if source != 'Single transaction':
                a,b=st.columns(2)
                fig,ax=plt.subplots(figsize=(5,3)); ax.pie([n,len(X)-n],labels=['Review','Not flagged'],colors=['#dc2626','#16a34a'],wedgeprops={'width':.4},autopct='%1.1f%%'); a.pyplot(fig); plt.close(fig)
                fig,ax=plt.subplots(figsize=(5,3)); ax.hist(scores,bins=20,range=(0,1)); ax.axvline(threshold,ls='--'); ax.set(xlabel='Score',ylabel='Count'); b.pyplot(fig); plt.close(fig)
            choice=st.selectbox('Decision',['All','Review','Not flagged']); query=st.text_input('Transaction ID contains')
            view=result if choice=='All' else result[result.decision==choice]
            if query: view=view[view.transaction_id.astype(str).str.contains(query,regex=False)]
            st.dataframe(view.sort_values('fraud_score',ascending=False),width="stretch",hide_index=True,column_config={'fraud_score':st.column_config.ProgressColumn('Fraud score',min_value=0,max_value=1,format='%.6f')})
            st.download_button('Export all predictions',result.to_csv(index=False),'predictions.csv')
            st.caption(
    "Synthetic demo transactions are artificially generated "
    "for demonstration purposes. They do not represent real "
    "banking transactions or establish model accuracy. "
    "Screening flags are not proof of fraud."
)
    except Exception as exc:

        logger.warning(
            "Screening failed | Error type=%s",
            type(exc).__name__
        )

        st.error(
            "Screening failed. Please verify the "
            "input columns and numerical values."
        )
elif page=='Model comparison':
    rows=[]
    for v,(_,d) in VERSIONS.items():
        r=report(d,'test_metrics.json')
        if r: rows.append({'Version':v,**{k:r.get(key) for k,key in keys.items()},'Brier':r.get('test_brier')})
    if rows:
        df=pd.DataFrame(rows).set_index('Version'); st.dataframe(df,width="stretch"); st.bar_chart(df[list(keys)],stack=False)
    for col,(v,(_,d)) in zip(st.columns(2),VERSIONS.items()):
        with col:
            st.subheader(v); r=report(d,'test_metrics.json')
            if 'confusion_matrix' in r:
                cm=pd.DataFrame(r['confusion_matrix'],index=['Actual legitimate','Actual fraud'],columns=['Predicted legitimate','Predicted fraud']); st.dataframe(cm); st.dataframe(cm.div(cm.sum(axis=1),axis=0).style.format('{:.2%}'))
            picture(d,'pr_curve.png'); picture(d,'roc_curve.png')
    st.caption('Same previously evaluated test split; comparison is descriptive, not independent validation.')
    st.subheader('Active model validation'); table(folder,'validation_comparison.csv'); table(folder,'cv_comparison.csv')
elif page=='Cost analysis':
    fp=st.number_input('False positive cost',min_value=0.,value=1.); fn=st.number_input('False negative cost',min_value=0.,value=10.)
    for col,(v,(_,d)) in zip(st.columns(2),VERSIONS.items()):
        r=report(d,'test_metrics.json')
        if 'confusion_matrix' in r: col.metric(v,f'{cost(r["confusion_matrix"],fp,fn):,.2f} units')
    r2=report('reports','test_metrics.json').get('confusion_matrix'); r3=report('reports_v3','test_metrics.json').get('confusion_matrix')
    if r2 and r3:
        ratios=np.linspace(0,20,101); curves=pd.DataFrame({'V2': [cost(r2,1,r) for r in ratios],'V3':[cost(r3,1,r) for r in ratios]},index=ratios); curves.index.name='FN / FP cost ratio'; st.line_chart(curves)
        delta=r3[1][0]-r2[1][0]
        if delta: st.caption(f'Break-even FN / FP cost ratio: {(r2[0][1]-r3[0][1])/delta:.2f} (saved thresholds).')
    st.info('Illustrative costs at each saved test threshold. This does not re-optimize thresholds or estimate actual bank losses.')
elif page=='Explainability':
    st.subheader('Global permutation importance (V3)')
    p=ROOT/'reports_v3/global_importance.csv'
    if p.exists():
        importance=pd.read_csv(p).sort_values('importance')
        fig,ax=plt.subplots(figsize=(8,7)); ax.barh(importance.feature,importance.importance,color=np.where(importance.importance>=0,'#2563eb','#dc2626')); ax.axvline(0,color='gray'); ax.set_xlabel('Permutation importance'); st.pyplot(fig); plt.close(fig)
    st.caption('Validation subset importance, not global SHAP. PCA feature meanings are undisclosed.')
    st.subheader('Local SHAP')
    screened=st.session_state.get('screened')
    if screened is None or screened[0]!=version: st.info('Screen transactions with the active model first.')
    else:
        X=screened[1]; idx=st.number_input('Transaction ID',1,len(X),1)-1
        ref=st.file_uploader('Optional reference CSV',type='csv'); fallback=ROOT/'reports_v3/synthetic_shap_reference.csv'
        if st.button('Explain transaction'):
            try:
                import shap
                if ref is None and not fallback.exists(): raise ValueError('Upload representative reference data.')
                R=prepare(pd.read_csv(ref if ref is not None else fallback),features); R=R.sample(min(15,len(R)),random_state=42)
                with st.spinner('Computing approximate permutation SHAP…'):
                    exp=shap.Explainer(lambda a:model.predict_proba(pd.DataFrame(a,columns=features))[:,1],R.to_numpy(),algorithm='permutation',feature_names=features)
                    val=exp(X.iloc[[idx]].to_numpy(),max_evals=121); shap.plots.waterfall(val[0],show=False,max_display=12); st.pyplot(plt.gcf()); plt.close()
                if ref is None:
                    st.caption(
                        "SHAP explanations use an artificially generated reference "
                        "dataset for demonstration purposes. This background is "
                        "not representative of real banking transactions."
                    )
                else:
                    st.caption(
                        "SHAP explanations are relative to the uploaded reference "
                        "dataset. Their reliability depends on its quality and "
                        "representativeness."
                    )
                st.caption("Approximate permutation SHAP using up to 15 background rows.")
            except Exception as exc: st.error(str(exc))
elif page=='Data analytics':
    eda=report('reports_v3','eda.json')
    if eda:
        a,b,c=st.columns(3); a.metric('Original rows',f'{eda.get("rows",0):,}'); b.metric('Duplicates removed',f'{eda.get("duplicates_removed",0):,}'); c.metric('Training fraud rate',f'{eda.get("training_fraud_rate",0):.3%}')
    picture('reports_v3','class_distribution.png')
    p=ROOT/'reports_v3/feature_summary.csv'
    if p.exists(): st.dataframe(pd.read_csv(p).rename(columns={'Unnamed: 0':'Statistic'}),hide_index=True,width="stretch")
else:
    st.write('CSV → feature validation → selected ensemble → score → review threshold → human review.')
    st.write('Limitations: historical anonymized dataset, reused test split, uncertain external calibration, no production monitoring. Never upload sensitive card data. Load only trusted local model files.')
