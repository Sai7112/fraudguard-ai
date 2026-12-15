from pathlib import Path
import json
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='FraudGuard AI', page_icon='💳', layout='wide')
st.title('FraudGuard AI')
st.caption('Transaction screening | Portfolio demonstration, not a production fraud prevention system')

@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)

path = ROOT / 'models/fraud.joblib'
if not path.exists():
    st.error('Missing trained model. Run python train.py first.')
    st.stop()
bundle = load_model(path, path.stat().st_mtime_ns)
model, features, default = bundle['model'], bundle['features'], float(bundle['threshold'])

def prepare(frame):
    missing = [f for f in features if f not in frame.columns]
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(missing))
    X = frame[features].apply(pd.to_numeric, errors='raise')
    if X.empty or not np.isfinite(X.to_numpy()).all():
        raise ValueError('Provide nonempty finite numeric data.')
    return X

page = st.sidebar.radio('Workspace', ['Overview', 'Transaction screening', 'Model performance', 'Explainable AI', 'About'])
st.sidebar.caption('Scores are not calibrated probabilities. Flags require human review.')
metrics_path = ROOT / 'reports/test_metrics.json'
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
if page == 'Overview':
    st.header('Model overview')
    st.subheader(metrics.get('selected_model', type(model).__name__))
    cols = st.columns(4)
    for col, label, key in zip(cols, ['Test AP', 'ROC-AUC', 'Precision', 'Recall'], ['test_average_precision','test_roc_auc','test_precision','test_recall']):
        col.metric(label, f'{metrics[key]:.2%}' if key in metrics else 'Unavailable')
    st.metric('Validated decision threshold', f'{default:.4f}')
    st.info('Choose Transaction screening to upload a CSV or use your local sample file.')
elif page == 'Transaction screening':
    st.header('Screen transactions')
    st.download_button('Download CSV template', pd.DataFrame(columns=features).to_csv(index=False), 'template.csv')
    source = st.radio('Input source', ['Upload CSV', 'Local demo sample'], horizontal=True)
    file = st.file_uploader('Upload anonymized transactions', type='csv') if source == 'Upload CSV' else ROOT / 'sample_transactions.csv'
    if source == 'Local demo sample' and not file.exists():
        st.info('Create sample_transactions.csv using your sample.py script first.')
        st.stop()
    threshold = st.slider('Decision threshold (exploratory)', 0.0, 1.0, default, step=0.0001, format='%.4f')
    st.caption(f'Validated threshold: {default:.4f}. Changing this slider does not change the saved test metrics.')
    if file is not None:
        try:
            X = prepare(pd.read_csv(file))
            start = perf_counter()
            scores = model.predict_proba(X)[:,1]
            elapsed = perf_counter() - start
            flagged = scores >= threshold
            result = pd.DataFrame({'transaction_id': np.arange(1,len(X)+1), 'fraud_score': scores, 'decision': np.where(flagged,'Review','Not flagged')})
            st.session_state['screened_X'] = X
            st.session_state['screened_scores'] = scores
            a,b,c,d = st.columns(4)
            a.metric('Transactions',len(X)); b.metric('Flagged',int(flagged.sum())); c.metric('Not flagged',int((~flagged).sum())); d.metric('Inference time',f'{elapsed:.3f} s')
            left,right = st.columns(2)
            left.bar_chart(result['decision'].value_counts())
            fig, ax = plt.subplots(); ax.hist(scores,bins=20,range=(0,1)); ax.axvline(threshold,linestyle='--'); ax.set(xlabel='Fraud score',ylabel='Transactions'); right.pyplot(fig); plt.close(fig)
            choice = st.selectbox('Filter decisions',['All','Review','Not flagged'])
            query = st.text_input('Search transaction ID')
            view = result if choice == 'All' else result[result.decision == choice]
            if query: view = view[view.transaction_id.astype(str).str.contains(query,regex=False)]
            st.dataframe(view.sort_values('fraud_score',ascending=False),use_container_width=True)
            st.download_button('Download all predictions',result.to_csv(index=False),'predictions.csv')
        except Exception as exc:
            st.error(f'Screening failed: {exc}')
elif page == 'Model performance':
    st.header('Held-out evaluation')
    st.caption('Saved training reports at the original validated threshold; not live sample metrics.')
    if metrics:
        cols=st.columns(5)
        for col,key in zip(cols,['test_average_precision','test_roc_auc','test_precision','test_recall','test_f1']):
            col.metric(key.replace('test_','').replace('_',' ').title(),f'{metrics[key]:.2%}')
        cm=np.array(metrics['confusion_matrix']); fig,ax=plt.subplots(); ax.imshow(cm,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Legitimate','Fraud'],yticklabels=['Legitimate','Fraud'],xlabel='Predicted',ylabel='Actual')
        for i in range(2):
            for j in range(2): ax.text(j,i,f'{cm[i,j]:,}',ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        left,right=st.columns(2); left.pyplot(fig); plt.close(fig)
        pr=ROOT/'reports/pr_curve.png'
        if pr.exists(): right.image(str(pr),caption='Held-out precision-recall curve')
    comparison=ROOT/'reports/validation_comparison.csv'
    if comparison.exists():
        table=pd.read_csv(comparison).sort_values('validation_ap',ascending=False)
        st.subheader('Validation model comparison'); st.bar_chart(table.set_index('model')['validation_ap']); st.dataframe(table,use_container_width=True)
    if not metrics: st.info('Run training to generate evaluation reports.')
elif page == 'Explainable AI':
    st.header('Explain an individual transaction')
    if 'screened_X' not in st.session_state:
        st.info('Screen transactions first.'); st.stop()
    X=st.session_state['screened_X']; idx=st.number_input('Transaction ID',1,len(X),1)-1
    ref_file=st.file_uploader('Upload representative anonymized reference CSV',type='csv')
    st.caption('Use a representative reference sample, preferably from training data. PCA features have no disclosed original meanings.')
    if ref_file and st.button('Generate SHAP explanation'):
        try:
            import shap
            ref=prepare(pd.read_csv(ref_file)); ref=ref.sample(min(30,len(ref)),random_state=42)
            with st.spinner('Computing feature contributions...'):
                explainer=shap.Explainer(lambda a:model.predict_proba(pd.DataFrame(a,columns=features))[:,1],ref.to_numpy(),algorithm='permutation',feature_names=features)
                values=explainer(X.iloc[[idx]].to_numpy(),max_evals=121)
                shap.plots.waterfall(values[0],max_display=12,show=False); st.pyplot(plt.gcf()); plt.close()
            st.caption('Local explanation relative to the supplied reference, not global feature importance.')
        except Exception as exc: st.error(f'Explanation failed: {exc}')
else:
    st.header('About this project')
    st.write('An ensemble-learning portfolio project using anonymized credit card transactions, class weighting, SMOTE, stratified splits and validation-based threshold selection.')
    st.code('CSV → feature validation → trained classifier → fraud score → threshold → review decision')
    st.write('Limitations: historical dataset, anonymized PCA features, uncalibrated scores and no production monitoring. Never upload real card numbers or sensitive financial data.')
