from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import shap
import matplotlib.pyplot as plt
from database import save_prediction, get_predictions

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title='ChurnIQ | Customer Intelligence', page_icon='📊', layout='wide')
@st.cache_resource
def load_model():
    return joblib.load(BASE/'churn_model.pkl'), joblib.load(BASE/'feature_names.pkl')
@st.cache_data
def load_data():
    return (pd.read_csv(BASE/'customer_data.csv'), pd.read_csv(BASE/'model_comparison.csv'), pd.read_csv(BASE/'feature_importance.csv'), json.loads((BASE/'model_metrics.json').read_text()))

df, comparison, importance, metrics = load_data()
features = [c for c in df.columns if c != 'churn']
labels = {'call__failure':'Call failures','complains':'Complaint flag','subscription__length':'Subscription length (months)','charge__amount':'Charge amount category','seconds_of_use':'Seconds of use','frequency_of_use':'Call frequency','frequency_of_sms':'SMS frequency','distinct_called_numbers':'Distinct called numbers','age_group':'Age group code','tariff_plan':'Tariff plan code','status':'Account status code','age':'Age (years)','customer_value':'Customer value'}
category = ['complains','age_group','tariff_plan','status','charge__amount','age']
def risk(s):
    return np.where(s>=.7,'High',np.where(s>=.3,'Medium','Low'))
def predict(frame):
    model, names = load_model()
    if set(names)!=set(features): raise ValueError('Model feature schema differs from dataset.')
    x=frame.loc[:,names].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(x.to_numpy()).all(): raise ValueError('Missing or non-finite values are not allowed.')
    for c in names:
        if c in category and not x[c].isin(df[c].unique()).all(): raise ValueError(f'Invalid category for {c}.')
        if not x[c].between(df[c].min(),df[c].max()).all(): raise ValueError(f'{c} outside observed training dataset range.')
        if c!='customer_value' and not (x[c]%1==0).all(): raise ValueError(f'{c} must contain whole numbers.')
    s=model.predict_proba(x)[:,list(model.classes_).index(1)]
    return s, model.predict(x)
def actions(row):
    a=[]
    if row['complains']==1:a.append('Review and resolve outstanding complaints.')
    if row['call__failure']>10:a.append('Investigate call quality and network issues.')
    if row['seconds_of_use']<1000:a.append('Consider an engagement or service check-in.')
    if row['status']==2:a.append('Review account status and consider reactivation outreach.')
    return a or ['Maintain regular engagement and monitor activity.']

def explain_prediction(model, customer_df):

    preprocessor = model.named_steps["preprocessing"]
    rf_model = model.named_steps["model"]

    processed_data = preprocessor.transform(customer_df)

    explainer = shap.TreeExplainer(rf_model)

    shap_values = explainer(processed_data)

    churn_values = shap_values[:, :, 1]

    churn_values.feature_names = customer_df.columns.tolist()

    fig = plt.figure(figsize=(10, 6))

    shap.plots.waterfall(
        churn_values[0],
        max_display=13,
        show=False
    )

    plt.tight_layout()

    return plt.gcf()

st.sidebar.title('ChurnIQ')
st.sidebar.caption('Customer intelligence • ML portfolio')
page = st.sidebar.radio(
    'Workspace',
    [
        'Overview',
        'Customer prediction',
        'Bulk prediction',
        'Model performance',
        'Prediction history',
        'About'
    ]
)
st.sidebar.caption('Research prototype · UCI Iranian Churn dataset')
if page=='Overview':
    st.title('Customer intelligence dashboard')
    st.caption('Historical outcomes in the cleaned dataset, not live customer predictions.')
    a,b,c,d=st.columns(4)
    a.metric('Records',f'{len(df):,}'); b.metric('Historical churn',f'{df.churn.mean():.1%}'); c.metric('Test accuracy',f'{metrics["Accuracy"]:.2%}'); d.metric('Test ROC-AUC',f'{metrics["ROC-AUC"]:.4f}')
    l,r=st.columns(2)
    counts=df.churn.map({0:'Retained',1:'Churned'}).value_counts().rename_axis('Outcome').reset_index(name='Customers')
    l.plotly_chart(px.pie(counts,names='Outcome',values='Customers',hole=.55,title='Historical customer outcomes'),use_container_width=True)
    groups=df.groupby('status',as_index=False).churn.mean(); groups['status']=groups.status.astype(str)
    r.plotly_chart(px.bar(groups,x='status',y='churn',title='Observed churn by account status',labels={'churn':'Churn fraction','status':'Status code'}),use_container_width=True)
    st.subheader('Customer records'); st.dataframe(df.head(100),use_container_width=True)
elif page=='Customer prediction':
    st.title('Individual customer prediction')
    st.caption('Choose a sample customer or enter values. Codes and ranges follow the supplied dataset.')
    sample=st.selectbox('Example profile',range(len(df)),format_func=lambda i:f'Record {i+1}')
    with st.form(f'profile_{sample}'):
        cols=st.columns(3); row={}
        for i,c in enumerate(features):
            with cols[i%3]:
                v=df.iloc[sample][c]
                if c in category:
                    opts=sorted(df[c].unique().tolist()); row[c]=st.selectbox(labels[c],opts,index=opts.index(v))
                elif c=='customer_value': row[c]=st.number_input(labels[c],float(df[c].min()),float(df[c].max()),float(v),step=.01,format='%.3f')
                else: row[c]=st.number_input(labels[c],int(df[c].min()),int(df[c].max()),int(v))
        submitted=st.form_submit_button('Predict churn',type='primary')
    if submitted:
        try:
            scores, pred = predict(pd.DataFrame([row]))
            s = float(scores[0])

            a, b, c = st.columns(3)

            a.metric('Churn score', f'{s:.1%}')
            b.metric('Model prediction', 'Likely to churn' if pred[0] == 1 else 'Likely to stay')
            c.metric('Risk tier', risk(scores)[0])

            st.progress(s)
            save_prediction(
                customer_data=row,
                score=s,
                prediction="Likely to churn" if pred[0] == 1 else "Likely to stay",
                risk_level=risk(scores)[0]
            )

            st.success("Prediction saved to database.")

            st.subheader('Suggested retention actions')

            for x in actions(row):
                st.write('• ' + x)

            st.subheader("Explainable AI - Prediction Analysis")

            st.write("Factors influencing customer churn risk.")

            model, names = load_model()

            customer_df = pd.DataFrame([row])[names]

            fig = explain_prediction(model, customer_df)

            st.pyplot(fig)

            plt.close(fig)

        except Exception as e:
            st.error(str(e))
            st.caption('Risk tiers: low <30%, medium 30–<70%, high ≥70%. Scores are not calibrated probabilities. Actions are illustrative rules, not validated interventions.')
elif page=='Bulk prediction':
    st.title('Batch customer scoring')
    st.download_button('Download sample CSV',df[features].head(10).to_csv(index=False),'sample_customers.csv','text/csv')
    upload=st.file_uploader('Upload a CSV containing all 13 features',type=['csv'])
    if upload:
        try:
            frame=pd.read_csv(upload)
            if frame.empty or len(frame)>10000: raise ValueError('Upload between 1 and 10,000 rows.')
            missing=set(features)-set(frame.columns)
            if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
            s,p=predict(frame); out=frame.copy(); out['churn_score']=s; out['predicted_churn']=p; out['risk_tier']=risk(s)
            st.metric('High-risk records',int((out.risk_tier=='High').sum())); st.dataframe(out,use_container_width=True); st.download_button('Download predictions',out.to_csv(index=False),'churn_predictions.csv','text/csv')
        except Exception as e: st.error(str(e))
elif page=='Model performance':
    st.title('Model evaluation')
    st.caption('Saved held-out metrics from the original Colab training session.')
    cols=st.columns(3)
    for i,(k,v) in enumerate(metrics.items()): cols[i%3].metric(k,f'{v:.2%}')
    st.subheader('Five-fold cross-validation comparison'); st.dataframe(comparison,use_container_width=True)
    st.plotly_chart(px.bar(comparison,x='Model',y=['ROC-AUC','F1 Score','Recall'],barmode='group',title='Validation performance'),use_container_width=True)
    st.subheader('Random Forest feature importance'); st.plotly_chart(px.bar(importance.sort_values('Importance'),x='Importance',y='Feature',orientation='h'),use_container_width=True)
    st.caption('Impurity-based importance is not causal and does not explain individual predictions.')
elif page == 'Prediction history':

    st.title("Prediction History")

    st.caption(
        "Previously saved individual customer predictions."
    )

    history = get_predictions()

    if history.empty:

        st.info("No predictions have been saved yet.")

    else:

        a, b, c, d = st.columns(4)

        a.metric("Total predictions", len(history))

        b.metric(
            "High risk",
            int((history.risk_level == "High").sum())
        )

        c.metric(
            "Medium risk",
            int((history.risk_level == "Medium").sum())
        )

        d.metric(
            "Low risk",
            int((history.risk_level == "Low").sum())
        )

        selected_risk = st.selectbox(
            "Filter by risk level",
            ["All", "High", "Medium", "Low"]
        )

        filtered = history.copy()

        if selected_risk != "All":
            filtered = filtered[
                filtered["risk_level"] == selected_risk
            ]

        st.subheader("Saved predictions")

        st.dataframe(
            filtered.drop(columns=["customer_data"]),
            use_container_width=True
        )

        chart_data = (
            history["risk_level"]
            .value_counts()
            .rename_axis("Risk")
            .reset_index(name="Count")
        )

        fig = px.pie(
            chart_data,
            names="Risk",
            values="Count",
            title="Prediction Risk Distribution",
            color="Risk",
            color_discrete_map={
                "High": "#dc2626",
                "Medium": "#f59e0b",
                "Low": "#16a34a"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.download_button(
            "Download Prediction History",
            filtered.drop(columns=["customer_data"])
                    .to_csv(index=False),
            "prediction_history.csv",
            "text/csv"
        )
else:
    st.title('About ChurnIQ')
    st.markdown('A portfolio prototype for predicting telecom customer churn using a Random Forest pipeline. [Source dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset).')
    st.write('Original records: 3,150. Cleaned records: '+str(len(df))+'. Exact duplicates and ambiguous identical-feature records were excluded. Customer identifiers were unavailable; real-world generalization is unverified.')
    st.write('The model is a research prototype. Risk bands are heuristic; retention actions are not validated. SHAP provides individual prediction explanations. REST API integration is planned.')
