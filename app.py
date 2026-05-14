import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Customer Churn Analyzer", page_icon="📊", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)
    df['Churn'] = df['Churn'].map({'No': 0, 'Yes': 1})
    return df

df = load_data()

st.title("Telco Customer Churn Analyzer 📊")
st.markdown("This application helps analyze customer churn patterns and predict whether a new customer is likely to churn.")

tab1, tab2 = st.tabs(["Dashboard (EDA)", "Churn Predictor"])

with tab1:
    st.header("Exploratory Data Analysis")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Customers", f"{len(df):,}")
    with col2:
        churn_rate = df['Churn'].mean() * 100
        st.metric("Overall Churn Rate", f"{churn_rate:.2f}%")
    with col3:
        avg_monthly = df['MonthlyCharges'].mean()
        st.metric("Average Monthly Charges", f"${avg_monthly:.2f}")

    st.markdown("### Churn Distribution")
    fig_churn = px.pie(df, names=df['Churn'].map({0: 'Retained', 1: 'Churned'}), title='Customer Churn Distribution', hole=0.4, color_discrete_sequence=['#2ecc71', '#e74c3c'])
    st.plotly_chart(fig_churn, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Churn by Contract Type")
        fig_contract = px.histogram(df, x='Contract', color=df['Churn'].map({0: 'Retained', 1: 'Churned'}), barmode='group', color_discrete_sequence=['#2ecc71', '#e74c3c'])
        st.plotly_chart(fig_contract, use_container_width=True)

    with col_b:
        st.markdown("### Monthly Charges vs Churn")
        fig_charges = px.box(df, x=df['Churn'].map({0: 'Retained', 1: 'Churned'}), y='MonthlyCharges', color=df['Churn'].map({0: 'Retained', 1: 'Churned'}), color_discrete_sequence=['#2ecc71', '#e74c3c'])
        st.plotly_chart(fig_charges, use_container_width=True)

    st.markdown("### Churn by Internet Service")
    fig_internet = px.histogram(df, x='InternetService', color=df['Churn'].map({0: 'Retained', 1: 'Churned'}), barmode='group', color_discrete_sequence=['#2ecc71', '#e74c3c'])
    st.plotly_chart(fig_internet, use_container_width=True)


with tab2:
    st.header("Predict Customer Churn")
    st.markdown("Enter the customer's details below to predict their likelihood of churning.")
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=12)
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=600.0)
            contract = st.selectbox("Contract Type", df['Contract'].unique())
            internet_service = st.selectbox("Internet Service", df['InternetService'].unique())
            payment_method = st.selectbox("Payment Method", df['PaymentMethod'].unique())
        
        with col2:
            gender = st.selectbox("Gender", df['gender'].unique())
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", df['Partner'].unique())
            dependents = st.selectbox("Dependents", df['Dependents'].unique())
            phone_service = st.selectbox("Phone Service", df['PhoneService'].unique())
            paperless_billing = st.selectbox("Paperless Billing", df['PaperlessBilling'].unique())
            
        submit_button = st.form_submit_button(label="Predict Churn")

    if submit_button:
        with st.spinner("Analyzing and predicting..."):
            # Prepare data for simple model
            features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Contract', 'InternetService', 'PaymentMethod', 'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
            X = df[features].copy()
            y = df['Churn']
            
            # Encode categorical columns
            encoders = {}
            for col in X.select_dtypes(include=['object']).columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col])
                encoders[col] = le
            
            # Prepare user input
            user_data = pd.DataFrame({
                'tenure': [tenure],
                'MonthlyCharges': [monthly_charges],
                'TotalCharges': [total_charges],
                'Contract': [contract],
                'InternetService': [internet_service],
                'PaymentMethod': [payment_method],
                'gender': [gender],
                'SeniorCitizen': [1 if senior_citizen == "Yes" else 0],
                'Partner': [partner],
                'Dependents': [dependents],
                'PhoneService': [phone_service],
                'PaperlessBilling': [paperless_billing]
            })
            
            for col in user_data.select_dtypes(include=['object']).columns:
                if col in encoders:
                    user_data[col] = encoders[col].transform(user_data[col])
            
            # Train simple model on the fly
            model = RandomForestClassifier(n_estimators=50, random_state=42)
            model.fit(X, y)
            
            # Predict
            prediction = model.predict(user_data)[0]
            probability = model.predict_proba(user_data)[0][1]
            
            st.markdown("---")
            if prediction == 1:
                st.error(f"⚠️ High Risk of Churn! (Probability: {probability:.1%})")
                st.markdown("**Suggestions:** Consider offering a discount on monthly charges or upgrading their internet service plan.")
            else:
                st.success(f"✅ Customer is Likely to Stay. (Churn Probability: {probability:.1%})")
                st.markdown("**Suggestions:** This customer is stable. Consider upselling longer-term contracts to ensure continued loyalty.")
