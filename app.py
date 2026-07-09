import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from joblib import load
import shap
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

logistic_model = load(BASE_DIR / "logistic_model.pkl")
rf_model = load(BASE_DIR / "rf_model.pkl")
xgb_model = load(BASE_DIR / "xgb_model.pkl")

tab1, tab2 = st.tabs(["Prediction", "Model Insights"])
preprocessor = rf_model.named_steps["preprocessor"]
rf_classifier = rf_model.named_steps["model"]

with tab1:

    st.title("Customer Churn Prediction App")

    st.write("Enter customer details to predict churn probability")

    input_help = {
        "gender": "Customer's gender (Male or Female).",
        "senior": "Indicates whether the customer is a senior citizen (1 = Yes, 0 = No).",
        "partner": "Whether the customer has a spouse or partner (Yes/No).",
        "dependents": "Whether the customer has dependents such as children or family members (Yes/No).",
        "tenure": "Number of months the customer has stayed with the company.",
        "phoneservice": "Whether the customer subscribes to phone service (Yes/No).",
        "multiplelines": "Whether the customer has multiple phone lines (Yes/No/No phone service).",
        "internet": "Type of internet service used by the customer (DSL, Fiber optic, or No).",
        "onlinesecurity": "Whether the customer has an online security service add-on (Yes/No/No internet service).",
        "onlinebackup": "Whether the customer has an online backup service (Yes/No/No internet service).",
        "deviceprotection": "Whether the customer has device protection coverage (Yes/No/No internet service).",
        "techsupport": "Whether the customer has access to technical support services (Yes/No/No internet service).",
        "streamingtv": "Whether the customer subscribes to TV streaming services (Yes/No/No internet service).",
        "streamingmovies": "Whether the customer subscribes to movie streaming services (Yes/No/No internet service).",
        "contract": "The customer's contract type (Month-to-month, One year, or Two year).",
        "paperless": "Whether the customer uses paperless billing (Yes/No).",
        "payment": "The payment method used by the customer (electronic check, mailed check, bank transfer, or credit card).",
        "monthly": "The monthly amount charged to the customer for services.",
        "total": "The total amount charged to the customer since the start of their subscription."
    }


    model_choice = st.selectbox(
        "Choose Model",
        ["Logistic Regression", "Random Forest", "XGBoost"]
    )


    gender = st.selectbox("Gender", ["Male","Female"], help=input_help["gender"])
    senior = st.selectbox("Senior Citizen", [0,1], help=input_help["senior"])
    partner = st.selectbox("Partner", ["Yes","No"], help=input_help["partner"])
    dependents = st.selectbox("Dependents", ["Yes","No"], help=input_help["dependents"])

    tenure = st.slider("Tenure (months)",0,72, help=input_help["tenure"])

    phoneservice = st.selectbox("Phone Service", ["Yes","No"], help=input_help["phoneservice"])
    multiplelines = st.selectbox("Multiple Lines", ["Yes","No","No phone service"], help=input_help["multiplelines"])

    internet = st.selectbox("Internet Service", ["DSL","Fiber optic","No"], help=input_help["internet"])

    onlinesecurity = st.selectbox("Online Security", ["Yes","No","No internet service"], help=input_help["onlinesecurity"])
    onlinebackup = st.selectbox("Online Backup", ["Yes","No","No internet service"], help=input_help["onlinebackup"])
    deviceprotection = st.selectbox("Device Protection", ["Yes","No","No internet service"], help=input_help["deviceprotection"])
    techsupport = st.selectbox("Tech Support", ["Yes","No","No internet service"], help=input_help["techsupport"])

    streamingtv = st.selectbox("Streaming TV", ["Yes","No","No internet service"], help=input_help["streamingtv"])
    streamingmovies = st.selectbox("Streaming Movies", ["Yes","No","No internet service"], help=input_help["streamingmovies"])

    contract = st.selectbox("Contract", ["Month-to-month","One year","Two year"], help=input_help["contract"])
    paperless = st.selectbox("Paperless Billing", ["Yes","No"], help=input_help["paperless"])

    payment = st.selectbox(
        "Payment Method",
        ["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"],
        help=input_help["payment"]
    )

    monthly = st.number_input("Monthly Charges",0.0,200.0, help=input_help["monthly"])
    total = st.number_input("Total Charges",0.0,10000.0, help=input_help["total"])


    data = pd.DataFrame({
    "gender":[gender],
    "SeniorCitizen":[senior],
    "Partner":[partner],
    "Dependents":[dependents],
    "tenure":[tenure],
    "PhoneService":[phoneservice],
    "MultipleLines":[multiplelines],
    "InternetService":[internet],
    "OnlineSecurity":[onlinesecurity],
    "OnlineBackup":[onlinebackup],
    "DeviceProtection":[deviceprotection],
    "TechSupport":[techsupport],
    "StreamingTV":[streamingtv],
    "StreamingMovies":[streamingmovies],
    "Contract":[contract],
    "PaperlessBilling":[paperless],
    "PaymentMethod":[payment],
    "MonthlyCharges":[monthly],
    "TotalCharges":[total]
    })

    X_transformed = preprocessor.transform(data)
    feature_names = preprocessor.get_feature_names_out()
    X_transformed_df = pd.DataFrame(
        X_transformed,
        columns=feature_names
    )
    explainer = shap.TreeExplainer(rf_classifier)


    if model_choice == "Logistic Regression":
        model = logistic_model
    elif model_choice == "Random Forest":
        model = rf_model
    else:
        model = xgb_model

    if st.button("Predict Churn"):

        prob = model.predict_proba(data)[0][1]

        st.metric("Churn Probability", f"{prob*100:.1f}%")
        st.progress(float(prob))

        if prob > 0.6:
            st.error("High Risk Customer")
        elif prob > 0.3:
            st.warning("Medium Risk Customer")
        else:
            st.success("Low Risk Customer")
        st.write(f"Model Used: **{model_choice}**")
        st.subheader("Prediction Explanation (SHAP)")

        X_transformed = preprocessor.transform(data)

        explainer = shap.Explainer(rf_classifier)
        shap_values = explainer(X_transformed_df)

        fig = plt.figure()

        shap.plots.waterfall(
            shap_values[0, :, 1],
            show=False
        )
        st.pyplot(fig)

with tab2:
    preprocessor = rf_model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()

    rf_classifier = rf_model.named_steps["model"]
    feature_importance = rf_classifier.feature_importances_

    feat_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": feature_importance
    }).sort_values("importance", ascending=False)

    top_features = feat_imp.head(15)
    fig, ax = plt.subplots(figsize=(10,6))
    ax.barh(top_features["feature"], top_features["importance"])
    ax.invert_yaxis()
    ax.set_title("Top Drivers of Customer Churn")
    st.pyplot(fig)

    st.subheader("SHAP Summary Plot")

    sample_data = pd.concat([data]*50, ignore_index=True)

    sample_data["tenure"] = np.random.randint(0, 72, size=50)
    sample_data["MonthlyCharges"] = np.random.uniform(20, 120, size=50)
    sample_data["TotalCharges"] = np.random.uniform(100, 5000, size=50)

    X_sample_transformed = preprocessor.transform(sample_data)
    feature_names = preprocessor.get_feature_names_out()

    X_sample_df = pd.DataFrame(
        X_sample_transformed,
        columns=feature_names
    )
    explainer = shap.Explainer(rf_classifier)
    shap_values = explainer(X_sample_df)

    fig = plt.figure()
    shap.plots.beeswarm(
        shap_values[:, :, 1],
        max_display=15,
        show=False
    )
    st.pyplot(fig)

    st.subheader("SHAP Feature Importance")

    fig = plt.figure()
    shap.plots.bar(
        shap_values[:, :, 1],
        max_display=15,
        show=False
    )
    st.pyplot(fig)

    performance_df = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
    "ROC AUC": [0.86, 0.85, 0.85],
    "F1 Score": [0.64, 0.65, 0.63],
    "Precision": [0.52, 0.56, 0.55],
    "Recall": [0.84, 0.78, 0.75]
})

    st.subheader("Model Performance")
    st.dataframe(performance_df)

    st.subheader("Business Insights")
    st.markdown("""
### Key Drivers of Customer Churn

Based on the model analysis and feature importance results, several factors significantly influence customer churn:

**1️⃣ Customer Tenure**
- Customers with shorter tenure are much more likely to churn.
- New customers have a higher probability of leaving compared to long-term subscribers.

**2️⃣ Contract Type**
- Customers on **month-to-month contracts** show the highest churn risk.
- Long-term contracts such as **one-year or two-year agreements significantly reduce churn**.

**3️⃣ Monthly Charges**
- Higher monthly charges correlate with increased churn probability.
- Customers paying more are more likely to switch providers if they perceive better value elsewhere.

**4️⃣ Internet Service Type**
- Customers using **fiber optic internet services** show relatively higher churn rates compared to DSL users.

**5️⃣ Lack of Value-Added Services**
- Customers without services like **online security, tech support, or device protection** are more likely to churn.

---

### Business Recommendations

• Encourage **long-term contracts** through discounts or loyalty rewards.  
• Offer **bundled services (security, tech support)** to increase customer retention.  
• Provide **special retention offers for high-charge customers** to reduce churn risk.  
• Focus retention campaigns on **new customers with low tenure**.
""")