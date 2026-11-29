"""
HepatoAI 360° — Standalone Streamlit Clinical Liver Disease Intelligence App
Integrates with the unified DermAI 360 & HepatoAI ecosystem.
Run via:
    streamlit run liver_app.py
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings

warnings.filterwarnings("ignore")

DEFAULT_DATA_PATH = os.path.join("data", "liver_disease.csv")

# Set page configuration
st.set_page_config(
    page_title="HepatoAI 360° — Liver Disease Classification & Biomarker Intelligence",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(120deg, #f97316 0%, #eab308 50%, #00d2ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #94a3b8;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, delimiter=";")
    elif os.path.exists(DEFAULT_DATA_PATH):
        df = pd.read_csv(DEFAULT_DATA_PATH, delimiter=";")
    else:
        st.error(f"Default dataset not found at {DEFAULT_DATA_PATH}. Please upload a CSV file.")
        st.stop()

    df = df.rename(columns=lambda x: x.strip())
    df['category'] = df['category'].astype(str).str.strip()

    # Convert numeric fields
    for col in ['age', 'albumin', 'alkaline_phosphatase', 'alanine_aminotransferase',
                'aspartate_aminotransferase', 'bilirubin', 'cholinesterase',
                'cholesterol', 'creatinina', 'gamma_glutamyl_transferase', 'protein']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].mean())

    return df


def preprocess_data(df):
    df_proc = df.copy()

    # Encode sex
    if df_proc['sex'].dtype == object:
        df_proc['sex'] = df_proc['sex'].astype(str).str.strip().str.lower().map({'m': 0, 'f': 1}).fillna(0).astype(int)

    le_category = LabelEncoder()
    df_proc['category_encoded'] = le_category.fit_transform(df_proc['category'])

    # Features and target
    drop_cols = ['category', 'category_encoded']
    X = df_proc.drop([c for c in drop_cols if c in df_proc.columns], axis=1)
    y = df_proc['category_encoded']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, le_category, scaler, X.columns


def train_models(X_train, y_train):
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Support Vector Machine": SVC(kernel='rbf', probability=True, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB()
    }

    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(eval_metric='mlogloss', random_state=42)
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(random_state=42, verbose=-1)
    except ImportError:
        pass

    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model

    return trained_models


def evaluate_models(models, X_test, y_test, le_category):
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=le_category.classes_, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {
            "accuracy": accuracy,
            "report": report,
            "confusion_matrix": cm
        }
    return results


def main():
    st.markdown('<div class="main-title">🫀 HepatoAI 360° — Precision Liver Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Unified Clinical Machine Learning Suite for Hepatic Pathology Classification & Gut-Liver-Skin Axis Monitoring</div>', unsafe_allow_html=True)

    # Sidebar
    st.sidebar.title("🫀 HepatoAI Navigation")
    uploaded_file = st.sidebar.file_uploader("Upload Alternate Dataset (CSV)", type=["csv"])

    page = st.sidebar.radio("Navigation Menu", [
        "Clinical Diagnostic Prediction",
        "Benchmark Model Evaluation",
        "Automated Model Training",
        "Exploratory Biomarker Analysis",
        "Dataset Architecture"
    ])

    df = load_data(uploaded_file)

    if page == "Dataset Architecture":
        st.header("📂 Clinical Dataset Architecture")
        st.write(f"**Source Data Location:** `{DEFAULT_DATA_PATH}`")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Patient Records", f"{df.shape[0]:,}")
        col2.metric("Clinical Biomarkers", f"{df.shape[1] - 1}")
        col3.metric("Hepatic Pathologies", f"{df['category'].nunique()}")

        st.subheader("Sample Records")
        st.dataframe(df.head(10), use_container_width=True)

        st.subheader("Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)

        st.subheader("Pathology Distribution")
        fig, ax = plt.subplots(figsize=(8, 4))
        df['category'].value_counts().plot(kind='bar', color=['#10b981', '#f59e0b', '#ff6b35', '#8b5cf6', '#ef4444'], ax=ax)
        ax.set_title("Pathology Distribution in Clinical Cohort")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    elif page == "Exploratory Biomarker Analysis":
        st.header("🔬 Exploratory Biomarker Correlation")
        numeric_df = df.select_dtypes(include=[np.number])

        st.subheader("Biomarker Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap='coolwarm', ax=ax)
        st.pyplot(fig)

        st.subheader("Enzyme Distributions by Pathology")
        feature = st.selectbox("Select Biomarker to Visualize", [
            'alanine_aminotransferase', 'aspartate_aminotransferase', 'bilirubin',
            'gamma_glutamyl_transferase', 'albumin', 'cholinesterase'
        ])

        colA, colB = st.columns(2)
        with colA:
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            sns.boxplot(x='category', y=feature, data=df, ax=ax1, palette="Set2")
            ax1.set_xticklabels(ax1.get_xticklabels(), rotation=30)
            ax1.set_title(f"{feature} Distribution by Category")
            st.pyplot(fig1)

        with colB:
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            sns.histplot(df[feature], kde=True, ax=ax2, color="#f97316")
            ax2.set_title(f"Overall Cohort Density: {feature}")
            st.pyplot(fig2)

    elif page == "Automated Model Training":
        st.header("⚙️ Train Multi-Model Diagnostic Classifiers")
        st.write("Train and benchmark 6+ clinical machine learning classifiers simultaneously with stratified 80/20 partitioning and feature standardization.")

        X_train_scaled, X_test_scaled, y_train, y_test, le_category, scaler, feature_names = preprocess_data(df)

        if st.button("🚀 Train & Benchmark All Models", type="primary"):
            with st.spinner("Training Random Forest, Logistic Regression, SVM, Decision Tree, KNN, Naive Bayes..."):
                models = train_models(X_train_scaled, y_train)
                results = evaluate_models(models, X_test_scaled, y_test, le_category)

                st.session_state.models = models
                st.session_state.results = results
                st.session_state.le_category = le_category
                st.session_state.scaler = scaler
                st.session_state.feature_names = feature_names

            st.success("✅ All models trained and validated successfully!")

            accuracy_data = [
                {"Classifier Model": name, "Test Accuracy": f"{res['accuracy'] * 100:.2f}%"}
                for name, res in sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
            ]
            st.dataframe(pd.DataFrame(accuracy_data), use_container_width=True)

    elif page == "Benchmark Model Evaluation":
        st.header("📊 Benchmark Evaluation & Confusion Matrices")

        if "results" not in st.session_state:
            with st.spinner("Initializing models..."):
                X_train_scaled, X_test_scaled, y_train, y_test, le_category, scaler, feature_names = preprocess_data(df)
                models = train_models(X_train_scaled, y_train)
                results = evaluate_models(models, X_test_scaled, y_test, le_category)
                st.session_state.models = models
                st.session_state.results = results
                st.session_state.le_category = le_category
                st.session_state.scaler = scaler
                st.session_state.feature_names = feature_names

        results = st.session_state.results
        le_category = st.session_state.le_category

        selected_model = st.selectbox("Select Model for In-Depth Evaluation", list(results.keys()))
        res = results[selected_model]

        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Classification Accuracy", f"{res['accuracy'] * 100:.2f}%")
            st.write("**Classification Report:**")
            st.dataframe(pd.DataFrame(res["report"]).transpose(), use_container_width=True)

        with col2:
            st.write(f"**Confusion Matrix: {selected_model}**")
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(res["confusion_matrix"], annot=True, fmt='d', cmap='Blues',
                        xticklabels=le_category.classes_,
                        yticklabels=le_category.classes_, ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual Ground Truth")
            st.pyplot(fig)

    elif page == "Clinical Diagnostic Prediction":
        st.header("🩺 Patient Liver Panel & De Ritis Assessment")
        st.write("Input patient laboratory biomarkers to compute instantaneous machine learning classification, De Ritis ratio, cutaneous risk, and cellular nutrition.")

        # Presets
        st.subheader("⚡ 1-Click Benchmark Clinical Presets")
        preset_cols = st.columns(5)
        presets = {
            "Healthy Donor": {"age": 32, "sex": "m", "albumin": 42.2, "alkaline_phosphatase": 41.9, "alanine_aminotransferase": 35.8, "aspartate_aminotransferase": 31.1, "bilirubin": 16.1, "cholinesterase": 5.82, "cholesterol": 4.60, "creatinina": 109.0, "gamma_glutamyl_transferase": 21.5, "protein": 67.1},
            "Suspected Stress": {"age": 55, "sex": "m", "albumin": 47.3, "alkaline_phosphatase": 106.0, "alanine_aminotransferase": 208.8, "aspartate_aminotransferase": 130.6, "bilirubin": 0.8, "cholinesterase": 14.80, "cholesterol": 8.08, "creatinina": 76.0, "gamma_glutamyl_transferase": 71.6, "protein": 78.3},
            "Acute Hepatitis": {"age": 38, "sex": "m", "albumin": 45.0, "alkaline_phosphatase": 56.3, "alanine_aminotransferase": 87.0, "aspartate_aminotransferase": 164.2, "bilirubin": 17.0, "cholinesterase": 7.09, "cholesterol": 3.20, "creatinina": 79.3, "gamma_glutamyl_transferase": 90.4, "protein": 70.1},
            "Hepatic Fibrosis": {"age": 40, "sex": "m", "albumin": 39.0, "alkaline_phosphatase": 43.1, "alanine_aminotransferase": 23.8, "aspartate_aminotransferase": 114.7, "bilirubin": 11.0, "cholinesterase": 9.64, "cholesterol": 4.20, "creatinina": 70.9, "gamma_glutamyl_transferase": 127.3, "protein": 81.3},
            "Cirrhosis / End-Stage": {"age": 41, "sex": "m", "albumin": 31.0, "alkaline_phosphatase": 85.3, "alanine_aminotransferase": 4.8, "aspartate_aminotransferase": 60.2, "bilirubin": 200.0, "cholinesterase": 1.80, "cholesterol": 5.34, "creatinina": 106.4, "gamma_glutamyl_transferase": 151.0, "protein": 71.8}
        }

        active_preset = "Healthy Donor"
        for i, (p_name, p_vals) in enumerate(presets.items()):
            if preset_cols[i].button(p_name):
                st.session_state.active_vals = p_vals

        current_vals = st.session_state.get("active_vals", presets["Healthy Donor"])

        with st.form("liver_prediction_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Age (years)", min_value=1, max_value=110, value=int(current_vals['age']))
                sex = st.selectbox("Biological Sex", options=["m", "f"], index=0 if current_vals['sex'] == 'm' else 1)
                albumin = st.number_input("Albumin (ALB, g/L) [Normal: 35–52]", min_value=0.0, value=float(current_vals['albumin']))
                alkaline_phosphatase = st.number_input("Alkaline Phosphatase (ALP, U/L) [Normal: 35–105]", min_value=0.0, value=float(current_vals['alkaline_phosphatase']))

            with col2:
                alanine_aminotransferase = st.number_input("ALT / SGPT (U/L) [Normal: 7–56]", min_value=0.0, value=float(current_vals['alanine_aminotransferase']))
                aspartate_aminotransferase = st.number_input("AST / SGOT (U/L) [Normal: 10–40]", min_value=0.0, value=float(current_vals['aspartate_aminotransferase']))
                bilirubin = st.number_input("Total Bilirubin (BIL, µmol/L) [Normal: 1.7–21]", min_value=0.0, value=float(current_vals['bilirubin']))
                cholinesterase = st.number_input("Cholinesterase (CHE, kU/L) [Normal: 5.3–12.9]", min_value=0.0, value=float(current_vals['cholinesterase']))

            with col3:
                cholesterol = st.number_input("Total Cholesterol (CHOL, mmol/L) [Normal: 3.0–5.2]", min_value=0.0, value=float(current_vals['cholesterol']))
                creatinina = st.number_input("Creatinine (CREA, µmol/L) [Normal: 60–110]", min_value=0.0, value=float(current_vals['creatinina']))
                gamma_glutamyl_transferase = st.number_input("GGT (U/L) [Normal: 9–48]", min_value=0.0, value=float(current_vals['gamma_glutamyl_transferase']))
                protein = st.number_input("Total Protein (PROT, g/L) [Normal: 60–80]", min_value=0.0, value=float(current_vals['protein']))

            model_choice = st.selectbox("Select ML Classifier", ["Random Forest", "Logistic Regression", "Support Vector Machine"])
            submit = st.form_submit_button("🩺 Run HepatoAI Diagnostic Inference", type="primary")

        if submit:
            from models.liver_disease_model import predict_liver_disease
            input_dict = {
                "age": age, "sex": sex, "albumin": albumin, "alkaline_phosphatase": alkaline_phosphatase,
                "alanine_aminotransferase": alanine_aminotransferase, "aspartate_aminotransferase": aspartate_aminotransferase,
                "bilirubin": bilirubin, "cholinesterase": cholinesterase, "cholesterol": cholesterol,
                "creatinina": creatinina, "gamma_glutamyl_transferase": gamma_glutamyl_transferase, "protein": protein
            }

            res = predict_liver_disease(input_dict, model_name=model_choice)

            st.success(f"### Predicted Diagnosis: {res['icon']} **{res['display_name']}** ({res['badge']})")
            st.info(res['description'])

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Probability Distribution")
                proba_df = pd.DataFrame(list(res['probabilities'].items()), columns=["Pathology", "Probability (%)"])
                st.dataframe(proba_df, use_container_width=True)

                fig, ax = plt.subplots(figsize=(6, 3))
                sns.barplot(data=proba_df, x="Probability (%)", y="Pathology", palette="Spectral", ax=ax)
                st.pyplot(fig)

            with c2:
                st.subheader("De Ritis Ratio & Biomarker Alerts")
                de_ritis = res['biomarkers']['de_ritis']
                st.markdown(f"**De Ritis Ratio (AST/ALT):** `{de_ritis['ratio']}`")
                st.write(de_ritis['interpretation'])

                if res['biomarkers']['flags']:
                    st.write("**Abnormal Biomarkers Detected:**")
                    for flag in res['biomarkers']['flags']:
                        st.warning(f"⚠️ **{flag['marker']} ({flag['level']})**: {flag['value']} — {flag['msg']}")
                else:
                    st.success("✅ All evaluated hepatic biomarkers are within normal physiological bounds.")

            st.markdown("---")
            st.subheader("🧬 Gut-Liver-Skin Axis & Cutaneous Manifestations")
            st.write(res['hepato_dermal_crossover']['pathophysiology_bridge'])

            col_skin, col_rx = st.columns(2)
            with col_skin:
                st.write("**Observable Cutaneous Stigmata:**")
                for stig in res['hepato_dermal_crossover']['cutaneous_stigmata']:
                    st.markdown(f"- **{stig['sign']}**: {stig['detail']}")

            with col_rx:
                st.write("**Dermatology Drug Safety Advisory:**")
                for drug, note in res['hepato_dermal_crossover']['dermatology_rx_safety'].items():
                    st.markdown(f"- **{drug.title()}**: {note}")

            st.markdown("---")
            st.subheader("🥗 Targeted Hepatic Cellular Nutrition & Phase I/II Detox")
            diet = res['hepatic_diet']
            st.markdown(f"**Protocol Philosophy:** {diet['philosophy']}")
            st.write(diet['rationale'])

            d_cols = st.columns(len(diet['superfoods']))
            for idx, sf in enumerate(diet['superfoods']):
                with d_cols[idx]:
                    st.markdown(f"### {sf['icon']}")
                    st.markdown(f"**{sf['name']}**")
                    st.caption(f"*Target: {sf['nutrient']}*")
                    st.write(sf['cellular_action'])


if __name__ == "__main__":
    main()
