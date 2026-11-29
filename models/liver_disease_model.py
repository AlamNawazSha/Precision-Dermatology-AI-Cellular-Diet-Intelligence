"""
HepatoAI 360° — Machine Learning Diagnostic & Biomarker Intelligence Engine
Classifies Liver Pathologies:
  0: no_disease (Healthy / Blood Donor)
  1: suspect_disease (Borderline Hepatic Dysfunction)
  2: hepatitis (Viral / Toxic Hepatic Inflammation)
  3: fibrosis (Hepatic Fibrogenesis / Architectural Remodeling)
  4: cirrhosis (End-Stage Hepatic Cirrhosis)

Coupled with:
  1. De Ritis Ratio (AST/ALT) & Hepatic Enzyme Biomarker Profiling
  2. Gut-Liver-Skin Axis Integration (Cutaneous Stigmata & Dermatology Drug Hepatotoxicity Monitoring)
  3. Targeted Hepatic Cellular Nutrition & Phase I/II Detoxification Protocols
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
import joblib

DATA_PATH = os.path.join("data", "liver_disease.csv")
MODEL_DIR = os.path.join("models", "saved")
MODEL_FILE = os.path.join(MODEL_DIR, "liver_models.joblib")

FEATURE_NAMES = [
    'age', 'sex', 'albumin', 'alkaline_phosphatase',
    'alanine_aminotransferase', 'aspartate_aminotransferase',
    'bilirubin', 'cholinesterase', 'cholesterol', 'creatinina',
    'gamma_glutamyl_transferase', 'protein'
]

FEATURE_LABELS = {
    'age': {'label': 'Patient Age', 'unit': 'years', 'normal': '18 – 85'},
    'sex': {'label': 'Biological Sex', 'unit': 'm / f', 'normal': 'm (0) / f (1)'},
    'albumin': {'label': 'Serum Albumin (ALB)', 'unit': 'g/L', 'normal': '35.0 – 52.0'},
    'alkaline_phosphatase': {'label': 'Alkaline Phosphatase (ALP)', 'unit': 'U/L', 'normal': '35.0 – 105.0'},
    'alanine_aminotransferase': {'label': 'Alanine Aminotransferase (ALT)', 'unit': 'U/L', 'normal': '7.0 – 56.0'},
    'aspartate_aminotransferase': {'label': 'Aspartate Aminotransferase (AST)', 'unit': 'U/L', 'normal': '10.0 – 40.0'},
    'bilirubin': {'label': 'Total Bilirubin (BIL)', 'unit': 'µmol/L', 'normal': '1.7 – 21.0'},
    'cholinesterase': {'label': 'Cholinesterase (CHE)', 'unit': 'kU/L', 'normal': '5.3 – 12.9'},
    'cholesterol': {'label': 'Total Cholesterol (CHOL)', 'unit': 'mmol/L', 'normal': '3.0 – 5.2'},
    'creatinina': {'label': 'Serum Creatinine (CREA)', 'unit': 'µmol/L', 'normal': '60.0 – 110.0'},
    'gamma_glutamyl_transferase': {'label': 'Gamma-Glutamyl Transferase (GGT)', 'unit': 'U/L', 'normal': '9.0 – 48.0'},
    'protein': {'label': 'Total Protein (PROT)', 'unit': 'g/L', 'normal': '60.0 – 80.0'}
}

CATEGORY_INFO = {
    "no_disease": {
        "name": "Healthy Liver (No Disease)",
        "badge": "Normal / Healthy",
        "severity": "Low",
        "color": "#10b981",
        "description": "Hepatic parenchymal architecture and transaminase levels within physiological equilibrium. Intact synthetic capacity and physiological bile acid clearance.",
        "icon": "✅"
    },
    "suspect_disease": {
        "name": "Suspected Hepatic Stress / Early Dysfunction",
        "badge": "Borderline / Watch",
        "severity": "Medium",
        "color": "#f59e0b",
        "description": "Borderline elevation of hepatocellular enzymes or atypical protein ratios indicating occult hepatic stress, early steatosis (fatty liver), or subclinical toxic insult.",
        "icon": "⚠️"
    },
    "hepatitis": {
        "name": "Hepatitis (Active Hepatocellular Necroinflammation)",
        "badge": "High Risk / Acute",
        "severity": "High",
        "color": "#ff6b35",
        "description": "Marked acute or chronic hepatocellular injury with prominent transaminitis (ALT/AST spike), cellular necrosis, and parenchymal inflammatory infiltration (viral, autoimmune, or drug-induced).",
        "icon": "🔥"
    },
    "fibrosis": {
        "name": "Hepatic Fibrosis (Extracellular Matrix Remodeling)",
        "badge": "High Risk / Progressive",
        "severity": "High",
        "color": "#8b5cf6",
        "description": "Progressive accumulation of extracellular matrix proteins (collagen type I/III) bridging portal tracts. Dynamic intermediate phase preceding irreversible architectural distortion.",
        "icon": "🧬"
    },
    "cirrhosis": {
        "name": "Cirrhosis (End-Stage Architectural Remodeling & Portal HTN)",
        "badge": "Critical Risk / Decompensation Risk",
        "severity": "Critical",
        "color": "#ef4444",
        "description": "Diffuse hepatic fibrosis with regenerative nodule formation, synthetic exhaustion (hypoalbuminemia, coagulopathy), portal hypertension, and prominent systemic cutaneous manifestations.",
        "icon": "🚨"
    }
}

# Preset Clinical Benchmark Profiles for 1-Click Verification
BENCHMARK_PROFILES = [
    {
        "id": "healthy_donor",
        "name": "Healthy Donor (Normal Profile)",
        "category": "no_disease",
        "values": {
            "age": 32, "sex": "m", "albumin": 42.2, "alkaline_phosphatase": 41.9,
            "alanine_aminotransferase": 35.8, "aspartate_aminotransferase": 31.1,
            "bilirubin": 16.1, "cholinesterase": 5.82, "cholesterol": 4.60,
            "creatinina": 109.0, "gamma_glutamyl_transferase": 21.5, "protein": 67.1
        },
        "notes": "Classic healthy blood donor profile with balanced AST/ALT (<1.0) and optimal serum albumin."
    },
    {
        "id": "suspect_case",
        "name": "Suspected Subclinical Hepatopathy",
        "category": "suspect_disease",
        "values": {
            "age": 55, "sex": "m", "albumin": 47.3, "alkaline_phosphatase": 106.0,
            "alanine_aminotransferase": 208.8, "aspartate_aminotransferase": 130.6,
            "bilirubin": 0.8, "cholinesterase": 14.80, "cholesterol": 8.08,
            "creatinina": 76.0, "gamma_glutamyl_transferase": 71.6, "protein": 78.3
        },
        "notes": "Pronounced transaminase and GGT elevation with elevated cholesterol indicating metabolic steatosis."
    },
    {
        "id": "hepatitis_case",
        "name": "Active Viral / Toxic Hepatitis",
        "category": "hepatitis",
        "values": {
            "age": 38, "sex": "m", "albumin": 45.0, "alkaline_phosphatase": 56.3,
            "alanine_aminotransferase": 87.0, "aspartate_aminotransferase": 164.2,
            "bilirubin": 17.0, "cholinesterase": 7.09, "cholesterol": 3.20,
            "creatinina": 79.3, "gamma_glutamyl_transferase": 90.4, "protein": 70.1
        },
        "notes": "Acute hepatocellular necroinflammation with transaminitis and elevated GGT."
    },
    {
        "id": "fibrosis_case",
        "name": "Progressive Hepatic Fibrosis",
        "category": "fibrosis",
        "values": {
            "age": 40, "sex": "m", "albumin": 39.0, "alkaline_phosphatase": 43.1,
            "alanine_aminotransferase": 23.8, "aspartate_aminotransferase": 114.7,
            "bilirubin": 11.0, "cholinesterase": 9.64, "cholesterol": 4.20,
            "creatinina": 70.9, "gamma_glutamyl_transferase": 127.3, "protein": 81.3
        },
        "notes": "Inverted De Ritis ratio (AST > ALT) with marked GGT elevation indicating active collagen remodeling."
    },
    {
        "id": "cirrhosis_case",
        "name": "Decompensated Cirrhosis (Portal HTN)",
        "category": "cirrhosis",
        "values": {
            "age": 41, "sex": "m", "albumin": 31.0, "alkaline_phosphatase": 85.3,
            "alanine_aminotransferase": 4.8, "aspartate_aminotransferase": 60.2,
            "bilirubin": 200.0, "cholinesterase": 1.80, "cholesterol": 5.34,
            "creatinina": 106.4, "gamma_glutamyl_transferase": 151.0, "protein": 71.8
        },
        "notes": "Severe hypoalbuminemia (31.0 g/L), hyperbilirubinemia (200 µmol/L), depressed cholinesterase (1.8), and AST/ALT ratio > 12."
    }
]


def cap_outliers_iqr(df_in, numeric_cols):
    """Winsorize outliers using Interquartile Range (IQR) as validated in clinical EDA."""
    df_out = df_in.copy()
    for col in numeric_cols:
        q1 = df_out[col].quantile(0.25)
        q3 = df_out[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df_out[col] = np.clip(df_out[col], lower, upper)
    return df_out


def load_and_preprocess_dataset(csv_path=DATA_PATH):
    """Ingest, clean, and standardize the liver dataset."""
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    # Load with semicolon delimiter
    df = pd.read_csv(csv_path, delimiter=";")
    df.columns = df.columns.str.strip()

    # Clean category column
    df['category'] = df['category'].astype(str).str.strip()

    # Normalize numeric columns
    for col in ['age', 'albumin', 'alkaline_phosphatase', 'alanine_aminotransferase',
                'aspartate_aminotransferase', 'bilirubin', 'cholinesterase',
                'cholesterol', 'creatinina', 'gamma_glutamyl_transferase', 'protein']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        # Impute missing values with column median/mean
        df[col] = df[col].fillna(df[col].mean())

    # Map / encode sex unconditionally
    df['sex'] = df['sex'].astype(str).str.strip().str.lower().map({'m': 0.0, 'f': 1.0, '0': 0.0, '1': 1.0}).fillna(0.0).astype(float)

    # Label encode target category
    le_category = LabelEncoder()
    # Ensure standardized ordering if possible
    known_order = ['no_disease', 'suspect_disease', 'hepatitis', 'fibrosis', 'cirrhosis']
    existing_classes = [c for c in known_order if c in df['category'].unique()]
    le_category.fit(existing_classes)
    df['category_encoded'] = le_category.transform(df['category'])

    # Winsorize numeric outliers
    numeric_features = [c for c in FEATURE_NAMES if c != 'sex']
    df_clean = cap_outliers_iqr(df, numeric_features)

    X = df_clean[FEATURE_NAMES]
    y = df_clean['category_encoded']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return df_clean, X, X_scaled, y, le_category, scaler


def train_liver_models(save_artifacts=True):
    """Train multiple ML classifiers and evaluate on cross-validation and held-out test splits."""
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    df_clean, X, X_scaled, y, le_category, scaler = load_and_preprocess_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Support Vector Machine": SVC(kernel='rbf', probability=True, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB()
    }

    # Optional gradient boosting libraries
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

    results = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        try:
            cv = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy').mean()
        except Exception:
            cv = acc

        trained_models[name] = model
        results[name] = {
            "accuracy": float(acc),
            "cv_mean": float(cv),
            "report": classification_report(y_test, y_pred, target_names=le_category.classes_, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
        }

    best_model_name = max(results.keys(), key=lambda k: results[k]["accuracy"])

    artifacts = {
        "models": trained_models,
        "results": results,
        "best_model_name": best_model_name,
        "le_category": le_category,
        "scaler": scaler,
        "feature_names": FEATURE_NAMES,
        "classes": list(le_category.classes_)
    }

    if save_artifacts:
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(artifacts, MODEL_FILE)
        print(f"✅ HepatoAI models trained and saved to {MODEL_FILE}")
        print(f"   Best Performing Model: {best_model_name} (Accuracy: {results[best_model_name]['accuracy'] * 100:.2f}%)")

    return artifacts


def get_trained_artifacts():
    """Retrieve pre-trained model artifacts or train on first run."""
    if os.path.exists(MODEL_FILE):
        try:
            return joblib.load(MODEL_FILE)
        except Exception as e:
            print(f"⚠️ Could not load saved liver models: {e}. Retraining...")
    return train_liver_models(save_artifacts=True)


def compute_biomarker_analysis(values):
    """
    Perform deep clinical analysis on liver panel biomarkers:
    - Transaminases (ALT, AST)
    - De Ritis Ratio (AST/ALT)
    - Cholestatic Enzymes (ALP, GGT)
    - Synthetic Function (Albumin, Total Protein, Cholinesterase)
    - Excretory Index (Total Bilirubin)
    """
    flags = []
    alt = float(values.get('alanine_aminotransferase', 30.0))
    ast = float(values.get('aspartate_aminotransferase', 25.0))
    alb = float(values.get('albumin', 42.0))
    alp = float(values.get('alkaline_phosphatase', 65.0))
    bil = float(values.get('bilirubin', 10.0))
    ggt = float(values.get('gamma_glutamyl_transferase', 25.0))
    che = float(values.get('cholinesterase', 8.0))
    prot = float(values.get('protein', 72.0))

    # De Ritis Ratio
    de_ritis = ast / max(alt, 1.0)
    de_ritis_text = ""
    de_ritis_status = "normal"
    if de_ritis > 2.0:
        de_ritis_status = "critical"
        de_ritis_text = f"AST/ALT Ratio = {de_ritis:.2f} (> 2.0). Strongly suggestive of advanced cirrhosis, severe alcoholic hepatopathy, or extensive hepatocellular necrosis."
    elif de_ritis > 1.0:
        de_ritis_status = "warning"
        de_ritis_text = f"AST/ALT Ratio = {de_ritis:.2f} (> 1.0). Indicates progressive fibrogenesis or chronic viral hepatitis."
    else:
        de_ritis_status = "healthy"
        de_ritis_text = f"AST/ALT Ratio = {de_ritis:.2f} (< 1.0). Normal physiological ratio (ALT typically exceeds AST in mild reversible non-alcoholic fatty liver states)."

    # ALT Flag
    if alt > 150:
        flags.append({"marker": "ALT", "level": "Severely High", "value": f"{alt:.1f} U/L", "normal": "7–56 U/L",
                      "type": "critical", "msg": "Marked transaminitis reflecting acute hepatocellular cytolysis."})
    elif alt > 56:
        flags.append({"marker": "ALT", "level": "Elevated", "value": f"{alt:.1f} U/L", "normal": "7–56 U/L",
                      "type": "warning", "msg": "Mild to moderate hepatocellular stress."})

    # AST Flag
    if ast > 150:
        flags.append({"marker": "AST", "level": "Severely High", "value": f"{ast:.1f} U/L", "normal": "10–40 U/L",
                      "type": "critical", "msg": "Mitochondrial and hepatocellular membrane leakage."})
    elif ast > 40:
        flags.append({"marker": "AST", "level": "Elevated", "value": f"{ast:.1f} U/L", "normal": "10–40 U/L",
                      "type": "warning", "msg": "Above physiological reference range."})

    # Bilirubin Flag
    if bil > 50:
        flags.append({"marker": "Bilirubin", "level": "Severe Jaundice", "value": f"{bil:.1f} µmol/L", "normal": "1.7–21 µmol/L",
                      "type": "critical", "msg": "Severe hyperbilirubinemia. High risk of clinical scleral icterus and intractable pruritus."})
    elif bil > 21:
        flags.append({"marker": "Bilirubin", "level": "Elevated", "value": f"{bil:.1f} µmol/L", "normal": "1.7–21 µmol/L",
                      "type": "warning", "msg": "Impaired biliary excretion or accelerated hemolysis."})

    # Albumin Flag
    if alb < 32:
        flags.append({"marker": "Albumin", "level": "Severe Hypoalbuminemia", "value": f"{alb:.1f} g/L", "normal": "35–52 g/L",
                      "type": "critical", "msg": "Severely impaired hepatic synthetic capacity. Risk of peripheral edema and ascites."})
    elif alb < 35:
        flags.append({"marker": "Albumin", "level": "Suboptimal", "value": f"{alb:.1f} g/L", "normal": "35–52 g/L",
                      "type": "warning", "msg": "Mild hepatic synthetic compromise or chronic systemic inflammation."})

    # GGT Flag
    if ggt > 100:
        flags.append({"marker": "GGT", "level": "Markedly Elevated", "value": f"{ggt:.1f} U/L", "normal": "9–48 U/L",
                      "type": "critical", "msg": "Significant biliary epithelial stress, enzyme induction, or cholestatic injury."})
    elif ggt > 48:
        flags.append({"marker": "GGT", "level": "Elevated", "value": f"{ggt:.1f} U/L", "normal": "9–48 U/L",
                      "type": "warning", "msg": "Early microsomal induction or biliary tree reactivity."})

    # Cholinesterase
    if che < 4.0:
        flags.append({"marker": "Cholinesterase", "level": "Depressed", "value": f"{che:.2f} kU/L", "normal": "5.3–12.9 kU/L",
                      "type": "critical", "msg": "Direct surrogate of end-stage loss of functional hepatocyte mass."})

    return {
        "flags": flags,
        "de_ritis": {
            "ratio": round(de_ritis, 2),
            "interpretation": de_ritis_text,
            "status": de_ritis_status
        }
    }


def compute_hepato_dermal_crossover(predicted_category, biomarker_analysis):
    """
    Bridge Liver Pathology with Dermatology AI:
    - Cutaneous stigmata of liver disease
    - Safety of common dermatological drugs (Isotretinoin, Methotrexate, Biologics)
    """
    crossover = {
        "cutaneous_stigmata": [],
        "dermatology_rx_safety": {},
        "pathophysiology_bridge": ""
    }

    if predicted_category == "cirrhosis":
        crossover["cutaneous_stigmata"] = [
            {"sign": "Spider Angiomas (Telangiectasias)", "detail": "Central arteriole with radiating spider-like capillaries on face, neck, and upper trunk due to elevated circulating estradiol."},
            {"sign": "Palmar Erythema", "detail": "Prominent erythema over thenar and hypothenar eminences, sparing central palm."},
            {"sign": "Hepatic Pruritus & Excoriations", "detail": "Pruritus triggered by retention of bile acids and pruritogens activating mu-opioid receptors."},
            {"sign": "Terry's Nails / Leukonychia", "detail": "Proximal nail plate turning chalk-white with distal brown band due to reduced vascularity and hypoalbuminemia."},
            {"sign": "Paper-Money Skin & Jaundice", "detail": "Diffuse thinning with visible superficial vessels and yellowing sclera/epidermis."}
        ]
        crossover["dermatology_rx_safety"] = {
            "isotretinoin": "STRICTLY CONTRAINDICATED (Extreme risk of catastrophic hepatotoxicity and lipid crisis).",
            "methotrexate": "ABSOLUTE CONTRAINDICATION (Fatal hepatic fibrosis acceleration risk).",
            "biologics": "Requires hepatology consultation; monitor viral hepatitis reactivation risk.",
            "topicals": "Preferred; avoid potent fluorinated steroids over extensive surface areas."
        }
        crossover["pathophysiology_bridge"] = "Cirrhosis impairs the clearance of sex hormones and bile salts, directly manifesting as vascular cutaneous neovascularization, epidermal atrophy, and severe neuropathic pruritus."

    elif predicted_category in ("hepatitis", "fibrosis"):
        crossover["cutaneous_stigmata"] = [
            {"sign": "Lichen Planus Association", "detail": "Strong epidemiologic correlation with chronic Hepatitis C infection; presenting with pruritic purple polygonal papules."},
            {"sign": "Porphyria Cutanea Tarda (PCT)", "detail": "Cutaneous fragility, subepidermal bullae on sun-exposed dorsal hands, and hypertrichosis."},
            {"sign": "Leukocytoclastic Vasculitis", "detail": "Palpable purpura over lower extremities triggered by cryoglobulinemia."},
            {"sign": "Prurigo Nodularis", "detail": "Secondary to continuous bile acid pruritus."}
        ]
        crossover["dermatology_rx_safety"] = {
            "isotretinoin": "PAUSE or POSTPONE. Transaminases must normalize (<1.5x ULN) before considering low-dose titration.",
            "methotrexate": "CONTRAINDICATED. Elevated baseline transaminases preclude antifolate therapy.",
            "systemic_corticosteroids": "Use with extreme caution to avoid viral rebound."
        }
        crossover["pathophysiology_bridge"] = "Viral and toxic hepatitis trigger systemic immune complex deposition in dermal postcapillary venules and upregulate circulating pruritogens."

    elif predicted_category == "suspect_disease":
        crossover["cutaneous_stigmata"] = [
            {"sign": "Acanthosis Nigricans", "detail": "Hyperpigmented velvety plaques in flexural folds secondary to insulin resistance in non-alcoholic fatty liver (NAFLD)."},
            {"sign": "Adult Acne Flare-ups", "detail": "Impaired hepatic phase II clearance of circulating androgens and IGF-1 stimulation of sebaceous lipogenesis."},
            {"sign": "Seborrheic Dermatitis Flares", "detail": "Metabolic lipid dysregulation altering sebum lipid composition."}
        ]
        crossover["dermatology_rx_safety"] = {
            "isotretinoin": "PERMISSIBLE WITH CAUTION. Baseline and monthly LFTs + lipid panel mandatory. Initiate at 0.25 mg/kg.",
            "methotrexate": "Requires fibroscan / baseline non-invasive fibrosis index (FIB-4) prior to initiation."
        }
        crossover["pathophysiology_bridge"] = "Early metabolic hepatic dysfunction and NAFLD are tightly linked to metabolic syndrome, worsening both plaque psoriasis and hormonal acne through chronic low-grade cytokine secretion (TNF-alpha, IL-6)."

    else:  # no_disease
        crossover["cutaneous_stigmata"] = [
            {"sign": "Physiological Skin Barrier", "detail": "Optimal epidermal lipid synthesis, intact ceramide generation, and normal physiological capillary tone."}
        ]
        crossover["dermatology_rx_safety"] = {
            "isotretinoin": "Standard clinical candidate (routine baseline safety panel advised).",
            "methotrexate": "Standard clinical candidate for severe psoriasis / eczema.",
            "biologics": "Standard clinical safety profile."
        }
        crossover["pathophysiology_bridge"] = "Intact hepatic detoxification supports clear dermal extracellular matrix, optimal endogenous glutathione synthesis, and stable lipid transport to the stratum corneum."

    return crossover


def get_hepatic_cellular_diet(predicted_category):
    """Pathology-targeted hepatic nutrition and Phase I/II detoxification protocols."""
    diet = {
        "philosophy": "Hepatic Glutathione S-Transferase & Lipotropic Cellular Restoration",
        "rationale": "Supplies sulfur-donor amino acids, methyl donors, and potent botanical Nrf2 activators to accelerate phase II hepatic detoxification and downregulate hepatic stellate cell collagen synthesis.",
        "superfoods": [
            {
                "name": "Milk Thistle (Silymarin / Silybin)",
                "nutrient": "Flavonolignan Silymarin",
                "sources": "Standardized Milk Thistle extract, herbal infusions",
                "cellular_action": "Stabilizes hepatocyte plasma membranes, inhibits lipid peroxidation, and stimulates ribosomal RNA polymerase I to accelerate liver regeneration.",
                "icon": "🌿"
            },
            {
                "name": "Cruciferous Glucosinolates",
                "nutrient": "Sulforaphane & Diindolylmethane (DIM)",
                "sources": "Broccoli sprouts, Brussels sprouts, arugula, watercress",
                "cellular_action": "Potently upregulates Nrf2-dependent phase II enzymes (Glutathione S-transferase, Quinone reductase) to neutralize reactive electrophilic metabolites.",
                "icon": "🥦"
            },
            {
                "name": "Artichoke & Dandelion Root",
                "nutrient": "Cynarin & Taraxasterol",
                "sources": "Steamed globe artichoke, roasted dandelion root tea",
                "cellular_action": "Exerts choleretic activity, promoting bile flow and facilitating hepatic cholesterol elimination.",
                "icon": "🌱"
            },
            {
                "name": "Phosphatidylcholine & Betaine",
                "nutrient": "Choline & Trimethylglycine",
                "sources": "Country eggs (egg yolk lecithin), organic non-GMO soy, cooked beets",
                "cellular_action": "Crucial for very-low-density lipoprotein (VLDL) assembly, preventing hepatic steatosis (triglyceride trapping).",
                "icon": "🥚"
            }
        ],
        "supplements": [
            {"supplement": "N-Acetyl Cysteine (NAC)", "dosage": "600 – 1200 mg daily", "target": "Direct rate-limiting precursor for intracellular glutathione synthesis."},
            {"supplement": "TUDCA / Tauroursodeoxycholic Acid", "dosage": "250 – 500 mg daily", "target": "Hydrophilic bile acid that alleviates endoplasmic reticulum (ER) stress in cholestatic injury."},
            {"supplement": "Alpha Lipoic Acid (R-ALA)", "dosage": "300 mg daily with meals", "target": "Universal hydrophilic/lipophilic antioxidant recycling Vitamins C, E, and glutathione."}
        ],
        "foods_to_avoid": [
            {"category": "Alcohol & Ethanol", "reason": "Depletes hepatic NAD+, produces toxic acetaldehyde, and drives steatonecrosis."},
            {"category": "High-Fructose Corn Syrup & Refined Sugars", "reason": "Bypasses phosphofructokinase regulation, driving de novo hepatic lipogenesis and NAFLD."},
            {"category": "Trans-Fats & Partially Hydrogenated Oils", "reason": "Triggers toll-like receptor 4 (TLR4) inflammatory cascade in Kupffer cells."}
        ]
    }

    if predicted_category == "cirrhosis":
        diet["philosophy"] = "Hypoalbuminemia Reconstitution & Hepatic Encephalopathy Prevention"
        diet["supplements"].append({"supplement": "Branched-Chain Amino Acids (BCAA: Leucine, Isoleucine, Valine)", "dosage": "10 – 15 g daily", "target": "Maintains lean muscle mass without increasing ammonia load, reducing encephalopathy risk."})
    elif predicted_category == "hepatitis":
        diet["philosophy"] = "Acute Anti-Inflammatory Cytoprotective Protocol"
        diet["superfoods"].insert(0, {
            "name": "High-Curcumin Golden Milk with Piperine",
            "nutrient": "Curcuminoids",
            "sources": "Fresh ground organic turmeric root + black pepper in warm almond milk",
            "cellular_action": "Downregulates hepatic NF-kappaB and dampens inflammatory transaminitis.",
            "icon": "✨"
        })

    return diet


def predict_liver_disease(input_data, model_name=None):
    """
    Complete inference pipeline for liver disease classification.
    Accepts dictionary of biomarker inputs and returns:
    - prediction category and display label
    - probability distribution across all 5 classes
    - biomarker flags and De Ritis ratio
    - gut-liver-skin crossover analysis
    - hepatic cellular nutrition protocol
    """
    artifacts = get_trained_artifacts()
    models = artifacts["models"]
    scaler = artifacts["scaler"]
    le_category = artifacts["le_category"]
    classes = artifacts["classes"]

    if model_name is None or model_name not in models:
        model_name = artifacts.get("best_model_name", "Random Forest")

    model = models[model_name]

    FEATURE_ALIASES = {
        'alanine_aminotransferase': ['alt', 'sgpt'],
        'aspartate_aminotransferase': ['ast', 'sgot'],
        'bilirubin': ['bil', 'tbili'],
        'gamma_glutamyl_transferase': ['ggt'],
        'albumin': ['alb'],
        'alkaline_phosphatase': ['alp'],
        'cholinesterase': ['che'],
        'cholesterol': ['chol'],
        'creatinina': ['crea', 'creatinine'],
        'protein': ['prot', 'total_protein']
    }

    # Parse and format input features
    features_list = []
    for f in FEATURE_NAMES:
        val = input_data.get(f)
        if val is None and f in FEATURE_ALIASES:
            for alias in FEATURE_ALIASES[f]:
                if alias in input_data and input_data[alias] is not None:
                    val = input_data[alias]
                    break
        if f == 'sex':
            if isinstance(val, str):
                val = 0 if val.strip().lower() in ('m', 'male', '0') else 1
            else:
                val = int(val) if val is not None else 0
        else:
            try:
                val = float(val) if val is not None else float(BENCHMARK_PROFILES[0]['values'][f])
            except (ValueError, TypeError):
                val = float(BENCHMARK_PROFILES[0]['values'][f])
        features_list.append(val)

    X_in = pd.DataFrame([features_list], columns=FEATURE_NAMES)
    X_scaled = scaler.transform(X_in)

    # Prediction
    pred_idx = model.predict(X_scaled)[0]
    pred_category = le_category.inverse_transform([pred_idx])[0]

    # Probabilities
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_scaled)[0]
    else:
        # Fallback for models without native predict_proba
        probs = np.zeros(len(classes))
        probs[pred_idx] = 1.0

    prob_dict = {cls_name: float(round(probs[i] * 100, 2)) for i, cls_name in enumerate(le_category.classes_)}
    sorted_probs = dict(sorted(prob_dict.items(), key=lambda item: item[1], reverse=True))

    info = CATEGORY_INFO.get(pred_category, {
        "name": pred_category.replace("_", " ").title(),
        "badge": "Diagnosed",
        "severity": "Medium",
        "color": "#f59e0b",
        "description": "Hepatic evaluation complete.",
        "icon": "🔬"
    })

    # Biomarker Analysis
    values_dict = {f: features_list[i] for i, f in enumerate(FEATURE_NAMES)}
    biomarkers = compute_biomarker_analysis(values_dict)
    crossover = compute_hepato_dermal_crossover(pred_category, biomarkers)
    diet = get_hepatic_cellular_diet(pred_category)

    return {
        "success": True,
        "model_used": model_name,
        "predicted_category": pred_category,
        "prediction": pred_category,
        "display_name": info["name"],
        "predicted_name": info["name"],
        "badge": info["badge"],
        "severity": info["severity"],
        "color": info["color"],
        "description": info["description"],
        "icon": info["icon"],
        "confidence": float(round(sorted_probs.get(pred_category, 100.0), 2)),
        "probabilities": sorted_probs,
        "biomarkers": biomarkers,
        "de_ritis": biomarkers.get("de_ritis", {}),
        "abnormal_flags": biomarkers.get("flags", []),
        "hepato_dermal_crossover": crossover,
        "cutaneous_stigmata": crossover.get("cutaneous_stigmata", []),
        "hepatic_diet": diet,
        "cellular_diet": diet,
        "input_features": values_dict,
        "available_models": list(models.keys())
    }


if __name__ == "__main__":
    print("Testing HepatoAI 360° training and inference...")
    artifacts = train_liver_models(save_artifacts=True)
    test_result = predict_liver_disease(BENCHMARK_PROFILES[0]["values"])
    print(f"Test Inference for Healthy Profile: {test_result['display_name']} (Confidence: {test_result['confidence']}%)")
    test_cirr = predict_liver_disease(BENCHMARK_PROFILES[4]["values"])
    print(f"Test Inference for Cirrhosis Profile: {test_cirr['display_name']} (Confidence: {test_cirr['confidence']}%)")
