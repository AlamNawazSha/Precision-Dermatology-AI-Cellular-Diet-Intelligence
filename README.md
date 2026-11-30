# 🩺 MediAI 360° & PulseAI — Unified Multi-Modal Clinical Health & Diagnostic Intelligence Platform

**Comprehensive MCA Academic Project | Precision Medicine, Neural Vision, NLP Triage & Tele-Health Intelligence**

**MediAI 360° & PulseAI** is an advanced, unified multi-modal clinical decision-support and tele-health system built with **Python, Flask, TensorFlow/Keras (Transfer Learning), Scikit-Learn (TF-IDF & Logistic Regression / Random Forest), OpenCV, SQLite, and Chart.js**. It bridges multi-modal artificial intelligence across **Cutaneous Neural Vision, Hepatic Biomarker Profiling, Natural Language Symptom Triage, Cardiovascular Centers, Endocrine Diagnostics, Doctor Consultancy, and Geolocation Hospital Routing**.

---

## 🌟 Master System Architecture & Clinical Suites

```
                             ┌─────────────────────────────────────────────────────────────┐
                             │       MediAI 360° & PulseAI Master Web Platform (Flask)     │
                             └──────────────────────────────┬──────────────────────────────┘
                                                            │
         ┌───────────────────┬───────────────────┬──────────┴────────┬───────────────────┬───────────────────┐
         ▼                   ▼                   ▼                   ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│   DermAI 360°   │ │   HepatoAI 360° │ │   NLP Symptom   │ │  Cardiac Health │ │  Thyroid Suite  │ │ Doctor Consult  │
│ Cutaneous Vision│ │ Hepatic Disease │ │ Checker/Triage  │ │  & Emergency    │ │ & Lab Evaluator │ │ & Appointments  │
│  & Cellular Diet│ │  Biomarker ML   │ │ (Voice + Chips) │ │ (BP/ASCVD/Angina│ │(TSH/FT3/FT4 ATA)│ │ (SQLite Ledger) │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘ └────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │                   │                   │                   │                   │                   │
         └───────────────────┴───────────────────┴──────────┬────────┴───────────────────┴───────────────────┘
                                                            │
                                                            ▼
                                             ┌─────────────────────────────┐
                                             │ Central SQLite Database     │
                                             │ - Clinical Analyses Log     │
                                             │ - Confirmed Appointments    │
                                             │ - Epidemiological Analytics │
                                             └─────────────────────────────┘
```

---

## 🚀 Key Modules & Capabilities

### 1. 🔬 DermAI 360° — Precision Dermatology AI & Targeted Cellular Diet Intelligence
- **12 Comprehensive Skin Pathologies**:
  - Melanoma (`mel`), Melanocytic Nevus (`nv`), Basal Cell Carcinoma (`bcc`), Actinic Keratosis (`akiec`), Benign Keratosis (`bkl`), Dermatofibroma (`df`), Vascular Lesion (`vasc`), Acne Vulgaris (`acne`), Atopic Dermatitis/Eczema (`ecz`), Plaque Psoriasis (`psor`), Vitiligo (`vit`), and Rosacea (`ros`).
- **OpenCV Cutaneous ABCD & Heatmap Extraction**:
  - **A (Asymmetry)**: Aspect ratio variation and moment deviation.
  - **B (Border Irregularity)**: Isoperimetric compactness ratio $P^2 / (4\pi A)$.
  - **C (Color Variegation)**: Multi-chromatic variance across RGB and HSV spaces.
  - **D (Diameter / Coverage)**: Lesion area percentage.
  - **Texture Roughness & Erythema Index**: Laplacian variance and vascular dilation tracking.
  - **Dual Visual Heatmaps**: Contour outline + Bounding box and JET Colormap inflammation heatmaps.
- **Condition-Specific Cellular Nutrition Protocols**:
  - Molecular targets (DNA Photoprotection, Hedgehog suppression, Th17 quenching, etc.) with structured 3-meal split (Breakfast, Lunch, Dinner + Hydration ritual) aligned with circadian nutrient timing.
- **6 Global Cultural Cuisines & Dual Tracks**:
  - Indian, Mediterranean, East Asian, Western, Middle Eastern, and Latin American with instant Vegetarian vs Non-Vegetarian toggling.
- **9-Language Localization (Native Kannada Support)**:
  - English, Kannada (ಕನ್ನಡ), Hindi (हिंदी), Tamil (தமிழ்), Telugu (తెలుగు), Bengali (বাংলা), Marathi (मराठी), Spanish (Español), and Arabic (العربية).
- **Interactive Clinical Utilities**:
  - 2.5× Lesion Magnifier Lens, ABCDE Melanoma Risk Calculator (0–10 score), Fitzpatrick Skin Phototype Advisor (Types I–VI), and printable consultation summary.

### 2. 🧪 HepatoAI 360° — Hepatic Serum Biomarker Diagnostic Suite
- **12 Enzymatic & Metabolic Serum Biomarkers**:
  - Evaluates Total Bilirubin, Direct Bilirubin, Alkaline Phosphatase, ALT (SGPT), AST (SGOT), Total Proteins, Albumin, and A/G Ratio.
- **Multi-Class Machine Learning Staging**:
  - Classifies patient status: *Healthy Liver Donor*, *Suspected Hepatic Dysfunction*, *Acute Viral/Toxic Hepatitis*, *Progressive Hepatic Fibrosis*, and *End-Stage Cirrhosis*.
- **Automated De Ritis Ratio (AST / ALT)**:
  - Calculates cellular necrosis vs ischemic injury indices with instant clinical interpretation.
- **Gut–Liver–Skin Axis Integration**:
  - Evaluates dermatological pharmacotherapy hepatotoxicity (e.g., Oral Isotretinoin and Methotrexate liver clearance checks).

### 3. 🩺 Intelligent NLP Clinical Symptom Checker & Triage Engine
- **Free-Form Natural Language Parsing**: Handles conversational symptom descriptions.
- **Web Speech API Voice Dictation**: Hands-free speech-to-text symptom recording via microphone.
- **Anatomical Quick-Add Symptom Chips**: Organized by body systems (*General*, *Cardiac & Chest*, *Thyroid & Endocrine*, *Skin & Dermatology*, *Liver & Abdomen*, *Head & ENT*).
- **TF-IDF + ML Logistic Regression Ensemble**: Trained with emergency heuristic overrides.
- **3-Tier Triage Priority Stratification**: Categorizes urgency into **Urgent Emergency (Red)**, **Moderate Clinical (Amber)**, or **Mild Home Care (Green)**.
- **Automated Specialist & Hospital Linking**: Instantly surfaces matching doctors and nearest emergency hospitals.

### 4. 🫀 Dedicated Cardiac Health & Emergency Center (`/cardiac`)
- **AHA/ACC 2017 Blood Pressure Staging**: Evaluates systolic and diastolic readings (Normal, Elevated, Stage 1, Stage 2, Hypertensive Crisis) with flashing alerts.
- **Chest Pain Triage Screener**: Differentiates acute coronary syndrome/angina vs gastroesophageal reflux (GERD) vs musculoskeletal strain.
- **10-Year ASCVD Risk Calculator**: Personalized 10-year atherosclerotic cardiovascular disease percentage.
- **Emergency Heart Attack Protocol**: Step-by-step guidance including 300mg soluble aspirin instructions and 1-click 108/112 emergency calling.

### 5. 🦋 Dedicated Thyroid Health Suite & Lab Interpreter (`/thyroid`)
- **Clinical Symptom Screener**: Scores and differentiates Hypothyroidism vs Hyperthyroidism.
- **TSH, Free T3 & Free T4 Blood Report Interpreter**: Evaluates against ATA/AACE guidelines to diagnose *Euthyroid*, *Primary Hypothyroidism*, *Subclinical Hypothyroidism*, *Primary Hyperthyroidism*, or *Subclinical Hyperthyroidism*.
- **Targeted Nutrition & Endocrinologist Booking**: Evidence-based selenium, iodine, and goitrogen moderation guidance.

### 6. 👨‍⚕️ Doctor Consultancy & Appointment Booking (`/consultancy`, `/appointments`)
- **Multi-Disciplinary Specialists**: Verified doctors across Cardiology, Dermatology, Hepatology, Endocrinology, Pulmonology, Gastroenterology, and General Medicine.
- **Appointment Booking Engine**: Generates unique reference codes (`PA-XXXXX`), status tracking, and cancellation controls backed by SQLite (`healthcare.db`).

### 7. 🏥 Geolocation-Enabled Nearby Hospital Locator (`/hospitals`)
- **GPS Proximity Sorting**: Uses HTML5 Geolocation and the mathematical **Haversine Formula** to rank nearest emergency medical centers.
- **Directory Highlights**: 24/7 direct-dial emergency helplines (`tel:`), dedicated ambulance lines, ICU bed capacities, and **1-Click Google Maps driving navigation**.

### 8. 📊 Clinical Analytics & Epidemiological Dashboard (`/dashboard`)
- **Real-Time KPIs**: Total Consultations, Urgent Triages, Average Model Confidence, Top Conditions, and Doctor Bookings.
- **Interactive Chart.js Visualizations**: Condition distribution, triage urgency breakdown, and symptom frequency ranking.
- **Registry & Data Export**: Filterable consultation history with 1-click CSV download (`/api/export-csv`).

### 9. 🏃 Health Vitals & Hydration Screener (`/vitals`)
- **BMI & BMR Calculator**: Metric and imperial evaluation, ideal weight range, and metabolic advice.
- **Circadian Hydration Calculator**: Daily fluid volume customized by body weight, physical activity, and ambient climate.

### 10. 🚨 Emergency Helplines & Interactive First-Aid Guide (`/emergency`)
- Immediate 1-click access to Ambulance (108), Emergency (112), Women Helpline (1091), and Poison Control.
- Interactive step-by-step protocols for Cardiac Arrest, Severe Bleeding, Burns, Anaphylaxis, and Stroke (FAST).

---

## 🌐 Complete Web Endpoints Reference

| Route | Method | Description |
|:---|:---:|:---|
| `/` or `/station` | `GET` | Master Clinical Command Center (MediAI 360° Studio) |
| `/symptoms` | `GET` | NLP Symptom Checker & Voice Triage Consultation |
| `/analyze` | `POST` | Triage submission form; stores to DB and renders `result.html` |
| `/api/analyze` | `POST` | JSON API endpoint for clinical symptom triage |
| `/dermatology` | `GET`, `POST` | Dedicated Dermatology Clinic with OpenCV ABCD, Heatmaps & Deep Learning |
| `/liver` | `GET` | HepatoAI 360° Liver Suite launcher |
| `/api/liver/predict` | `POST` | Hepatic biomarker machine learning classification |
| `/api/liver/samples` | `GET` | 1-Click benchmark clinical patient profiles |
| `/api/liver/models` | `GET` | Multi-model benchmark metrics (Random Forest, Logistic Reg, etc.) |
| `/api/liver/specs` | `GET` | Biomarker units, normal reference ranges, and clinical info |
| `/cardiac` | `GET`, `POST` | Cardiac Center (BP staging, Angina triage, ASCVD risk) |
| `/thyroid` | `GET`, `POST` | Thyroid Suite (Screener and TSH/FT3/FT4 lab interpreter) |
| `/vitals` | `GET`, `POST` | BMI, BMR & Circadian Hydration intake calculators |
| `/consultancy` | `GET` | Doctor directory with specialty filter & search |
| `/appointments` | `GET` | Appointments ledger with booking status and cancellation |
| `/api/book-appointment` | `POST` | Confirm appointment and generate reference code |
| `/api/delete-appointment/<id>` | `POST` | Cancel existing appointment |
| `/hospitals` | `GET` | Nearby hospital locator with GPS Haversine proximity |
| `/api/nearby-hospitals` | `GET` | JSON endpoint for ranked nearby hospitals |
| `/vision` | `GET`, `POST` | Medical computer vision image sharpness & quality grader |
| `/dashboard` | `GET` | Clinical analytics dashboard with Chart.js charts |
| `/emergency` | `GET` | Emergency helplines directory and first-aid guide |
| `/report/<id>` | `GET` | Printable clinical patient summary HTML report |
| `/api/export-csv` | `GET` | Download complete consultation history as CSV |
| `/api/predict` | `POST` | DermAI 360° 12-class skin prediction with cellular diet & OpenCV heatmaps |
| `/api/samples` | `GET` | 12 Prevalent benchmark dermoscopy specimen images |
| `/api/diet/<cond>/cultural` | `GET` | 3-Meal split for specified country, preference, and language |
| `/api/health` | `GET` | Comprehensive system health status across all AI engines |

---

## 🛠️ Installation & Quickstart

### Prerequisites
- Python 3.10+ (Tested on Python 3.12 and 3.13)
- Modern Web Browser (Chrome, Edge, Firefox, or Safari)

### Setup & Run
```bash
# 1. Clone or navigate to the project directory
cd Precision-Dermatology-AI-Cellular-Diet-Intelligence

# 2. Install required dependencies
pip install -r requirements.txt

# 3. Start the Unified Server
python app.py
```

The application will start immediately at:
👉 **`http://127.0.0.1:5000`**

- **Master Command Center**: `http://127.0.0.1:5000/`
- **NLP Symptom Triage**: `http://127.0.0.1:5000/symptoms`
- **DermAI 360° Clinic**: `http://127.0.0.1:5000/dermatology`
- **HepatoAI 360° Liver**: `http://127.0.0.1:5000/liver`
- **Cardiac Health Center**: `http://127.0.0.1:5000/cardiac`
- **Thyroid Health Suite**: `http://127.0.0.1:5000/thyroid`
- **Doctor Consultancy**: `http://127.0.0.1:5000/consultancy`
- **Nearby Hospitals**: `http://127.0.0.1:5000/hospitals`
- **Analytics Dashboard**: `http://127.0.0.1:5000/dashboard`

---

## 📄 License & Academic Disclaimer
Developed for MCA Academic Project demonstrations. MediAI 360° & PulseAI are clinical decision-support and educational triage prototypes; they do not replace evaluation by a licensed physician. In case of acute or life-threatening symptoms, dial **108 / 112 / 911** immediately.
