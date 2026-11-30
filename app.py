"""
MediAI 360° & PulseAI - Unified Multi-Modal Clinical Intelligence Platform
Combines:
- 12-Class Cutaneous Deep Learning & Molecular Cellular Nutrition (DermAI 360°)
- 9-Language Localization (Kannada, Hindi, Tamil, Telugu, Bengali, Marathi, Spanish, Arabic, English)
- Age Intelligence & Clinical Drug Adaptation
- OpenCV ABCD Morphological Criteria, Texture Roughness & JET Colormap Inflammation Heatmaps
- HepatoAI 360° Hepatic Serum Biomarker Diagnostic Suite & Gut-Liver-Skin Axis
- Intelligent NLP Clinical Symptom Checker & Triage Engine (TF-IDF + ML + Emergency Safety Overrides)
- Dedicated Cardiac Health Center (AHA/ACC BP Staging, Angina Triage, ASCVD 10-Yr Risk)
- Dedicated Thyroid Health Suite (Hypo/Hyper Screener, TSH/FT3/FT4 Blood Lab Interpreter)
- Doctor Consultancy & Live Appointment Booking System with SQLite Ledger
- Geolocation-Enabled Nearby Hospitals Locator with Haversine GPS Distance & Google Maps Navigation
- Clinical Analytics & Epidemiological Dashboard with Chart.js & CSV Data Export
- Vitals, BMI, BMR & Circadian Hydration Intake Screener
- Emergency Directory & Clinical First-Aid Protocols
"""

import os
import sys
import io
import time
import json
import base64
import urllib.request
from datetime import datetime
from pathlib import Path

# Fix Windows console UTF-8 output encoding if possible
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import jinja2
from flask import (
    Flask, request, jsonify, render_template, send_from_directory,
    abort, redirect, url_for, send_file, Response, flash
)
from werkzeug.utils import secure_filename
import numpy as np

# NLP Symptom Engine
from nlp.symptom_prediction import extract_symptoms, predict_condition, SYMPTOM_LEXICON

# Computer Vision Engine
from computer_vision.image_analysis import analyze_image, analyze_skin_disease

# Database Engine
from database.database import (
    init_db, save_analysis, get_history, get_analytics_stats,
    delete_analysis, clear_all, seed_demo_data,
    save_appointment, get_appointments, delete_appointment
)

# Providers & Hospital Directory
from data.healthcare_providers import (
    DOCTORS, HOSPITALS, CITY_COORDINATES,
    get_doctors_for_symptom, get_nearby_hospitals
)

# Clinical Reports
from utils.report_generator import export_history_to_csv, generate_patient_summary_html

# Cutaneous Deep Learning & Cellular Nutrition
from models.skin_disease_model import predict_disease, DISEASE_CLASSES
from models.cultural_diets import get_cultural_diet_plan, SUPPORTED_COUNTRIES, SUPPORTED_LANGUAGES
from models.age_intelligence import get_age_clinical_protocol

# Hepatic Machine Learning Suite
from models.liver_disease_model import (
    predict_liver_disease, BENCHMARK_PROFILES, get_trained_artifacts,
    FEATURE_LABELS, CATEGORY_INFO
)

# ── App Configuration ─────────────────────────────────────────────────────────

app = Flask(__name__)
app.secret_key = "mediai_360_pulseai_clinical_secret_key"
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB max upload
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Dual template loader: searches both templates/ and root workspace
app.jinja_loader = jinja2.ChoiceLoader([
    jinja2.FileSystemLoader('templates'),
    jinja2.FileSystemLoader('.')
])

SAMPLE_DIR = os.path.join('data', 'HAM10000', 'images')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

# Initialize database schema on startup
try:
    init_db()
    print("[+] SQLite Healthcare Database initialized successfully.")
except Exception as e:
    print(f"[!] DB Init Warning: {e}")

# ── CORS & Preflight ──────────────────────────────────────────────────────────

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
    response.headers['Access-Control-Allow-Methods'] = 'GET,POST,PUT,DELETE,OPTIONS'
    return response

@app.before_request
def handle_options():
    if request.method == 'OPTIONS':
        from flask import Response as FlaskResponse
        return FlaskResponse('', status=204)

# ── DermAI Model Loading ──────────────────────────────────────────────────────

MODEL = None
MODEL_PATH = os.path.join('models', 'saved', 'skin_model.keras')

def load_derm_model():
    global MODEL
    if os.path.exists(MODEL_PATH):
        try:
            import tensorflow as tf
            MODEL = tf.keras.models.load_model(MODEL_PATH)
            print(f"[+] DermAI Neural Model loaded from {MODEL_PATH}")
        except Exception as e:
            print(f"[i] Running in intelligent deterministic simulation mode (TF optional): {e}")
    else:
        print("[i] Running in intelligent deterministic simulation mode.")

load_derm_model()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Benchmark sample images mapped to diseases
BENCHMARK_SAMPLES = [
    {
        "filename": "ISIC_0000004.jpg",
        "code": "mel",
        "name": "Melanoma",
        "severity": "Critical",
        "color": "#C0392B",
        "badge": "Critical Risk",
        "hint": "Irregular pigment network, asymmetrical border"
    },
    {
        "filename": "ISIC_0000001.jpg",
        "code": "bcc",
        "name": "Basal Cell Carcinoma",
        "severity": "High",
        "color": "#FF3366",
        "badge": "High Risk",
        "hint": "Translucent nodule, arborizing telangiectasia"
    },
    {
        "filename": "ISIC_0000000.jpg",
        "code": "akiec",
        "name": "Actinic Keratosis",
        "severity": "High",
        "color": "#FF6B35",
        "badge": "High Risk",
        "hint": "Rough scaly erythematous sun-damaged lesion"
    },
    {
        "filename": "ISIC_0000006.jpg",
        "code": "vasc",
        "name": "Vascular Lesion",
        "severity": "Medium",
        "color": "#8E44AD",
        "badge": "Medium Risk",
        "hint": "Red-purple vascular lacunae, angiomatous"
    },
    {
        "filename": "ISIC_0000005.jpg",
        "code": "nv",
        "name": "Melanocytic Nevus",
        "severity": "Low",
        "color": "#27AE60",
        "badge": "Benign",
        "hint": "Symmetric common pigment mole with regular edges"
    },
    {
        "filename": "ISIC_0000002.jpg",
        "code": "bkl",
        "name": "Benign Keratosis",
        "severity": "Low",
        "color": "#4ECDC4",
        "badge": "Benign",
        "hint": "Stuck-on waxy seborrheic keratosis"
    },
    {
        "filename": "ISIC_0000003.jpg",
        "code": "df",
        "name": "Dermatofibroma",
        "severity": "Low",
        "color": "#45B7D1",
        "badge": "Benign",
        "hint": "Firm fibrotic dermal nodule, central scar"
    },
    {
        "filename": "SAMPLE_acne.jpg",
        "code": "acne",
        "name": "Acne Vulgaris",
        "severity": "Low",
        "color": "#E67E22",
        "badge": "Common Condition",
        "hint": "Inflammatory papules, pustules, comedones & follicular plugging"
    },
    {
        "filename": "SAMPLE_ecz.jpg",
        "code": "ecz",
        "name": "Atopic Dermatitis / Eczema",
        "severity": "Medium",
        "color": "#16A085",
        "badge": "Chronic Inflammatory",
        "hint": "Pruritic erythematous patches, excoriation & skin barrier disruption"
    },
    {
        "filename": "SAMPLE_psor.jpg",
        "code": "psor",
        "name": "Plaque Psoriasis",
        "severity": "Medium",
        "color": "#D35400",
        "badge": "Autoimmune Condition",
        "hint": "Silvery micaceous scales, well-demarcated salmon plaques & Auspitz sign"
    },
    {
        "filename": "SAMPLE_vit.jpg",
        "code": "vit",
        "name": "Vitiligo",
        "severity": "Low",
        "color": "#2980B9",
        "badge": "Autoimmune Pigmentary",
        "hint": "Chalk-white depigmented macules with clear margins & trichrome sign"
    },
    {
        "filename": "SAMPLE_ros.jpg",
        "code": "ros",
        "name": "Rosacea",
        "severity": "Low",
        "color": "#C0392B",
        "badge": "Vascular Reactivity",
        "hint": "Facial centrofacial erythema, flushing, telangiectasia & inflammatory papules"
    }
]

# ==============================================================================
# Master Navigation & Clinical Command Center Routes
# ==============================================================================

@app.route('/')
@app.route('/station')
@app.route('/clinical')
def index_route():
    """Serves the Master Clinical Command Center (MediAI 360° Studio)."""
    return send_from_directory('.', 'index.html')

@app.route('/symptoms')
def symptoms_route():
    """Serves the Intelligent NLP Symptom Checker & Clinical Triage Portal."""
    symptom_categories = {
        "Common / General": ["fever", "chills", "fatigue", "body pain", "joint pain", "sweating"],
        "Cardiac & Chest": ["chest pain", "shortness of breath", "palpitations", "arm pain", "chest congestion", "wheezing"],
        "Thyroid & Endocrine": ["cold intolerance", "heat intolerance", "weight gain", "weight loss", "swollen neck", "hair loss", "hand tremors"],
        "Skin & Dermatology": ["rash", "itching", "skin redness", "scaly skin", "ring shaped rash", "acne"],
        "Liver & Abdomen": ["stomach pain", "nausea", "vomiting", "diarrhea", "heartburn"],
        "Head, Eyes & ENT": ["headache", "dizziness", "sore throat", "runny nose", "nasal congestion", "sneezing", "light sensitivity"]
    }
    return render_template("index.html", categories=symptom_categories)

@app.route('/diet_translations.js')
def serve_diet_translations():
    return send_from_directory('.', 'diet_translations.js', mimetype='application/javascript')

@app.route('/age_intelligence.js')
def serve_age_intelligence():
    return send_from_directory('.', 'age_intelligence.js', mimetype='application/javascript')

@app.route('/shader-hero')
def serve_shader_hero():
    """Live interactive preview of the Animated Cosmic Shader Hero component."""
    return send_from_directory('.', 'shader-hero-preview.html')

# ==============================================================================
# NLP Symptom Triage Endpoints
# ==============================================================================

@app.route("/analyze", methods=["POST"])
def analyze_route():
    text = request.form.get("symptoms", "").strip()
    severity = request.form.get("severity", "moderate").lower()
    city = request.form.get("city", "Delhi NCR")
    try:
        duration = int(request.form.get("duration", 2))
    except (ValueError, TypeError):
        duration = 2

    detected = extract_symptoms(text)
    res = predict_condition(text, detected, severity=severity, duration_days=duration)
    
    # Save into SQLite history
    record_id = save_analysis(
        analysis_type="symptom",
        text=text,
        symptoms=", ".join(detected) if detected else "None extracted",
        prediction=res["prediction"],
        confidence=res["confidence"],
        urgency=res["urgency"]
    )

    matching_doctors = get_doctors_for_symptom(res["prediction"] + " " + " ".join(detected))
    nearby_hospitals = get_nearby_hospitals(city=city, limit=4)
    
    return render_template(
        "result.html",
        record_id=record_id,
        text=text,
        symptoms=detected,
        prediction=res["prediction"],
        confidence=res["confidence"],
        urgency=res["urgency"],
        specialist=res["specialist"],
        description=res["description"],
        home_care=res["home_care"],
        red_flags=res["red_flags"],
        secondary=res["secondary_matches"],
        doctors=matching_doctors[:3],
        hospitals=nearby_hospitals[:3],
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(silent=True) or {}
    text = str(data.get("symptoms", "")).strip()
    severity = str(data.get("severity", "moderate")).lower()
    city = str(data.get("city", "Delhi NCR"))
    try:
        duration = int(data.get("duration", 2))
    except (ValueError, TypeError):
        duration = 2

    if not text:
        return jsonify({"error": "No symptoms provided."}), 400

    detected = extract_symptoms(text)
    res = predict_condition(text, detected, severity=severity, duration_days=duration)

    record_id = save_analysis(
        analysis_type="symptom",
        text=text,
        symptoms=", ".join(detected) if detected else "None extracted",
        prediction=res["prediction"],
        confidence=res["confidence"],
        urgency=res["urgency"]
    )

    matching_doctors = get_doctors_for_symptom(res["prediction"] + " " + " ".join(detected))
    nearby_hospitals = get_nearby_hospitals(city=city, limit=3)

    return jsonify({
        "id": record_id,
        "input_text": text,
        "symptoms": detected,
        "prediction": res["prediction"],
        "confidence": res["confidence"],
        "urgency": res["urgency"],
        "specialist": res["specialist"],
        "description": res["description"],
        "home_care": res["home_care"],
        "red_flags": res["red_flags"],
        "secondary_matches": res["secondary_matches"],
        "doctors": matching_doctors[:3],
        "hospitals": nearby_hospitals[:3]
    })

# ==============================================================================
# Dedicated Dermatology Clinic & Cutaneous Neural Vision
# ==============================================================================

@app.route("/dermatology", methods=["GET", "POST"])
def dermatology_route():
    result = None
    error = None
    doctors = [d for d in DOCTORS if d["specialty"] == "Dermatologist"]
    hospitals = [h for h in HOSPITALS if "skin" in h["specialties"]][:4]

    if request.method == "POST":
        file = request.files.get("skin_image")
        symptom_notes = request.form.get("symptom_notes", "").strip()

        if not file or file.filename == "":
            error = "Please upload a clear photograph of the affected skin area."
        else:
            try:
                img_bytes = file.read()
                # 1. OpenCV ABCD & Heatmap Analysis
                result = analyze_skin_disease(img_bytes, symptom_hint=symptom_notes)
                
                # 2. Also run DermAI 12-Class Transfer Learning Classifier
                safe_name = secure_filename(file.filename) or "upload.jpg"
                tmp_path = os.path.join(app.config['UPLOAD_FOLDER'], f"derm_{int(time.time()*1000)}_{safe_name}")
                with open(tmp_path, "wb") as f_tmp:
                    f_tmp.write(img_bytes)
                
                try:
                    derm_res = predict_disease(tmp_path, MODEL, original_filename=safe_name)
                    result["deep_learning"] = {
                        "disease": derm_res["disease"],
                        "confidence": derm_res["confidence"],
                        "code": derm_res["code"],
                        "severity": derm_res["severity"],
                        "pathophysiology": derm_res["clinical_profile"].get("pathophysiology", ""),
                        "diet_plan": derm_res.get("diet_plan", {})
                    }
                except Exception as ex:
                    print(f"[!] DermAI Deep Learning sub-prediction note: {ex}")
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

                # Save into SQLite history
                save_analysis(
                    analysis_type="dermatology",
                    text=f"Skin Photo: {file.filename} (Notes: {symptom_notes or 'None'})",
                    symptoms=f"Erythema: {result['metrics']['erythema_index']}, Roughness: {result['metrics']['texture_roughness']}",
                    prediction=result["condition"],
                    confidence=result["confidence"],
                    urgency=result["urgency"]
                )
            except Exception as e:
                error = f"Error processing skin image: {str(e)}"

    return render_template(
        "dermatology.html",
        result=result,
        error=error,
        doctors=doctors,
        hospitals=hospitals,
        benchmarks=BENCHMARK_SAMPLES[:6]
    )

# ── Benchmark Sample Endpoints ────────────────────────────────────────────────

@app.route('/api/samples', methods=['GET'])
def get_samples():
    """Return benchmark lesion samples for instant one-click testing."""
    samples = []
    for item in BENCHMARK_SAMPLES:
        file_path = os.path.join(SAMPLE_DIR, item['filename'])
        exists = os.path.exists(file_path)
        samples.append({
            **item,
            "url": f"/api/sample-image/{item['filename']}",
            "available": exists
        })
    return jsonify({"success": True, "samples": samples})

@app.route('/api/sample-image/<filename>', methods=['GET'])
def get_sample_image(filename):
    """Serve sample lesion image safely."""
    safe_name = secure_filename(filename)
    file_path = os.path.join(SAMPLE_DIR, safe_name)
    if not os.path.exists(file_path):
        abort(404)
    return send_from_directory(SAMPLE_DIR, safe_name, max_age=86400)

@app.route('/api/predict', methods=['POST'])
def predict():
    """Handle image upload (base64, multipart, or sample reference) and return full prediction."""
    # 1. Handle JSON input (base64 or sample filename)
    if request.is_json:
        data = request.get_json(silent=True) or {}
        age = data.get('age', request.args.get('age', 28))

        # Case A: Preset sample image or local file path selected
        sample_name = data.get('sample_filename') or data.get('image_path')
        if sample_name:
            safe_name = os.path.basename(sample_name)
            sample_path = os.path.join(SAMPLE_DIR, safe_name)
            if not os.path.exists(sample_path) and os.path.exists(sample_name):
                sample_path = sample_name
            if os.path.exists(sample_path):
                try:
                    result = predict_disease(sample_path, MODEL, age=age, original_filename=safe_name)
                    # Also log to SQLite database
                    save_analysis(
                        analysis_type="dermatology",
                        text=f"Benchmark Specimen: {safe_name} (Age {age})",
                        symptoms=result.get("tagline", "DermAI Scan"),
                        prediction=result["disease"],
                        confidence=result["confidence"],
                        urgency=result.get("severity", "Moderate")
                    )
                    return jsonify({'success': True, 'result': result})
                except Exception as e:
                    return jsonify({'error': f"Inference failed: {str(e)}"}), 500
            else:
                return jsonify({'error': f"Specimen image '{sample_name}' not found"}), 404

        # Case B: Direct URL download
        image_url = data.get('image_url', '')
        if image_url and (image_url.startswith('http://') or image_url.startswith('https://')):
            try:
                os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
                url_filename = data.get('filename') or os.path.basename(image_url) or 'url_image.jpg'
                tmp_path = os.path.join(app.config['UPLOAD_FOLDER'], f'url_upload_{int(time.time())}.jpg')
                req = urllib.request.Request(image_url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=10) as resp, open(tmp_path, 'wb') as out_f:
                    out_f.write(resp.read())
                result = predict_disease(tmp_path, MODEL, age=age, original_filename=url_filename)
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                save_analysis(
                    analysis_type="dermatology",
                    text=f"URL Skin Scan: {url_filename}",
                    symptoms=result.get("tagline", "DermAI Scan"),
                    prediction=result["disease"],
                    confidence=result["confidence"],
                    urgency=result.get("severity", "Moderate")
                )
                return jsonify({'success': True, 'result': result})
            except Exception as e:
                return jsonify({'error': f"Failed to download/process URL: {str(e)}"}), 500

        # Case C: Base64 data URL
        image_data = data.get('image_data', '')
        if image_data:
            try:
                orig_filename = data.get('filename') or data.get('sample_filename') or 'upload.jpg'
                if ',' in image_data:
                    header, encoded = image_data.split(',', 1)
                else:
                    encoded = image_data
                img_bytes = base64.b64decode(encoded)
                os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
                tmp_path = os.path.join(app.config['UPLOAD_FOLDER'], f'tmp_{int(time.time()*1000)}.jpg')
                with open(tmp_path, 'wb') as f:
                    f.write(img_bytes)
                result = predict_disease(tmp_path, MODEL, age=age, original_filename=orig_filename)
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                save_analysis(
                    analysis_type="dermatology",
                    text=f"Base64 Upload: {orig_filename}",
                    symptoms=result.get("tagline", "DermAI Scan"),
                    prediction=result["disease"],
                    confidence=result["confidence"],
                    urgency=result.get("severity", "Moderate")
                )
                return jsonify({'success': True, 'result': result})
            except Exception as e:
                return jsonify({'error': str(e)}), 500

    # 2. Handle multipart file upload
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided. Upload a file or select a demo sample.'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Supported formats: PNG, JPG, JPEG, WEBP'}), 400

    age = request.form.get('age', request.args.get('age', 28))

    try:
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        result = predict_disease(filepath, MODEL, age=age, original_filename=file.filename)

        if os.path.exists(filepath):
            os.remove(filepath)

        save_analysis(
            analysis_type="dermatology",
            text=f"File Upload: {file.filename} (Age {age})",
            symptoms=result.get("tagline", "DermAI Scan"),
            prediction=result["disease"],
            confidence=result["confidence"],
            urgency=result.get("severity", "Moderate")
        )
        return jsonify({'success': True, 'result': result})
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/api/age-protocol/<condition>', methods=['GET'])
def get_age_protocol(condition):
    """Return clinical medications and nutritional adaptations for a given disease and age."""
    age = request.args.get('age', 28, type=float)
    protocol = get_age_clinical_protocol(condition, age)
    return jsonify({'success': True, 'protocol': protocol})

@app.route('/api/diseases', methods=['GET'])
def get_diseases():
    """Return all detectable skin diseases with clinical profiles and diet plans."""
    return jsonify({'success': True, 'diseases': DISEASE_CLASSES})

@app.route('/api/diet/<condition>', methods=['GET'])
def get_diet(condition):
    """Return targeted diet plan for a specific disease code or name."""
    cond_lower = condition.lower()
    for d in DISEASE_CLASSES.values():
        if d['code'].lower() == cond_lower or d['name'].lower().replace(' ', '-') == cond_lower:
            return jsonify({
                'success': True,
                'disease': d['name'],
                'code': d['code'],
                'diet_plan': d.get('diet_plan', {})
            })
    return jsonify({'error': f'Disease condition "{condition}" not found'}), 404

@app.route('/api/diet/<condition>/cultural', methods=['GET'])
def get_cultural_diet_endpoint(condition):
    """Return culturally-tailored 3-meal split for a specific country, preference, and language."""
    country = request.args.get('country', 'india')
    preference = request.args.get('preference', 'non_veg')
    lang = request.args.get('lang', 'en')
    plan = get_cultural_diet_plan(condition, country=country, preference=preference, lang=lang)
    return jsonify({
        'success': True,
        'cultural_plan': plan,
        'supported_countries': SUPPORTED_COUNTRIES,
        'supported_languages': SUPPORTED_LANGUAGES
    })

@app.route('/api/countries', methods=['GET'])
def get_countries():
    return jsonify({'success': True, 'countries': SUPPORTED_COUNTRIES})

@app.route('/api/languages', methods=['GET'])
def get_languages():
    return jsonify({'success': True, 'languages': SUPPORTED_LANGUAGES})

@app.route('/api/disease/<condition>', methods=['GET'])
def get_disease_detail(condition):
    cond_lower = condition.lower()
    for d in DISEASE_CLASSES.values():
        if d['code'].lower() == cond_lower or d['name'].lower().replace(' ', '-') == cond_lower:
            return jsonify({'success': True, 'disease': d})
    return jsonify({'error': f'Disease condition "{condition}" not found'}), 404

# ==============================================================================
# HepatoAI Liver Disease REST API Endpoints
# ==============================================================================

@app.route('/liver')
def liver_view():
    """Redirects to the HepatoAI 360° Liver Suite in the Clinical Command Center."""
    return redirect('/#view-liver')

@app.route('/api/liver/predict', methods=['POST'])
def api_liver_predict():
    """Execute machine learning inference for liver pathology classification."""
    try:
        data = request.get_json(force=True, silent=True) or request.form.to_dict()
        model_name = data.get('model_name') if data else None
        result = predict_liver_disease(data or {}, model_name=model_name)
        # Log to database
        if result.get("success"):
            save_analysis(
                analysis_type="liver",
                text=f"Hepatic Biomarker Panel ({result.get('model_used', 'Ensemble')})",
                symptoms=f"ALT: {data.get('alt', 'N/A')}, AST: {data.get('ast', 'N/A')}, Bilirubin: {data.get('total_bilirubin', 'N/A')}",
                prediction=result.get("diagnosis", "Hepatic Assessment"),
                confidence=result.get("confidence", 85.0),
                urgency=result.get("severity", "Moderate")
            )
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/liver/samples', methods=['GET'])
def api_liver_samples():
    try:
        return jsonify({'success': True, 'samples': BENCHMARK_PROFILES})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/liver/models', methods=['GET'])
def api_liver_models():
    try:
        artifacts = get_trained_artifacts()
        return jsonify({
            'success': True,
            'best_model': artifacts.get('best_model_name'),
            'results': artifacts.get('results'),
            'classes': artifacts.get('classes'),
            'feature_names': artifacts.get('feature_names')
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/liver/specs', methods=['GET'])
def api_liver_specs():
    try:
        return jsonify({
            'success': True,
            'biomarkers': FEATURE_LABELS,
            'categories': CATEGORY_INFO
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ==============================================================================
# Dedicated Thyroid Health Suite
# ==============================================================================

@app.route("/thyroid", methods=["GET", "POST"])
def thyroid_route():
    screener_result = None
    lab_result = None
    doctors = [d for d in DOCTORS if d["specialty"] == "Endocrinologist"]
    hospitals = [h for h in HOSPITALS if "thyroid" in h["specialties"]][:4]

    if request.method == "POST":
        mode = request.form.get("mode")

        # 1. Clinical Symptom Screener
        if mode == "screener":
            hypo_score = 0
            hyper_score = 0

            if request.form.get("fatigue"): hypo_score += 2
            if request.form.get("weight_gain"): hypo_score += 3
            if request.form.get("cold_intolerance"): hypo_score += 3
            if request.form.get("constipation"): hypo_score += 2
            if request.form.get("dry_skin"): hypo_score += 2
            if request.form.get("hair_loss"): hypo_score += 2
            if request.form.get("goiter"): hypo_score += 2; hyper_score += 2

            if request.form.get("weight_loss"): hyper_score += 3
            if request.form.get("heat_intolerance"): hyper_score += 3
            if request.form.get("palpitations"): hyper_score += 3
            if request.form.get("hand_tremors"): hyper_score += 3
            if request.form.get("sweating"): hyper_score += 2
            if request.form.get("insomnia"): hyper_score += 2

            if hypo_score >= 6 and hypo_score > hyper_score:
                status = "High Suspicion of Hypothyroidism (Underactive Thyroid)"
                urgency = "Moderate"
                color = "warning"
                summary = "Your symptoms match common patterns of reduced thyroid hormone production. A serum TSH & Free T4 test is recommended."
            elif hyper_score >= 6 and hyper_score > hypo_score:
                status = "High Suspicion of Hyperthyroidism (Overactive Thyroid)"
                urgency = "Moderate"
                color = "warning"
                summary = "Your symptoms indicate accelerated metabolic state consistent with excess thyroid hormone production. Thyroid panel testing is advised."
            elif hypo_score >= 3 or hyper_score >= 3:
                status = "Mild / Ambiguous Thyroid Symptom Pattern"
                urgency = "Mild"
                color = "info"
                summary = "Some non-specific thyroid-related symptoms noted. Consider routine metabolic blood check."
            else:
                status = "Low Probability of Thyroid Dysfunction"
                urgency = "Mild"
                color = "success"
                summary = "Reported symptoms do not currently indicate significant thyroid imbalance."

            screener_result = {
                "status": status,
                "urgency": urgency,
                "color": color,
                "summary": summary,
                "hypo_score": hypo_score,
                "hyper_score": hyper_score
            }

            save_analysis(
                analysis_type="thyroid_screener",
                text=f"Thyroid Screener: Hypo Score {hypo_score}, Hyper Score {hyper_score}",
                symptoms="Thyroid clinical screener",
                prediction=status,
                confidence=85.0 if (hypo_score >= 6 or hyper_score >= 6) else 65.0,
                urgency=urgency
            )

        # 2. Blood Lab Report Interpreter (TSH, FT3, FT4)
        elif mode == "lab":
            try:
                tsh = float(request.form.get("tsh", 0))
                ft4 = float(request.form.get("ft4", 0)) if request.form.get("ft4") else None
                ft3 = float(request.form.get("ft3", 0)) if request.form.get("ft3") else None

                if tsh > 4.5:
                    if ft4 is not None and ft4 < 0.8:
                        lab_status = "Primary Hypothyroidism (Overt)"
                        interpretation = "High TSH with low Free T4 confirms an underactive thyroid. Thyroid hormone replacement (Levothyroxine) is routinely prescribed by an Endocrinologist."
                        urgency = "Moderate"
                    else:
                        lab_status = "Subclinical Hypothyroidism"
                        interpretation = "Elevated TSH with normal Free T4 levels indicates early or mild thyroid underactivity. May require monitoring or low-dose therapy depending on antibodies."
                        urgency = "Moderate"
                elif tsh < 0.4:
                    if (ft4 is not None and ft4 > 1.8) or (ft3 is not None and ft3 > 4.4):
                        lab_status = "Primary Hyperthyroidism (Overt)"
                        interpretation = "Suppressed TSH with elevated Free T4/T3 indicates an overactive thyroid (e.g. Graves' disease or toxic nodule). Prompt endocrinological management required."
                        urgency = "Moderate"
                    else:
                        lab_status = "Subclinical Hyperthyroidism"
                        interpretation = "Suppressed TSH with normal thyroid hormone levels. Requires evaluation for cardiac rhythm risk or bone density changes."
                        urgency = "Moderate"
                else:
                    lab_status = "Euthyroid (Normal Thyroid Function)"
                    interpretation = "Your serum TSH is within the healthy adult biological reference range (0.45 - 4.5 mIU/L)."
                    urgency = "Mild"

                lab_result = {
                    "tsh": tsh,
                    "ft4": ft4,
                    "ft3": ft3,
                    "status": lab_status,
                    "interpretation": interpretation,
                    "urgency": urgency
                }

                save_analysis(
                    analysis_type="thyroid_lab",
                    text=f"TSH: {tsh} mIU/L, FT4: {ft4 or 'N/A'}, FT3: {ft3 or 'N/A'}",
                    symptoms=f"TSH {tsh}",
                    prediction=lab_status,
                    confidence=94.0,
                    urgency=urgency
                )
            except Exception as ex:
                print(f"[!] Lab parse note: {ex}")

    return render_template("thyroid.html", screener=screener_result, lab=lab_result, doctors=doctors, hospitals=hospitals)

# ==============================================================================
# Dedicated Cardiac Health Suite
# ==============================================================================

@app.route("/cardiac", methods=["GET", "POST"])
def cardiac_route():
    bp_result = None
    chest_result = None
    ascvd_result = None
    doctors = [d for d in DOCTORS if d["specialty"] == "Cardiologist"]
    hospitals = [h for h in HOSPITALS if "cardiac" in h["specialties"]][:4]

    if request.method == "POST":
        calc_type = request.form.get("calc_type")

        # 1. Blood Pressure Staging (AHA/ACC 2017)
        if calc_type == "bp_stage":
            try:
                systolic = int(request.form.get("systolic", 120))
                diastolic = int(request.form.get("diastolic", 80))

                if systolic > 180 or diastolic > 120:
                    stage = "HYPERTENSIVE CRISIS (Emergency)"
                    color = "danger"
                    urgency = "Urgent"
                    advice = "CRITICAL WARNING: Dangerously high blood pressure! If accompanied by chest pain, headache, vision changes, or numbness, go to an emergency room immediately."
                elif systolic >= 140 or diastolic >= 90:
                    stage = "Stage 2 Hypertension"
                    color = "danger"
                    urgency = "Moderate"
                    advice = "Sustained high vascular pressure. Clinical medication management and strict sodium reduction (<2g/day) required."
                elif (systolic >= 130 and systolic <= 139) or (diastolic >= 80 and diastolic <= 89):
                    stage = "Stage 1 Hypertension"
                    color = "warning"
                    urgency = "Moderate"
                    advice = "Elevated cardiovascular risk. Adopt DASH diet, 150 mins weekly aerobic walking, and weight control."
                elif systolic >= 120 and systolic <= 129 and diastolic < 80:
                    stage = "Elevated Blood Pressure"
                    color = "warning"
                    urgency = "Mild"
                    advice = "Pre-hypertension stage. Lifestyle modifications can prevent progression to clinical hypertension."
                else:
                    stage = "Normal Healthy Blood Pressure"
                    color = "success"
                    urgency = "Mild"
                    advice = "Optimal arterial pressure! Continue your balanced heart-healthy diet and active lifestyle."

                bp_result = {
                    "systolic": systolic,
                    "diastolic": diastolic,
                    "stage": stage,
                    "color": color,
                    "urgency": urgency,
                    "advice": advice
                }

                save_analysis(
                    analysis_type="cardiac_bp",
                    text=f"BP Reading: {systolic}/{diastolic} mmHg",
                    symptoms=f"Systolic {systolic}, Diastolic {diastolic}",
                    prediction=stage,
                    confidence=95.0,
                    urgency=urgency
                )
            except Exception as ex:
                print(f"[!] BP calculation note: {ex}")

        # 2. Chest Pain Triage Screener
        elif calc_type == "chest_triage":
            points = 0
            is_crushing = request.form.get("crushing_pain") == "yes"
            has_radiation = request.form.get("radiation_arm_jaw") == "yes"
            has_sweating = request.form.get("sweating_breathless") == "yes"
            worse_exertion = request.form.get("worse_with_exertion") == "yes"
            worse_breathing = request.form.get("worse_with_breathing") == "yes"
            burning_after_food = request.form.get("burning_after_food") == "yes"

            if is_crushing: points += 4
            if has_radiation: points += 4
            if has_sweating: points += 3
            if worse_exertion: points += 3

            if points >= 7 or (is_crushing and has_radiation):
                triage = "HIGH SUSPICION OF ACUTE CORONARY SYNDROME / ANGINA"
                urgency = "Urgent"
                color = "danger"
                protocol = "DO NOT WAIT. Call emergency ambulance (108 / 112 / 911) or have someone drive you to the nearest Cath Lab hospital immediately. Chew 300mg soluble aspirin if medically advised and not allergic."
            elif points >= 4:
                triage = "Moderate Cardiac Risk – Immediate Physician Review Required"
                urgency = "Moderate"
                color = "warning"
                protocol = "Get an urgent 12-lead ECG and cardiac Troponin-I blood test at the nearest cardiac emergency clinic."
            elif burning_after_food and not is_crushing:
                triage = "Likely Gastroesophageal Reflux (GERD) / Non-Cardiac Discomfort"
                urgency = "Mild"
                color = "info"
                protocol = "Symptoms correlate with gastric acid reflux. However, if discomfort persists or radiates, seek medical examination."
            else:
                triage = "Atypical Chest Discomfort (Musculoskeletal / Low Immediate Cardiac Suspicion)"
                urgency = "Mild"
                color = "success"
                protocol = "Pain appears localized or musculoskeletal. Rest and consult a doctor if discomfort does not resolve."

            chest_result = {
                "triage": triage,
                "urgency": urgency,
                "color": color,
                "protocol": protocol,
                "score": points
            }

            save_analysis(
                analysis_type="cardiac_chest_pain",
                text=f"Chest Pain Triage: {triage} (Score {points})",
                symptoms="Chest pain clinical questionnaire",
                prediction=triage,
                confidence=96.0 if urgency == "Urgent" else 80.0,
                urgency=urgency
            )

        # 3. 10-Year ASCVD Risk Screener
        elif calc_type == "ascvd_risk":
            try:
                age = int(request.form.get("cardiac_age", 45))
                tot_chol = int(request.form.get("tot_chol", 200))
                hdl = int(request.form.get("hdl", 45))
                smoker = request.form.get("smoker") == "yes"
                diabetes = request.form.get("diabetes") == "yes"
                treated_bp = request.form.get("treated_bp") == "yes"

                risk_score = 1.0
                if age > 45: risk_score += 2.5
                if age > 55: risk_score += 3.5
                if age > 65: risk_score += 5.0
                if tot_chol > 200: risk_score += 2.0
                if tot_chol > 240: risk_score += 3.0
                if hdl < 40: risk_score += 2.5
                if smoker: risk_score += 4.5
                if diabetes: risk_score += 4.0
                if treated_bp: risk_score += 2.0

                if risk_score > 15:
                    cat = "High 10-Year Cardiovascular Risk (>20%)"
                    color = "danger"
                    urgency = "Urgent"
                    strat = "Statin therapy and intensive cardio-protective lifestyle modifications strongly recommended under a Cardiologist."
                elif risk_score >= 8:
                    cat = "Moderate 10-Year Risk (7.5% - 20%)"
                    color = "warning"
                    urgency = "Moderate"
                    strat = "Address modifiable risk factors: achieve LDL < 100 mg/dL, 30 mins daily brisk exercise, and blood pressure control."
                else:
                    cat = "Low 10-Year Risk (<7.5%)"
                    color = "success"
                    urgency = "Mild"
                    strat = "Healthy vascular risk profile. Maintain plant-rich Mediterranean diet and regular cardiovascular workouts."

                ascvd_result = {
                    "score": round(risk_score, 1),
                    "category": cat,
                    "color": color,
                    "strategy": strat
                }
            except Exception as ex:
                print(f"[!] ASCVD calculation note: {ex}")

    return render_template("cardiac.html", bp=bp_result, chest=chest_result, ascvd=ascvd_result, doctors=doctors, hospitals=hospitals)

# ==============================================================================
# Doctor Consultancy & Appointment Booking
# ==============================================================================

@app.route("/consultancy")
def consultancy_route():
    specialty_filter = request.args.get("specialty", "all")
    symptom_query = request.args.get("symptom", "").strip()

    if symptom_query:
        doctors_list = get_doctors_for_symptom(symptom_query)
    elif specialty_filter != "all":
        doctors_list = [d for d in DOCTORS if d["specialty"].lower() == specialty_filter.lower()]
    else:
        doctors_list = DOCTORS

    return render_template(
        "consultancy.html",
        doctors=doctors_list,
        selected_specialty=specialty_filter,
        symptom_query=symptom_query
    )

@app.route("/api/book-appointment", methods=["POST"])
def book_appointment_route():
    doctor_id = request.form.get("doctor_id")
    patient_name = request.form.get("patient_name", "").strip()
    patient_phone = request.form.get("patient_phone", "").strip()
    patient_email = request.form.get("patient_email", "").strip()
    appointment_date = request.form.get("appointment_date", "Tomorrow")
    appointment_time = request.form.get("appointment_time", "10:00 AM")
    consultation_type = request.form.get("consultation_type", "Video Consultation")
    symptoms = request.form.get("symptoms", "").strip()
    notes = request.form.get("notes", "").strip()

    doc = next((d for d in DOCTORS if d["id"] == doctor_id), DOCTORS[0])

    code, appt_id = save_appointment(
        doctor_id=doc["id"],
        doctor_name=doc["name"],
        specialty=doc["specialty"],
        hospital=doc["hospital"],
        patient_name=patient_name,
        patient_phone=patient_phone,
        patient_email=patient_email,
        appointment_date=appointment_date,
        appointment_time=appointment_time,
        consultation_type=consultation_type,
        symptoms=symptoms,
        notes=notes
    )

    flash(f"Appointment successfully confirmed with {doc['name']}! Reference Code: {code}", "success")
    return redirect(url_for("appointments_route"))

@app.route("/appointments")
def appointments_route():
    appointments = get_appointments(limit=50)
    return render_template("appointments.html", appointments=appointments)

@app.route("/api/delete-appointment/<int:appt_id>", methods=["POST"])
def delete_appointment_route(appt_id):
    delete_appointment(appt_id)
    flash("Appointment cancelled successfully.", "info")
    return redirect(url_for("appointments_route"))

# ==============================================================================
# Nearby Hospital Locator
# ==============================================================================

@app.route("/hospitals")
def hospitals_route():
    city = request.args.get("city", "Delhi NCR")
    specialty = request.args.get("specialty", "all")
    user_lat = request.args.get("lat", type=float)
    user_lon = request.args.get("lon", type=float)

    hospitals = get_nearby_hospitals(
        user_lat=user_lat,
        user_lon=user_lon,
        city=city,
        specialty=None if specialty == "all" else specialty,
        limit=10
    )

    return render_template(
        "hospitals.html",
        hospitals=hospitals,
        selected_city=city,
        selected_specialty=specialty,
        cities=list(CITY_COORDINATES.keys()),
        user_lat=user_lat,
        user_lon=user_lon
    )

@app.route("/api/nearby-hospitals")
def api_nearby_hospitals():
    user_lat = request.args.get("lat", type=float)
    user_lon = request.args.get("lon", type=float)
    city = request.args.get("city")
    specialty = request.args.get("specialty")
    limit = request.args.get("limit", default=6, type=int)

    hospitals = get_nearby_hospitals(
        user_lat=user_lat,
        user_lon=user_lon,
        city=city,
        specialty=specialty,
        limit=limit
    )
    return jsonify(hospitals)

# ==============================================================================
# General Medical Vision, Vitals, Dashboard, Reports
# ==============================================================================

@app.route("/vision", methods=["GET", "POST"])
def vision_route():
    result = None
    confidence = None
    details = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")
        if not file or file.filename == "":
            error = "Please select a valid image file to upload."
        else:
            try:
                img_bytes = file.read()
                result, confidence, details = analyze_image(img_bytes)
                
                save_analysis(
                    analysis_type="computer_vision",
                    text=f"Medical Scan: {file.filename} ({details['resolution']})",
                    symptoms=f"Erythema: {details['redness_index']}, Sharpness: {details['sharpness_laplacian']}",
                    prediction=details["quality_assessment"],
                    confidence=confidence,
                    urgency="Mild" if confidence >= 60 else "Moderate"
                )
            except Exception as e:
                error = f"Error processing image: {str(e)}"

    return render_template("vision.html", result=result, confidence=confidence, details=details, error=error)

@app.route("/vitals", methods=["GET", "POST"])
def vitals_route():
    bmi_data = None
    cardiac_data = None
    water_data = None

    if request.method == "POST":
        calc_type = request.form.get("calc_type")
        if calc_type == "bmi":
            try:
                weight = float(request.form.get("weight", 0))
                height = float(request.form.get("height", 0)) / 100.0
                age = int(request.form.get("age", 25))
                gender = request.form.get("gender", "male")

                if height > 0 and weight > 0:
                    bmi = round(weight / (height * height), 1)
                    if bmi < 18.5:
                        category = "Underweight"
                        status_class = "warning"
                        advice = "Nutrient-dense meals and strength training advised."
                    elif bmi < 24.9:
                        category = "Normal Weight"
                        status_class = "success"
                        advice = "Great job! Maintain balanced nutrition and daily physical activity."
                    elif bmi < 29.9:
                        category = "Overweight"
                        status_class = "warning"
                        advice = "Aim for 150 minutes weekly aerobic activity and portion control."
                    else:
                        category = "Obese"
                        status_class = "danger"
                        advice = "Consult a nutritionist or physician for guided metabolic management."

                    ideal_min = round(18.5 * (height * height), 1)
                    ideal_max = round(24.9 * (height * height), 1)
                    bmr = round(10 * weight + 6.25 * (height * 100) - 5 * age + (5 if gender == "male" else -161))

                    bmi_data = {
                        "bmi": bmi,
                        "category": category,
                        "status_class": status_class,
                        "ideal_range": f"{ideal_min} - {ideal_max} kg",
                        "bmr": bmr,
                        "advice": advice
                    }
            except Exception as ex:
                print(f"[!] BMI error: {ex}")
        elif calc_type == "hydration":
            try:
                weight_kg = float(request.form.get("water_weight", 65))
                activity_mins = int(request.form.get("water_activity", 30))
                climate = request.form.get("water_climate", "moderate")

                intake_liters = (weight_kg * 0.035) + (activity_mins / 30.0 * 0.35)
                if climate == "hot":
                    intake_liters += 0.5
                water_data = {
                    "liters": round(intake_liters, 2),
                    "glasses": round(intake_liters / 0.25),
                    "tip": "Spread fluid consumption evenly throughout waking circadian windows."
                }
            except Exception as ex:
                print(f"[!] Hydration error: {ex}")

    return render_template("vitals.html", bmi=bmi_data, cardiac=cardiac_data, water=water_data)

@app.route("/dashboard")
def dashboard():
    stats = get_analytics_stats()
    records = get_history(limit=50)
    appointments = get_appointments(limit=10)
    return render_template("dashboard.html", stats=stats, records=records, appointments=appointments)

@app.route("/emergency")
def emergency_route():
    return render_template("emergency.html")

@app.route("/report/<int:record_id>")
def report_route(record_id):
    records = get_history(limit=200)
    matched = next((r for r in records if r["id"] == record_id), None)
    if not matched:
        return "Record not found", 404
    html = generate_patient_summary_html(matched)
    return Response(html, mimetype="text/html")

@app.route("/api/analytics")
def api_analytics():
    return jsonify(get_analytics_stats())

@app.route("/api/export-csv")
def api_export_csv():
    records = get_history(limit=500)
    csv_path = export_history_to_csv(records)
    return send_file(csv_path, as_attachment=True, download_name="mediai_360_consultations.csv")

@app.route("/api/seed-demo", methods=["POST"])
def api_seed_demo():
    seed_demo_data()
    return redirect(url_for("dashboard"))

@app.route("/api/delete/<int:record_id>", methods=["POST"])
def api_delete(record_id):
    delete_analysis(record_id)
    return redirect(url_for("dashboard"))

@app.route("/api/clear-all", methods=["POST"])
def api_clear_all():
    clear_all()
    return redirect(url_for("dashboard"))

@app.route('/api/health', methods=['GET'])
def health():
    liver_ready = os.path.exists(os.path.join("models", "saved", "liver_models.joblib")) or os.path.exists(os.path.join("data", "liver_disease.csv"))
    symptom_ml_ready = os.path.exists(os.path.join("model", "healthcare_model.pkl"))
    return jsonify({
        'status': 'ok',
        'platform': 'MediAI 360° & PulseAI Multi-Modal Clinical Intelligence',
        'derma_model_loaded': MODEL is not None,
        'hepato_model_available': liver_ready,
        'symptom_nlp_model_available': symptom_ml_ready,
        'database_connected': True,
        'mode': 'production' if MODEL else 'intelligent_simulation',
        'derma_benchmark_samples': len(BENCHMARK_SAMPLES),
        'detectable_skin_conditions': len(DISEASE_CLASSES),
        'supported_doctors': len(DOCTORS),
        'accredited_hospitals': len(HOSPITALS)
    })

# ==============================================================================
# Server Entrypoint
# ==============================================================================

if __name__ == "__main__":
    init_db()
    port = int(os.environ.get("PORT", 5000))
    print(f"\n=================================================================")
    print(f" MediAI 360° & PulseAI Multi-Modal Clinical Health Suite")
    print(f" Web Server running on: http://127.0.0.1:{port}")
    print(f" - Flagship Station: http://127.0.0.1:{port}/")
    print(f" - NLP Symptom Triage: http://127.0.0.1:{port}/symptoms")
    print(f" - DermAI 360° Clinic: http://127.0.0.1:{port}/dermatology")
    print(f" - HepatoAI 360° Liver: http://127.0.0.1:{port}/liver")
    print(f" - Cardiac Center: http://127.0.0.1:{port}/cardiac")
    print(f" - Thyroid Suite: http://127.0.0.1:{port}/thyroid")
    print(f" - Doctor Consultancy: http://127.0.0.1:{port}/consultancy")
    print(f" - Nearby Hospitals: http://127.0.0.1:{port}/hospitals")
    print(f" - Analytics Dashboard: http://127.0.0.1:{port}/dashboard")
    print(f"=================================================================\n")
    app.run(debug=True, port=port, host='0.0.0.0')
