"""
DermAI 360 - Flask Web Server & Clinical REST API
Serves interactive dermatology dashboard and clinical diagnostic endpoints.
"""

import os
import sys
import json
import base64
import io
from pathlib import Path
import time
import threading

# Fix Windows console UTF-8 output encoding if possible
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from flask import Flask, request, jsonify, render_template, send_from_directory, abort
from werkzeug.utils import secure_filename
import numpy as np

app = Flask(__name__, template_folder='.')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['UPLOAD_FOLDER'] = 'uploads'
SAMPLE_DIR = os.path.join('data', 'HAM10000', 'images')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
    response.headers['Access-Control-Allow-Methods'] = 'GET,POST,PUT,DELETE,OPTIONS'
    return response

@app.before_request
def handle_options():
    if request.method == 'OPTIONS':
        from flask import Response
        return Response('', status=204)


# ── Load model (optional) ─────────────────────────────────
MODEL = None
MODEL_PATH = os.path.join('models', 'saved', 'skin_model.keras')

def load_model():
    global MODEL
    if os.path.exists(MODEL_PATH):
        try:
            import tensorflow as tf
            MODEL = tf.keras.models.load_model(MODEL_PATH)
            print(f"[+] Model loaded from {MODEL_PATH}")
        except Exception as e:
            print(f"[!] Could not load model: {e}")
            print("    Running in intelligent simulation mode.")
    else:
        print("[i] No saved model found. Running in intelligent simulation mode.")
        print("    Train first: python train.py")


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


# ── Routes ────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/diet_translations.js')
def serve_diet_translations():
    return send_from_directory('.', 'diet_translations.js', mimetype='application/javascript')


@app.route('/age_intelligence.js')
def serve_age_intelligence():
    return send_from_directory('.', 'age_intelligence.js', mimetype='application/javascript')



@app.route('/shader-hero')
def serve_shader_hero():
    """Live interactive preview of the Animated Shader Hero component."""
    return send_from_directory('.', 'shader-hero-preview.html')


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
    if not os.path.exists(os.path.join(SAMPLE_DIR, safe_name)):
        abort(404)
    return send_from_directory(SAMPLE_DIR, safe_name, max_age=86400)


@app.route('/api/predict', methods=['POST'])
def predict():
    """Handle image upload (base64, multipart, or sample reference) and return full prediction."""
    from models.skin_disease_model import predict_disease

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
                    print(f"[API-JSON-SAMPLE] '{safe_name}' -> {result['disease']} ({result['code']}) {result['confidence']}%", flush=True)
                    return jsonify({'success': True, 'result': result})
                except Exception as e:
                    return jsonify({'error': f"Inference failed: {str(e)}"}), 500
            else:
                return jsonify({'error': f"Specimen image '{sample_name}' not found"}), 404

        # Case B: Direct URL download
        image_url = data.get('image_url', '')
        if image_url and (image_url.startswith('http://') or image_url.startswith('https://')):
            try:
                import urllib.request
                os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
                url_filename = data.get('filename') or os.path.basename(image_url) or 'url_image.jpg'
                tmp_path = os.path.join(app.config['UPLOAD_FOLDER'], f'url_upload_{int(time.time())}.jpg')
                req = urllib.request.Request(image_url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=10) as resp, open(tmp_path, 'wb') as out_f:
                    out_f.write(resp.read())
                result = predict_disease(tmp_path, MODEL, age=age, original_filename=url_filename)
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                print(f"[API-JSON-URL] '{url_filename}' -> {result['disease']} ({result['code']}) {result['confidence']}%", flush=True)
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
                print(f"[API-JSON-BASE64] '{orig_filename}' -> {result['disease']} ({result['code']}) {result['confidence']}%", flush=True)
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

        print(f"[API-MULTIPART] '{file.filename}' -> {result['disease']} ({result['code']}) {result['confidence']}%", flush=True)
        return jsonify({'success': True, 'result': result})
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.route('/api/age-protocol/<condition>', methods=['GET'])
def get_age_protocol(condition):
    """Return clinical medications and nutritional adaptations for a given disease and age."""
    from models.age_intelligence import get_age_clinical_protocol
    age = request.args.get('age', 28, type=float)
    protocol = get_age_clinical_protocol(condition, age)
    return jsonify({
        'success': True,
        'protocol': protocol
    })



@app.route('/api/diseases', methods=['GET'])
def get_diseases():
    """Return all detectable skin diseases with clinical profiles and diet plans."""
    from models.skin_disease_model import DISEASE_CLASSES
    return jsonify({'success': True, 'diseases': DISEASE_CLASSES})


@app.route('/api/diet/<condition>', methods=['GET'])
def get_diet(condition):
    """Return targeted diet plan for a specific disease code or name."""
    from models.skin_disease_model import DISEASE_CLASSES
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
    from models.cultural_diets import get_cultural_diet_plan, SUPPORTED_COUNTRIES, SUPPORTED_LANGUAGES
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
    """Return list of supported cultural culinary regions."""
    from models.cultural_diets import SUPPORTED_COUNTRIES
    return jsonify({
        'success': True,
        'countries': SUPPORTED_COUNTRIES
    })


@app.route('/api/languages', methods=['GET'])
def get_languages():
    """Return list of supported languages for diet translation."""
    from models.cultural_diets import SUPPORTED_LANGUAGES
    return jsonify({
        'success': True,
        'languages': SUPPORTED_LANGUAGES
    })


@app.route('/api/disease/<condition>', methods=['GET'])
def get_disease_detail(condition):
    """Return clinical details for a specific disease code or name."""
    from models.skin_disease_model import DISEASE_CLASSES
    cond_lower = condition.lower()
    for d in DISEASE_CLASSES.values():
        if d['code'].lower() == cond_lower or d['name'].lower().replace(' ', '-') == cond_lower:
            return jsonify({
                'success': True,
                'disease': d
            })
    return jsonify({'error': f'Disease condition "{condition}" not found'}), 404



# ── HepatoAI Liver Disease REST API Endpoints ─────────────

@app.route('/api/liver/predict', methods=['POST'])
def api_liver_predict():
    """Execute machine learning inference for liver pathology classification."""
    try:
        from models.liver_disease_model import predict_liver_disease
        data = request.get_json(force=True, silent=True) or request.form.to_dict()
        model_name = data.get('model_name') if data else None
        result = predict_liver_disease(data or {}, model_name=model_name)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/liver/samples', methods=['GET'])
def api_liver_samples():
    """Retrieve 1-click clinical benchmark patient presets."""
    try:
        from models.liver_disease_model import BENCHMARK_PROFILES
        return jsonify({'success': True, 'samples': BENCHMARK_PROFILES})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/liver/models', methods=['GET'])
def api_liver_models():
    """Retrieve benchmark performance metrics across all trained classifiers."""
    try:
        from models.liver_disease_model import get_trained_artifacts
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
    """Return biomarker units, normal ranges, and pathology descriptions."""
    try:
        from models.liver_disease_model import FEATURE_LABELS, CATEGORY_INFO
        return jsonify({
            'success': True,
            'biomarkers': FEATURE_LABELS,
            'categories': CATEGORY_INFO
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    liver_ready = os.path.exists(os.path.join("models", "saved", "liver_models.joblib")) or os.path.exists(os.path.join("data", "liver_disease.csv"))
    return jsonify({
        'status': 'ok',
        'derma_model_loaded': MODEL is not None,
        'hepato_model_available': liver_ready,
        'mode': 'production' if MODEL else 'demo',
        'derma_benchmark_samples': len(BENCHMARK_SAMPLES),
        'platform': 'DermAI 360 & HepatoAI Unified Clinical Suite'
    })


# ── Main ──────────────────────────────────────────────────
if __name__ == '__main__':
    threading.Thread(target=load_model, daemon=True).start()
    print("\n[+] DermAI 360 server running at http://localhost:5000\n")
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
