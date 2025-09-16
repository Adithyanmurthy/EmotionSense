import os, io, traceback
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
from model.features import extract_mfcc_features, load_audio_mono, load_audio_mono
from model.load_model import load_model, predict_from_features, DEFAULT_LABELS

load_dotenv()
app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app, origins=os.getenv('ALLOWED_ORIGINS','*').split(','))

MODEL_PATH = os.getenv('MODEL_PATH', 'app/model/models/baseline_sklearn.joblib')
_model = None; _kind = None

def ensure_model():
    global _model, _kind
    if _model is None:
        _model, _kind = load_model(MODEL_PATH)

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/labels')
def labels():
    return jsonify({'labels': DEFAULT_LABELS})

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        ensure_model()
        if 'file' not in request.files:
            return jsonify({'ok':False, 'error':'No file'}), 400
        data = io.BytesIO(request.files['file'].read())
        y, sr = load_audio_mono(data, target_sr=16000)
        seq, vec = extract_mfcc_features(y, sr)
        label, proba = predict_from_features(_model, _kind, seq, vec)
        return jsonify({'ok':True,'label':label,'proba':proba,'labels':DEFAULT_LABELS})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'ok':False,'error':str(e)}), 500

if __name__ == '__main__':
    ensure_model()
    app.run(host=os.getenv('HOST','127.0.0.1'), port=int(os.getenv('PORT','5000')), debug=os.getenv('DEBUG','false').lower()=='true')
