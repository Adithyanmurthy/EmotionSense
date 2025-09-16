# EmotionSense — Emotion Recognition from Speech

Full-stack project (Flask API + modern static UI) for Task 2.

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r app/requirements.txt
python app/main.py   # http://127.0.0.1:5000
```

## Docker
```bash
docker compose up --build
```

## Retrain
- Classical ML: `python app/model/train_sklearn.py --dataset_dir data/ravdess --model_out app/model/models/mfcc_logreg.joblib`
- Keras LSTM: `python app/model/train_keras.py --dataset_dir data/ravdess --model_out app/model/models/mfcc_lstm.keras`

Set `MODEL_PATH` in `.env` (copy `.env.example`).
