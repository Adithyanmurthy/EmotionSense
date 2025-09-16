import os, numpy as np, joblib
try:
    import keras
except Exception:
    keras = None

DEFAULT_LABELS = ['neutral','calm','happy','sad','angry','fearful','disgust','surprised']

def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model path not found: {model_path}')
    if model_path.endswith('.joblib'):
        return joblib.load(model_path), 'sklearn'
    if model_path.endswith('.keras') or model_path.endswith('.h5'):
        if keras is None: raise RuntimeError('Keras not installed')
        return keras.saving.load_model(model_path), 'keras'
    raise ValueError('Unknown model type')

def predict_from_features(model, kind, seq, vec, labels=DEFAULT_LABELS):
    if kind=='sklearn':
        if hasattr(model,'predict_proba'):
            proba = model.predict_proba([vec])[0]
        else:
            if hasattr(model,'decision_function'):
                df = model.decision_function([vec])
                exp = np.exp(df - np.max(df)); proba = exp/exp.sum()
            else:
                proba = np.ones(len(labels))/len(labels)
        return labels[int(np.argmax(proba))], proba.tolist()
    x = np.expand_dims(seq.T,0)
    proba = model.predict(x, verbose=0)[0]
    return labels[int(np.argmax(proba))], proba.astype(float).tolist()
