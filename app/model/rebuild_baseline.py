import os, numpy as np
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from app.model.features import extract_mfcc_features

SR = 16000
DUR = 1.0
labels = ['neutral','happy','sad','angry']

def synth_wave(kind):
    t = np.linspace(0, DUR, int(SR*DUR), endpoint=False)
    rng = np.random.default_rng()
    if kind == 'happy':
        y = 0.2*np.sin(2*np.pi*660*t) + 0.02*rng.standard_normal(t.shape)
    elif kind == 'sad':
        y = 0.2*np.sin(2*np.pi*220*t) + 0.02*rng.standard_normal(t.shape)
    elif kind == 'angry':
        y = 0.2*np.sign(np.sin(2*np.pi*440*t)) + 0.05*rng.standard_normal(t.shape)
    else:
        y = 0.02*rng.standard_normal(t.shape)
    return y.astype(np.float32)

X, y = [], []
for i, lab in enumerate(labels):
    for _ in range(60):
        sig = synth_wave(lab)
        seq, vec = extract_mfcc_features(sig, SR)  # same extractor as runtime
        X.append(vec); y.append(i)

X = np.array(X); y = np.array(y)
clf = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(max_iter=400))
clf.fit(X, y)

os.makedirs("app/model/models", exist_ok=True)
out = "app/model/models/baseline_sklearn.joblib"
dump(clf, out)
print("✅ Saved ->", out, "| feature_dim:", X.shape[1])
