import argparse, os
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import dump
import matplotlib.pyplot as plt

from .features import load_audio_mono, extract_mfcc_features
from .datasets import collect_wavs_ravdess, infer_label, LABELS

def collect(dataset_dir, sr=16000):
    files = collect_wavs_ravdess(dataset_dir)
    if not files:
        raise RuntimeError(f'No .wav files under {dataset_dir}.')
    X, y = [], []
    for p in tqdm(files, desc='Extract'):
        try:
            sig, _ = load_audio_mono(p, target_sr=sr)
            seq, vec = extract_mfcc_features(sig, sr)
            X.append(vec)
            y.append(infer_label(p))
        except Exception as e:
            print('Skip', p, e)
    return np.array(X, dtype=np.float32), np.array(y)

def plot_confmat(cm, labels, outpath):
    fig, ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=labels, yticklabels=labels,
           ylabel='True', xlabel='Predicted', title='Confusion Matrix')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max()/2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_dir', required=True)
    ap.add_argument('--model_out', default='app/model/models/ravdess_mfcc_logreg.joblib')
    args = ap.parse_args()

    X, y = collect(args.dataset_dir)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(max_iter=1000, class_weight='balanced', multi_class='auto')
    )
    clf.fit(Xtr, ytr)

    yp = clf.predict(Xte)
    print(classification_report(yte, yp, target_names=LABELS, digits=4))

    # Confusion matrix
    labels_present = LABELS
    cm = confusion_matrix(yte, yp, labels=labels_present)
    os.makedirs('reports', exist_ok=True)
    plot_confmat(cm, labels_present, 'reports/confusion_matrix.png')
    print('Saved confusion matrix -> reports/confusion_matrix.png')

    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    dump(clf, args.model_out)
    print('Saved model ->', args.model_out)

if __name__ == '__main__':
    main()
