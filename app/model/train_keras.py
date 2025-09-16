import argparse, os, glob, numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from keras import layers, models
from .features import load_audio_mono, extract_mfcc_features

LABELS = ['neutral','calm','happy','sad','angry','fearful','disgust','surprised']
LAB2ID = {l:i for i,l in enumerate(LABELS)}

def collect_seq(dataset_dir, sr=16000):
    X,y=[],[]
    paths = glob.glob(os.path.join(dataset_dir,'**','*.wav'), recursive=True)
    if not paths: raise RuntimeError('No wav files')
    for p in tqdm(paths, desc='Extract'):
        try:
            sig, sr = load_audio_mono(p, target_sr=sr)
            seq, _ = extract_mfcc_features(sig, sr)
            X.append(seq.T); y.append(LAB2ID['neutral'])  # replace with dataset parsing as needed
        except Exception as e:
            print('skip', p, e)
    maxT = min(400, max(t.shape[0] for t in X))
    F = X[0].shape[1]
    Xp = np.zeros((len(X), maxT, F), dtype=np.float32)
    for i, arr in enumerate(X):
        t = min(maxT, arr.shape[0]); Xp[i,:t] = arr[:t]
    return Xp, np.array(y)

def build_lstm(input_shape, num_classes):
    inp = layers.Input(shape=input_shape)
    x = layers.Masking()(inp)
    x = layers.LSTM(128, return_sequences=True)(x)
    x = layers.LSTM(64)(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    m = models.Model(inp, out)
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_dir', required=True)
    ap.add_argument('--model_out', default='app/model/models/mfcc_lstm.keras')
    a = ap.parse_args()
    X,y = collect_seq(a.dataset_dir)
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    m = build_lstm(X.shape[1:], len(LABELS))
    m.fit(Xtr,ytr,validation_data=(Xte,yte),epochs=5,batch_size=16)
    os.makedirs(os.path.dirname(a.model_out), exist_ok=True)
    m.save(a.model_out); print('Saved ->', a.model_out)

if __name__=='__main__': main()
