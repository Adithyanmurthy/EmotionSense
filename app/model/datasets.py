import os, re, glob
from typing import List, Tuple

# Canonical label order used by the app
LABELS = ['neutral','calm','happy','sad','angry','fearful','disgust','surprised']

def label_from_ravdess(path:str)->str:
    """
    RAVDESS filename format: '03-01-05-01-01-01-01.wav'
    Field 3 = emotion id 01..08 -> map to LABELS above.
    """
    b = os.path.basename(path)
    m = re.match(r'^\d{2}-\d{2}-(\d{2})-\d{2}-\d{2}-\d{2}-\d{2}\.wav$', b)
    if not m:
        # fallback: try folder keywords
        low = path.lower()
        for lab in LABELS:
            if lab in low: return lab
        return 'neutral'
    code = int(m.group(1))
    mapping = {1:'neutral',2:'calm',3:'happy',4:'sad',5:'angry',6:'fearful',7:'disgust',8:'surprised'}
    return mapping.get(code, 'neutral')

def collect_wavs_ravdess(dataset_dir:str)->List[str]:
    return sorted(glob.glob(os.path.join(dataset_dir, '**', '*.wav'), recursive=True))

def infer_label(path:str)->str:
    # Currently RAVDESS; you can extend for TESS/EMO-DB here
    return label_from_ravdess(path)
