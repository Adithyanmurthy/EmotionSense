import numpy as np
import librosa
from pydub import AudioSegment
from imageio_ffmpeg import get_ffmpeg_exe
FFMPEG_BIN = get_ffmpeg_exe()
AudioSegment.converter = FFMPEG_BIN
AudioSegment.ffmpeg = FFMPEG_BIN
AudioSegment.ffprobe = FFMPEG_BIN
import io


import io, os
import numpy as np
import librosa
from pydub import AudioSegment
from imageio_ffmpeg import get_ffmpeg_exe
FFMPEG_BIN = get_ffmpeg_exe()
AudioSegment.converter = FFMPEG_BIN
AudioSegment.ffmpeg = FFMPEG_BIN
AudioSegment.ffprobe = FFMPEG_BIN
import io
from pydub import AudioSegment
from imageio_ffmpeg import get_ffmpeg_exe
AudioSegment.converter = get_ffmpeg_exe()

def load_audio_mono(path_or_bytes, target_sr=16000):
    """
    Original API, but with robust fallback for browser recordings (webm/opus, m4a, ogg, mp3).
    Tries librosa directly first; on failure, decodes via ffmpeg -> WAV in-memory.
    """
    # 1) Try librosa directly (works for real WAV/FLAC/AU and some MP3/M4A)
    try:
        y, sr = librosa.load(path_or_bytes, sr=target_sr, mono=True)
        return y, sr
    except Exception:
        pass

    # 2) If we got bytes/BytesIO, try ffmpeg-backed decode in-memory
    data = None
    if isinstance(path_or_bytes, (bytes, bytearray)):
        data = bytes(path_or_bytes)
    else:
        # path_or_bytes may be a file-like; try reading
        try:
            # BytesIO or Flask stream
            data = path_or_bytes.read()
        except Exception:
            # final fallback: if it's a path string, read the file
            try:
                with open(path_or_bytes, "rb") as f:
                    data = f.read()
            except Exception:
                data = None

    if not data:
        raise

    bio = io.BytesIO(data)

    # 3) Try common browser formats regardless of the name (some UIs send ".wav" but it's actually webm)
    tried = []
    for fmt in ["webm", "ogg", "m4a", "mp3", "wav"]:
        if fmt in tried: 
            continue
        tried.append(fmt)
        try:
            bio.seek(0)
            seg = AudioSegment.from_file(bio, format=fmt)
            out = io.BytesIO()
            seg.set_channels(1).set_frame_rate(target_sr).export(out, format="wav")
            out.seek(0)
            y, sr = librosa.load(out, sr=target_sr, mono=True)
            return y, sr
        except Exception:
            continue

    # Final attempt: let ffmpeg auto-detect without explicit format
    try:
        bio.seek(0)
        seg = AudioSegment.from_file(bio)  # auto-detect
        out = io.BytesIO()
        seg.set_channels(1).set_frame_rate(target_sr).export(out, format="wav")
        out.seek(0)
        y, sr = librosa.load(out, sr=target_sr, mono=True)
        return y, sr
    except Exception:
        pass

    # If everything failed, re-raise the original error
    raise ValueError("Unsupported/unknown audio format for recorded blob; tried: " + ",".join(tried))

def extract_mfcc_features(y, sr, n_mfcc=40, add_deltas=True, include_chroma=True, include_mel=True):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    feats = [mfcc]
    if add_deltas:
        feats.append(librosa.feature.delta(mfcc))
        feats.append(librosa.feature.delta(mfcc, order=2))
    if include_chroma:
        stft = np.abs(librosa.stft(y))
        feats.append(librosa.feature.chroma_stft(S=stft, sr=sr))
    if include_mel:
        mel = librosa.feature.melspectrogram(y=y, sr=sr)
        feats.append(librosa.power_to_db(mel, ref=np.max))
    stacked = np.vstack(feats)
    stats = np.hstack([stacked.mean(axis=1), stacked.std(axis=1), stacked.min(axis=1), stacked.max(axis=1)])
    return stacked.astype(np.float32), stats.astype(np.float32)
