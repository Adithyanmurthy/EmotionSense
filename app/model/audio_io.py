import io, os
import librosa
from typing import Optional
from pydub import AudioSegment
from imageio_ffmpeg import get_ffmpeg_exe
AudioSegment.converter = get_ffmpeg_exe()

_EXTS_BY_MIME = {
    "audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "m4a",
    "audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/wav": "wav", "audio/x-wav": "wav",
}
def load_audio_mono_any(data: bytes, filename: str = "", mimetype: Optional[str] = None, target_sr: int = 16000):
    bio = io.BytesIO(data)
    try:
        y, sr = librosa.load(bio, sr=target_sr, mono=True); return y, sr
    except Exception:
        pass
    ext_name = os.path.splitext(filename or "")[1].lower().lstrip(".")
    ext_mime = _EXTS_BY_MIME.get((mimetype or "").split(";")[0].lower(), "")
    tried, candidates = [], [ext_name, ext_mime, "webm", "ogg", "m4a", "mp3", "wav"]
    for fmt in [x for x in candidates if x and x not in tried]:
        tried.append(fmt)
        try:
            bio.seek(0)
            seg = AudioSegment.from_file(bio, format=fmt)
            out = io.BytesIO()
            seg.set_channels(1).set_frame_rate(target_sr).export(out, format="wav")
            out.seek(0)
            y, sr = librosa.load(out, sr=target_sr, mono=True); return y, sr
        except Exception:
            continue
    raise ValueError("Unsupported/unknown audio format; tried: " + ",".join(tried))
