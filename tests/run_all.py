import io, os, sys, json
from pathlib import Path

# Make sure MODEL_PATH points to a model that exists
default_model = "app/model/models/ravdess_mfcc_logreg.joblib"
baseline_model = "app/model/models/baseline_sklearn.joblib"
if not os.environ.get("MODEL_PATH"):
    os.environ["MODEL_PATH"] = default_model if Path(default_model).exists() else baseline_model

# Import Flask app without starting a server
from app.main import app

def fail(msg, extra=None):
    print("❌", msg)
    if extra:
        print(extra)
    sys.exit(1)

def ok(msg):
    print("✅", msg)

def to_webm_bytes(wav_path: Path) -> bytes:
    # Convert a small wav to webm in memory using pydub + imageio-ffmpeg (no brew)
    from pydub import AudioSegment
    from imageio_ffmpeg import get_ffmpeg_exe
    AudioSegment.converter = get_ffmpeg_exe()
    seg = AudioSegment.from_file(wav_path.as_posix(), format="wav")
    buf = io.BytesIO()
    seg.set_channels(1).set_frame_rate(16000).export(buf, format="webm")  # produces webm/opus
    return buf.getvalue()

def main():
    client = app.test_client()

    # 1) /api/labels
    r = client.get("/api/labels")
    if r.status_code != 200:
        fail(f"/api/labels status {r.status_code}", r.get_data(as_text=True))
    j = r.get_json()
    if not j or "labels" not in j or not isinstance(j["labels"], list):
        fail("labels endpoint malformed", j)
    ok(f"/api/labels -> {len(j['labels'])} labels")

    # 2) /api/predict with sample WAV
    wav_path = Path("sample_audio/test_beep.wav")
    if not wav_path.exists():
        fail("sample wav missing at sample_audio/test_beep.wav")
    with wav_path.open("rb") as f:
        data = {"file": (io.BytesIO(f.read()), "test_beep.wav")}
    r = client.post("/api/predict", data=data, content_type="multipart/form-data")
    if r.status_code != 200:
        fail(f"/api/predict(wav) status {r.status_code}", r.get_data(as_text=True))
    j = r.get_json()
    if not j.get("ok"):
        fail("predict(wav) returned ok=False", j)
    ok(f"/api/predict(wav) -> label={j.get('label')}")

    # 3) /api/predict with simulated recorded WebM
    try:
        webm_bytes = to_webm_bytes(wav_path)
    except Exception as e:
        fail("failed to generate webm (check pydub/imageio-ffmpeg)", str(e))
    data = {"file": (io.BytesIO(webm_bytes), "mic_recording.webm")}
    r = client.post("/api/predict", data=data, content_type="multipart/form-data")
    if r.status_code != 200:
        fail(f"/api/predict(webm) status {r.status_code}", r.get_data(as_text=True))
    j = r.get_json()
    if not j.get("ok"):
        fail("predict(webm) returned ok=False", j)
    ok(f"/api/predict(webm) -> label={j.get('label')}")

    print("\n🎉 All smoke tests passed.")

if __name__ == "__main__":
    main()
