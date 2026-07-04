import base64
import json
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pickle
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from flask import Flask, render_template, request, send_from_directory

from features import extract_features

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"
RECORDINGS_DIR = BASE_DIR / "data" / "recordings"
RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
ANALYTICS_FILE = BASE_DIR / "data" / "analytics.json"
MODEL_PATH = BASE_DIR / "best_model.keras"

app = Flask(__name__)


class AnalyticsManager:
    @staticmethod
    def load():
        if ANALYTICS_FILE.exists():
            try:
                with open(ANALYTICS_FILE, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"total_predictions": 0, "total_recordings": 0, "emotion_counts": {}, "last_prediction": "None"}
        
    @staticmethod
    def save(data):
        with open(ANALYTICS_FILE, "w") as f:
            json.dump(data, f)
            
    @classmethod
    def record_prediction(cls, emotion):
        data = cls.load()
        data["total_predictions"] += 1
        data["last_prediction"] = emotion
        data["emotion_counts"][emotion] = data["emotion_counts"].get(emotion, 0) + 1
        cls.save(data)
        
    @classmethod
    def record_save(cls):
        data = cls.load()
        data["total_recordings"] += 1
        cls.save(data)


def convert_to_wav(input_path, output_path):
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg_exe, "-y", "-i", input_path, "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1", output_path],
        check=True,
        capture_output=True
    )


def load_model():
    if app.config.get("model") is not None:
        return app.config["model"]

    if not MODEL_PATH.exists():
        return None

    import tensorflow as tf

    model = tf.keras.models.load_model(str(MODEL_PATH))
    app.config["model"] = model
    return model


def load_classes():
    if app.config.get("classes") is not None:
        return app.config["classes"]

    classes_path = PROCESSED_DIR / "classes.npy"
    if classes_path.exists():
        classes = np.load(classes_path).tolist()
        app.config["classes"] = classes
        return classes

    return []


def load_history():
    history_path = PROCESSED_DIR / "history.pkl"
    if history_path.exists():
        with open(history_path, "rb") as f:
            return pickle.load(f)
    return None


def load_eval_data():
    if app.config.get("eval_data") is not None:
        return app.config["eval_data"]
    try:
        X_test = np.load(PROCESSED_DIR / "X_test.npy")
        y_test = np.load(PROCESSED_DIR / "y_test.npy")
        model = load_model()
        if model is None: return None
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_test, y_pred).tolist()
        data = {"cm": cm}
        app.config["eval_data"] = data
        return data
    except Exception:
        return None


def list_sample_files():
    samples = []
    if not RAW_DIR.exists():
        return samples

    for emotion_dir in sorted(RAW_DIR.iterdir()):
        if emotion_dir.is_dir():
            for path in sorted(emotion_dir.glob("*.wav")):
                samples.append({
                    "path": str(path.resolve()),
                    "emotion": emotion_dir.name,
                    "name": path.name,
                })
    return samples


def save_temp_file(file_bytes, suffix=".wav"):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
        tmp_file.write(file_bytes)
        return tmp_file.name


def extract_input_features(audio_path):
    features = extract_features(audio_path)
    if features is None:
        raise ValueError("Could not extract features from this audio file.")
    return np.expand_dims(np.expand_dims(features, axis=1), axis=0)


def predict_emotion(model, audio_path, classes):
    X = extract_input_features(audio_path)
    predictions = model.predict(X, verbose=0)
    probabilities = predictions[0]
    predicted_index = int(np.argmax(probabilities))
    return classes[predicted_index], probabilities


def bytes_to_data_uri(audio_bytes, mime_type="audio/wav"):
    encoded = base64.b64encode(audio_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


@app.route("/save_recording", methods=["POST"])
def save_recording():
    file = request.files.get("video_blob")
    if not file:
        return {"error": "No file uploaded"}, 400
    filename = request.form.get("filename", "recording.webm")
    save_path = RECORDINGS_DIR / filename
    file.save(str(save_path))
    AnalyticsManager.record_save()
    return {"message": "Saved successfully", "path": f"/recordings/{filename}"}


@app.route("/recordings/<filename>")
def get_recording(filename):
    return send_from_directory(str(RECORDINGS_DIR), filename)


@app.route("/", methods=["GET", "POST"])
def index():
    sample_files = list_sample_files()
    classes = load_classes()
    model = load_model()
    history_data = load_history()
    eval_data = load_eval_data()
    analytics = AnalyticsManager.load()

    selected_sample_path = ""
    input_mode = "upload"
    prediction = None
    probabilities = None
    audio_src = None
    error = None

    if request.method == "POST":
        input_mode = request.form.get("input_mode", "upload")

        if input_mode == "sample":
            selected_sample_path = request.form.get("sample_path", "")
            if not selected_sample_path:
                error = "Please choose a sample audio file."
            elif selected_sample_path not in [item["path"] for item in sample_files]:
                error = "The selected sample file is not available."
            else:
                try:
                    audio_bytes = Path(selected_sample_path).read_bytes()
                    audio_src = bytes_to_data_uri(audio_bytes)
                    if model is None or not classes:
                        error = "Model or class labels are missing. Run training first."
                    else:
                        prediction, probabilities = predict_emotion(model, selected_sample_path, classes)
                        AnalyticsManager.record_prediction(prediction)
                except Exception as exc:
                    error = f"Prediction failed: {exc}"
        else:
            file_storage = request.files.get("audio_file")
            if not file_storage or file_storage.filename == "":
                error = "Please upload a valid file to predict emotion."
            else:
                audio_bytes = file_storage.read()
                is_webm = file_storage.filename.lower().endswith(".webm") or file_storage.filename.lower().endswith(".mp4")
                
                if is_webm:
                    audio_src = bytes_to_data_uri(audio_bytes, mime_type="video/webm")
                    temp_video_path = save_temp_file(audio_bytes, suffix=".webm")
                    temp_audio_path = temp_video_path.replace(".webm", ".wav")
                    try:
                        convert_to_wav(temp_video_path, temp_audio_path)
                    except Exception as e:
                        error = f"Failed to convert recording to WAV: {e}"
                        temp_audio_path = None
                else:
                    audio_src = bytes_to_data_uri(audio_bytes, mime_type="audio/wav")
                    temp_video_path = None
                    temp_audio_path = save_temp_file(audio_bytes, suffix=".wav")

                if temp_audio_path and not error:
                    try:
                        if model is None or not classes:
                            error = "Model or class labels are missing. Run training first."
                        else:
                            prediction, probabilities = predict_emotion(model, temp_audio_path, classes)
                            AnalyticsManager.record_prediction(prediction)
                    except Exception as exc:
                        error = f"Prediction failed: {exc}"
                
                # Cleanup temp files
                if temp_video_path:
                    try: os.remove(temp_video_path)
                    except OSError: pass
                if temp_audio_path:
                    try: os.remove(temp_audio_path)
                    except OSError: pass

        # Reload analytics after recording prediction
        analytics = AnalyticsManager.load()

    model_ready = model is not None and bool(classes)
    status_text = "Ready for prediction" if model_ready else "Model or labels missing"
    status_level = "success" if model_ready else "warning"
    confidence_pairs = None
    if probabilities is not None and classes:
        try:
            confidence_pairs = [(str(c), float(p)) for c, p in zip(classes, probabilities)]
        except Exception:
            confidence_pairs = None

    history_json = json.dumps(history_data) if history_data else "{}"
    eval_json = json.dumps(eval_data) if eval_data else "{}"
    classes_json = json.dumps(classes)

    recordings = [{"name": p.name, "url": f"/recordings/{p.name}"} for p in sorted(RECORDINGS_DIR.glob("*.webm"))]

    return render_template(
        "index.html",
        sample_files=sample_files,
        classes=classes,
        prediction=prediction,
        probabilities=probabilities,
        confidence_pairs=confidence_pairs,
        audio_src=audio_src,
        input_mode=input_mode,
        selected_sample_path=selected_sample_path,
        history_json=history_json,
        eval_json=eval_json,
        classes_json=classes_json,
        recordings=recordings,
        analytics=analytics,
        error=error,
        model_ready=model_ready,
        status_text=status_text,
        status_level=status_level,
    )


if __name__ == "__main__":
    app.run(host='127.0.0.1', debug=False, use_reloader=False)
