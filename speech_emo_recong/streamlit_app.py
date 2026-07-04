import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from features import extract_features

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"
MODEL_PATH = BASE_DIR / "best_model.keras"

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model():
    import tensorflow as tf
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(str(MODEL_PATH))


@st.cache_data
def load_classes():
    classes_path = PROCESSED_DIR / "classes.npy"
    if classes_path.exists():
        return np.load(classes_path).tolist()
    return []


@st.cache_data
def load_history():
    history_path = PROCESSED_DIR / "history.pkl"
    if history_path.exists():
        import pickle
        with open(history_path, "rb") as f:
            return pickle.load(f)
    return None


def list_sample_files():
    samples = {}
    if not RAW_DIR.exists():
        return samples
    for emotion_dir in sorted(RAW_DIR.iterdir()):
        if emotion_dir.is_dir():
            samples[emotion_dir.name] = sorted([str(path) for path in emotion_dir.glob("*.wav")])
    return samples


def prepare_audio_file(uploaded_file):
    if uploaded_file is None:
        return None

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        return tmp_file.name


def extract_input_features(audio_path):
    features = extract_features(audio_path)
    if features is None:
        raise ValueError("Could not extract features from this audio file.")
    return np.expand_dims(np.expand_dims(features, axis=1), axis=0)


def predict_emotion(model, audio_path, classes):
    X = extract_input_features(audio_path)
    predictions = model.predict(X)
    probabilities = predictions[0]
    predicted_index = int(np.argmax(probabilities))
    return classes[predicted_index], probabilities


def show_prediction_ui(model, classes, sample_files):
    st.header("Emotion prediction")
    st.write("Upload a WAV file or select a sample audio to predict the emotion.")

    input_mode = st.radio("Choose input", ["Upload WAV file", "Use sample audio"])
    audio_path = None
    selected_file = None

    if input_mode == "Upload WAV file":
        uploaded_file = st.file_uploader("Upload a WAV audio file", type=["wav"])
        if uploaded_file is not None:
            audio_path = prepare_audio_file(uploaded_file)
            selected_file = uploaded_file.name

    else:
        emotions = list(sample_files.keys())
        if emotions:
            selected_emotion = st.selectbox("Choose emotion sample", emotions)
            files = sample_files.get(selected_emotion, [])
            if files:
                selected_file = st.selectbox("Choose sample file", files)
                if selected_file:
                    audio_path = selected_file
        else:
            st.warning("No sample audio files were found in `data/raw`.")

    if audio_path is not None:
        st.audio(audio_path)

        if model is None or not classes:
            st.error("Model or classes are missing. Run training first so `best_model.keras` and `data/processed/classes.npy` exist.")
            return

        try:
            predicted_label, probabilities = predict_emotion(model, audio_path, classes)
            st.subheader("Prediction result")
            st.metric("Predicted emotion", predicted_label)

            prob_table = {
                "emotion": classes,
                "probability": [float(p) for p in probabilities],
            }
            st.bar_chart(data=prob_table, x="emotion", y="probability")

            st.write("### Confidence scores")
            st.table(prob_table)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

        if selected_file and audio_path and input_mode == "Upload WAV file":
            try:
                os.remove(audio_path)
            except OSError:
                pass


def show_evaluation_ui():
    st.header("Model evaluation")
    st.write("View training metrics and the confusion matrix generated after evaluation.")

    history_data = load_history()
    confusion_matrix_path = BASE_DIR / "confusion_matrix.png"
    history_plot_path = BASE_DIR / "training_history.png"

    if history_plot_path.exists():
        st.image(str(history_plot_path), caption="Training history", use_column_width=True)
    else:
        st.warning("Training history plot not found. Run `evaluate.py` first.")

    if confusion_matrix_path.exists():
        st.image(str(confusion_matrix_path), caption="Confusion matrix", use_column_width=True)
    else:
        st.warning("Confusion matrix plot not found. Run `evaluate.py` first.")

    if history_data:
        st.write("### Training details")
        st.line_chart({
            "train_accuracy": history_data.get("accuracy", []),
            "val_accuracy": history_data.get("val_accuracy", []),
        })
        st.line_chart({
            "train_loss": history_data.get("loss", []),
            "val_loss": history_data.get("val_loss", []),
        })


def show_about_panel(classes, sample_files):
    st.sidebar.title("About")
    st.sidebar.write(
        "A simple speech emotion recognition UI for training, evaluation, and live prediction."
    )
    st.sidebar.markdown("---")
    st.sidebar.write("**Available classes:**")
    if classes:
        st.sidebar.write(", ".join(classes))
    else:
        st.sidebar.write("No classes loaded yet.")
    st.sidebar.write("**Sample data**")
    total_samples = sum(len(v) for v in sample_files.values())
    st.sidebar.write(f"{total_samples} audio file(s) in `data/raw`.")
    st.sidebar.markdown("---")
    st.sidebar.write("### Run instructions")
    st.sidebar.write("1. Train model: `python model.py`\n2. Evaluate: `python evaluate.py`\n3. Start UI: `streamlit run streamlit_app.py`")


def main():
    st.title("🎙️ Speech Emotion Recognition")
    st.markdown(
        "Use the audio prediction interface to classify speech emotion and review the model evaluation visuals."
    )

    model = load_model()
    classes = load_classes()
    sample_files = list_sample_files()

    show_about_panel(classes, sample_files)

    mode = st.radio("Select view", ["Predict emotion", "View evaluation"], index=0)

    if mode == "Predict emotion":
        show_prediction_ui(model, classes, sample_files)
    else:
        show_evaluation_ui()


if __name__ == "__main__":
    main()
