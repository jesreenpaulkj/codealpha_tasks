# Speech Emotion Recognition

A speech emotion recognition project with training, evaluation, and an open-source Flask UI for live prediction.

## Setup

1. Create and activate a Python virtual environment:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

2. Train the model:
```powershell
python model.py
```

3. Evaluate the model:
```powershell
python evaluate.py
```

4. Run the Flask UI:
```powershell
python app.py
```

## Features

- Extracts audio features from `data/raw`
- Trains a 1D CNN on these features
- Saves `best_model.keras`
- Evaluates model performance and plots results
- Flask web UI for audio upload/sample prediction and evaluation visualization

## Notes

- `data/raw` should contain `.wav` files organized by emotion folders
- `data/processed` stores precomputed features and label metadata
- The UI uses `best_model.keras` and `data/processed/classes.npy` for inference
