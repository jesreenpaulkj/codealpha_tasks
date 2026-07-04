from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import json
import os
import numpy as np

app = FastAPI(title="Disease Prediction API")

# Allow CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models and metadata
models = {}
label_encoder = None
metadata = {}

class PredictionRequest(BaseModel):
    symptoms: list[str]
    model_name: str = "RandomForest"

@app.on_event("startup")
def load_resources():
    global models, label_encoder, metadata
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    
    if not os.path.exists(models_dir):
        print("Models not found. Please run train.py first.")
        return

    # Load metadata
    try:
        with open(os.path.join(models_dir, 'metadata.json'), 'r') as f:
            metadata = json.load(f)
    except Exception as e:
        print(f"Error loading metadata: {e}")

    # Load label encoder
    try:
        label_encoder = joblib.load(os.path.join(models_dir, 'label_encoder.pkl'))
    except Exception as e:
        print(f"Error loading label encoder: {e}")

    # Load models
    model_names = ['SVM', 'LogisticRegression', 'RandomForest', 'XGBoost']
    for name in model_names:
        try:
            models[name] = joblib.load(os.path.join(models_dir, f'{name}.pkl'))
            print(f"Loaded {name}")
        except Exception as e:
            print(f"Error loading {name}: {e}")

@app.get("/api/symptoms")
def get_symptoms():
    if not metadata:
        raise HTTPException(status_code=500, detail="Metadata not loaded")
    return {"symptoms": metadata.get('symptoms', [])}

@app.post("/api/predict")
def predict_disease(request: PredictionRequest):
    if not metadata or not models:
        raise HTTPException(status_code=500, detail="Models or metadata not loaded")
        
    if request.model_name not in models:
        raise HTTPException(status_code=400, detail=f"Model {request.model_name} not found")

    model = models[request.model_name]
    all_symptoms = metadata['symptoms']
    
    # Create input vector
    input_vector = np.zeros(len(all_symptoms))
    for symptom in request.symptoms:
        if symptom in all_symptoms:
            index = all_symptoms.index(symptom)
            input_vector[index] = 1
            
    input_df = pd.DataFrame([input_vector], columns=all_symptoms)
    
    try:
        # Get prediction and probabilities
        if request.model_name == 'XGBoost':
            prediction_encoded = model.predict(input_df)[0]
            probabilities = model.predict_proba(input_df)[0]
            prediction = label_encoder.inverse_transform([prediction_encoded])[0]
        else:
            prediction = model.predict(input_df)[0]
            probabilities = model.predict_proba(input_df)[0]
            
        # Get top 3 predictions with probabilities
        if request.model_name == 'XGBoost':
            classes = label_encoder.classes_
        else:
            classes = model.classes_
            
        probs_with_classes = list(zip(classes, probabilities))
        probs_with_classes.sort(key=lambda x: x[1], reverse=True)
        
        top_predictions = [
            {"disease": disease, "probability": float(prob)}
            for disease, prob in probs_with_classes[:3]
        ]
        
        return {
            "prediction": str(prediction),
            "confidence": float(top_predictions[0]["probability"]),
            "top_predictions": top_predictions
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
