import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import joblib
import os
import json

def train_and_save_models():
    print("Loading datasets...")
    # Get absolute paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(base_dir, 'Training.csv')
    test_path = os.path.join(base_dir, 'Testing.csv')
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Check for empty column at the end (sometimes happens with trailing commas in CSV)
    if train_df.columns[-1] == 'Unnamed: 133':
        train_df = train_df.drop(columns=['Unnamed: 133'])
        
    print(f"Dataset shape: {train_df.shape}")
    
    # The target column is 'prognosis'
    X_train = train_df.drop('prognosis', axis=1)
    y_train = train_df['prognosis']
    
    X_test = test_df.drop('prognosis', axis=1)
    y_test = test_df['prognosis']
    
    # Save the feature names (symptoms)
    symptoms = list(X_train.columns)
    
    # Save the classes
    classes = list(y_train.unique())
    
    # Create models directory
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    # Save metadata
    metadata = {
        'symptoms': symptoms,
        'classes': classes
    }
    with open(os.path.join(models_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f)
        
    # Since XGBoost requires numeric labels, we'll label encode y
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)
    joblib.dump(le, os.path.join(models_dir, 'label_encoder.pkl'))

    # Initialize models
    models = {
        'SVM': SVC(probability=True, random_state=42),
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    }
    
    print("Training models...")
    for name, model in models.items():
        if name == 'XGBoost':
            model.fit(X_train, y_train_encoded)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test_encoded, y_pred)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            
        print(f"{name} Accuracy: {acc:.4f}")
        
        # Save model
        model_path = os.path.join(models_dir, f'{name}.pkl')
        joblib.dump(model, model_path)
        print(f"Saved {name} to {model_path}")

    print("All models trained and saved successfully.")

if __name__ == '__main__':
    train_and_save_models()
