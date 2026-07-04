import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

def plot_history(history, save_path):
    plt.figure(figsize=(12, 4))
    
    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(history['loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history['accuracy'], label='Train Accuracy')
    plt.plot(history['val_accuracy'], label='Val Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved training history plot to {save_path}")
    plt.close()

def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved confusion matrix plot to {save_path}")
    plt.close()

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    processed_dir = os.path.join(base_dir, 'data', 'processed')
    
    # Load test data and classes
    try:
        X_test = np.load(os.path.join(processed_dir, 'X_test.npy'))
        y_test = np.load(os.path.join(processed_dir, 'y_test.npy'))
        classes = np.load(os.path.join(processed_dir, 'classes.npy'))
    except FileNotFoundError:
        print("Test data or classes not found. Make sure to run model.py first.")
        return
        
    # Load model
    model_path = os.path.join(base_dir, 'best_model.keras')
    if not os.path.exists(model_path):
        print("Model file not found.")
        return
        
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    # Evaluate
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}\n")
    
    # Predict
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Classification Report
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=classes))
    
    # Plot Confusion Matrix
    cm_path = os.path.join(base_dir, 'confusion_matrix.png')
    plot_confusion_matrix(y_test, y_pred, classes, cm_path)
    
    # Plot Training History if available
    history_path = os.path.join(processed_dir, 'history.pkl')
    if os.path.exists(history_path):
        with open(history_path, 'rb') as f:
            history = pickle.load(f)
        plot_history(history, os.path.join(base_dir, 'training_history.png'))

if __name__ == "__main__":
    main()
