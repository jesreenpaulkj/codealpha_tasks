import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

def build_model(input_shape, num_classes):
    model = Sequential()
    
    # Block 1
    model.add(Conv1D(filters=64, kernel_size=5, padding='same', activation='relu', input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.3))
    
    # Block 2
    model.add(Conv1D(filters=128, kernel_size=5, padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.3))
    
    # Block 3
    model.add(Conv1D(filters=256, kernel_size=5, padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.3))

    # Dense layers
    model.add(Flatten())
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.4))
    model.add(Dense(num_classes, activation='softmax'))
    
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    processed_dir = os.path.join(base_dir, 'data', 'processed')
    
    # Load data
    try:
        X = np.load(os.path.join(processed_dir, 'X.npy'))
        y = np.load(os.path.join(processed_dir, 'y.npy'))
    except FileNotFoundError:
        print("Preprocessed data not found. Please run features.py first.")
        return

    # Encode labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    
    # Save label classes for inference later
    np.save(os.path.join(processed_dir, 'classes.npy'), encoder.classes_)

    # Reshape X for 1D CNN: (samples, timesteps/features, channels)
    X = np.expand_dims(X, axis=2)
    
    # Split data (80% train, 10% val, 10% test)
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y_encoded, test_size=0.1, random_state=42, stratify=y_encoded)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.1111, random_state=42, stratify=y_train_val)
    
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape}, y_val shape: {y_val.shape}")
    print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
    
    # Save test data for evaluate.py
    np.save(os.path.join(processed_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(processed_dir, 'y_test.npy'), y_test)
    
    # Build model
    num_classes = len(encoder.classes_)
    model = build_model(input_shape=(X.shape[1], 1), num_classes=num_classes)
    model.summary()
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        filepath=os.path.join(base_dir, 'best_model.keras'), 
        monitor='val_accuracy', 
        save_best_only=True, 
        mode='max', 
        verbose=1
    )
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )
    
    # Train
    print("Starting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=16,
        callbacks=[checkpoint, early_stopping]
    )
    
    # Save history for evaluate.py
    import pickle
    with open(os.path.join(processed_dir, 'history.pkl'), 'wb') as f:
        pickle.dump(history.history, f)
        
    print("Training completed. Best model saved as best_model.keras")

if __name__ == "__main__":
    main()
