import os
import librosa
import numpy as np
import pandas as pd

def extract_features(file_path, include_chroma=True, include_mel=True):
    try:
        # Load audio file (librosa automatically resamples to 22050 unless sr is None)
        # We enforce a fixed duration of 3 seconds or pad if shorter
        y, sr = librosa.load(file_path, duration=3.0, offset=0.0)
        
        # Pad with zeros if shorter than 3 seconds
        target_length = 3 * sr
        if len(y) < target_length:
            y = np.pad(y, (0, target_length - len(y)), mode='constant')

        features = []
        
        # Extract MFCC (40 coefficients)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        features.extend(mfcc_mean)
        features.extend(mfcc_std)

        # Extract Chroma STFT
        if include_chroma:
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            chroma_mean = np.mean(chroma, axis=1)
            chroma_std = np.std(chroma, axis=1)
            features.extend(chroma_mean)
            features.extend(chroma_std)

        # Extract Mel Spectrogram
        if include_mel:
            mel = librosa.feature.melspectrogram(y=y, sr=sr)
            mel_mean = np.mean(mel, axis=1)
            mel_std = np.std(mel, axis=1)
            features.extend(mel_mean)
            features.extend(mel_std)

        return np.array(features)

    except Exception as e:
        print(f"Error encountered while parsing file: {file_path}")
        print(e)
        return None

def process_dataset(data_dir, output_dir):
    emotions = ['happy', 'angry', 'sad', 'neutral']
    
    X = []
    y = []

    for emotion in emotions:
        emotion_dir = os.path.join(data_dir, emotion)
        if not os.path.isdir(emotion_dir):
            continue

        for filename in os.listdir(emotion_dir):
            if filename.endswith(".wav"):
                file_path = os.path.join(emotion_dir, filename)
                
                # Extract features
                feature_vector = extract_features(file_path)
                if feature_vector is not None:
                    X.append(feature_vector)
                    y.append(emotion)
                    
    X = np.array(X)
    y = np.array(y)

    print(f"Extracted features shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

    # Save to disk
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, 'X.npy'), X)
    np.save(os.path.join(output_dir, 'y.npy'), y)
    print(f"Saved X.npy and y.npy to {output_dir}")

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data', 'raw')
    output_dir = os.path.join(base_dir, 'data', 'processed')
    
    print("Starting feature extraction...")
    process_dataset(data_dir, output_dir)
    print("Feature extraction completed.")

if __name__ == "__main__":
    main()
