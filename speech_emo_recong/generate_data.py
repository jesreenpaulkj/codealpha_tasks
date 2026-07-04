import os
import numpy as np
import soundfile as sf

def generate_synthetic_audio(emotion, sample_rate=22050, duration=3.0):
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    if emotion == 'happy':
        # High pitch, varied
        freq = np.random.uniform(400, 600)
        signal = 0.5 * np.sin(2 * np.pi * freq * t) + 0.2 * np.sin(2 * np.pi * (freq * 2) * t)
    elif emotion == 'angry':
        # Loud, low pitch, noisy
        freq = np.random.uniform(150, 300)
        signal = 0.8 * np.sin(2 * np.pi * freq * t) + 0.4 * np.random.normal(0, 1, len(t))
    elif emotion == 'sad':
        # Low pitch, quiet
        freq = np.random.uniform(100, 200)
        signal = 0.3 * np.sin(2 * np.pi * freq * t)
    elif emotion == 'neutral':
        # Medium pitch, steady
        freq = np.random.uniform(250, 350)
        signal = 0.4 * np.sin(2 * np.pi * freq * t)
    else:
        signal = 0.1 * np.random.normal(0, 1, len(t))
        
    # Add a slight envelope to avoid clicks
    envelope = np.ones_like(t)
    envelope[:1000] = np.linspace(0, 1, 1000)
    envelope[-1000:] = np.linspace(1, 0, 1000)
    signal *= envelope
    
    # Clip to standard audio bounds
    signal = np.clip(signal, -1.0, 1.0)
    return signal

def main():
    np.random.seed(42)
    emotions = ['happy', 'angry', 'sad', 'neutral']
    num_samples_per_emotion = 25
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data', 'raw')
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.join(base_dir, 'data', 'processed'), exist_ok=True)
    
    for emotion in emotions:
        emotion_dir = os.path.join(data_dir, emotion)
        os.makedirs(emotion_dir, exist_ok=True)
        
        for i in range(num_samples_per_emotion):
            signal = generate_synthetic_audio(emotion)
            file_path = os.path.join(emotion_dir, f"{emotion}_{i:03d}.wav")
            sf.write(file_path, signal, 22050)
            
    print(f"Successfully generated {len(emotions) * num_samples_per_emotion} synthetic audio files in {data_dir}")

if __name__ == "__main__":
    main()
