import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Activity, Beaker, ShieldAlert, FileText, CheckCircle2 } from 'lucide-react';
import SymptomSelector from './components/SymptomSelector';
import Medical3DScene from './components/Medical3DScene';
import './index.css';

function App() {
  const [availableSymptoms, setAvailableSymptoms] = useState([]);
  const [selectedSymptoms, setSelectedSymptoms] = useState([]);
  const [selectedModel, setSelectedModel] = useState('RandomForest');
  const [predictionResult, setPredictionResult] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  // Fetch available symptoms on load
  useEffect(() => {
    const fetchSymptoms = async () => {
      try {
        const response = await axios.get('http://localhost:8000/api/symptoms');
        setAvailableSymptoms(response.data.symptoms);
      } catch (err) {
        console.error("Error fetching symptoms:", err);
        setError("Could not connect to the backend server. Please make sure the FastAPI server is running.");
      }
    };
    fetchSymptoms();
  }, []);

  const handlePredict = async () => {
    if (selectedSymptoms.length === 0) {
      setError("Please select at least one symptom.");
      return;
    }

    setIsLoading(true);
    setError(null);

    try {
      const response = await axios.post('http://localhost:8000/api/predict', {
        symptoms: selectedSymptoms,
        model_name: selectedModel
      });

      setPredictionResult(response.data);
    } catch (err) {
      console.error("Prediction error:", err);
      setError("An error occurred during prediction.");
    } finally {
      setIsLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedSymptoms([]);
    setPredictionResult(null);
    setError(null);
  };

  return (
    <div className="app-container">
      {/* 3D Background Layer */}
      <Medical3DScene
        prediction={predictionResult?.prediction}
        confidence={predictionResult?.confidence}
      />

      {/* UI Overlay */}
      <div className="ui-layer">

        {/* Left Panel - Inputs */}
        <div className="ui-panel glass-panel">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
            <Activity color="var(--primary)" size={28} />
            <h1 style={{ marginBottom: 0 }}>MedPredict Now</h1>
          </div>

          <p className="subtitle">
            Enter patient symptoms to predict the possibility of diseases using advanced machine learning.
          </p>

          {error && (
            <div style={{ padding: '0.8rem', background: 'rgba(255, 75, 75, 0.1)', border: '1px solid var(--danger)', borderRadius: '8px', color: '#ffaaaa', fontSize: '0.9rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <ShieldAlert size={16} />
                <span>{error}</span>
              </div>
            </div>
          )}

          <div className="form-group">
            <label>Machine Learning Algorithm</label>
            <div style={{ position: 'relative' }}>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                style={{ width: '100%', paddingLeft: '2.5rem', appearance: 'none' }}
              >
                <option value="RandomForest">Random Forest</option>
                <option value="SVM">Support Vector Machine (SVM)</option>
                <option value="LogisticRegression">Logistic Regression</option>
                <option value="XGBoost">XGBoost</option>
              </select>
              <Beaker size={18} style={{ position: 'absolute', left: '1rem', top: '0.8rem', color: 'var(--text-muted)' }} />
            </div>
          </div>

          <SymptomSelector
            availableSymptoms={availableSymptoms}
            selectedSymptoms={selectedSymptoms}
            onSelectionChange={setSelectedSymptoms}
          />

          <div style={{ display: 'flex', gap: '1rem', marginTop: 'auto', paddingTop: '1rem' }}>
            <button
              className="primary-btn"
              onClick={handlePredict}
              disabled={isLoading || selectedSymptoms.length === 0}
              style={{ flex: 2 }}
            >
              {isLoading ? 'Analyzing...' : 'Predict Disease'}
            </button>
            <button
              className="primary-btn"
              onClick={handleReset}
              style={{ flex: 1, background: 'rgba(255,255,255,0.1)', color: 'white' }}
            >
              Reset
            </button>
          </div>
        </div>

        {/* Right Panel - Results */}
        {predictionResult && (
          <div className="results-panel glass-panel" style={{ animation: 'fadeIn 0.5s ease-out' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <FileText color="var(--secondary)" size={24} />
              <h2>Diagnosis Results</h2>
            </div>

            <div className="prediction-card">
              <span className="subtitle">Primary Prediction</span>
              <h3>{predictionResult.prediction}</h3>

              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.9rem', marginTop: '1rem' }}>
                <span>Confidence Score</span>
                <span style={{ color: 'var(--primary)', fontWeight: 'bold' }}>
                  {(predictionResult.confidence * 100).toFixed(1)}%
                </span>
              </div>

              <div className="confidence-bar">
                <div
                  className="confidence-fill"
                  style={{ width: `${predictionResult.confidence * 100}%` }}
                ></div>
              </div>
            </div>

            <div style={{ marginTop: '1rem' }}>
              <h4 style={{ marginBottom: '0.8rem', fontSize: '0.95rem', color: 'var(--text-muted)' }}>Top Possibilities</h4>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                {predictionResult.top_predictions.map((pred, idx) => (
                  <div key={idx} className="top-prediction">
                    <span style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                      {idx === 0 && <CheckCircle2 size={14} color="var(--secondary)" />}
                      {pred.disease}
                    </span>
                    <span>{(pred.probability * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            </div>

            <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: 'auto', textAlign: 'center' }}>
              Disclaimer: This AI tool is for educational purposes and should not replace professional medical advice.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
