import React, { useState, useEffect, useRef } from 'react';
import { Search, X, Check } from 'lucide-react';

export default function SymptomSelector({ availableSymptoms, selectedSymptoms, onSelectionChange }) {
  const [searchTerm, setSearchTerm] = useState('');
  const [isOpen, setIsOpen] = useState(false);
  const wrapperRef = useRef(null);

  // Filter symptoms based on search term and already selected ones
  const filteredSymptoms = availableSymptoms.filter(symptom => 
    symptom.toLowerCase().includes(searchTerm.toLowerCase()) && 
    !selectedSymptoms.includes(symptom)
  );

  // Handle clicking outside to close the dropdown
  useEffect(() => {
    function handleClickOutside(event) {
      if (wrapperRef.current && !wrapperRef.current.contains(event.target)) {
        setIsOpen(false);
      }
    }
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const addSymptom = (symptom) => {
    onSelectionChange([...selectedSymptoms, symptom]);
    setSearchTerm('');
    // Keep it open to add more easily
    // setIsOpen(false);
  };

  const removeSymptom = (symptomToRemove) => {
    onSelectionChange(selectedSymptoms.filter(s => s !== symptomToRemove));
  };

  // Format symptom name for display (e.g. "skin_rash" -> "Skin rash")
  const formatSymptom = (str) => {
    return str.split('_').map(word => word.charAt(0).toUpperCase() + word.slice(1)).join(' ');
  };

  return (
    <div className="symptom-selector" ref={wrapperRef}>
      <div className="form-group" style={{ position: 'relative' }}>
        <label>Select Symptoms</label>
        
        <div style={{ position: 'relative' }}>
          <input
            type="text"
            placeholder="Search symptoms..."
            value={searchTerm}
            onChange={(e) => {
              setSearchTerm(e.target.value);
              setIsOpen(true);
            }}
            onFocus={() => setIsOpen(true)}
            style={{ width: '100%', paddingLeft: '2.5rem' }}
          />
          <Search size={18} style={{ position: 'absolute', left: '1rem', top: '0.8rem', color: 'var(--text-muted)' }} />
        </div>

        {isOpen && (searchTerm || filteredSymptoms.length > 0) && (
          <div className="search-results">
            {filteredSymptoms.length > 0 ? (
              filteredSymptoms.map((symptom, idx) => (
                <div 
                  key={idx} 
                  className="search-result-item"
                  onClick={() => addSymptom(symptom)}
                >
                  {formatSymptom(symptom)}
                </div>
              ))
            ) : (
              <div className="search-result-item" style={{ color: 'var(--text-muted)' }}>
                No matching symptoms found
              </div>
            )}
          </div>
        )}
      </div>

      {selectedSymptoms.length > 0 && (
        <div style={{ marginTop: '1rem' }}>
          <label style={{ fontSize: '0.8rem', marginBottom: '0.5rem', display: 'block' }}>Selected ({selectedSymptoms.length})</label>
          <div style={{ display: 'flex', flexWrap: 'wrap' }}>
            {selectedSymptoms.map(symptom => (
              <span key={symptom} className="symptom-tag">
                {formatSymptom(symptom)}
                <button onClick={() => removeSymptom(symptom)} aria-label={`Remove ${symptom}`}>
                  <X size={14} />
                </button>
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
