import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import './App.css';

// API base URL - change this for production
const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

function App() {
  // State management
  const [inputText, setInputText] = useState('');
  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [healthStatus, setHealthStatus] = useState(null);
  const [speechSupported, setSpeechSupported] = useState(false);

  // Speech recognition ref
  const recognitionRef = useRef(null);

  // Check speech recognition support and health on mount
  useEffect(() => {
    // Check if speech recognition is supported
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    setSpeechSupported(!!SpeechRecognition);

    if (SpeechRecognition) {
      const recognition = new SpeechRecognition();
      recognition.continuous = false;
      recognition.interimResults = false;
      recognition.lang = 'en-US';

      recognition.onresult = (event) => {
        const transcript = event.results[0][0].transcript;
        setInputText(transcript);
        setIsRecording(false);
      };

      recognition.onerror = (event) => {
        console.error('Speech recognition error:', event.error);
        setError(`Speech recognition error: ${event.error}`);
        setIsRecording(false);
      };

      recognition.onend = () => {
        setIsRecording(false);
      };

      recognitionRef.current = recognition;
    }

    // Check API health
    checkHealth();

    // Poll health every 30 seconds
    const healthInterval = setInterval(checkHealth, 30000);

    return () => {
      clearInterval(healthInterval);
      if (recognitionRef.current) {
        recognitionRef.current.abort();
      }
    };
  }, []);

  // Check API health
  const checkHealth = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/health`);
      setHealthStatus(response.data);
    } catch (err) {
      console.error('Health check failed:', err);
      setHealthStatus({ status: 'unreachable', models_loaded: false });
    }
  };

  // Toggle speech recording
  const toggleRecording = () => {
    if (!recognitionRef.current) {
      setError('Speech recognition not supported in this browser');
      return;
    }

    if (isRecording) {
      recognitionRef.current.stop();
      setIsRecording(false);
    } else {
      setError(null);
      setIsRecording(true);
      recognitionRef.current.start();
    }
  };

  // Optimize prompt
  const optimizePrompt = async () => {
    if (!inputText.trim()) {
      setError('Please enter or speak some text first');
      return;
    }

    setIsProcessing(true);
    setError(null);
    setResult(null);

    try {
      const response = await axios.post(`${API_BASE_URL}/optimize`, {
        text: inputText,
        source: isRecording ? 'speech' : 'text'
      });

      setResult(response.data);
    } catch (err) {
      console.error('Optimization error:', err);
      if (err.response) {
        setError(`Error: ${err.response.data.detail || err.response.statusText}`);
      } else if (err.request) {
        setError('Cannot connect to server. Make sure the backend is running.');
      } else {
        setError(`Error: ${err.message}`);
      }
    } finally {
      setIsProcessing(false);
    }
  };

  // Clear everything
  const clearAll = () => {
    setInputText('');
    setResult(null);
    setError(null);
  };

  // Copy to clipboard
  const copyToClipboard = (text) => {
    navigator.clipboard.writeText(text);
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>🤖 AI Prompt Optimizer</h1>
        <p className="subtitle">Reduce token usage while preserving meaning</p>

        {/* Health Status */}
        {healthStatus && (
          <div className={`health-status ${healthStatus.status}`}>
            <span className="status-indicator"></span>
            <span>
              {healthStatus.status === 'healthy' ? '✅ Models Ready' :
               healthStatus.status === 'initializing' ? '⏳ Initializing...' :
               healthStatus.status === 'unhealthy' ? '❌ Models Not Loaded' :
               '⚠️ Server Unreachable'}
            </span>
            {healthStatus.cuda_available && (
              <span className="gpu-status">🎮 GPU Enabled</span>
            )}
          </div>
        )}
      </header>

      <main className="App-main">
        {/* Input Section */}
        <div className="input-section">
          <div className="section-header">
            <h2>📝 Input Prompt</h2>
            {speechSupported && (
              <button
                className={`speech-button ${isRecording ? 'recording' : ''}`}
                onClick={toggleRecording}
                disabled={isProcessing}
                title={isRecording ? 'Stop recording' : 'Start recording'}
              >
                {isRecording ? '🔴 Recording...' : '🎤 Speak'}
              </button>
            )}
          </div>

          <textarea
            className="input-textarea"
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="Type or speak your prompt here... For example: 'Can you please explain to me in detail how neural networks work?'"
            rows={6}
            disabled={isRecording || isProcessing}
          />

          <div className="button-group">
            <button
              className="optimize-button"
              onClick={optimizePrompt}
              disabled={isProcessing || !inputText.trim() || healthStatus?.status !== 'healthy'}
            >
              {isProcessing ? '⏳ Processing...' : '✨ Optimize Prompt'}
            </button>
            <button
              className="clear-button"
              onClick={clearAll}
              disabled={isProcessing}
            >
              🗑️ Clear
            </button>
          </div>

          {!speechSupported && (
            <p className="warning">
              ⚠️ Speech recognition not supported in this browser. Try Chrome or Edge.
            </p>
          )}
        </div>

        {/* Error Display */}
        {error && (
          <div className="error-box">
            <strong>❌ Error:</strong> {error}
          </div>
        )}

        {/* Results Section */}
        {result && (
          <div className="results-section">
            {/* Intent Analysis */}
            <div className="result-card">
              <h2>🧠 Intent Analysis</h2>
              <div className="result-content">
                <div className="result-row">
                  <strong>Intent Type:</strong>
                  <span className="badge intent-badge">{result.intent_analysis.intent_type}</span>
                </div>
                <div className="result-row">
                  <strong>Confidence:</strong>
                  <span className="badge confidence-badge">
                    {(result.intent_analysis.confidence * 100).toFixed(1)}%
                  </span>
                </div>

                {result.intent_analysis.key_entities.length > 0 && (
                  <div className="result-row">
                    <strong>Key Entities:</strong>
                    <div className="tags">
                      {result.intent_analysis.key_entities.map((entity, idx) => (
                        <span key={idx} className="tag entity-tag">{entity}</span>
                      ))}
                    </div>
                  </div>
                )}

                {result.intent_analysis.essential_phrases.length > 0 && (
                  <div className="result-row">
                    <strong>Essential Phrases:</strong>
                    <div className="tags">
                      {result.intent_analysis.essential_phrases.map((phrase, idx) => (
                        <span key={idx} className="tag phrase-tag">{phrase}</span>
                      ))}
                    </div>
                  </div>
                )}

                {result.intent_analysis.redundant_content.length > 0 && (
                  <div className="result-row">
                    <strong>Redundant Content:</strong>
                    <div className="tags">
                      {result.intent_analysis.redundant_content.map((content, idx) => (
                        <span key={idx} className="tag redundant-tag">{content}</span>
                      ))}
                    </div>
                  </div>
                )}

                {result.intent_analysis.reasoning_chain.length > 0 && (
                  <details className="reasoning-details">
                    <summary>🔍 View Reasoning Chain</summary>
                    <ol className="reasoning-list">
                      {result.intent_analysis.reasoning_chain.map((step, idx) => (
                        <li key={idx}>{step}</li>
                      ))}
                    </ol>
                  </details>
                )}
              </div>
            </div>

            {/* Optimization Result */}
            <div className="result-card">
              <h2>✨ Optimization Result</h2>
              <div className="result-content">
                <div className="prompt-comparison">
                  <div className="prompt-box original">
                    <div className="prompt-header">
                      <strong>Original Prompt</strong>
                      <button
                        className="copy-button"
                        onClick={() => copyToClipboard(result.optimization_result.original_prompt)}
                        title="Copy to clipboard"
                      >
                        📋
                      </button>
                    </div>
                    <p>{result.optimization_result.original_prompt}</p>
                  </div>

                  <div className="arrow">→</div>

                  <div className="prompt-box optimized">
                    <div className="prompt-header">
                      <strong>Optimized Prompt</strong>
                      <button
                        className="copy-button"
                        onClick={() => copyToClipboard(result.optimization_result.optimized_prompt)}
                        title="Copy to clipboard"
                      >
                        📋
                      </button>
                    </div>
                    <p>{result.optimization_result.optimized_prompt}</p>
                  </div>
                </div>

                <div className="metrics-grid">
                  <div className="metric-card">
                    <div className="metric-value">
                      {result.optimization_result.token_reduction}
                    </div>
                    <div className="metric-label">Tokens Saved</div>
                  </div>

                  <div className="metric-card">
                    <div className="metric-value reduction">
                      {result.optimization_result.reduction_percentage.toFixed(1)}%
                    </div>
                    <div className="metric-label">Reduction</div>
                  </div>

                  <div className="metric-card">
                    <div className="metric-value quality">
                      {(result.optimization_result.quality_score * 100).toFixed(0)}%
                    </div>
                    <div className="metric-label">Quality Score</div>
                  </div>

                  <div className="metric-card">
                    <div className="metric-value">
                      {result.processing_time_seconds.toFixed(2)}s
                    </div>
                    <div className="metric-label">Processing Time</div>
                  </div>
                </div>

                <div className="result-row">
                  <strong>Strategy:</strong>
                  <span className="badge strategy-badge">
                    {result.optimization_result.optimization_strategy}
                  </span>
                </div>
              </div>
            </div>
          </div>
        )}
      </main>

      <footer className="App-footer">
        <p>Powered by Qwen2-1.5B + Phi-3.5-Mini | Sequential GPU Loading</p>
      </footer>
    </div>
  );
}

export default App;
