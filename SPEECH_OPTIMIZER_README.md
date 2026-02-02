# 🎤 Speech-to-Text AI Prompt Optimizer

This module adds speech-to-text functionality with AI-powered prompt optimization to your existing fine-tuning system. It can transcribe speech, analyze intent, and optimize prompts for better efficiency.

## ✨ Features

- **Speech Recognition**: Convert speech to text using Google Speech Recognition
- **Intent Analysis**: AI-powered analysis of user intent using fine-tuned Qwen model
- **Prompt Optimization**: AI-powered prompt optimization using fine-tuned Phi model
- **GUI Interface**: User-friendly graphical interface for easy interaction
- **Continuous Recording**: Real-time speech processing mode
- **Fallback Mode**: Works even without trained models using rule-based optimization

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: On Windows, you might need to install PyAudio separately:
```bash
pip install pipwin
pipwin install pyaudio
```

### 2. Test the System

Run the standalone demo to test speech recognition:
```bash
python speech_optimizer_demo.py
```

### 3. Train Models (Optional)

For full AI-powered optimization, train the models first:
```bash
python fine_tuning.py
```

### 4. Use the Speech Optimizer

#### With GUI Interface:
```bash
python fine_tuning.py --speech-gui
```

#### Command Line Demo:
```bash
python fine_tuning.py --speech-demo
```

## 🎯 How It Works

### 1. Speech-to-Text Engine (`SpeechToTextEngine`)
- Uses Google Speech Recognition API
- Handles microphone input and audio processing
- Supports continuous recording mode
- Automatically adjusts for ambient noise

### 2. AI Prompt Optimizer (`AIPromptOptimizer`)
- **Intent Analysis**: Uses fine-tuned Qwen model to analyze user intent
- **Prompt Optimization**: Uses fine-tuned Phi model to optimize prompts
- **Fallback Mode**: Rule-based optimization when models aren't available

### 3. Speech-to-Text Optimizer (`SpeechToTextOptimizer`)
- Integrates speech recognition with AI optimization
- Provides both single-shot and continuous processing
- Handles errors gracefully with fallback mechanisms

### 4. GUI Interface (`SpeechOptimizerGUI`)
- User-friendly interface with recording controls
- Real-time display of transcribed text, intent analysis, and optimized prompts
- Support for both single recording and continuous mode

## 📋 Usage Examples

### Command Line Usage

```python
from fine_tuning import SpeechToTextOptimizer

# Initialize optimizer (works with or without trained models)
optimizer = SpeechToTextOptimizer(
    qwen_model_path="./models/qwen_reasoning_finetuned",  # Optional
    phi_model_path="./models/phi_optimization_finetuned"   # Optional
)

# Process speech input
result = optimizer.process_speech_input(duration=5)

if result["success"]:
    print(f"Transcribed: {result['transcribed_text']}")
    print(f"Intent: {result['intent_analysis']['intent']}")
    print(f"Optimized: {result['optimized_prompt']}")
```

### GUI Usage

```python
from fine_tuning import SpeechToTextOptimizer, SpeechOptimizerGUI

optimizer = SpeechToTextOptimizer()
gui = SpeechOptimizerGUI(optimizer)
gui.run()
```

## 🔧 Configuration

### Audio Settings
- **Default Duration**: 5 seconds for single recording
- **Continuous Mode**: 3-second chunks with 0.5s delay
- **Language**: English (en-US) - can be modified in code
- **Noise Adjustment**: Automatic ambient noise calibration

### AI Model Settings
- **Intent Analysis**: Uses fine-tuned Qwen2-1.5B model
- **Prompt Optimization**: Uses fine-tuned Phi-3.5-Mini model
- **Fallback Mode**: Rule-based optimization when models unavailable
- **Temperature**: 0.7 for generation diversity
- **Max Tokens**: 100 for responses

## 🛠️ Troubleshooting

### Common Issues

1. **Microphone Not Working**
   - Check microphone permissions
   - Test with system audio settings
   - Try different audio devices

2. **Speech Recognition Errors**
   - Ensure good internet connection (Google Speech API)
   - Speak clearly and avoid background noise
   - Check microphone volume levels

3. **PyAudio Installation Issues**
   - On Windows: Use `pipwin install pyaudio`
   - On macOS: Install portaudio first: `brew install portaudio`
   - On Linux: Install system dependencies: `sudo apt-get install portaudio19-dev`

4. **Model Loading Errors**
   - Ensure models are trained first: `python fine_tuning.py`
   - Check model paths in code
   - System will fallback to rule-based optimization

### Performance Tips

- **GPU Usage**: Models automatically use GPU if available
- **Memory Optimization**: Uses 4-bit quantization for memory efficiency
- **Batch Processing**: Continuous mode processes audio in chunks
- **Error Handling**: Graceful fallbacks ensure system always works

## 📊 Output Format

The system returns structured data:

```python
{
    "success": True,
    "transcribed_text": "Hello, could you help me write a Python script?",
    "intent_analysis": {
        "intent": "command",
        "confidence": 0.85,
        "reasoning": "User is requesting code generation"
    },
    "optimized_prompt": "Write a Python script"
}
```

## 🔮 Future Enhancements

- Support for multiple languages
- Custom wake word detection
- Integration with more speech recognition services
- Advanced audio preprocessing
- Real-time streaming optimization
- Voice command recognition

## 📝 License

This module extends the existing fine-tuning system and follows the same license terms.

---

**Ready to optimize your speech inputs with AI? Start with the demo script and explore the possibilities!** 🚀

