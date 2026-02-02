#!/usr/bin/env python3
"""
Speech-to-Text AI Prompt Optimizer Demo

This script demonstrates the speech-to-text functionality with AI-powered prompt optimization.
It can work with or without the fine-tuned models (fallback mode available).

Usage:
    python speech_optimizer_demo.py
"""

import sys
import os
import logging
from typing import Dict, Any

# Add the current directory to the path to import from fine_tuning.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from fine_tuning import SpeechToTextOptimizer, SpeechOptimizerGUI
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure fine_tuning.py is in the same directory")
    sys.exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import speech_recognition as sr
        import pyaudio
        import tkinter as tk
        print("✅ All required dependencies are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install missing dependencies:")
        print("pip install speech_recognition pyaudio")
        return False

def test_microphone():
    """Test if microphone is available and working"""
    try:
        import speech_recognition as sr
        recognizer = sr.Recognizer()
        microphone = sr.Microphone()
        
        print("🎤 Testing microphone...")
        with microphone as source:
            recognizer.adjust_for_ambient_noise(source, duration=1)
        
        print("✅ Microphone is working")
        return True
    except Exception as e:
        print(f"❌ Microphone test failed: {e}")
        print("Please check your microphone and audio settings")
        return False

def run_command_line_demo():
    """Run a simple command-line demo"""
    print("\n🎤 Speech-to-Text AI Prompt Optimizer - Command Line Demo")
    print("=" * 60)
    
    # Initialize optimizer (without trained models for demo)
    optimizer = SpeechToTextOptimizer(qwen_model_path=None, phi_model_path=None)
    
    while True:
        print("\nOptions:")
        print("1. Record speech (5 seconds)")
        print("2. Record speech (10 seconds)")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            duration = 5
        elif choice == "2":
            duration = 10
        elif choice == "3":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1, 2, or 3.")
            continue
        
        print(f"\n🎤 Recording for {duration} seconds... Speak now!")
        
        try:
            result = optimizer.process_speech_input(duration=duration)
            
            if result["success"]:
                print(f"\n📝 Transcribed Text:")
                print(f"   {result['transcribed_text']}")
                
                print(f"\n🧠 Intent Analysis:")
                intent_data = result['intent_analysis']
                print(f"   Intent: {intent_data.get('intent', 'unknown')}")
                print(f"   Confidence: {intent_data.get('confidence', 0):.2f}")
                print(f"   Reasoning: {intent_data.get('reasoning', 'N/A')}")
                
                print(f"\n✨ Optimized Prompt:")
                print(f"   {result['optimized_prompt']}")
                
            else:
                print(f"\n❌ Error: {result['error']}")
                print("💡 Try speaking louder or check your microphone")
                
        except KeyboardInterrupt:
            print("\n⏹️ Recording interrupted by user")
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            logger.error(f"Error in command line demo: {e}")

def run_gui_demo():
    """Run the GUI demo"""
    print("\n🎤 Starting Speech-to-Text AI Prompt Optimizer GUI...")
    
    try:
        # Initialize optimizer (without trained models for demo)
        optimizer = SpeechToTextOptimizer(qwen_model_path=None, phi_model_path=None)
        
        # Create and run GUI
        gui = SpeechOptimizerGUI(optimizer)
        gui.run()
        
    except Exception as e:
        print(f"❌ Error starting GUI: {e}")
        logger.error(f"Error in GUI demo: {e}")

def main():
    """Main function"""
    print("🎤 Speech-to-Text AI Prompt Optimizer Demo")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        return
    
    # Test microphone
    if not test_microphone():
        print("\n💡 You can still run the demo, but speech recognition won't work properly")
    
    # Choose interface
    print("\nChoose interface:")
    print("1. Command Line Demo")
    print("2. GUI Demo")
    print("3. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            run_command_line_demo()
            break
        elif choice == "2":
            run_gui_demo()
            break
        elif choice == "3":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()
