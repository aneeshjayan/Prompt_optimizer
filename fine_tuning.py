import torch
import json
import logging
import pyaudio
import threading
import time
import speech_recognition as sr
import tkinter as tk
from tkinter import ttk, scrolledtext
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer, DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from datasets import Dataset, load_dataset
from typing import List, Dict, Any
import numpy as np
from dataclasses import dataclass
import os
import wave
import shutil

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class FineTuningConfig:
    model_name: str
    output_dir: str
    dataset_name: str
    max_length: int = 512
    batch_size: int = 2  # Reduced for memory efficiency
    learning_rate: float = 2e-4
    num_epochs: int = 1  # Reduced for faster training
    lora_r: int = 8      # Reduced for memory efficiency
    lora_alpha: int = 16 # Reduced for memory efficiency
    lora_dropout: float = 0.1
    gradient_accumulation_steps: int = 4  # Compensate for smaller batch size

class DatasetProcessor:
    """Process various datasets for fine-tuning"""
    
    @staticmethod
    def process_alpaca_dataset(dataset_size: int = 200) -> Dataset:
        """Process Alpaca dataset for instruction following - reduced size for faster training"""
        logger.info(f"Loading Alpaca dataset (reduced size: {dataset_size})...")
        
        # Load dataset with reduced size
        dataset = load_dataset("tatsu-lab/alpaca", split=f"train[:{dataset_size}]")
        
        def format_alpaca_prompt(example):
            instruction = example["instruction"]
            input_text = example.get("input", "")
            output = example["output"]
            
            if input_text:
                prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
            else:
                prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
            
            return {"text": prompt}
        
        formatted_dataset = dataset.map(format_alpaca_prompt)
        return formatted_dataset
    
    @staticmethod
    def process_openorca_dataset(dataset_size: int = 100) -> Dataset:
        """Process OpenOrca dataset for reasoning tasks - reduced size for faster training"""
        logger.info(f"Loading OpenOrca dataset (reduced size: {dataset_size})...")
        
        try:
            dataset = load_dataset("Open-Orca/OpenOrca", split=f"train[:{dataset_size}]")
        except:
            # Fallback to an even smaller subset
            logger.warning("Using minimal OpenOrca subset")
            dataset = load_dataset("Open-Orca/OpenOrca", split=f"train[:50]")
        
        def format_orca_prompt(example):
            system_message = example.get("system_message", "")
            question = example["question"]
            response = example["response"]
            
            if system_message:
                prompt = f"System: {system_message}\n\nUser: {question}\n\nAssistant: {response}"
            else:
                prompt = f"User: {question}\n\nAssistant: {response}"
            
            return {"text": prompt}
        
        formatted_dataset = dataset.map(format_orca_prompt)
        return formatted_dataset
    
    @staticmethod
    def create_intent_analysis_dataset(dataset_size: int = 200) -> Dataset:
        """Load Alpaca dataset and format for intent analysis training"""
        logger.info(f"Loading Alpaca dataset for intent analysis (size: {dataset_size})...")
        
        # Reuse Alpaca but format it as an analysis task
        dataset = load_dataset("tatsu-lab/alpaca", split=f"train[:{dataset_size}]")
        
        def format_intent_prompt(example):
            user_input = example["instruction"]
            if example.get("input"):
                user_input += f" {example['input']}"
            
            # Use the output as the 'analysis' to teach the model to respond to analysis prompts
            analysis = example["output"]
            
            prompt = f"Analyze the following user input for intent:\n\nInput: {user_input}\n\nAnalysis: {analysis}"
            return {"text": prompt}
        
        formatted_dataset = dataset.map(format_intent_prompt)
        return formatted_dataset
    
    @staticmethod
    def create_prompt_optimization_dataset(dataset_size: int = 200) -> Dataset:
        """Load SAMSum dataset for prompt optimization (summarization) training"""
        logger.info(f"Loading SAMSum dataset for prompt optimization (size: {dataset_size})...")
        
        # SAMSum contains 'dialogue' (verbose) and 'summary' (concise) pairs
        # This is excellent for training the model to optimize/compress prompts
        try:
            dataset = load_dataset("samsum", split=f"train[:{dataset_size}]")
        except Exception as e:
            logger.warning(f"Could not load samsum: {e}. Falling back to Alpaca.")
            dataset = load_dataset("tatsu-lab/alpaca", split=f"train[:{dataset_size}]")
            # Fallback formatting
            return dataset.map(lambda x: {"text": f"Optimize: {x['instruction']}\n\nResult: {x['output']}"})

        def format_optimization_prompt(example):
            original = example["dialogue"]
            optimized = example["summary"]
            
            prompt = f"Optimize this prompt for token efficiency:\n\nOriginal: {original}\n\nOptimized: {optimized}"
            return {"text": prompt}
        
        formatted_dataset = dataset.map(format_optimization_prompt)
        return formatted_dataset

class ModelFineTuner:
    """Fine-tune models using LoRA"""
    
    def __init__(self, config: FineTuningConfig):
        self.config = config
        self.tokenizer = None
        self.model = None
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            logger.info(f"Using GPU device: {self.device}")
        else:
            raise RuntimeError("CUDA is not available. Please ensure you have a GPU and PyTorch with CUDA support installed.")
    
    def setup_model_and_tokenizer(self):
        """Setup model and tokenizer with LoRA configuration"""
        logger.info(f"Loading model: {self.config.model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Configure 4-bit quantization for memory efficiency
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        # Load model with quantization (GPU only)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            quantization_config=quantization_config,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            device_map="auto"
        )
        
        # Prepare model for k-bit training (GPU required)
        self.model = prepare_model_for_kbit_training(self.model)
        logger.info(f"Model loaded with 4-bit quantization - significant VRAM savings achieved")
        
        # Setup LoRA configuration
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # Common attention modules
            bias="none",
        )
        
        # Apply LoRA to model
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
    
    def preprocess_dataset(self, dataset: Dataset) -> Dataset:
        """Tokenize and preprocess the dataset"""
        logger.info("Preprocessing dataset...")
        
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=self.config.max_length,
                return_tensors="pt"
            )
        
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names
        )
        
        return tokenized_dataset
    
    def fine_tune(self, dataset: Dataset) -> str:
        """Fine-tune the model on the given dataset"""
        logger.info("Starting fine-tuning...")
        
        # Manually clear output directory to avoid overwrite errors
        if os.path.exists(self.config.output_dir):
            logger.info(f"Clearing existing output directory: {self.config.output_dir}")
            shutil.rmtree(self.config.output_dir, ignore_errors=True)
        
        # Preprocess dataset
        tokenized_dataset = self.preprocess_dataset(dataset)
        
        # Split dataset
        train_size = int(0.9 * len(tokenized_dataset))
        train_dataset = tokenized_dataset.select(range(train_size))
        eval_dataset = tokenized_dataset.select(range(train_size, len(tokenized_dataset)))
        
        # Training arguments optimized for memory efficiency
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            gradient_accumulation_steps=getattr(self.config, 'gradient_accumulation_steps', 4),
            warmup_steps=20,  # Reduced warmup steps
            learning_rate=self.config.learning_rate,
            logging_steps=5,   # More frequent logging for shorter training
            eval_steps=20,     # More frequent evaluation
            save_steps=20,     # Must be multiple of eval_steps
            eval_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to="none",  # Disable wandb/tensorboard
            dataloader_pin_memory=False,
            fp16=True if self.device.type == "cuda" else False,  # Enable mixed precision only on GPU
            use_cpu=True if self.device.type == "cpu" else False,
            dataloader_num_workers=0,  # Reduce CPU overhead
            remove_unused_columns=False,
            max_steps=-1,
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
        )
        
        # Fine-tune
        trainer.train()
        
        # Save model
        trainer.save_model()
        self.tokenizer.save_pretrained(self.config.output_dir)
        
        logger.info(f"Fine-tuning completed. Model saved to {self.config.output_dir}")
        return self.config.output_dir

class PromptOptimizationTrainer:
    """Main class for training both models"""
    
    def __init__(self):
        self.processor = DatasetProcessor()
    
    async def train_qwen_reasoning_model(self) -> str:
        """Train Qwen2-1.5B model for intent analysis and reasoning - optimized for 6GB VRAM"""
        logger.info("Training Qwen2-1.5B model for intent reasoning (memory optimized)...")
        
        config = FineTuningConfig(
            model_name="Qwen/Qwen2-1.5B-Instruct",
            output_dir="./models/qwen_reasoning_finetuned",
            dataset_name="intent_analysis",
            batch_size=1,  # Very small batch size for 1.5B model on limited VRAM
            num_epochs=1,  # Reduced for faster training
            gradient_accumulation_steps=8  # Compensate for smaller batch size
        )
        
        # Create combined dataset with reduced sizes
        intent_dataset = self.processor.create_intent_analysis_dataset(dataset_size=100)
        orca_dataset = self.processor.process_openorca_dataset(50)  # Reduced size
        
        # Combine datasets
        combined_texts = []
        combined_texts.extend([example["text"] for example in intent_dataset])
        combined_texts.extend([example["text"] for example in orca_dataset])
        
        logger.info(f"Total training examples: {len(combined_texts)} (reduced for faster training)")
        
        combined_dataset = Dataset.from_dict({"text": combined_texts})
        
        # Fine-tune
        trainer = ModelFineTuner(config)
        trainer.setup_model_and_tokenizer()
        model_path = trainer.fine_tune(combined_dataset)
        
        return model_path
    
    async def train_phi_optimization_model(self) -> str:
        """Train Phi-3.5-Mini model for prompt optimization - optimized for 6GB VRAM"""
        logger.info("Training Phi-3.5-Mini model for prompt optimization (memory optimized)...")
        
        config = FineTuningConfig(
            model_name="microsoft/Phi-3.5-mini-instruct",
            output_dir="./models/phi_optimization_finetuned",
            dataset_name="prompt_optimization",
            batch_size=1,  # Small batch size for 3.8B model on limited VRAM
            num_epochs=1,  # Reduced for faster training
            gradient_accumulation_steps=8  # Compensate for smaller batch size
        )
        
        # Create combined dataset with reduced sizes
        optimization_dataset = self.processor.create_prompt_optimization_dataset(dataset_size=100)
        alpaca_dataset = self.processor.process_alpaca_dataset(100)  # Reduced size
        
        logger.info(f"Using reduced dataset sizes for faster training on 6GB VRAM constraint")
        
        # Combine datasets
        combined_texts = []
        combined_texts.extend([example["text"] for example in optimization_dataset])
        combined_texts.extend([example["text"] for example in alpaca_dataset])
        
        combined_dataset = Dataset.from_dict({"text": combined_texts})
        
        # Fine-tune
        trainer = ModelFineTuner(config)
        trainer.setup_model_and_tokenizer()
        model_path = trainer.fine_tune(combined_dataset)
        
        return model_path
    
    async def train_both_models(self):
        """Train both models sequentially"""
        logger.info("Starting training pipeline for both models...")
        
        try:
            # Train Qwen reasoning model
            qwen_path = await self.train_qwen_reasoning_model()
            logger.info(f"Qwen model training completed: {qwen_path}")
            
            # Train Phi optimization model
            phi_path = await self.train_phi_optimization_model()
            logger.info(f"Phi model training completed: {phi_path}")
            
            return {
                "qwen_model_path": qwen_path,
                "phi_model_path": phi_path,
                "training_status": "completed"
            }
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise

class SpeechToTextEngine:
    """Speech-to-text engine using Google Speech Recognition"""
    
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.is_recording = False
        
        # Adjust for ambient noise
        logger.info("Adjusting for ambient noise...")
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
    
    def record_audio(self, duration: int = 5) -> str:
        """Record audio for specified duration and return transcribed text"""
        try:
            logger.info(f"Recording audio for {duration} seconds...")
            with self.microphone as source:
                # Record audio
                audio = self.recognizer.listen(source, timeout=duration, phrase_time_limit=duration)
            
            logger.info("Transcribing audio...")
            # Transcribe audio using Google Speech Recognition
            text = self.recognizer.recognize_google(audio, language='en-US')
            logger.info(f"Transcribed text: {text}")
            return text
            
        except sr.WaitTimeoutError:
            logger.warning("No speech detected within timeout period")
            return ""
        except sr.UnknownValueError:
            logger.warning("Could not understand audio")
            return ""
        except sr.RequestError as e:
            logger.error(f"Could not request results from speech recognition service: {e}")
            return ""
        except Exception as e:
            logger.error(f"Error during speech recognition: {e}")
            return ""
    
    def continuous_recording(self, callback_func, stop_event):
        """Continuously record and transcribe audio until stop event is set"""
        self.is_recording = True
        logger.info("Starting continuous recording...")
        
        while not stop_event.is_set() and self.is_recording:
            try:
                text = self.record_audio(duration=3)  # 3-second chunks
                if text:
                    callback_func(text)
                time.sleep(0.5)  # Small delay between recordings
            except Exception as e:
                logger.error(f"Error in continuous recording: {e}")
                time.sleep(1)
        
        logger.info("Continuous recording stopped")

class AIPromptOptimizer:
    """AI-powered prompt optimizer using fine-tuned models"""
    
    def __init__(self, qwen_model_path: str = None, phi_model_path: str = None):
        self.qwen_model = None
        self.phi_model = None
        self.qwen_tokenizer = None
        self.phi_tokenizer = None
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
            logger.warning("CUDA is not available. Using CPU for inference.")
        
        # Load models if paths are provided
        if qwen_model_path and os.path.exists(qwen_model_path):
            self.load_qwen_model(qwen_model_path)
        if phi_model_path and os.path.exists(phi_model_path):
            self.load_phi_model(phi_model_path)
    
    # Note: The AIPromptOptimizer class is not directly used in the fine-tuning process itself,
    # but rather for the `SpeechToTextOptimizer` which can use the fine-tuned models.
    def load_qwen_model(self, model_path: str):
        """Load the fine-tuned Qwen model for intent analysis"""
        try:
            logger.info(f"Loading Qwen model from {model_path}")
            self.qwen_tokenizer = AutoTokenizer.from_pretrained(model_path)
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            device_map = "auto" if self.device.type == "cuda" else None
            self.qwen_model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=dtype,
                device_map=device_map
            )
            logger.info("Qwen model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Qwen model: {e}")
    
    def load_phi_model(self, model_path: str):
        """Load the fine-tuned Phi model for prompt optimization"""
        try:
            logger.info(f"Loading Phi model from {model_path}")
            self.phi_tokenizer = AutoTokenizer.from_pretrained(model_path)
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            device_map = "auto" if self.device.type == "cuda" else None
            self.phi_model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=dtype,
                device_map=device_map
            )
            logger.info("Phi model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Phi model: {e}")
    
    def analyze_intent(self, text: str) -> Dict[str, Any]:
        """Analyze the intent of the given text using Qwen model"""
        if not self.qwen_model or not self.qwen_tokenizer:
            logger.warning("Qwen model not loaded, using fallback analysis")
            return self._fallback_intent_analysis(text)
        
        try:
            prompt = f"Analyze the following user input for intent:\n\nInput: {text}\n\nAnalysis:"
            
            inputs = self.qwen_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.qwen_model.generate(
                    **inputs,
                    max_new_tokens=100,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.qwen_tokenizer.eos_token_id
                )
            
            response = self.qwen_tokenizer.decode(outputs[0], skip_special_tokens=True)
            analysis = response.split("Analysis:")[-1].strip()
            
            return self._parse_intent_analysis(analysis)
            
        except Exception as e:
            logger.error(f"Error in intent analysis: {e}")
            return self._fallback_intent_analysis(text)
    
    def _parse_intent_analysis(self, analysis: str) -> Dict[str, Any]:
        """Parse the intent analysis output from the model"""
        try:
            # Extract intent and confidence from the analysis
            lines = analysis.split('\n')
            intent = "general"
            confidence = 0.5
            reasoning = analysis
            
            for line in lines:
                if line.startswith("Intent:"):
                    intent = line.split("Intent:")[-1].strip()
                elif line.startswith("Confidence:"):
                    try:
                        confidence = float(line.split("Confidence:")[-1].strip())
                    except:
                        confidence = 0.5
            
            return {
                "intent": intent,
                "confidence": confidence,
                "reasoning": reasoning
            }
        except Exception as e:
            logger.error(f"Error parsing intent analysis: {e}")
            return {
                "intent": "general",
                "confidence": 0.5,
                "reasoning": "Failed to parse analysis"
            }
    
    def optimize_prompt(self, text: str) -> str:
        """Optimize the given prompt using Phi model"""
        if not self.phi_model or not self.phi_tokenizer:
            logger.warning("Phi model not loaded, using fallback optimization")
            return self._fallback_optimization(text)
        
        try:
            prompt = f"Optimize this prompt for token efficiency:\n\nOriginal: {text}\n\nOptimized:"
            
            inputs = self.phi_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.phi_model.generate(
                    **inputs,
                    max_new_tokens=100,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.phi_tokenizer.eos_token_id
                )
            
            response = self.phi_tokenizer.decode(outputs[0], skip_special_tokens=True)
            optimized = response.split("Optimized:")[-1].strip()
            
            return optimized if optimized else text
            
        except Exception as e:
            logger.error(f"Error in prompt optimization: {e}")
            return self._fallback_optimization(text)
    
    def _fallback_intent_analysis(self, text: str) -> Dict[str, Any]:
        """Fallback intent analysis using simple rules"""
        text_lower = text.lower()
        
        # Simple keyword-based intent detection
        if any(word in text_lower for word in ['what', 'how', 'why', 'when', 'where', 'explain']):
            intent = "question"
            confidence = 0.8
        elif any(word in text_lower for word in ['write', 'create', 'generate', 'make']):
            intent = "command"
            confidence = 0.8
        elif any(word in text_lower for word in ['hello', 'hi', 'hey', 'how are you']):
            intent = "conversation"
            confidence = 0.9
        else:
            intent = "general"
            confidence = 0.6
        
        return {
            "intent": intent,
            "confidence": confidence,
            "reasoning": f"Fallback analysis based on keywords"
        }
    
    def _fallback_optimization(self, text: str) -> str:
        """Fallback prompt optimization using simple rules"""
        # Remove common filler words
        filler_words = ['um', 'uh', 'like', 'you know', 'so', 'well', 'actually', 'basically']
        optimized = text
        
        for filler in filler_words:
            optimized = optimized.replace(f" {filler} ", " ")
            optimized = optimized.replace(f" {filler},", ",")
            optimized = optimized.replace(f", {filler} ", " ")
        
        # Remove redundant phrases
        redundant_phrases = [
            'i was wondering if you could',
            'could you please',
            'i would really appreciate it if',
            'if it\'s not too much trouble'
        ]
        
        for phrase in redundant_phrases:
            optimized = optimized.replace(phrase, "").strip()
        
        return optimized.strip()

class SpeechToTextOptimizer:
    """Main class that integrates speech-to-text with AI prompt optimization"""
    
    def __init__(self, qwen_model_path: str = None, phi_model_path: str = None):
        self.speech_engine = SpeechToTextEngine()
        self.ai_optimizer = AIPromptOptimizer(qwen_model_path, phi_model_path)
        self.is_recording = False
        self.stop_event = threading.Event()
    
    def process_speech_input(self, duration: int = 5) -> Dict[str, Any]:
        """Record speech, transcribe, analyze intent, and optimize prompt"""
        logger.info("Processing speech input...")
        
        # Step 1: Record and transcribe speech
        transcribed_text = self.speech_engine.record_audio(duration)
        if not transcribed_text:
            return {
                "success": False,
                "error": "No speech detected or transcription failed",
                "transcribed_text": "",
                "intent_analysis": {},
                "optimized_prompt": ""
            }
        
        # Step 2: Analyze intent
        intent_analysis = self.ai_optimizer.analyze_intent(transcribed_text)
        
        # Step 3: Optimize prompt
        optimized_prompt = self.ai_optimizer.optimize_prompt(transcribed_text)
        
        return {
            "success": True,
            "transcribed_text": transcribed_text,
            "intent_analysis": intent_analysis,
            "optimized_prompt": optimized_prompt
        }
    
    def start_continuous_mode(self, callback_func):
        """Start continuous speech-to-text optimization"""
        if self.is_recording:
            logger.warning("Already recording")
            return
        
        self.is_recording = True
        self.stop_event.clear()
        
        def process_callback(text):
            # Analyze intent and optimize
            intent_analysis = self.ai_optimizer.analyze_intent(text)
            optimized_prompt = self.ai_optimizer.optimize_prompt(text)
            
            result = {
                "transcribed_text": text,
                "intent_analysis": intent_analysis,
                "optimized_prompt": optimized_prompt
            }
            
            callback_func(result)
        
        # Start continuous recording in a separate thread
        recording_thread = threading.Thread(
            target=self.speech_engine.continuous_recording,
            args=(process_callback, self.stop_event)
        )
        recording_thread.daemon = True
        recording_thread.start()
        
        logger.info("Continuous speech-to-text optimization started")
    
    def stop_continuous_mode(self):
        """Stop continuous speech-to-text optimization"""
        if not self.is_recording:
            return
        
        self.is_recording = False
        self.stop_event.set()
        logger.info("Continuous speech-to-text optimization stopped")

class SpeechOptimizerGUI:
    """Simple GUI for speech-to-text optimization"""
    
    def __init__(self, optimizer: SpeechToTextOptimizer):
        self.optimizer = optimizer
        self.root = tk.Tk()
        self.setup_gui()
    
    def setup_gui(self):
        """Setup the GUI interface"""
        self.root.title("AI-Powered Speech-to-Text Prompt Optimizer")
        self.root.geometry("800x600")
        
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = ttk.Label(main_frame, text="🎤 AI Speech-to-Text Prompt Optimizer", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Control buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=1, column=0, columnspan=2, pady=(0, 20))
        
        self.record_button = ttk.Button(button_frame, text="🎤 Record (5s)", 
                                       command=self.record_speech)
        self.record_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.continuous_button = ttk.Button(button_frame, text="🔄 Start Continuous", 
                                           command=self.toggle_continuous)
        self.continuous_button.pack(side=tk.LEFT, padx=(0, 10))
        
        # Text areas
        ttk.Label(main_frame, text="📝 Transcribed Text:", font=("Arial", 12, "bold")).grid(
            row=2, column=0, sticky=tk.W, pady=(0, 5))
        self.transcribed_text = scrolledtext.ScrolledText(main_frame, height=4, width=80)
        self.transcribed_text.grid(row=3, column=0, columnspan=2, pady=(0, 10))
        
        ttk.Label(main_frame, text="🧠 Intent Analysis:", font=("Arial", 12, "bold")).grid(
            row=4, column=0, sticky=tk.W, pady=(0, 5))
        self.intent_text = scrolledtext.ScrolledText(main_frame, height=3, width=80)
        self.intent_text.grid(row=5, column=0, columnspan=2, pady=(0, 10))
        
        ttk.Label(main_frame, text="✨ Optimized Prompt:", font=("Arial", 12, "bold")).grid(
            row=6, column=0, sticky=tk.W, pady=(0, 5))
        self.optimized_text = scrolledtext.ScrolledText(main_frame, height=4, width=80)
        self.optimized_text.grid(row=7, column=0, columnspan=2, pady=(0, 10))
        
        # Status
        self.status_label = ttk.Label(main_frame, text="Ready to record", 
                                     foreground="green")
        self.status_label.grid(row=8, column=0, columnspan=2, pady=(10, 0))
    
    def record_speech(self):
        """Record speech for 5 seconds"""
        self.status_label.config(text="🎤 Recording... (5 seconds)", foreground="blue")
        self.root.update()
        
        try:
            result = self.optimizer.process_speech_input(duration=5)
            
            if result["success"]:
                self.transcribed_text.delete(1.0, tk.END)
                self.transcribed_text.insert(1.0, result["transcribed_text"])
                
                self.intent_text.delete(1.0, tk.END)
                intent_info = f"Intent: {result['intent_analysis'].get('intent', 'unknown')}\n"
                intent_info += f"Confidence: {result['intent_analysis'].get('confidence', 0):.2f}\n"
                intent_info += f"Reasoning: {result['intent_analysis'].get('reasoning', 'N/A')}"
                self.intent_text.insert(1.0, intent_info)
                
                self.optimized_text.delete(1.0, tk.END)
                self.optimized_text.insert(1.0, result["optimized_prompt"])
                
                self.status_label.config(text="✅ Processing completed", foreground="green")
            else:
                self.status_label.config(text=f"❌ Error: {result['error']}", foreground="red")
                
        except Exception as e:
            self.status_label.config(text=f"❌ Error: {str(e)}", foreground="red")
            logger.error(f"Error in record_speech: {e}")
        
        self.root.update()
    
    def toggle_continuous(self):
        """Toggle continuous recording mode"""
        if not self.optimizer.is_recording:
            self.optimizer.start_continuous_mode(self.process_continuous_result)
            self.continuous_button.config(text="⏹️ Stop Continuous")
            self.status_label.config(text="🔄 Continuous recording active", foreground="blue")
        else:
            self.optimizer.stop_continuous_mode()
            self.continuous_button.config(text="🔄 Start Continuous")
            self.status_label.config(text="⏹️ Continuous recording stopped", foreground="orange")
    
    def process_continuous_result(self, result):
        """Process result from continuous recording"""
        try:
            self.transcribed_text.delete(1.0, tk.END)
            self.transcribed_text.insert(1.0, result["transcribed_text"])
            
            self.intent_text.delete(1.0, tk.END)
            intent_info = f"Intent: {result['intent_analysis'].get('intent', 'unknown')}\n"
            intent_info += f"Confidence: {result['intent_analysis'].get('confidence', 0):.2f}\n"
            intent_info += f"Reasoning: {result['intent_analysis'].get('reasoning', 'N/A')}"
            self.intent_text.insert(1.0, intent_info)
            
            self.optimized_text.delete(1.0, tk.END)
            self.optimized_text.insert(1.0, result["optimized_prompt"])
            
            self.status_label.config(text="🔄 Continuous processing...", foreground="blue")
            
        except Exception as e:
            logger.error(f"Error processing continuous result: {e}")
    
    def run(self):
        """Run the GUI"""
        self.root.mainloop()

# Example usage
async def main():
    """Main function for training"""
    trainer = PromptOptimizationTrainer()
    
    # Train both models
    results = await trainer.train_both_models()
    
    print("\n" + "="*50)
    print("TRAINING COMPLETED")
    print("="*50)
    print(f"Qwen Model: {results['qwen_model_path']}")
    print(f"Phi Model: {results['phi_model_path']}")
    print(f"Status: {results['training_status']}")

def run_speech_optimizer():
    """Run the speech-to-text optimizer with GUI"""
    try:
        # Initialize the optimizer with trained models
        optimizer = SpeechToTextOptimizer(
            qwen_model_path="./models/qwen_reasoning_finetuned",
            phi_model_path="./models/phi_optimization_finetuned"
        )
        
        # Create and run GUI
        gui = SpeechOptimizerGUI(optimizer)
        gui.run()
        
    except Exception as e:
        logger.error(f"Error running speech optimizer: {e}")
        print(f"Error: {e}")
        print("Make sure you have trained the models first by running the training script.")

def demo_speech_optimizer():
    """Demo the speech optimizer without GUI (command line)"""
    try:
        optimizer = SpeechToTextOptimizer(
            qwen_model_path="./models/qwen_reasoning_finetuned",
            phi_model_path="./models/phi_optimization_finetuned"
        )
        
        print("\n🎤 AI Speech-to-Text Prompt Optimizer Demo")
        print("=" * 50)
        print("Recording for 5 seconds... Speak now!")
        
        result = optimizer.process_speech_input(duration=5)
        
        if result["success"]:
            print(f"\n📝 Transcribed Text: {result['transcribed_text']}")
            print(f"\n🧠 Intent Analysis: {result['intent_analysis']}")
            print(f"\n✨ Optimized Prompt: {result['optimized_prompt']}")
        else:
            print(f"\n❌ Error: {result['error']}")
            
    except Exception as e:
        logger.error(f"Error in demo: {e}")
        print(f"Error: {e}")

async def train_phi_only():
    """Train only Phi model (Qwen already completed)"""
    trainer = PromptOptimizationTrainer()
    
    print("\n" + "🔄"*20)
    print("🎯 TRAINING PHI-3.5-MINI MODEL ONLY")
    print("🔄"*20)
    print("ℹ️  Qwen model training already completed")
    print("⚡ Starting Phi optimization model training...")
    
    try:
        # Train only Phi model
        phi_path = await trainer.train_phi_optimization_model()
        
        print("\n" + "✅"*20)
        print("🎉 PHI MODEL TRAINING COMPLETED!")
        print("✅"*20)
        print(f"🔧 Phi Model Path: {phi_path}")
        print(f"📊 Status: Training successful")
        print(f"💾 Model saved and ready to use")
        print("\n🚀 You can now run 'python main.py' to test the system!")
        
        return phi_path
        
    except Exception as e:
        print(f"\n❌ PHI MODEL TRAINING FAILED: {e}")
        print("💡 Check your GPU memory and try reducing batch size further")
        raise

if __name__ == "__main__":
    import asyncio
    import sys
    
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "--phi-only":
            print("🎯 Starting Phi-only training mode...")
            asyncio.run(train_phi_only())
        elif sys.argv[1] == "--speech-gui":
            print("🎤 Starting Speech-to-Text Optimizer GUI...")
            run_speech_optimizer()
        elif sys.argv[1] == "--speech-demo":
            print("🎤 Starting Speech-to-Text Optimizer Demo...")
            demo_speech_optimizer()
        else:
            print("❌ Unknown argument. Available options:")
            print("  --phi-only    : Train only Phi model")
            print("  --speech-gui  : Run speech-to-text optimizer with GUI")
            print("  --speech-demo : Run speech-to-text optimizer demo")
    else:
        print("🔄 Starting full training pipeline...")
        print("💡 Available options:")
        print("  python fine_tuning.py --phi-only    : Train only Phi model")
        print("  python fine_tuning.py --speech-gui  : Run speech-to-text optimizer with GUI")
        print("  python fine_tuning.py --speech-demo : Run speech-to-text optimizer demo")
        asyncio.run(main())