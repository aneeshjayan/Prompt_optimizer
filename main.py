import asyncio
import json
import logging
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import re
from datetime import datetime
import torch
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, 
    TrainingArguments, Trainer
)
from peft import LoraConfig, get_peft_model, TaskType
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IntentType(Enum):
    QUESTION = "question"
    COMMAND = "command"
    CREATIVE = "creative"
    ANALYSIS = "analysis"
    CONVERSATION = "conversation"

class OptimizationStrategy(Enum):
    COMPRESS = "compress"
    RESTRUCTURE = "restructure"
    CLARIFY = "clarify"
    MINIMIZE = "minimize"

@dataclass
class UserInput:
    text: str
    timestamp: datetime
    source: str  # "speech" or "text"
    token_count: int
    
@dataclass
class IntentAnalysis:
    intent_type: IntentType
    confidence: float
    key_entities: List[str]
    essential_phrases: List[str]
    redundant_content: List[str]
    reasoning_chain: List[str]

@dataclass
class OptimizationResult:
    original_prompt: str
    optimized_prompt: str
    token_reduction: int
    reduction_percentage: float
    optimization_strategy: OptimizationStrategy
    quality_score: float

class QwenReasoningModel:
    def __init__(self, model_name: str = "Qwen/Qwen2-1.5B-Instruct"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. This script requires GPU.")
        self.device = torch.device("cuda")
        self.quantization_config = {
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": torch.float16,
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_quant_type": "nf4"
        }
        
    async def initialize(self):
        """Initialize the reasoning model with 4-bit quantization"""
        logger.info(f"Loading Qwen reasoning model: {self.model_name}")
        try:
            from transformers import BitsAndBytesConfig
            
            # Configure 4-bit quantization for memory efficiency
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Ensure tokenizer has necessary special tokens
            if self.tokenizer.eos_token_id is None:
                self.tokenizer.eos_token_id = self.tokenizer.vocab_size - 1
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=quantization_config,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                attn_implementation="eager",  # Use eager attention to avoid cache issues
                low_cpu_mem_usage=True
            )
            
            logger.info(f"Qwen model loaded successfully - Estimated VRAM: ~900MB")
        except Exception as e:
            logger.error(f"Failed to load Qwen model: {e}")
            raise
    
    async def analyze_intent(self, user_input: UserInput) -> IntentAnalysis:
        """Analyze user intent using Chain-of-Thought reasoning"""
        cot_prompt = f"""
        Analyze the following user input and provide a detailed Chain-of-Thought analysis:
        
        Input: "{user_input.text}"
        Source: {user_input.source}
        
        Please provide:
        1. Intent classification (question/command/creative/analysis/conversation)
        2. Confidence level (0-1)
        3. Key entities mentioned
        4. Essential phrases that must be preserved
        5. Redundant or filler content that can be removed
        6. Step-by-step reasoning chain
        
        Think through this systematically:
        """
        
        inputs = self.tokenizer(
            cot_prompt, 
            return_tensors="pt", 
            padding=True, 
            truncation=True,
            max_length=1024
        )
        
        # Ensure consistent dtypes and move to device safely
        input_ids = inputs.input_ids.to(self.device, dtype=torch.long)
        attention_mask = inputs.attention_mask.to(self.device, dtype=torch.long)
        
        # Validate tensor shapes and values
        if input_ids.numel() == 0 or attention_mask.numel() == 0:
            raise ValueError("Empty input tensors detected")
        
        # Ensure tensor shapes match
        if input_ids.shape != attention_mask.shape:
            raise ValueError(f"Shape mismatch: input_ids {input_ids.shape} vs attention_mask {attention_mask.shape}")
        
        # Check for invalid values that could cause CUDA errors
        if torch.any(torch.isnan(input_ids.float())) or torch.any(torch.isnan(attention_mask.float())):
            raise ValueError("NaN values detected in input tensors")
        
        # Validate token IDs are within vocabulary range
        vocab_size = self.tokenizer.vocab_size
        if torch.any(input_ids >= vocab_size) or torch.any(input_ids < 0):
            logger.warning(f"Token IDs out of range detected. Clamping to [0, {vocab_size-1}]")
            input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
        
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        
        with torch.no_grad():
            try:
                # Use safer generation parameters to avoid multinomial sampling issues
                outputs = self.model.generate(
                    inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=256,
                    do_sample=False,  # Use greedy decoding to avoid multinomial issues
                    temperature=1.0,   # Keep at 1.0 when do_sample=False
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=False,
                    repetition_penalty=1.05,  # Reduce to avoid extreme values
                    early_stopping=True,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict_in_generate=False
                )
            except Exception as e:
                logger.error(f"Generation failed: {e}")
                raise
        
        response = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        
        # Parse the response to extract structured analysis
        return self._parse_intent_analysis(response, user_input.text)
    
    def _parse_intent_analysis(self, response: str, original_text: str) -> IntentAnalysis:
        """Parse the model response into structured intent analysis"""
        # This is a simplified parser - in production, you'd use more robust parsing
        
        intent_mapping = {
            "question": IntentType.QUESTION,
            "command": IntentType.COMMAND,
            "creative": IntentType.CREATIVE,
            "analysis": IntentType.ANALYSIS,
            "conversation": IntentType.CONVERSATION
        }
        
        # Extract intent type (simplified pattern matching)
        intent_type = IntentType.CONVERSATION  # default
        for key, value in intent_mapping.items():
            if key.lower() in response.lower():
                intent_type = value
                break
        
        # Extract confidence (simplified)
        confidence_match = re.search(r'confidence.*?(\d+\.?\d*)', response.lower())
        confidence = float(confidence_match.group(1)) if confidence_match else 0.7
        
        # Extract entities and phrases (simplified)
        key_entities = re.findall(r'"([^"]*)"', response)[:5]
        
        return IntentAnalysis(
            intent_type=intent_type,
            confidence=confidence,
            key_entities=key_entities,
            essential_phrases=[],
            redundant_content=[],
            reasoning_chain=response.split('\n')[:5]
        )

class PhiOptimizationModel:
    def __init__(self, model_name: str = "microsoft/Phi-3.5-mini-instruct"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. This script requires GPU.")
        self.device = torch.device("cuda")
        self.quantization_config = {
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": torch.float16,
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_quant_type": "nf4"
        }
        
    async def initialize(self):
        """Initialize the optimization model with 4-bit quantization"""
        logger.info(f"Loading Phi optimization model: {self.model_name}")
        try:
            from transformers import BitsAndBytesConfig
            
            # Configure 4-bit quantization for memory efficiency
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Ensure tokenizer has necessary special tokens
            if self.tokenizer.eos_token_id is None:
                self.tokenizer.eos_token_id = self.tokenizer.vocab_size - 1
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=quantization_config,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                attn_implementation="eager",  # Use eager attention to avoid cache issues
                low_cpu_mem_usage=True
            )
            
            logger.info(f"Phi model loaded successfully - Estimated VRAM: ~2.4GB")
        except Exception as e:
            logger.error(f"Failed to load Phi model: {e}")
            raise
    
    async def optimize_prompt(self, original_text: str, intent_analysis: IntentAnalysis) -> OptimizationResult:
        """Optimize the prompt based on intent analysis"""
        optimization_prompt = f"""
        Optimize the following prompt by reducing token count while preserving meaning:
        
        Original: "{original_text}"
        Intent: {intent_analysis.intent_type.value}
        Key entities: {', '.join(intent_analysis.key_entities)}
        
        Requirements:
        - Preserve all essential meaning
        - Remove redundancy and filler words
        - Maintain clarity and context
        - Optimize for token efficiency
        
        Optimized version:
        """
        
        inputs = self.tokenizer(
            optimization_prompt, 
            return_tensors="pt", 
            padding=True, 
            truncation=True,
            max_length=1024
        )
        
        # Ensure consistent dtypes and move to device safely
        input_ids = inputs.input_ids.to(self.device, dtype=torch.long)
        attention_mask = inputs.attention_mask.to(self.device, dtype=torch.long)
        
        # Validate tensor shapes and values
        if input_ids.numel() == 0 or attention_mask.numel() == 0:
            raise ValueError("Empty input tensors detected")
        
        # Ensure tensor shapes match
        if input_ids.shape != attention_mask.shape:
            raise ValueError(f"Shape mismatch: input_ids {input_ids.shape} vs attention_mask {attention_mask.shape}")
        
        # Check for invalid values that could cause CUDA errors
        if torch.any(torch.isnan(input_ids.float())) or torch.any(torch.isnan(attention_mask.float())):
            raise ValueError("NaN values detected in input tensors")
        
        # Validate token IDs are within vocabulary range
        vocab_size = self.tokenizer.vocab_size
        if torch.any(input_ids >= vocab_size) or torch.any(input_ids < 0):
            logger.warning(f"Token IDs out of range detected. Clamping to [0, {vocab_size-1}]")
            input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
        
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        
        with torch.no_grad():
            try:
                # Use safer generation parameters to avoid multinomial sampling issues
                outputs = self.model.generate(
                    inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=128,
                    do_sample=False,  # Use greedy decoding to avoid multinomial issues
                    temperature=1.0,   # Keep at 1.0 when do_sample=False
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=False,
                    repetition_penalty=1.05,  # Reduce to avoid extreme values
                    early_stopping=True,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict_in_generate=False
                )
            except Exception as e:
                logger.error(f"Generation failed: {e}")
                raise
        
        optimized_text = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        
        # Calculate token reduction
        original_tokens = len(self.tokenizer.encode(original_text))
        optimized_tokens = len(self.tokenizer.encode(optimized_text))
        token_reduction = original_tokens - optimized_tokens
        reduction_percentage = (token_reduction / original_tokens) * 100 if original_tokens > 0 else 0
        
        return OptimizationResult(
            original_prompt=original_text,
            optimized_prompt=optimized_text.strip(),
            token_reduction=token_reduction,
            reduction_percentage=reduction_percentage,
            optimization_strategy=OptimizationStrategy.COMPRESS,
            quality_score=0.85  # This would be calculated by a quality assessment model
        )

class A2AProtocol:
    """Agent-to-Agent communication protocol"""
    
    def __init__(self):
        self.communication_log = []
    
    async def coordinate_optimization(self, 
                                   reasoning_result: IntentAnalysis,
                                   optimization_result: OptimizationResult) -> Dict[str, Any]:
        """Coordinate between reasoning and optimization agents"""
        
        coordination_data = {
            "timestamp": datetime.now().isoformat(),
            "reasoning_confidence": reasoning_result.confidence,
            "optimization_quality": optimization_result.quality_score,
            "token_savings": optimization_result.token_reduction,
            "recommendation": self._generate_recommendation(reasoning_result, optimization_result)
        }
        
        self.communication_log.append(coordination_data)
        return coordination_data
    
    def _generate_recommendation(self, 
                               reasoning_result: IntentAnalysis,
                               optimization_result: OptimizationResult) -> str:
        """Generate recommendation based on both agent outputs"""
        
        if reasoning_result.confidence < 0.7:
            return "LOW_CONFIDENCE: Consider requesting clarification"
        elif optimization_result.reduction_percentage < 10:
            return "LOW_OPTIMIZATION: Input already efficient"
        elif optimization_result.reduction_percentage > 50:
            return "HIGH_OPTIMIZATION: Verify meaning preservation"
        else:
            return "OPTIMAL: Good balance of efficiency and clarity"

class PromptOptimizer:
    """Main orchestrator for the prompt optimization system with sequential loading"""
    
    def __init__(self):
        self.qwen_model = QwenReasoningModel()
        self.phi_model = PhiOptimizationModel()
        self.a2a_protocol = A2AProtocol()
        self.current_loaded_model = None  # Track which model is currently loaded
        self.metrics = {
            "total_requests": 0,
            "tokens_saved": 0,
            "average_reduction": 0.0,
            "memory_usage": {
                "peak_vram": 0,
                "current_vram": 0
            }
        }
    
    async def initialize(self):
        """Initialize models sequentially to manage 6GB VRAM constraint"""
        logger.info("Initializing Prompt Optimizer with sequential loading strategy...")
        logger.info("Models will be loaded one at a time to stay within 6GB VRAM limit")
        
        # Pre-initialize but don't load models yet
        logger.info("Prompt Optimizer initialized - models will load on demand")
        logger.info("Memory Management Strategy:")
        logger.info("  - Qwen2-1.5B (quantized): ~900MB VRAM")
        logger.info("  - Phi-3.5-Mini (quantized): ~2.4GB VRAM")
        logger.info("  - Total peak usage: ~4.3GB VRAM")
        logger.info("  - Safe margin: 1.7GB free")
    
    async def _load_reasoning_model(self):
        """Load Qwen reasoning model and unload optimization model"""
        if self.current_loaded_model == "reasoning":
            return
            
        logger.info("Loading reasoning model...")
        if hasattr(self.phi_model, 'model') and self.phi_model.model is not None:
            del self.phi_model.model
            torch.cuda.empty_cache()
            logger.info("Optimization model unloaded")
        
        await self.qwen_model.initialize()
        self.current_loaded_model = "reasoning"
        
    async def _load_optimization_model(self):
        """Load Phi optimization model and unload reasoning model"""
        if self.current_loaded_model == "optimization":
            return
            
        logger.info("Loading optimization model...")
        if hasattr(self.qwen_model, 'model') and self.qwen_model.model is not None:
            del self.qwen_model.model
            torch.cuda.empty_cache()
            logger.info("Reasoning model unloaded")
            
        await self.phi_model.initialize()
        self.current_loaded_model = "optimization"
    
    async def optimize(self, user_input: UserInput) -> Dict[str, Any]:
        """Main optimization pipeline with sequential model loading"""
        try:
            # Step 1: Load reasoning model and analyze intent
            logger.info("Step 1: Loading reasoning model for intent analysis...")
            await self._load_reasoning_model()
            
            logger.info("Analyzing intent with Qwen reasoning model...")
            intent_analysis = await self.qwen_model.analyze_intent(user_input)
            
            # Step 2: Switch to optimization model
            logger.info("Step 2: Loading optimization model for prompt optimization...")
            await self._load_optimization_model()
            
            logger.info("Optimizing prompt with Phi model...")
            optimization_result = await self.phi_model.optimize_prompt(
                user_input.text, intent_analysis
            )
            
            # Step 3: A2A coordination
            coordination = await self.a2a_protocol.coordinate_optimization(
                intent_analysis, optimization_result
            )
            
            # Step 4: Update metrics with memory tracking
            self._update_metrics(optimization_result)
            
            return {
                "intent_analysis": asdict(intent_analysis),
                "optimization_result": asdict(optimization_result),
                "coordination": coordination,
                "metrics": self.metrics,
                "memory_info": {
                    "current_model_loaded": self.current_loaded_model,
                    "estimated_vram_usage": "~2.4GB" if self.current_loaded_model == "optimization" else "~900MB"
                }
            }
            
        except Exception as e:
            logger.error(f"Optimization failed: {e}")
            raise
    
    def _update_metrics(self, result: OptimizationResult):
        """Update system metrics"""
        self.metrics["total_requests"] += 1
        self.metrics["tokens_saved"] += result.token_reduction
        
        # Calculate running average
        total_requests = self.metrics["total_requests"]
        current_avg = self.metrics["average_reduction"]
        new_avg = ((current_avg * (total_requests - 1)) + result.reduction_percentage) / total_requests
        self.metrics["average_reduction"] = new_avg

# Memory monitoring utility
def get_gpu_memory_usage():
    """Get current GPU memory usage"""
    if torch.cuda.is_available():
        return {
            "allocated": torch.cuda.memory_allocated() / 1024**3,  # GB
            "cached": torch.cuda.memory_reserved() / 1024**3,      # GB
            "max_allocated": torch.cuda.max_memory_allocated() / 1024**3  # GB
        }
    return {"allocated": 0, "cached": 0, "max_allocated": 0}

# Example usage and testing
async def main():
    """Main function to demonstrate the system with optimal SLM pairing"""
    
    logger.info("🎯 Initializing Optimal SLM Pairing for Reasoning + Prompt Optimization")
    logger.info("Configuration:")
    logger.info("  🧠 Reasoning Model: Qwen2-1.5B (Lightweight Text Processing Expert)")
    logger.info("  ✂️  Optimization Model: Phi-3.5-Mini (Practical Reasoning Champion)")
    logger.info("  💾 Memory Strategy: Sequential loading for 6GB VRAM constraint")
    logger.info("  ⚡ Expected Performance: 40-70% token reduction, <2s processing")
    
    # Initialize the optimizer
    optimizer = PromptOptimizer()
    await optimizer.initialize()
    
    # Example user inputs (simulating speech-to-text scenarios)
    test_inputs = [
        UserInput(
            text="Um, so like, I was wondering if you could, you know, help me understand, uh, what machine learning is and how it works and stuff?",
            timestamp=datetime.now(),
            source="speech",
            token_count=25
        ),
        UserInput(
            text="Could you please explain to me in detail about the various different types of neural networks that exist and how they differ from each other?",
            timestamp=datetime.now(),
            source="text",
            token_count=22
        )
    ]
    
    # Process each input
    for i, user_input in enumerate(test_inputs):
        logger.info(f"\nProcessing input {i+1}...")
        result = await optimizer.optimize(user_input)
        
        print(f"\n{'='*50}")
        print(f"Input {i+1} Results:")
        print(f"{'='*50}")
        print(f"Original: {user_input.text}")
        print(f"Optimized: {result['optimization_result']['optimized_prompt']}")
        print(f"Token Reduction: {result['optimization_result']['token_reduction']}")
        print(f"Reduction %: {result['optimization_result']['reduction_percentage']:.1f}%")
        print(f"Intent: {result['intent_analysis']['intent_type']}")
        print(f"Recommendation: {result['coordination']['recommendation']}")

if __name__ == "__main__":
    asyncio.run(main())