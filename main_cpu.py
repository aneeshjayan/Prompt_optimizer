"""
CPU-only version of the prompt optimizer to avoid CUDA issues
This version runs entirely on CPU to ensure stability
"""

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

class QwenReasoningModelCPU:
    def __init__(self, model_name: str = "Qwen/Qwen2-1.5B-Instruct"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cpu")  # Force CPU
        
    async def initialize(self):
        """Initialize the reasoning model on CPU only"""
        logger.info(f"Loading Qwen reasoning model on CPU: {self.model_name}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Ensure tokenizer has necessary special tokens
            if self.tokenizer.eos_token_id is None:
                self.tokenizer.eos_token_id = self.tokenizer.vocab_size - 1
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                
            # Load model on CPU only
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,  # Use float32 for CPU
                device_map=None,  # No device mapping
                trust_remote_code=True
            )
            
            # Explicitly move to CPU
            self.model = self.model.cpu()
            
            logger.info("Qwen model loaded successfully on CPU")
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
            max_length=512  # Reduced for CPU
        )
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=128,  # Reduced for CPU performance
                do_sample=False,  # Use greedy decoding for stability
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=False,  # Disable cache to avoid compatibility issues
                output_scores=False,
                return_dict_in_generate=False
            )
        
        response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        # Parse the response to extract structured analysis
        return self._parse_intent_analysis(response, user_input.text)
    
    def _parse_intent_analysis(self, response: str, original_text: str) -> IntentAnalysis:
        """Parse the model response into structured intent analysis"""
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

class PhiOptimizationModelCPU:
    def __init__(self, model_name: str = "microsoft/Phi-3-mini-4k-instruct"):
        self.model_name = model_name  # Use Phi-3 instead of Phi-3.5 for compatibility
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cpu")  # Force CPU
        
    async def initialize(self):
        """Initialize the optimization model on CPU only"""
        logger.info(f"Loading Phi optimization model on CPU: {self.model_name}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Ensure tokenizer has necessary special tokens
            if self.tokenizer.eos_token_id is None:
                self.tokenizer.eos_token_id = self.tokenizer.vocab_size - 1
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                
            # Load model on CPU only
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,  # Use float32 for CPU
                device_map=None,  # No device mapping
                trust_remote_code=True
            )
            
            # Explicitly move to CPU
            self.model = self.model.cpu()
            
            logger.info("Phi model loaded successfully on CPU")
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
            max_length=512  # Reduced for CPU
        )
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=64,  # Reduced for CPU performance
                do_sample=False,  # Use greedy decoding for stability
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=False,  # Disable cache to avoid compatibility issues
                output_scores=False,
                return_dict_in_generate=False
            )
        
        optimized_text = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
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

class PromptOptimizerCPU:
    """CPU-only version of the prompt optimization system"""
    
    def __init__(self):
        self.qwen_model = QwenReasoningModelCPU()
        self.phi_model = PhiOptimizationModelCPU()
        self.a2a_protocol = A2AProtocol()
        self.metrics = {
            "total_requests": 0,
            "tokens_saved": 0,
            "average_reduction": 0.0,
            "execution_mode": "CPU_ONLY"
        }
    
    async def initialize(self):
        """Initialize both models on CPU"""
        logger.info("🖥️  Initializing CPU-only Prompt Optimizer...")
        logger.info("⚠️  Running on CPU for maximum stability (slower but reliable)")
        
        await self.qwen_model.initialize()
        await self.phi_model.initialize()
        
        logger.info("✅ CPU-only Prompt Optimizer initialized successfully")
        logger.info("💡 Performance: Slower but stable, no CUDA issues")
    
    async def optimize(self, user_input: UserInput) -> Dict[str, Any]:
        """Main optimization pipeline"""
        try:
            # Step 1: Intent analysis with CoT reasoning
            logger.info("🧠 Analyzing intent with Qwen reasoning model (CPU)...")
            intent_analysis = await self.qwen_model.analyze_intent(user_input)
            
            # Step 2: Prompt optimization
            logger.info("✂️  Optimizing prompt with Phi model (CPU)...")
            optimization_result = await self.phi_model.optimize_prompt(
                user_input.text, intent_analysis
            )
            
            # Step 3: A2A coordination
            coordination = await self.a2a_protocol.coordinate_optimization(
                intent_analysis, optimization_result
            )
            
            # Step 4: Update metrics
            self._update_metrics(optimization_result)
            
            return {
                "intent_analysis": asdict(intent_analysis),
                "optimization_result": asdict(optimization_result),
                "coordination": coordination,
                "metrics": self.metrics,
                "execution_info": {
                    "mode": "CPU_ONLY",
                    "cuda_available": torch.cuda.is_available(),
                    "device_used": "cpu"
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

# Example usage and testing
async def main():
    """Main function to demonstrate the CPU-only system"""
    
    logger.info("🎯 Starting CPU-Only Prompt Optimization System")
    logger.info("🔧 This version avoids all CUDA issues by running on CPU")
    logger.info("⚡ Performance will be slower but completely stable")
    
    # Initialize the optimizer
    optimizer = PromptOptimizerCPU()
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
        logger.info(f"\n🔄 Processing input {i+1}...")
        result = await optimizer.optimize(user_input)
        
        print(f"\n{'='*60}")
        print(f"📊 INPUT {i+1} RESULTS (CPU-ONLY MODE)")
        print(f"{'='*60}")
        print(f"📝 Original: {user_input.text}")
        print(f"✨ Optimized: {result['optimization_result']['optimized_prompt']}")
        print(f"📉 Token Reduction: {result['optimization_result']['token_reduction']}")
        print(f"📊 Reduction %: {result['optimization_result']['reduction_percentage']:.1f}%")
        print(f"🎯 Intent: {result['intent_analysis']['intent_type']}")
        print(f"💡 Recommendation: {result['coordination']['recommendation']}")
        print(f"🖥️  Execution Mode: {result['execution_info']['mode']}")
        print(f"⚡ Device Used: {result['execution_info']['device_used']}")

if __name__ == "__main__":
    asyncio.run(main())