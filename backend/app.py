"""
FastAPI Backend for AI Prompt Optimizer
Serves the dual-model optimization system via REST API
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any
import torch
import asyncio
import logging
from datetime import datetime
import json
import os
import sys

# Add parent directory to path to import main.py modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import (
    PromptOptimizer,
    UserInput,
    IntentAnalysis,
    OptimizationResult,
    IntentType,
    OptimizationStrategy
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="AI Prompt Optimizer API",
    description="Dual-model AI system for optimizing prompts and reducing token usage",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global optimizer instance
optimizer: Optional[PromptOptimizer] = None
is_initializing = False

# Request/Response Models
class OptimizeRequest(BaseModel):
    text: str
    source: str = "text"  # "text" or "speech"

class IntentAnalysisResponse(BaseModel):
    intent_type: str
    confidence: float
    key_entities: list[str]
    essential_phrases: list[str]
    redundant_content: list[str]
    reasoning_chain: list[str]

class OptimizationResponse(BaseModel):
    original_prompt: str
    optimized_prompt: str
    token_reduction: int
    reduction_percentage: float
    optimization_strategy: str
    quality_score: float

class FullOptimizationResponse(BaseModel):
    intent_analysis: IntentAnalysisResponse
    optimization_result: OptimizationResponse
    processing_time_seconds: float
    memory_info: Dict[str, Any]
    timestamp: str

class HealthResponse(BaseModel):
    status: str
    cuda_available: bool
    models_loaded: bool
    gpu_memory_allocated_mb: Optional[float]
    gpu_memory_reserved_mb: Optional[float]

# Startup/Shutdown Events
@app.on_event("startup")
async def startup_event():
    """Initialize the optimizer on startup"""
    global optimizer, is_initializing
    logger.info("Starting AI Prompt Optimizer API...")

    is_initializing = True
    try:
        # Load config
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "config.json"
        )

        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            logger.info(f"Loaded configuration from {config_path}")
        else:
            config = {}
            logger.warning("No config.json found, using defaults")

        # Initialize optimizer
        optimizer = PromptOptimizer(config)
        logger.info("PromptOptimizer initialized successfully")

        # Log CUDA status
        if torch.cuda.is_available():
            logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        else:
            logger.warning("CUDA not available, will use CPU")

    except Exception as e:
        logger.error(f"Failed to initialize optimizer: {e}", exc_info=True)
        optimizer = None
    finally:
        is_initializing = False

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    global optimizer
    logger.info("Shutting down AI Prompt Optimizer API...")

    if optimizer:
        # Unload models to free memory
        if hasattr(optimizer.qwen_model, 'model') and optimizer.qwen_model.model:
            del optimizer.qwen_model.model
            optimizer.qwen_model.model = None

        if hasattr(optimizer.phi_model, 'model') and optimizer.phi_model.model:
            del optimizer.phi_model.model
            optimizer.phi_model.model = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Models unloaded and memory cleared")

# API Endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "AI Prompt Optimizer API",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    cuda_available = torch.cuda.is_available()
    models_loaded = optimizer is not None and not is_initializing

    gpu_memory_allocated = None
    gpu_memory_reserved = None

    if cuda_available:
        gpu_memory_allocated = torch.cuda.memory_allocated() / 1024**2  # MB
        gpu_memory_reserved = torch.cuda.memory_reserved() / 1024**2  # MB

    status = "healthy" if models_loaded else "initializing" if is_initializing else "unhealthy"

    return HealthResponse(
        status=status,
        cuda_available=cuda_available,
        models_loaded=models_loaded,
        gpu_memory_allocated_mb=gpu_memory_allocated,
        gpu_memory_reserved_mb=gpu_memory_reserved
    )

@app.post("/optimize", response_model=FullOptimizationResponse)
async def optimize_prompt(request: OptimizeRequest):
    """
    Optimize a prompt using the dual-model system

    Args:
        request: OptimizeRequest with text to optimize

    Returns:
        FullOptimizationResponse with analysis and optimization results
    """
    if optimizer is None:
        if is_initializing:
            raise HTTPException(status_code=503, detail="Models are still initializing. Please try again in a moment.")
        else:
            raise HTTPException(status_code=500, detail="Optimizer not initialized. Check server logs.")

    if not request.text or len(request.text.strip()) == 0:
        raise HTTPException(status_code=400, detail="Text field cannot be empty")

    try:
        logger.info(f"Optimizing prompt from {request.source}: {request.text[:100]}...")
        start_time = datetime.now()

        # Create UserInput
        user_input = UserInput(
            text=request.text,
            timestamp=datetime.now(),
            source=request.source,
            token_count=len(request.text.split())  # Simple word count
        )

        # Run optimization
        result = await optimizer.optimize(user_input)

        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()

        # Get memory info
        memory_info = {}
        if torch.cuda.is_available():
            memory_info = {
                "gpu_memory_allocated_mb": torch.cuda.memory_allocated() / 1024**2,
                "gpu_memory_reserved_mb": torch.cuda.memory_reserved() / 1024**2,
                "gpu_memory_cached_mb": torch.cuda.memory_reserved() / 1024**2
            }

        # Convert to response format
        response = FullOptimizationResponse(
            intent_analysis=IntentAnalysisResponse(
                intent_type=result['intent_analysis'].intent_type.value,
                confidence=result['intent_analysis'].confidence,
                key_entities=result['intent_analysis'].key_entities,
                essential_phrases=result['intent_analysis'].essential_phrases,
                redundant_content=result['intent_analysis'].redundant_content,
                reasoning_chain=result['intent_analysis'].reasoning_chain
            ),
            optimization_result=OptimizationResponse(
                original_prompt=result['optimization_result'].original_prompt,
                optimized_prompt=result['optimization_result'].optimized_prompt,
                token_reduction=result['optimization_result'].token_reduction,
                reduction_percentage=result['optimization_result'].reduction_percentage,
                optimization_strategy=result['optimization_result'].optimization_strategy.value,
                quality_score=result['optimization_result'].quality_score
            ),
            processing_time_seconds=processing_time,
            memory_info=memory_info,
            timestamp=datetime.now().isoformat()
        )

        logger.info(f"Optimization completed in {processing_time:.2f}s - Reduction: {result['optimization_result'].reduction_percentage:.1f}%")

        return response

    except Exception as e:
        logger.error(f"Error during optimization: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Optimization failed: {str(e)}")

@app.post("/analyze-intent", response_model=IntentAnalysisResponse)
async def analyze_intent_only(request: OptimizeRequest):
    """
    Analyze intent only (without optimization)
    Useful for testing the reasoning model separately
    """
    if optimizer is None:
        raise HTTPException(status_code=500, detail="Optimizer not initialized")

    if not request.text or len(request.text.strip()) == 0:
        raise HTTPException(status_code=400, detail="Text field cannot be empty")

    try:
        logger.info(f"Analyzing intent: {request.text[:100]}...")

        # Load reasoning model
        await optimizer.qwen_model.initialize()

        # Analyze intent
        user_input = UserInput(
            text=request.text,
            timestamp=datetime.now(),
            source=request.source,
            token_count=len(request.text.split())
        )

        intent_analysis = await optimizer.qwen_model.analyze_intent(user_input)

        # Unload model
        await optimizer.qwen_model.unload()

        return IntentAnalysisResponse(
            intent_type=intent_analysis.intent_type.value,
            confidence=intent_analysis.confidence,
            key_entities=intent_analysis.key_entities,
            essential_phrases=intent_analysis.essential_phrases,
            redundant_content=intent_analysis.redundant_content,
            reasoning_chain=intent_analysis.reasoning_chain
        )

    except Exception as e:
        logger.error(f"Error during intent analysis: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Intent analysis failed: {str(e)}")

@app.get("/stats")
async def get_stats():
    """Get system statistics"""
    stats = {
        "cuda_available": torch.cuda.is_available(),
        "optimizer_initialized": optimizer is not None,
        "timestamp": datetime.now().isoformat()
    }

    if torch.cuda.is_available():
        stats.update({
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_total_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3,
            "gpu_memory_allocated_mb": torch.cuda.memory_allocated() / 1024**2,
            "gpu_memory_reserved_mb": torch.cuda.memory_reserved() / 1024**2
        })

    return stats

if __name__ == "__main__":
    import uvicorn

    # Run server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
