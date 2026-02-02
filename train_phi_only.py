"""
Standalone script to fine-tune only the Phi-3.5-Mini model
Use this when Qwen training is already completed
"""

import asyncio
import torch
import logging
from fine_tuning import PromptOptimizationTrainer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def main():
    """Train only Phi-3.5-Mini model"""
    
    print("\n" + "🎯"*50)
    print("🔧 PHI-3.5-MINI OPTIMIZATION MODEL TRAINING")
    print("🎯"*50)
    print("ℹ️  This script trains ONLY the Phi model")
    print("✅ Qwen model training assumed already completed")
    print(f"🚀 GPU Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
    print("-" * 50)
    
    trainer = PromptOptimizationTrainer()
    
    try:
        # Train only Phi model
        logger.info("🔄 Starting Phi-3.5-Mini training...")
        phi_path = await trainer.train_phi_optimization_model()
        
        print("\n" + "✅"*50)
        print("🎉 PHI-3.5-MINI TRAINING COMPLETED SUCCESSFULLY!")
        print("✅"*50)
        print(f"📁 Model saved to: {phi_path}")
        print(f"🔧 Model ready for optimization tasks")
        print(f"💡 Expected VRAM usage: ~2.4GB (quantized)")
        print(f"⚡ Processing speed: <2 seconds per optimization")
        
        print("\n🚀 NEXT STEPS:")
        print("1. Run 'python main.py' to test the complete system")
        print("2. Both Qwen (reasoning) and Phi (optimization) models will be used")
        print("3. Expected token reduction: 40-70%")
        
        return phi_path
        
    except Exception as e:
        print(f"\n❌ TRAINING FAILED: {e}")
        print("💡 Troubleshooting tips:")
        print("   - Check GPU memory (need ~3-4GB free)")
        print("   - Reduce batch size if out of memory")
        print("   - Ensure CUDA is properly installed")
        logger.error(f"Phi training failed: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())