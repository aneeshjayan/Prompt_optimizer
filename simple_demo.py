"""
Simple demonstration of prompt optimization using rule-based approach
This version avoids model loading issues and demonstrates the core concept
"""

import asyncio
import logging
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
from enum import Enum
import re
from datetime import datetime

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

class RuleBasedReasoningEngine:
    """Rule-based intent analysis system (no model loading required)"""
    
    def __init__(self):
        self.question_patterns = [
            r'\bwhat\b', r'\bhow\b', r'\bwhy\b', r'\bwhen\b', r'\bwhere\b',
            r'\bexplain\b', r'\bdefine\b', r'\btell me\b'
        ]
        self.command_patterns = [
            r'\bwrite\b', r'\bcreate\b', r'\bmake\b', r'\bgenerate\b',
            r'\bbuild\b', r'\bdevelop\b', r'\bimplement\b'
        ]
        self.creative_patterns = [
            r'\bstory\b', r'\bpoem\b', r'\bcreative\b', r'\bimagine\b',
            r'\binvent\b', r'\bdesign\b'
        ]
        self.analysis_patterns = [
            r'\banalyze\b', r'\bevaluate\b', r'\bassess\b', r'\bcompare\b',
            r'\bexamine\b', r'\breview\b'
        ]
        
        self.filler_words = [
            'um', 'uh', 'like', 'you know', 'so', 'well', 'actually',
            'basically', 'literally', 'I mean', 'sort of', 'kind of'
        ]
        
        self.redundant_phrases = [
            'I was wondering if you could',
            'Could you please',
            'I would really appreciate it if',
            'If you don\'t mind',
            'It would be great if',
            'I need you to',
            'Can you help me'
        ]
    
    async def analyze_intent(self, user_input: UserInput) -> IntentAnalysis:
        """Analyze user intent using rule-based approach"""
        text = user_input.text.lower()
        
        # Determine intent type
        intent_scores = {
            IntentType.QUESTION: self._score_patterns(text, self.question_patterns),
            IntentType.COMMAND: self._score_patterns(text, self.command_patterns),
            IntentType.CREATIVE: self._score_patterns(text, self.creative_patterns),
            IntentType.ANALYSIS: self._score_patterns(text, self.analysis_patterns),
            IntentType.CONVERSATION: 0.3  # Base score
        }
        
        intent_type = max(intent_scores, key=intent_scores.get)
        confidence = intent_scores[intent_type]
        
        # Extract key entities (simple noun extraction)
        key_entities = self._extract_key_entities(user_input.text)
        
        # Identify redundant content
        redundant_content = self._identify_redundant_content(user_input.text)
        
        # Generate reasoning chain
        reasoning_chain = [
            f"Detected {len([p for p in self.question_patterns if re.search(p, text)])} question indicators",
            f"Detected {len([p for p in self.command_patterns if re.search(p, text)])} command indicators",
            f"Found {len(redundant_content)} redundant elements",
            f"Intent classification: {intent_type.value} (confidence: {confidence:.2f})"
        ]
        
        return IntentAnalysis(
            intent_type=intent_type,
            confidence=confidence,
            key_entities=key_entities,
            essential_phrases=self._extract_essential_phrases(user_input.text),
            redundant_content=redundant_content,
            reasoning_chain=reasoning_chain
        )
    
    def _score_patterns(self, text: str, patterns: List[str]) -> float:
        """Score text against patterns"""
        matches = sum(1 for pattern in patterns if re.search(pattern, text))
        return min(matches * 0.3 + 0.4, 0.95) if matches > 0 else 0.2
    
    def _extract_key_entities(self, text: str) -> List[str]:
        """Extract key entities (simplified)"""
        # Look for technical terms, proper nouns, important concepts
        tech_terms = [
            'machine learning', 'neural network', 'python', 'javascript',
            'database', 'api', 'algorithm', 'data science', 'ai'
        ]
        
        entities = []
        text_lower = text.lower()
        for term in tech_terms:
            if term in text_lower:
                entities.append(term)
        
        # Extract capitalized words (proper nouns)
        capitalized = re.findall(r'\b[A-Z][a-z]+\b', text)
        entities.extend(capitalized[:3])  # Limit to 3
        
        return entities[:5]  # Return top 5
    
    def _identify_redundant_content(self, text: str) -> List[str]:
        """Identify redundant content"""
        redundant = []
        
        # Check for filler words
        for filler in self.filler_words:
            if filler.lower() in text.lower():
                redundant.append(filler)
        
        # Check for redundant phrases
        for phrase in self.redundant_phrases:
            if phrase.lower() in text.lower():
                redundant.append(phrase)
        
        return redundant
    
    def _extract_essential_phrases(self, text: str) -> List[str]:
        """Extract essential phrases that must be preserved"""
        # Simple extraction of quoted content and important phrases
        quoted = re.findall(r'"([^"]*)"', text)
        return quoted[:3]  # Return top 3

class RuleBasedOptimizer:
    """Rule-based prompt optimization (no model loading required)"""
    
    def __init__(self):
        self.filler_words = [
            'um', 'uh', 'like', 'you know', 'so', 'well', 'actually',
            'basically', 'literally', 'I mean', 'sort of', 'kind of',
            'and stuff', 'and things'
        ]
        
        self.verbose_replacements = {
            'I was wondering if you could': '',
            'Could you please': '',
            'I would really appreciate it if': '',
            'If you don\'t mind': '',
            'It would be great if': '',
            'I need you to': '',
            'Can you help me': '',
            'help me understand': 'explain',
            'provide me with': 'give',
            'in detail': '',
            'various different': 'different',
            'how it works': 'how it functions'
        }
    
    async def optimize_prompt(self, original_text: str, intent_analysis: IntentAnalysis) -> OptimizationResult:
        """Optimize prompt using rule-based approach"""
        
        # Start with original text
        optimized = original_text
        
        # Remove filler words
        for filler in self.filler_words:
            optimized = re.sub(r'\b' + re.escape(filler) + r'\b', '', optimized, flags=re.IGNORECASE)
        
        # Apply verbose replacements
        for verbose, concise in self.verbose_replacements.items():
            optimized = re.sub(re.escape(verbose), concise, optimized, flags=re.IGNORECASE)
        
        # Clean up extra spaces
        optimized = ' '.join(optimized.split())
        
        # Apply intent-specific optimizations
        if intent_analysis.intent_type == IntentType.QUESTION:
            optimized = self._optimize_question(optimized)
        elif intent_analysis.intent_type == IntentType.COMMAND:
            optimized = self._optimize_command(optimized)
        
        # Calculate metrics
        original_words = len(original_text.split())
        optimized_words = len(optimized.split())
        token_reduction = original_words - optimized_words
        reduction_percentage = (token_reduction / original_words) * 100 if original_words > 0 else 0
        
        return OptimizationResult(
            original_prompt=original_text,
            optimized_prompt=optimized.strip(),
            token_reduction=token_reduction,
            reduction_percentage=reduction_percentage,
            optimization_strategy=OptimizationStrategy.COMPRESS,
            quality_score=0.85
        )
    
    def _optimize_question(self, text: str) -> str:
        """Optimize question-type prompts"""
        # Convert to direct question format
        if not text.strip().endswith('?'):
            text += '?'
        return text
    
    def _optimize_command(self, text: str) -> str:
        """Optimize command-type prompts"""
        # Make more direct
        text = re.sub(r'^.*?(write|create|make|generate)', r'\1', text, flags=re.IGNORECASE)
        return text

class SimplePromptOptimizer:
    """Simple demonstration system"""
    
    def __init__(self):
        self.reasoning_engine = RuleBasedReasoningEngine()
        self.optimizer = RuleBasedOptimizer()
        self.metrics = {
            "total_requests": 0,
            "tokens_saved": 0,
            "average_reduction": 0.0,
            "system_type": "RULE_BASED_DEMO"
        }
    
    async def initialize(self):
        """Initialize the system (no model loading required)"""
        logger.info("🎯 Initializing Simple Prompt Optimization Demo")
        logger.info("⚡ Rule-based system - no model loading required")
        logger.info("✅ System ready - demonstrates core optimization concepts")
    
    async def optimize(self, user_input: UserInput) -> Dict:
        """Main optimization pipeline"""
        try:
            # Step 1: Intent analysis
            logger.info("🧠 Analyzing intent with rule-based reasoning...")
            intent_analysis = await self.reasoning_engine.analyze_intent(user_input)
            
            # Step 2: Prompt optimization
            logger.info("✂️  Optimizing prompt with rule-based optimizer...")
            optimization_result = await self.optimizer.optimize_prompt(
                user_input.text, intent_analysis
            )
            
            # Step 3: Update metrics
            self._update_metrics(optimization_result)
            
            return {
                "intent_analysis": asdict(intent_analysis),
                "optimization_result": asdict(optimization_result),
                "metrics": self.metrics,
                "system_info": {
                    "type": "RULE_BASED_DEMO",
                    "models_used": "None (rule-based)",
                    "performance": "Instant"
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

async def main():
    """Demonstrate the simple optimization system"""
    
    logger.info("🎯 SIMPLE PROMPT OPTIMIZATION DEMO")
    logger.info("🔧 Rule-based system demonstrating core concepts")
    logger.info("⚡ No model loading - instant results")
    
    # Initialize the optimizer
    optimizer = SimplePromptOptimizer()
    await optimizer.initialize()
    
    # Example user inputs
    test_inputs = [
        UserInput(
            text="Um, so like, I was wondering if you could, you know, help me understand, uh, what machine learning is and how it works and stuff?",
            timestamp=datetime.now(),
            source="speech",
            token_count=25
        ),
        UserInput(
            text="Could you please provide me with a detailed explanation of the various different types of neural networks that exist and how they differ from each other?",
            timestamp=datetime.now(),
            source="text",
            token_count=22
        ),
        UserInput(
            text="I would really appreciate it if you could help me write a Python script that can, you know, sort a list of numbers efficiently.",
            timestamp=datetime.now(),
            source="speech",
            token_count=23
        )
    ]
    
    # Process each input
    for i, user_input in enumerate(test_inputs):
        logger.info(f"\n🔄 Processing input {i+1}...")
        result = await optimizer.optimize(user_input)
        
        print(f"\n{'='*70}")
        print(f"📊 INPUT {i+1} RESULTS - RULE-BASED DEMO")
        print(f"{'='*70}")
        print(f"📝 Original ({len(user_input.text.split())} words):")
        print(f"    {user_input.text}")
        print(f"\n✨ Optimized ({len(result['optimization_result']['optimized_prompt'].split())} words):")
        print(f"    {result['optimization_result']['optimized_prompt']}")
        print(f"\n📊 Metrics:")
        print(f"    🔻 Word Reduction: {result['optimization_result']['token_reduction']}")
        print(f"    📉 Reduction %: {result['optimization_result']['reduction_percentage']:.1f}%")
        print(f"    🎯 Intent: {result['intent_analysis']['intent_type']}")
        print(f"    🎚️  Confidence: {result['intent_analysis']['confidence']:.2f}")
        print(f"    🔧 Redundant Elements: {len(result['intent_analysis']['redundant_content'])}")
        print(f"    ⚡ Performance: {result['system_info']['performance']}")

if __name__ == "__main__":
    asyncio.run(main())