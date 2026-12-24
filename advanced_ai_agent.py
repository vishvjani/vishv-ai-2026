# -*- coding: utf-8 -*-
"""
ADVANCED AI CODING AGENT SYSTEM
=================================

DeepSeek-Centric Architecture with Smart Routing
- ML Difficulty Classifier
- DeepSeek-R1 Agent Mode
- Smart Fallback System
- Self-Verification & Multi-Pass Generation
"""

import os
import json
import time
import re
import requests
from typing import Dict, List, Optional, Tuple, Any

# Direct API setup to avoid import issues
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Keys
openai_api_key = os.getenv("OPENAI_API_KEY")
groq_api_key = os.getenv("GROQ_API_KEY")
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

# API Availability
API_AVAILABLE = bool(openai_api_key)
GROQ_AVAILABLE = bool(groq_api_key)
DEEPSEEK_AVAILABLE = bool(deepseek_api_key)

# Initialize API clients
client = None
groq_client = None

if API_AVAILABLE:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=openai_api_key)
    except ImportError:
        API_AVAILABLE = False

if GROQ_AVAILABLE:
    try:
        from groq import Groq
        groq_client = Groq(api_key=groq_api_key)
    except ImportError:
        GROQ_AVAILABLE = False

# Direct API functions
def call_groq_api(messages, model="llama-3.3-70b-versatile"):
    """Fast Groq API call"""
    if not GROQ_AVAILABLE or not groq_client:
        return None
    
    try:
        response = groq_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            max_tokens=2000,
            timeout=30
        )
        return response.choices[0].message.content
    except:
        return None

def call_deepseek_api(messages, model="deepseek-coder"):
    """DeepSeek API call"""
    if not DEEPSEEK_AVAILABLE:
        return None
    
    try:
        headers = {
            "Authorization": f"Bearer {deepseek_api_key}",
            "Content-Type": "application/json"
        }
       
        data = {
            "model": model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 2000
        }
       
        response = requests.post(
            "https://api.deepseek.com/v1/chat/completions",
            headers=headers,
            json=data,
            timeout=30
        )
       
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        return None
    except:
        return None

# ================================
# ML DIFFICULTY CLASSIFIER
# ================================

class DifficultyClassifier:
    """ML-inspired classifier for problem difficulty detection"""
    
    def __init__(self):
        # Keyword-based feature extraction
        self.easy_keywords = [
            "what is", "how to", "explain", "simple", "basic", "quick", "easy",
            "hello", "hi", "thanks", "joke", "weather", "time", "date",
            "calculate", "convert", "translate", "summarize", "define", "meaning",
            "example", "show me", "tell me", "help me understand"
        ]
        
        self.medium_keywords = [
            "create", "build", "write", "generate", "code", "script", "function",
            "analyze", "compare", "debug", "fix", "optimize", "improve",
            "design", "plan", "implement", "develop", "setup", "configure",
            "modify", "update", "enhance", "refactor", "test", "validate"
        ]
        
        self.hard_keywords = [
            "system", "architecture", "framework", "complex", "advanced",
            "algorithm", "machine learning", "ai model", "database design",
            "microservices", "scalable", "production", "enterprise", "integration",
            "multi-step", "iterative", "autonomous", "agent", "workflow",
            "api", "backend", "frontend", "full stack", "distributed", "concurrent"
        ]
        
        self.complexity_indicators = [
            "multiple", "several", "various", "integrate", "combine", "merge",
            "pipeline", "workflow", "orchestration", "coordination", "management",
            "architecture", "design pattern", "best practices", "optimization"
        ]
        
        # Weights for scoring
        self.weights = {
            'easy': 1,
            'medium': 2,
            'hard': 3,
            'complexity': 2
        }
    
    def extract_features(self, problem: str) -> Dict[str, int]:
        """Extract ML-like features from problem text"""
        problem_lower = problem.lower()
        
        # Count keyword matches
        easy_score = sum(1 for kw in self.easy_keywords if kw in problem_lower)
        medium_score = sum(1 for kw in self.medium_keywords if kw in problem_lower)
        hard_score = sum(1 for kw in self.hard_keywords if kw in problem_lower)
        complexity_score = sum(1 for kw in self.complexity_indicators if kw in problem_lower)
        
        # Structural features
        word_count = len(problem.split())
        sentence_count = problem.count('.') + problem.count('!') + problem.count('?')
        char_count = len(problem)
        
        # Technical indicators
        tech_terms = sum(1 for term in ["api", "database", "algorithm", "security", "performance"] 
                         if term in problem_lower)
        
        return {
            'easy_score': easy_score,
            'medium_score': medium_score,
            'hard_score': hard_score,
            'complexity_score': complexity_score,
            'word_count': word_count,
            'sentence_count': sentence_count,
            'char_count': char_count,
            'tech_terms': tech_terms
        }
    
    def classify_difficulty(self, problem: str) -> str:
        """Classify problem difficulty using weighted scoring"""
        features = self.extract_features(problem)
        
        # Calculate weighted score
        total_score = (
            features['easy_score'] * self.weights['easy'] +
            features['medium_score'] * self.weights['medium'] +
            features['hard_score'] * self.weights['hard'] +
            features['complexity_score'] * self.weights['complexity']
        )
        
        # Adjust based on structural features
        if features['word_count'] > 50:
            total_score += 2
        elif features['word_count'] > 20:
            total_score += 1
            
        if features['sentence_count'] > 3:
            total_score += 1
            
        if features['tech_terms'] > 2:
            total_score += features['tech_terms']
        
        # Classification logic
        if total_score <= 2 or (features['easy_score'] >= 2 and 
                                features['medium_score'] == 0 and 
                                features['hard_score'] == 0):
            return "easy"
        elif total_score <= 6 or (features['medium_score'] >= 1 and 
                                 features['hard_score'] == 0):
            return "medium"
        else:
            return "hard"

# ================================
# DEEPSEEK-R1 AGENT MODE
# ================================

class DeepSeekAgent:
    """Advanced DeepSeek-R1 agent with iterative execution"""
    
    def __init__(self):
        self.max_iterations = 5
        self.convergence_threshold = 0.8
        self.multi_pass_enabled = True
        
    def execute_agent_mode(self, problem: str, max_iterations: int = 3) -> Dict[str, Any]:
        """Execute DeepSeek in agent mode with iterative refinement"""
        print(f"?? DeepSeek Agent Mode: Activated for '{problem[:50]}...'")
        
        current_solution = ""
        iteration = 0
        best_solution = ""
        best_confidence = 0.0
        
        while iteration < max_iterations:
            iteration += 1
            print(f"? Agent Iteration {iteration}/{max_iterations}")
            
            # Step 1: Deep analysis
            thought = self._deep_think(problem, current_solution, iteration)
            print(f"? Thought: {thought[:100]}...")
            
            # Step 2: Plan execution
            plan = self._create_plan(problem, thought, iteration)
            print(f"? Plan: {plan[:100]}...")
            
            # Step 3: Generate solution
            solution = self._generate_solution(problem, plan, iteration)
            
            # Step 4: Self-verification
            verification = self._verify_solution(solution, problem)
            confidence = verification.get('confidence', 0.5)
            
            print(f"? Verification Confidence: {confidence:.2f}")
            
            # Track best solution
            if confidence > best_confidence:
                best_solution = solution
                best_confidence = confidence
            
            # Check convergence
            if confidence >= self.convergence_threshold:
                print(f"? Solution converged at iteration {iteration}")
                return {
                    'solution': solution,
                    'iterations': iteration,
                    'confidence': confidence,
                    'verification': verification,
                    'thought_process': thought,
                    'plan': plan
                }
            
            current_solution = solution
            
        # Multi-pass generation for best result
        if self.multi_pass_enabled and best_confidence < 0.8:
            print(f"? Running multi-pass generation...")
            best_solution = self._multi_pass_generation(problem, best_solution)
        
        print(f"? Agent mode completed after {max_iterations} iterations")
        return {
            'solution': best_solution,
            'iterations': max_iterations,
            'confidence': best_confidence,
            'verification': verification,
            'thought_process': thought,
            'plan': plan
        }
    
    def _deep_think(self, problem: str, current_solution: str, iteration: int) -> str:
        """Deep thinking phase with structured analysis"""
        context = f"""Problem: {problem}
        
Iteration: {iteration}
Current Solution: {current_solution if current_solution else 'None yet'}

Think deeply about this problem. Analyze:
1. Core requirements and constraints
2. Potential approaches and their trade-offs
3. Key challenges and how to address them
4. Best practices and patterns to follow
5. Edge cases to consider
6. Performance and security implications

Provide structured analytical thinking."""
        
        messages = [
            {"role": "system", "content": "You are a deep reasoning AI. Provide analytical, structured thinking about problems."},
            {"role": "user", "content": context}
        ]
        
        response = call_deepseek_api(messages, "deepseek-r1")
        return response or "Thinking failed"
    
    def _create_plan(self, problem: str, thought: str, iteration: int) -> str:
        """Create detailed execution plan"""
        context = f"""Problem: {problem}
Analysis: {thought}

Create a step-by-step execution plan:
1. Break down the problem into logical steps
2. Define clear deliverables for each step
3. Identify dependencies between steps
4. Specify validation criteria
5. Estimate complexity and time
6. Consider alternative approaches

Return a structured, actionable plan."""
        
        messages = [
            {"role": "system", "content": "You are a planning expert. Create structured, actionable plans with clear steps."},
            {"role": "user", "content": context}
        ]
        
        response = call_deepseek_api(messages, "deepseek-r1")
        return response or "Planning failed"
    
    def _generate_solution(self, problem: str, plan: str, iteration: int) -> str:
        """Generate the actual solution"""
        context = f"""Problem: {problem}
Plan: {plan}

Based on the plan, generate the complete solution:
1. Follow the plan step by step
2. Write clean, production-ready code
3. Include comprehensive error handling
4. Add clear documentation and comments
5. Ensure the solution is complete and runnable
6. Consider scalability and maintainability

Return the full solution with proper formatting."""
        
        messages = [
            {"role": "system", "content": "You are an expert software engineer. Write clean, complete, production-ready solutions."},
            {"role": "user", "content": context}
        ]
        
        response = call_deepseek_api(messages, "deepseek-coder")
        return response or "Solution generation failed"
    
    def _verify_solution(self, solution: str, problem: str) -> Dict[str, Any]:
        """Self-verification of solution"""
        context = f"""Problem: {problem}
Solution: {solution}

Verify this solution thoroughly:
1. Does it solve the original problem completely?
2. Is the code correct and bug-free?
3. Are there edge cases not handled?
4. Is the solution efficient and well-structured?
5. Are there any security or performance issues?
6. Is the code maintainable and scalable?

Provide:
- Confidence score (0.0-1.0)
- Detailed analysis
- Identified issues (if any)
- Recommendations for improvement

Format your response with clear sections."""
        
        messages = [
            {"role": "system", "content": "You are a senior code reviewer. Provide detailed verification analysis with confidence scores."},
            {"role": "user", "content": context}
        ]
        
        response = call_deepseek_api(messages, "deepseek-r1")
        
        # Parse confidence from response
        confidence = 0.5
        if response and "confidence" in response.lower():
            try:
                match = re.search(r'confidence[:\s]*([0-9]*\.?[0-9]+)', response.lower())
                if match:
                    confidence = float(match.group(1))
                    confidence = min(max(confidence, 0.0), 1.0)
            except:
                pass
        
        return {
            'analysis': response or "Verification failed",
            'confidence': confidence
        }
    
    def _multi_pass_generation(self, problem: str, current_best: str) -> str:
        """Generate multiple solutions and choose the best"""
        solutions = []
        
        for i in range(2):  # Generate 2 additional solutions
            print(f"? Multi-pass generation {i+1}/2...")
            
            context = f"""Problem: {problem}
Current Best Solution: {current_best}

Generate an alternative solution that might be better:
1. Try a different approach or algorithm
2. Consider different design patterns
3. Optimize for different aspects (performance, readability, maintainability)
4. Address any potential issues in the current solution

Provide a complete, alternative solution."""
            
            messages = [
                {"role": "system", "content": "You are an innovative software architect. Generate alternative solutions to problems."},
                {"role": "user", "content": context}
            ]
            
            solution = call_deepseek_api(messages, "deepseek-coder")
            if solution:
                verification = self._verify_solution(solution, problem)
                solutions.append({
                    'solution': solution,
                    'confidence': verification['confidence'],
                    'analysis': verification['analysis']
                })
        
        # Choose the best solution
        if solutions:
            best = max(solutions, key=lambda x: x['confidence'])
            if best['confidence'] > 0.7:
                print(f"? Multi-pass found better solution with confidence: {best['confidence']:.2f}")
                return best['solution']
        
        return current_best

# ================================
# SMART ROUTING SYSTEM
# ================================

class SmartRouter:
    """Intelligent routing system with fallback mechanisms"""
    
    def __init__(self):
        self.classifier = DifficultyClassifier()
        self.deepseek_agent = DeepSeekAgent()
        self.fallback_enabled = True
        self.performance_stats = {
            'easy': {'groq': 0, 'deepseek': 0, 'openai': 0},
            'medium': {'groq': 0, 'deepseek': 0, 'openai': 0},
            'hard': {'groq': 0, 'deepseek': 0, 'openai': 0}
        }
        
    def solve(self, problem: str) -> Dict[str, Any]:
        """Main smart routing function with ML classification"""
        print(f"? Analyzing problem: {problem[:50]}...")
        
        # Classify difficulty using ML classifier
        difficulty = self.classifier.classify_difficulty(problem)
        print(f"? Difficulty classified as: {difficulty.upper()}")
        
        # Route based on difficulty with smart routing
        if difficulty == "easy":
            result = self._solve_easy(problem)
        elif difficulty == "medium":
            result = self._solve_medium(problem)
        elif difficulty == "hard":
            result = self._solve_hard(problem)
        else:
            result = self._solve_medium(problem)  # Default fallback
        
        # Update performance stats
        if result and 'model_used' in result:
            self.performance_stats[difficulty][result['model_used'].lower()] += 1
        
        return result
    
    def solve_with_context(self, problem: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Enhanced solving with LLM brain context"""
        print(f"? Solving with enhanced context: {problem[:50]}...")
        
        difficulty = context.get('difficulty', 'medium')
        optimal_model = context.get('optimal_model', None)
        enhanced_problem = context.get('enhanced_problem', problem)
        thinking = context.get('thinking', {})
        
        print(f"? Using optimal model: {optimal_model}")
        
        # Check if frontend request for special handling
        is_frontend = thinking.get('is_frontend', False)
        detected_language = thinking.get('language_preference', 'python')
        
        # Route based on optimal model selection
        if optimal_model == 'groq':
            result = self._solve_easy(enhanced_problem)
        elif optimal_model == 'deepseek-coder':
            if is_frontend:
                result = self._solve_frontend_with_images(enhanced_problem, detected_language, thinking)
            else:
                result = self._solve_medium_coding(enhanced_problem, thinking)
        elif optimal_model == 'deepseek-agent':
            result = self._solve_hard_with_context(enhanced_problem, context)
        elif optimal_model == 'openai-gpt4':
            result = self._solve_hard_with_openai(enhanced_problem, context)
        else:
            # Fallback to difficulty-based routing
            if difficulty == "easy":
                result = self._solve_easy(enhanced_problem)
            elif difficulty == "medium":
                if is_frontend:
                    result = self._solve_frontend_with_images(enhanced_problem, detected_language, thinking)
                else:
                    result = self._solve_medium_with_thinking(enhanced_problem, thinking)
            elif difficulty == "hard":
                result = self._solve_hard_with_context(enhanced_problem, context)
            else:
                result = self._solve_medium(enhanced_problem)
        
        # Add context information to result
        if result:
            result['optimal_model'] = optimal_model
            result['enhanced_problem_used'] = enhanced_problem != problem
        
        # Update performance stats
        if result and 'model_used' in result:
            self.performance_stats[difficulty][result['model_used'].lower()] += 1
        
        return result
    
    def _solve_easy(self, problem: str) -> Dict[str, Any]:
        """Easy problems -> Groq (fast)"""
        print(f"? Easy problem - Using Groq for fast response")
        
        messages = [
            {"role": "system", "content": "You are a helpful AI assistant. Provide quick, accurate answers to simple questions."},
            {"role": "user", "content": problem}
        ]
        
        result = call_groq_api(messages, "llama-3.3-70b-versatile")
        
        if result:
            return {
                'solution': result,
                'model_used': 'Groq',
                'difficulty': 'easy',
                'iterations': 1,
                'confidence': 0.8
            }
        
        # Fallback to DeepSeek
        return self._fallback_to_deepseek(problem, "easy")
    
    def _solve_medium(self, problem: str) -> Dict[str, Any]:
        """Medium problems -> DeepSeek-R1"""
        print(f"? Medium problem - Using DeepSeek-R1")
        
        messages = [
            {"role": "system", "content": "You are DeepSeek-R1, a reasoning model. Provide well-structured, thoughtful solutions to medium-complexity problems."},
            {"role": "user", "content": problem}
        ]
        
        result = call_deepseek_api(messages, "deepseek-r1")
        
        if result:
            return {
                'solution': result,
                'model_used': 'DeepSeek-R1',
                'difficulty': 'medium',
                'iterations': 1,
                'confidence': 0.7
            }
        
        # Fallback to Groq
        return self._fallback_to_groq(problem, "medium")
    
    def _solve_hard(self, problem: str) -> Dict[str, Any]:
        """Hard problems -> DeepSeek Agent Mode with fallback"""
        print(f"? Hard problem - Using DeepSeek Agent Mode")
        
        try:
            result = self.deepseek_agent.execute_agent_mode(problem)
            
            # Check if result is successful
            if result['confidence'] >= 0.6:
                return {
                    'solution': result['solution'],
                    'model_used': 'DeepSeek-Agent',
                    'difficulty': 'hard',
                    'iterations': result['iterations'],
                    'confidence': result['confidence'],
                    'thought_process': result.get('thought_process', ''),
                    'plan': result.get('plan', ''),
                    'verification': result.get('verification', {})
                }
            
            print(f"? DeepSeek Agent confidence low: {result['confidence']}")
            
        except Exception as e:
            print(f"? DeepSeek Agent failed: {e}")
        
        # Fallback to OpenAI GPT
        if self.fallback_enabled and API_AVAILABLE:
            print(f"? Fallback to OpenAI GPT-4")
            return self._fallback_to_openai(problem, "hard")
        
        # Final fallback to Groq
        return self._fallback_to_groq(problem, "hard")
    
    def _fallback_to_deepseek(self, problem: str, difficulty: str) -> Dict[str, Any]:
        """Fallback to DeepSeek"""
        print(f"? Fallback to DeepSeek")
        
        messages = [
            {"role": "system", "content": "You are DeepSeek. Provide the best solution you can."},
            {"role": "user", "content": problem}
        ]
        
        result = call_deepseek_api(messages, "deepseek-r1")
        
        if result:
            return {
                'solution': result,
                'model_used': 'DeepSeek-Fallback',
                'difficulty': difficulty,
                'iterations': 1,
                'confidence': 0.6
            }
        
        return {'solution': 'All models failed', 'model_used': 'None', 'difficulty': difficulty}
    
    def _solve_medium_coding(self, problem: str, thinking: Dict[str, Any]) -> Dict[str, Any]:
        """Medium coding problems with thinking context"""
        print(f"? Medium coding problem - Using DeepSeek-Coder with thinking")
        
        thinking_context = thinking.get('analysis', '')
        requirements = thinking.get('requirements', [])
        detected_language = thinking.get('language_preference', 'python')
        
        enhanced_prompt = f"""Problem: {problem}

Analysis Context: {thinking_context}

Requirements: {chr(10).join(requirements[:3])}

DETECTED LANGUAGE: {detected_language}

Based on the analysis and requirements, provide a complete solution in {detected_language}:
1. Follow the requirements exactly
2. Write clean, well-structured {detected_language} code
3. Include proper error handling
4. Add clear documentation
5. Consider the problem complexity
6. Use {detected_language} best practices and idioms

IMPORTANT: Generate code ONLY in {detected_language}. Do not use Python unless {detected_language} is python.

Provide a comprehensive solution."""
        
        messages = [
            {"role": "system", "content": "You are DeepSeek-Coder, an expert programming assistant. Use the analysis to provide accurate solutions."},
            {"role": "user", "content": enhanced_prompt}
        ]
        
        result = call_deepseek_api(messages, "deepseek-coder")
        
        if result:
            return {
                'solution': result,
                'model_used': 'DeepSeek-Coder',
                'difficulty': 'medium',
                'iterations': 1,
                'confidence': 0.75
            }
        
        return self._fallback_to_groq(problem, "medium")
    
    def _solve_medium_with_thinking(self, problem: str, thinking: Dict[str, Any]) -> Dict[str, Any]:
        """Medium problems with thinking context"""
        print(f"? Medium problem with thinking - Using DeepSeek-R1")
        
        thinking_context = thinking.get('analysis', '')
        
        enhanced_prompt = f"""Problem: {problem}

Analysis Context: {thinking_context}

Using the analysis above, provide a thoughtful solution:
1. Address the core requirements identified
2. Follow the recommended approach
3. Consider the complexity assessment
4. Provide a complete, well-structured answer

Use the thinking context to give a better solution."""
        
        messages = [
            {"role": "system", "content": "You are DeepSeek-R1. Use the analysis context to provide superior solutions."},
            {"role": "user", "content": enhanced_prompt}
        ]
        
        result = call_deepseek_api(messages, "deepseek-r1")
        
        if result:
            return {
                'solution': result,
                'model_used': 'DeepSeek-R1',
                'difficulty': 'medium',
                'iterations': 1,
                'confidence': 0.7
            }
        
        return self._fallback_to_groq(problem, "medium")
    
    def _solve_hard_with_context(self, problem: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Hard problems with full LLM brain context"""
        print(f"? Hard problem with full context - Using DeepSeek Agent Mode")
        
        thinking = context.get('thinking', {})
        expected_solution = context.get('expected_solution', '')
        enhanced_problem = context.get('enhanced_problem', problem)
        
        try:
            # Enhanced agent mode with context
            result = self.deepseek_agent.execute_agent_mode_with_context(
                enhanced_problem, 
                thinking, 
                expected_solution
            )
            
            if result['confidence'] >= 0.6:
                return {
                    'solution': result['solution'],
                    'model_used': 'DeepSeek-Agent-Enhanced',
                    'difficulty': 'hard',
                    'iterations': result['iterations'],
                    'confidence': result['confidence'],
                    'thought_process': result.get('thought_process', ''),
                    'plan': result.get('plan', ''),
                    'verification': result.get('verification', {}),
                    'context_used': True
                }
            
            print(f"? Enhanced DeepSeek Agent confidence low: {result['confidence']}")
            
        except Exception as e:
            print(f"? Enhanced DeepSeek Agent failed: {e}")
        
        # Fallback to regular hard solve
        return self._solve_hard(problem)
    
    def _solve_hard_with_openai(self, problem: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Hard problems with OpenAI GPT-4 and context"""
        print(f"? Hard problem - Using OpenAI GPT-4 with context")
        
        thinking = context.get('thinking', {})
        expected_solution = context.get('expected_solution', '')
        
        enhanced_prompt = f"""Problem: {problem}

LLM Brain Analysis: {thinking.get('analysis', '')}

Expected Solution Outline: {expected_solution}

You are GPT-4, a highly capable AI. Use the analysis and expected solution to provide an excellent solution:
1. Address all requirements from the analysis
2. Follow the recommended approach
3. Include all expected components
4. Provide a production-ready solution
5. Consider scalability and best practices

Use the context to deliver a comprehensive, high-quality solution."""
        
        messages = [
            {"role": "system", "content": "You are GPT-4. Use the provided analysis and context to create exceptional solutions."},
            {"role": "user", "content": enhanced_prompt}
        ]
        
        try:
            response = client.chat.completions.create(
                model="gpt-4",
                messages=messages,
                temperature=0.2,
                max_tokens=4000
            )
            result = response.choices[0].message.content
            
            return {
                'solution': result,
                'model_used': 'OpenAI-GPT4-Enhanced',
                'difficulty': 'hard',
                'iterations': 1,
                'confidence': 0.85,
                'context_used': True
            }
        except Exception as e:
            print(f"? OpenAI enhanced failed: {e}")
            return self._fallback_to_openai(problem, "hard")
    
    def _fallback_to_groq(self, problem: str, difficulty: str) -> Dict[str, Any]:
        """Fallback to Groq"""
        print(f"? Fallback to Groq")
        
        messages = [
            {"role": "system", "content": "You are Groq. Provide the best solution you can."},
            {"role": "user", "content": problem}
        ]
        
        result = call_groq_api(messages, "llama-3.3-70b-versatile")
        
        if result:
            return {
                'solution': result,
                'model_used': 'Groq-Fallback',
                'difficulty': difficulty,
                'iterations': 1,
                'confidence': 0.5
            }
        
        return {'solution': 'All models failed', 'model_used': 'None', 'difficulty': difficulty}
    
    def _fallback_to_openai(self, problem: str, difficulty: str) -> Dict[str, Any]:
        """Fallback to OpenAI"""
        print(f"? Fallback to OpenAI GPT-4")
        
        messages = [
            {"role": "system", "content": "You are GPT-4, a highly capable AI. Provide an excellent solution to this difficult problem."},
            {"role": "user", "content": problem}
        ]
        
        try:
            response = client.chat.completions.create(
                model="gpt-4",
                messages=messages,
                temperature=0.2,
                max_tokens=4000
            )
            result = response.choices[0].message.content
            
            return {
                'solution': result,
                'model_used': 'OpenAI-GPT4-Fallback',
                'difficulty': difficulty,
                'iterations': 1,
                'confidence': 0.8
            }
        except Exception as e:
            print(f"? OpenAI fallback failed: {e}")
            return self._fallback_to_groq(problem, difficulty)
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        return self.performance_stats
    
    def reset_stats(self):
        """Reset performance statistics"""
        self.performance_stats = {
            'easy': {'groq': 0, 'deepseek': 0, 'openai': 0},
            'medium': {'groq': 0, 'deepseek': 0, 'openai': 0},
            'hard': {'groq': 0, 'deepseek': 0, 'openai': 0}
        }

# ================================
# LLM BRAIN THINKING ENGINE
# ================================

class LLMBrain:
    """Advanced LLM brain for deep thinking and problem analysis"""
    
    def __init__(self):
        self.thinking_models = {
            'analysis': 'deepseek-r1',
            'planning': 'deepseek-r1', 
            'coding': 'deepseek-coder',
            'verification': 'deepseek-r1'
        }
    
    def think_about_problem(self, problem: str) -> Dict[str, Any]:
        """Deep thinking about user problem before solving"""
        print(f"? LLM Brain: Analyzing problem deeply...")
        
        # Detect programming language from user request FIRST
        detected_language = self._detect_programming_language(problem)
        
        thinking_prompt = f"""You are an advanced AI brain. Analyze this user problem deeply:

PROBLEM: {problem}
DETECTED LANGUAGE: {detected_language}

Think step by step:
1. What is user actually asking for?
2. What are core requirements?
3. What is the expected functionality?
4. What programming language should be used? (User specified: {detected_language})
5. What is the complexity level?
6. What approach should be taken?
7. What are potential challenges?
8. Is this a frontend/webpage request that needs images?

Provide structured analysis with:
- Problem Understanding
- Requirements Analysis  
- Language Preference (Use {detected_language} if specified)
- Complexity Assessment
- Recommended Approach
- Potential Challenges
- Frontend Requirements (if webpage requested)

IMPORTANT: If user specifies a programming language, you MUST use that language for code generation. Do not default to Python.

Format your response clearly."""
        
        messages = [
            {"role": "system", "content": "You are an expert problem analyst. Provide deep, structured analysis of user problems."},
            {"role": "user", "content": thinking_prompt}
        ]
        
        analysis = call_deepseek_api(messages, self.thinking_models['analysis'])
        
        return {
            'analysis': analysis or "Analysis failed",
            'problem_understanding': self._extract_understanding(analysis),
            'requirements': self._extract_requirements(analysis),
            'complexity': self._extract_complexity(analysis),
            'approach': self._extract_approach(analysis),
            'language_preference': detected_language,  # Use direct detection
            'is_frontend': self._is_frontend_request(problem)
        }
    
    def create_problem_statement(self, problem: str, thinking: Dict[str, Any]) -> str:
        """Create enhanced problem statement based on thinking"""
        detected_language = thinking.get('language_preference', 'python')
        is_frontend = thinking.get('is_frontend', False)
        
        enhanced_prompt = f"""Based on the analysis, create an enhanced problem statement:

Original Problem: {problem}
Detected Language: {detected_language}
Frontend Request: {is_frontend}

Analysis: {thinking.get('analysis', '')}

Create a detailed problem statement that includes:
1. Clear problem definition
2. Specific requirements
3. Expected functionality
4. Success criteria
5. Technical considerations
6. Language requirements (Use {detected_language} for implementation)
7. Frontend specifications (if applicable)

This will be used to generate the best solution in the correct language."""
        
        messages = [
            {"role": "system", "content": "You are a technical writer. Create clear, detailed problem statements with language specifications."},
            {"role": "user", "content": enhanced_prompt}
        ]
        
        enhanced_statement = call_deepseek_api(messages, self.thinking_models['planning'])
        return enhanced_statement or problem
    
    def determine_expected_solution(self, problem: str, difficulty: str, thinking: Dict[str, Any]) -> str:
        """Generate expected solution outline for complex problems"""
        if difficulty in ['easy', 'medium']:
            return None
        
        expected_prompt = f"""For this complex problem, outline what the expected solution should include:

Problem: {problem}
Difficulty: {difficulty}
Analysis: {thinking.get('analysis', '')}

Provide expected solution outline:
1. Core components needed
2. Key features to implement
3. Architecture approach
4. Code structure expected
5. Testing requirements
6. Documentation needed

This helps validate the final solution quality."""
        
        messages = [
            {"role": "system", "content": "You are a solution architect. Define what comprehensive solutions should include."},
            {"role": "user", "content": expected_prompt}
        ]
        
        expected_solution = call_deepseek_api(messages, self.thinking_models['planning'])
        return expected_solution
    
    def select_optimal_model(self, problem: str, difficulty: str, user_functionality: str) -> str:
        """Select optimal model based on user functionality needs"""
        functionality_lower = user_functionality.lower()
        
        # Model selection logic based on functionality
        if any(word in functionality_lower for word in ['quick', 'fast', 'simple', 'basic']):
            return 'groq'
        elif any(word in functionality_lower for word in ['coding', 'programming', 'algorithm', 'technical']):
            return 'deepseek-coder'
        elif any(word in functionality_lower for word in ['complex', 'advanced', 'architecture', 'system']):
            return 'deepseek-agent'
        elif any(word in functionality_lower for word in ['critical', 'important', 'production', 'accurate']):
            return 'openai-gpt4'
        else:
            # Default based on difficulty
            if difficulty == 'easy':
                return 'groq'
            elif difficulty == 'medium':
                return 'deepseek-r1'
            else:
                return 'deepseek-agent'
    
    def _extract_understanding(self, analysis: str) -> str:
        """Extract problem understanding from analysis"""
        if analysis and "Problem Understanding" in analysis:
            try:
                start = analysis.find("Problem Understanding")
                end = analysis.find("Requirements Analysis", start)
                return analysis[start:end].strip()
            except:
                pass
        return "Understanding analysis not available"
    
    def _extract_requirements(self, analysis: str) -> List[str]:
        """Extract requirements from analysis"""
        if analysis and "Requirements" in analysis:
            try:
                start = analysis.find("Requirements")
                end = analysis.find("Complexity", start)
                req_text = analysis[start:end]
                # Extract bullet points or numbered items
                requirements = []
                for line in req_text.split('\n'):
                    if line.strip() and (line.strip().startswith('-') or line.strip().startswith('*') or 
                                       (line.strip() and line.strip()[0].isdigit() and '.' in line.strip()[:3])):
                        requirements.append(line.strip())
                return requirements[:5]  # Return top 5 requirements
            except:
                pass
        return ["Requirements analysis not available"]
    
    def _extract_complexity(self, analysis: str) -> str:
        """Extract complexity assessment from analysis"""
        if analysis and "Complexity" in analysis:
            try:
                start = analysis.find("Complexity")
                end = analysis.find("Approach", start)
                return analysis[start:end].strip()
            except:
                pass
        return "Complexity: Medium"
    
    def _extract_approach(self, analysis: str) -> str:
        """Extract recommended approach from analysis"""
        if analysis and "Approach" in analysis:
            try:
                start = analysis.find("Approach")
                return analysis[start:].strip()
            except:
                pass
        return "Standard approach recommended"
    
    def _extract_language_preference(self, analysis: str) -> str:
        """Extract language preference from LLM analysis"""
        if not analysis:
            return 'python'
        
        # Look for language preference in analysis
        analysis_lower = analysis.lower()
        
        # Check for explicit language mentions in analysis
        language_patterns = {
            'javascript': ['javascript', 'js', 'node', 'nodejs', 'react', 'vue', 'angular'],
            'python': ['python', 'django', 'flask', 'fastapi', 'pandas', 'numpy'],
            'java': ['java', 'spring', 'maven', 'gradle'],
            'c++': ['c++', 'cpp', 'qt', 'unreal'],
            'c#': ['c#', 'csharp', '.net', 'asp.net', 'unity'],
            'php': ['php', 'laravel', 'wordpress'],
            'ruby': ['ruby', 'rails'],
            'go': ['go', 'golang'],
            'rust': ['rust'],
            'typescript': ['typescript', 'ts'],
            'swift': ['swift'],
            'kotlin': ['kotlin'],
            'scala': ['scala'],
            'r': ['r programming', 'r language'],
            'html': ['html', 'html5', 'css', 'scss', 'sass'],
            'sql': ['sql', 'mysql', 'postgresql', 'mongodb'],
            'bash': ['bash', 'shell', 'linux', 'ubuntu'],
            'powershell': ['powershell', 'windows'],
        }
        
        # Extract language preference from analysis
        for language, keywords in language_patterns.items():
            for keyword in keywords:
                if f'language preference: {language}' in analysis_lower or f'use {language}' in analysis_lower:
                    return language
                elif f'{keyword}' in analysis_lower and language in analysis_lower:
                    return language
        
        # Look for "Language Preference" section
        if "language preference" in analysis_lower:
            for language in language_patterns.keys():
                if language in analysis_lower:
                    return language
        
        # Default to python if no preference found
        return 'python'
    
    def _detect_programming_language(self, problem: str) -> str:
        """Detect programming language from user request"""
        problem_lower = problem.lower()
        
        # Language keywords mapping
        language_patterns = {
            'javascript': ['javascript', 'js', 'node', 'nodejs', 'react', 'vue', 'angular'],
            'python': ['python', 'django', 'flask', 'fastapi', 'pandas', 'numpy'],
            'java': ['java', 'spring', 'maven', 'gradle'],
            'c++': ['c++', 'cpp', 'qt', 'unreal'],
            'c#': ['c#', 'csharp', '.net', 'asp.net', 'unity'],
            'php': ['php', 'laravel', 'wordpress'],
            'ruby': ['ruby', 'rails'],
            'go': ['go', 'golang'],
            'rust': ['rust'],
            'typescript': ['typescript', 'ts'],
            'swift': ['swift'],
            'kotlin': ['kotlin'],
            'scala': ['scala'],
            'r': ['r programming', 'r language'],
            'html': ['html', 'html5', 'css', 'scss', 'sass'],
            'sql': ['sql', 'mysql', 'postgresql', 'mongodb'],
            'bash': ['bash', 'shell', 'linux', 'ubuntu'],
            'powershell': ['powershell', 'windows'],
        }
        
        # Check for explicit language mentions
        for language, keywords in language_patterns.items():
            for keyword in keywords:
                if f' in {language}' in problem_lower or f'{keyword} ' in problem_lower:
                    return language
        
        # Check for language-specific patterns
        if any(word in problem_lower for word in ['webpage', 'website', 'frontend', 'ui', 'interface']):
            if any(word in problem_lower for word in ['react', 'vue', 'angular', 'javascript']):
                return 'javascript'
            elif any(word in problem_lower for word in ['html', 'css']):
                return 'html'
        
        # Check for database queries
        if any(word in problem_lower for word in ['database', 'query', 'sql']):
            return 'sql'
        
        # Default to Python if no language specified
        return 'python'
    
    def _is_frontend_request(self, problem: str) -> bool:
        """Check if user is requesting frontend/webpage development"""
        problem_lower = problem.lower()
        frontend_keywords = [
            'webpage', 'website', 'frontend', 'ui', 'interface', 'web design',
            'landing page', 'portfolio', 'blog', 'ecommerce', 'dashboard',
            'responsive', 'mobile friendly', 'modern design'
        ]
        return any(keyword in problem_lower for keyword in frontend_keywords)
    
    def _generate_frontend_with_images(self, problem: str, language: str, thinking: Dict[str, Any]) -> str:
        """Generate frontend webpage with images"""
        print(f"? Frontend request detected - Generating webpage with images")
        
        thinking_context = thinking.get('analysis', '')
        requirements = thinking.get('requirements', [])
        
        enhanced_prompt = f"""User wants to create a webpage with images.

PROBLEM: {problem}
LANGUAGE: {language}
ANALYSIS: {thinking_context}

Requirements:
{chr(10).join(requirements[:5])}

Create a complete, modern webpage that includes:
1. Responsive design using {language}
2. Modern CSS styling with animations
3. High-quality placeholder images from Unsplash/Picsum
4. Interactive elements and smooth transitions
5. Mobile-friendly layout
6. Professional color scheme and typography
7. Proper semantic HTML structure
8. Accessibility features (ARIA labels, alt text)
9. Meta tags for SEO
10. Cross-browser compatibility

For images, use:
- High-quality placeholder URLs from picsum.photos
- Proper alt text for accessibility
- Responsive image sizing
- Lazy loading for performance
- Modern image effects (hover, overlays)

Generate complete HTML/CSS/JavaScript code that:
- Works immediately when saved as .html file
- Includes all necessary styles and scripts inline
- Has professional appearance
- Is fully responsive
- Includes beautiful placeholder images
- Has smooth interactions and animations

IMPORTANT: Generate code in {language} only. Do not mix languages unless necessary (HTML+CSS+JS is acceptable for webpages)."""

# ================================
# MAIN ADVANCED AI AGENT
# ================================

class AdvancedAIAgent:
    """Main Advanced AI Agent with LLM brain thinking capabilities"""
    
    def __init__(self):
        self.router = SmartRouter()
        self.llm_brain = LLMBrain()
        self.session_stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'avg_confidence': 0.0,
            'thinking_time': 0.0
        }
        
    def solve_problem(self, problem: str, user_functionality: str = "") -> Dict[str, Any]:
        """Enhanced main interface with LLM brain thinking"""
        start_time = time.time()
        thinking_start = time.time()
        self.session_stats['total_requests'] += 1
        
        print(f"? Advanced AI: Starting LLM Brain analysis...")
        
        try:
            # Step 1: LLM Brain Thinking Phase
            thinking = self.llm_brain.think_about_problem(problem)
            thinking_time = time.time() - thinking_start
            self.session_stats['thinking_time'] += thinking_time
            
            print(f"? LLM Brain completed thinking in {thinking_time:.2f}s")
            
            # Step 2: Enhanced Problem Statement
            enhanced_problem = self.llm_brain.create_problem_statement(problem, thinking)
            
            # Step 3: Difficulty Classification (using enhanced problem)
            difficulty = self.router.classifier.classify_difficulty(enhanced_problem)
            print(f"? Classified as: {difficulty.upper()}")
            
            # Step 4: Optimal Model Selection
            optimal_model = self.llm_brain.select_optimal_model(problem, difficulty, user_functionality)
            print(f"? Selected optimal model: {optimal_model}")
            
            # Step 5: Expected Solution Generation (for complex problems)
            expected_solution = None
            if difficulty == 'hard':
                expected_solution = self.llm_brain.determine_expected_solution(
                    problem, difficulty, thinking
                )
            
            # Step 6: Solve with Enhanced Context
            enhanced_context = {
                'original_problem': problem,
                'enhanced_problem': enhanced_problem,
                'thinking': thinking,
                'difficulty': difficulty,
                'optimal_model': optimal_model,
                'expected_solution': expected_solution
            }
            
            result = self.router.solve_with_context(enhanced_problem, enhanced_context)
            
            if result and result.get('solution') and result['solution'] != 'All models failed':
                self.session_stats['successful_requests'] += 1
                
                # Calculate average confidence
                if 'confidence' in result:
                    current_avg = self.session_stats['avg_confidence']
                    new_confidence = result['confidence']
                    successful = self.session_stats['successful_requests']
                    self.session_stats['avg_confidence'] = (current_avg * (successful - 1) + new_confidence) / successful
                
                # Add enhanced result information
                result['execution_time'] = time.time() - start_time
                result['thinking_time'] = thinking_time
                result['success'] = True
                result['llm_brain_analysis'] = thinking
                result['enhanced_problem'] = enhanced_problem
                result['expected_solution'] = expected_solution
                
                return result
            else:
                self.session_stats['failed_requests'] += 1
                return {
                    'solution': 'Failed to solve problem',
                    'model_used': 'None',
                    'difficulty': difficulty,
                    'success': False,
                    'execution_time': time.time() - start_time,
                    'thinking_time': thinking_time,
                    'error': 'All models failed',
                    'llm_brain_analysis': thinking
                }
                
        except Exception as e:
            self.session_stats['failed_requests'] += 1
            return {
                'solution': f'Error occurred: {str(e)}',
                'model_used': 'None',
                'difficulty': 'unknown',
                'success': False,
                'execution_time': time.time() - start_time,
                'thinking_time': time.time() - thinking_start,
                'error': str(e)
            }
    
    def get_session_stats(self) -> Dict[str, Any]:
        """Get current session statistics"""
        return {
            **self.session_stats,
            'performance_stats': self.router.get_performance_stats(),
            'success_rate': (self.session_stats['successful_requests'] / 
                          max(self.session_stats['total_requests'], 1)) * 100
        }
    
    def reset_session_stats(self):
        """Reset session statistics"""
        self.session_stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'avg_confidence': 0.0
        }
        self.router.reset_stats()

# ================================
# GLOBAL INSTANCE
# ================================

# Create global advanced AI agent instance
advanced_agent = AdvancedAIAgent()

# ================================
# UTILITY FUNCTIONS
# ================================

def solve_with_advanced_ai(problem: str) -> Dict[str, Any]:
    """Convenience function to solve problems with advanced AI"""
    return advanced_agent.solve_problem(problem)

def get_ai_stats() -> Dict[str, Any]:
    """Get AI performance statistics"""
    return advanced_agent.get_session_stats()

def reset_ai_stats():
    """Reset AI statistics"""
    advanced_agent.reset_session_stats()

# ================================
# PROMPT TEMPLATES
# ================================

VISHV_ADVANCED_PROMPT = """
You are VISHV AI Coding Engine powered primarily by DeepSeek-R1.

Your role is to analyze coding problems, classify their difficulty, and solve them using structured reasoning and agent-based execution.

STRICT INSTRUCTIONS:

Always follow step-by-step reasoning before producing code
Always classify the difficulty correctly
For hard problems, you MUST:
Break the problem into sub-problems
Plan the solution before coding
Iteratively generate, test, and debug code
Always verify your own output before finalizing
Avoid hallucination - if unsure, reason more instead of guessing

Execution Strategy:

Easy -> Direct solution
Medium -> Explain approach then code
Hard -> Enter full agent loop (plan -> code -> test -> debug -> optimize)

Validation:

Dry run with sample inputs
Check edge cases
Ensure correctness

Output Format (STRICT):
Difficulty: <Easy/Medium/Hard>
Reason:
Plan:
Code:
Explanation:
"""

if __name__ == "__main__":
    # Test the advanced AI agent
    print("?? Advanced AI Agent System Ready!")
    print("? Features:")
    print("  - ML Difficulty Classifier")
    print("  - DeepSeek-R1 Agent Mode")
    print("  - Smart Routing with Fallback")
    print("  - Self-Verification")
    print("  - Multi-Pass Generation")
    print("  - Performance Tracking")
    
    # Example usage
    test_problems = [
        "What is Python?",
        "Create a function to sort a list",
        "Build a scalable microservices architecture for e-commerce"
    ]
    
    for problem in test_problems:
        print(f"\n? Testing: {problem}")
        result = solve_with_advanced_ai(problem)
        print(f"? Model: {result.get('model_used', 'Unknown')}")
        print(f"? Difficulty: {result.get('difficulty', 'Unknown')}")
        print(f"? Confidence: {result.get('confidence', 0):.2f}")
        print(f"? Success: {result.get('success', False)}")
