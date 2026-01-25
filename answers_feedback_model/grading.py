"""
Grading functions for Mistral EngSAF Model
Handles prompt creation, inference, and result extraction
"""
import re
import logging
import torch
from typing import Optional, Dict, List, Any

from config import Config, get_config
from model_loader import get_model_loader

logger = logging.getLogger(__name__)


class Grader:
    """Main grading class"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize grader
        
        Args:
            config: Configuration object. If None, uses global config.
        """
        self.config = config or get_config()
        self.model_loader = get_model_loader(self.config)
        self._model = None
        self._tokenizer = None
    
    @property
    def model(self):
        """Lazy load model"""
        if self._model is None:
            self._model, self._tokenizer = self.model_loader.load_model()
        return self._model
    
    @property
    def tokenizer(self):
        """Lazy load tokenizer"""
        if self._tokenizer is None:
            self._model, self._tokenizer = self.model_loader.load_model()
        return self._tokenizer
    
    @property
    def device(self):
        """Get device"""
        return self.model_loader.device
    
    def create_prompt(
        self, 
        question: str, 
        student_answer: str, 
        rubric: Optional[str] = None
    ) -> str:
        """
        Create grading prompt
        
        Args:
            question: The question text
            student_answer: Student's answer
            rubric: Optional custom rubric. Uses default if None.
            
        Returns:
            Formatted prompt string
        """
        if rubric is None:
            rubric = self.config.grading.default_rubric
        
        user_prompt = f"""Question: {question}
Student Answer: {student_answer}

Please grade this answer and provide feedback."""
        
        prompt = f"<s>[INST] {rubric}\n\n{user_prompt} [/INST]"
        return prompt
    
    def extract_score(self, response_text: str) -> Optional[int]:
        """
        Extract score from model response
        
        Args:
            response_text: Full model response text
            
        Returns:
            Extracted score (0-5) or None if not found
        """
        patterns = [
            r'Score:\s*(\d+)',
            r'score:\s*(\d+)',
            r'Score\s*(\d+)',
            r'(\d+)\s*out\s*of',
            r'Grade:\s*(\d+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response_text, re.IGNORECASE)
            if match:
                try:
                    score = int(match.group(1))
                    return max(0, min(5, score))  # Clamp to 0-5
                except ValueError:
                    continue
        
        # Fallback: find first number
        numbers = re.findall(r'\d+', response_text)
        if numbers:
            try:
                score = int(numbers[0])
                return max(0, min(5, score))
            except ValueError:
                pass
        
        return None
    
    def extract_feedback(self, response_text: str) -> str:
        """
        Extract feedback from model response
        
        Args:
            response_text: Full model response text
            
        Returns:
            Extracted feedback text
        """
        patterns = [
            r'Feedback:\s*(.+?)(?:\n|$)',
            r'feedback:\s*(.+?)(?:\n|$)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response_text, re.IGNORECASE | re.DOTALL)
            if match:
                return match.group(1).strip()
        
        # Return everything after first newline
        lines = response_text.split('\n')
        if len(lines) > 1:
            return '\n'.join(lines[1:]).strip()
        
        return response_text.strip()
    
    def grade_answer(
        self,
        question: str,
        student_answer: str,
        rubric: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        show_full_response: bool = False
    ) -> Dict[str, Any]:
        """
        Grade a single student answer
        
        Args:
            question: The question text
            student_answer: Student's answer
            rubric: Optional custom rubric (uses default if None)
            temperature: Sampling temperature (uses config if None)
            top_p: Nucleus sampling (uses config if None)
            max_new_tokens: Max tokens to generate (uses config if None)
            show_full_response: If True, also return full model response
            
        Returns:
            Dict with 'score' and 'feedback' (and 'full_response' if requested)
        """
        self.model.eval()
        
        # Use config defaults if not specified
        temp = temperature if temperature is not None else self.config.inference.temperature
        tp = top_p if top_p is not None else self.config.inference.top_p
        mnt = max_new_tokens if max_new_tokens is not None else self.config.inference.max_new_tokens
        
        # Create prompt
        prompt = self.create_prompt(question, student_answer, rubric)
        
        # Tokenize
        inputs = self.tokenizer(
            prompt, 
            return_tensors='pt', 
            truncation=True, 
            max_length=self.config.inference.max_length
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=mnt,
                temperature=temp,
                top_p=tp,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract score and feedback
        score = self.extract_score(generated_text)
        feedback = self.extract_feedback(generated_text)
        
        result = {
            'score': score,
            'feedback': feedback
        }
        
        if show_full_response:
            result['full_response'] = generated_text
        
        return result
    
    def grade_batch(
        self,
        questions_and_answers: List[Dict[str, str]],
        rubric: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Grade multiple student answers in batch
        
        Args:
            questions_and_answers: List of dicts with 'question' and 'answer'/'student_answer' keys
            rubric: Optional custom rubric
            temperature: Sampling temperature
            top_p: Nucleus sampling
            
        Returns:
            List of results, each with 'score', 'feedback', 'question', and 'answer'
        """
        results = []
        
        logger.info(f"Grading {len(questions_and_answers)} answers...")
        for i, item in enumerate(questions_and_answers, 1):
            question = item['question']
            answer = item.get('answer') or item.get('student_answer')
            
            if not question or not answer:
                logger.warning(f"Skipping item {i}: missing question or answer")
                continue
            
            result = self.grade_answer(
                question,
                answer,
                rubric=rubric,
                temperature=temperature,
                top_p=top_p
            )
            result['question'] = question
            result['answer'] = answer
            results.append(result)
            
            if i % 10 == 0:
                logger.info(f"  Processed {i}/{len(questions_and_answers)}")
        
        logger.info(f"✅ Completed! Graded {len(results)} answers.")
        return results


# Global grader instance
_grader: Optional[Grader] = None


def get_grader(config: Optional[Config] = None) -> Grader:
    """Get global grader instance"""
    global _grader
    if _grader is None:
        _grader = Grader(config)
    return _grader


def grade_answer(
    question: str,
    student_answer: str,
    rubric: Optional[str] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Convenience function to grade a single answer
    
    Args:
        question: The question text
        student_answer: Student's answer
        rubric: Optional custom rubric
        **kwargs: Additional arguments passed to grade_answer
        
    Returns:
        Dict with 'score' and 'feedback'
    """
    grader = get_grader()
    return grader.grade_answer(question, student_answer, rubric=rubric, **kwargs)


def grade_batch(
    questions_and_answers: List[Dict[str, str]],
    rubric: Optional[str] = None,
    **kwargs
) -> List[Dict[str, Any]]:
    """
    Convenience function to grade multiple answers
    
    Args:
        questions_and_answers: List of dicts with 'question' and 'answer' keys
        rubric: Optional custom rubric
        **kwargs: Additional arguments passed to grade_batch
        
    Returns:
        List of grading results
    """
    grader = get_grader()
    return grader.grade_batch(questions_and_answers, rubric=rubric, **kwargs)

