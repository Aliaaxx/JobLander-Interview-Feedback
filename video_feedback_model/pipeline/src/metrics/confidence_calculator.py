"""
Confidence Score Calculator
Calculates confidence from emotion probabilities using weighted formula
"""
import numpy as np
from typing import List, Dict


def calculate_confidence(emotion_probs_sequence: List[Dict], config: Dict = None) -> Dict:
    """
    Calculate confidence score from emotion probabilities
    
    Confidence = inverse of fear/anxiety, more neutral/positive
    
    Formula:
    - Positive emotions (Happiness, Surprise): +weight
    - Neutral: +weight  
    - Negative (Fear, Anger, Sadness, Disgust): -weight
    
    Args:
        emotion_probs_sequence: List of dictionaries with emotion probabilities per frame
            Each dict should have keys: 'Surprise', 'Fear', 'Disgust', 'Happiness', 
            'Sadness', 'Anger', 'Neutral' with probability values (0-1)
        config: Optional configuration dict with custom weights
        
    Returns:
        Dictionary with:
        {
            'overall_score': float (0-100),
            'timeline': List[float] (scores per frame),
            'trend': str ('improving', 'declining', 'stable')
        }
    """
    if config is None:
        config = {}
    
    # Default weights (can be overridden in config)
    weights = config.get('weights', {
        'Happiness': 1.0,
        'Surprise': 0.8,
        'Neutral': 0.6,
        'Sadness': -0.5,
        'Fear': -0.8,
        'Anger': -0.7,
        'Disgust': -0.6
    })
    
    if not emotion_probs_sequence:
        return {
            'overall_score': 50.0,
            'timeline': [],
            'trend': 'stable'
        }
    
    # Calculate confidence score for each frame
    frame_scores = []
    for probs in emotion_probs_sequence:
        score = 0.0
        for emotion, weight in weights.items():
            prob = probs.get(emotion, 0.0)
            score += prob * weight
        
        # Normalize to 0-100 range
        # Assuming max possible score is sum of positive weights
        max_score = sum(w for w in weights.values() if w > 0)
        min_score = sum(w for w in weights.values() if w < 0)
        
        # Normalize: (score - min_score) / (max_score - min_score) * 100
        normalized_score = ((score - min_score) / (max_score - min_score)) * 100
        normalized_score = max(0.0, min(100.0, normalized_score))  # Clamp to [0, 100]
        
        frame_scores.append(normalized_score)
    
    # Calculate overall score
    overall_score = float(np.mean(frame_scores))
    
    # Determine trend
    if len(frame_scores) >= 2:
        mid = len(frame_scores) // 2
        first_half_avg = np.mean(frame_scores[:mid])
        second_half_avg = np.mean(frame_scores[mid:])
        
        threshold = 5.0  # Minimum change to be considered significant
        if second_half_avg > first_half_avg + threshold:
            trend = 'improving'
        elif second_half_avg < first_half_avg - threshold:
            trend = 'declining'
        else:
            trend = 'stable'
    else:
        trend = 'stable'
    
    return {
        'overall_score': overall_score,
        'timeline': frame_scores,
        'trend': trend
    }

