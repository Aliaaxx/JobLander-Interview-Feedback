"""
Stress Indicators Calculator
Calculates stress from negative emotions (Fear, Anger, Disgust)
"""
import numpy as np
from typing import List, Dict


def calculate_stress(emotion_probs_sequence: List[Dict], config: Dict = None) -> Dict:
    """
    Calculate stress indicators from emotion probabilities
    
    Stress = weighted combination of Fear + Anger + Disgust
    
    Formula:
    stress_score = (fear_prob * 0.4) + (anger_prob * 0.35) + (disgust_prob * 0.25)
    
    Args:
        emotion_probs_sequence: List of dictionaries with emotion probabilities per frame
        config: Optional configuration dict with custom weights
        
    Returns:
        Dictionary with:
        {
            'overall_score': float (0-100),
            'timeline': List[float] (scores per frame),
            'stress_peaks': List[Dict] (timestamps where stress > threshold),
            'trend': str
        }
    """
    if config is None:
        config = {}
    
    # Default weights
    weights = config.get('weights', {
        'Fear': 0.4,
        'Anger': 0.35,
        'Disgust': 0.25
    })
    
    stress_threshold = config.get('stress_threshold', 50.0)
    
    if not emotion_probs_sequence:
        return {
            'overall_score': 0.0,
            'timeline': [],
            'stress_peaks': [],
            'trend': 'stable'
        }
    
    # Calculate stress score for each frame
    frame_scores = []
    for probs in emotion_probs_sequence:
        stress_score = 0.0
        for emotion, weight in weights.items():
            prob = probs.get(emotion, 0.0)
            stress_score += prob * weight
        
        # Normalize to 0-100 range
        # Max possible = sum of weights (if all negative emotions = 1.0)
        max_possible = sum(weights.values())
        normalized_score = (stress_score / max_possible) * 100 if max_possible > 0 else 0.0
        normalized_score = max(0.0, min(100.0, normalized_score))
        
        frame_scores.append(normalized_score)
    
    # Calculate overall stress
    overall_score = float(np.mean(frame_scores))
    
    # Find stress peaks (frames where stress exceeds threshold)
    stress_peaks = []
    for i, score in enumerate(frame_scores):
        if score > stress_threshold:
            stress_peaks.append({
                'frame_idx': i,
                'stress_level': score
            })
    
    # Determine trend
    if len(frame_scores) >= 2:
        mid = len(frame_scores) // 2
        first_half_avg = np.mean(frame_scores[:mid])
        second_half_avg = np.mean(frame_scores[mid:])
        
        threshold = 5.0
        if second_half_avg > first_half_avg + threshold:
            trend = 'increasing'
        elif second_half_avg < first_half_avg - threshold:
            trend = 'decreasing'
        else:
            trend = 'stable'
    else:
        trend = 'stable'
    
    return {
        'overall_score': overall_score,
        'timeline': frame_scores,
        'stress_peaks': stress_peaks,
        'trend': trend
    }

