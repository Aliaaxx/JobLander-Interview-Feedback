"""
Engagement Level Calculator
Calculates engagement from emotion variety and transitions
"""
import numpy as np
from typing import List, Dict
from collections import Counter
import math


def calculate_entropy(emotion_distribution: Dict[str, float]) -> float:
    """
    Calculate Shannon entropy of emotion distribution
    
    Args:
        emotion_distribution: Dictionary with emotion probabilities
        
    Returns:
        Entropy value (higher = more variety)
    """
    entropy = 0.0
    total = sum(emotion_distribution.values())
    
    if total == 0:
        return 0.0
    
    for prob in emotion_distribution.values():
        if prob > 0:
            p = prob / total
            entropy -= p * math.log2(p)
    
    return entropy


def calculate_engagement(emotion_sequence: List[Dict], config: Dict = None) -> Dict:
    """
    Calculate engagement level from emotion sequence
    
    Engagement = (variety * 0.7) + (switches * 0.3) * 100
    
    1. Variety (70%): Calculate Shannon entropy of emotion distribution
    2. Switches (30%): Count emotion transitions between consecutive frames
    
    Args:
        emotion_sequence: List of emotion prediction dictionaries
            Each dict should have 'emotion' key with emotion class name
        config: Optional configuration dict
        
    Returns:
        Dictionary with:
        {
            'overall_score': float (0-100),
            'variety_score': float (0-1),
            'switch_score': float (0-1),
            'num_transitions': int,
            'trend': str
        }
    """
    if config is None:
        config = {}
    
    variety_weight = config.get('variety_weight', 0.7)
    switches_weight = config.get('switches_weight', 0.3)
    
    if not emotion_sequence:
        return {
            'overall_score': 0.0,
            'variety_score': 0.0,
            'switch_score': 0.0,
            'num_transitions': 0,
            'trend': 'stable'
        }
    
    # Calculate variety (entropy of emotion distribution)
    emotion_counts = Counter([pred.get('emotion', 'Neutral') for pred in emotion_sequence])
    total_frames = len(emotion_sequence)
    
    # Convert counts to probabilities
    emotion_probs = {emotion: count / total_frames for emotion, count in emotion_counts.items()}
    
    # Calculate entropy
    entropy = calculate_entropy(emotion_probs)
    
    # Normalize entropy to 0-1 scale
    # Maximum entropy for 7 emotions = log2(7) ≈ 2.81
    max_entropy = math.log2(len(emotion_counts)) if emotion_counts else 1.0
    variety_score = min(1.0, entropy / max_entropy) if max_entropy > 0 else 0.0
    
    # Calculate switches (emotion transitions)
    transitions = 0
    for i in range(1, len(emotion_sequence)):
        prev_emotion = emotion_sequence[i-1].get('emotion', 'Neutral')
        curr_emotion = emotion_sequence[i].get('emotion', 'Neutral')
        if prev_emotion != curr_emotion:
            transitions += 1
    
    max_possible_transitions = len(emotion_sequence) - 1
    switch_score = transitions / max_possible_transitions if max_possible_transitions > 0 else 0.0
    
    # Calculate overall engagement
    engagement_score = (variety_score * variety_weight + switch_score * switches_weight) * 100
    
    # Determine trend (based on engagement over time)
    if len(emotion_sequence) >= 4:
        # Split into quarters
        quarter_size = len(emotion_sequence) // 4
        first_quarter = emotion_sequence[:quarter_size]
        last_quarter = emotion_sequence[-quarter_size:]
        
        first_variety = calculate_entropy(Counter([p.get('emotion', 'Neutral') for p in first_quarter]))
        last_variety = calculate_entropy(Counter([p.get('emotion', 'Neutral') for p in last_quarter]))
        
        if last_variety > first_variety + 0.2:
            trend = 'improving'
        elif last_variety < first_variety - 0.2:
            trend = 'declining'
        else:
            trend = 'stable'
    else:
        trend = 'stable'
    
    return {
        'overall_score': float(engagement_score),
        'variety_score': float(variety_score),
        'switch_score': float(switch_score),
        'num_transitions': transitions,
        'trend': trend
    }

