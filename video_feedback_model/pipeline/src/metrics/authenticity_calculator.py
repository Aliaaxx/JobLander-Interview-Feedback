"""
Authenticity Score Calculator
Calculates authenticity from eye involvement and smile duration
"""
import numpy as np
from typing import List, Dict, Optional


def detect_smile_segments(emotion_sequence: List[Dict], timestamps: List[float]) -> List[Dict]:
    """
    Detect consecutive smile (Happiness) segments
    
    Args:
        emotion_sequence: List of emotion predictions
        timestamps: Corresponding timestamps
        
    Returns:
        List of smile segment dictionaries:
        {
            'start_idx': int,
            'end_idx': int,
            'start_time': float,
            'end_time': float,
            'duration': float
        }
    """
    smile_segments = []
    current_segment_start = None
    
    for i, pred in enumerate(emotion_sequence):
        emotion = pred.get('emotion', 'Neutral')
        
        if emotion == 'Happiness':
            if current_segment_start is None:
                current_segment_start = i
        else:
            if current_segment_start is not None:
                # End of smile segment
                segment = {
                    'start_idx': current_segment_start,
                    'end_idx': i - 1,
                    'start_time': timestamps[current_segment_start] if current_segment_start < len(timestamps) else 0.0,
                    'end_time': timestamps[i-1] if i-1 < len(timestamps) else 0.0,
                    'duration': timestamps[i-1] - timestamps[current_segment_start] if i-1 < len(timestamps) and current_segment_start < len(timestamps) else 0.0
                }
                smile_segments.append(segment)
                current_segment_start = None
    
    # Handle smile that continues to end
    if current_segment_start is not None:
        segment = {
            'start_idx': current_segment_start,
            'end_idx': len(emotion_sequence) - 1,
            'start_time': timestamps[current_segment_start] if current_segment_start < len(timestamps) else 0.0,
            'end_time': timestamps[-1] if timestamps else 0.0,
            'duration': timestamps[-1] - timestamps[current_segment_start] if timestamps and current_segment_start < len(timestamps) else 0.0
        }
        smile_segments.append(segment)
    
    return smile_segments


def calculate_eye_movement_during_smiles(
    landmarks_sequence: List[Optional[Dict]], 
    smile_segments: List[Dict]
) -> float:
    """
    Calculate eye movement magnitude during smile segments
    
    Args:
        landmarks_sequence: List of landmark dictionaries
        smile_segments: List of smile segment dictionaries
        
    Returns:
        Average eye movement score (0-1)
    """
    if not smile_segments:
        return 0.0
    
    segment_movements = []
    
    for segment in smile_segments:
        start_idx = segment['start_idx']
        end_idx = segment['end_idx']
        
        # Extract landmarks for this segment
        segment_landmarks = landmarks_sequence[start_idx:end_idx+1]
        
        # Calculate movement within this segment
        movements = []
        for i in range(1, len(segment_landmarks)):
            prev_landmarks = segment_landmarks[i-1]
            curr_landmarks = segment_landmarks[i]
            
            if prev_landmarks is None or curr_landmarks is None:
                continue
            
            prev_corners = prev_landmarks.get('eye_corners', {})
            curr_corners = curr_landmarks.get('eye_corners', {})
            
            # Calculate movement for eye corners
            total_movement = 0.0
            corner_count = 0
            
            for corner_name in ['left_outer', 'left_inner', 'right_outer', 'right_inner']:
                prev_corner = prev_corners.get(corner_name)
                curr_corner = curr_corners.get(corner_name)
                
                if prev_corner and curr_corner:
                    dx = curr_corner['x'] - prev_corner['x']
                    dy = curr_corner['y'] - prev_corner['y']
                    movement = np.sqrt(dx**2 + dy**2)
                    total_movement += movement
                    corner_count += 1
            
            if corner_count > 0:
                avg_movement = total_movement / corner_count
                movements.append(avg_movement)
        
        if movements:
            segment_avg = np.mean(movements)
            segment_movements.append(segment_avg)
    
    if not segment_movements:
        return 0.0
    
    # Normalize movement (threshold: 5 pixels = 1.0)
    avg_movement = np.mean(segment_movements)
    eye_involvement = min(1.0, avg_movement / 5.0)
    
    return float(eye_involvement)


def calculate_smile_duration_score(smile_segments: List[Dict], config: Dict = None) -> float:
    """
    Calculate score based on smile duration
    
    Natural smiles: 1-3 seconds
    Too quick or too long = less authentic
    
    Args:
        smile_segments: List of smile segment dictionaries
        config: Optional configuration dict
        
    Returns:
        Duration score (0-1)
    """
    if config is None:
        config = {}
    
    min_duration = config.get('natural_smile_min_seconds', 1.0)
    max_duration = config.get('natural_smile_max_seconds', 3.0)
    
    if not smile_segments:
        return 0.0
    
    # Calculate average duration
    durations = [seg['duration'] for seg in smile_segments if seg['duration'] > 0]
    
    if not durations:
        return 0.0
    
    avg_duration = np.mean(durations)
    
    # Score: 1.0 if in natural range, decay outside
    if min_duration <= avg_duration <= max_duration:
        return 1.0
    elif avg_duration < min_duration:
        # Too quick: linear decay from 1.0 to 0.0
        return max(0.0, avg_duration / min_duration)
    else:
        # Too long: linear decay from 1.0 to 0.0
        # Assume max acceptable is 2x max_duration
        max_acceptable = max_duration * 2
        if avg_duration >= max_acceptable:
            return 0.0
        else:
            # Linear decay: 1.0 at max_duration, 0.0 at max_acceptable
            return 1.0 - ((avg_duration - max_duration) / (max_acceptable - max_duration))


def calculate_authenticity(
    landmarks_sequence: List[Optional[Dict]],
    emotion_sequence: List[Dict],
    timestamps: List[float],
    config: Dict = None
) -> Dict:
    """
    Calculate authenticity score from eye involvement and smile duration
    
    Authenticity = (eye_involvement * 0.7) + (duration_score * 0.3) * 100
    
    Args:
        landmarks_sequence: List of landmark dictionaries (from FaceMeshExtractor)
        emotion_sequence: List of emotion predictions
        timestamps: Corresponding timestamps
        config: Optional configuration dict
        
    Returns:
        Dictionary with:
        {
            'overall_score': float (0-100),
            'eye_involvement': float (0-1),
            'duration_score': float (0-1),
            'num_smiles': int,
            'avg_smile_duration': float
        }
    """
    if config is None:
        config = {}
    
    eye_weight = config.get('eye_involvement_weight', 0.7)
    duration_weight = config.get('duration_weight', 0.3)
    
    if not emotion_sequence or not timestamps:
        return {
            'overall_score': 0.0,
            'eye_involvement': 0.0,
            'duration_score': 0.0,
            'num_smiles': 0,
            'avg_smile_duration': 0.0
        }
    
    # Detect smile segments
    smile_segments = detect_smile_segments(emotion_sequence, timestamps)
    
    if not smile_segments:
        return {
            'overall_score': 0.0,
            'eye_involvement': 0.0,
            'duration_score': 0.0,
            'num_smiles': 0,
            'avg_smile_duration': 0.0
        }
    
    # Calculate eye involvement during smiles
    eye_involvement = calculate_eye_movement_during_smiles(landmarks_sequence, smile_segments)
    
    # Calculate duration score
    duration_score = calculate_smile_duration_score(smile_segments, config)
    
    # Calculate overall authenticity
    authenticity_score = (eye_involvement * eye_weight + duration_score * duration_weight) * 100
    
    # Calculate average smile duration
    durations = [seg['duration'] for seg in smile_segments if seg['duration'] > 0]
    avg_duration = np.mean(durations) if durations else 0.0
    
    return {
        'overall_score': float(authenticity_score),
        'eye_involvement': float(eye_involvement),
        'duration_score': float(duration_score),
        'num_smiles': len(smile_segments),
        'avg_smile_duration': float(avg_duration)
    }

