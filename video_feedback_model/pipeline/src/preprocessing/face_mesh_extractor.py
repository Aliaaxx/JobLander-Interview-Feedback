"""
MediaPipe Face Mesh extractor for eye landmark detection
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from mediapipe.python.solutions import face_mesh as mp_face_mesh


class FaceMeshExtractor:
    """Extract facial landmarks using MediaPipe Face Mesh"""
    
    # Eye landmark indices (MediaPipe Face Mesh)
    LEFT_EYE_LANDMARKS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    RIGHT_EYE_LANDMARKS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
    
    # Key eye corner landmarks for movement detection
    LEFT_EYE_CORNER_OUTER = 33
    LEFT_EYE_CORNER_INNER = 133
    RIGHT_EYE_CORNER_OUTER = 362
    RIGHT_EYE_CORNER_INNER = 263
    
    # Additional eye landmarks for better tracking
    LEFT_EYE_TOP = 159
    LEFT_EYE_BOTTOM = 145
    RIGHT_EYE_TOP = 386
    RIGHT_EYE_BOTTOM = 374
    
    def __init__(self, static_image_mode: bool = False, max_num_faces: int = 1, 
                 refine_landmarks: bool = True, min_detection_confidence: float = 0.5):
        """
        Initialize MediaPipe Face Mesh
        
        Args:
            static_image_mode: Whether to treat input images as static
            max_num_faces: Maximum number of faces to detect
            refine_landmarks: Whether to refine landmarks (includes iris landmarks)
            min_detection_confidence: Minimum confidence for face detection
        """
        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence
        )
    
    def extract_landmarks(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Extract facial landmarks from a frame
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            Dictionary with landmark data or None if no face detected:
            {
                'landmarks': list of landmark coordinates,
                'eye_landmarks': dict with left/right eye landmarks,
                'eye_corners': dict with eye corner positions
            }
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        
        # Process frame
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None
        
        # Get first face (assuming single face per frame)
        face_landmarks = results.multi_face_landmarks[0]
        
        # Extract all landmarks
        landmarks = []
        for landmark in face_landmarks.landmark:
            landmarks.append({
                'x': landmark.x * w,
                'y': landmark.y * h,
                'z': landmark.z
            })
        
        # Extract eye landmarks
        left_eye_landmarks = [landmarks[i] for i in self.LEFT_EYE_LANDMARKS if i < len(landmarks)]
        right_eye_landmarks = [landmarks[i] for i in self.RIGHT_EYE_LANDMARKS if i < len(landmarks)]
        
        # Extract eye corners
        eye_corners = {
            'left_outer': landmarks[self.LEFT_EYE_CORNER_OUTER] if self.LEFT_EYE_CORNER_OUTER < len(landmarks) else None,
            'left_inner': landmarks[self.LEFT_EYE_CORNER_INNER] if self.LEFT_EYE_CORNER_INNER < len(landmarks) else None,
            'right_outer': landmarks[self.RIGHT_EYE_CORNER_OUTER] if self.RIGHT_EYE_CORNER_OUTER < len(landmarks) else None,
            'right_inner': landmarks[self.RIGHT_EYE_CORNER_INNER] if self.RIGHT_EYE_CORNER_INNER < len(landmarks) else None,
        }
        
        return {
            'landmarks': landmarks,
            'eye_landmarks': {
                'left': left_eye_landmarks,
                'right': right_eye_landmarks
            },
            'eye_corners': eye_corners
        }
    
    def extract_eye_movement(self, landmarks_sequence: List[Optional[Dict]]) -> float:
        """
        Calculate eye movement magnitude across a sequence of frames
        
        Args:
            landmarks_sequence: List of landmark dictionaries (from extract_landmarks)
            
        Returns:
            Average eye movement magnitude (normalized score 0-1)
        """
        if not landmarks_sequence or len(landmarks_sequence) < 2:
            return 0.0
        
        movements = []
        
        for i in range(1, len(landmarks_sequence)):
            prev_landmarks = landmarks_sequence[i-1]
            curr_landmarks = landmarks_sequence[i]
            
            if prev_landmarks is None or curr_landmarks is None:
                continue
            
            prev_corners = prev_landmarks.get('eye_corners', {})
            curr_corners = curr_landmarks.get('eye_corners', {})
            
            # Calculate movement for each eye corner
            total_movement = 0.0
            corner_count = 0
            
            for corner_name in ['left_outer', 'left_inner', 'right_outer', 'right_inner']:
                prev_corner = prev_corners.get(corner_name)
                curr_corner = curr_corners.get(corner_name)
                
                if prev_corner and curr_corner:
                    # Calculate Euclidean distance
                    dx = curr_corner['x'] - prev_corner['x']
                    dy = curr_corner['y'] - prev_corner['y']
                    movement = np.sqrt(dx**2 + dy**2)
                    total_movement += movement
                    corner_count += 1
            
            if corner_count > 0:
                avg_movement = total_movement / corner_count
                movements.append(avg_movement)
        
        if not movements:
            return 0.0
        
        # Normalize movement (assuming typical movement range)
        # Higher movement indicates more eye involvement
        avg_movement = np.mean(movements)
        # Normalize to 0-1 range (threshold: 5 pixels average movement = 1.0)
        normalized = min(1.0, avg_movement / 5.0)
        
        return float(normalized)
    
    def extract_eye_landmarks_batch(self, frames: List[np.ndarray]) -> List[Optional[Dict]]:
        """
        Extract eye landmarks from multiple frames
        
        Args:
            frames: List of input frames
            
        Returns:
            List of landmark dictionaries (one per frame)
        """
        landmarks_list = []
        for frame in frames:
            landmarks = self.extract_landmarks(frame)
            landmarks_list.append(landmarks)
        return landmarks_list

