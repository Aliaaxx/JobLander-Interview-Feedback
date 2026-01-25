"""
Video preprocessing module for extracting frames and detecting faces
"""
import cv2
import numpy as np
import os
from typing import List, Tuple, Optional, Dict
import mediapipe as mp
from pathlib import Path
import yaml

from .utils import ensure_dir, resize_frame, extract_face_region, validate_video_file


class VideoProcessor:
    """Process video files to extract frames and detect faces"""
    
    def __init__(self, config: Dict):
        """
        Initialize video processor
        
        Args:
            config: Configuration dictionary with video processing parameters
        """
        self.config = config
        self.fps = config.get('video', {}).get('fps', 2)
        self.face_detection_confidence = config.get('video', {}).get('face_detection_confidence', 0.7)
        self.min_face_size = config.get('video', {}).get('min_face_size', 50)
        self.frame_resize_width = config.get('video', {}).get('frame_resize_width', 640)
        
        # Initialize MediaPipe Face Detection
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0,  # 0 for short-range, 1 for full-range
            min_detection_confidence=self.face_detection_confidence
        )
    
    def extract_frames(self, video_path: str, output_dir: Optional[str] = None) -> Tuple[List[np.ndarray], List[float]]:
        """
        Extract frames from video at specified FPS
        
        Args:
            video_path: Path to input video file
            output_dir: Optional directory to save frames
            
        Returns:
            Tuple of (frames list, timestamps list)
        """
        if not validate_video_file(video_path):
            raise ValueError(f"Invalid video file: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(video_fps / self.fps) if video_fps > 0 else 1
        
        frames = []
        frame_count = 0
        timestamps = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                # Resize frame for efficiency
                if self.frame_resize_width:
                    frame = resize_frame(frame, self.frame_resize_width)
                
                frames.append(frame.copy())
                timestamps.append(frame_count / video_fps)
                
                # Save frame if output directory specified
                if output_dir:
                    ensure_dir(output_dir)
                    frame_filename = f"frame_{len(frames)-1:05d}.jpg"
                    cv2.imwrite(os.path.join(output_dir, frame_filename), frame)
            
            frame_count += 1
        
        cap.release()
        return frames, timestamps
    
    def detect_faces(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect faces in a frame using MediaPipe
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            List of face detection results with bounding boxes and confidence
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = self.face_detection.process(rgb_frame)
        faces = []
        
        if results.detections:
            h, w = frame.shape[:2]
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                
                # Convert relative coordinates to absolute
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                
                # Filter by minimum face size
                if width >= self.min_face_size and height >= self.min_face_size:
                    face_region = extract_face_region(frame, (x, y, width, height))
                    
                    faces.append({
                        'bbox': (x, y, width, height),
                        'confidence': detection.score[0],
                        'face_image': face_region,
                        'landmarks': None  # Can be extended with MediaPipe Face Mesh
                    })
        
        return faces
    
    def process_video(self, video_path: str, output_dir: Optional[str] = None) -> Dict:
        """
        Complete video processing pipeline: extract frames and detect faces
        
        Args:
            video_path: Path to input video file
            output_dir: Optional directory to save processed data
            
        Returns:
            Dictionary containing frames, timestamps, and detected faces
        """
        # Convert output_dir to Path if it's a string
        if output_dir is not None:
            if isinstance(output_dir, str):
                output_dir = Path(output_dir)
        
        frames, timestamps = self.extract_frames(
            video_path, 
            str(output_dir / "frames") if output_dir else None
        )
        
        all_faces = []
        for i, frame in enumerate(frames):
            faces = self.detect_faces(frame)
            all_faces.append({
                'frame_idx': i,
                'timestamp': timestamps[i],
                'faces': faces
            })
        
        result = {
            'frames': frames,
            'timestamps': timestamps,
            'face_detections': all_faces,
            'video_path': video_path,
            'total_frames': len(frames),
            'duration': timestamps[-1] if timestamps else 0
        }
        
        return result
    
    def extract_face_sequence(self, video_path: str) -> List[np.ndarray]:
        """
        Extract sequence of detected faces from video
        
        Args:
            video_path: Path to input video file
            
        Returns:
            List of face images (assuming single face per frame)
        """
        processed = self.process_video(video_path)
        face_sequence = []
        
        for detection in processed['face_detections']:
            if detection['faces']:
                # Take the first (most confident) face
                face_sequence.append(detection['faces'][0]['face_image'])
        
        return face_sequence