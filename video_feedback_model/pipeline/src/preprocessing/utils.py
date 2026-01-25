"""
Utility functions for video and audio preprocessing
"""
import os
import numpy as np
from typing import List, Tuple, Optional
import cv2


def ensure_dir(directory: str) -> None:
    """Create directory if it doesn't exist"""
    os.makedirs(directory, exist_ok=True)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize image to [0, 1] range"""
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    return image


def resize_frame(frame: np.ndarray, width: int) -> np.ndarray:
    """Resize frame maintaining aspect ratio"""
    height = int(frame.shape[0] * (width / frame.shape[1]))
    return cv2.resize(frame, (width, height))


def extract_face_region(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """Extract face region from frame using bounding box"""
    x, y, w, h = bbox
    # Add padding
    padding = 20
    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(frame.shape[1] - x, w + 2 * padding)
    h = min(frame.shape[0] - y, h + 2 * padding)
    
    face = frame[y:y+h, x:x+w]
    return face


def validate_video_file(video_path: str) -> bool:
    """Check if video file exists and is readable"""
    if not os.path.exists(video_path):
        return False
    try:
        cap = cv2.VideoCapture(video_path)
        ret = cap.isOpened()
        cap.release()
        return ret
    except Exception:
        return False

