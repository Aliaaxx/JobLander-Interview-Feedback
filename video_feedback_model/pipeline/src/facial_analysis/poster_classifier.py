"""
POSTER V2 Emotion Classifier
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Optional, Union
from PIL import Image
import torchvision.transforms as transforms
import cv2

from ..models.model_loader import load_poster_model


class PosterClassifier:
    """POSTER V2 emotion classifier wrapper"""
    
    # Emotion class labels (RAF-DB standard)
    EMOTION_LABELS = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
    
    def __init__(self, config: Dict):
        """
        Initialize POSTER classifier
        
        Args:
            config: Configuration dictionary with model paths and settings
        """
        self.config = config
        model_config = config.get('models', {}).get('poster', {})
        
        # Get model paths
        checkpoint_path = model_config.get('checkpoint_path')
        ir50_path = model_config.get('ir50_path')
        mobilefacenet_path = model_config.get('mobilefacenet_path')
        device = model_config.get('device', 'cuda')
        
        # Load model
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = load_poster_model(
            checkpoint_path=checkpoint_path,
            ir50_path=ir50_path,
            mobilefacenet_path=mobilefacenet_path,
            device=str(self.device),
            num_classes=len(self.EMOTION_LABELS)
        )
        
        # Preprocessing transform (ImageNet normalization)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def _preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        """
        Preprocess a single frame for POSTER model
        
        Args:
            frame: Input frame (BGR format from OpenCV)
            
        Returns:
            Preprocessed tensor ready for model input
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(rgb_frame)
        
        # Apply transforms
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        
        return tensor
    
    def predict_single(self, frame: np.ndarray) -> Dict:
        """
        Predict emotion from a single frame
        
        Args:
            frame: Input frame (BGR format from OpenCV)
            
        Returns:
            Dictionary with emotion predictions:
            {
                'emotion': str,  # Predicted emotion class
                'confidence': float,  # Confidence score (0-1)
                'probabilities': dict  # All class probabilities
            }
        """
        # Preprocess
        input_tensor = self._preprocess_frame(frame)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        # Extract results
        predicted_class = self.EMOTION_LABELS[predicted_idx.item()]
        confidence_score = confidence.item()
        all_probs = probabilities[0].cpu().numpy()
        
        # Create probabilities dictionary
        prob_dict = {
            emotion: float(prob) 
            for emotion, prob in zip(self.EMOTION_LABELS, all_probs)
        }
        
        return {
            'emotion': predicted_class,
            'confidence': confidence_score,
            'probabilities': prob_dict
        }
    
    def predict_batch(self, frames: List[np.ndarray]) -> List[Dict]:
        """
        Predict emotions from multiple frames
        
        Args:
            frames: List of input frames (BGR format)
            
        Returns:
            List of prediction dictionaries (one per frame)
        """
        results = []
        for frame in frames:
            result = self.predict_single(frame)
            results.append(result)
        return results
    
    def get_emotion_labels(self) -> List[str]:
        """Get list of emotion class labels"""
        return self.EMOTION_LABELS.copy()

