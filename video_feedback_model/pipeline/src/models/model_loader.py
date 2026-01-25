"""
Model loading utilities for POSTER V2
"""
import torch
import os
import sys
from pathlib import Path
from typing import Dict, Optional
import collections

from .poster_model import pyramid_trans_expr2


class RecorderMeter(object):
    """Dummy class for checkpoint compatibility"""
    pass


class RecorderMeter1(object):
    """Dummy class for checkpoint compatibility"""
    pass


def _register_checkpoint_classes():
    """
    Register RecorderMeter classes in __main__ module for checkpoint compatibility.
    This is needed because PyTorch checkpoints may reference classes that were
    defined in __main__ during training.
    """
    import __main__
    if not hasattr(__main__, 'RecorderMeter'):
        __main__.RecorderMeter = RecorderMeter
    if not hasattr(__main__, 'RecorderMeter1'):
        __main__.RecorderMeter1 = RecorderMeter1


def load_pretrained_weights(model, checkpoint):
    """Load pretrained weights into model"""
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    model_dict = model.state_dict()
    new_state_dict = collections.OrderedDict()
    matched_layers, discarded_layers = [], []
    for k, v in state_dict.items():
        if k.startswith('module.'):
            k = k[7:]
        if k in model_dict and model_dict[k].size() == v.size():
            new_state_dict[k] = v
            matched_layers.append(k)
        else:
            discarded_layers.append(k)
    model_dict.update(new_state_dict)
    model.load_state_dict(model_dict)
    return model


def load_poster_model(
    checkpoint_path: str,
    ir50_path: str,
    mobilefacenet_path: str,
    device: str = "cuda",
    num_classes: int = 7
) -> torch.nn.Module:
    """
    Load POSTER V2 model with pretrained weights
    
    Args:
        checkpoint_path: Path to trained model checkpoint (best_model.pth)
        ir50_path: Path to IR50 pretrained weights
        mobilefacenet_path: Path to MobileFaceNet pretrained weights
        device: Device to load model on ('cuda' or 'cpu')
        num_classes: Number of emotion classes (default: 7)
        
    Returns:
        Loaded POSTER V2 model in eval mode
    """
    # Resolve paths
    checkpoint_path = Path(checkpoint_path)
    ir50_path = Path(ir50_path)
    mobilefacenet_path = Path(mobilefacenet_path)
    
    # Check if files exist
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    if not ir50_path.exists():
        raise FileNotFoundError(f"IR50 weights not found: {ir50_path}")
    if not mobilefacenet_path.exists():
        raise FileNotFoundError(f"MobileFaceNet weights not found: {mobilefacenet_path}")
    
    # Initialize model
    print("Initializing POSTER V2 model...")
    pretrain_paths = {
        'ir50': str(ir50_path),
        'mobilefacenet': str(mobilefacenet_path)
    }
    
    model = pyramid_trans_expr2(
        img_size=224,
        num_classes=num_classes,
        window_size=[28, 14, 7],
        num_heads=[2, 4, 8],
        dims=[64, 128, 256],
        embed_dim=768,
        pretrain_paths=pretrain_paths
    )
    
    # Register checkpoint compatibility classes in __main__ before loading
    _register_checkpoint_classes()
    
    # Load trained model weights
    print(f"Loading trained model weights from {checkpoint_path}...")
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    
    # Handle different checkpoint formats
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Remove 'module.' prefix if present (from DataParallel)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    
    model.load_state_dict(new_state_dict, strict=False)
    print("[OK] Model weights loaded successfully!")
    
    # Move model to device and set to eval mode
    device_obj = torch.device(device)
    model = model.to(device_obj)
    model.eval()
    print(f"Model moved to {device} and set to evaluation mode")
    
    return model

