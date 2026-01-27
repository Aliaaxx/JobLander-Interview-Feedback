"""
Model loader for Mistral EngSAF Grading Model
Handles loading of base model and LoRA adapters
"""
import torch
import logging
from typing import Optional
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import PeftModel

from config import Config, get_config

logger = logging.getLogger(__name__)


class ModelLoader:
    """Handles model loading and initialization"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize model loader
        
        Args:
            config: Configuration object. If None, uses global config.
        """
        self.config = config or get_config()
        self.model = None
        self.tokenizer = None
        self.device = self._get_device()
        
    def _get_device(self) -> str:
        """Determine device to use"""
        # If device is None or "auto", auto-detect
        if not self.config.device or self.config.device.lower() == "auto":
            if torch.cuda.is_available():
                device = f"cuda:{torch.cuda.current_device()}"
                logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
            else:
                device = "cpu"
                logger.warning("No GPU detected. Disabling quantization for CPU inference.")
                self.config.model.use_4bit = False
            return device

        # Explicit device
        device = self.config.device
        if device.lower() == "cpu":
            logger.warning("CPU device specified. Disabling 4-bit quantization (requires GPU).")
            self.config.model.use_4bit = False
        return device
    
    def _create_quantization_config(self) -> Optional[BitsAndBytesConfig]:
        """Create BitsAndBytes quantization configuration"""
        if not self.config.model.use_4bit:
            return None
        
        compute_dtype = getattr(torch, self.config.model.bnb_4bit_compute_dtype)
        
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=self.config.model.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=self.config.model.use_nested_quant,
        )
    
    def load_base_model(self) -> AutoModelForCausalLM:
        """
        Load the base Mistral model
        
        Returns:
            Loaded base model
        """
        logger.info(f"Loading base model: {self.config.model.base_model_name}")
        
        bnb_config = self._create_quantization_config()
        
        dtype = (
            torch.float16 if self.config.model.use_4bit 
            else torch.float32
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model.base_model_name,
            quantization_config=bnb_config,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map="auto" if bnb_config else None,
        )
        
        logger.info("Base model loaded successfully")
        return model
    
    def load_lora_adapters(self, base_model: AutoModelForCausalLM) -> PeftModel:
        """
        Load LoRA adapters onto base model
        
        Args:
            base_model: The base model to attach adapters to
            
        Returns:
            Model with LoRA adapters loaded
        """
        checkpoint_path = self.config.get_checkpoint_path()
        logger.info(f"Loading LoRA adapters from: {checkpoint_path}")
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at: {checkpoint_path}"
            )
        
        model = PeftModel.from_pretrained(base_model, str(checkpoint_path))
        logger.info("LoRA adapters loaded successfully")
        return model
    
    def load_tokenizer(self) -> AutoTokenizer:
        """
        Load tokenizer from checkpoint
        
        Returns:
            Loaded tokenizer
        """
        checkpoint_path = self.config.get_checkpoint_path()
        logger.info(f"Loading tokenizer from: {checkpoint_path}")
        
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path))
        
        # Set pad token if not set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        
        logger.info("Tokenizer loaded successfully")
        return tokenizer
    
    def load_model(self) -> tuple[PeftModel, AutoTokenizer]:
        """
        Load complete model (base + adapters + tokenizer)
        
        Returns:
            Tuple of (model, tokenizer)
        """
        if self.model is not None and self.tokenizer is not None:
            logger.info("Model already loaded, returning cached version")
            return self.model, self.tokenizer
        
        # Load base model
        base_model = self.load_base_model()
        
        # Load LoRA adapters
        self.model = self.load_lora_adapters(base_model)
        
        # Move to device if not using device_map
        if not self.config.model.use_4bit:
            logger.info(f"Moving model to {self.device}")
            self.model = self.model.to(self.device)
        
        # Load tokenizer
        self.tokenizer = self.load_tokenizer()
        
        # Set to eval mode
        self.model.eval()
        
        logger.info("✅ Model loaded successfully!")
        logger.info(f"Model device: {next(self.model.parameters()).device}")
        
        return self.model, self.tokenizer
    
    def get_model(self) -> PeftModel:
        """Get loaded model (loads if not already loaded)"""
        if self.model is None:
            self.load_model()
        return self.model
    
    def get_tokenizer(self) -> AutoTokenizer:
        """Get loaded tokenizer (loads if not already loaded)"""
        if self.tokenizer is None:
            self.load_model()
        return self.tokenizer


# Global model loader instance
_model_loader: Optional[ModelLoader] = None


def get_model_loader(config: Optional[Config] = None) -> ModelLoader:
    """Get global model loader instance"""
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader(config)
    return _model_loader


def load_model(config: Optional[Config] = None) -> tuple[PeftModel, AutoTokenizer]:
    """
    Convenience function to load model
    
    Args:
        config: Optional configuration. Uses global config if None.
        
    Returns:
        Tuple of (model, tokenizer)
    """
    loader = get_model_loader(config)
    return loader.load_model()

