"""
Configuration file for Mistral EngSAF Grading Model
"""
import os
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field

# Try to load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv is optional


class ModelConfig(BaseModel):
    """Model configuration settings"""
    checkpoint_path: str = Field(
        default="answers_feedback_model",
        description="Path to the fine-tuned checkpoint directory"
    )
    base_model_name: str = Field(
        default="mistralai/Mistral-7B-v0.1",
        description="Base model name from HuggingFace"
    )
    use_4bit: bool = Field(
        default=True,
        description="Use 4-bit quantization"
    )
    bnb_4bit_compute_dtype: str = Field(
        default="float16",
        description="Compute dtype for 4-bit quantization"
    )
    bnb_4bit_quant_type: str = Field(
        default="nf4",
        description="Quantization type (nf4 or fp4)"
    )
    use_nested_quant: bool = Field(
        default=False,
        description="Use nested quantization"
    )


class InferenceConfig(BaseModel):
    """Inference configuration settings"""
    max_length: int = Field(
        default=1024,
        description="Maximum input sequence length"
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature"
    )
    top_p: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Nucleus sampling parameter"
    )
    max_new_tokens: int = Field(
        default=256,
        ge=1,
        le=2048,
        description="Maximum number of tokens to generate"
    )


class GradingConfig(BaseModel):
    """Grading configuration settings"""
    default_rubric: str = Field(
        default="""You are an expert grader evaluating student answers. Consider:
1. Accuracy: Is the answer factually correct?
2. Completeness: Does it address all parts of the question?
3. Clarity: Is the answer well-structured and clear?
4. Depth: Does it demonstrate understanding beyond surface level?

Provide a score (0-5) and constructive feedback.""",
        description="Default rubric for grading"
    )


class Config(BaseModel):
    """Main configuration class"""
    model: ModelConfig = Field(default_factory=ModelConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    grading: GradingConfig = Field(default_factory=GradingConfig)
    device: Optional[str] = Field(
        default=None,
        description="Device to use (cuda:0, cpu, etc.). Auto-detected if None."
    )

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables"""
        config = cls()
        
        # Model config
        if os.getenv("CHECKPOINT_PATH"):
            config.model.checkpoint_path = os.getenv("CHECKPOINT_PATH")
        if os.getenv("BASE_MODEL_NAME"):
            config.model.base_model_name = os.getenv("BASE_MODEL_NAME")
        if os.getenv("USE_4BIT"):
            config.model.use_4bit = os.getenv("USE_4BIT").lower() == "true"
        
        # Inference config
        if os.getenv("TEMPERATURE"):
            config.inference.temperature = float(os.getenv("TEMPERATURE"))
        if os.getenv("TOP_P"):
            config.inference.top_p = float(os.getenv("TOP_P"))
        if os.getenv("MAX_NEW_TOKENS"):
            config.inference.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS"))
        
        # Device
        if os.getenv("DEVICE"):
            config.device = os.getenv("DEVICE")
        
        return config

    def get_checkpoint_path(self) -> Path:
        """Get absolute path to checkpoint"""
        checkpoint = Path(self.model.checkpoint_path)
        if not checkpoint.is_absolute():
            # Resolve relative to the answers_feedback_model directory (where this config.py is)
            checkpoint = Path(__file__).parent / checkpoint
        return checkpoint


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get global configuration instance"""
    global _config
    if _config is None:
        _config = Config.from_env()
    return _config


def set_config(config: Config) -> None:
    """Set global configuration instance"""
    global _config
    _config = config

