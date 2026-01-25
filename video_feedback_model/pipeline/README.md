# Production-Ready Facial Analysis System

A comprehensive video interview analysis system that uses POSTER V2 model for advanced facial expression recognition and provides detailed feedback on interview performance through Tier 2 metrics (confidence, engagement, stress, authenticity).

## Features

### Tier 1: Basic Emotion Recognition
- **7 Emotion Classes**: Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral
- **POSTER V2 Model**: State-of-the-art pyramid transformer architecture
- **High Accuracy**: Trained on RAF-DB dataset for robust emotion classification

### Tier 2: Advanced Derived Metrics
- **Confidence Score**: Calculated from positive vs negative emotions (0-100)
- **Engagement Level**: Measures expression variety and dynamism (0-100)
- **Stress Indicators**: Weighted combination of negative emotions (0-100)
- **Authenticity Score**: Eye involvement (70%) + smile duration (30%) (0-100)

### Additional Features
- **MediaPipe Integration**: Face detection and eye landmark tracking
- **Temporal Analysis**: Trend detection (improving/declining/stable)
- **Comprehensive Feedback**: Actionable recommendations based on metrics
- **Visual Reports**: HTML reports with interactive charts and visualizations

## Architecture

```
Video Input
    ↓
Frame Extraction (2 FPS)
    ↓
Face Detection (MediaPipe)
    ↓
POSTER V2 Inference → Tier 1 Emotions
    ↓
Eye Landmark Extraction (MediaPipe Face Mesh)
    ↓
Tier 2 Metrics Calculation
    ├── Confidence Score
    ├── Engagement Level
    ├── Stress Indicators
    └── Authenticity Score
    ↓
Feedback Generation
    ↓
HTML Report Generation
```

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- 8GB+ RAM

### Step 1: Clone/Download the Repository

```bash
cd production-ready
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Download Model Weights

You need to download the following model files and place them in a `models/` directory:

1. **POSTER V2 Trained Model**: `best_model.pth`
2. **IR50 Pretrained Weights**: `ir50.pth`
3. **MobileFaceNet Pretrained Weights**: `mobilefacenet_model_best.pth.tar`

**Note**: Update the paths in `config/config.yaml` to match your model file locations.

## Configuration

Edit `config/config.yaml` to configure:

### Model Paths
```yaml
models:
  poster:
    checkpoint_path: "models/best_model.pth"
    ir50_path: "models/ir50.pth"
    mobilefacenet_path: "models/mobilefacenet_model_best.pth.tar"
    device: "cuda"  # or "cpu"
```

### Video Processing
```yaml
video:
  fps: 2  # Frames per second for extraction
  face_detection_confidence: 0.7
  min_face_size: 50
  frame_resize_width: 640
```

### Metric Weights
Customize the weights for each metric in the `metrics` section.

### Feedback Thresholds
Adjust thresholds for determining strengths vs improvements:
```yaml
feedback:
  thresholds:
    confidence: 60
    engagement: 50
    stress: 40
    authenticity: 65
```

## Usage

### Command Line

```bash
python src/main.py <video_path> [--config config/config.yaml] [--output output/reports]
```

**Example:**
```bash
python src/main.py interview_video.mp4 --config config/config.yaml --output output/reports
```

### Python API

```python
from src.main import analyze_interview_video, load_config

# Load configuration
config = load_config("config/config.yaml")

# Analyze video
results = analyze_interview_video("path/to/video.mp4", config)

# Access results
print(f"Confidence: {results['tier2_metrics']['confidence']['overall_score']:.1f}/100")
print(f"Engagement: {results['tier2_metrics']['engagement']['overall_score']:.1f}/100")
print(f"Stress: {results['tier2_metrics']['stress']['overall_score']:.1f}/100")
print(f"Authenticity: {results['tier2_metrics']['authenticity']['overall_score']:.1f}/100")
print(f"Report: {results['report_path']}")
```

## Output Format

### Report Structure

The system generates an HTML report containing:

1. **Executive Summary**: Overall performance assessment
2. **Overall Scores**: Tier 2 metric scores (0-100)
3. **Tier 2 Metrics Details**: Detailed breakdown of each metric
4. **Strengths**: Areas where you performed well
5. **Areas for Improvement**: Areas needing attention
6. **Recommendations**: Actionable advice for improvement
7. **Visualizations**: 
   - Tier 1 emotion timeline
   - Confidence score timeline
   - Engagement breakdown
   - Stress timeline with peaks
   - Authenticity breakdown
   - Metric comparison chart

### Results Dictionary

```python
{
    'video_path': str,
    'video_results': {
        'frames': List[np.ndarray],
        'timestamps': List[float],
        'face_detections': List[Dict],
        'total_frames': int,
        'duration': float
    },
    'tier1_results': List[Dict],  # Emotion predictions per frame
    'tier2_metrics': {
        'confidence': {
            'overall_score': float,
            'timeline': List[float],
            'trend': str
        },
        'engagement': {
            'overall_score': float,
            'variety_score': float,
            'switch_score': float,
            'num_transitions': int,
            'trend': str
        },
        'stress': {
            'overall_score': float,
            'timeline': List[float],
            'stress_peaks': List[Dict],
            'trend': str
        },
        'authenticity': {
            'overall_score': float,
            'eye_involvement': float,
            'duration_score': float,
            'num_smiles': int,
            'avg_smile_duration': float
        }
    },
    'feedback': {
        'summary': str,
        'score_summary': Dict[str, float],
        'strengths': List[Dict],
        'areas_for_improvement': List[Dict],
        'recommendations': List[Dict]
    },
    'report_path': str
}
```

## Tier 2 Metrics Explained

### Confidence Score (0-100)
- **Formula**: Weighted combination of emotions
  - Positive: Happiness (1.0), Surprise (0.8), Neutral (0.6)
  - Negative: Fear (-0.8), Anger (-0.7), Sadness (-0.5), Disgust (-0.6)
- **Interpretation**: Higher score = more confident demeanor

### Engagement Level (0-100)
- **Components**:
  - Variety (70%): Shannon entropy of emotion distribution
  - Switches (30%): Number of emotion transitions
- **Interpretation**: Higher score = more dynamic and engaged

### Stress Indicators (0-100)
- **Formula**: Weighted combination of negative emotions
  - Fear (0.4) + Anger (0.35) + Disgust (0.25)
- **Interpretation**: Lower score = less stress (better)

### Authenticity Score (0-100)
- **Components**:
  - Eye Involvement (70%): Eye corner movement during smiles
  - Smile Duration (30%): Natural range 1-3 seconds
- **Interpretation**: Higher score = more genuine expressions

## Troubleshooting

### Model Files Not Found
**Error**: `FileNotFoundError: Model checkpoint not found`

**Solution**: 
1. Ensure model files are downloaded
2. Update paths in `config/config.yaml`
3. Use absolute paths if relative paths don't work

### No Faces Detected
**Error**: `Warning: No faces detected in video`

**Solution**:
- Check video quality and lighting
- Ensure face is clearly visible
- Adjust `face_detection_confidence` in config (lower value = more sensitive)

### CUDA Out of Memory
**Error**: `RuntimeError: CUDA out of memory`

**Solution**:
- Reduce `frame_resize_width` in config
- Process shorter video segments
- Use CPU instead: set `device: "cpu"` in config

### MediaPipe Import Errors
**Error**: `ImportError: MediaPipe import failed`

**Solution**:
```bash
pip install --upgrade mediapipe
```

### Missing Dependencies
**Error**: `ModuleNotFoundError`

**Solution**:
```bash
pip install -r requirements.txt
```

## Performance Considerations

- **Processing Speed**: ~2-5 seconds per second of video (depends on GPU)
- **Memory Usage**: ~2-4 GB GPU memory (with CUDA)
- **Video Format**: Supports common formats (MP4, AVI, MOV, etc.)
- **Recommended Video Length**: 1-10 minutes for best results

## File Structure

```
production-ready/
├── src/
│   ├── models/
│   │   ├── poster_model.py          # POSTER V2 architecture
│   │   └── model_loader.py          # Model loading utilities
│   ├── facial_analysis/
│   │   └── poster_classifier.py     # POSTER inference wrapper
│   ├── preprocessing/
│   │   ├── video_processor.py       # Frame extraction & face detection
│   │   ├── face_mesh_extractor.py  # Eye landmark extraction
│   │   └── utils.py                 # Utility functions
│   ├── metrics/
│   │   ├── confidence_calculator.py
│   │   ├── engagement_calculator.py
│   │   ├── stress_calculator.py
│   │   └── authenticity_calculator.py
│   ├── feedback/
│   │   ├── feedback_generator.py    # Enhanced feedback generation
│   │   └── templates.py              # Feedback templates
│   ├── visualization/
│   │   └── report_generator.py      # HTML report generation
│   └── main.py                       # Main pipeline
├── config/
│   └── config.yaml                   # Configuration file
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## License

[Specify your license here]

## Citation

If you use POSTER V2 model, please cite the original paper:
```
[POSTER V2 Citation]
```

## Support

For issues and questions:
1. Check the Troubleshooting section
2. Review configuration settings
3. Ensure all dependencies are installed
4. Verify model files are in correct locations

## Version

**Version**: 1.0.0
**Last Updated**: 2025-01-24

