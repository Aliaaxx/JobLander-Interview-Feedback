"""
Main pipeline orchestrator for video interview analysis
"""
import yaml
import sys
from pathlib import Path
from typing import Dict, Optional
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import VideoProcessor
from src.preprocessing.face_mesh_extractor import FaceMeshExtractor
from src.facial_analysis.poster_classifier import PosterClassifier
from src.metrics.confidence_calculator import calculate_confidence
from src.metrics.engagement_calculator import calculate_engagement
from src.metrics.stress_calculator import calculate_stress
from src.metrics.authenticity_calculator import calculate_authenticity
from src.feedback.feedback_generator import FeedbackGenerator
from src.visualization.report_generator import ReportGenerator


def load_config(config_path: Optional[str] = None) -> Dict:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to configuration file (default: config/config.yaml relative to script)
        
    Returns:
        Configuration dictionary
    """
    if config_path is None:
        # Default to config/config.yaml relative to production-ready directory
        script_dir = Path(__file__).parent.parent
        config_path = script_dir / "config" / "config.yaml"
    else:
        config_path = Path(config_path)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def analyze_interview_video(video_path: str, config: Optional[Dict] = None,
                           output_dir: Optional[str] = None) -> Dict:
    """
    Main pipeline: Process video and generate feedback
    
    Args:
        video_path: Path to input video file
        config: Configuration dictionary (loads from file if None)
        output_dir: Output directory for results
        
    Returns:
        Dictionary with complete analysis results and feedback
    """
    # Load configuration
    if config is None:
        config = load_config()
    
    # Set output directory
    if output_dir is None:
        output_dir = config.get('paths', {}).get('output_reports', 'output/reports')
    
    print(f"Processing video: {video_path}")
    print("=" * 60)
    
    # Step 1: Preprocess video and extract frames
    print("Step 1: Preprocessing video...")
    video_processor = VideoProcessor(config)
    video_results = video_processor.process_video(video_path, output_dir=output_dir)
    print(f"  - Extracted {video_results['total_frames']} frames")
    print(f"  - Video duration: {video_results['duration']:.2f} seconds")
    
    # Step 2: Extract eye landmarks using MediaPipe Face Mesh
    print("\nStep 2: Extracting eye landmarks...")
    face_mesh_extractor = FaceMeshExtractor(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    )
    
    frames = video_results['frames']
    landmarks_sequence = face_mesh_extractor.extract_eye_landmarks_batch(frames)
    landmarks_detected = sum(1 for lm in landmarks_sequence if lm is not None)
    print(f"  - Extracted landmarks from {landmarks_detected}/{len(frames)} frames")
    
    # Step 3: Run POSTER V2 inference (Tier 1 emotions)
    print("\nStep 3: Running POSTER V2 emotion classification...")
    poster_classifier = PosterClassifier(config)
    
    # Extract face regions for POSTER
    tier1_results = []
    face_frames = []
    
    for detection in video_results['face_detections']:
        if detection['faces']:
            # Take the first (most confident) face
            face_image = detection['faces'][0]['face_image']
            face_frames.append(face_image)
            
            # Run POSTER inference
            prediction = poster_classifier.predict_single(face_image)
            tier1_results.append(prediction)
        else:
            # No face detected - use neutral prediction
            tier1_results.append({
                'emotion': 'Neutral',
                'confidence': 0.0,
                'probabilities': {
                    'Surprise': 0.0, 'Fear': 0.0, 'Disgust': 0.0,
                    'Happiness': 0.0, 'Sadness': 0.0, 'Anger': 0.0,
                    'Neutral': 1.0
                }
            })
    
    print(f"  - Analyzed {len(tier1_results)} frames")
    if tier1_results:
        emotion_counts = {}
        for result in tier1_results:
            emotion = result['emotion']
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        dominant_emotion = max(emotion_counts.items(), key=lambda x: x[1])[0] if emotion_counts else 'Unknown'
        print(f"  - Dominant emotion: {dominant_emotion}")
    
    # Step 4: Calculate Tier 2 metrics
    print("\nStep 4: Calculating Tier 2 metrics...")
    
    # Prepare emotion probabilities sequence
    emotion_probs_sequence = [result['probabilities'] for result in tier1_results]
    
    # Confidence score
    confidence_config = config.get('metrics', {}).get('confidence', {})
    confidence_metrics = calculate_confidence(emotion_probs_sequence, confidence_config)
    print(f"  - Confidence score: {confidence_metrics['overall_score']:.1f}/100 ({confidence_metrics['trend']})")
    
    # Engagement level
    engagement_config = config.get('metrics', {}).get('engagement', {})
    engagement_metrics = calculate_engagement(tier1_results, engagement_config)
    print(f"  - Engagement score: {engagement_metrics['overall_score']:.1f}/100")
    print(f"    Variety: {engagement_metrics['variety_score']:.2f}, Transitions: {engagement_metrics['num_transitions']}")
    
    # Stress indicators
    stress_config = config.get('metrics', {}).get('stress', {})
    stress_metrics = calculate_stress(emotion_probs_sequence, stress_config)
    print(f"  - Stress score: {stress_metrics['overall_score']:.1f}/100 ({stress_metrics['trend']})")
    print(f"    Stress peaks: {len(stress_metrics['stress_peaks'])}")
    
    # Authenticity score
    authenticity_config = config.get('metrics', {}).get('authenticity', {})
    timestamps = video_results['timestamps']
    authenticity_metrics = calculate_authenticity(
        landmarks_sequence, tier1_results, timestamps, authenticity_config
    )
    print(f"  - Authenticity score: {authenticity_metrics['overall_score']:.1f}/100")
    print(f"    Eye involvement: {authenticity_metrics['eye_involvement']:.2f}, "
          f"Smiles: {authenticity_metrics['num_smiles']}")
    
    # Step 5: Generate feedback
    print("\nStep 5: Generating feedback...")
    feedback_generator = FeedbackGenerator(config)
    feedback = feedback_generator.generate_feedback(
        tier1_results,
        confidence_metrics,
        engagement_metrics,
        stress_metrics,
        authenticity_metrics,
        timestamps
    )
    print(f"  - Identified {len(feedback.get('strengths', []))} strengths")
    print(f"  - Identified {len(feedback.get('areas_for_improvement', []))} areas for improvement")
    print(f"  - Generated {len(feedback.get('recommendations', []))} recommendations")
    
    # Step 6: Generate report
    print("\nStep 6: Generating visual report...")
    report_generator = ReportGenerator(output_dir=output_dir)
    report_path = report_generator.generate_report(
        feedback,
        tier1_results,
        confidence_metrics,
        engagement_metrics,
        stress_metrics,
        authenticity_metrics,
        timestamps,
        video_path
    )
    print(f"  - Report saved to: {report_path}")
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    
    # Return complete results
    return {
        'video_path': video_path,
        'video_results': video_results,
        'tier1_results': tier1_results,
        'tier2_metrics': {
            'confidence': confidence_metrics,
            'engagement': engagement_metrics,
            'stress': stress_metrics,
            'authenticity': authenticity_metrics
        },
        'feedback': feedback,
        'report_path': report_path
    }


def main():
    """Main entry point for command-line usage"""
    parser = argparse.ArgumentParser(description='Analyze interview video for emotional feedback')
    parser.add_argument('video_path', type=str, help='Path to input video file')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file (default: config/config.yaml)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Run analysis
    results = analyze_interview_video(args.video_path, config, args.output)
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    score_summary = results['feedback'].get('score_summary', {})
    for metric, score in score_summary.items():
        print(f"{metric.capitalize()}: {score:.1f}/100")
    
    print(f"\nReport available at: {results['report_path']}")


if __name__ == "__main__":
    main()

