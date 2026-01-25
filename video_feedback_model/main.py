"""
Main pipeline orchestrator for video interview analysis
"""
import yaml
import sys
from pathlib import Path
from typing import Dict, Optional
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from preprocessing import VideoProcessor, AudioProcessor
from facial_analysis import EmotionClassifier
from audio_analysis import AudioEmotionClassifier
from integration import MultiModalFusion, TemporalAnalyzer
from feedback import FeedbackGenerator
from visualization import ReportGenerator


def load_config(config_path: str = "config/config.yaml") -> Dict:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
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
    
    # Convert output_dir to Path object for proper path operations
    if output_dir is not None:
        if isinstance(output_dir, str):
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Processing video: {video_path}")
    print("=" * 60)
    
    # Step 1: Preprocess video
    print("Step 1: Preprocessing video...")
    video_processor = VideoProcessor(config)
    video_results = video_processor.process_video(video_path, output_dir=output_dir)
    print(f"  - Extracted {video_results['total_frames']} frames")
    print(f"  - Video duration: {video_results['duration']:.2f} seconds")
    
    # Step 2: Preprocess audio
    print("\nStep 2: Preprocessing audio...")
    audio_processor = AudioProcessor(config)
    audio_results = audio_processor.process_audio(video_path, output_dir=output_dir)
    print(f"  - Audio duration: {audio_results['total_duration']:.2f} seconds")
    print(f"  - Number of segments: {audio_results['num_segments']}")
    
    # Step 3: Analyze facial expressions
    print("\nStep 3: Analyzing facial expressions...")
    facial_classifier = EmotionClassifier(config)
    
    # Extract face sequence
    face_sequence = []
    for detection in video_results['face_detections']:
        if detection['faces']:
            # Take the first (most confident) face
            face_sequence.append(detection['faces'][0]['face_image'])
    
    if face_sequence:
        facial_analysis = facial_classifier.analyze_sequence(face_sequence)
        print(f"  - Analyzed {len(face_sequence)} face frames")
        print(f"  - Dominant emotion: {facial_analysis.get('dominant_emotion', 'unknown')}")
    else:
        print("  - Warning: No faces detected in video")
        facial_analysis = {
            'emotions': [],
            'dominant_emotion': None,
            'emotion_distribution': {},
            'stability_score': 0.0
        }
    
    # Step 4: Analyze audio emotions
    print("\nStep 4: Analyzing audio emotions...")
    audio_classifier = AudioEmotionClassifier(config)
    
    audio_segments = audio_results.get('segments', [])
    if audio_segments:
        # Extract audio signals from segments
        segment_audio_signals = []
        for seg in audio_segments:
            if 'features' in seg and 'audio_signal' in seg:
                segment_audio_signals.append(seg['audio_signal'])
            elif 'features' in seg:
                # Fallback: reconstruct from features if needed
                # For now, skip segments without audio signal
                continue
        
        if segment_audio_signals:
            audio_emotion_analysis = audio_classifier.analyze_segments(segment_audio_signals)
        else:
            # Use overall audio if segments not available
            overall_audio = audio_results.get('audio_signal')
            if overall_audio is not None:
                audio_emotion_analysis = audio_classifier.analyze_segments([overall_audio])
            else:
                audio_emotion_analysis = {
                    'segment_predictions': [],
                    'overall_scores': {},
                    'temporal_trend': 'stable'
                }
        print(f"  - Analyzed {len(audio_segments)} audio segments")
        print(f"  - Temporal trend: {audio_emotion_analysis.get('temporal_trend', 'unknown')}")
    else:
        print("  - Warning: No audio segments extracted")
        audio_emotion_analysis = {
            'segment_predictions': [],
            'overall_scores': {},
            'temporal_trend': 'stable'
        }
    
    # Step 5: Fuse multi-modal results
    print("\nStep 5: Fusing multi-modal results...")
    fusion = MultiModalFusion(config)
    fused_results = fusion.fuse(facial_analysis, audio_emotion_analysis)
    print(f"  - Fusion method: {fused_results.get('fusion_method', 'unknown')}")
    print(f"  - Dominant emotion: {fused_results.get('dominant_emotion', 'unknown')}")
    
    # Step 6: Temporal analysis
    print("\nStep 6: Performing temporal analysis...")
    temporal_analyzer = TemporalAnalyzer()
    
    # Prepare timelines
    facial_timeline = []
    for detection in video_results['face_detections']:
        if detection['faces']:
            face = detection['faces'][0]
            facial_timeline.append({
                'interview_emotion': face.get('interview_emotion', 'neutral'),
                'confidence': face.get('confidence', 0.5)
            })
    
    audio_timeline = []
    for seg in audio_segments:
        if 'features' in seg:
            # Use prosodic features to estimate emotions
            features = seg.get('features', {})
            prosodic = features.get('prosodic', {})
            if prosodic:
                audio_timeline.append({
                    'emotion_scores': audio_classifier.map_to_interview_emotions(prosodic)
                })
    
    timestamps = video_results.get('timestamps', [])
    temporal_analysis = temporal_analyzer.analyze_temporal_patterns(
        facial_timeline, audio_timeline, timestamps
    )
    print(f"  - Analyzed {len(timestamps)} time points")
    
    # Step 7: Generate feedback
    print("\nStep 7: Generating feedback...")
    feedback_generator = FeedbackGenerator(config)
    feedback = feedback_generator.generate_feedback(
        fused_results, temporal_analysis, facial_analysis, audio_emotion_analysis
    )
    print(f"  - Identified {len(feedback.get('strengths', []))} strengths")
    print(f"  - Identified {len(feedback.get('areas_for_improvement', []))} areas for improvement")
    print(f"  - Generated {len(feedback.get('recommendations', []))} recommendations")
    
    # Step 8: Generate report
    print("\nStep 8: Generating visual report...")
    report_generator = ReportGenerator(output_dir=str(output_dir))
    report_path = report_generator.generate_report(
        feedback, fused_results, temporal_analysis, video_path
    )
    print(f"  - Report saved to: {report_path}")
    
    # Generate interactive report
    interactive_report_path = report_generator.generate_interactive_report(
        feedback, fused_results, temporal_analysis
    )
    print(f"  - Interactive report saved to: {interactive_report_path}")
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    
    # Return complete results
    return {
        'video_path': video_path,
        'video_results': video_results,
        'audio_results': audio_results,
        'facial_analysis': facial_analysis,
        'audio_analysis': audio_emotion_analysis,
        'fused_results': fused_results,
        'temporal_analysis': temporal_analysis,
        'feedback': feedback,
        'report_path': report_path,
        'interactive_report_path': interactive_report_path
    }


def main():
    """Main entry point for command-line usage"""
    parser = argparse.ArgumentParser(description='Analyze interview video for emotional feedback')
    parser.add_argument('video_path', type=str, help='Path to input video file')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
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
    scores = score_summary.get('scores', {})
    for emotion, score in scores.items():
        print(f"{emotion.capitalize()}: {score:.1f}/100")
    
    print(f"\nReport available at: {results['report_path']}")


if __name__ == "__main__":
    main()