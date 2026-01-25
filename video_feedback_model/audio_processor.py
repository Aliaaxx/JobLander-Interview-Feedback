"""
Audio preprocessing module for extracting audio and features from video
"""
import librosa
import numpy as np
from typing import List, Dict, Optional, Tuple
import soundfile as sf
from pathlib import Path
import moviepy.editor as mp
from scipy import signal

from .utils import ensure_dir, validate_audio_file


class AudioProcessor:
    """Process audio from video files and extract features"""
    
    def __init__(self, config: Dict):
        """
        Initialize audio processor
        
        Args:
            config: Configuration dictionary with audio processing parameters
        """
        self.config = config
        audio_config = config.get('audio', {})
        self.sample_rate = audio_config.get('sample_rate', 16000)
        self.segment_length = audio_config.get('segment_length', 3)
        self.mfcc_features = audio_config.get('mfcc_features', 13)
        self.hop_length = audio_config.get('hop_length', 512)
        self.n_fft = audio_config.get('n_fft', 2048)
    
    def extract_audio_from_video(self, video_path: str, output_path: Optional[str] = None) -> np.ndarray:
        """
        Extract audio track from video file
        
        Args:
            video_path: Path to input video file
            output_path: Optional path to save extracted audio
            
        Returns:
            Audio signal as numpy array
        """
        try:
            video = mp.VideoFileClip(video_path)
            audio = video.audio
            
            if audio is None:
                raise ValueError(f"No audio track found in video: {video_path}")
            
            # Extract audio array
            audio_array = audio.to_soundarray(fps=self.sample_rate)
            
            # Convert stereo to mono if needed
            if len(audio_array.shape) > 1:
                audio_array = np.mean(audio_array, axis=1)
            
            # Save if output path specified
            if output_path:
                output_path_obj = Path(output_path)
                ensure_dir(output_path_obj.parent)
                sf.write(str(output_path_obj), audio_array, self.sample_rate)
            
            video.close()
            return audio_array
            
        except Exception as e:
            raise ValueError(f"Error extracting audio from video: {str(e)}")
    
    def segment_audio(self, audio: np.ndarray) -> List[np.ndarray]:
        """
        Segment audio into fixed-length chunks
        
        Args:
            audio: Audio signal array
            
        Returns:
            List of audio segments
        """
        segment_samples = int(self.segment_length * self.sample_rate)
        segments = []
        
        for i in range(0, len(audio), segment_samples):
            segment = audio[i:i + segment_samples]
            if len(segment) >= segment_samples * 0.5:  # At least 50% of desired length
                # Pad if necessary
                if len(segment) < segment_samples:
                    segment = np.pad(segment, (0, segment_samples - len(segment)), mode='constant')
                segments.append(segment)
        
        return segments
    
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract MFCC features from audio
        
        Args:
            audio: Audio signal array
            
        Returns:
            MFCC feature matrix
        """
        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.mfcc_features,
            hop_length=self.hop_length,
            n_fft=self.n_fft
        )
        return mfccs.T  # Transpose to get (time_steps, features)
    
    def extract_prosodic_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract prosodic features (pitch, energy, speaking rate)
        
        Args:
            audio: Audio signal array
            
        Returns:
            Dictionary of prosodic features
        """
        # Pitch (F0) using librosa
        pitches, magnitudes = librosa.piptrack(y=audio, sr=self.sample_rate)
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        mean_pitch = np.mean(pitch_values) if pitch_values else 0.0
        pitch_std = np.std(pitch_values) if pitch_values else 0.0
        
        # Energy (RMS)
        rms = librosa.feature.rms(y=audio, hop_length=self.hop_length)[0]
        mean_energy = np.mean(rms)
        energy_std = np.std(rms)
        
        # Speaking rate (zero-crossing rate)
        zcr = librosa.feature.zero_crossing_rate(audio, hop_length=self.hop_length)[0]
        mean_zcr = np.mean(zcr)
        
        # Duration
        duration = len(audio) / self.sample_rate
        
        return {
            'mean_pitch': float(mean_pitch),
            'pitch_std': float(pitch_std),
            'mean_energy': float(mean_energy),
            'energy_std': float(energy_std),
            'speaking_rate': float(mean_zcr),
            'duration': float(duration)
        }
    
    def extract_spectral_features(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Extract spectral features
        
        Args:
            audio: Audio signal array
            
        Returns:
            Dictionary of spectral features
        """
        # Spectral centroid
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)[0]
        
        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate)[0]
        
        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=self.sample_rate)[0]
        
        return {
            'mean_spectral_centroid': float(np.mean(spectral_centroids)),
            'std_spectral_centroid': float(np.std(spectral_centroids)),
            'mean_spectral_rolloff': float(np.mean(spectral_rolloff)),
            'mean_spectral_bandwidth': float(np.mean(spectral_bandwidth))
        }
    
    def extract_all_features(self, audio: np.ndarray) -> Dict:
        """
        Extract all audio features (MFCC, prosodic, spectral)
        
        Args:
            audio: Audio signal array
            
        Returns:
            Dictionary containing all extracted features
        """
        mfcc_features = self.extract_mfcc(audio)
        prosodic_features = self.extract_prosodic_features(audio)
        spectral_features = self.extract_spectral_features(audio)
        
        return {
            'mfcc': mfcc_features,
            'prosodic': prosodic_features,
            'spectral': spectral_features,
            'audio_length': len(audio) / self.sample_rate
        }
    
    def process_audio(self, video_path: str, output_dir: Optional[str] = None) -> Dict:
        """
        Complete audio processing pipeline
        
        Args:
            video_path: Path to input video file
            output_dir: Optional directory to save processed audio
            
        Returns:
            Dictionary containing audio data and features
        """
        # Extract audio from video
        audio = self.extract_audio_from_video(
            video_path,
            output_path=Path(output_dir) / "audio.wav" if output_dir else None
        )
        
        # Segment audio
        segments = self.segment_audio(audio)
        
        # Extract features for each segment
        segment_features = []
        for i, segment in enumerate(segments):
            features = self.extract_all_features(segment)
            segment_features.append({
                'segment_idx': i,
                'start_time': i * self.segment_length,
                'end_time': (i + 1) * self.segment_length,
                'features': features,
                'audio_signal': segment  # Store audio signal for later use
            })
        
        # Overall features
        overall_features = self.extract_all_features(audio)
        
        return {
            'audio_signal': audio,
            'sample_rate': self.sample_rate,
            'segments': segment_features,
            'overall_features': overall_features,
            'total_duration': len(audio) / self.sample_rate,
            'num_segments': len(segments)
        }