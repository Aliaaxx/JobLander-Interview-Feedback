"""
Enhanced feedback generation module
"""
from typing import Dict, List
import numpy as np

from .templates import FeedbackTemplates


class FeedbackGenerator:
    """Generate comprehensive feedback from Tier 2 metrics"""
    
    def __init__(self, config: Dict):
        """
        Initialize feedback generator
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        feedback_config = config.get('feedback', {})
        self.thresholds = feedback_config.get('thresholds', {
            'confidence': 60,
            'engagement': 50,
            'stress': 40,
            'authenticity': 65
        })
    
    def generate_feedback(
        self,
        tier1_results: List[Dict],
        confidence_metrics: Dict,
        engagement_metrics: Dict,
        stress_metrics: Dict,
        authenticity_metrics: Dict,
        timestamps: List[float]
    ) -> Dict:
        """
        Generate comprehensive feedback from all metrics
        
        Args:
            tier1_results: List of Tier 1 emotion predictions
            confidence_metrics: Confidence calculation results
            engagement_metrics: Engagement calculation results
            stress_metrics: Stress calculation results
            authenticity_metrics: Authenticity calculation results
            timestamps: Video timestamps
            
        Returns:
            Complete feedback dictionary
        """
        # Generate feedback for each metric
        confidence_feedback = self._generate_confidence_feedback(confidence_metrics)
        engagement_feedback = self._generate_engagement_feedback(engagement_metrics)
        stress_feedback = self._generate_stress_feedback(stress_metrics)
        authenticity_feedback = self._generate_authenticity_feedback(authenticity_metrics)
        
        # Identify strengths and improvements
        strengths = []
        improvements = []
        
        if confidence_feedback['category'] == 'strength':
            strengths.append(confidence_feedback)
        else:
            improvements.append(confidence_feedback)
        
        if engagement_feedback['category'] == 'strength':
            strengths.append(engagement_feedback)
        else:
            improvements.append(engagement_feedback)
        
        if stress_feedback['category'] == 'strength':
            strengths.append(stress_feedback)
        else:
            improvements.append(stress_feedback)
        
        if authenticity_feedback['category'] == 'strength':
            strengths.append(authenticity_feedback)
        else:
            improvements.append(authenticity_feedback)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            confidence_metrics, engagement_metrics, stress_metrics, authenticity_metrics
        )
        
        # Generate overall summary
        summary = self._generate_summary(
            confidence_metrics, engagement_metrics, stress_metrics, authenticity_metrics
        )
        
        # Create score summary
        score_summary = {
            'confidence': confidence_metrics.get('overall_score', 0.0),
            'engagement': engagement_metrics.get('overall_score', 0.0),
            'stress': stress_metrics.get('overall_score', 0.0),
            'authenticity': authenticity_metrics.get('overall_score', 0.0)
        }
        
        return {
            'summary': summary,
            'score_summary': score_summary,
            'strengths': strengths,
            'areas_for_improvement': improvements,
            'recommendations': recommendations,
            'detailed_feedback': {
                'confidence': confidence_feedback,
                'engagement': engagement_feedback,
                'stress': stress_feedback,
                'authenticity': authenticity_feedback
            },
            'metrics': {
                'confidence': confidence_metrics,
                'engagement': engagement_metrics,
                'stress': stress_metrics,
                'authenticity': authenticity_metrics
            }
        }
    
    def _generate_confidence_feedback(self, metrics: Dict) -> Dict:
        """Generate confidence feedback"""
        score = metrics.get('overall_score', 0.0)
        trend = metrics.get('trend', 'stable')
        
        feedback = FeedbackTemplates.get_confidence_feedback(score, trend)
        
        return {
            'metric': 'confidence',
            'score': score,
            'threshold': self.thresholds.get('confidence', 60),
            **feedback
        }
    
    def _generate_engagement_feedback(self, metrics: Dict) -> Dict:
        """Generate engagement feedback"""
        score = metrics.get('overall_score', 0.0)
        variety_score = metrics.get('variety_score', 0.0)
        trend = metrics.get('trend', 'stable')
        
        feedback = FeedbackTemplates.get_engagement_feedback(score, variety_score, trend)
        
        return {
            'metric': 'engagement',
            'score': score,
            'threshold': self.thresholds.get('engagement', 50),
            **feedback
        }
    
    def _generate_stress_feedback(self, metrics: Dict) -> Dict:
        """Generate stress feedback"""
        score = metrics.get('overall_score', 0.0)
        peaks = metrics.get('stress_peaks', [])
        trend = metrics.get('trend', 'stable')
        
        feedback = FeedbackTemplates.get_stress_feedback(score, peaks, trend)
        
        return {
            'metric': 'stress',
            'score': score,
            'threshold': self.thresholds.get('stress', 40),
            **feedback
        }
    
    def _generate_authenticity_feedback(self, metrics: Dict) -> Dict:
        """Generate authenticity feedback"""
        score = metrics.get('overall_score', 0.0)
        eye_involvement = metrics.get('eye_involvement', 0.0)
        duration_score = metrics.get('duration_score', 0.0)
        num_smiles = metrics.get('num_smiles', 0)
        
        feedback = FeedbackTemplates.get_authenticity_feedback(
            score, eye_involvement, duration_score, num_smiles
        )
        
        return {
            'metric': 'authenticity',
            'score': score,
            'threshold': self.thresholds.get('authenticity', 65),
            **feedback
        }
    
    def _generate_recommendations(
        self,
        confidence_metrics: Dict,
        engagement_metrics: Dict,
        stress_metrics: Dict,
        authenticity_metrics: Dict
    ) -> List[Dict]:
        """Generate specific recommendations"""
        recommendations = []
        
        # Confidence recommendations
        conf_score = confidence_metrics.get('overall_score', 0.0)
        conf_trend = confidence_metrics.get('trend', 'stable')
        if conf_score < self.thresholds.get('confidence', 60):
            if conf_trend == 'declining':
                recommendations.append({
                    'category': 'confidence',
                    'message': FeedbackTemplates.get_recommendation('confidence', 'declining'),
                    'priority': 'high'
                })
            else:
                recommendations.append({
                    'category': 'confidence',
                    'message': FeedbackTemplates.get_recommendation('confidence', 'low'),
                    'priority': 'medium'
                })
        
        # Engagement recommendations
        eng_score = engagement_metrics.get('overall_score', 0.0)
        variety_score = engagement_metrics.get('variety_score', 0.0)
        if eng_score < self.thresholds.get('engagement', 50):
            if variety_score < 0.4:
                recommendations.append({
                    'category': 'engagement',
                    'message': FeedbackTemplates.get_recommendation('engagement', 'low_variety'),
                    'priority': 'medium'
                })
            else:
                recommendations.append({
                    'category': 'engagement',
                    'message': FeedbackTemplates.get_recommendation('engagement', 'static'),
                    'priority': 'medium'
                })
        
        # Stress recommendations
        stress_score = stress_metrics.get('overall_score', 0.0)
        stress_peaks = stress_metrics.get('stress_peaks', [])
        stress_trend = stress_metrics.get('trend', 'stable')
        if stress_score > self.thresholds.get('stress', 40):
            if stress_peaks:
                recommendations.append({
                    'category': 'stress',
                    'message': FeedbackTemplates.get_recommendation('stress', 'peaks'),
                    'priority': 'high'
                })
            elif stress_trend == 'increasing':
                recommendations.append({
                    'category': 'stress',
                    'message': FeedbackTemplates.get_recommendation('stress', 'increasing'),
                    'priority': 'high'
                })
            else:
                recommendations.append({
                    'category': 'stress',
                    'message': FeedbackTemplates.get_recommendation('stress', 'high'),
                    'priority': 'medium'
                })
        
        # Authenticity recommendations
        auth_score = authenticity_metrics.get('overall_score', 0.0)
        eye_involvement = authenticity_metrics.get('eye_involvement', 0.0)
        duration_score = authenticity_metrics.get('duration_score', 0.0)
        if auth_score < self.thresholds.get('authenticity', 65):
            if eye_involvement < 0.4:
                recommendations.append({
                    'category': 'authenticity',
                    'message': FeedbackTemplates.get_recommendation('authenticity', 'no_eye_involvement'),
                    'priority': 'medium'
                })
            elif duration_score < 0.7:
                recommendations.append({
                    'category': 'authenticity',
                    'message': FeedbackTemplates.get_recommendation('authenticity', 'duration'),
                    'priority': 'low'
                })
            else:
                recommendations.append({
                    'category': 'authenticity',
                    'message': FeedbackTemplates.get_recommendation('authenticity', 'forced'),
                    'priority': 'medium'
                })
        
        return recommendations
    
    def _generate_summary(
        self,
        confidence_metrics: Dict,
        engagement_metrics: Dict,
        stress_metrics: Dict,
        authenticity_metrics: Dict
    ) -> str:
        """Generate overall summary"""
        scores = {
            'confidence': confidence_metrics.get('overall_score', 0.0),
            'engagement': engagement_metrics.get('overall_score', 0.0),
            'stress': stress_metrics.get('overall_score', 0.0),
            'authenticity': authenticity_metrics.get('overall_score', 0.0)
        }
        
        overall_score = sum(scores.values()) / len(scores) if scores else 0.0
        
        summary_parts = []
        
        # Overall performance
        if overall_score >= 70:
            summary_parts.append("Overall, you demonstrated strong interview performance.")
        elif overall_score >= 50:
            summary_parts.append("Your interview performance was good, with room for improvement.")
        else:
            summary_parts.append("There are several areas where you can improve your interview performance.")
        
        # Key strengths
        strengths = []
        if scores['confidence'] >= self.thresholds.get('confidence', 60):
            strengths.append("confidence")
        if scores['engagement'] >= self.thresholds.get('engagement', 50):
            strengths.append("engagement")
        if scores['stress'] <= self.thresholds.get('stress', 40):
            strengths.append("stress management")
        if scores['authenticity'] >= self.thresholds.get('authenticity', 65):
            strengths.append("authenticity")
        
        if strengths:
            summary_parts.append(f"Your strengths include: {', '.join(strengths)}.")
        
        # Key improvements
        improvements = []
        if scores['confidence'] < self.thresholds.get('confidence', 60):
            improvements.append("confidence")
        if scores['engagement'] < self.thresholds.get('engagement', 50):
            improvements.append("engagement")
        if scores['stress'] > self.thresholds.get('stress', 40):
            improvements.append("stress management")
        if scores['authenticity'] < self.thresholds.get('authenticity', 65):
            improvements.append("authenticity")
        
        if improvements:
            summary_parts.append(f"Focus on improving: {', '.join(improvements)}.")
        
        return " ".join(summary_parts)

