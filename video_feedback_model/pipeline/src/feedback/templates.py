"""
Feedback templates for generating actionable interview feedback
"""
from typing import Dict, List
import random


class FeedbackTemplates:
    """Templates for generating feedback messages"""
    
    # Confidence templates
    CONFIDENCE_TEMPLATES = {
        'strength': [
            "You demonstrated strong confidence throughout the interview.",
            "Your confident demeanor was evident in your facial expressions.",
            "You maintained a confident presence, which is excellent for interview performance.",
            "Your confidence level was consistently high, showing good self-assurance."
        ],
        'improvement': [
            "Consider working on building more confidence through preparation and practice.",
            "Focus on projecting confidence through both verbal and non-verbal cues.",
            "Practice speaking with more conviction and self-assurance.",
            "Work on maintaining steady confidence levels throughout the interview."
        ],
        'trend_improving': [
            "Great! Your confidence improved over the course of the interview.",
            "You started more reserved but gained confidence as the interview progressed.",
            "Your confidence trend shows positive development during the interview."
        ],
        'trend_declining': [
            "Your confidence decreased during the interview - consider maintaining consistency.",
            "Try to maintain your initial confidence level throughout the entire interview.",
            "Your confidence declined over time - practice maintaining steady composure."
        ]
    }
    
    # Engagement templates
    ENGAGEMENT_TEMPLATES = {
        'strength': [
            "You showed excellent engagement and attentiveness during the interview.",
            "Your level of engagement was consistent and positive.",
            "You maintained good expression variety, showing active participation.",
            "Your dynamic expressions demonstrated strong engagement throughout."
        ],
        'improvement': [
            "Try to show more active engagement through varied expressions.",
            "Work on maintaining more dynamic facial expressions throughout the interview.",
            "Consider showing more expression variety to demonstrate engagement.",
            "Your expressions were too static - try to be more expressive and dynamic."
        ],
        'high_variety': [
            "Excellent expression variety - you showed dynamic engagement.",
            "Your varied expressions demonstrate active participation and interest."
        ],
        'low_variety': [
            "Your expressions were too uniform - try to show more variety.",
            "Consider varying your expressions more to demonstrate engagement."
        ]
    }
    
    # Stress templates
    STRESS_TEMPLATES = {
        'low': [
            "You maintained a calm and composed demeanor throughout the interview.",
            "Your stress levels were well-managed, showing good composure.",
            "You handled the interview situation calmly and confidently."
        ],
        'high': [
            "Consider practicing relaxation techniques to reduce stress during interviews.",
            "Work on managing anxiety through breathing exercises before interviews.",
            "Your stress levels were elevated - practice stress management techniques.",
            "Try to maintain a calmer demeanor - practice mock interviews to build confidence."
        ],
        'peaks': [
            "Stress spikes were detected at certain moments - identify triggers and prepare accordingly.",
            "You experienced stress peaks during the interview - practice handling these situations.",
            "Consider what caused stress spikes and prepare strategies to manage them."
        ],
        'trend_increasing': [
            "Your stress levels increased over time - try to maintain composure throughout.",
            "Stress accumulated during the interview - practice maintaining calm from start to finish."
        ],
        'trend_decreasing': [
            "Good! Your stress levels decreased as the interview progressed.",
            "You successfully managed stress and became more comfortable over time."
        ]
    }
    
    # Authenticity templates
    AUTHENTICITY_TEMPLATES = {
        'strength': [
            "Your expressions appeared natural and authentic throughout the interview.",
            "You showed genuine emotions with good eye involvement in your smiles.",
            "Your authentic expressions came through clearly, showing genuine interest."
        ],
        'improvement': [
            "Work on making your expressions more natural and authentic.",
            "Try to involve your eyes more when smiling for a more genuine appearance.",
            "Your smiles appeared forced - focus on natural, eye-involved expressions.",
            "Practice showing genuine emotions with proper eye engagement."
        ],
        'eye_involvement': [
            "Your smiles reached your eyes, showing genuine happiness.",
            "Good eye involvement in your expressions - this shows authenticity."
        ],
        'no_eye_involvement': [
            "Your smiles didn't reach your eyes - try to show more genuine expressions.",
            "Work on involving your eyes when smiling for more authentic expressions."
        ],
        'duration_issue': [
            "Your smiles were too brief or too long - natural smiles typically last 1-3 seconds.",
            "Work on maintaining natural smile duration (1-3 seconds) for authenticity."
        ]
    }
    
    @staticmethod
    def get_confidence_feedback(score: float, trend: str) -> Dict[str, str]:
        """Get confidence feedback based on score and trend"""
        if score >= 70:
            message = random.choice(FeedbackTemplates.CONFIDENCE_TEMPLATES['strength'])
            category = 'strength'
        else:
            message = random.choice(FeedbackTemplates.CONFIDENCE_TEMPLATES['improvement'])
            category = 'improvement'
        
        trend_message = ""
        if trend == 'improving':
            trend_message = random.choice(FeedbackTemplates.CONFIDENCE_TEMPLATES['trend_improving'])
        elif trend == 'declining':
            trend_message = random.choice(FeedbackTemplates.CONFIDENCE_TEMPLATES['trend_declining'])
        
        return {
            'category': category,
            'message': message,
            'trend_message': trend_message,
            'score': score
        }
    
    @staticmethod
    def get_engagement_feedback(score: float, variety_score: float, trend: str) -> Dict[str, str]:
        """Get engagement feedback"""
        if score >= 60:
            message = random.choice(FeedbackTemplates.ENGAGEMENT_TEMPLATES['strength'])
            category = 'strength'
        else:
            message = random.choice(FeedbackTemplates.ENGAGEMENT_TEMPLATES['improvement'])
            category = 'improvement'
        
        variety_message = ""
        if variety_score >= 0.7:
            variety_message = random.choice(FeedbackTemplates.ENGAGEMENT_TEMPLATES['high_variety'])
        elif variety_score < 0.4:
            variety_message = random.choice(FeedbackTemplates.ENGAGEMENT_TEMPLATES['low_variety'])
        
        return {
            'category': category,
            'message': message,
            'variety_message': variety_message,
            'score': score
        }
    
    @staticmethod
    def get_stress_feedback(score: float, peaks: List, trend: str) -> Dict[str, str]:
        """Get stress feedback"""
        if score <= 30:
            message = random.choice(FeedbackTemplates.STRESS_TEMPLATES['low'])
            category = 'strength'
        else:
            message = random.choice(FeedbackTemplates.STRESS_TEMPLATES['high'])
            category = 'improvement'
        
        trend_message = ""
        if trend == 'increasing':
            trend_message = random.choice(FeedbackTemplates.STRESS_TEMPLATES['trend_increasing'])
        elif trend == 'decreasing':
            trend_message = random.choice(FeedbackTemplates.STRESS_TEMPLATES['trend_decreasing'])
        
        peaks_message = ""
        if peaks:
            peaks_message = random.choice(FeedbackTemplates.STRESS_TEMPLATES['peaks'])
        
        return {
            'category': category,
            'message': message,
            'trend_message': trend_message,
            'peaks_message': peaks_message,
            'score': score,
            'num_peaks': len(peaks)
        }
    
    @staticmethod
    def get_authenticity_feedback(score: float, eye_involvement: float, duration_score: float, 
                                  num_smiles: int) -> Dict[str, str]:
        """Get authenticity feedback"""
        if score >= 65:
            message = random.choice(FeedbackTemplates.AUTHENTICITY_TEMPLATES['strength'])
            category = 'strength'
        else:
            message = random.choice(FeedbackTemplates.AUTHENTICITY_TEMPLATES['improvement'])
            category = 'improvement'
        
        eye_message = ""
        if eye_involvement >= 0.7:
            eye_message = random.choice(FeedbackTemplates.AUTHENTICITY_TEMPLATES['eye_involvement'])
        elif eye_involvement < 0.4:
            eye_message = random.choice(FeedbackTemplates.AUTHENTICITY_TEMPLATES['no_eye_involvement'])
        
        duration_message = ""
        if duration_score < 0.7:
            duration_message = random.choice(FeedbackTemplates.AUTHENTICITY_TEMPLATES['duration_issue'])
        
        return {
            'category': category,
            'message': message,
            'eye_message': eye_message,
            'duration_message': duration_message,
            'score': score,
            'num_smiles': num_smiles
        }
    
    @staticmethod
    def get_recommendation(metric: str, issue: str) -> str:
        """Get specific recommendation based on metric and issue"""
        recommendations = {
            'confidence': {
                'low': "Practice mock interviews to build confidence. Prepare thoroughly and visualize success.",
                'declining': "Work on maintaining confidence throughout. Take deep breaths and stay positive.",
                'inconsistent': "Focus on consistent confidence. Practice maintaining composure in all situations."
            },
            'engagement': {
                'low_variety': "Vary your expressions more. Show interest through facial expressions and body language.",
                'static': "Be more dynamic in your expressions. Show enthusiasm and active listening.",
                'low_switches': "Allow your expressions to change naturally. Don't force a single expression."
            },
            'stress': {
                'high': "Practice stress management techniques. Try breathing exercises and positive self-talk.",
                'peaks': "Identify what triggers stress spikes and prepare strategies to handle them.",
                'increasing': "Work on maintaining calm from the start. Practice relaxation techniques."
            },
            'authenticity': {
                'no_eye_involvement': "Practice genuine smiles that reach your eyes. Think of something that truly makes you happy.",
                'forced': "Focus on natural expressions. Don't force smiles - let them come naturally.",
                'duration': "Practice maintaining natural smile duration (1-3 seconds). Avoid holding smiles too long."
            }
        }
        
        if metric in recommendations and issue in recommendations[metric]:
            return recommendations[metric][issue]
        return "Continue practicing and improving your interview skills."

