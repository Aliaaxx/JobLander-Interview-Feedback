"""
Report generation module for creating visual reports with Tier 2 metrics
"""
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class ReportGenerator:
    """Generate visual reports from analysis results"""
    
    def __init__(self, output_dir: str = "output/reports"):
        """
        Initialize report generator
        
        Args:
            output_dir: Directory to save reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_report(
        self,
        feedback: Dict,
        tier1_results: List[Dict],
        confidence_metrics: Dict,
        engagement_metrics: Dict,
        stress_metrics: Dict,
        authenticity_metrics: Dict,
        timestamps: List[float],
        video_path: str,
        output_filename: Optional[str] = None
    ) -> str:
        """
        Generate complete visual report
        
        Args:
            feedback: Feedback dictionary
            tier1_results: Tier 1 emotion predictions
            confidence_metrics: Confidence metrics
            engagement_metrics: Engagement metrics
            stress_metrics: Stress metrics
            authenticity_metrics: Authenticity metrics
            timestamps: Video timestamps
            video_path: Path to analyzed video
            output_filename: Output filename (optional)
            
        Returns:
            Path to generated report
        """
        if output_filename is None:
            video_name = Path(video_path).stem
            output_filename = f"report_{video_name}.html"
        
        output_path = self.output_dir / output_filename
        
        # Generate visualizations first
        self._generate_visualizations(
            tier1_results,
            confidence_metrics,
            engagement_metrics,
            stress_metrics,
            authenticity_metrics,
            timestamps,
            output_path.stem
        )
        
        # Create HTML report
        html_content = self._create_html_report(
            feedback,
            confidence_metrics,
            engagement_metrics,
            stress_metrics,
            authenticity_metrics,
            timestamps,
            video_path,
            output_path.stem
        )
        
        # Save report
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return str(output_path)
    
    def _create_html_report(
        self,
        feedback: Dict,
        confidence_metrics: Dict,
        engagement_metrics: Dict,
        stress_metrics: Dict,
        authenticity_metrics: Dict,
        timestamps: List[float],
        video_path: str,
        report_name: str
    ) -> str:
        """Create HTML report content"""
        score_summary = feedback.get('score_summary', {})
        
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Interview Analysis Report</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
            border-left: 4px solid #4CAF50;
            padding-left: 10px;
        }}
        .score-card {{
            display: inline-block;
            margin: 10px;
            padding: 15px 25px;
            background-color: #f9f9f9;
            border-radius: 5px;
            border-left: 4px solid #4CAF50;
            min-width: 150px;
        }}
        .score-label {{
            font-weight: bold;
            color: #666;
            font-size: 14px;
        }}
        .score-value {{
            font-size: 28px;
            color: #333;
            font-weight: bold;
        }}
        .strength-item, .improvement-item {{
            margin: 10px 0;
            padding: 15px;
            border-radius: 5px;
        }}
        .strength-item {{
            background-color: #e8f5e9;
            border-left: 4px solid #4CAF50;
        }}
        .improvement-item {{
            background-color: #fff3e0;
            border-left: 4px solid #ff9800;
        }}
        .recommendation-item {{
            margin: 10px 0;
            padding: 15px;
            background-color: #e3f2fd;
            border-left: 4px solid #2196F3;
            border-radius: 5px;
        }}
        .summary {{
            background-color: #f5f5f5;
            padding: 20px;
            border-radius: 5px;
            margin: 20px 0;
            font-size: 16px;
            line-height: 1.6;
        }}
        .chart-container {{
            margin: 20px 0;
            text-align: center;
        }}
        .chart-container img {{
            max-width: 100%;
            height: auto;
            border: 1px solid #ddd;
            border-radius: 5px;
            margin: 10px 0;
        }}
        .metric-detail {{
            background-color: #fafafa;
            padding: 15px;
            margin: 10px 0;
            border-radius: 5px;
            border: 1px solid #e0e0e0;
        }}
        .trend-badge {{
            display: inline-block;
            padding: 5px 10px;
            border-radius: 3px;
            font-size: 12px;
            font-weight: bold;
            margin-left: 10px;
        }}
        .trend-improving {{
            background-color: #4CAF50;
            color: white;
        }}
        .trend-declining {{
            background-color: #f44336;
            color: white;
        }}
        .trend-stable {{
            background-color: #9E9E9E;
            color: white;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Interview Analysis Report</h1>
        <p><strong>Video:</strong> {Path(video_path).name}</p>
        
        <h2>Executive Summary</h2>
        <div class="summary">
            <p>{feedback.get('summary', 'No summary available')}</p>
        </div>
        
        <h2>Overall Scores</h2>
        <div>
"""
        
        # Add score cards
        for metric, score in score_summary.items():
            html += f"""
            <div class="score-card">
                <div class="score-label">{metric.capitalize()}</div>
                <div class="score-value">{score:.1f}/100</div>
            </div>
"""
        
        html += """
        </div>
        
        <h2>Tier 2 Metrics Details</h2>
"""
        
        # Confidence details
        conf_score = confidence_metrics.get('overall_score', 0.0)
        conf_trend = confidence_metrics.get('trend', 'stable')
        trend_class = f"trend-{conf_trend}"
        html += f"""
        <div class="metric-detail">
            <h3>Confidence Score: {conf_score:.1f}/100 <span class="trend-badge {trend_class}">{conf_trend.upper()}</span></h3>
            <p>Measures confidence based on positive emotions (Happiness, Surprise, Neutral) vs negative emotions (Fear, Anger, Sadness, Disgust).</p>
        </div>
"""
        
        # Engagement details
        eng_score = engagement_metrics.get('overall_score', 0.0)
        eng_variety = engagement_metrics.get('variety_score', 0.0)
        eng_switches = engagement_metrics.get('num_transitions', 0)
        eng_trend = engagement_metrics.get('trend', 'stable')
        trend_class = f"trend-{eng_trend}"
        html += f"""
        <div class="metric-detail">
            <h3>Engagement Level: {eng_score:.1f}/100 <span class="trend-badge {trend_class}">{eng_trend.upper()}</span></h3>
            <p>Measures expression variety ({eng_variety:.2f}) and dynamism ({eng_switches} transitions). Higher engagement indicates more active participation.</p>
        </div>
"""
        
        # Stress details
        stress_score = stress_metrics.get('overall_score', 0.0)
        stress_peaks = stress_metrics.get('stress_peaks', [])
        stress_trend = stress_metrics.get('trend', 'stable')
        trend_class = f"trend-{stress_trend}"
        html += f"""
        <div class="metric-detail">
            <h3>Stress Indicators: {stress_score:.1f}/100 <span class="trend-badge {trend_class}">{stress_trend.upper()}</span></h3>
            <p>Measures stress from negative emotions (Fear, Anger, Disgust). Detected {len(stress_peaks)} stress peaks.</p>
        </div>
"""
        
        # Authenticity details
        auth_score = authenticity_metrics.get('overall_score', 0.0)
        eye_involvement = authenticity_metrics.get('eye_involvement', 0.0)
        duration_score = authenticity_metrics.get('duration_score', 0.0)
        num_smiles = authenticity_metrics.get('num_smiles', 0)
        html += f"""
        <div class="metric-detail">
            <h3>Authenticity Score: {auth_score:.1f}/100</h3>
            <p>Measures genuine expressions through eye involvement ({eye_involvement:.2f}) and natural smile duration ({duration_score:.2f}). Detected {num_smiles} smile segments.</p>
        </div>
"""
        
        html += """
        
        <h2>Strengths</h2>
        <div>
"""
        
        # Add strengths
        strengths = feedback.get('strengths', [])
        if strengths:
            for strength in strengths:
                metric_name = strength.get('metric', 'unknown').capitalize()
                score = strength.get('score', 0.0)
                message = strength.get('message', '')
                html += f"""
            <div class="strength-item">
                <strong>{metric_name}</strong> ({score:.1f}/100)
                <p>{message}</p>
"""
                if strength.get('trend_message'):
                    html += f"                <p><em>{strength['trend_message']}</em></p>"
                html += """
            </div>
"""
        else:
            html += "<p>No specific strengths identified.</p>"
        
        html += """
        </div>
        
        <h2>Areas for Improvement</h2>
        <div>
"""
        
        # Add improvements
        improvements = feedback.get('areas_for_improvement', [])
        if improvements:
            for improvement in improvements:
                metric_name = improvement.get('metric', 'unknown').capitalize()
                score = improvement.get('score', 0.0)
                message = improvement.get('message', '')
                html += f"""
            <div class="improvement-item">
                <strong>{metric_name}</strong> ({score:.1f}/100)
                <p>{message}</p>
"""
                if improvement.get('trend_message'):
                    html += f"                <p><em>{improvement['trend_message']}</em></p>"
                html += """
            </div>
"""
        else:
            html += "<p>No major areas for improvement identified.</p>"
        
        html += """
        </div>
        
        <h2>Recommendations</h2>
        <div>
"""
        
        # Add recommendations
        recommendations = feedback.get('recommendations', [])
        if recommendations:
            for rec in recommendations:
                category = rec.get('category', 'general').replace('_', ' ').title()
                message = rec.get('message', '')
                priority = rec.get('priority', 'medium')
                html += f"""
            <div class="recommendation-item">
                <strong>{category}</strong> <span class="trend-badge">Priority: {priority.upper()}</span>
                <p>{message}</p>
            </div>
"""
        else:
            html += "<p>No specific recommendations at this time.</p>"
        
        html += """
        </div>
        
        <div class="chart-container">
            <h2>Visualizations</h2>
            <h3>Tier 1: Emotion Timeline</h3>
            <img src="{report_name}_emotions.png" alt="Emotion Timeline">
            
            <h3>Tier 2: Confidence Score</h3>
            <img src="{report_name}_confidence.png" alt="Confidence Timeline">
            
            <h3>Tier 2: Engagement Level</h3>
            <img src="{report_name}_engagement.png" alt="Engagement Timeline">
            
            <h3>Tier 2: Stress Indicators</h3>
            <img src="{report_name}_stress.png" alt="Stress Timeline">
            
            <h3>Tier 2: Authenticity Score</h3>
            <img src="{report_name}_authenticity.png" alt="Authenticity Breakdown">
            
            <h3>Metric Comparison</h3>
            <img src="{report_name}_comparison.png" alt="Metric Comparison">
        </div>
    </div>
</body>
</html>
""".format(report_name=report_name)
        
        return html
    
    def _generate_visualizations(
        self,
        tier1_results: List[Dict],
        confidence_metrics: Dict,
        engagement_metrics: Dict,
        stress_metrics: Dict,
        authenticity_metrics: Dict,
        timestamps: List[float],
        report_name: str
    ):
        """Generate visualization charts"""
        # Emotion timeline
        self._plot_emotion_timeline(tier1_results, timestamps, report_name)
        
        # Confidence timeline
        self._plot_confidence_timeline(confidence_metrics, timestamps, report_name)
        
        # Engagement (static - no timeline, but show breakdown)
        self._plot_engagement_breakdown(engagement_metrics, report_name)
        
        # Stress timeline
        self._plot_stress_timeline(stress_metrics, timestamps, report_name)
        
        # Authenticity breakdown
        self._plot_authenticity_breakdown(authenticity_metrics, report_name)
        
        # Metric comparison
        self._plot_metric_comparison(
            confidence_metrics, engagement_metrics, stress_metrics, authenticity_metrics, report_name
        )
    
    def _plot_emotion_timeline(self, tier1_results: List[Dict], timestamps: List[float], report_name: str):
        """Plot Tier 1 emotion timeline"""
        if not tier1_results or not timestamps:
            return
        
        emotions = [result.get('emotion', 'Neutral') for result in tier1_results]
        emotion_labels = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
        colors = {
            'Surprise': '#FFC107', 'Fear': '#9C27B0', 'Disgust': '#795548',
            'Happiness': '#4CAF50', 'Sadness': '#2196F3', 'Anger': '#F44336',
            'Neutral': '#9E9E9E'
        }
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Create emotion counts over time
        emotion_counts = {emotion: [] for emotion in emotion_labels}
        for emotion in emotions:
            for label in emotion_labels:
                emotion_counts[label].append(1 if emotion == label else 0)
        
        # Stack plot
        ax.stackplot(
            timestamps[:len(emotions)],
            *[emotion_counts[label] for label in emotion_labels],
            labels=emotion_labels,
            colors=[colors[label] for label in emotion_labels],
            alpha=0.7
        )
        
        ax.set_xlabel('Time (seconds)', fontsize=12)
        ax.set_ylabel('Emotion Presence', fontsize=12)
        ax.set_title('Tier 1: Emotion Timeline', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', ncol=2)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f"{report_name}_emotions.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_confidence_timeline(self, confidence_metrics: Dict, timestamps: List[float], report_name: str):
        """Plot confidence score timeline"""
        timeline = confidence_metrics.get('timeline', [])
        if not timeline or not timestamps:
            return
        
        # Handle NaN values in timeline
        timeline = [0.0 if np.isnan(x) else x for x in timeline]
        overall_score = confidence_metrics.get('overall_score', 0.0)
        overall_score = 0.0 if np.isnan(overall_score) else overall_score
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(timestamps[:len(timeline)], timeline, color='#4CAF50', linewidth=2, label='Confidence')
        ax.axhline(y=overall_score, color='r', linestyle='--', 
                   label=f"Average: {overall_score:.1f}")
        ax.fill_between(timestamps[:len(timeline)], timeline, alpha=0.3, color='#4CAF50')
        
        ax.set_xlabel('Time (seconds)', fontsize=12)
        ax.set_ylabel('Confidence Score', fontsize=12)
        ax.set_title('Tier 2: Confidence Score Timeline', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 100)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f"{report_name}_confidence.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_engagement_breakdown(self, engagement_metrics: Dict, report_name: str):
        """Plot engagement breakdown"""
        variety_score = engagement_metrics.get('variety_score', 0.0)
        switch_score = engagement_metrics.get('switch_score', 0.0)
        overall = engagement_metrics.get('overall_score', 0.0)
        
        # Handle NaN values
        variety_score = 0.0 if np.isnan(variety_score) else variety_score
        switch_score = 0.0 if np.isnan(switch_score) else switch_score
        overall = 0.0 if np.isnan(overall) else overall
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Breakdown pie chart
        labels = ['Variety (70%)', 'Switches (30%)']
        sizes = [variety_score * 0.7, switch_score * 0.3]
        # Ensure no NaN or negative values
        sizes = [max(0.0, s) if not np.isnan(s) else 0.0 for s in sizes]
        # If all sizes are zero, set a small value to avoid pie chart error
        if sum(sizes) == 0:
            sizes = [0.5, 0.5]
        colors_pie = ['#4CAF50', '#2196F3']
        ax1.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors_pie, startangle=90)
        ax1.set_title('Engagement Components', fontsize=12, fontweight='bold')
        
        # Overall score bar
        ax2.barh(['Engagement'], [overall], color='#4CAF50', alpha=0.7)
        ax2.set_xlim(0, 100)
        ax2.set_xlabel('Score', fontsize=12)
        ax2.set_title(f'Overall Engagement: {overall:.1f}/100', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f"{report_name}_engagement.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_stress_timeline(self, stress_metrics: Dict, timestamps: List[float], report_name: str):
        """Plot stress timeline with peaks"""
        timeline = stress_metrics.get('timeline', [])
        peaks = stress_metrics.get('stress_peaks', [])
        if not timeline or not timestamps:
            return
        
        # Handle NaN values in timeline
        timeline = [0.0 if np.isnan(x) else x for x in timeline]
        overall_score = stress_metrics.get('overall_score', 0.0)
        overall_score = 0.0 if np.isnan(overall_score) else overall_score
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(timestamps[:len(timeline)], timeline, color='#F44336', linewidth=2, label='Stress Level')
        ax.axhline(y=overall_score, color='b', linestyle='--',
                   label=f"Average: {overall_score:.1f}")
        ax.fill_between(timestamps[:len(timeline)], timeline, alpha=0.3, color='#F44336')
        
        # Mark stress peaks
        if peaks:
            peak_times = [timestamps[p['frame_idx']] if p['frame_idx'] < len(timestamps) else 0 for p in peaks]
            peak_values = [p['stress_level'] for p in peaks]
            ax.scatter(peak_times, peak_values, color='red', s=100, marker='^', 
                      label=f'Stress Peaks ({len(peaks)})', zorder=5)
        
        ax.set_xlabel('Time (seconds)', fontsize=12)
        ax.set_ylabel('Stress Score', fontsize=12)
        ax.set_title('Tier 2: Stress Indicators Timeline', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 100)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f"{report_name}_stress.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_authenticity_breakdown(self, authenticity_metrics: Dict, report_name: str):
        """Plot authenticity breakdown"""
        eye_involvement = authenticity_metrics.get('eye_involvement', 0.0)
        duration_score = authenticity_metrics.get('duration_score', 0.0)
        overall = authenticity_metrics.get('overall_score', 0.0)
        
        # Handle NaN values
        eye_involvement = 0.0 if np.isnan(eye_involvement) else eye_involvement
        duration_score = 0.0 if np.isnan(duration_score) else duration_score
        overall = 0.0 if np.isnan(overall) else overall
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Components
        labels = ['Eye Involvement (70%)', 'Duration (30%)']
        sizes = [eye_involvement * 0.7, duration_score * 0.3]
        # Ensure no NaN or negative values
        sizes = [max(0.0, s) if not np.isnan(s) else 0.0 for s in sizes]
        # If all sizes are zero, set a small value to avoid pie chart error
        if sum(sizes) == 0:
            sizes = [0.5, 0.5]
        colors_pie = ['#9C27B0', '#FF9800']
        ax1.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors_pie, startangle=90)
        ax1.set_title('Authenticity Components', fontsize=12, fontweight='bold')
        
        # Overall score
        ax2.barh(['Authenticity'], [overall], color='#9C27B0', alpha=0.7)
        ax2.set_xlim(0, 100)
        ax2.set_xlabel('Score', fontsize=12)
        ax2.set_title(f'Overall Authenticity: {overall:.1f}/100', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f"{report_name}_authenticity.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_metric_comparison(
        self,
        confidence_metrics: Dict,
        engagement_metrics: Dict,
        stress_metrics: Dict,
        authenticity_metrics: Dict,
        report_name: str
    ):
        """Plot comparison of all Tier 2 metrics"""
        metrics = ['Confidence', 'Engagement', 'Authenticity']
        scores = [
            confidence_metrics.get('overall_score', 0.0),
            engagement_metrics.get('overall_score', 0.0),
            authenticity_metrics.get('overall_score', 0.0)
        ]
        # Handle NaN values
        scores = [0.0 if np.isnan(s) else s for s in scores]
        
        # Stress is inverted (lower is better)
        stress_score = stress_metrics.get('overall_score', 0.0)
        stress_score = 0.0 if np.isnan(stress_score) else stress_score
        stress_score = 100 - stress_score
        metrics.append('Stress Management')
        scores.append(stress_score)
        
        colors = ['#4CAF50', '#2196F3', '#9C27B0', '#FF9800']
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(metrics, scores, color=colors, alpha=0.7)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}',
                   ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Tier 2 Metrics Comparison', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f"{report_name}_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()

