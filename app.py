"""
FastAPI Application - JobLander Interview Feedback
Endpoints for both answers and video feedback models
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
import uvicorn
import os
from pathlib import Path

# TESTING MODE - Read from environment variable (defaults to False for production)
TESTING_MODE = os.getenv("TESTING_MODE", "false").lower() == "true"

# Global model holders (loaded at startup)
answers_model = None
answers_tokenizer = None
video_model_available = False
video_classifier = None
global_video_config = None

# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class AnswerRequest(BaseModel):
    question: str
    answer: str
    context: Optional[str] = None

class AnswerResponse(BaseModel):
    score: float
    feedback: str
    strengths: list[str]
    improvements: list[str]

class BatchAnswerItem(BaseModel):
    question: str
    answer: str

class BatchAnswerRequest(BaseModel):
    items: List[BatchAnswerItem]
    context: Optional[str] = None

class BatchAnswerResponse(BaseModel):
    results: List[Dict[str, Any]]
    total_graded: int

# ============================================================================
# LIFESPAN (STARTUP / SHUTDOWN)
# ============================================================================

async def _load_models():
    """Load models at startup (called from lifespan)."""
    global answers_model, answers_tokenizer, video_model_available, video_classifier, global_video_config

    print("=" * 60)
    print("LOADING MODELS...")
    print("=" * 60)

    if TESTING_MODE:
        print("\n[TESTING MODE] Skipping model loading - using mock responses")
        print("\n" + "=" * 60)
        print("READY TO SERVE REQUESTS (TESTING MODE)")
        print("=" * 60)
        return

    # Load answers model
    try:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path("answers_feedback_model").absolute()))

        from model_loader import load_model

        print("\n1. Loading Answers Model (this may take 30-60 seconds)...")
        answers_model, answers_tokenizer = load_model()  # Returns tuple (model, tokenizer)
        print("[OK] Answers model loaded successfully")
    except Exception as e:
        print(f"[WARNING] Could not load answers model: {e}")
        print("  Answers endpoints will not be available")

    # Load video model
    try:
        import sys
        import yaml
        from pathlib import Path

        print("\n2. Loading Video Model (this may take 20-30 seconds)...")

        # Add pipeline to path
        pipeline_path = Path("video_feedback_model/pipeline")
        sys.path.insert(0, str(pipeline_path))

        # Load config
        config_path = pipeline_path / "config" / "config.yaml"
        with open(config_path) as f:
            video_config = yaml.safe_load(f)

        # Update paths to absolute
        base_dir = pipeline_path.absolute()
        video_config['models']['poster']['checkpoint_path'] = str(base_dir / "models" / "best_model.pth")
        video_config['models']['poster']['ir50_path'] = str(base_dir / "models" / "ir50.pth")
        video_config['models']['poster']['mobilefacenet_path'] = str(base_dir / "models" / "mobilefacenet_model_best.pth.tar")
        video_config['models']['poster']['device'] = 'cpu'  # Use CPU for now

        # Load POSTER classifier
        from src.facial_analysis.poster_classifier import PosterClassifier
        video_classifier = PosterClassifier(video_config)
        global_video_config = video_config  # Store config for use in endpoint

        video_model_available = True
        print("[OK] Video model loaded successfully")

    except Exception as e:
        print(f"[WARNING] Could not load video model: {e}")
        print("  Video endpoints will not be available")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 60)
    print("READY TO SERVE REQUESTS")
    print("=" * 60)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context: load models on startup."""
    await _load_models()
    yield
    # Shutdown: nothing to tear down


app = FastAPI(
    title="JobLander Interview Feedback API",
    description="AI-powered interview feedback system",
    version="1.0.0",
    lifespan=lifespan,
)

# ============================================================================
# HEALTH CHECK
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint with API info"""
    return {
        "name": "JobLander Interview Feedback API",
        "version": "1.0.0",
        "status": "online",
        "endpoints": {
            "health": "/health",
            "answers": "/grade-answer",
            "video": "/analyze-video (pending model weights)"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "testing_mode": TESTING_MODE,
        "answers_model_loaded": answers_model is not None or TESTING_MODE,
        "video_model_available": video_model_available or TESTING_MODE
    }

# ============================================================================
# ANSWERS GRADING ENDPOINT
# ============================================================================

@app.post("/grade-answer", response_model=AnswerResponse)
async def grade_answer(request: AnswerRequest):
    """
    Grade an interview answer
    
    - **question**: The interview question
    - **answer**: The candidate's answer
    - **context**: Optional job context or requirements
    """
    # Mock mode
    if TESTING_MODE:
        return AnswerResponse(
            score=4.5,
            feedback="[MOCK] This is a well-structured answer that demonstrates good understanding of the topic. The candidate shows practical knowledge and provides specific examples.",
            strengths=["Clear explanation", "Practical examples", "Good technical depth"],
            improvements=["Could elaborate more on edge cases", "Missing some advanced concepts"]
        )
    
    if answers_model is None:
        raise HTTPException(
            status_code=503,
            detail="Answers model not available. Please check server logs."
        )
    
    try:
        print(f"\nGrading request received...")
        print(f"   Question: {request.question[:50]}...")
        print(f"   Answer length: {len(request.answer)} chars")
        
        from grading import grade_answer as grade
        
        print(f"   Calling grading function (this may take 30-60 seconds on CPU)...")
        result = grade(
            question=request.question,
            student_answer=request.answer,
            rubric=request.context if request.context != "string" else None
        )
        
        print(f"[OK] Grading complete!")
        return AnswerResponse(**result)
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error grading answer: {str(e)}"
        )

@app.post("/grade-answers-batch", response_model=BatchAnswerResponse)
async def grade_answers_batch(request: BatchAnswerRequest):
    """
    Grade multiple interview answers in batch
    
    - **items**: List of questions and answers to grade
    - **context**: Optional job context or requirements (applied to all)
    """
    # Mock mode
    if TESTING_MODE:
        mock_results = []
        for i, item in enumerate(request.items):
            mock_results.append({
                "question": item.question,
                "answer": item.answer,
                "score": 4.0 + (i % 2) * 0.5,  # Alternate between 4.0 and 4.5
                "feedback": f"[MOCK] Answer {i+1}: This is a good response that shows understanding. The explanation is clear and includes relevant details."
            })
        return BatchAnswerResponse(
            results=mock_results,
            total_graded=len(mock_results)
        )
    
    if answers_model is None:
        raise HTTPException(
            status_code=503,
            detail="Answers model not available. Please check server logs."
        )
    
    try:
        print(f"\nBatch grading request received...")
        print(f"   Number of items: {len(request.items)}")
        
        from grading import grade_batch
        
        # Convert items to the format expected by grade_batch
        questions_and_answers = [
            {
                "question": item.question,
                "answer": item.answer
            }
            for item in request.items
        ]
        
        print(f"   Calling batch grading function (this may take several minutes on CPU)...")
        results = grade_batch(
            questions_and_answers=questions_and_answers,
            rubric=request.context if request.context and request.context != "string" else None
        )
        
        print(f"[OK] Batch grading complete! Graded {len(results)} answers.")
        
        return BatchAnswerResponse(
            results=results,
            total_graded=len(results)
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error grading answers in batch: {str(e)}"
        )

# ============================================================================
# VIDEO ANALYSIS ENDPOINT (PLACEHOLDER)
# ============================================================================

@app.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...)):
    """
    Analyze interview video for confidence, engagement, stress, and authenticity
    
    Upload a video file (mp4, avi, mov, etc.) of an interview
    """
    # Mock mode
    if TESTING_MODE:
        return {
            "status": "success",
            "video_path": file.filename,
            "metrics": {
                "confidence": 46.42,
                "engagement": 60.09,
                "stress": 14.20,
                "authenticity": 45.50
            },
            "feedback": {
                "summary": "[MOCK] Overall good performance with areas for improvement in confidence and authenticity.",
                "strengths": [
                    {
                        "metric": "engagement",
                        "score": 60.09,
                        "threshold": 50,
                        "category": "strength",
                        "message": "You showed excellent engagement and attentiveness during the interview."
                    },
                    {
                        "metric": "stress",
                        "score": 14.20,
                        "threshold": 40,
                        "category": "strength",
                        "message": "Your stress levels were well-managed, showing good composure."
                    }
                ],
                "improvements": [
                    {
                        "metric": "confidence",
                        "score": 46.42,
                        "threshold": 60,
                        "category": "improvement",
                        "message": "Focus on projecting confidence through both verbal and non-verbal cues."
                    },
                    {
                        "metric": "authenticity",
                        "score": 45.50,
                        "threshold": 65,
                        "category": "improvement",
                        "message": "Work on more natural, authentic expressions during the interview."
                    }
                ],
                "recommendations": [
                    {
                        "category": "confidence",
                        "message": "Practice maintaining eye contact and speaking with conviction.",
                        "priority": "high"
                    },
                    {
                        "category": "authenticity",
                        "message": "Be more genuine in your responses and facial expressions.",
                        "priority": "medium"
                    }
                ]
            },
            "report_path": "mock_report.html"
        }
    
    if not video_model_available or video_classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Video model not available. Please check server logs."
        )
    
    try:
        import tempfile
        import shutil
        from pathlib import Path
        import sys
        
        # Add pipeline to path
        sys.path.insert(0, str(Path("video_feedback_model/pipeline")))
        from src.main import analyze_interview_video
        
        print(f"\nVideo analysis request received...")
        print(f"   Filename: {file.filename}")
        print(f"   Content type: {file.content_type}")
        
        # Save uploaded file to temp location
        temp_dir = Path("video_feedback_model/temp")
        temp_dir.mkdir(exist_ok=True)
        
        temp_file = temp_dir / file.filename
        with temp_file.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        print(f"   File saved, starting analysis...")
        
        # Run analysis with our pre-loaded config
        results = analyze_interview_video(
            str(temp_file),
            config=global_video_config,  # Pass the config with absolute paths
            output_dir="video_feedback_model/output/reports"
        )
        
        # Clean up temp file
        temp_file.unlink()
        
        print(f"[OK] Analysis complete!")
        
        # Return simplified results
        return {
            "status": "success",
            "video_path": file.filename,
            "metrics": {
                "confidence": results['tier2_metrics']['confidence']['overall_score'],
                "engagement": results['tier2_metrics']['engagement']['overall_score'],
                "stress": results['tier2_metrics']['stress']['overall_score'],
                "authenticity": results['tier2_metrics']['authenticity']['overall_score']
            },
            "feedback": {
                "summary": results['feedback'].get('summary', ''),
                "strengths": results['feedback'].get('strengths', []),
                "improvements": results['feedback'].get('areas_for_improvement', []),
                "recommendations": results['feedback'].get('recommendations', [])
            },
            "report_path": results['report_path']
        }
        
    except Exception as e:
        # Clean up temp file if it exists
        try:
            if temp_file.exists():
                temp_file.unlink()
        except:
            pass
        
        raise HTTPException(
            status_code=500,
            detail=f"Error analyzing video: {str(e)}"
        )

# ============================================================================
# RUN SERVER
# ============================================================================

if __name__ == "__main__":
    print("\nStarting JobLander Interview Feedback API...")
    if TESTING_MODE:
        print("*** TESTING MODE ENABLED - Using mock responses ***")
        print("Set TESTING_MODE=False to use real models")
    print("Docs available at: http://localhost:8001/docs")
    print("\n")
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8001,
        reload=False  # Auto-reload on code changes during development
    )

