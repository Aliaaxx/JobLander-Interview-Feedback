FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies required for OpenCV and other libraries
RUN apt-get update && apt-get install -y \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1 \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY app.py .
COPY answers_feedback_model/ ./answers_feedback_model/
COPY video_feedback_model/ ./video_feedback_model/

# Set Python path to include subdirectories
ENV PYTHONPATH=/app:/app/answers_feedback_model:/app/video_feedback_model/pipeline/src

# Environment variables (can be overridden at runtime)
ENV TESTING_MODE=false
ENV DEVICE=cpu
ENV USE_4BIT=false

# Expose the port the app runs on
EXPOSE 8001

# Health check (using curl instead of requests module)
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl -f http://localhost:8001/health || exit 1

# Command to run the application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
