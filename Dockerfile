# ============================================
# SmartRetail Intelligence — Dockerfile
# ============================================
# This Dockerfile packages both FastAPI and Streamlit
# into a single container for deployment on Render.
#
# Build:  docker build -t smartretail .
# Run:    docker run -p 8000:8000 -p 8501:8501 smartretail
# ============================================

FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies needed by some Python packages
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project
COPY . .

# Expose ports: 8000 for FastAPI, 8501 for Streamlit
EXPOSE 8000 8501

# Create a startup script that runs both services
RUN echo '#!/bin/bash\n\
# Start FastAPI in the background\n\
uvicorn api.main:app --host 0.0.0.0 --port 8000 &\n\
# Start Streamlit in the foreground\n\
streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true\n\
' > /app/start.sh && chmod +x /app/start.sh

# Run both services
CMD ["/bin/bash", "/app/start.sh"]
