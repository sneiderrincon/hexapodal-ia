# Use a lightweight Python base image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install necessary system dependencies for compilation
#RUN apt-get update && apt-get install -y \
#    build-essential \
#    && rm -rf /var/lib/apt/lists/*

# Copy requirements file and install them
# We create requirements.txt on the fly to simplify this example, 
# but ideally it should be a separate file.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Expose Streamlit port
EXPOSE 8501

# Health check command
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Execute the application
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]