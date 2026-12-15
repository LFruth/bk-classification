# CUDA-enabled training image for the BK classifier.
# Data and trained models are NOT baked in - mount them as volumes.
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app

# Install Python dependencies; torch ships with the base image
COPY requirements.txt .
RUN grep -v -i '^torch' requirements.txt > /tmp/req.txt \
    && pip install --no-cache-dir -r /tmp/req.txt

COPY scripts/ ./scripts/
COPY decision-model/ ./decision-model/

CMD ["python", "scripts/train_bk_classifier.py", "--help"]
