# The web demo as a container image.
#
#   cp results/deploy/model.joblib model/          # optional: use the local model
#   docker build -t salary-intel .                  # (if model/ is empty, the pinned upload
#                                                   #  below is downloaded and checksum-checked)
#   docker run -p 7860:7860 salary-intel           # then open http://localhost:7860

# Same Python as the bundle was built with (the preprocessors are pickled).
FROM python:3.14-slim

# LightGBM needs the OpenMP runtime on Linux.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Run as a normal user (uid 1000), not root: safer, and Hugging Face Spaces requires it.
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/site

# Libraries first: this layer is cached, so code-only changes rebuild in seconds.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Our package without its training extras (catboost, shap, ...), then the app and model.
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir --no-deps .
COPY app/ app/

# The model isn't in git. Local builds and CI put it in model/; Render builds from GitHub, so
# it's downloaded from the Hugging Face Hub, pinned to one upload and its SHA-256
# (scripts/publish_model.py prints both after publishing a rebuilt model).
ARG MODEL_URL=https://huggingface.co/hsdeveloper/dev-salary-estimator-model/resolve/2e94679ce713d79e021974bd7b88a4ba7be7064a/model.joblib
ARG MODEL_SHA256=5c71a94b6b4d319a40ea70d66b0c33202f7260cf4f1a37e12a0f9291dc669135
COPY scripts/fetch_model.py scripts/fetch_model.py
COPY model/ model/
RUN python scripts/fetch_model.py model/model.joblib "$MODEL_URL" "$MODEL_SHA256"

USER app
ENV MODEL_PATH=/home/app/site/model/model.joblib \
    PORT=7860 \
    PYTHONUNBUFFERED=1
EXPOSE 7860

# Docker asks /health every 30 s; slim images have no curl, so use Python.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
