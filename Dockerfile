# The web demo as a container image.
#
#   cp results/deploy/model.joblib model/          # the model (not in git; see .gitignore)
#   docker build -t salary-intel .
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
COPY model/model.joblib model/model.joblib

USER app
ENV MODEL_PATH=/home/app/site/model/model.joblib \
    PORT=7860 \
    PYTHONUNBUFFERED=1
EXPOSE 7860

# Docker asks /health every 30 s; slim images have no curl, so use Python.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
