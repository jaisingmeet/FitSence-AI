# FitSense AI website + CPU AI models (MediaPipe pose, YOLO, size ensemble, BodyM, VITON-HD) on a Hugging Face Space.
# The GPU virtual try-on runs separately on Modal (tryon_worker/modal_app.py); this server forwards to it.
FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face runs the container as user 1000
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    FITSENSE_PUBLIC=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    OMP_NUM_THREADS=2

WORKDIR /app
COPY --chown=user requirements-cloud.txt .
# CPU-only PyTorch (no 2 GB of CUDA libraries: this server has no GPU)
RUN pip install --no-cache-dir "torch<=2.14.0" "torchvision<=0.29.0" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-cloud.txt

COPY --chown=user . .
USER user
EXPOSE 7860

# one process (the models load once, ~2-3 GB RAM), several threads for many shoppers;
# a long timeout for the try-on proxy while the cloud GPU starts
CMD ["gunicorn", "wsgi:app", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "8", "--timeout", "900", "--graceful-timeout", "30"]
