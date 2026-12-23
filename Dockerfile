# Footall Analytics in a container (Linux, NVIDIA GPU).
#
#   docker compose build
#   docker compose up                      # web app on http://localhost:8501
#   docker compose run --rm app python analyze.py data/match.mp4
#
# Needs the NVIDIA driver on the host and GPU support in Docker (Docker
# Desktop with WSL 2 on Windows, or the NVIDIA Container Toolkit on Linux).
# Footage, model weights, PnLCalib and outputs are NOT in the image: they
# are mounted from the host (see docker-compose.yml).

FROM python:3.12-slim-bookworm

# ffmpeg: decoding helpers and the NVENC encoder (h264_nvenc, needs the
# driver's "video" capability below). libgl1/libglib2.0-0: OpenCV. git:
# tools/get_pnlcalib.py clones PnLCalib.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 git \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    PIP_RESUME_RETRIES=50 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    YOLO_CONFIG_DIR=/tmp/ultralytics

WORKDIR /app

# Same pinned versions as the Windows install. PyTorch (CUDA 12.1 wheels,
# which bring their own CUDA libraries: only the host driver is needed) is
# its own layer, so changing another package does not download it again.
# The pip cache mount stays out of the image. A recent pip resumes large
# downloads that break off on a slow connection (PIP_RESUME_RETRIES).
RUN --mount=type=cache,target=/root/.cache/pip pip install --upgrade "pip>=25.1"
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 \
        --index-url https://download.pytorch.org/whl/cu121
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

COPY . .

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["python", "-m", "streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
