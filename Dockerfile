FROM python:3.12-slim

# Non-root UID 1000 required for Hugging Face Spaces Docker SDK
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BACKEND_URL=http://127.0.0.1:8000 \
    FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed \
    EMBEDDING_MODEL=BAAI/bge-base-en-v1.5 \
    EMBEDDING_DIMENSION=768

WORKDIR $HOME/app

COPY --chown=user requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade -r requirements.txt

COPY --chown=user backend ./backend
COPY --chown=user frontend ./frontend
COPY --chown=user docker/start_space.py ./docker/start_space.py

EXPOSE 7860

CMD ["python", "docker/start_space.py"]
