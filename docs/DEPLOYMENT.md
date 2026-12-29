# Cloud & GitHub Deployment Guide

This guide covers pushing **Cognivault – Enterprise Knowledge Assistant** to GitHub (`https://github.com/vidyanshu01/cognivault`) and deploying it to the cloud.

---

## 1. Push to GitHub

1. Verify `.env` is **not** tracked (it is excluded by `.gitignore` so your `LLM_API_KEY` stays private):
   ```powershell
   git status
   ```
2. Stage, commit, and push to `origin/main`:
   ```powershell
   git add .
   git commit -m "Complete Cognivault AI phases 1-6, UI polish, docs, and cloud deployment"
   git push origin main
   ```
3. **GitHub Actions CI:** Every push to `main` automatically triggers [.github/workflows/ci.yml](../.github/workflows/ci.yml) to check syntax and run all unit/integration tests.

---

## 2. Cloud Deployment Option A: Render Blueprint (`render.yaml`)

The repository includes [render.yaml](../render.yaml), which provisions:
- `cognivault-db`: Managed PostgreSQL 16 (supports `pgvector`; `init_db()` enables `CREATE EXTENSION IF NOT EXISTS vector` automatically on startup)
- `cognivault-backend`: FastAPI Docker web service (`docker/backend.Dockerfile`)
- `cognivault-frontend`: Streamlit Docker web service (`docker/frontend.Dockerfile`) connected internally to `cognivault-backend`

### Steps on Render
1. Sign in at [dashboard.render.com](https://dashboard.render.com) and connect your GitHub account.
2. Click **New + → Blueprint** and select `vidyanshu01/cognivault` (`main` branch).
3. When prompted for `LLM_API_KEY`, paste your Gemini API key.
4. Click **Apply** to deploy all three services.
5. Note on Render Free Tier:
   - Free web services spin down after 15 minutes of inactivity and have 512 MB RAM; for `BAAI/bge-base-en-v1.5` ONNX embeddings in production, a Starter (1–2 GB RAM) instance or switching `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` (`EMBEDDING_DIMENSION=384`) is recommended if RAM is tight.

---

## 3. Cloud Deployment Option B: Cloud VM (AWS EC2 / DigitalOcean / Azure / GCP)

For full control with persistent volumes (`pgdata` and `hf_cache`):
1. Provision an Ubuntu 24.04 VM (2+ GB RAM) with Docker Engine & Docker Compose installed.
2. Clone your repo and create `.env`:
   ```bash
   git clone https://github.com/vidyanshu01/cognivault.git
   cd cognivault
   cp .env.example .env
   nano .env  # Set LLM_API_KEY, strong POSTGRES_PASSWORD, and ports
   ```
3. Start the stack in detached mode:
   ```bash
   docker compose up -d --build
   ```
4. Place **Caddy** or **Nginx** in front of port `8501` (Streamlit) and `8001` (FastAPI) with HTTPS/TLS enabled, and restrict CORS `allow_origins` in `backend/main.py` to your domain.
