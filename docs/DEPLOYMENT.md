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
   git commit -m "Update Cognivault AI"
   git push origin main
   ```
3. **GitHub Actions CI:** Every push to `main` automatically triggers [.github/workflows/ci.yml](../.github/workflows/ci.yml) to check syntax and run all unit/integration tests.

---

## 2. Option 1 (Recommended — 16 GB RAM, Zero OOM, Single Container): Hugging Face Spaces + Neon Postgres

Running both FastAPI (`127.0.0.1:8000`) and Streamlit (`0.0.0.0:7860`) inside one **Hugging Face Space** gives you **2 vCPUs + 16 GB RAM** free, fast `localhost` communication, and full **`BAAI/bge-base-en-v1.5` (768-dim)** embeddings.

### Step A: Create Free `pgvector` Database on Neon
1. Sign up at [neon.tech](https://neon.tech) and create a free PostgreSQL 16 project (1 GB storage, `pgvector` pre-installed, never expires).
2. Copy your **Connection String** (`postgresql://...?sslmode=require`).

### Step B: Create Hugging Face Docker Space
1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Set:
   * **Space name:** `cognivault`
   * **Select the Space SDK:** **Docker** (Blank)
   * **Space hardware:** **CPU basic · 2 vCPU · 16 GB** (Free)
3. Open your new Space's **Settings → Variables and secrets** and add two **Secrets**:
   * `DATABASE_URL` = `<YOUR_NEON_CONNECTION_STRING>`
   * `LLM_API_KEY` = `<YOUR_GEMINI_API_KEY>`
   *(Optional Variable: `LLM_MODEL` = `gemini-2.5-flash`)*

### Step C: Push Code to Your Hugging Face Space
In PowerShell inside this repository (replace `<HF_USERNAME>` with your Hugging Face username and use a Hugging Face **Write** access token as the password if prompted):
```powershell
git remote add hf https://huggingface.co/spaces/<HF_USERNAME>/cognivault
git push hf main
```
Hugging Face automatically reads the YAML header in [README.md](../README.md) (`sdk: docker`, `app_port: 7860`), builds the root [Dockerfile](../Dockerfile), starts FastAPI + Streamlit via [start_space.py](../docker/start_space.py), and serves Cognivault at `https://<HF_USERNAME>-cognivault.hf.space`!

---

## 3. Option 2 (Split Free Stack): Neon + Cloud Run / Koyeb + Streamlit Community Cloud

If you prefer hosting the UI on **Streamlit Community Cloud**:
1. **Database:** Create a free PostgreSQL 16 DB on [neon.tech](https://neon.tech).
2. **Backend:** Deploy `docker/backend.Dockerfile` to **Google Cloud Run** (`--memory 2Gi`, `EMBEDDING_MODEL=BAAI/bge-base-en-v1.5`) or **Koyeb Free** (`512 MB` RAM, `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, `EMBEDDING_DIMENSION=384`) with `DATABASE_URL` and `LLM_API_KEY`.
3. **Frontend:** Go to [share.streamlit.io](https://share.streamlit.io) → Repository `vidyanshu01/cognivault`, Branch `main`, Main file path `frontend/app.py` (automatically uses `frontend/requirements.txt`), and set Secret:
   ```toml
   BACKEND_URL = "https://your-backend-url-here"
   ```
4. **Prevent Free-Tier Cold Starts (Optional):** Set up a free monitor on [uptimerobot.com](https://uptimerobot.com) or [cron-job.org](https://cron-job.org) to send an HTTP `GET` request to `https://cognivault-backend-d0sc.onrender.com/health` every 10–14 minutes.

---

## 4. Alternative: Render Blueprint (`render.yaml`) or Cloud VM

* **Render Blueprint:** Uses [render.yaml](../render.yaml) (configured for 512 MB free tier with `BAAI/bge-small-en-v1.5`; free Render Postgres expires after 30 days).
* **Cloud VM (Oracle Always Free 24 GB / AWS EC2 / DigitalOcean):** Clone the repo, configure `.env`, and run `docker compose up -d --build`.
