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

## 2. Option 2 (Recommended Fast Free Stack): Neon + Cloud Run / Koyeb + Streamlit Community Cloud

Splitting the database, backend, and frontend across purpose-built free tiers avoids Render's 30-day Postgres expiration and gives much faster UI loading:

### Step A: Database — Neon PostgreSQL (`pgvector`, Free 1 GB, Never Expires)
1. Create a free project at [neon.tech](https://neon.tech) (PostgreSQL 16).
2. Copy your **Connection String** (`postgresql://...?sslmode=require`).
   * Cognivault automatically normalizes `postgresql://` → `postgresql+psycopg://` and enables `CREATE EXTENSION IF NOT EXISTS vector` on startup.

### Step B: Backend — FastAPI (`docker/backend.Dockerfile`)
Deploy the backend container on **Google Cloud Run** (2M requests/mo free, up to 2–4 GiB RAM) or **Koyeb** (free tier, 1–5s wake):

* **Google Cloud Run (Best RAM & Speed — supports `BAAI/bge-base-en-v1.5` 768-dim):**
  1. Install [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) and run:
     ```powershell
     gcloud auth login
     gcloud run deploy cognivault-backend `
       --source . `
       --region us-central1 `
       --allow-unauthenticated `
       --memory 2Gi `
       --set-env-vars "APP_ENV=production,LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/,LLM_MODEL=gemini-2.5-flash,EMBEDDING_MODEL=BAAI/bge-base-en-v1.5,EMBEDDING_DIMENSION=768" `
       --set-env-vars "DATABASE_URL=<YOUR_NEON_URL>,LLM_API_KEY=<YOUR_GEMINI_API_KEY>"
     ```
     *(Make sure Cloud Run uses `docker/backend.Dockerfile`, e.g., copy it to `Dockerfile` temporarily or deploy via Cloud Build.)*
* **Or Koyeb / Render Free (`512 MB` RAM — use `BAAI/bge-small-en-v1.5`):**
  * Repository: `vidyanshu01/cognivault` (`main`), Dockerfile: `docker/backend.Dockerfile`
  * Environment variables:
    * `DATABASE_URL` = `<YOUR_NEON_URL>`
    * `LLM_API_KEY` = `<YOUR_GEMINI_API_KEY>`
    * `LLM_BASE_URL` = `https://generativelanguage.googleapis.com/v1beta/openai/`
    * `LLM_MODEL` = `gemini-2.5-flash`
    * `EMBEDDING_MODEL` = `BAAI/bge-small-en-v1.5`
    * `EMBEDDING_DIMENSION` = `384`
  * Health check path: `/health`

Copy the live backend HTTPS URL (e.g., `https://cognivault-backend-xxxx.run.app` or `https://cognivault-backend-d0sc.onrender.com`).

### Step C: Frontend — Streamlit Community Cloud (Free & Fast)
1. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
2. Select:
   * **Repository:** `vidyanshu01/cognivault`
   * **Branch:** `main`
   * **Main file path:** `frontend/app.py` *(Streamlit Cloud automatically uses `frontend/requirements.txt` for fast ~20s builds!)*
3. Open **Advanced settings → Secrets** and add:
   ```toml
   BACKEND_URL = "https://your-backend-url-here"
   ```
4. Click **Deploy!**

---

## 3. Alternative A: Render Blueprint (`render.yaml`)

The repository also includes [render.yaml](../render.yaml) for one-click deployment on [dashboard.render.com](https://dashboard.render.com) (**New + → Blueprint**). Note that Render Free web services have a 512 MB RAM cap (configured with `BAAI/bge-small-en-v1.5`), and Render Free Postgres expires after 30 days.

---

## 4. Alternative B: Cloud VM (AWS EC2 / DigitalOcean / Oracle Cloud Always Free)

For full control with persistent volumes (`pgdata` and `hf_cache`):
```bash
git clone https://github.com/vidyanshu01/cognivault.git
cd cognivault
cp .env.example .env
nano .env  # Set LLM_API_KEY and strong POSTGRES_PASSWORD
docker compose up -d --build
```
Place **Caddy** or **Nginx** in front of port `8501` (Streamlit) and `8001` (FastAPI) with HTTPS/TLS enabled.
