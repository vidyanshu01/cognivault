# Cognivault – Enterprise Knowledge Assistant

**Cognivault AI** — *Turn Documents into Intelligence.* (`cognivault.ai` • GitHub: `cognivault`)

An AI-powered RAG application built with **FastAPI**, **Streamlit**, **LangChain**, **Gemini API** (OpenAI-compatible endpoint), **Hugging Face Embeddings**, and **PostgreSQL + pgvector**.

## Current Progress

### Phase 1 – Foundation
- Centralized configuration via `.env` and `pydantic-settings`
- FastAPI backend with `/health` (checks PostgreSQL, `pgvector`, and Gemini config) and `/api/v1/chat/ping`
- LangChain `ChatOpenAI` integration pointing to Gemini's OpenAI-compatible API (`https://generativelanguage.googleapis.com/v1beta/openai/`)
- Docker Compose stack for `pgvector/pgvector:pg16`, FastAPI, and Streamlit

### Phase 2 – LLM Applications
- Task-specific LangChain prompt templates (`qa`, `summarize_short`, `summarize_detailed`, `extract_insights`, `report`)
- Token counting and context-window budgeting via `backend/services/token_manager.py`
- Pydantic-validated structured JSON generation (`insights`, `summary`, `report`) with automatic JSON fallback
- Phase 2 API endpoints: `GET /api/v1/llm/templates`, `POST /api/v1/llm/generate`, `POST /api/v1/llm/structured`
- Multi-tab Streamlit UI for testing prompt templates, temperature/token parameters, and downloadable structured JSON

### Phase 3 – Document Intelligence
- Multi-format document parsing for PDF (`pypdf`), DOCX (`python-docx`), and TXT (`backend/services/document_parser.py`)
- Metadata-preserving overlapping chunking via LangChain `RecursiveCharacterTextSplitter` (`backend/services/chunker.py`)
- Hugging Face `sentence-transformers/all-MiniLM-L6-v2` embeddings (`backend/services/embeddings.py`)
- PostgreSQL + `pgvector` ORM schema (`documents` & `document_chunks` with HNSW cosine index)
- Phase 3 API endpoints: `POST /api/v1/documents/upload`, `GET /api/v1/documents`, `GET /api/v1/documents/{id}/chunks`, `DELETE /api/v1/documents/{id}`, `POST /api/v1/documents/search`
- Streamlit **Knowledge Base** tab for uploading, inspecting, deleting, and vector-searching documents

### Phase 4 – RAG Implementation
- End-to-end grounded Q&A pipeline (`backend/services/rag_service.py`) combining `pgvector` retrieval, similarity thresholding, token-budgeted context assembly, and strict citation prompting
- Phase 4 API endpoint: `POST /api/v1/rag/query` returning grounded status, inline `[Source N]` citations, and token usage
- Streamlit **Document Q&A (RAG)** tab with document filtering, retrieval controls, and expandable source citation cards

## Quick Start

### 1. Configure Environment
Copy `.env.example` to `.env` and set your Gemini API key:
```powershell
Copy-Item .env.example .env
```
Update `LLM_API_KEY` in `.env` with your key from Google AI Studio.

### 2. Option A: Run Everything with Docker Compose
```powershell
docker compose up --build
```
- Streamlit UI: http://localhost:8501
- FastAPI Docs: http://localhost:8001/docs (or your configured `BACKEND_PORT`)
- Health Check: http://localhost:8001/health

Run Phase 2 unit tests inside the backend container:
```powershell
docker compose run --rm backend python -m unittest discover -s tests -v
```

### 3. Option B: Run Locally with PostgreSQL in Docker
Start just the `pgvector` database:
```powershell
docker compose up -d db
```
Create a virtual environment and install dependencies:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Run FastAPI and Streamlit in separate terminals:
```powershell
uvicorn backend.main:app --reload --port 8000
streamlit run frontend/app.py
```
