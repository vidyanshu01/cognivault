---
title: Cognivault – Enterprise Knowledge Assistant
emoji: 🧠
colorFrom: indigo
colorTo: cyan
sdk: docker
app_port: 7860
---

# Cognivault – Enterprise Knowledge Assistant

**Cognivault AI** — *Turn Documents into Intelligence.*
Website: `cognivault.ai` | GitHub: [github.com/vidyanshu01/cognivault](https://github.com/vidyanshu01/cognivault)

* **Live App (Streamlit Cloud):** [cognivault-k7pb2pgezqmmbqza2b5hci.streamlit.app](https://cognivault-k7pb2pgezqmmbqza2b5hci.streamlit.app/)
* **Live API Docs (FastAPI Swagger):** [cognivault-backend-d0sc.onrender.com/docs](https://cognivault-backend-d0sc.onrender.com/docs)
* **Backend Health Endpoint:** [cognivault-backend-d0sc.onrender.com/health](https://cognivault-backend-d0sc.onrender.com/health)
* **Full Technical Reference:** See [docs/ARCHITECTURE_AND_REFERENCE.md](docs/ARCHITECTURE_AND_REFERENCE.md) for a complete walkthrough of how the website works along with all parameters, environment settings, ORM models, API schemas, and service methods.
* **Cloud & GitHub Deployment:** See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) and [render.yaml](render.yaml).

Cognivault is a full-stack, production-ready **Retrieval-Augmented Generation (RAG)** platform where users upload enterprise **PDF, DOCX, and TXT** documents to ask citation-backed questions, run multi-turn conversations with persistent memory, invoke LLM tool calls, generate short or detailed summaries, export structured JSON/Markdown reports, and evaluate RAG grounding quality.

---

## Architecture

```
[Streamlit Dashboard] ──REST/JSON──▶ [FastAPI Backend (v1.0.0)]
                                         │
       ┌─────────────────────────────────┼─────────────────────────────────┐
       ▼                                 ▼                                 ▼
[Document Intelligence]          [RAG, Memory & Tools]            [Gemini LLM Gateway]
• PDF / DOCX / TXT Parser        • Cosine Similarity Search       • OpenAI-compatible API
• Recursive Text Chunker         • Token-Budgeted Context         • Prompt Templates
• FastEmbed ONNX Embeddings      • PostgreSQL Chat Memory         • Structured JSON Output
  (BAAI/bge-base-en-v1.5)        • LangChain Tool Calling         • LLM-as-a-Judge Eval
       │                                 │
       └──────────────▶ [PostgreSQL 16 + pgvector (HNSW)] ◀────────────────┘
```

---

## Core Features

| Capability | Implementation |
| :--- | :--- |
| **Document Q&A (RAG)** | Semantic retrieval from `pgvector` with similarity thresholding and inline `[Source N]` citations |
| **Multi-Format Ingestion** | Extracts text & page/section metadata from `.pdf`, `.docx`, and `.txt` with SHA-256 deduplication |
| **High-Accuracy Embeddings** | `BAAI/bge-base-en-v1.5` (768-dim) via lightweight ONNX Runtime (`fastembed`, no PyTorch bloat) |
| **Conversation Memory** | PostgreSQL-persisted sessions (`conversation_sessions` & `conversation_messages`) + follow-up contextualization |
| **Function Calling Agent** | Gemini tool calling (`list_knowledge_documents`, `search_documents_semantic`, `read_document_chunks`) |
| **AI Summarization** | Grounded short (executive brief) and detailed thematic summaries with source citations |
| **Report Generation** | Structured JSON (`ReportStructuredOutput`) + downloadable Markdown enterprise reports |
| **Structured JSON Extraction** | Pydantic-validated outputs for `insights`, `summary`, and `report` schemas |
| **RAG Evaluation** | Deterministic citation coverage/keyword recall + Gemini LLM-as-a-Judge scoring |
| **Observability & Safety** | `X-Request-ID` & latency headers, structured logging, global DB/error handlers |

---

## Quick Start (Docker Compose)

### 1. Configure `.env`
Copy `.env.example` to `.env` (already initialized if present) and set your Gemini API key:
```powershell
Copy-Item .env.example .env
```
Update `LLM_API_KEY` in `.env`. Adjust `POSTGRES_PORT`, `BACKEND_PORT`, or `FRONTEND_PORT` if local ports are already in use.

### 2. Start All Services
```powershell
docker compose up --build
```
* **Cognivault UI (Streamlit):** http://localhost:8501
* **FastAPI Swagger Docs:** http://localhost:8001/docs *(or your configured `BACKEND_PORT`)*
* **Health Check:** http://localhost:8001/health

### 3. Run Unit & Integration Tests
```powershell
docker compose run --rm backend python -m unittest discover -s tests -v
```

---

## API Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Check FastAPI, Gemini API config, and PostgreSQL/`pgvector` status |
| `POST` | `/api/v1/documents/upload` | Upload, parse, chunk, embed, and store PDF/DOCX/TXT |
| `GET` | `/api/v1/documents` | List indexed documents |
| `GET` | `/api/v1/documents/{id}/chunks` | Inspect stored chunks for a document |
| `DELETE` | `/api/v1/documents/{id}` | Delete a document and its vectors |
| `POST` | `/api/v1/documents/search` | Semantic vector search preview |
| `POST` | `/api/v1/rag/query` | Grounded RAG Q&A with `[Source N]` citations & memory |
| `POST` | `/api/v1/assistant/ask` | Tool-calling assistant mode with execution traces |
| `GET/POST` | `/api/v1/conversations` | Manage persisted conversation sessions |
| `POST` | `/api/v1/reports/summarize` | Short or detailed grounded document summarization |
| `POST` | `/api/v1/reports/generate` | Structured JSON + Markdown enterprise report generation |
| `GET` | `/api/v1/llm/templates` | List prompt templates & structured JSON schemas |
| `POST` | `/api/v1/llm/generate` | Run a specific prompt template with token budgeting |
| `POST` | `/api/v1/llm/structured` | Generate Pydantic-validated JSON output |
| `POST` | `/api/v1/evaluate/rag` | Deterministic + LLM-judge RAG quality evaluation |

---

## Deployment Notes
* **Database Persistence:** PostgreSQL data is persisted in the `pgdata` Docker volume; FastEmbed ONNX model weights are cached in `hf_cache`.
* **Switching LLM Providers:** Because Cognivault uses an OpenAI-compatible client (`langchain-openai`), you can switch between **Gemini API**, **OpenRouter**, **OpenAI**, or **Ollama** purely via `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in `.env`.
* **Production Hardening:** Before exposing publicly, set restrictive CORS `allow_origins` in `backend/main.py`, add authentication/reverse-proxy TLS (Nginx/Caddy/Cloudflare), and remove development bind-mounts from `docker-compose.yml` if deploying immutable images.
