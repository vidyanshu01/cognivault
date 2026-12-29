# Cognivault AI — Architecture, Workflow & Complete Reference

**Product:** Cognivault AI (`Cognivault – Enterprise Knowledge Assistant`)  
**Tagline:** *Turn Documents into Intelligence.*  
**Website:** `cognivault.ai`  
**GitHub:** [https://github.com/vidyanshu01/cognivault](https://github.com/vidyanshu01/cognivault)

This document explains how the Cognivault web application works end-to-end—from the Streamlit frontend and FastAPI middleware to PostgreSQL/`pgvector`, FastEmbed ONNX embeddings, Gemini API integration, conversation memory, tool calling, report generation, and RAG evaluation—along with every configuration parameter, schema, and method.

---

## 1. System Architecture & Runtime Stack

Cognivault runs as three containerized services orchestrated by `docker-compose.yml`:

1. **`db` (`pgvector/pgvector:pg16`)**
   - PostgreSQL 16 with the `vector` extension initialized via `docker/init-db.sql` (`CREATE EXTENSION IF NOT EXISTS vector;`).
   - Persists data in the `pgdata` Docker volume.
   - Mapped to `${POSTGRES_PORT:-5432}:5432`.
2. **`backend` (`docker/backend.Dockerfile`, Python 3.12 + FastAPI + Uvicorn)**
   - Runs `uvicorn backend.main:app --host 0.0.0.0 --port 8000` mapped to `${BACKEND_PORT:-8000}:8000`.
   - On startup (`lifespan`), runs `init_db()` to create ORM tables and the `pgvector` HNSW cosine index.
   - Caches FastEmbed ONNX models in `hf_cache` (`FASTEMBED_CACHE_PATH=/root/.cache/huggingface/fastembed`).
3. **`frontend` (`docker/frontend.Dockerfile`, Python 3.12 + Streamlit)**
   - Runs `streamlit run frontend/app.py --server.address=0.0.0.0 --server.port=8501` mapped to `${FRONTEND_PORT:-8501}:8501`.
   - Communicates with FastAPI over Docker's internal network via `BACKEND_URL=http://backend:8000`.

---

## 2. How the Website Works (End-to-End Flows)

### A. Document Upload & Indexing Flow (`📄 Knowledge Base` Tab)
1. User selects `.pdf`, `.docx`, or `.txt` files in Streamlit and sets `chunk_size` and `chunk_overlap`.
2. Streamlit sends `POST /api/v1/documents/upload` with multipart file bytes.
3. `ingest_document()` computes a SHA-256 `content_hash`. If an identical file hash already exists in `documents`, it returns early with `duplicate_detected=True` instead of re-embedding.
4. `parse_document_bytes()` extracts clean text and location metadata (`page_number`, `section_title`).
5. `chunk_parsed_document()` splits each section with LangChain's `RecursiveCharacterTextSplitter` and counts tokens per chunk.
6. `embed_texts()` encodes all chunks into L2-normalized **768-dimensional** vectors using `BAAI/bge-base-en-v1.5` via FastEmbed ONNX.
7. `Document` and `DocumentChunk` rows are committed atomically inside a single PostgreSQL transaction.

### B. Grounded RAG Q&A Flow (`🧠 Assistant & Q&A` Tab — `Grounded RAG` Mode)
1. User submits a question in Streamlit's chat box (optionally scoped to selected `document_ids`).
2. If no `active_session_id` exists, Streamlit creates one via `POST /api/v1/conversations`.
3. `POST /api/v1/rag/query` invokes `answer_with_rag()`:
   - Loads up to 8 recent turns from PostgreSQL (`conversation_messages`) when `session_id` is supplied.
   - Enriches short follow-up queries (`<= 10` words) with the previous user question via `_build_retrieval_query()`.
   - Embeds the retrieval query via `embed_query()` (which uses FastEmbed's BGE query prefix automatically) and runs cosine distance search in `pgvector`.
   - Filters results by `similarity_score >= min_similarity`. If nothing passes, returns `grounded=False` with a fallback explanation (no LLM hallucination).
   - Packs highest-ranked chunks into numbered `[Source N]` blocks inside the input token budget via `build_rag_context()`.
   - Calls Gemini (`ChatOpenAI` pointed at Gemini's OpenAI-compatible API) with strict grounding rules and `MessagesPlaceholder("history")`.
   - Saves both user and assistant messages (plus citations) to PostgreSQL and returns `RAGQueryResponse`.

### C. Tool-Calling Agent Flow (`🧠 Assistant & Q&A` Tab — `Tool-Calling Agent` Mode)
1. User submits a question with `Tool-Calling Agent` selected.
2. Streamlit calls `POST /api/v1/assistant/ask` → `run_assistant_with_tools()`.
3. Gemini receives three bound LangChain tools (`list_knowledge_documents`, `search_documents_semantic`, `read_document_chunks`).
4. In an iterative loop (up to `max_iterations`, default `4`), Gemini decides which tools to invoke, receives `ToolMessage` JSON results, and synthesizes a final grounded response.
5. Every tool invocation is logged in `tool_calls` (`ToolCallTrace`) and search results are deduplicated into `citations`.

### D. Summarization & Report Generation Flow (`📑 Summarize & Reports` Tab)
- **Summarization (`POST /api/v1/reports/summarize`):** `summarize_documents()` loads ordered chunks from selected/all documents, fits them into the token budget using `build_rag_context()`, and runs either `summarize_short` or `summarize_detailed` prompt templates with `[Source N]` citations.
- **Enterprise Reports (`POST /api/v1/reports/generate`):** `generate_report()` retrieves top chunks relevant to `objective`, calls `generate_structured_output("report", ...)` to validate against `ReportStructuredOutput`, and renders a downloadable Markdown document via `render_report_markdown()`.

### E. Prompt Templates & Structured JSON (`💬 Prompt Templates` & `🧩 Structured JSON` Tabs)
- **`POST /api/v1/llm/generate`:** Runs any named `PromptTemplateSpec` (`qa`, `summarize_short`, `summarize_detailed`, `extract_insights`, `report`) with token-budgeted context fitting.
- **`POST /api/v1/llm/structured`:** Enforces a registered Pydantic schema (`insights`, `summary`, `report`) via `with_structured_output()`, with an automatic JSON-schema prompt fallback (`_invoke_structured_fallback`).

### F. RAG Evaluation Flow (`📊 RAG Evaluation` Tab)
- `POST /api/v1/evaluate/rag` → `run_rag_evaluation()` runs RAG (or accepts a provided `answer` + `citations`), computes deterministic metrics (`compute_deterministic_metrics()`), and optionally runs Gemini as an LLM judge (`evaluate_with_llm_judge()`) scoring Faithfulness, Relevance, and Citation Accuracy (`1–5`).

---

## 3. Configuration Parameters (`backend/core/config.py` & `.env`)

All runtime settings are loaded by `Settings(BaseSettings)` from `.env` and cached via `get_settings()`.

| Environment Variable | Settings Attribute | Type | Default | Constraints / Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `APP_NAME` | `app_name` | `str` | `"Cognivault – Enterprise Knowledge Assistant"` | FastAPI title & app display name |
| `BRAND_NAME` | `brand_name` | `str` | `"Cognivault AI"` | Product brand returned in `/` and `/health` |
| `BRAND_TAGLINE` | `brand_tagline` | `str` | `"Turn Documents into Intelligence."` | Brand tagline |
| `APP_ENV` | `app_env` | `str` | `"development"` | Runtime environment label |
| `LOG_LEVEL` | `log_level` | `str` | `"INFO"` | Python logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `BACKEND_HOST` | `backend_host` | `str` | `"0.0.0.0"` | Server bind host |
| `BACKEND_PORT` | `backend_port` | `int` | `8000` | Host port mapped in `docker-compose.yml` (`.env` sets `8001`) |
| `LLM_API_KEY` | `llm_api_key` | `str` | `""` | Gemini / OpenAI-compatible API key |
| `LLM_BASE_URL` | `llm_base_url` | `str` | `"https://generativelanguage.googleapis.com/v1beta/openai/"` | OpenAI-compatible endpoint base URL |
| `LLM_MODEL` | `llm_model` | `str` | `"gemini-2.5-flash"` | Chat model identifier |
| `LLM_TEMPERATURE` | `llm_temperature` | `float` | `0.2` | `0.0 <= x <= 2.0`; default generation creativity |
| `LLM_MAX_TOKENS` | `llm_max_tokens` | `int` | `2048` | `>= 1`; default max output tokens |
| `LLM_MAX_INPUT_TOKENS` | `llm_max_input_tokens` | `int` | `12000` | `>= 256`; input context window budget |
| `EMBEDDING_MODEL` | `embedding_model` | `str` | `"BAAI/bge-base-en-v1.5"` | FastEmbed Hugging Face ONNX model |
| `EMBEDDING_DIMENSION` | `embedding_dimension` | `int` | `768` | `>= 1`; vector size stored in `pgvector` |
| `CHUNK_SIZE` | `chunk_size` | `int` | `800` | `100 <= x <= 8000`; character length per chunk |
| `CHUNK_OVERLAP` | `chunk_overlap` | `int` | `150` | `0 <= x <= 2000`; overlapping characters between chunks |
| `MAX_UPLOAD_SIZE_MB` | `max_upload_size_mb` | `int` | `25` | `1 <= x <= 200`; max upload file size |
| `RAG_TOP_K` | `rag_top_k` | `int` | `5` | `1 <= x <= 20`; default retrieved chunks per query |
| `RAG_MIN_SIMILARITY` | `rag_min_similarity` | `float` | `0.2` | `0.0 <= x <= 1.0`; minimum cosine similarity filter |
| `DATABASE_URL` | `database_url` | `str` | `postgresql+psycopg://postgres:postgres@localhost:5432/knowledge_assistant` | SQLAlchemy connection string (overridden to `@db:5432` inside Docker) |

**Computed Property:**
- `Settings.is_llm_configured -> bool`: Returns `True` when `llm_api_key` is non-empty and not the placeholder `"your_gemini_api_key_here"`.

---

## 4. Database Layer (`backend/db/`)

### `backend/db/session.py`
* **`get_db() -> Generator[Session, None, None]`**: FastAPI dependency yielding a SQLAlchemy `Session` and closing it after each request.
* **`init_db() -> None`**: Runs `CREATE EXTENSION IF NOT EXISTS vector`, executes `Base.metadata.create_all(bind=engine)`, and attempts to create an HNSW cosine index (`ix_document_chunks_embedding_hnsw`) on `document_chunks.embedding`.
* **`check_database_health() -> dict[str, object]`**: Runs `SELECT 1` and checks `pg_extension` for `extname = 'vector'`, returning `connected`, `pgvector_enabled`, and `pgvector_version`.

### `backend/db/models.py`
* **`Document` (`documents`)**:
  * `id` (`String(36)` UUID PK), `filename`, `file_type` (`pdf`/`docx`/`txt`), `file_size_bytes`, `content_hash` (SHA-256, indexed), `page_count`, `chunk_count`, `embedding_model`, `created_at`.
  * Relationship: `chunks` (`cascade="all, delete-orphan"`).
* **`DocumentChunk` (`document_chunks`)**:
  * `id` (PK), `document_id` (FK → `documents.id` `ON DELETE CASCADE`), `chunk_index`, `page_number`, `section_title`, `content`, `token_count`, `metadata_json`, `embedding` (`Vector(settings.embedding_dimension)`).
* **`ConversationSession` (`conversation_sessions`)**:
  * `id` (`String(36)` UUID PK), `title`, `created_at`, `updated_at`.
  * Relationship: `messages` (ordered by `created_at`).
* **`ConversationMessage` (`conversation_messages`)**:
  * `id` (PK), `session_id` (FK → `conversation_sessions.id` `ON DELETE CASCADE`), `role` (`user`/`assistant`), `content`, `citations_json`, `metadata_json`, `created_at`.

---

## 5. Service Layer Methods & Parameters (`backend/services/`)

### A. Document Parsing (`backend/services/document_parser.py`)
* **Constants & Exceptions:** `SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}`, `DocumentParseError(ValueError)`.
* **`parse_document_bytes(filename: str, content: bytes) -> ParsedDocument`**
  * Validates non-empty bytes and extension, then dispatches to `_parse_pdf()`, `_parse_docx()`, or `_parse_txt()`.
  * `_parse_pdf`: Extracts text page-by-page using `pypdf.PdfReader`; raises `DocumentParseError` for image-only/scanned PDFs with no text.
  * `_parse_docx`: Extracts paragraphs and pipe-delimited table rows using `python-docx`.
  * `_parse_txt`: Decodes using `utf-8-sig`, `utf-8`, or `latin-1`.
  * `_clean_text(text: str) -> str`: Strips null bytes and normalizes line endings.

### B. Chunking (`backend/services/chunker.py`)
* **`chunk_parsed_document(parsed_doc: ParsedDocument, chunk_size: int | None = None, chunk_overlap: int | None = None) -> list[TextChunk]`**
  * Uses `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", ". ", " ", ""]`.
  * Validates `chunk_overlap < chunk_size` (raises `ValueError` otherwise).
  * Returns `TextChunk` objects carrying `chunk_index`, `page_number`, `section_title`, `content`, `token_count`, and `metadata`.

### C. Embeddings (`backend/services/embeddings.py`)
* **`get_embedding_model() -> TextEmbedding`**: `@lru_cache(maxsize=1)` singleton loading `cfg.embedding_model` via `fastembed.TextEmbedding`.
* **`_normalize(vector: np.ndarray) -> list[float]`**: L2-normalizes a vector for cosine similarity.
* **`embed_texts(texts: list[str]) -> list[list[float]]`**: Batch-encodes document chunks via `model.embed(texts)`.
* **`embed_query(query: str) -> list[float]`**: Encodes a search query via `model.query_embed(query)` (applying BGE retrieval prefixing automatically).

### D. Vector Store (`backend/services/vector_store.py`)
* **`ingest_document(db: Session, filename: str, content_bytes: bytes, chunk_size: int | None = None, chunk_overlap: int | None = None) -> IngestResult`**
  * Checks upload size against `MAX_UPLOAD_SIZE_MB`, deduplicates by SHA-256 `content_hash`, parses, chunks, embeds, and inserts `Document` + `DocumentChunk` rows.
* **`list_documents(db: Session) -> list[DocumentSummary]`**: Lists documents newest-first.
* **`get_document_chunks(db: Session, document_id: str) -> list[DocumentChunkItem] | None`**: Returns ordered chunks for a document or `None` if missing.
* **`delete_document(db: Session, document_id: str) -> bool`**: Deletes a document (cascading to chunks).
* **`similarity_search(db: Session, query: str, top_k: int = 5, document_ids: list[str] | None = None) -> list[VectorSearchHit]`**
  * Embeds `query`, queries `DocumentChunk.embedding.cosine_distance(query_vec)` joined with `Document`, optionally filters by `document_ids`, and converts cosine distance to `similarity_score = round(clamp(1.0 - distance, 0.0, 1.0), 4)`.

### E. Token Management (`backend/services/token_manager.py`)
* **`count_tokens(text: str) -> int`**: Counts tokens using `tiktoken` (`cl100k_base`) with a `(len(text) + 3) // 4` fallback.
* **`fit_text_to_token_budget(text: str, max_tokens: int) -> TokenBudgetResult`**: Truncates `text` cleanly to `max_tokens` (`> 0`), returning `text`, `original_tokens`, `final_tokens`, and `truncated`.

### F. Prompt Templates (`backend/services/prompt_templates.py`)
* **`PROMPT_TEMPLATES`**: Registry containing 5 `PromptTemplateSpec` entries:
  * `qa` (recommended temp `0.1`) — Document Q&A
  * `summarize_short` (`0.2`) — 3–5 bullet executive brief
  * `summarize_detailed` (`0.2`) — Detailed thematic summary
  * `extract_insights` (`0.2`) — Findings, risks, and action items
  * `report` (`0.3`) — Management consultant report structure
* **`get_prompt_template(name: str) -> PromptTemplateSpec`** & **`list_prompt_templates() -> list[dict[str, object]]`**.

### G. LLM Client & Structured Output (`backend/services/llm_client.py`)
* **`build_chat_model(settings: Settings | None = None, temperature: float | None = None, max_tokens: int | None = None) -> ChatOpenAI`**: Validates `is_llm_configured` (raising `LLMConfigurationError` if missing) and instantiates `ChatOpenAI` pointed at `llm_base_url`.
* **`generate_chat_reply(user_message, system_prompt, temperature, max_tokens) -> LLMResponse`**: Direct chat invocation.
* **`generate_with_template(template_name, user_input, context="", temperature=None, max_tokens=None, max_input_tokens=None) -> LLMResponse`**: Fits context into token budget (`_prepare_prompt_inputs()`), runs `spec.build() | model`, and returns `LLMResponse` with `TokenStats`.
* **`generate_structured_output(schema_name, context, user_input=..., temperature=0.1, max_tokens=None, max_input_tokens=None) -> StructuredLLMResponse`**: Uses `model.with_structured_output(schema, include_raw=True)` for `"insights"` (`InsightExtractionOutput`), `"summary"` (`SummaryStructuredOutput`), or `"report"` (`ReportStructuredOutput`), falling back to `_invoke_structured_fallback()` if needed.

### H. RAG Pipeline (`backend/services/rag_service.py`)
* **`build_rag_context(hits: list[VectorSearchHit], max_context_tokens: int) -> BuiltRAGContext`**: Assembles numbered `[Source N]` blocks within `max_context_tokens` and keeps `citations` aligned 1:1 with included sources.
* **`_build_retrieval_query(query: str, history: list[BaseMessage]) -> str`**: Prepends the previous user question when `query` has `<= 10` words so follow-ups retrieve relevant chunks.
* **`answer_with_rag(db, query, session_id=None, top_k=None, min_similarity=None, document_ids=None, temperature=0.1, max_tokens=None, max_input_tokens=None) -> RAGQueryResponse`**: Executes retrieval, threshold filtering, memory loading, context construction, grounded generation, and session persistence.

### I. Conversation Memory (`backend/services/memory_service.py`)
* **`create_session(db, title="New Conversation") -> ConversationSession`**
* **`get_or_create_session(db, session_id=None, default_title="New Conversation") -> ConversationSession`**
* **`list_sessions(db) -> list[ConversationSummary]`**
* **`get_session_detail(db, session_id: str) -> ConversationDetail | None`**
* **`get_recent_history_messages(db, session_id: str, max_messages: int = 10) -> list[BaseMessage]`**
* **`append_message(db, session_id, role, content, citations=None, metadata=None) -> ConversationMessage`** (auto-titles `"New Conversation"` from the first user turn)
* **`delete_session(db, session_id: str) -> bool`**

### J. Tool-Calling Assistant (`backend/services/agent_tools.py`)
* **`_build_knowledge_tools(db, collected_citations, seen_chunk_ids)`**: Creates three `@tool` functions:
  1. `list_knowledge_documents()` — Returns indexed document IDs, filenames, types, page counts, chunk counts.
  2. `search_documents_semantic(query: str, top_k: int = 5)` — Runs `similarity_search` (clamped `1..10`) and deduplicates `Citation` entries.
  3. `read_document_chunks(document_id: str, max_chunks: int = 5)` — Returns opening chunks (`1..10`) of a given document.
* **`run_assistant_with_tools(db, query, session_id=None, temperature=0.1, max_tokens=None, max_iterations=4) -> AssistantResponse`**: Executes iterative `bind_tools()` tool-calling loop, captures `ToolCallTrace`s, and optionally persists turns to `session_id`.

### K. Summarization & Reports (`backend/services/report_service.py`)
* **`_load_document_hits(db, document_ids=None, limit=24) -> list[VectorSearchHit]`**: Loads ordered chunks across selected or all documents.
* **`render_report_markdown(report: ReportStructuredOutput, citations: list[Citation] | None = None) -> str`**: Formats title, executive summary, sections + key metrics, numbered recommendations, conclusion, and `[Source N]` references into Markdown.
* **`summarize_documents(db, detail_level="short", document_ids=None, focus=..., temperature=0.2, max_tokens=None, max_input_tokens=None) -> DocumentSummarizeResponse`**
* **`generate_report(db, objective, document_ids=None, top_k=10, temperature=0.2, max_tokens=None, max_input_tokens=None) -> ReportGenerateResponse`**

### L. Evaluation (`backend/services/evaluation_service.py`)
* **`compute_deterministic_metrics(answer, citations, expected_keywords=None) -> DeterministicMetrics`**: Parses `[Source N]` markers, verifies IDs against retrieved citations, calculates `avg_similarity`, `citation_coverage`, `invalid_citation_ids`, and optional `keyword_recall_context` / `keyword_recall_answer`.
* **`evaluate_with_llm_judge(query, answer, citations) -> JudgeScores`**: Calls Gemini at `temperature=0.0` to return `faithfulness_score`, `relevance_score`, `citation_accuracy_score` (`1–5`), and `reasoning`.
* **`run_rag_evaluation(db, query, answer=None, citations=None, expected_keywords=None, run_llm_judge=True, top_k=None, min_similarity=None) -> RAGEvalResponse`**

---

## 6. FastAPI Application, Middleware & Endpoints (`backend/main.py` & `backend/api/`)

### Middleware & Global Error Handlers (`backend/main.py`)
* **`request_tracing_middleware`**: Assigns an 8-char `X-Request-ID` (or honors incoming header), measures latency (`X-Process-Time-Ms`), and logs `<METHOD> <PATH> -> <STATUS> (<MS> ms) [req=<ID>]`.
* **`sqlalchemy_exception_handler`**: Catches `SQLAlchemyError` and returns `503` with `{"detail": ..., "request_id": ...}`.
* **`unhandled_exception_handler`**: Catches unexpected `Exception`s and returns `500` without leaking stack traces.

### Endpoints Summary

| Endpoint | Request Body / Query Params | Response Model |
| :--- | :--- | :--- |
| `GET /` | — | Service metadata (`service`, `brand`, `tagline`, `version`, `phase`, `docs`) |
| `GET /health` | — | App, LLM readiness, and DB/`pgvector` health status |
| `POST /api/v1/chat/ping` | `ChatPingRequest` (`message`, `temperature`, `max_tokens`) | `ChatPingResponse` (`reply`, `model`, `usage`) |
| `GET /api/v1/llm/templates` | — | Registered `templates` and `structured_schemas` |
| `POST /api/v1/llm/generate` | `TemplateGenerateRequest` (`template_name`, `user_input`, `context`, `temperature`, `max_tokens`, `max_input_tokens`) | `TemplateGenerateResponse` |
| `POST /api/v1/llm/structured` | `StructuredGenerateRequest` (`schema_name`, `user_input`, `context`, `temperature`, `max_tokens`, `max_input_tokens`) | `StructuredGenerateResponse` |
| `POST /api/v1/documents/upload` | `file` (multipart), `chunk_size` (`100..8000`), `chunk_overlap` (`0..2000`) | `DocumentUploadResponse` (`201`) |
| `GET /api/v1/documents` | — | `list[DocumentSummary]` |
| `GET /api/v1/documents/{document_id}/chunks` | `document_id` (path) | `list[DocumentChunkItem]` |
| `DELETE /api/v1/documents/{document_id}` | `document_id` (path) | `{"status": "deleted", "document_id": ...}` |
| `POST /api/v1/documents/search` | `VectorSearchRequest` (`query`, `top_k` `1..20`, `document_ids`) | `VectorSearchResponse` |
| `POST /api/v1/rag/query` | `RAGQueryRequest` (`query`, `session_id`, `top_k`, `min_similarity`, `document_ids`, `temperature`, `max_tokens`, `max_input_tokens`) | `RAGQueryResponse` |
| `POST /api/v1/assistant/ask` | `AssistantRequest` (`query`, `session_id`, `temperature`, `max_tokens`, `max_iterations` `1..8`) | `AssistantResponse` |
| `POST /api/v1/conversations` | `ConversationCreateRequest` (`title`) | `ConversationSummary` (`201`) |
| `GET /api/v1/conversations` | — | `list[ConversationSummary]` |
| `GET /api/v1/conversations/{session_id}` | `session_id` (path) | `ConversationDetail` |
| `DELETE /api/v1/conversations/{session_id}` | `session_id` (path) | `{"status": "deleted", "session_id": ...}` |
| `POST /api/v1/reports/summarize` | `DocumentSummarizeRequest` (`document_ids`, `detail_level`, `focus`, `temperature`, `max_tokens`, `max_input_tokens`) | `DocumentSummarizeResponse` |
| `POST /api/v1/reports/generate` | `ReportGenerateRequest` (`objective`, `document_ids`, `top_k` `1..25`, `temperature`, `max_tokens`, `max_input_tokens`) | `ReportGenerateResponse` |
| `POST /api/v1/evaluate/rag` | `RAGEvalRequest` (`query`, `answer`, `citations`, `expected_keywords`, `run_llm_judge`, `top_k`, `min_similarity`) | `RAGEvalResponse` |

---

## 7. Streamlit UI Controls (`frontend/app.py`)

### Sidebar Controls (Top-Left Brand, Status & Conversations)
* **Brand & System Status (Top-Left):** SVG icon + **Cognivault AI** header, followed immediately by a compact status indicator (`🟢 System: OK • gemini-2.5-flash` or degraded error) and `↻` refresh button.
* **Conversation List:** `＋ New Conversation` button followed by a flat, clickable list of saved conversations with relative ages (`now`, `15m`, `2h`, `2d`), inline `✕` delete buttons, and a `Show N More` toggle (backed by `/api/v1/conversations`).

### Bottom-Docked Chat Composer (`🧠 Assistant & Q&A` Tab)
* **Always Pinned to Bottom:** Fixed bottom composer box housing `Ask Cognivault AI...` and four attached controls directly underneath:
  * **`📄 Docs (N)` Popover:** Filter documents for Grounded RAG mode or quick-upload PDF/DOCX/TXT files directly into the knowledge base.
  * **`⚙️ Controls` Popover (RAG & Model Controls):**
    * `Retrieved Chunks (Top-K)`: `1–15` (default `5`)
    * `Min Similarity Threshold`: `0.0–0.9` (default `0.2`, step `0.05`)
    * `Temperature`: `0.0–1.5` (default `0.1`, step `0.1`)
    * `Max Output Tokens`: `64–8192` (default `1536`, step `128`)
    * `Input Token Budget`: `512–64000` (default `12000`, step `500`)
  * **`Execution Mode` Selector:** Switch between `Grounded RAG` and `Tool-Calling Agent`.
  * **Scope Indicator:** Live summary (`All N doc(s)`, `K/N filtered`, or `Agent • N doc(s)`).

### UI Tabs
1. **`🧠 Assistant & Q&A`:** Grounded RAG with `[Source N]` citation cards and Tool-Calling Agent with expandable `🔧 Tool Calls` traces.
2. **`📑 Summarize & Reports`:** Left panel runs short/detailed summarization with `.md` download; right panel builds structured enterprise reports with Markdown preview, JSON inspector, and `.md`/`.json` downloads.
3. **`📄 Knowledge Base`:** Multi-file upload (`pdf`, `docx`, `txt`) with custom chunk size/overlap, indexed document browser, chunk inspector, deletion, and semantic vector search preview.
4. **`💬 Prompt Templates`:** Interactive playground for all 5 registered prompt templates with manual reference context.
5. **`🧩 Structured JSON`:** Converts pasted text into validated `insights`, `summary`, or `report` JSON with download support.
6. **`📊 RAG Evaluation`:** Runs live RAG evaluation on any test question and optional expected keywords, displaying deterministic metrics and Gemini LLM-judge scores.
