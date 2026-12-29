"""Streamlit UI for Cognivault – Enterprise Knowledge Assistant (Phase 5)."""

import json
import os
from typing import Any

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Cognivault – Enterprise Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
    <style>
    footer, footer *, [data-testid="stFooter"] {visibility: hidden !important; height: 0 !important; display: none !important;}
    .stAppDeployButton {display: none !important;}
    [class*="viewerBadge"] {display: none !important;}
    </style>
    """,
    unsafe_allow_html=True,
)


def _api_request(method: str, path: str, **kwargs: Any) -> Any:
    """Send an HTTP request to FastAPI and surface detailed errors cleanly."""
    resp = requests.request(method, f"{BACKEND_URL}{path}", **kwargs)
    if not resp.ok:
        detail = resp.text
        try:
            detail = resp.json().get("detail", detail)
        except ValueError:
            pass
        raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
    return resp.json()


def fetch_health() -> dict[str, Any]:
    """Query the FastAPI /health endpoint."""
    try:
        return _api_request("GET", "/health", timeout=5)
    except requests.RequestException as exc:
        return {"error": str(exc)}


def fetch_templates() -> dict[str, Any]:
    """Fetch registered prompt templates and structured schemas from FastAPI."""
    try:
        return _api_request("GET", "/api/v1/llm/templates", timeout=5)
    except Exception:
        return {
            "templates": [
                {
                    "name": "qa",
                    "label": "Document Q&A",
                    "description": "Answer questions using provided context.",
                    "recommended_temperature": 0.1,
                }
            ],
            "structured_schemas": [
                {"name": "insights", "fields": []},
                {"name": "summary", "fields": []},
                {"name": "report", "fields": []},
            ],
        }


def fetch_documents() -> list[dict[str, Any]]:
    """Fetch indexed documents from FastAPI."""
    try:
        return _api_request("GET", "/api/v1/documents", timeout=5)
    except Exception:
        return []


def fetch_conversations() -> list[dict[str, Any]]:
    """Fetch persisted conversation sessions."""
    try:
        return _api_request("GET", "/api/v1/conversations", timeout=5)
    except Exception:
        return []


def load_conversation_messages(session_id: str) -> list[dict[str, Any]]:
    """Load message history for a specific conversation session."""
    try:
        detail = _api_request("GET", f"/api/v1/conversations/{session_id}", timeout=10)
        return detail.get("messages", [])
    except Exception:
        return []


def render_citations(citations: list[dict[str, Any]]) -> None:
    """Render expandable citation cards with source metadata and snippets."""
    if not citations:
        return
    with st.expander(f"📚 Source Citations ({len(citations)})", expanded=False):
        for cit in citations:
            page = cit.get("page_number") or "-"
            section = cit.get("section_title") or "Body"
            st.markdown(
                f"**[Source {cit['citation_id']}] `{cit['filename']}`** "
                f"({cit['file_type'].upper()}, Page {page}, {section}, Chunk {cit['chunk_index']}) — "
                f"Similarity: `{cit['similarity_score']:.4f}`"
            )
            st.info(cit["snippet"])


def render_tool_calls(tool_calls: list[dict[str, Any]]) -> None:
    """Render expandable trace of LLM function calls."""
    if not tool_calls:
        return
    with st.expander(f"🔧 Tool Calls ({len(tool_calls)})", expanded=False):
        for idx, tc in enumerate(tool_calls, start=1):
            st.markdown(f"**{idx}. `{tc['tool_name']}`** — args: `{tc.get('arguments', {})}`")
            st.caption(tc.get("result_preview", ""))


st.title("🧠 Cognivault – Enterprise Knowledge Assistant")
st.caption(
    "Cognivault AI • Turn Documents into Intelligence."
)

if "active_session_id" not in st.session_state:
    st.session_state.active_session_id = None

with st.sidebar:
    st.markdown("### Cognivault AI")
    st.caption("Turn Documents into Intelligence.")
    st.divider()

    st.header("Conversation Memory")
    sessions = fetch_conversations()
    c_new, c_del = st.columns(2)
    with c_new:
        if st.button("+ New Chat", use_container_width=True):
            try:
                created = _api_request(
                    "POST",
                    "/api/v1/conversations",
                    json={"title": "New Conversation"},
                    timeout=5,
                )
                st.session_state.active_session_id = created["id"]
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    with c_del:
        if st.button(
            "Delete Chat",
            use_container_width=True,
            disabled=st.session_state.active_session_id is None,
        ):
            try:
                _api_request(
                    "DELETE",
                    f"/api/v1/conversations/{st.session_state.active_session_id}",
                    timeout=5,
                )
                st.session_state.active_session_id = None
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    if sessions:
        session_map = {s["id"]: f"{s['title']} ({s['message_count']} msgs)" for s in sessions}
        if st.session_state.active_session_id not in session_map:
            st.session_state.active_session_id = sessions[0]["id"]
        chosen_session = st.selectbox(
            "Active Session",
            options=list(session_map.keys()),
            index=list(session_map.keys()).index(st.session_state.active_session_id),
            format_func=lambda sid: session_map[sid],
        )
        if chosen_session != st.session_state.active_session_id:
            st.session_state.active_session_id = chosen_session
            st.rerun()
    else:
        st.caption("No saved sessions yet. Your first question creates one automatically.")

    st.divider()
    st.header("System Status")
    if st.button("Refresh Status", use_container_width=True):
        st.rerun()

    health = fetch_health()
    if "error" in health:
        st.error(f"Backend unreachable at `{BACKEND_URL}`")
        st.caption(health["error"])
    else:
        status_label = str(health.get("status", "unknown")).upper()
        if status_label == "OK":
            st.success(f"Backend: {status_label}")
        else:
            st.warning(f"Backend: {status_label}")
            db_err = (health.get("database") or {}).get("error")
            if db_err:
                st.caption(f"Database issue: `{db_err}`")

        llm_info = health.get("llm", {})
        if llm_info.get("configured"):
            st.success(f"Gemini API: Ready (`{llm_info.get('model')}`)")
        else:
            st.warning("Gemini API: Missing `LLM_API_KEY` in `.env`")

    st.divider()
    st.header("RAG & Model Controls")
    rag_top_k = st.slider("Retrieved Chunks (Top-K)", min_value=1, max_value=15, value=5, step=1)
    rag_min_sim = st.slider(
        "Min Similarity Threshold", min_value=0.0, max_value=0.9, value=0.2, step=0.05
    )
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.1, step=0.1)
    max_tokens = st.number_input(
        "Max Output Tokens", min_value=64, max_value=8192, value=1536, step=128
    )
    max_input_tokens = st.number_input(
        "Input Token Budget", min_value=512, max_value=64000, value=12000, step=500
    )

    st.divider()
    st.caption("cognivault.ai • [github.com/vidyanshu01/cognivault](https://github.com/vidyanshu01/cognivault)")

docs = fetch_documents()
doc_options = {d["id"]: f"{d['filename']} ({d['chunk_count']} chunks)" for d in docs}
catalog = fetch_templates()
templates = catalog.get("templates", [])
template_map = {t["name"]: t for t in templates}
schema_names = [s["name"] for s in catalog.get("structured_schemas", [])] or [
    "insights",
    "summary",
    "report",
]

tab_rag, tab_reports, tab_kb, tab_templates, tab_structured, tab_eval = st.tabs(
    [
        "🧠 Assistant & Q&A",
        "📑 Summarize & Reports",
        "📄 Knowledge Base",
        "💬 Prompt Templates",
        "🧩 Structured JSON",
        "📊 RAG Evaluation",
    ]
)

with tab_rag:
    col_mode, col_scope = st.columns([1.2, 2])
    with col_mode:
        assistant_mode = st.radio(
            "Execution Mode",
            options=["Grounded RAG", "Tool-Calling Agent"],
            horizontal=True,
            help=(
                "Grounded RAG retrieves top-k chunks directly. "
                "Tool-Calling Agent lets Gemini invoke document listing/search/read tools."
            ),
        )
    with col_scope:
        if docs:
            selected_doc_ids = st.multiselect(
                "Filter Documents (Grounded RAG mode)",
                options=list(doc_options.keys()),
                format_func=lambda doc_id: doc_options[doc_id],
                disabled=(assistant_mode == "Tool-Calling Agent"),
            )
        else:
            selected_doc_ids = []
            st.info(
                "No documents indexed yet. Upload PDF, DOCX, or TXT files in **📄 Knowledge Base**."
            )

    history_messages = (
        load_conversation_messages(st.session_state.active_session_id)
        if st.session_state.active_session_id
        else []
    )
    for msg in history_messages:
        with st.chat_message(msg["role"]):
            meta_dict = msg.get("metadata") or {}
            if msg["role"] == "assistant" and meta_dict.get("grounded") is False:
                st.warning("Insufficient matching evidence in uploaded documents.")
            st.markdown(msg["content"])
            if meta_dict.get("tool_calls"):
                render_tool_calls(meta_dict["tool_calls"])
            if msg.get("citations"):
                render_citations(msg["citations"])

    rag_query = st.chat_input("Ask Cognivault AI...")
    if rag_query:
        if not st.session_state.active_session_id:
            try:
                created = _api_request(
                    "POST",
                    "/api/v1/conversations",
                    json={"title": rag_query[:60]},
                    timeout=5,
                )
                st.session_state.active_session_id = created["id"]
            except Exception:
                pass

        with st.chat_message("user"):
            st.markdown(rag_query)

        with st.chat_message("assistant"):
            with st.spinner(f"Running {assistant_mode} with conversation memory..."):
                try:
                    if assistant_mode == "Tool-Calling Agent":
                        res = _api_request(
                            "POST",
                            "/api/v1/assistant/ask",
                            json={
                                "query": rag_query,
                                "session_id": st.session_state.active_session_id,
                                "temperature": float(temperature),
                                "max_tokens": int(max_tokens),
                            },
                            timeout=120,
                        )
                        st.markdown(res["answer"])
                        render_tool_calls(res.get("tool_calls", []))
                        render_citations(res.get("citations", []))
                        st.caption(
                            f"Mode: `Tool-Calling Agent` | Tools used: `{len(res.get('tool_calls', []))}` | "
                            f"Model: `{res['model']}`"
                        )
                    else:
                        res = _api_request(
                            "POST",
                            "/api/v1/rag/query",
                            json={
                                "query": rag_query,
                                "session_id": st.session_state.active_session_id,
                                "top_k": int(rag_top_k),
                                "min_similarity": float(rag_min_sim),
                                "document_ids": selected_doc_ids or None,
                                "temperature": float(temperature),
                                "max_tokens": int(max_tokens),
                                "max_input_tokens": int(max_input_tokens),
                            },
                            timeout=90,
                        )
                        if not res["grounded"]:
                            st.warning("Insufficient matching evidence in uploaded documents.")
                        st.markdown(res["answer"])
                        render_citations(res.get("citations", []))
                        tokens = res["tokens"]
                        st.caption(
                            f"Grounded: `{res['grounded']}` | Citations: `{len(res.get('citations', []))}` | "
                            f"Model: `{res['model']}` | Input Tokens: `{tokens['estimated_input_tokens']}`"
                        )
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

with tab_reports:
    col_sum, col_rep = st.columns(2)

    with col_sum:
        st.subheader("AI Document Summarizer")
        sum_docs = st.multiselect(
            "Documents to Summarize (leave empty for all)",
            options=list(doc_options.keys()),
            format_func=lambda doc_id: doc_options[doc_id],
            key="sum_docs",
        )
        sum_level = st.radio(
            "Summary Detail Level",
            options=["short", "detailed"],
            format_func=lambda v: "Short (Executive Brief)" if v == "short" else "Detailed Breakdown",
            horizontal=True,
        )
        sum_focus = st.text_input(
            "Focus Instruction",
            value="Summarize the key themes, facts, and takeaways.",
        )
        if st.button("Generate Summary", type="primary", use_container_width=True):
            with st.spinner("Generating document summary..."):
                try:
                    res = _api_request(
                        "POST",
                        "/api/v1/reports/summarize",
                        json={
                            "document_ids": sum_docs or None,
                            "detail_level": sum_level,
                            "focus": sum_focus,
                            "temperature": float(temperature),
                            "max_tokens": int(max_tokens),
                            "max_input_tokens": int(max_input_tokens),
                        },
                        timeout=120,
                    )
                    st.session_state["last_summary"] = res
                except Exception as exc:
                    st.error(str(exc))

        if "last_summary" in st.session_state:
            s_res = st.session_state["last_summary"]
            st.markdown(s_res["summary"])
            render_citations(s_res.get("citations", []))
            st.download_button(
                "Download Summary (.md)",
                data=s_res["summary"],
                file_name=f"cognivault_summary_{s_res['detail_level']}.md",
                mime="text/markdown",
            )

    with col_rep:
        st.subheader("Professional Report Generator")
        rep_docs = st.multiselect(
            "Source Documents for Report (leave empty for all)",
            options=list(doc_options.keys()),
            format_func=lambda doc_id: doc_options[doc_id],
            key="rep_docs",
        )
        rep_objective = st.text_area(
            "Report Objective / Topic",
            height=90,
            placeholder="e.g., Prepare an executive risk and readiness report based on our Q4 policy documents.",
        )
        if st.button("Generate Enterprise Report", type="primary", use_container_width=True):
            if not rep_objective.strip():
                st.warning("Enter a report objective first.")
            else:
                with st.spinner("Synthesizing structured report..."):
                    try:
                        res = _api_request(
                            "POST",
                            "/api/v1/reports/generate",
                            json={
                                "objective": rep_objective,
                                "document_ids": rep_docs or None,
                                "top_k": max(5, int(rag_top_k)),
                                "temperature": float(temperature),
                                "max_tokens": int(max_tokens),
                                "max_input_tokens": int(max_input_tokens),
                            },
                            timeout=120,
                        )
                        st.session_state["last_report"] = res
                    except Exception as exc:
                        st.error(str(exc))

        if "last_report" in st.session_state:
            r_res = st.session_state["last_report"]
            st.markdown(r_res["markdown"])
            render_citations(r_res.get("citations", []))
            with st.expander("View Report JSON", expanded=False):
                st.json(r_res["report"])
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download Report (.md)",
                    data=r_res["markdown"],
                    file_name="cognivault_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with d2:
                st.download_button(
                    "Download Report (.json)",
                    data=json.dumps(r_res["report"], indent=2),
                    file_name="cognivault_report.json",
                    mime="application/json",
                    use_container_width=True,
                )

with tab_kb:
    col_upload, col_docs = st.columns([1, 1.3])

    with col_upload:
        st.subheader("Upload & Index Documents")
        uploaded_files = st.file_uploader(
            "Select PDF, DOCX, or TXT files",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            chunk_size = st.number_input(
                "Chunk Size (chars)", min_value=200, max_value=4000, value=800, step=100
            )
        with c2:
            chunk_overlap = st.number_input(
                "Chunk Overlap (chars)", min_value=0, max_value=1000, value=150, step=50
            )

        if st.button("Ingest Uploaded Files", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please select at least one PDF, DOCX, or TXT file.")
            elif chunk_overlap >= chunk_size:
                st.error("Chunk overlap must be smaller than chunk size.")
            else:
                for up_file in uploaded_files:
                    with st.spinner(f"Parsing, chunking, and embedding `{up_file.name}`..."):
                        try:
                            res = _api_request(
                                "POST",
                                "/api/v1/documents/upload",
                                params={
                                    "chunk_size": int(chunk_size),
                                    "chunk_overlap": int(chunk_overlap),
                                },
                                files={
                                    "file": (
                                        up_file.name,
                                        up_file.getvalue(),
                                        up_file.type or "application/octet-stream",
                                    )
                                },
                                timeout=180,
                            )
                            if res.get("duplicate_detected"):
                                st.info(res["message"])
                            else:
                                st.success(res["message"])
                        except Exception as exc:
                            st.error(f"Failed `{up_file.name}`: {exc}")

    with col_docs:
        st.subheader("Indexed Documents")
        latest_docs = fetch_documents()
        if not latest_docs:
            st.info("No documents indexed yet. Upload PDF, DOCX, or TXT files on the left.")
        else:
            for doc in latest_docs:
                with st.expander(
                    f"📄 {doc['filename']} — {doc['chunk_count']} chunks ({doc['file_type'].upper()})"
                ):
                    st.caption(
                        f"ID: `{doc['id']}` | Pages: `{doc['page_count']}` | "
                        f"Size: `{doc['file_size_bytes']}` bytes | Model: `{doc['embedding_model']}`"
                    )
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Inspect Chunks", key=f"inspect_{doc['id']}"):
                            try:
                                chunks = _api_request(
                                    "GET", f"/api/v1/documents/{doc['id']}/chunks", timeout=15
                                )
                                st.session_state[f"chunks_{doc['id']}"] = chunks
                            except Exception as exc:
                                st.error(str(exc))
                    with b2:
                        if st.button("Delete Document", key=f"del_{doc['id']}"):
                            try:
                                _api_request("DELETE", f"/api/v1/documents/{doc['id']}", timeout=15)
                                st.session_state.pop(f"chunks_{doc['id']}", None)
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))

                    saved_chunks = st.session_state.get(f"chunks_{doc['id']}")
                    if saved_chunks:
                        for ch in saved_chunks[:10]:
                            st.markdown(
                                f"**Chunk {ch['chunk_index']}** "
                                f"(Page {ch.get('page_number') or '-'}, {ch['token_count']} tokens)"
                            )
                            st.text(ch["content"][:500])
                        if len(saved_chunks) > 10:
                            st.caption(f"Showing first 10 of {len(saved_chunks)} chunks.")

    st.divider()
    st.subheader("Semantic Vector Search Preview (pgvector)")
    sc1, sc2 = st.columns([3, 1])
    with sc1:
        search_query = st.text_input(
            "Search Query",
            placeholder="Search across your uploaded documents by meaning...",
        )
    with sc2:
        top_k_preview = st.number_input("Top K", min_value=1, max_value=20, value=5, step=1)

    if st.button("Search Knowledge Base"):
        if not search_query.strip():
            st.warning("Enter a search query first.")
        else:
            with st.spinner("Embedding query & searching pgvector..."):
                try:
                    search_res = _api_request(
                        "POST",
                        "/api/v1/documents/search",
                        json={"query": search_query, "top_k": int(top_k_preview)},
                        timeout=60,
                    )
                    hits = search_res.get("results", [])
                    if not hits:
                        st.info("No matching chunks found. Upload a document first.")
                    for idx, hit in enumerate(hits, start=1):
                        st.markdown(
                            f"**#{idx} `{hit['filename']}`** "
                            f"(Page {hit.get('page_number') or '-'}, Chunk {hit['chunk_index']}) — "
                            f"Similarity: `{hit['similarity_score']:.4f}`"
                        )
                        st.info(hit["content"])
                except Exception as exc:
                    st.error(str(exc))

with tab_templates:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    col_tpl, col_ctx = st.columns([1, 2])
    with col_tpl:
        selected_tpl = st.selectbox(
            "Task Template",
            options=list(template_map.keys()),
            format_func=lambda name: template_map[name]["label"],
        )
        st.caption(template_map[selected_tpl]["description"])
        if st.button("Clear Template Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    with col_ctx:
        reference_context = st.text_area(
            "Reference Context (optional manual context for prompt templates)",
            height=130,
            placeholder="Paste meeting notes, policy text, or document excerpts here...",
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    prompt = st.chat_input("Run a prompt template task...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Running prompt template via FastAPI..."):
                try:
                    result = _api_request(
                        "POST",
                        "/api/v1/llm/generate",
                        json={
                            "template_name": selected_tpl,
                            "user_input": prompt,
                            "context": reference_context,
                            "temperature": temperature,
                            "max_tokens": int(max_tokens),
                            "max_input_tokens": int(max_input_tokens),
                        },
                        timeout=60,
                    )
                    reply = result["reply"]
                    tokens = result["tokens"]
                    trunc_note = (
                        " | Context truncated to fit budget"
                        if tokens.get("context_truncated")
                        else ""
                    )
                    meta = (
                        f"Template: `{result['template_name']}` | Model: `{result['model']}` | "
                        f"Temp: `{result['temperature']}` | Est. Input Tokens: `{tokens['estimated_input_tokens']}` | "
                        f"Usage: `{tokens.get('llm_usage', {})}`{trunc_note}"
                    )
                    st.markdown(reply)
                    st.caption(meta)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": reply, "meta": meta}
                    )
                except Exception as exc:
                    st.error(str(exc))

with tab_structured:
    st.subheader("Generate Validated JSON Output")
    schema_choice = st.selectbox("Target JSON Schema", options=schema_names)
    structured_task = st.text_input(
        "Extraction Instruction",
        value="Analyze the provided material and populate every relevant field.",
    )
    structured_context = st.text_area(
        "Source Content for Extraction",
        height=220,
        placeholder="Paste an article, report, transcript, or policy snippet to convert into validated JSON...",
    )

    if st.button("Generate Structured JSON", type="primary"):
        if not structured_context.strip():
            st.warning("Please provide source content before generating structured output.")
        else:
            with st.spinner(f"Generating `{schema_choice}` JSON..."):
                try:
                    res = _api_request(
                        "POST",
                        "/api/v1/llm/structured",
                        json={
                            "schema_name": schema_choice,
                            "user_input": structured_task,
                            "context": structured_context,
                            "temperature": temperature,
                            "max_tokens": int(max_tokens),
                            "max_input_tokens": int(max_input_tokens),
                        },
                        timeout=60,
                    )
                    tokens = res["tokens"]
                    st.success(
                        f"Validated `{res['schema_name']}` JSON generated "
                        f"(Input tokens: {tokens['estimated_input_tokens']})"
                    )
                    if tokens.get("context_truncated"):
                        st.warning(
                            f"Context was truncated from {tokens['context_original_tokens']} "
                            f"to {tokens['context_final_tokens']} tokens."
                        )
                    st.json(res["data"])
                    st.download_button(
                        label="Download JSON",
                        data=json.dumps(res["data"], indent=2),
                        file_name=f"{schema_choice}_output.json",
                        mime="application/json",
                    )
                except Exception as exc:
                    st.error(str(exc))

with tab_eval:
    st.subheader("RAG Grounding & Quality Evaluation")
    st.caption(
        "Run deterministic citation/keyword metrics plus optional Gemini LLM-as-a-Judge scoring."
    )
    eval_query = st.text_input(
        "Test Question",
        placeholder="e.g., What are the key security requirements or travel reimbursement limits?",
    )
    eval_keywords_raw = st.text_input(
        "Expected Keywords (comma-separated, optional)",
        placeholder="e.g., encryption, MFA, 250",
    )
    run_judge = st.checkbox("Run Gemini LLM-as-a-Judge (Faithfulness, Relevance, Citation Accuracy)", value=True)

    if st.button("Evaluate RAG Pipeline", type="primary"):
        if not eval_query.strip():
            st.warning("Enter a test question first.")
        else:
            expected_kws = [k.strip() for k in eval_keywords_raw.split(",") if k.strip()]
            with st.spinner("Running RAG and computing evaluation metrics..."):
                try:
                    ev = _api_request(
                        "POST",
                        "/api/v1/evaluate/rag",
                        json={
                            "query": eval_query,
                            "expected_keywords": expected_kws,
                            "run_llm_judge": run_judge,
                            "top_k": int(rag_top_k),
                            "min_similarity": float(rag_min_sim),
                        },
                        timeout=120,
                    )
                    det = ev["deterministic"]
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Retrieved Sources", det["retrieved_count"])
                    m2.metric("Avg Similarity", f"{det['avg_similarity']:.3f}")
                    m3.metric("Citation Coverage", f"{det['citation_coverage'] * 100:.0f}%")
                    m4.metric("Invalid Citations", len(det["invalid_citation_ids"]))

                    if det.get("keyword_recall_answer") is not None:
                        k1, k2 = st.columns(2)
                        k1.metric("Keyword Recall (Context)", f"{det['keyword_recall_context'] * 100:.0f}%")
                        k2.metric("Keyword Recall (Answer)", f"{det['keyword_recall_answer'] * 100:.0f}%")

                    if ev.get("judge"):
                        j = ev["judge"]
                        j1, j2, j3 = st.columns(3)
                        j1.metric("Faithfulness (1–5)", j["faithfulness_score"])
                        j2.metric("Relevance (1–5)", j["relevance_score"])
                        j3.metric("Citation Accuracy (1–5)", j["citation_accuracy_score"])
                        st.info(f"**Judge Reasoning:** {j['reasoning']}")

                    st.markdown("**Generated Answer:**")
                    st.markdown(ev["answer"])
                    render_citations(ev.get("citations", []))
                except Exception as exc:
                    st.error(str(exc))
