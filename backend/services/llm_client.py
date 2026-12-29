"""LLM client wrapper using OpenAI-compatible endpoints (Gemini API by default)."""

import json
import re
from dataclasses import dataclass
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from backend.core.config import Settings, get_settings
from backend.schemas.llm import STRUCTURED_SCHEMAS, TokenStats
from backend.services.prompt_templates import get_prompt_template
from backend.services.token_manager import count_tokens, fit_text_to_token_budget

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass
class LLMResponse:
    """Normalized LLM output including model and token metadata."""

    content: str
    model: str
    temperature: float
    usage: dict[str, Any]
    token_stats: TokenStats | None = None


@dataclass
class StructuredLLMResponse:
    """Normalized structured JSON output validated by a Pydantic schema."""

    schema_name: str
    model: str
    temperature: float
    data: dict[str, Any]
    token_stats: TokenStats


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM API key or settings are missing/invalid."""


def build_chat_model(
    settings: Settings | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> ChatOpenAI:
    """Instantiate a LangChain ChatOpenAI client targeting the configured API."""
    cfg = settings or get_settings()
    if not cfg.is_llm_configured:
        raise LLMConfigurationError(
            "LLM_API_KEY is not configured. Set your Gemini API key in .env."
        )

    return ChatOpenAI(
        api_key=cfg.llm_api_key,
        base_url=cfg.llm_base_url,
        model=cfg.llm_model,
        temperature=cfg.llm_temperature if temperature is None else temperature,
        max_tokens=cfg.llm_max_tokens if max_tokens is None else max_tokens,
    )


def _prepare_prompt_inputs(
    user_input: str,
    context: str,
    max_input_tokens: int | None,
    cfg: Settings,
) -> tuple[str, TokenStats]:
    """Fit context into the remaining token budget after accounting for user input."""
    total_budget = max_input_tokens or cfg.llm_max_input_tokens
    user_tokens = count_tokens(user_input)
    # Reserve space for system prompt overhead while keeping at least 128 tokens for context.
    context_budget = max(128, total_budget - user_tokens - 150)

    context_text = context.strip() if context else ""
    if context_text:
        budget_res = fit_text_to_token_budget(context_text, context_budget)
        fitted_context = budget_res.text
        orig_tokens = budget_res.original_tokens
        final_tokens = budget_res.final_tokens
        truncated = budget_res.truncated
    else:
        fitted_context = "No additional reference context provided."
        orig_tokens = 0
        final_tokens = 0
        truncated = False

    stats = TokenStats(
        estimated_input_tokens=user_tokens + final_tokens,
        context_original_tokens=orig_tokens,
        context_final_tokens=final_tokens,
        context_truncated=truncated,
        llm_usage={},
    )
    return fitted_context, stats


def generate_chat_reply(
    user_message: str,
    system_prompt: str = "You are a helpful enterprise knowledge assistant.",
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> LLMResponse:
    """Send a prompt to the configured LLM and return normalized text + usage."""
    cfg = get_settings()
    resolved_temp = cfg.llm_temperature if temperature is None else temperature
    model = build_chat_model(
        settings=cfg,
        temperature=resolved_temp,
        max_tokens=max_tokens,
    )
    ai_msg = model.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message),
        ]
    )
    usage = dict(getattr(ai_msg, "usage_metadata", None) or {})
    return LLMResponse(
        content=str(ai_msg.content),
        model=cfg.llm_model,
        temperature=resolved_temp,
        usage=usage,
    )


def generate_with_template(
    template_name: str,
    user_input: str,
    context: str = "",
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_input_tokens: int | None = None,
) -> LLMResponse:
    """Execute a named prompt template with token budgeting and temperature control."""
    cfg = get_settings()
    spec = get_prompt_template(template_name)
    resolved_temp = spec.recommended_temperature if temperature is None else temperature

    fitted_context, token_stats = _prepare_prompt_inputs(
        user_input=user_input,
        context=context,
        max_input_tokens=max_input_tokens,
        cfg=cfg,
    )

    model = build_chat_model(
        settings=cfg,
        temperature=resolved_temp,
        max_tokens=max_tokens,
    )
    chain = spec.build() | model
    ai_msg = chain.invoke({"context": fitted_context, "input": user_input})

    usage = dict(getattr(ai_msg, "usage_metadata", None) or {})
    token_stats.llm_usage = usage
    return LLMResponse(
        content=str(ai_msg.content),
        model=cfg.llm_model,
        temperature=resolved_temp,
        usage=usage,
        token_stats=token_stats,
    )


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown ```json ... ``` wrappers from model output."""
    cleaned = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return cleaned


def _invoke_structured_fallback(
    model: ChatOpenAI,
    schema: type[TModel],
    context: str,
    user_input: str,
) -> tuple[TModel, dict[str, Any]]:
    """Fallback JSON-prompt parser if native structured output is unsupported."""
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Return ONLY a valid JSON object matching this JSON Schema. "
                "Do not include markdown fences or explanatory prose.\n\n{schema_json}",
            ),
            (
                "human",
                "Context:\n{context}\n\nTask:\n{input}",
            ),
        ]
    )
    ai_msg = (prompt | model).invoke(
        {"schema_json": schema_json, "context": context, "input": user_input}
    )
    raw_json = _strip_json_fences(str(ai_msg.content))
    parsed = schema.model_validate_json(raw_json)
    usage = dict(getattr(ai_msg, "usage_metadata", None) or {})
    return parsed, usage


def generate_structured_output(
    schema_name: str,
    context: str,
    user_input: str = "Analyze the provided material and populate every relevant field.",
    temperature: float | None = 0.1,
    max_tokens: int | None = None,
    max_input_tokens: int | None = None,
) -> StructuredLLMResponse:
    """Generate Pydantic-validated JSON output for a registered schema."""
    if schema_name not in STRUCTURED_SCHEMAS:
        available = ", ".join(sorted(STRUCTURED_SCHEMAS))
        raise KeyError(f"Unknown schema '{schema_name}'. Available: {available}")

    cfg = get_settings()
    schema = STRUCTURED_SCHEMAS[schema_name]
    resolved_temp = 0.1 if temperature is None else temperature

    fitted_context, token_stats = _prepare_prompt_inputs(
        user_input=user_input,
        context=context,
        max_input_tokens=max_input_tokens,
        cfg=cfg,
    )

    model = build_chat_model(
        settings=cfg,
        temperature=resolved_temp,
        max_tokens=max_tokens,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an enterprise data extraction assistant. Populate the structured "
                "response accurately based only on the provided context.",
            ),
            ("human", "Context:\n{context}\n\nTask:\n{input}"),
        ]
    )

    usage: dict[str, Any] = {}
    try:
        structured_model = model.with_structured_output(schema, include_raw=True)
        raw_result = (prompt | structured_model).invoke(
            {"context": fitted_context, "input": user_input}
        )
        parsed = raw_result.get("parsed")
        raw_msg = raw_result.get("raw")
        if raw_msg is not None:
            usage = dict(getattr(raw_msg, "usage_metadata", None) or {})
        if parsed is None:
            parsing_error = raw_result.get("parsing_error")
            raise ValueError(f"Structured output parsing failed: {parsing_error}")
    except (ValueError, TypeError, NotImplementedError):
        parsed, usage = _invoke_structured_fallback(
            model=model,
            schema=schema,
            context=fitted_context,
            user_input=user_input,
        )

    token_stats.llm_usage = usage
    return StructuredLLMResponse(
        schema_name=schema_name,
        model=cfg.llm_model,
        temperature=resolved_temp,
        data=parsed.model_dump(),
        token_stats=token_stats,
    )
