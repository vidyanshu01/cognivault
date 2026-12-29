"""Phase 2 LLM endpoints for prompt templates, token budgeting, and structured JSON."""

from fastapi import APIRouter, HTTPException, status

from backend.schemas.llm import (
    STRUCTURED_SCHEMAS,
    StructuredGenerateRequest,
    StructuredGenerateResponse,
    TemplateGenerateRequest,
    TemplateGenerateResponse,
)
from backend.services.llm_client import (
    LLMConfigurationError,
    generate_structured_output,
    generate_with_template,
)
from backend.services.prompt_templates import list_prompt_templates

router = APIRouter(prefix="/api/v1/llm", tags=["LLM"])


@router.get("/templates")
def get_templates() -> dict[str, object]:
    """List available prompt templates and structured JSON schemas."""
    return {
        "templates": list_prompt_templates(),
        "structured_schemas": [
            {
                "name": name,
                "fields": list(schema.model_fields.keys()),
            }
            for name, schema in STRUCTURED_SCHEMAS.items()
        ],
    }


@router.post("/generate", response_model=TemplateGenerateResponse)
def run_template_generation(payload: TemplateGenerateRequest) -> TemplateGenerateResponse:
    """Run a task-specific prompt template with token budget management."""
    try:
        result = generate_with_template(
            template_name=payload.template_name,
            user_input=payload.user_input,
            context=payload.context,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            max_input_tokens=payload.max_input_tokens,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM generation failed: {exc}",
        ) from exc

    assert result.token_stats is not None
    return TemplateGenerateResponse(
        template_name=payload.template_name,
        model=result.model,
        temperature=result.temperature,
        reply=result.content,
        tokens=result.token_stats,
    )


@router.post("/structured", response_model=StructuredGenerateResponse)
def run_structured_generation(
    payload: StructuredGenerateRequest,
) -> StructuredGenerateResponse:
    """Generate Pydantic-validated JSON output from provided context."""
    try:
        result = generate_structured_output(
            schema_name=payload.schema_name,
            context=payload.context,
            user_input=payload.user_input,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            max_input_tokens=payload.max_input_tokens,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Structured generation failed: {exc}",
        ) from exc

    return StructuredGenerateResponse(
        schema_name=result.schema_name,
        model=result.model,
        temperature=result.temperature,
        data=result.data,
        tokens=result.token_stats,
    )
