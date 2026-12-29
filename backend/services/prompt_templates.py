"""Reusable role-based and task-specific LangChain prompt templates."""

from dataclasses import dataclass

from langchain_core.prompts import ChatPromptTemplate


@dataclass(frozen=True)
class PromptTemplateSpec:
    """Definition and metadata for a task-specific prompt template."""

    name: str
    label: str
    description: str
    recommended_temperature: float
    system_prompt: str
    human_prompt: str

    def build(self) -> ChatPromptTemplate:
        """Build a LangChain ChatPromptTemplate for this task."""
        return ChatPromptTemplate.from_messages(
            [
                ("system", self.system_prompt),
                ("human", self.human_prompt),
            ]
        )


PROMPT_TEMPLATES: dict[str, PromptTemplateSpec] = {
    "qa": PromptTemplateSpec(
        name="qa",
        label="Document Q&A",
        description="Answer questions accurately using provided context and cite uncertainty clearly.",
        recommended_temperature=0.1,
        system_prompt=(
            "You are Cognivault AI, an Enterprise Knowledge Assistant. Answer the user's question clearly, "
            "concisely, and accurately. When reference context is provided, ground your answer "
            "in that context and explicitly state if the context does not contain enough information."
        ),
        human_prompt=(
            "Reference Context:\n{context}\n\n"
            "User Question:\n{input}"
        ),
    ),
    "summarize_short": PromptTemplateSpec(
        name="summarize_short",
        label="Executive Summary (Short)",
        description="Produce a concise 3-5 bullet executive brief from source material.",
        recommended_temperature=0.2,
        system_prompt=(
            "You are an executive analyst. Distill the provided content into a crisp, high-signal "
            "executive summary with a one-sentence overview followed by 3 to 5 key bullet points."
        ),
        human_prompt=(
            "Content to Summarize:\n{context}\n\n"
            "Additional Focus (optional):\n{input}"
        ),
    ),
    "summarize_detailed": PromptTemplateSpec(
        name="summarize_detailed",
        label="Detailed Summary",
        description="Generate a thorough section-by-section summary preserving key metrics and decisions.",
        recommended_temperature=0.2,
        system_prompt=(
            "You are a senior technical writer. Produce a comprehensive, well-structured summary "
            "organized by major themes. Preserve important facts, numbers, decisions, and caveats."
        ),
        human_prompt=(
            "Content to Summarize:\n{context}\n\n"
            "Additional Focus (optional):\n{input}"
        ),
    ),
    "extract_insights": PromptTemplateSpec(
        name="extract_insights",
        label="Key Insights & Action Items",
        description="Identify core findings, risks, and concrete next steps.",
        recommended_temperature=0.2,
        system_prompt=(
            "You are an operations and strategy advisor. Analyze the provided content and extract "
            "key insights, risks/gaps, and actionable next steps with clear ownership cues."
        ),
        human_prompt=(
            "Source Material:\n{context}\n\n"
            "Specific Question or Focus:\n{input}"
        ),
    ),
    "report": PromptTemplateSpec(
        name="report",
        label="Professional Report",
        description="Draft a polished markdown report with executive summary, findings, and recommendations.",
        recommended_temperature=0.3,
        system_prompt=(
            "You are a management consultant drafting an enterprise-ready report. Structure the "
            "output with clear headings: Title, Executive Summary, Key Findings, Risk Assessment, "
            "and Strategic Recommendations."
        ),
        human_prompt=(
            "Source Material:\n{context}\n\n"
            "Report Objective / Topic:\n{input}"
        ),
    ),
}


def get_prompt_template(name: str) -> PromptTemplateSpec:
    """Retrieve a prompt template spec by name or raise KeyError."""
    if name not in PROMPT_TEMPLATES:
        available = ", ".join(sorted(PROMPT_TEMPLATES))
        raise KeyError(f"Unknown prompt template '{name}'. Available: {available}")
    return PROMPT_TEMPLATES[name]


def list_prompt_templates() -> list[dict[str, object]]:
    """Return serializable metadata for all registered prompt templates."""
    return [
        {
            "name": spec.name,
            "label": spec.label,
            "description": spec.description,
            "recommended_temperature": spec.recommended_temperature,
        }
        for spec in PROMPT_TEMPLATES.values()
    ]
