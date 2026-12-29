"""Token counting and context-window budgeting utilities."""

from dataclasses import dataclass

try:
    import tiktoken
except ImportError:  # pragma: no cover - fallback when tiktoken is unavailable
    tiktoken = None


@dataclass
class TokenBudgetResult:
    """Result of fitting text within an input token budget."""

    text: str
    original_tokens: int
    final_tokens: int
    truncated: bool


def _get_encoding():
    """Return a tiktoken encoding if available, otherwise None."""
    if tiktoken is None:
        return None
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """Estimate token count using tiktoken with a deterministic char fallback."""
    if not text:
        return 0
    encoding = _get_encoding()
    if encoding is not None:
        return len(encoding.encode(text))
    return max(1, (len(text) + 3) // 4)


def fit_text_to_token_budget(text: str, max_tokens: int) -> TokenBudgetResult:
    """Truncate text to stay within `max_tokens`, reporting original/final counts."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

    if not text:
        return TokenBudgetResult(
            text="",
            original_tokens=0,
            final_tokens=0,
            truncated=False,
        )

    encoding = _get_encoding()
    if encoding is not None:
        tokens = encoding.encode(text)
        original_tokens = len(tokens)
        if original_tokens <= max_tokens:
            return TokenBudgetResult(
                text=text,
                original_tokens=original_tokens,
                final_tokens=original_tokens,
                truncated=False,
            )
        truncated_text = encoding.decode(tokens[:max_tokens])
        return TokenBudgetResult(
            text=truncated_text,
            original_tokens=original_tokens,
            final_tokens=max_tokens,
            truncated=True,
        )

    original_tokens = count_tokens(text)
    if original_tokens <= max_tokens:
        return TokenBudgetResult(
            text=text,
            original_tokens=original_tokens,
            final_tokens=original_tokens,
            truncated=False,
        )

    char_limit = max_tokens * 4
    truncated_text = text[:char_limit]
    return TokenBudgetResult(
        text=truncated_text,
        original_tokens=original_tokens,
        final_tokens=count_tokens(truncated_text),
        truncated=True,
    )
