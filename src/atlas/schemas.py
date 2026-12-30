from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _validate_relative_app_path(path: str) -> str:
    raw = path.strip()
    if not raw:
        raise ValueError("File path must not be empty")
    if raw.startswith(("/", "\\")):
        raise ValueError(f"Absolute paths are not allowed: {path}")
    normalized = raw.replace("\\", "/")
    if len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha():
        raise ValueError(f"Absolute drive paths are not allowed: {path}")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    normalized = normalized.strip("/")
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if not parts:
        raise ValueError(f"Invalid relative file path: {path}")
    if any(part == ".." for part in parts):
        raise ValueError(f"Parent traversal '..' is not allowed: {path}")
    if parts[0] in {".git", ".github"}:
        raise ValueError(f"Writing inside {parts[0]} is not allowed: {path}")
    return "/".join(parts)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class WorkspaceBuildResult(StrictModel):
    """Contract for agentic workspace harnesses that edit files directly on disk."""

    summary: str = Field(min_length=1)
    harness: str = Field(min_length=1)
    harness_version: str | None = None
    model: str = Field(min_length=1)
    app_dir: str = Field(min_length=1)
    stack: Literal["python", "node", "typescript", "go", "dbt", "mixed", "other"] = "other"
    created_files: list[str] = Field(default_factory=list)
    modified_files: list[str] = Field(default_factory=list)
    deleted_files: list[str] = Field(default_factory=list)
    files_snapshot: list[str] = Field(default_factory=list)
    exit_code: int = 0
    run_instructions: str = ""
    available_skills: list[str] = Field(default_factory=list)
    used_skills: list[str] = Field(default_factory=list)
    skills_mode: Literal["progressive", "injected"] | None = None

    @field_validator("created_files", "modified_files", "deleted_files", "files_snapshot")
    @classmethod
    def validate_relative_paths(cls, values: list[str]) -> list[str]:
        return [_validate_relative_app_path(v) for v in values]


class CheckResult(StrictModel):
    name: str = Field(min_length=1)
    command: str = Field(min_length=1)
    passed: bool
    exit_code: int
    duration_ms: float = 0.0
    stdout: str = ""
    stderr: str = ""


CostSource = Literal["reported", "estimated", "subscription", "local_free", "unavailable"]
AuthMode = Literal["subscription", "oauth_token", "api_key", "cached_login", "local", "unknown"]


class ModelCallRecord(BaseModel):
    role: str = "unknown"
    requested_model: str = ""
    used_model: str = ""
    harness: str | None = None
    harness_version: str | None = None
    auth_mode: AuthMode | None = None
    attempts: int = 1
    elapsed_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    # Prompt tokens written to the provider's prompt cache (Anthropic
    # `cache_creation_input_tokens`). `cached_tokens` above is the cache-read side.
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    # Time to the full response for this call, when the caller measured it separately
    # from `elapsed_ms` (which also covers retries and fallbacks).
    response_latency_ms: float | None = None
    cost_usd: float | None = None
    cost_source: CostSource = "unavailable"
    # What the call would cost at pay-per-token API prices: the real bill when there is one,
    # the harness's own figure (Claude Code), or tokens x a price list. None when unknown.
    api_cost_usd: float | None = None
    api_cost_source: str | None = None
    usage_reported: bool = False
    timestamp: str | None = None
    # Set when the provider returned a response Atlas could not use (empty, or cut off at
    # max_tokens). The call is usually still billed, so its tokens are counted.
    error: str | None = None


class UsageBucket(StrictModel):
    name: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    total_tokens: int
    cost_usd: float | None = None
    api_cost_usd: float | None = None
    elapsed_ms: float = 0.0
    cache_write_tokens: int = 0


class TokenUsageSummary(StrictModel):
    total_calls: int
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    total_tokens: int
    cost_usd: float | None = None
    elapsed_ms: float = 0.0
    cache_write_tokens: int = 0
    unreported_usage_calls: int = 0
    unpriced_calls: int = 0
    failed_calls: int = 0
    # API-equivalent estimate across all calls (see ModelCallRecord.api_cost_usd).
    api_cost_usd: float | None = None
    api_unestimated_calls: int = 0
    by_stage: list[UsageBucket] = Field(default_factory=list)
    by_model: list[UsageBucket] = Field(default_factory=list)
    calls: list[ModelCallRecord] = Field(default_factory=list)
