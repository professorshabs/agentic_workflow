"""Per-call token, prompt-cache and latency metrics with a per-run budget cap (ADR 0002 A10)."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from atlas.engine.base import EngineModel


class BudgetExceededError(RuntimeError):
    """The run spent more than `max_budget_usd`."""

    def __init__(self, spent_usd: float, max_budget_usd: float) -> None:
        self.spent_usd = spent_usd
        self.max_budget_usd = max_budget_usd
        super().__init__(
            f"Run budget exceeded: spent ${spent_usd:.4f} of a ${max_budget_usd:.4f} cap."
        )


class EngineTokenUsage(EngineModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    response_latency_ms: float = 0.0
    cost_usd: float | None = None

    @classmethod
    def from_usage_metrics(
        cls, metrics: dict[str, Any], *, response_latency_ms: float = 0.0
    ) -> EngineTokenUsage:
        """Build from `telemetry.extract_usage_metrics` output (`cached_tokens` = cache reads)."""
        cost = metrics.get("cost_usd")
        return cls(
            prompt_tokens=int(metrics.get("prompt_tokens") or 0),
            completion_tokens=int(metrics.get("completion_tokens") or 0),
            cache_read_tokens=int(metrics.get("cached_tokens") or 0),
            cache_write_tokens=int(metrics.get("cache_write_tokens") or 0),
            response_latency_ms=float(response_latency_ms),
            cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
        )

    def as_call_record_fields(self) -> dict[str, Any]:
        """Fields for `ModelCallRecord`, which keeps the legacy name `cached_tokens`."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "response_latency_ms": self.response_latency_ms,
            "cost_usd": self.cost_usd,
        }


class RunMetrics(EngineModel):
    calls: list[EngineTokenUsage] = Field(default_factory=list)
    max_budget_usd: float | None = None

    def record(self, usage: EngineTokenUsage) -> None:
        self.calls.append(usage)

    @property
    def prompt_tokens(self) -> int:
        return sum(c.prompt_tokens for c in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum(c.completion_tokens for c in self.calls)

    @property
    def cache_read_tokens(self) -> int:
        return sum(c.cache_read_tokens for c in self.calls)

    @property
    def spent_usd(self) -> float:
        return round(sum(c.cost_usd or 0.0 for c in self.calls), 6)

    def cache_hit_ratio(self) -> float:
        """Share of prompt tokens served from the provider's prompt/KV cache."""
        return self.cache_read_tokens / max(1, self.prompt_tokens)

    def mean_latency_ms(self) -> float:
        if not self.calls:
            return 0.0
        return sum(c.response_latency_ms for c in self.calls) / len(self.calls)

    def check_budget(self) -> None:
        """Raise `BudgetExceededError` once spend passes the cap. No cap, no check."""
        if self.max_budget_usd is None:
            return
        spent = self.spent_usd
        if spent > self.max_budget_usd:
            raise BudgetExceededError(spent, self.max_budget_usd)


__all__ = ["BudgetExceededError", "EngineTokenUsage", "RunMetrics"]
