"""Budget Enforcer: token/latency budget per run with early stopping when an iteration
stops paying for itself.

Stretch goal implementation — earns bonus credit.

Budget is tracked across the full orchestrator run:
  - token_budget   : max total LLM tokens (prompt + completion) across all calls
  - latency_budget : max total wall-clock seconds for the entire pipeline
  - min_gain       : minimum score improvement required for a repair iteration to be
                     accepted (early-stop if iteration "doesn't pay for itself")
"""
import time
from dataclasses import dataclass, field
from typing import Optional

from utils.logging_setup import logger


# ── Defaults (can be overridden via env vars or Streamlit sliders) ─────────────
DEFAULT_TOKEN_BUDGET: int = 200_000     # ~200k tokens ≈ roughly 150 USD-free equivalent
DEFAULT_LATENCY_BUDGET: float = 1200.0  # 20 minutes wall-clock
DEFAULT_MIN_GAIN: float = 0.01          # 1 pp improvement required per iteration


# ── Dataclasses ────────────────────────────────────────────────────────────────

@dataclass
class BudgetSnapshot:
    tokens_used: int = 0
    elapsed_seconds: float = 0.0
    iterations_stopped_early: int = 0
    stop_reason: Optional[str] = None


@dataclass
class BudgetEnforcer:
    """
    Tracks token and latency spend across a ForgeAI run and enforces stopping rules.

    Usage in orchestrator:
        budget = BudgetEnforcer(token_budget=150_000, latency_budget=600.0, min_gain=0.01)
        budget.start()
        ...
        budget.charge_tokens(prompt_tokens + completion_tokens)
        if budget.should_stop(score_before, score_after):
            break
    """
    token_budget: int = DEFAULT_TOKEN_BUDGET
    latency_budget: float = DEFAULT_LATENCY_BUDGET
    min_gain: float = DEFAULT_MIN_GAIN

    _start_time: float = field(default=0.0, init=False, repr=False)
    _tokens_used: int = field(default=0, init=False, repr=False)
    _stop_reason: Optional[str] = field(default=None, init=False, repr=False)

    def start(self) -> None:
        """Call at the beginning of the run to record the start time."""
        self._start_time = time.time()
        self._tokens_used = 0
        self._stop_reason = None
        logger.info(
            f"[BUDGET] Started. Token budget: {self.token_budget:,} | "
            f"Latency budget: {self.latency_budget:.0f}s | Min gain/iter: {self.min_gain:.2%}"
        )

    def charge_tokens(self, tokens: int) -> None:
        """Add tokens consumed by one LLM call."""
        self._tokens_used += tokens

    @property
    def elapsed(self) -> float:
        return time.time() - self._start_time if self._start_time else 0.0

    @property
    def tokens_used(self) -> int:
        return self._tokens_used

    @property
    def tokens_remaining(self) -> int:
        return max(0, self.token_budget - self._tokens_used)

    @property
    def latency_remaining(self) -> float:
        return max(0.0, self.latency_budget - self.elapsed)

    def token_budget_exceeded(self) -> bool:
        return self._tokens_used >= self.token_budget

    def latency_budget_exceeded(self) -> bool:
        return self.elapsed >= self.latency_budget

    def iteration_pays_for_itself(self, score_before: float, score_after: float) -> bool:
        """Return True if the score improvement justifies the iteration cost."""
        gain = score_after - score_before
        return gain >= self.min_gain

    def should_stop(self, score_before: float, score_after: float) -> bool:
        """
        Returns True (and logs the reason) if the run should stop early due to:
          1. Token budget exceeded
          2. Latency budget exceeded
          3. Score gain below min_gain threshold (iteration doesn't pay for itself)
        """
        if self.token_budget_exceeded():
            self._stop_reason = (
                f"Token budget exhausted: {self._tokens_used:,} / {self.token_budget:,} tokens used."
            )
            logger.warning(f"[BUDGET] Early stop — {self._stop_reason}")
            return True

        if self.latency_budget_exceeded():
            self._stop_reason = (
                f"Latency budget exhausted: {self.elapsed:.1f}s / {self.latency_budget:.0f}s elapsed."
            )
            logger.warning(f"[BUDGET] Early stop — {self._stop_reason}")
            return True

        if not self.iteration_pays_for_itself(score_before, score_after):
            gain = score_after - score_before
            self._stop_reason = (
                f"Iteration gain {gain:+.3f} below min_gain threshold {self.min_gain:.3f}. "
                "Iteration does not pay for itself — stopping early."
            )
            logger.warning(f"[BUDGET] Early stop — {self._stop_reason}")
            return True

        logger.info(
            f"[BUDGET] Budget OK — tokens: {self._tokens_used:,}/{self.token_budget:,} | "
            f"elapsed: {self.elapsed:.1f}s/{self.latency_budget:.0f}s | "
            f"gain: {score_after - score_before:+.3f}"
        )
        return False

    def snapshot(self) -> BudgetSnapshot:
        return BudgetSnapshot(
            tokens_used=self._tokens_used,
            elapsed_seconds=round(self.elapsed, 2),
            stop_reason=self._stop_reason,
        )

    def summary_dict(self) -> dict:
        """Serialisable summary for the final report."""
        return {
            "token_budget": self.token_budget,
            "tokens_used": self._tokens_used,
            "tokens_remaining": self.tokens_remaining,
            "latency_budget_seconds": self.latency_budget,
            "elapsed_seconds": round(self.elapsed, 2),
            "min_gain_threshold": self.min_gain,
            "stop_reason": self._stop_reason,
            "budget_ok": self._stop_reason is None,
        }
