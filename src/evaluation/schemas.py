"""Records used to calibrate abstention thresholds."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Prediction:
    """One CSV row with raw baseline and sampled answers."""

    id: str
    baseline: str
    a0: tuple[str, ...]
    ap: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AnswerStats:
    """Uncertainties and the valid contextual candidate, if one exists."""

    u0: float
    up: float
    candidate: str | None


@dataclass(frozen=True, slots=True)
class MethodResult:
    """Metrics and optional threshold/lambda; EM/F1 are percentages."""

    method: str
    em: float
    f1: float
    correct_refusals: int
    false_refusals: int
    threshold: float | None = None
    weight: float | None = None
