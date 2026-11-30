"""Fixed Qwen checkpoint and sampling settings."""

from dataclasses import dataclass

MODEL = "Qwen/Qwen3-14B"
MODEL_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """Sampling settings; N=8 is a budget starting point, not a tuned optimum."""

    samples: int = 8
    seed: int = 42
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20

    def __post_init__(self) -> None:
        """Reject settings that prevent valid stochastic sampling."""
        if self.samples < 2 or not 0 <= self.seed < 2**32:
            raise ValueError("samples must be >= 2 and seed must be in [0, 2**32)")
        if self.max_new_tokens < 1 or self.temperature <= 0:
            raise ValueError("max_new_tokens and temperature must be positive")
        if not 0 < self.top_p <= 1 or self.top_k < 0:
            raise ValueError("top_p must be in (0, 1] and top_k must be >= 0")
