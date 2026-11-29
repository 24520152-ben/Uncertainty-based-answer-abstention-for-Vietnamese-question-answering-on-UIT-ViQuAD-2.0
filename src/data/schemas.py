"""Records used by the reading-comprehension pipeline."""

from dataclasses import dataclass
from enum import StrEnum


class Split(StrEnum):
    """Source split names."""

    TRAIN = "train"
    DEV = "dev"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class Example:
    """QA sample; None answers and labels mean the sample is unlabeled."""

    id: str
    question: str
    passage: str
    answers: tuple[str, ...] | None
    is_impossible: bool | None
