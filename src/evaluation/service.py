"""Calibrate on train and score validation without calling the model."""

import csv
import string
import unicodedata
from collections import Counter
from collections.abc import Sequence
from itertools import groupby
from math import fsum
from pathlib import Path

from src.data.schemas import Example
from src.data.service import DATASET_REVISION, load_split
from src.evaluation.schemas import AnswerStats, MethodResult, Prediction

NO_ANSWER = "NO_ANSWER"


def normalize_answer(answer: str) -> str:
    """Apply NFC, lowercase, and whitespace normalization for voting."""
    return " ".join(unicodedata.normalize("NFC", answer).lower().split())


def answer_stats(a0: Sequence[str], ap: Sequence[str]) -> AnswerStats:
    """Compute agreement uncertainty and select a contextual candidate.

    Args:
        a0: Raw answers without the passage.
        ap: Raw answers with the passage, using the same sample count.

    Returns:
        U0, Up, and the first raw answer in a unique winning non-refusal group.
        Invalid candidates are None.

    Raises:
        ValueError: Sample counts differ or N is less than two.
    """
    if len(a0) != len(ap) or len(ap) < 2:
        raise ValueError("Both conditions require the same sample count, N >= 2")
    counts0 = Counter(map(normalize_answer, a0))
    countsp = Counter(map(normalize_answer, ap))
    u0 = 1 - max(counts0.values()) / len(a0)
    up = 1 - max(countsp.values()) / len(ap)
    options = countsp.copy()
    options.pop("", None)
    refusals = options.pop(NO_ANSWER.lower(), 0)
    winners = options.most_common(2)
    candidate = None
    if winners:
        answer, count = winners[0]
        if count > refusals and (len(winners) == 1 or count > winners[1][1]):
            candidate = next(raw for raw in ap if normalize_answer(raw) == answer)
    return AnswerStats(u0, up, candidate)


def _score_text(text: str) -> str:
    """Remove punctuation after voting normalization for EM and token F1."""
    return " ".join(
        "".join(
            char
            for char in normalize_answer(text)
            if char not in string.punctuation
            and not unicodedata.category(char).startswith("P")
        ).split()
    )


def score_answer(prediction: str, answers: Sequence[str]) -> tuple[float, float]:
    """Compute the best EM and whitespace-token F1 over gold answers.

    Args:
        prediction: Raw answer; NO_ANSWER maps to empty text.
        answers: Gold answer texts; empty means the question is unanswerable.

    Returns:
        EM and F1 in [0, 1], with empty/empty receiving one.
    """
    prediction = "" if normalize_answer(prediction) == NO_ANSWER.lower() else prediction
    prediction = _score_text(prediction)
    tokens = prediction.split()
    counts = Counter(tokens)
    em, f1 = 0.0, 0.0
    for answer in answers or ("",):
        answer = _score_text(answer)
        gold_tokens = answer.split()
        overlap = sum((counts & Counter(gold_tokens)).values())
        value = (
            2 * overlap / (len(tokens) + len(gold_tokens))
            if tokens and gold_tokens
            else float(tokens == gold_tokens)
        )
        em, f1 = max(em, float(prediction == answer)), max(f1, value)
    return em, f1


def _read_predictions(path: Path) -> list[Prediction]:
    """Read paired a0/ap columns and reject missing or duplicate question IDs."""
    with path.open(encoding="utf-8-sig", newline="") as saved:
        reader = csv.DictReader(saved)
        fields = reader.fieldnames or []
        n = sum(field.startswith("a0_") for field in fields)
        a0 = [f"a0_{i}" for i in range(1, n + 1)]
        ap = [f"ap_{i}" for i in range(1, n + 1)]
        if (
            n < 2
            or sum(field.startswith("ap_") for field in fields) != n
            or not {"id", "baseline", *a0, *ap}.issubset(fields)
        ):
            raise ValueError(
                "CSV requires id, baseline, and paired a0_1..N/ap_1..N columns (N >= 2)"
            )
        predictions = [
            Prediction(
                row["id"],
                row["baseline"],
                tuple(row[key] for key in a0),
                tuple(row[key] for key in ap),
            )
            for row in reader
        ]
    if not predictions or len({row.id for row in predictions}) != len(predictions):
        raise ValueError("CSV must contain questions with unique IDs")
    return predictions


def _best_threshold(
    score_gains: list[tuple[float, float]], refusal_score: float
) -> tuple[float, float]:
    """Sweep whole score groups; F1 ties keep the smaller threshold."""
    total = best = refusal_score
    threshold = float("-inf")
    for score, group in groupby(sorted(score_gains), key=lambda pair: pair[0]):
        total += fsum(gain for _, gain in group)
        if total > best + 1e-12:
            best, threshold = total, score
    return threshold, best


def _evaluate(
    method: str,
    predictions: Sequence[str],
    examples: Sequence[Example],
    threshold: float | None = None,
    weight: float | None = None,
) -> MethodResult:
    """Summarize reading-comprehension scores and refusal counts."""
    scores = [
        score_answer(prediction, example.answers or ())
        for prediction, example in zip(predictions, examples)
    ]
    abstains = [
        normalize_answer(prediction) in {"", NO_ANSWER.lower()}
        for prediction in predictions
    ]
    return MethodResult(
        method,
        100 * fsum(em for em, _ in scores) / len(scores),
        100 * fsum(f1 for _, f1 in scores) / len(scores),
        sum(
            abstain and example.is_impossible
            for abstain, example in zip(abstains, examples)
        ),
        sum(
            abstain and not example.is_impossible
            for abstain, example in zip(abstains, examples)
        ),
        threshold,
        weight,
    )


def _compare(
    predictions: Sequence[Prediction],
    examples: Sequence[Example],
    stats: Sequence[AnswerStats],
    cut_threshold: float,
    caut_threshold: float,
    weight: float,
) -> list[MethodResult]:
    """Score all four methods using fixed thresholds and lambda."""

    def decide(stat: AnswerStats, threshold: float, weight: float) -> str:
        score = stat.up + weight * (stat.up - stat.u0)
        return (
            stat.candidate
            if stat.candidate is not None and score <= threshold
            else NO_ANSWER
        )

    return [
        _evaluate("Baseline", [row.baseline for row in predictions], examples),
        _evaluate("Voting", [stat.candidate or NO_ANSWER for stat in stats], examples),
        _evaluate(
            "CUT",
            [decide(stat, cut_threshold, 0.0) for stat in stats],
            examples,
            cut_threshold,
            0.0,
        ),
        _evaluate(
            "CAUT",
            [decide(stat, caut_threshold, weight) for stat in stats],
            examples,
            caut_threshold,
            weight,
        ),
    ]


def calibrate_csv(
    path: Path, *, revision: str = DATASET_REVISION
) -> list[MethodResult]:
    """Score saved train predictions and tune thresholds on those same questions.

    Args:
        path: CSV containing baseline and paired sampled answers.
        revision: Dataset snapshot used to generate the CSV.

    Returns:
        Baseline, Voting, CUT, and CAUT calibration results, not held-out scores.

    Raises:
        ValueError: CSV columns/IDs are invalid or an ID is absent from train.
    """
    predictions = _read_predictions(path)
    train = {example.id: example for example in load_split("train", revision=revision)}
    if any(row.id not in train for row in predictions):
        raise ValueError("CSV contains IDs absent from the selected train snapshot")
    examples = [train[row.id] for row in predictions]
    stats = [answer_stats(row.a0, row.ap) for row in predictions]
    candidates = [
        stat.candidate if stat.candidate is not None else NO_ANSWER for stat in stats
    ]
    gains = [
        score_answer(candidate, example.answers or ())[1] - float(example.is_impossible)
        for candidate, example in zip(candidates, examples)
    ]
    refusal_score = sum(example.is_impossible for example in examples)

    def search(weight: float) -> tuple[float, float]:
        return _best_threshold(
            [
                (stat.up + weight * (stat.up - stat.u0), gain)
                for stat, gain in zip(stats, gains)
                if stat.candidate is not None
            ],
            refusal_score,
        )

    cut_threshold, best = search(0.0)
    caut_threshold, weight = cut_threshold, 0.0
    for step in range(1, 31):
        value = step / 10
        threshold, score = search(value)
        if score > best + 1e-12:
            caut_threshold, weight, best = threshold, value, score

    return _compare(predictions, examples, stats, cut_threshold, caut_threshold, weight)


def evaluate_csv(
    paths: Sequence[Path],
    *,
    cut_threshold: float,
    caut_threshold: float,
    weight: float,
    revision: str = DATASET_REVISION,
) -> list[MethodResult]:
    """Score validation predictions using settings frozen on train.

    Args:
        paths: Session CSVs covering the full validation split exactly once.
        cut_threshold: CUT threshold selected on train.
        caut_threshold: CAUT threshold selected on train.
        weight: CAUT lambda selected on train.
        revision: Dataset snapshot used to generate the CSV.

    Returns:
        Baseline, Voting, CUT, and CAUT validation results without tuning.

    Raises:
        ValueError: CSV columns are invalid or validation IDs are missing/repeated.
    """
    predictions = [row for path in paths for row in _read_predictions(path)]
    dev = {example.id: example for example in load_split("dev", revision=revision)}
    if len(predictions) != len(dev) or {row.id for row in predictions} != set(dev):
        raise ValueError("Validation CSVs must cover every validation ID exactly once")
    examples = [dev[row.id] for row in predictions]
    stats = [answer_stats(row.a0, row.ap) for row in predictions]
    return _compare(predictions, examples, stats, cut_threshold, caut_threshold, weight)
