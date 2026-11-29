"""Save baseline, closed-book draws, and contextual draws for later evaluation."""

import csv
from pathlib import Path

from src.data.service import DATASET_REVISION, load_split
from src.llm.config import SamplingConfig
from src.llm.service import QwenGenerator


def generate_answers(
    split: str,
    output: Path,
    config: SamplingConfig,
    *,
    limit: int | None = None,
    device: str = "cuda:0",
    revision: str = DATASET_REVISION,
) -> None:
    """Generate baseline and sampled answers into one CSV row per question.

    Args:
        split: Dataset split; dev is recommended for the pilot.
        output: CSV file to create or overwrite.
        config: Number of draws, seed, and decoding settings.
        limit: First questions to process; None selects the full split.
        device: CUDA device for quantized inference.
        revision: Hugging Face dataset revision.

    Raises:
        ValueError: Limit is invalid.
        RuntimeError: Model generation fails; the current question is not saved.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    examples = load_split(split, revision=revision)[:limit]
    generator = QwenGenerator(config, device)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        f"{condition}_{i + 1}"
        for condition in ("a0", "ap")
        for i in range(config.samples)
    ]
    with output.open("w", encoding="utf-8-sig", newline="") as saved:
        writer = csv.writer(saved)
        writer.writerow(["id", "baseline", *columns])
        for index, example in enumerate(examples):
            base_seed = config.seed + index * (2 * config.samples + 1)
            baseline = generator.generate(
                example.question, example.passage, seed=base_seed % 2**32
            )
            a0 = [
                generator.generate(
                    example.question, None, seed=(base_seed + 1 + i) % 2**32
                )
                for i in range(config.samples)
            ]
            ap = [
                generator.generate(
                    example.question,
                    example.passage,
                    seed=(base_seed + 1 + config.samples + i) % 2**32,
                )
                for i in range(config.samples)
            ]
            writer.writerow([example.id, baseline, *a0, *ap])
            saved.flush()
            print(f"Saved {index + 1}/{len(examples)}: {example.id}", flush=True)
