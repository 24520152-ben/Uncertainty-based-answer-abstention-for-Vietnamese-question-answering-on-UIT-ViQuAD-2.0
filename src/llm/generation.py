"""Generate independent question shards on separate CUDA GPUs."""

import csv
from collections.abc import Sequence
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path

from src.data.schemas import Example
from src.data.service import DATASET_REVISION, load_split, select_examples
from src.llm.config import SamplingConfig
from src.llm.service import QwenGenerator


def _generate_shard(
    examples: list[tuple[int, Example]],
    config: SamplingConfig,
    device: str,
    output: Path,
    columns: list[str],
) -> None:
    """Load one model and write a question shard on its assigned GPU.

    Args:
        examples: Original dataset indices paired with selected examples.
        config: Shared sampling settings.
        device: CUDA device holding this worker's model.
        output: CSV file for this shard.
        columns: CSV header shared by all workers.
    """
    generator = QwenGenerator(config, device)
    with output.open("w", encoding="utf-8-sig", newline="") as saved:
        writer = csv.writer(saved)
        writer.writerow(columns)
        for progress, (index, example) in enumerate(examples, 1):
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
            print(
                f"[{device}] Saved {progress}/{len(examples)}: {example.id}", flush=True
            )


def generate_answers(
    split: str,
    output: Path,
    config: SamplingConfig,
    *,
    limit: int | None = None,
    devices: Sequence[str] = ("cuda:0", "cuda:1"),
    revision: str = DATASET_REVISION,
) -> None:
    """Select passages, generate in parallel, and merge one output CSV.

    Args:
        split: Source split; use train for calibration.
        output: CSV file to create or overwrite.
        config: Shared sampling settings and selection seed.
        limit: Question budget for whole passage groups; None selects the split.
        devices: Distinct CUDA devices, one model and process per device.
        revision: Hugging Face dataset revision.

    Raises:
        ValueError: Selection size or devices are invalid.
        RuntimeError: A worker fails or its output IDs are inconsistent.
    """
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("Provide at least one device without duplicates")
    if any(not device.startswith("cuda:") for device in devices):
        raise ValueError("Devices must use explicit CUDA indices, e.g. cuda:0")
    examples = load_split(split, revision=revision)
    selected = (
        select_examples(examples, limit, config.seed) if limit is not None else examples
    )
    if len(selected) < len(devices):
        raise ValueError("There must be at least one selected question per device")
    ids = {example.id for example in selected}
    indexed = [
        (index, example) for index, example in enumerate(examples) if example.id in ids
    ]
    print(
        f"Selected {len(selected)} {split} questions in "
        f"{len({example.passage for example in selected})} passages; "
        f"unanswerable={sum(example.is_impossible is True for example in selected)}; "
        f"seed={config.seed}",
        flush=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["id", "baseline"] + [
        f"{condition}_{i + 1}"
        for condition in ("a0", "ap")
        for i in range(config.samples)
    ]
    if len(devices) == 1:
        _generate_shard(indexed, config, devices[0], output, columns)
        return

    parts = [
        output.with_name(f"{output.stem}.gpu-{i}.csv") for i in range(len(devices))
    ]
    context = get_context("spawn")
    jobs = []
    try:
        for i, device in enumerate(devices):
            job = context.Process(
                target=_generate_shard,
                args=(indexed[i :: len(devices)], config, device, parts[i], columns),
            )
            job.start()
            jobs.append(job)
        pending = {job.sentinel: job for job in jobs}
        while pending:
            for sentinel in wait(pending):
                job = pending.pop(sentinel)
                job.join()
                if job.exitcode != 0:
                    raise RuntimeError(
                        f"GPU worker failed with exit code {job.exitcode}"
                    )
    finally:
        for job in jobs:
            if job.is_alive():
                job.terminate()
            job.join()

    rows = {}
    for part in parts:
        with part.open(encoding="utf-8-sig", newline="") as saved:
            for row in csv.DictReader(saved):
                if row["id"] in rows:
                    raise RuntimeError(f"Duplicate output ID: {row['id']}")
                rows[row["id"]] = row
    if set(rows) != ids:
        raise RuntimeError("GPU outputs do not match the selected question IDs")
    with output.open("w", encoding="utf-8-sig", newline="") as saved:
        writer = csv.DictWriter(saved, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows[example.id] for example in selected)
    for part in parts:
        part.unlink()
    print(f"Saved {len(selected)} questions to {output}", flush=True)
