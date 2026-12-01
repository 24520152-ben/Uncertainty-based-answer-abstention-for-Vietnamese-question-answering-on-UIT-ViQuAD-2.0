"""Inspect UIT-ViQuAD data and sample Qwen answers."""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from src.data import service as data_service
from src.data.schemas import Split


def main(argv: Sequence[str] | None = None) -> int:
    """Inspect data or generate answers for an experiment.

    Args:
        argv: CLI arguments; None reads sys.argv.

    Returns:
        Zero on success, one for data or generation errors; argument errors exit two.
    """
    parser = argparse.ArgumentParser(
        prog="viquad", description="UIT-ViQuAD abstention experiments"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser(
        "inspect", help="Load Hugging Face data and print split statistics"
    )
    inspect.add_argument("--split", nargs="+", choices=list(Split), default=list(Split))
    inspect.add_argument("--revision", default=data_service.DATASET_REVISION)
    generate = commands.add_parser(
        "generate", help="Save Qwen baseline and sampled answers to CSV"
    )
    generate.add_argument("--split", choices=list(Split), default=Split.TRAIN)
    generate.add_argument("--output", type=Path, required=True, help="Output CSV file")
    generate.add_argument(
        "--limit", type=int, help="Question budget; keep whole passages"
    )
    generate.add_argument("--samples", type=int, default=8)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--max-new-tokens", type=int, default=512)
    generate.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    generate.add_argument(
        "--part", type=int, default=1, help="Session part, starting at 1"
    )
    generate.add_argument("--parts", type=int, default=1, help="Total session parts")
    generate.add_argument("--revision", default=data_service.DATASET_REVISION)
    args = parser.parse_args(argv)
    if args.command == "inspect" and len(set(args.split)) != len(args.split):
        parser.error("split names must not repeat")
    try:
        if args.command == "generate":
            from src.llm.config import SamplingConfig
            from src.llm.generation import generate_answers

            config = SamplingConfig(args.samples, args.seed, args.max_new_tokens)
            generate_answers(
                args.split,
                args.output,
                config,
                limit=args.limit,
                devices=args.devices,
                part=args.part,
                parts=args.parts,
                revision=args.revision,
            )
            return 0
        report = {}
        for split in args.split:
            examples = data_service.load_split(split, revision=args.revision)
            labels = Counter(example.is_impossible for example in examples)
            report[split] = {
                "total": len(examples),
                "answerable": labels[False],
                "unanswerable": labels[True],
                "unlabeled": labels[None],
            }
    except ModuleNotFoundError as exc:
        print(
            f"error: {exc}. Install model dependencies: uv sync --locked --extra llm",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
