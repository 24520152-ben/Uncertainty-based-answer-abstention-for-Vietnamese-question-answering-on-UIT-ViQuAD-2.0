"""Load UIT-ViQuAD 2.0 from Hugging Face."""

from datasets import load_dataset

from src.data.schemas import Example, Split

DATASET_REVISION = "406f09a45cc106a8f7b7fd0c25078883fe58cb1f"


def load_split(
    split: Split | str, *, revision: str = DATASET_REVISION
) -> list[Example]:
    """Download or reuse a cached UIT-ViQuAD split.

    Args:
        split: Train, dev, or test; dev maps to Hugging Face validation.
        revision: Dataset commit, tag, or branch; defaults to a pinned commit.

    Returns:
        QA samples in source order, preserving text and Hugging Face IDs.

    Raises:
        ValueError: The split name, IDs, or labels are inconsistent.
    """
    split = Split(split)
    dataset = load_dataset(
        "taidng/UIT-ViQuAD2.0",
        split="validation" if split == Split.DEV else split.value,
        revision=revision,
    )
    examples, seen_ids = [], set()
    for row in dataset:
        id_ = row["id"]
        gold = row["answers"]
        answers = None if gold is None else tuple(gold["text"])
        # This mirror fills missing test labels with False; null gold is unlabeled.
        label = None if answers is None else row["is_impossible"]
        if label is None:
            if split != Split.TEST or answers is not None:
                raise ValueError(f"{id_}: missing labels or gold answers")
        else:
            if type(label) is not bool:
                raise ValueError(f"{id_}: is_impossible must be boolean")
            if label and answers:
                raise ValueError(f"{id_}: impossible questions must have empty answers")
            if not label and (not answers or any(not a.strip() for a in answers)):
                raise ValueError(
                    f"{id_}: answerable questions require gold answer text"
                )
        if id_ in seen_ids:
            raise ValueError(f"Duplicate id {id_!r} within {split}")
        seen_ids.add(id_)
        examples.append(Example(id_, row["question"], row["context"], answers, label))

    if not examples:
        raise ValueError(f"{split} has no questions")
    unlabeled = sum(example.is_impossible is None for example in examples)
    if 0 < unlabeled < len(examples):
        raise ValueError(f"{split} mixes labeled and unlabeled questions")
    return examples
