# Vietnamese QA Abstention

Experiments on answering or abstaining (`NO_ANSWER`) in Vietnamese question
answering using [UIT-ViQuAD 2.0](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0).
The current code supports dataset inspection and LLM answer generation.

## Setup

```bash
git clone https://github.com/24520152-ben/Uncertainty-based-answer-abstention-for-Vietnamese-question-answering-on-UIT-ViQuAD-2.0.git viquad-qa
cd viquad-qa
pip install uv
uv sync --locked
```

Uses Python 3.12. Internet access is required to download dependencies, data, and
model weights. The dataset and model are public; no HF token is required.

## Inspect data

```bash
uv run python -m src.main inspect --split train dev test
```

`dev` maps to the Hugging Face `validation` split. Test labels are unavailable in
this dataset snapshot, so test predictions cannot be scored with EM/F1.

## Generate answers

The default run uses two CUDA GPUs, with one model and process per GPU. The model is
[Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B), loaded with 4-bit NF4,
FP16 compute, and thinking disabled. Prompts are in Vietnamese.

```bash
uv sync --locked --extra llm
uv run --no-sync python -m src.main generate \
  --split train --limit 999 --samples 8 --devices cuda:0 cuda:1 \
  --output artifacts/train-calibration.csv
```

Each question produces one passage-grounded baseline, N answers without the
passage, and N answers with the passage. With N=8, this is 17 generations per
question. N=8 is a budget starting point, not a tuned optimum; the reference
[paper](https://arxiv.org/abs/2509.01476) uses N=16.

The maximum output length is 512 tokens per generation.

Passage groups are shuffled with seed 42 and selected within the question budget,
keeping all questions from each passage together. This run selects 999 train
questions; validation remains separate for final evaluation. Other limits may
select fewer questions to avoid splitting a passage. Omit `--limit` for the full
split, or use `--devices cuda:0` for one GPU. Each run overwrites its CSV.

Workers process different question shards and merge their CSVs in source order.
Seeds use original dataset indices, so changing the GPU count does not change
the seed assigned to a question. Temporary shard CSVs are removed after merging.

## Run on Kaggle

1. Upload [generate_answers.ipynb](scripts/generate_answers.ipynb) to Kaggle.
2. Select **GPU T4 x2** and enable **Internet**.
3. Select **Save Version > Save & Run All**.

The notebook clones the repository and installs dependencies with uv. It defaults
to 999 train questions, N=8, and two GPU workers; edit `GENERATION_OPTIONS` to change
these settings. The CSV is saved to
`/kaggle/working/artifacts/qwen3-14b/train-calibration.csv` and appears
in the saved run's Output tab.

## CSV output

Each row represents one question. Raw answers, including duplicates, are preserved.

| Columns | Content |
|---|---|
| `id` | Question ID in the dataset snapshot |
| `baseline` | One answer generated with the passage |
| `a0_1` ... `a0_N` | Answers generated without the passage |
| `ap_1` ... `ap_N` | Answers generated with the passage |

The CSV uses UTF-8 BOM; read it in Python with `encoding="utf-8-sig"`.
EM/F1 evaluation and CUT/CAUT threshold selection are not implemented yet.

Model loading is adapted from the
[ViHSD attack generator](https://github.com/24520152-ben/LLM-Generated-Multi-Level-Adversarial-Attacks-on-Vietnamese-Hate-Speech-Detection/blob/main/src/vihsd_attack/attacks/generator.py).
