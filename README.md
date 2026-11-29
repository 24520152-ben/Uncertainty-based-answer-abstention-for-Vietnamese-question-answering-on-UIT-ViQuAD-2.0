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

Requires a CUDA GPU. The model is
[Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B), loaded with 4-bit NF4,
FP16 compute, and thinking disabled. Prompts are in Vietnamese.

```bash
uv sync --locked --extra llm
uv run --no-sync python -m src.main generate \
  --split dev --limit 20 --samples 8 \
  --output artifacts/dev-pilot.csv
```

Each question produces one passage-grounded baseline, N answers without the
passage, and N answers with the passage. With N=8, this is 17 generations per
question. Omit `--limit` to process the full split. Each run overwrites its CSV.

## Run on Kaggle

1. Upload [generate_answers.ipynb](scripts/generate_answers.ipynb) to Kaggle.
2. Enable **GPU and Internet**.
3. Select **Save Version > Save & Run All**.

The notebook clones the repository and installs dependencies with uv. It defaults
to 20 dev questions with N=8; edit `GENERATION_OPTIONS` to change these settings.
The CSV is saved to `/kaggle/working/artifacts/qwen3-14b/dev-pilot.csv` and appears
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
