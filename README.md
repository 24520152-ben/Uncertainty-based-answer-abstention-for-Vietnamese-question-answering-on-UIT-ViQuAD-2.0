# Vietnamese QA Abstention

Experiments on answering or abstaining (`NO_ANSWER`) in Vietnamese question
answering using [UIT-ViQuAD 2.0](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0).
The code supports dataset inspection, LLM answer generation, and CUT/CAUT calibration.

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
  --output artifacts/qwen3-14b/train-calibration.csv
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

1. Upload [generate_calibration_data.ipynb](scripts/generate_calibration_data.ipynb) to Kaggle.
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

## Calibrate thresholds

Open [scripts/calibrate.ipynb](scripts/calibrate.ipynb) on a laptop
and select the project's `.venv` kernel after `uv sync --locked`. Run all cells,
with `INPUT_CSV` set to the saved CSV path. It displays EM/F1, refusal
counts, and thresholds for Baseline, Voting, CUT, and CAUT. No GPU, model
generation, or analysis files are needed.

Voting groups answers by NFC, lowercase, and whitespace normalization; tied or
invalid candidates are refused. Scoring additionally removes punctuation and uses
whitespace tokens. CUT/CAUT share the contextual samples. Threshold search tests
observed scores and a refuse-all option; CAUT searches lambda from 0 to 3 by 0.1.
F1 ties prefer smaller lambda, then smaller threshold. Scores are not clipped.

These are calibration scores on the input train questions. Freeze the chosen
settings before evaluating on validation.

## Evaluate validation

Run [generate_validation.ipynb](scripts/generate_validation.ipynb) on Kaggle with
**GPU T4 x2** and **Internet** enabled. Use **Save Version > Save & Run All**.
Run four separate sessions, setting `PART` to 1, 2, 3, then 4. Each session uses
both GPUs for 953 or 954 questions, with the same model, N=8, and sampling settings
used for train calibration. The four parts cover all 3,814 validation questions
without overlap. Seeds retain their original dataset indices across sessions.
Each session saves `/kaggle/working/artifacts/qwen3-14b/validation-part-{PART}.csv`.

Download all four CSVs to `artifacts/qwen3-14b/`, then run
[evaluate.ipynb](scripts/evaluate.ipynb) locally with the project's `.venv` kernel.
It scores all saved validation questions using frozen CUT/CAUT settings and does
not tune on validation. The notebook uses the thresholds from the 999-question
train run: CUT=0.625, CAUT=0.475, lambda=0.1. Update them only if train calibration
changes.

Model loading is adapted from the
[ViHSD attack generator](https://github.com/24520152-ben/LLM-Generated-Multi-Level-Adversarial-Attacks-on-Vietnamese-Hate-Speech-Detection/blob/main/src/vihsd_attack/attacks/generator.py).
