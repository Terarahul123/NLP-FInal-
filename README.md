# Multilingual NER baselines (WikiAnn EN/JA)

Lightweight baselines for a course project: train monolingual NER models on WikiAnn English and Japanese, report entity-level precision/recall/F1, and print dataset stats.

## Setup
- Python 3.8+ recommended; activate a virtual environment:
  ```bash
  python -m venv .venv
  # Windows
  .venv\Scripts\Activate.ps1
  # macOS/Linux
  source .venv/bin/activate
  ```
- Install deps (includes Japanese tokenizer extras):
  ```bash
  pip install -r requirements.txt
  # or
  pip install "transformers[torch]" datasets seqeval accelerate fugashi unidic-lite
  ```

## Run baselines
- Train + evaluate EN (bert-base-cased) and JA (cl-tohoku/bert-base-japanese-v3; falls back to bert-base-multilingual-cased if needed):
  ```bash
  python -m src.run_baselines
  ```
- Console output includes:
  - Dataset stats (split sizes + train label distribution) for EN/JA.
  - Test metrics (precision/recall/F1) for each model.
  - Summary lines:
    ```
    EN (bert-base-cased): F1 = 0.xx
    JA (cl-tohoku/bert-base-japanese-v3 or bert-base-multilingual-cased): F1 = 0.yy
    ```
- Checkpoints/logs are saved under `outputs/en-bert-base/` and `outputs/ja-bert-base/`.

## Project layout
- `src/data_utils.py`: WikiAnn loading, dataset stats, tokenization + label alignment.
- `src/metrics.py`: seqeval-based entity precision/recall/F1 wrapper for Trainer.
- `src/training.py`: Trainer setup for token classification.
- `src/run_baselines.py`: end-to-end driver for EN/JA baselines.
- `src/run_multilingual.py`: EN-only runs for bert-base, mBERT, and XLM-R (for zero-/few-shot starting points).
- `outputs/`: default location for checkpoints (created on first run).

## Tips / extensions
- Speedup for quick sanity checks: uncomment a `select(range(N))` slice in `run_baselines.py` to subsample training data.
- To try other models (e.g., `bert-base-multilingual-cased`, `xlm-roberta-base`), swap `en_model_name` / `ja_model_name` in `run_baselines.py`.
- Zero-shot or cross-lingual experiments can reuse `train_ner_model` by passing an encoded dataset in the target language only.

## Multilingual EN runs (mBERT / XLM-R)
- Train EN-only bert-base, mBERT, and XLM-R in one go:
  ```bash
  python -m src.run_multilingual
  ```
- Quick check with dataset caps (env vars):
  - `FAST_DEV_RUN=1` enables capping.
  - `FAST_DEV_TRAIN` (default 1000) controls how many train examples to keep.
  - `FAST_DEV_EVAL` (default 500) controls how many eval/test examples to keep.
- Example (PowerShell):
  ```bash
  $env:FAST_DEV_RUN = "1"; $env:FAST_DEV_TRAIN = "200"; $env:FAST_DEV_EVAL = "100"; python -m src.run_multilingual
  ```
- Example (`cmd.exe` one-liner):
  ```bash
  cmd /c "set FAST_DEV_RUN=1&& set FAST_DEV_TRAIN=200&& set FAST_DEV_EVAL=100&& python -m src.run_multilingual"
  ```
- Outputs: checkpoints under `outputs/en-bert-base`, `outputs/en-mbert`, `outputs/en-xlm-roberta` plus summary files `outputs/multilingual_en_results.csv` and `.json`.

## Cross-lingual EN -> JA (zero-shot + few-shot)
- Prereq: run the EN multilingual script above so `outputs/en-mbert` and `outputs/en-xlm-roberta` exist.
- Run zero-shot EN->JA evaluation and few-shot curves (N in {100, 500, 1000}):
  ```bash
  python -m src.run_crosslingual
  ```
- Quick run with caps (PowerShell):
  ```bash
  $env:FAST_DEV_RUN="1"; $env:FAST_DEV_TRAIN="2000"; $env:FAST_DEV_EVAL="500"; python -m src.run_crosslingual
  ```
- Quick run with caps (`cmd.exe` one-liner):
  ```bash
  cmd /c "set FAST_DEV_RUN=1&& set FAST_DEV_TRAIN=2000&& set FAST_DEV_EVAL=500&& python -m src.run_crosslingual"
  ```
- Outputs: zero-shot + few-shot metrics in `outputs/crosslingual_ja_results.csv` and `.json`, plus per-run checkpoints under `outputs/ja-en-mbert-fewshot-*` and `outputs/ja-en-xlm-roberta-fewshot-*`.
