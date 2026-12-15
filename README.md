# Raaye AI

**Customer feedback intelligence for Pakistani businesses: understands Urdu, Roman Urdu and English, including all three mixed in one sentence.**

> *Raaye (رائے) means "opinion" in Urdu.*

Most Pakistani customers don't write reviews in English. They write *"khana acha tha lekin delivery bohat late thi"*. Global sentiment APIs handle this badly. Raaye AI is a fine-tuned multilingual model and dashboard that tells a business what customers feel, about which part of the business, and what they're complaining about.

## What it does

| Capability | Status |
|---|---|
| Sentiment (negative / neutral / positive) for Urdu, Roman Urdu and English | 🟡 Baseline done; XLM-RoBERTa LoRA pipeline ready to train on Kaggle |
| Roman Urdu spelling normalization (`nhi / nai / nahin → nahi`) | 🟢 Done |
| Aspect-based sentiment (food, delivery, price, staff, quality…) | ⚪ Planned |
| Complaint categorization (late delivery, refund, rude staff, defect…) | ⚪ Planned |
| REST API (FastAPI on Hugging Face Spaces) | ⚪ Planned |
| Business dashboard (Next.js on Vercel) | ⚪ Planned |

## Results so far

Test set: 2,041 held-out sentences (Roman Urdu + Urdu script). Model chosen on a separate validation split. The test split is used once.

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Majority class (floor) | 0.194 | 0.412 |
| TF-IDF + Logistic Regression, raw text | 0.671 | 0.675 |
| **TF-IDF + Logistic Regression, normalized text** | **0.674** | **0.678** |
| Fine-tuned XLM-RoBERTa (LoRA) | *training on Kaggle* | |
| Zero-shot LLM | *coming next* | |

Full per-class and per-source numbers are in [reports/baseline.md](reports/baseline.md).

## Architecture (target)

```
Next.js dashboard (Vercel)  ──►  FastAPI + ONNX model (Hugging Face Spaces)  ──►  Supabase (Postgres)
                                        ▲
                     fine-tuned on Kaggle GPU, model on Hugging Face Hub
```

The whole stack runs on free tiers. The model API lives on Hugging Face Spaces because transformer models are too large for Vercel's serverless functions.

## Project layout

```
src/raaye/
  normalize.py   Urdu + Roman Urdu text normalization and script detection
  data.py        dataset loaders, cleaning, deduplication, stratified splits
  labels.py      shared label schema
  baseline.py    TF-IDF baselines
  finetune.py    XLM-RoBERTa fine-tuning (LoRA or full), reports vs. baseline
  metrics.py     one scoring function shared by every model
scripts/
  prepare_data.py   download + clean + split  ->  data/processed/
  train_baseline.py train, select on validation, report on test  ->  reports/
  finetune.py       fine-tune the transformer  ->  models/<run>/, reports/<run>.md
  predict.py        try the baseline on your own sentences
notebooks/
  finetune_xlmr_kaggle.ipynb   one-click GPU training on Kaggle's free tier
tests/              unit tests
```

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

python scripts/prepare_data.py
python scripts/train_baseline.py
python scripts/predict.py "khana bohat acha tha" "delivery bohat late thi"
pytest
```

### Fine-tuning the transformer (free GPU on Kaggle)

1. Push this repo to GitHub.
2. On Kaggle: **Create → New Notebook → File → Import Notebook**, and upload `notebooks/finetune_xlmr_kaggle.ipynb`.
3. In the right panel, set **Accelerator: GPU T4 x2** and **Internet: On**.
4. **Run All**. (If you fork the repo, change `REPO_URL` in the first code cell.)
5. Download `raaye_results.zip` from the Output panel and copy its `reports/` folder into the repo.

Locally with a GPU: `pip install -e ".[train]"`, then `python scripts/finetune.py`. Run `python scripts/finetune.py --help` for full fine-tuning and the raw-text ablation.

**Why XLM-RoBERTa?** It was pretrained on 100 languages, including Urdu, so it starts with knowledge of the language instead of learning it from 16k sentences. **Why LoRA?** It trains about 1% of the weights. That fits easily on a free T4, and the result is a small adapter file instead of a 1 GB checkpoint.

## Data

| Source | Rows after cleaning | Labels | Script |
|---|---|---|---|
| [Roman Urdu Data Set](https://huggingface.co/datasets/community-datasets/roman_urdu) (UCI Machine Learning Repository) | 19,433 | neg / neu / pos | Roman Urdu |
| [Urdu_sentiment](https://huggingface.co/datasets/sepidmnorozy/Urdu_sentiment) | 976 | neg / pos | Urdu |

Cleaning normalizes text, removes texts shorter than 3 characters, drops exact duplicates and drops texts that appear with **conflicting labels** (61 rows of label noise). Check each dataset's page for its license before commercial use.

## Roadmap

1. ~~Data pipeline, normalization, classical baselines~~
2. Fine-tune XLM-RoBERTa with LoRA on Kaggle (pipeline done; results pending), then compare with a zero-shot LLM
3. LLM-assisted labeling for aspects and complaint categories, with a human-checked sample
4. Multi-task model: sentiment + aspects + categories
5. ONNX export + int8 quantization; FastAPI service on Hugging Face Spaces
6. Next.js dashboard on Vercel: upload reviews, trends, top complaints

## License

MIT
