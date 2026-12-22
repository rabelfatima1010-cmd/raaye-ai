# Raaye AI

**Customer feedback intelligence for Pakistani businesses: understands Urdu script, Roman Urdu and English.**

> *Raaye (رائے) means "opinion" in Urdu.*

Most Pakistani customers don't write reviews in English. They write *"khana acha tha lekin delivery bohat late thi"*. Global sentiment APIs handle this badly. Raaye AI is a fine-tuned multilingual model and dashboard that tells a business what customers feel, about which part of the business, and what they're complaining about.

## What it does

| Capability | Status |
|---|---|
| Sentiment (negative / neutral / positive) for Urdu script and Roman Urdu | 🟢 Fine-tuned HingRoBERTa, 0.710 macro-F1 |
| English | 🟡 7.5k English tweets added; baseline 0.593 macro-F1, transformer run pending |
| Roman Urdu spelling normalization (`nhi / nai / nahin → nahi`) | 🟢 Done |
| Aspect-based sentiment (food, delivery, price, staff, quality…) | ⚪ Planned |
| Complaint categorization (late delivery, refund, rude staff, defect…) | ⚪ Planned |
| REST API (FastAPI on Hugging Face Spaces) | ⚪ Planned |
| Business dashboard (Next.js on Vercel) | ⚪ Planned |

## Results

The table below is **v1** (Urdu and Roman Urdu only). v2 adds English; its baseline numbers are in [reports/RESULTS.md](reports/RESULTS.md) and the transformer run is pending.

Same 2,041 held-out test sentences for every model. The model was picked on a separate validation split, and the test split was used once.

| Model | Trained parameters | Test macro-F1 | Roman Urdu | Urdu script |
|---|---|---|---|---|
| Majority class (floor) | n/a | 0.194 | | |
| XLM-RoBERTa + LoRA | 0.53% | 0.660 | 0.656 | 0.694 |
| XLM-RoBERTa, full fine-tuning | 100% | 0.668 | | |
| TF-IDF + Logistic Regression | n/a | 0.674 | 0.674 | 0.648 |
| **HingRoBERTa, full fine-tuning** | 100% | **0.710** | **0.706** | **0.775** |

**The takeaway: pretraining data mattered more than how many parameters we trained.** XLM-RoBERTa and HingRoBERTa have the same architecture and size. Fully fine-tuning XLM-R barely moved it and it never beat the TF-IDF baseline. HingRoBERTa, which is XLM-R further pretrained on Hinglish (Roman-script Hindi-English, very close to spoken Urdu), beat the baseline by 3.6 points overall and 12.7 points on Urdu script, and improved negative-review detection from 0.646 to 0.713 F1.

Full breakdown, per-class scores and limits: [reports/RESULTS.md](reports/RESULTS.md).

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
  finetune.py    transformer fine-tuning (HingRoBERTa by default; LoRA optional)
  metrics.py     one scoring function shared by every model
scripts/
  prepare_data.py   download + clean + split  ->  data/processed/
  train_baseline.py train, select on validation, report on test  ->  reports/
  finetune.py       fine-tune the transformer  ->  models/<run>/, reports/<run>.md
  predict.py        try the baseline on your own sentences
notebooks/
  finetune_kaggle.ipynb   one-click GPU training on Kaggle's free tier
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
2. On Kaggle: **Create → New Notebook → File → Import Notebook → GitHub**, and pick `notebooks/finetune_kaggle.ipynb` from this repo.
3. In the right panel, set **Accelerator: GPU T4 x2** and **Internet: On**.
4. **Run All** (about 15 minutes). Keep the tab open: Kaggle restarts sessions that look idle, which deletes their files. If you fork the repo, change `REPO_URL` in the first code cell.
5. Download `raaye_results.zip` from the Output panel and copy its `reports/` folder into the repo.

Locally with a GPU: `pip install -e ".[train]"`, then `python scripts/finetune.py`. `python scripts/finetune.py --help` shows how to run the XLM-R, LoRA and raw-text comparisons.

**Why HingRoBERTa?** It keeps XLM-RoBERTa's knowledge of Urdu script and adds Roman-script Hindi/Urdu from Hinglish pretraining, which matches how Pakistani customers actually write. **Why not LoRA?** LoRA trained only 0.53% of the weights and couldn't adapt XLM-R enough for Roman Urdu. Full fine-tuning of the 278M-parameter model still takes only about 8 minutes on a free T4.

## Data

| Source | Rows after cleaning | Labels | Script |
|---|---|---|---|
| [Roman Urdu Data Set](https://huggingface.co/datasets/community-datasets/roman_urdu) (UCI Machine Learning Repository) | 19,433 | neg / neu / pos | Roman Urdu |
| [Urdu_sentiment](https://huggingface.co/datasets/sepidmnorozy/Urdu_sentiment) | 976 | neg / pos | Urdu |
| [TweetEval sentiment](https://huggingface.co/datasets/cardiffnlp/tweet_eval) (balanced sample, 2,500 per class) | 7,499 | neg / neu / pos | English |

Cleaning normalizes text, removes texts shorter than 3 characters, drops exact duplicates and drops texts that appear with **conflicting labels**. Each source is split 80/10/10 separately, so adding a dataset never changes another source's test set. The Urdu_sentiment and TweetEval licenses are not clearly stated: check them before commercial use.

## Roadmap

1. ~~Data pipeline, normalization, classical baselines~~
2. ~~Fine-tune transformers on Kaggle: HingRoBERTa beats the baseline (0.710 vs 0.674)~~
3. English: data and baseline done; HingRoBERTa run pending. Then compare with a zero-shot LLM
4. LLM-assisted labeling for aspects and complaint categories, with a human-checked sample
5. Multi-task model: sentiment + aspects + categories
6. ONNX export + int8 quantization; FastAPI service on Hugging Face Spaces
7. Next.js dashboard on Vercel: upload reviews, trends, top complaints

## Author

**Rabel Fatima** · AI Engineer (AI Agents, RAG & Automation)

[Portfolio](https://rabel-fatima.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/rabelfatima/) · [GitHub](https://github.com/rabelfatima1010-cmd)

## License

MIT
