# Results: sentiment model comparison

## v2: with English (in progress)

Version 2 adds 7,499 English tweets (TweetEval sentiment, 2,500 per class) and splits each source separately, so the test sets differ from v1 and the numbers aren't directly comparable. Test set: 2,792 sentences (1,944 Roman Urdu, 750 English, 98 Urdu script).

| Model | Overall macro-F1 | Roman Urdu | English | Urdu script |
|---|---|---|---|---|
| Majority class | 0.187 | | | |
| TF-IDF + linear SVM (best on validation) | 0.654 | 0.672 | 0.593 | 0.653 |
| HingRoBERTa, full fine-tuning | *Kaggle run pending* | | | |

Text normalization adds 0.6 points to the baseline in v2 (0.648 without it).

## v1: Urdu and Roman Urdu only

All models were trained on the same 16,327 training sentences and scored once on the same 2,041 held-out test sentences (1,943 Roman Urdu, 98 Urdu script). The best epoch or configuration was picked on a separate 2,041-sentence validation split. Transformer runs used one Kaggle T4 GPU, fp16, batch 32, max length 128 and normalized text.

## Overall

| Model | Trained parameters | Test macro-F1 | Test accuracy | Best val macro-F1 | Train time |
|---|---|---|---|---|---|
| Majority class | n/a | 0.194 | 0.412 | n/a | n/a |
| XLM-RoBERTa base + LoRA (r=16, q/k/v) | 1.48M of 279.5M (0.53%) | 0.660 | 0.668 | 0.644 | 6.0 min |
| XLM-RoBERTa base, full fine-tuning | 278M (100%) | 0.668 | 0.673 | 0.663 | 9.5 min |
| TF-IDF (word + char n-grams) + Logistic Regression | n/a | 0.674 | 0.678 | 0.674 | ~10 s (CPU) |
| **HingRoBERTa, full fine-tuning** | 278M (100%) | **0.710** | **0.711** | **0.721** | 7.6 min |

## By source (test macro-F1)

| Model | Roman Urdu (1,943) | Urdu script (98) |
|---|---|---|
| TF-IDF + Logistic Regression | 0.674 | 0.648 |
| XLM-RoBERTa + LoRA | 0.656 | 0.694 |
| **HingRoBERTa, full fine-tuning** | **0.706** | **0.775** |

## By class (test F1)

| Model | Negative | Neutral | Positive |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.646 | 0.707 | 0.669 |
| XLM-RoBERTa + LoRA | 0.613 | 0.715 | 0.651 |
| **HingRoBERTa, full fine-tuning** | **0.713** | **0.725** | **0.691** |

## What we learned

1. **Pretraining data mattered more than how many parameters we trained.** XLM-RoBERTa and HingRoBERTa have the same architecture and the same 278M parameters. Full fine-tuning of XLM-R gained less than one point over LoRA and still didn't beat TF-IDF. HingRoBERTa, which is XLM-R further pretrained on Hinglish (Roman-script Hindi-English), beat the baseline by 3.6 points. Spoken Hindi and Urdu are very close, so it had already seen text like *"khana acha tha"*.
2. **A tuned TF-IDF baseline is hard to beat on Roman Urdu.** Character n-grams absorb spelling variation (`nahi / nhi / nai`), which is the main difficulty in Roman Urdu. Plain XLM-R couldn't beat it.
3. **Transformers help most on Urdu script** (+12.7 points for HingRoBERTa), where pretrained knowledge of the language counts for more than surface spelling patterns. Only 98 test sentences are in Urdu script, so that number is less certain than the Roman Urdu one.
4. **Negative sentiment improved most** (0.646 → 0.713 F1, with negative recall at 0.750). Negative reviews are the ones a business most needs to catch.
5. **Full fine-tuning overfits quickly.** HingRoBERTa's validation score peaked at epoch 3 while training loss kept falling. Early stopping kept the epoch-3 weights.

## Sample predictions (HingRoBERTa)

| Text | Prediction | Confidence |
|---|---|---|
| Khana bht zabardast tha, staff bhi acha tha | positive | 98% |
| delivery 2 ghante late thi, paise zaya ho gaye | negative | 97% |
| order kab tak aayega? | neutral | 93% |
| یہ سروس بہت بری ہے | negative | 98% |
| Product theek hai lekin price zyada hai | negative | 93% |

The TF-IDF baseline got the first four right with much lower confidence (56–94%). The last sentence is mixed: positive about the product, negative about the price. One label per sentence can't express that, which is why aspect-based sentiment is on the roadmap.

## Limits

- The UCI Roman Urdu labels are noisy (61 sentences in the raw data appear with conflicting labels), which caps every model's score.
- The Urdu-script set is small and has only positive/negative labels.
- There is no English test set yet, so English performance is not measured.
- Scores come from one run each with seed 42. HingRoBERTa was trained twice with the same settings and scored 0.707 and 0.710, so differences under about half a point are run-to-run noise.
- The table shows the second HingRoBERTa run, whose report file is `hingroberta_full.md`.

Per-run reports with confusion matrices: [baseline.md](baseline.md) and `<run_name>.md` files written by `scripts/finetune.py`.
