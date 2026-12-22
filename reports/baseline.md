# Baseline results

TF-IDF (word 1-2 grams + character 2-5 grams) with a linear classifier, trained on normalized text. Model chosen on the validation split; test split used once.

## Validation sweep

| Model | C | Macro-F1 | Accuracy |
|---|---|---|---|
| majority | - | 0.1872 | 0.3904 |
| logreg | 0.5 | 0.6428 | 0.6429 |
| logreg | 1.0 | 0.6477 | 0.6476 |
| logreg | 4.0 | 0.6449 | 0.6451 |
| linear_svm | 0.1 | 0.6463 | 0.6468 |
| linear_svm | 0.3 | 0.6558 | 0.6562 |
| linear_svm | 1.0 | 0.6419 | 0.6426 |

## Test set: linear_svm (C=0.3)

- Macro-F1: **0.6541**
- Accuracy: **0.6544**
- Majority-class floor: macro-F1 0.1872, accuracy 0.3904
- Same model without text normalization: macro-F1 0.6482, accuracy 0.6483

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.642 | 0.640 | 0.641 | 824 |
| neutral | 0.654 | 0.653 | 0.654 | 1090 |
| positive | 0.667 | 0.670 | 0.668 | 878 |

### By source

| Source | Rows | Macro-F1 | Accuracy |
|---|---|---|---|
| english_tweets | 750 | 0.5932 | 0.5960 |
| roman_urdu_uci | 1944 | 0.6716 | 0.6775 |
| urdu_script | 98 | 0.6528 | 0.6429 |

### Confusion matrix (rows = true, columns = predicted)

| | negative | neutral | positive |
|---|---|---|---|
| **negative** | 527 | 189 | 108 |
| **neutral** | 192 | 712 | 186 |
| **positive** | 102 | 188 | 588 |
