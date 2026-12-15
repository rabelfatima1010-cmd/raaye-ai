# Baseline results

TF-IDF (word 1-2 grams + character 2-5 grams) with a linear classifier, trained on normalized text. Model chosen on the validation split; test split used once.

## Validation sweep

| Model | C | Macro-F1 | Accuracy |
|---|---|---|---|
| majority | - | 0.1944 | 0.4116 |
| logreg | 0.5 | 0.6662 | 0.6703 |
| logreg | 1.0 | 0.6735 | 0.6781 |
| logreg | 4.0 | 0.6683 | 0.6742 |
| linear_svm | 0.1 | 0.6735 | 0.6796 |
| linear_svm | 0.3 | 0.6708 | 0.6776 |
| linear_svm | 1.0 | 0.6548 | 0.6619 |

## Test set: logreg (C=1.0)

- Macro-F1: **0.6741**
- Accuracy: **0.6781**
- Majority-class floor: macro-F1 0.1944, accuracy 0.4116
- Same model without text normalization: macro-F1 0.6707, accuracy 0.6747

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.632 | 0.660 | 0.646 | 573 |
| neutral | 0.710 | 0.705 | 0.707 | 840 |
| positive | 0.680 | 0.659 | 0.669 | 628 |

### By source

| Source | Rows | Macro-F1 | Accuracy |
|---|---|---|---|
| roman_urdu_uci | 1943 | 0.6741 | 0.6794 |
| urdu_script | 98 | 0.6478 | 0.6531 |

### Confusion matrix (rows = true, columns = predicted)

| | negative | neutral | positive |
|---|---|---|---|
| **negative** | 378 | 122 | 73 |
| **neutral** | 126 | 592 | 122 |
| **positive** | 94 | 120 | 414 |
