"""Fine-tune a transformer encoder for Raaye sentiment.

The default is HingRoBERTa (l3cube-pune/hing-roberta) with full fine-tuning.
HingRoBERTa is XLM-RoBERTa base further pretrained on Hinglish (Hindi-English
in Roman script), so it knows Roman-script Hindi/Urdu as well as Urdu script.
On our test set it beat the TF-IDF baseline by 3.6 macro-F1 points, while
plain XLM-RoBERTa (LoRA or full) did not beat it. See reports/RESULTS.md.

LoRA (use_lora=True) is kept for comparison: it trains about 0.5% of the
weights and saves a few-MB adapter.

Heavy imports (torch, transformers, peft) happen inside functions so the
rest of the package works without them.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from raaye.labels import ID2LABEL, LABEL2ID, SENTIMENT_LABELS
from raaye.metrics import score


@dataclass
class FinetuneConfig:
    model_name: str = "l3cube-pune/hing-roberta"
    run_name: str = "hingroberta_full"
    text_col: str = "text_norm"  # "text" to train on raw, un-normalized text
    max_length: int = 128
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: list[str] = field(default_factory=lambda: ["query", "key", "value"])
    learning_rate: float | None = None  # None: 3e-4 with LoRA, 2e-5 for full
    epochs: float = 6
    batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    early_stopping_patience: int = 2
    seed: int = 42
    fp16: bool | None = None  # None: on when a CUDA GPU is available
    max_rows: int | None = None  # cap rows per split, for quick smoke tests

    @property
    def lr(self) -> float:
        if self.learning_rate is not None:
            return self.learning_rate
        return 3e-4 if self.use_lora else 2e-5


def _cap(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if n is None or len(df) <= n:
        return df.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def _to_dataset(df: pd.DataFrame, text_col: str, tokenizer, max_length: int):
    from datasets import Dataset

    ds = Dataset.from_dict(
        {"text": df[text_col].tolist(), "labels": df["label"].map(LABEL2ID).tolist()}
    )
    return ds.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )


def _compute_metrics(eval_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "macro_f1": f1_score(labels, preds, average="macro"),
        "accuracy": accuracy_score(labels, preds),
    }


def build_model(cfg: FinetuneConfig):
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=len(SENTIMENT_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    if cfg.use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        # TaskType.SEQ_CLS keeps the classification head fully trainable.
        lora = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
        )
        model = get_peft_model(model, lora)
    return model


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_pct": 100 * trainable / total}


def train(cfg: FinetuneConfig, data_dir: Path, models_dir: Path, reports_dir: Path) -> dict:
    """Train on train, pick the best epoch on val, score once on test."""
    import torch
    from transformers import (
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(cfg.seed)
    splits = {
        name: _cap(pd.read_parquet(data_dir / f"{name}.parquet"), cfg.max_rows, cfg.seed)
        for name in ("train", "val", "test")
    }

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    datasets = {
        name: _to_dataset(df, cfg.text_col, tokenizer, cfg.max_length) for name, df in splits.items()
    }
    model = build_model(cfg)
    params = count_parameters(model)
    print(f"Trainable parameters: {params['trainable']:,} of {params['total']:,} ({params['trainable_pct']:.2f}%)")

    use_fp16 = torch.cuda.is_available() if cfg.fp16 is None else cfg.fp16
    out_dir = models_dir / cfg.run_name
    # transformers v5 removed warmup_ratio; warmup_steps < 1 now means a ratio.
    import dataclasses

    arg_names = {f.name for f in dataclasses.fields(TrainingArguments)}
    warmup = (
        {"warmup_ratio": cfg.warmup_ratio}
        if "warmup_ratio" in arg_names
        else {"warmup_steps": cfg.warmup_ratio}
    )
    args = TrainingArguments(
        **warmup,
        output_dir=str(out_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=cfg.lr,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size * 2,
        num_train_epochs=cfg.epochs,
        weight_decay=cfg.weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=use_fp16,
        logging_steps=50,
        report_to="none",
        seed=cfg.seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["val"],
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    )

    start = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - start

    # Test set is used exactly once, with the best checkpoint.
    logits = trainer.predict(datasets["test"]).predictions
    pred = [ID2LABEL[i] for i in np.argmax(logits, axis=-1)]
    test_metrics = score(splits["test"], pred)

    _save(trainer.model, tokenizer, cfg, out_dir)

    result = {
        "config": asdict(cfg) | {"learning_rate": cfg.lr, "fp16": use_fp16},
        "parameters": params,
        "train_seconds": train_seconds,
        "best_val_macro_f1": trainer.state.best_metric,
        "rows": {name: len(df) for name, df in splits.items()},
        "test": test_metrics,
        "epoch_log": [e for e in trainer.state.log_history if "eval_macro_f1" in e],
    }
    write_report(result, reports_dir)
    return result


def _save(model, tokenizer, cfg: FinetuneConfig, out_dir: Path) -> None:
    final_dir = out_dir / "final"
    if cfg.use_lora:
        # The adapter alone is a few MB: the file to publish and version.
        model.save_pretrained(out_dir / "adapter")
        # A merged copy is a normal transformers model: the file to serve / export to ONNX.
        model = model.merge_and_unload()
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)


def write_report(result: dict, reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    name = result["config"]["run_name"]
    (reports_dir / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (reports_dir / f"{name}.md").write_text(_markdown(result, reports_dir), encoding="utf-8")


def _markdown(r: dict, reports_dir: Path) -> str:
    cfg, t = r["config"], r["test"]
    method = f"LoRA (r={cfg['lora_r']}, alpha={cfg['lora_alpha']})" if cfg["use_lora"] else "full fine-tuning"
    lines = [
        f"# {cfg['run_name']}",
        "",
        f"`{cfg['model_name']}`, {method}, lr {cfg['learning_rate']}, "
        f"batch {cfg['batch_size']}, max length {cfg['max_length']}, text column `{cfg['text_col']}`.",
        f"Trainable parameters: {r['parameters']['trainable']:,} of {r['parameters']['total']:,} "
        f"({r['parameters']['trainable_pct']:.2f}%). Training time: {r['train_seconds'] / 60:.1f} min. "
        f"Rows: {r['rows']['train']:,} train / {r['rows']['val']:,} val / {r['rows']['test']:,} test. "
        f"Best validation macro-F1: {r['best_val_macro_f1']:.4f}.",
        "",
        "## Comparison on the test set",
        "",
        "| Model | Macro-F1 | Accuracy |",
        "|---|---|---|",
    ]
    baseline_file = reports_dir / "baseline.json"
    if baseline_file.exists():
        b = json.loads(baseline_file.read_text(encoding="utf-8"))
        lines.append(f"| Majority class | {b['test_majority_class']['macro_f1']:.4f} | {b['test_majority_class']['accuracy']:.4f} |")
        lines.append(f"| TF-IDF + {b['selected']['kind']} (baseline) | {b['test']['macro_f1']:.4f} | {b['test']['accuracy']:.4f} |")
    lines.append(f"| **{cfg['run_name']}** | **{t['macro_f1']:.4f}** | **{t['accuracy']:.4f}** |")
    lines += ["", "## Validation by epoch", "", "| Epoch | Val macro-F1 | Val accuracy |", "|---|---|---|"]
    for e in r["epoch_log"]:
        lines.append(f"| {e['epoch']:.0f} | {e['eval_macro_f1']:.4f} | {e['eval_accuracy']:.4f} |")
    lines += ["", "## Test set by class", "", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for label in SENTIMENT_LABELS:
        c = t["per_class"][label]
        lines.append(f"| {label} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1-score']:.3f} | {int(c['support'])} |")
    lines += ["", "## Test set by source", "", "| Source | Rows | Macro-F1 | Accuracy |", "|---|---|---|---|"]
    for src, m in t["by_source"].items():
        lines.append(f"| {src} | {m['rows']} | {m['macro_f1']:.4f} | {m['accuracy']:.4f} |")
    labels = t["confusion_matrix"]["labels"]
    lines += ["", "## Confusion matrix (rows = true, columns = predicted)", "", "| | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    for label, row in zip(labels, t["confusion_matrix"]["matrix"]):
        lines.append(f"| **{label}** | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"
