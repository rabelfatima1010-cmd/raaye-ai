"""Fine-tune HingRoBERTa (default) or another encoder for Raaye sentiment.

Usage (GPU recommended; see notebooks/finetune_kaggle.ipynb):
    python scripts/prepare_data.py
    python scripts/finetune.py                         # HingRoBERTa, full fine-tuning
    python scripts/finetune.py --model FacebookAI/xlm-roberta-base --run-name xlmr_full
    python scripts/finetune.py --model FacebookAI/xlm-roberta-base --lora --run-name xlmr_lora
    python scripts/finetune.py --text-col text --run-name hingroberta_raw   # no normalization

Quick CPU smoke test with a tiny model:
    python scripts/finetune.py --model optimum-intel-internal-testing/tiny-random-xlm-roberta \
        --lora --max-rows 64 --epochs 1 --run-name smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path

from raaye.finetune import FinetuneConfig, train

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    d = FinetuneConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=d.model_name)
    p.add_argument("--run-name", default=d.run_name)
    p.add_argument("--text-col", default=d.text_col, choices=["text_norm", "text"])
    p.add_argument("--lora", action="store_true", help="LoRA adapters instead of full fine-tuning")
    p.add_argument("--lora-r", type=int, default=d.lora_r)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--epochs", type=float, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--max-length", type=int, default=d.max_length)
    p.add_argument("--max-rows", type=int, default=None, help="cap rows per split (smoke tests)")
    p.add_argument("--seed", type=int, default=d.seed)
    a = p.parse_args()

    cfg = FinetuneConfig(
        model_name=a.model,
        run_name=a.run_name,
        text_col=a.text_col,
        use_lora=a.lora,
        lora_r=a.lora_r,
        lora_alpha=2 * a.lora_r,
        learning_rate=a.lr,
        epochs=a.epochs,
        batch_size=a.batch_size,
        max_length=a.max_length,
        max_rows=a.max_rows,
        seed=a.seed,
    )
    result = train(cfg, ROOT / "data" / "processed", ROOT / "models", ROOT / "reports")
    t = result["test"]
    print(f"\n{cfg.run_name}: test macro-F1={t['macro_f1']:.4f} acc={t['accuracy']:.4f}")
    print(f"Report: {ROOT / 'reports' / (cfg.run_name + '.md')}")


if __name__ == "__main__":
    main()
