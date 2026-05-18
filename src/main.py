"""Run the full classical-vs-transformer comparison and print the results.

This is what `docker run --rm nlp-hw` executes.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.classical import run_classical
from src.load_data import SMS_PATH, download_sms, load_sms
from src.transformer import run_transformer

SEED = 42
RESULTS_DIR = Path("results")


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Reproducible NLP Pipeline — classical vs. transformer")
    print("=" * 60)

    # 1. Data
    print("\n[1/4] Loading data ...")
    if not SMS_PATH.exists():
        print("  Dataset not found locally, downloading ...")
        ok = download_sms(SMS_PATH)
        if not ok:
            raise SystemExit("Dataset download failed (all mirrors). Aborting.")
    df = load_sms(SMS_PATH)
    print(f"  Loaded {len(df):,} examples "
          f"(ham={(df.y == 0).sum():,}, spam={(df.y == 1).sum():,})")

    # 2. Split
    print("\n[2/4] Train/test split ...")
    X_all = np.asarray(df["text"].tolist())
    y_all = df["y"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=SEED, stratify=y_all,
    )
    print(f"  train: {len(X_train):,}   test: {len(X_test):,}")

    # 3. Classical
    print("\n[3/4] Classical baseline (TF-IDF + LogReg) ...")
    _, acc_c, f1_c, t_c = run_classical(X_train, X_test, y_train, y_test, SEED)
    print(f"  accuracy={acc_c:.3f}   macro-F1={f1_c:.3f}   time={t_c:.2f}s")

    # 4. Transformer
    print("\n[4/4] Pretrained transformer (DistilBERT, zero-shot) ...")
    print("  (first run downloads ~250 MB to HF cache)")
    _, acc_t, f1_t, t_t = run_transformer(X_test, y_test)
    print(f"  accuracy={acc_t:.3f}   macro-F1={f1_t:.3f}   time={t_t:.2f}s")

    # 5. Results table
    results = pd.DataFrame([
        {"model": "TF-IDF + Logistic Regression",
         "accuracy": round(acc_c, 4),
         "macro_f1": round(f1_c, 4),
         "time_s":   round(t_c, 2)},
        {"model": "DistilBERT (pretrained, zero-shot)",
         "accuracy": round(acc_t, 4),
         "macro_f1": round(f1_t, 4),
         "time_s":   round(t_t, 2)},
    ])
    out_csv = RESULTS_DIR / "results.csv"
    results.to_csv(out_csv, index=False)

    print("\n" + "=" * 60)
    print("COMPARISON")
    print("=" * 60)
    print(results.to_string(index=False))
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()
