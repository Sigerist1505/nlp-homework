"""Pretrained transformer (zero-shot) using HF pipeline."""
from __future__ import annotations

import time
from typing import Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import pipeline

MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"


def run_transformer(
    texts_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[np.ndarray, float, float, float]:
    """Run zero-shot sentiment pipeline, re-map labels for spam detection.

    POSITIVE -> ham (0),  NEGATIVE -> spam (1)
    """
    t0 = time.time()
    clf = pipeline("sentiment-analysis", model=MODEL_ID)
    raw_preds = clf(list(texts_test), truncation=True, max_length=128)
    y_pred = np.array([1 if p["label"] == "NEGATIVE" else 0 for p in raw_preds])
    elapsed = time.time() - t0

    return (
        y_pred,
        accuracy_score(y_test, y_pred),
        f1_score(y_test, y_pred, average="macro"),
        elapsed,
    )
