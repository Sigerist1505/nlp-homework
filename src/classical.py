"""Classical baseline: TF-IDF + Logistic Regression."""
from __future__ import annotations

import time
from typing import Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def run_classical(
    texts_train: np.ndarray,
    texts_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, float, float, float]:
    """Fit TF-IDF + LogReg, return (preds, accuracy, macro-F1, wall_seconds)."""
    t0 = time.time()
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X_train = vec.fit_transform(texts_train)
    X_test = vec.transform(texts_test)

    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    elapsed = time.time() - t0

    return (
        y_pred,
        accuracy_score(y_test, y_pred),
        f1_score(y_test, y_pred, average="macro"),
        elapsed,
    )
