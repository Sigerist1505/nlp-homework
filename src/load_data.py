"""Download and load the SMS Spam Collection dataset."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/raw")
SMS_PATH = DATA_DIR / "sms.tsv"

MIRRORS = [
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
    "https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv",
]


def download_sms(target: Path = SMS_PATH) -> bool:
    """Download the SMS dataset, trying mirrors in order. Idempotent."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 50_000:
        return True

    headers = {"User-Agent": "Mozilla/5.0 (nlp-hw script)"}
    for url in MIRRORS:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                target.write_bytes(resp.read())
            return True
        except Exception as e:
            print(f"  mirror failed ({url}): {e}")
            continue
    return False


def load_sms(path: Path = SMS_PATH) -> pd.DataFrame:
    """Load the dataset as a DataFrame with columns [text, y]."""
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="latin-1",
    )
    df["y"] = (df["label"] == "spam").astype(int)
    df = df.dropna(subset=["text", "y"])
    return df[["text", "y"]].reset_index(drop=True)
