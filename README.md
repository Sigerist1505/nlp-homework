# NLP Homework - SMS Spam Classification

The project compares two methods for classifying SMS messages as spam
or ham:

- A classical baseline: TF-IDF + Logistic Regression.
- A pretrained transformer used in zero-shot mode: DistilBERT
  (the SST-2 fine-tuned version from Hugging Face).

Both methods use the same train/test split (80/20, seed 42) so the
comparison is fair.

## How to run it

With Docker:

    docker build -t nlp-hw .
    docker run --rm nlp-hw

That is the main way to reproduce the results. The first time you run
it, the container has to download the dataset (around 470 KB) and the
model weights (around 270 MB). After that it is faster.

If you prefer to run it without Docker:

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python -m src.main

## Results

The numbers I got are in results/results.csv:

    TF-IDF + Logistic Regression        accuracy 0.97   macro-F1 0.93   time ~1s
    DistilBERT (pretrained, zero-shot)  accuracy 0.45   macro-F1 0.42   time ~290s

So the classical model wins by a big margin. I was actually surprised
by this and I explain why in reflection.md. The short version: the
DistilBERT checkpoint was trained for movie review sentiment, not for
spam, so it is doing the wrong job here.

## Dataset

I used the SMS Spam Collection (around 5,500 SMS messages, labelled
as spam or ham). The pipeline downloads it from a GitHub mirror at
runtime, so it does not get committed into the repo. There is also a
Kaggle mirror as a backup in case the first one fails.

## Project structure

    nlp-homework/
      README.md
      reflection.md
      hm_easy.ipynb
      Dockerfile
      requirements.txt
      .gitignore
      src/
        __init__.py
        load_data.py     (downloads and loads the dataset)
        classical.py     (TF-IDF + LogReg)
        transformer.py   (the DistilBERT pipeline)
        main.py          (entrypoint for docker run)
      data/raw/          (ignored by git, filled at runtime)
      results/
        results.csv      (the comparison table)
        sanity_check.csv (all predictions, used for the disagreement analysis)