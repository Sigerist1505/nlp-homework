# Reflection

## 1. Which approach won, and what does that tell you about when a classical method is still worth using?

The classical TF-IDF + Logistic Regression model won by a lot. It got
around 97% accuracy and 0.93 macro-F1 in less than one second. The
DistilBERT zero-shot pipeline only got 45% accuracy and 0.42 macro-F1,
and it took almost 5 minutes on my CPU. So the transformer was both
slower and much worse, which I did not expect at all.

The reason is that the DistilBERT model I used was fine-tuned on movie
reviews (positive or negative sentiment), not on spam detection. So
when I gave it SMS messages, it was actually answering a different
question, more like "does this person sound happy?". Mapping POSITIVE
to ham and NEGATIVE to spam assumes that spam sounds negative, but in
this dataset many spam messages sound very positive
("Congratulations, you won a free phone!") and many normal messages
sound negative ("I feel sick, I cannot come today").

So my takeaway is that a small classical model trained on the real
task is often better than a big pretrained model used for a different
task. I would pick the classical approach when I have labels for my
own problem, when speed matters, or when I want a model I can
actually understand. A transformer only becomes worth the cost when it
has been fine-tuned on data that is close to my own problem.

## 2. What is in your Docker image that would not be in a venv, and why does that matter for someone trying to reproduce your work?

A venv only isolates the Python packages I install with pip. Everything
else comes from the machine itself. The Docker image fixes three more
things that a venv does not:

1. The operating system and the system libraries. My image uses
   python:3.11-slim, which is Debian 12 with a specific glibc and
   libgomp. PyTorch depends on these. If someone tries to install my
   requirements.txt on Windows or macOS, they could get slightly
   different numbers, or even an import error.

2. The exact Python interpreter. The image uses CPython 3.11, but on
   the grader's machine the venv could be 3.10 or 3.13, and some of
   the pinned wheels in my requirements.txt may not be available
   there.

3. A single command to run everything. With "docker run --rm nlp-hw"
   the grader does not need to know how to set up Python or where to
   put the dataset. The container takes care of all that.

This is the difference between "it works on my machine" and "it works
on any machine that has Docker".

## 3. One thing that broke and one thing that surprised you.

What broke: the first time I tried to install transformers, pip
installed version 5.x, which then needed tokenizers between 0.22 and
0.23. But pip had also installed tokenizers 0.23.1 from somewhere else,
so the package imported but crashed at the first call. I had to pin
both packages together (transformers 4.44.2 and tokenizers 0.19.1) to
fix it. The lesson is that pinning only one package is not enough when
the versions between them are linked.

What surprised me: the transformer did not just lose, it lost badly.
Its recall on ham was 0.39, which is worse than a model that just
predicts "ham" for everything (that would give 0.87 accuracy on this
dataset). When I looked at the disagreement table, the two models
disagreed on 56% of the test messages, and it was clear DistilBERT was
calling almost any message with a slightly negative tone "spam". That
made the domain mismatch really visible. The thing I want to remember
from this homework is: a pretrained model is only as useful as the
overlap between its pretraining task and the task you actually have.