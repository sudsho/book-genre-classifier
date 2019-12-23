# book-genre-classifier

Predict the genre of a book from its description.

## Problem

Given a short text description (a back-cover blurb or a short summary), predict
the most likely genre. Multi-class problem with around 6-10 genres after we
trim noisy / rare labels.

This is essentially a text classification baseline project. Linear models on
TF-IDF features tend to be a strong baseline for this kind of task and they
are easy to ship.

## Approach

- preprocess descriptions (lowercase, strip punctuation, drop stopwords, lemmatize)
- TF-IDF vectorizer with unigrams and bigrams
- LinearSVC or logistic regression (one-vs-rest)
- pick top-N most common genres so we are not stuck with a long tail of 1-book classes
- evaluate with macro-F1 (each genre weighted equally)

## Data

The CMU Book Summary Dataset
(https://www.cs.cmu.edu/~dbamman/booksummaries.html). About 16,559 books with
plot summaries scraped from Wikipedia, plus a list of Freebase genre tags per
book. We pick the first / dominant genre after filtering and use it as the
label.

## Stack

- python 3.6+
- scikit-learn (pipeline + LinearSVC/LogReg)
- pandas, numpy
- nltk (stopwords, lemmatizer)
- Flask 1.x for serving
- joblib for model persistence

## Setup

```
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
```

Get the raw data (see `data/README.md`), then build the processed CSV:

```
python -m src.build_csv --raw data/booksummaries.txt --out data/books.csv
```

## Train

```
python -m src.train --config configs/default.yaml
```

This runs k-fold CV, fits the final pipeline on the training split, prints a
classification report on the held-out test split, and saves the joblib
artifacts to `models/`.

## Serve

```
python app.py
```

Then `POST /predict` with JSON `{"description": "..."}` or open
`http://localhost:5000/` for the html form.

Sample reports live in `reports/metrics.txt`.

## Tests

```
pytest -q tests
```

## Status

- [x] data loader
- [x] preprocessing
- [x] vectorizer
- [x] training script with cross-val
- [x] flask app + form
- [x] tests
- [x] heroku deploy (Procfile + runtime.txt)
