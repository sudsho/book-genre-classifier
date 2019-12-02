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

## TODO

- [ ] data loader
- [ ] preprocessing
- [ ] vectorizer
- [ ] training script with cross-val
- [ ] flask app + form
- [ ] tests
- [ ] heroku deploy
