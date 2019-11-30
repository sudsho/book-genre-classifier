# book-genre-classifier

Predict the genre of a book from its description.

## Idea

Given a short description (a back-cover blurb or a few paragraphs of summary), predict
which genre the book belongs to. Multi-class problem with around 6-10 genres.

Plan: TF-IDF features on cleaned text, train a linear classifier (LinearSVC or
logistic regression OvR), wrap it in a small Flask app so you can paste a description
into a textbox and get back a predicted genre.

## Data

Going to use the CMU Book Summary Dataset. It has roughly 16k books with summaries
and a free-form list of genres. Will trim down to the most common genres.

## TODO

- get the data, clean it up
- baseline TF-IDF + LinearSVC
- evaluate macro F1
- flask app
- deploy somewhere (heroku probably)
