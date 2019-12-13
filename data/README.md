# Data

This project uses the CMU Book Summary Dataset.

Source: https://www.cs.cmu.edu/~dbamman/booksummaries.html

## How to get it

```
mkdir -p data
cd data
wget https://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz
tar -xzvf booksummaries.tar.gz
mv booksummaries/booksummaries.txt .
rm -rf booksummaries booksummaries.tar.gz
```

You should now have `data/booksummaries.txt`.

## Format

Tab-separated file with these columns:
- Wikipedia article ID
- Freebase ID
- book title
- author
- publication date
- Freebase genre dictionary (json-ish string of `{id: name}`)
- plot summary

## Processed CSV

`build_csv.py` parses `booksummaries.txt`, extracts the dominant genre per
book, drops books with no genre or short summaries, and writes `books.csv`
with columns `[title, author, description, genre]`.

The `books.csv` checked into the repo is a tiny hand-picked sample (just enough
to wire up the pipeline and run smoke tests). For real training, run
`python -m src.build_csv --raw data/booksummaries.txt --out data/books.csv`
to regenerate the full ~10k-row file.

## License

The CMU dataset is released under a Creative Commons license (see the original
source page).
