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

`load_data.py` parses `booksummaries.txt`, extracts the dominant genre per
book, drops books with no genre or short summaries, and writes `books.csv`
with columns `[title, author, description, genre]`.

The processed CSV is checked in (it is small) so the train script just reads
it directly.

## License

The CMU dataset is released under a Creative Commons license (see the original
source page).
