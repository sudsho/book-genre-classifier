"""Build the processed books.csv from the raw CMU dataset."""

import argparse
import os

import pandas as pd

from src.load_data import load_raw, parse_genres, pick_dominant_genre, filter_by_top_genres


def build(raw_path, out_path, max_genres=8, min_count=200, min_summary_chars=300):
    print("loading raw file...")
    df = load_raw(raw_path)

    df["genres"] = df["genres_raw"].apply(parse_genres)
    df["genre"] = df["genres"].apply(pick_dominant_genre)

    df = df.dropna(subset=["genre", "summary"])
    df = df[df["summary"].str.len() >= min_summary_chars]
    # drop dupes by title+author so a book with multiple wiki revisions isn't double counted
    df = df.drop_duplicates(subset=["title", "author"]).reset_index(drop=True)

    df = filter_by_top_genres(df, max_genres=max_genres, min_count=min_count)

    keep = ["title", "author", "summary", "genre"]
    df = df[keep].rename(columns={"summary": "description"})

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False)
    print("wrote", len(df), "rows to", out_path)
    print("genre distribution:")
    print(df["genre"].value_counts())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/booksummaries.txt")
    p.add_argument("--out", default="data/books.csv")
    p.add_argument("--max-genres", type=int, default=8)
    p.add_argument("--min-count", type=int, default=200)
    p.add_argument("--min-summary-chars", type=int, default=300)
    args = p.parse_args()
    build(args.raw, args.out, args.max_genres, args.min_count, args.min_summary_chars)
