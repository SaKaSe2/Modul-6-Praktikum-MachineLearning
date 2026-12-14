from __future__ import annotations

import argparse
import re
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
YEAR_PATTERN = re.compile(r"\s*\(\d{4}\)\s*$")


def remove_year_from_title(title: str) -> str:
    return YEAR_PATTERN.sub("", str(title)).strip()


def to_norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def load_dataset(data_dir: Path) -> pd.DataFrame:
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")

    df = (
        movies.merge(ratings, on="movieId")
        .drop(columns=["timestamp", "userId", "rating"])
        .drop_duplicates("movieId")
        .sort_values("movieId")
        .reset_index(drop=True)
    )

    df["title"] = df["title"].map(remove_year_from_title)
    df["genre"] = df["genres"].astype(str).str.replace("|", " ", regex=False)
    df = df.drop(columns=["genres"])
    df["title_norm"] = df["title"].map(to_norm)
    return df


def train(df: pd.DataFrame) -> tuple[TfidfVectorizer, TfidfVectorizer, NearestNeighbors, object]:
    tfidf_title = TfidfVectorizer(stop_words="english")
    title_matrix = tfidf_title.fit_transform(df["title"])

    tfidf_genre = TfidfVectorizer(stop_words="english")
    genre_matrix = tfidf_genre.fit_transform(df["genre"])

    features = hstack([title_matrix, genre_matrix]).tocsr()
    model = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=5)
    model.fit(features)
    return tfidf_title, tfidf_genre, model, features


def main() -> None:
    parser = argparse.ArgumentParser(description="Train content-based movie recommender artifacts.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()

    df = load_dataset(args.data_dir)
    tfidf_title, tfidf_genre, model, features = train(df)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf_title, args.out_dir / "tfidf_title.pkl")
    joblib.dump(tfidf_genre, args.out_dir / "tfidf_genre.pkl")
    joblib.dump(model, args.out_dir / "nn_model.pkl")

    titles_index = df[["movieId", "title"]].copy()
    titles_index.insert(0, "training_index", range(len(titles_index)))
    titles_index.to_csv(args.out_dir / "titles_index.csv", index=False)

    print(f"Movies: {len(df)}")
    print(f"Features: {features.shape[1]}")
    print(f"Feature matrix: {features.shape}")
    print(f"Artifacts written to: {args.out_dir}")


if __name__ == "__main__":
    main()
