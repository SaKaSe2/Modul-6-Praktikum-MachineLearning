from __future__ import annotations

import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from difflib import get_close_matches
from scipy.sparse import hstack

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
YEAR_PATTERN = re.compile(r"\s*\(\d{4}\)\s*$")


def remove_year_from_title(title: str) -> str:
    return YEAR_PATTERN.sub("", str(title)).strip()


def to_norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def load_and_prepare():
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    titles_index = pd.read_csv(DATA_DIR / "titles_index.csv")

    df = (
        movies.merge(ratings, on="movieId")
        .drop(columns=["timestamp", "userId", "rating"])
        .drop_duplicates("movieId")
    )

    df["title"] = df["title"].map(remove_year_from_title)
    df["genre"] = df["genres"].astype(str).str.replace("|", " ", regex=False)
    df = df.drop(columns=["genres"])
    df["title_norm"] = df["title"].map(to_norm)

    df = (
        df.merge(titles_index[["training_index", "movieId"]], on="movieId", how="inner")
        .sort_values("training_index")
        .reset_index(drop=True)
    )

    tfidf_title = joblib.load(MODEL_DIR / "tfidf_title.pkl")
    tfidf_genre = joblib.load(MODEL_DIR / "tfidf_genre.pkl")
    nn = joblib.load(MODEL_DIR / "nn_model.pkl")

    features = hstack(
        [
            tfidf_title.transform(df["title"]),
            tfidf_genre.transform(df["genre"]),
        ]
    ).tocsr()

    if features.shape[0] != nn.n_samples_fit_:
        raise ValueError(
            "Jumlah baris data tidak cocok dengan model yang tersimpan. "
            f"Data: {features.shape[0]}, model: {nn.n_samples_fit_}."
        )

    norm_to_index = {}
    for index, title_norm in enumerate(df["title_norm"]):
        norm_to_index.setdefault(title_norm, index)

    return df, features, nn, norm_to_index


def recommend_movies(title, n_recommendations, df, features, nn, norm_to_index):
    query = to_norm(title)
    if not query:
        return [], "Masukkan judul film terlebih dahulu."

    if query not in norm_to_index:
        suggestions = get_close_matches(query, norm_to_index.keys(), n=3, cutoff=0.6)
        if suggestions:
            return [], (
                f"Judul \"{title.strip()}\" tidak ditemukan. "
                "Mungkin maksud Anda: " + ", ".join(suggestions) + "."
            )
        return [], f"Judul \"{title.strip()}\" tidak ditemukan dan tidak ada judul yang mirip."

    index = norm_to_index[query]
    n_neighbors = min(n_recommendations + 1, features.shape[0])
    distances, indices = nn.kneighbors(features[index], n_neighbors=n_neighbors)

    seen = {query}
    results = []
    for distance, neighbor in zip(distances[0], indices[0]):
        neighbor = int(neighbor)
        neighbor_norm = df.at[neighbor, "title_norm"]
        if neighbor == index or neighbor_norm in seen:
            continue
        seen.add(neighbor_norm)
        similarity = max(0.0, 1.0 - float(distance))
        results.append(
            {
                "Judul": df.at[neighbor, "title"],
                "Skor Kemiripan": round(similarity, 3),
            }
        )
        if len(results) >= n_recommendations:
            break

    if not results:
        return [], "Tidak ada rekomendasi yang ditemukan untuk judul tersebut."

    return results, ""


def main() -> None:
    st.set_page_config(page_title="Rekomendasi Film Berbasis Konten", layout="wide")

    st.title("Sistem Rekomendasi Film Berbasis Konten")
    st.write(
        "Dashboard ini menggunakan TF-IDF pada judul dan genre film, lalu mencari "
        "film terdekat dengan NearestNeighbors. Model yang digunakan adalah model "
        "yang sudah dilatih, sehingga tidak perlu retraining."
    )

    try:
        df, features, nn, norm_to_index = load_and_prepare()
    except FileNotFoundError as exc:
        st.error(f"Berkas yang dibutuhkan tidak ditemukan: {exc}")
        st.stop()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    st.metric("Jumlah film tersedia", f"{len(df):,}".replace(",", "."))

    with st.expander("Lihat daftar film yang tersedia"):
        daftar_film = df[["title", "genre"]].rename(
            columns={"title": "Judul", "genre": "Genre"}
        )
        st.dataframe(daftar_film, width="stretch", hide_index=True)

    st.divider()

    title_input = st.text_input("Masukkan judul film", placeholder="Contoh: Toy Story")
    n_recommendations = int(
        st.number_input(
            "Jumlah rekomendasi",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
        )
    )

    if title_input:
        results, message = recommend_movies(
            title_input, n_recommendations, df, features, nn, norm_to_index
        )
        if message:
            st.warning(message)
        else:
            st.subheader(f"Rekomendasi untuk \"{title_input.strip()}\"")
            st.dataframe(pd.DataFrame(results), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
