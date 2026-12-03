"""
data.py - Download, load, and prepare the MovieLens 100K dataset.

Everything here uses simple NumPy/pandas structures so every model
(Popularity, Item-CF, Autoencoder, VAE, GAN) works on the exact same data.
"""

from dataclasses import dataclass
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import requests


MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

# The 19 genre columns in MovieLens 100K's u.item file, in exact order.
GENRE_COLUMNS = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


@dataclass
class MovieLensData:
    """Container holding processed MovieLens 100K matrices and metadata."""

    movies_df: pd.DataFrame
    ratings_df: pd.DataFrame
    train_matrix: np.ndarray  # shape: (num_users, num_items), float32 (0 or 1)
    test_matrix: np.ndarray  # shape: (num_users, num_items), float32 (0 or 1)
    full_matrix: np.ndarray  # shape: (num_users, num_items), float32 (0 or 1)
    movie_genre_matrix: np.ndarray  # shape: (num_items, num_genres), float32
    genre_names: list[str]
    num_users: int
    num_items: int


def download_movielens_100k(data_dir: str | Path = "data") -> Path:
    """Download and unzip MovieLens 100K if it is not already on disk."""
    data_path = Path(data_dir)
    extracted_dir = data_path / "ml-100k"
    u_data = extracted_dir / "u.data"
    u_item = extracted_dir / "u.item"

    if u_data.exists() and u_item.exists():
        return extracted_dir

    data_path.mkdir(parents=True, exist_ok=True)
    zip_path = data_path / "ml-100k.zip"

    # Download the dataset archive from GroupLens.
    response = requests.get(MOVIELENS_URL, timeout=60)
    response.raise_for_status()
    zip_path.write_bytes(response.content)

    # Extract all files into data/ml-100k/.
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_path)

    if not (u_data.exists() and u_item.exists()):
        raise FileNotFoundError(
            f"Expected u.data and u.item inside {extracted_dir} after extraction."
        )

    return extracted_dir


def _split_user_interactions(
    full_matrix: np.ndarray, test_ratio: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split each user's liked movies into train and test matrices.

    For each user with at least 5 liked items, 20% (at least 1) go to test.
    Users with fewer than 5 liked items keep all items in train.
    """
    rng = np.random.default_rng(seed)
    train_matrix = np.zeros_like(full_matrix, dtype=np.float32)
    test_matrix = np.zeros_like(full_matrix, dtype=np.float32)

    num_users = full_matrix.shape[0]
    for user_idx in range(num_users):
        liked_items = np.where(full_matrix[user_idx] > 0)[0]
        if len(liked_items) == 0:
            continue

        if len(liked_items) < 5:
            train_matrix[user_idx, liked_items] = 1.0
            continue

        shuffled = rng.permutation(liked_items)
        n_test = max(1, int(round(len(liked_items) * test_ratio)))
        test_items = shuffled[:n_test]
        train_items = shuffled[n_test:]

        train_matrix[user_idx, train_items] = 1.0
        test_matrix[user_idx, test_items] = 1.0

    return train_matrix, test_matrix


def load_data(
    data_dir: str | Path = "data", test_ratio: float = 0.2, seed: int = 42
) -> MovieLensData:
    """
    Load MovieLens 100K, convert ratings >= 4 to implicit likes, and split train/test.
    """
    ml_dir = download_movielens_100k(data_dir)

    # Read raw ratings: tab-separated user_id, item_id, rating, timestamp.
    ratings_df = pd.read_csv(
        ml_dir / "u.data",
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1",
    )

    # Read movie metadata: pipe-separated columns.
    item_cols = [
        "movie_id",
        "title",
        "release_date",
        "video_release_date",
        "imdb_url",
    ] + GENRE_COLUMNS
    movies_df = pd.read_csv(
        ml_dir / "u.item",
        sep="|",
        names=item_cols,
        encoding="latin-1",
    )

    # Sort by movie_id and create 0-based contiguous item index.
    movies_df = movies_df.sort_values("movie_id").reset_index(drop=True)
    movies_df["item_idx"] = np.arange(len(movies_df), dtype=np.int64)
    movie_id_to_idx = dict(zip(movies_df["movie_id"], movies_df["item_idx"]))

    # Build a readable genre list and pipe-joined genre string for each movie.
    def _extract_genres(row: pd.Series) -> list[str]:
        genres = [g for g in GENRE_COLUMNS if row[g] == 1 and g != "unknown"]
        return genres if genres else ["Other"]

    movies_df["genres"] = movies_df.apply(_extract_genres, axis=1)
    movies_df["genre_str"] = movies_df["genres"].apply(lambda gs: " | ".join(gs))

    # Map user_id (1..943) to 0-based user_idx.
    unique_users = sorted(ratings_df["user_id"].unique())
    user_id_to_idx = {uid: idx for idx, uid in enumerate(unique_users)}

    ratings_df["user_idx"] = ratings_df["user_id"].map(user_id_to_idx)
    ratings_df["item_idx"] = ratings_df["movie_id"].map(movie_id_to_idx)
    # Implicit feedback: rating >= 4 means the user liked the movie (1), else 0.
    ratings_df["liked"] = (ratings_df["rating"] >= 4).astype(np.float32)

    num_users = len(unique_users)
    num_items = len(movies_df)

    # Build full binary interaction matrix (only liked == 1 interactions).
    full_matrix = np.zeros((num_users, num_items), dtype=np.float32)
    liked_rows = ratings_df[ratings_df["liked"] == 1.0]
    full_matrix[
        liked_rows["user_idx"].to_numpy(), liked_rows["item_idx"].to_numpy()
    ] = 1.0

    # Deterministic per-user 80/20 train/test split.
    train_matrix, test_matrix = _split_user_interactions(
        full_matrix, test_ratio=test_ratio, seed=seed
    )

    # Add useful movie statistics (popularity in train likes + average star rating).
    avg_ratings = ratings_df.groupby("item_idx")["rating"].mean()
    rating_counts = ratings_df.groupby("item_idx")["rating"].count()
    train_likes = train_matrix.sum(axis=0)

    movies_df["train_likes"] = train_likes.astype(int)
    movies_df["rating_count"] = (
        movies_df["item_idx"].map(rating_counts).fillna(0).astype(int)
    )
    movies_df["avg_rating"] = (
        movies_df["item_idx"].map(avg_ratings).fillna(0.0).round(2)
    )

    # Genre matrix (num_items x num_genres) excluding "unknown" if desired, keep all 19 for completeness.
    movie_genre_matrix = movies_df[GENRE_COLUMNS].to_numpy(dtype=np.float32)

    return MovieLensData(
        movies_df=movies_df,
        ratings_df=ratings_df,
        train_matrix=train_matrix,
        test_matrix=test_matrix,
        full_matrix=full_matrix,
        movie_genre_matrix=movie_genre_matrix,
        genre_names=GENRE_COLUMNS,
        num_users=num_users,
        num_items=num_items,
    )


def create_sparse_train_matrix(
    train_matrix: np.ndarray, drop_rate: float, seed: int = 42
) -> np.ndarray:
    """
    Randomly remove `drop_rate` (0.0 to 0.75) of positive interactions to simulate sparse data.
    Keeps at least 1 interaction for users who originally had >= 2 interactions so evaluation stays stable.
    """
    if drop_rate <= 0.0:
        return train_matrix.copy()

    rng = np.random.default_rng(seed)
    sparse_matrix = train_matrix.copy()
    keep_prob = 1.0 - float(drop_rate)

    for u in range(sparse_matrix.shape[0]):
        pos = np.where(sparse_matrix[u] > 0)[0]
        if len(pos) <= 1:
            continue
        mask = rng.random(len(pos)) < keep_prob
        # Guarantee at least one item stays if drop_rate < 1.0.
        if not mask.any():
            mask[rng.integers(0, len(pos))] = True
        drop_indices = pos[~mask]
        sparse_matrix[u, drop_indices] = 0.0

    return sparse_matrix


def build_user_vector(
    liked_item_indices: list[int],
    num_items: int,
    ratings_map: dict[int, float] | None = None,
) -> np.ndarray:
    """
    Build a 1D user interaction vector of length `num_items`.

    If `ratings_map` is provided, ratings >= 4 map to 1.0 (or scaled 0.5-1.0 for 3-5 stars),
    while keeping binary implicit compatibility (any rating >= 4 -> 1.0; rating == 3 -> 0.5; <=2 -> 0.0).
    """
    vec = np.zeros(num_items, dtype=np.float32)
    for idx in liked_item_indices:
        if 0 <= idx < num_items:
            if ratings_map and idx in ratings_map:
                r = float(ratings_map[idx])
                if r >= 4.0:
                    vec[idx] = 1.0
                elif r >= 3.0:
                    vec[idx] = 0.5
                else:
                    vec[idx] = 0.0
            else:
                vec[idx] = 1.0
    return vec


if __name__ == "__main__":
    data = load_data()
    print(f"Users: {data.num_users}, Movies: {data.num_items}")
    print(
        f"Full likes: {int(data.full_matrix.sum())}, "
        f"Train likes: {int(data.train_matrix.sum())}, "
        f"Test likes: {int(data.test_matrix.sum())}"
    )
    print("Sample movies:")
    print(data.movies_df[["item_idx", "title", "genre_str", "train_likes"]].head(5))
