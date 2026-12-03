"""
evaluate.py - Real evaluation metrics and experiments for all 5 recommender models.

Computes:
- Recall@10, Precision@10, NDCG@10
- Intra-list Genre Diversity
- Catalog Coverage
- Cold-start quality curve (0, 1, 3, 5 ratings)
- Sparsity sensitivity curve (0% to 75% dropped interactions)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data import MovieLensData, create_sparse_train_matrix
from models import (
    DenoisingAutoencoderRecommender,
    GANRecommender,
    ItemCFRecommender,
    PopularityRecommender,
    VAERecommender,
    top_k_from_scores,
)


def _compute_ndcg_at_k(ranked_items: np.ndarray, true_items: set[int], k: int) -> float:
    """Compute Normalized Discounted Cumulative Gain @ K for one user."""
    if not true_items:
        return 0.0

    dcg = 0.0
    for rank, item_idx in enumerate(ranked_items[:k]):
        if int(item_idx) in true_items:
            dcg += 1.0 / np.log2(rank + 2)

    ideal_hits = min(len(true_items), k)
    idcg = sum(1.0 / np.log2(r + 2) for r in range(ideal_hits))
    return float(dcg / idcg) if idcg > 0 else 0.0


def _compute_list_diversity(
    ranked_items: np.ndarray, norm_genre_matrix: np.ndarray
) -> float:
    """
    Compute intra-list genre diversity: 1 - average cosine similarity between recommended items.
    Higher means the model recommends a wider mix of genres.
    """
    if len(ranked_items) < 2:
        return 0.0
    vecs = norm_genre_matrix[ranked_items]
    sim_mat = vecs @ vecs.T
    k = len(ranked_items)
    # Average over strictly upper triangle pairs.
    triu_indices = np.triu_indices(k, k=1)
    avg_sim = float(sim_mat[triu_indices].mean())
    return max(0.0, 1.0 - avg_sim)


def evaluate_model_on_matrix(
    model,
    input_matrix: np.ndarray,
    test_matrix: np.ndarray,
    movie_genre_matrix: np.ndarray,
    k: int = 10,
) -> dict[str, float]:
    """
    Evaluate a trained model across all users who have at least 1 test item.
    Returns Recall@K, Precision@K, NDCG@K, Diversity, and Coverage.
    """
    all_scores = model.predict_scores(input_matrix)

    # Pre-normalize movie genre vectors for fast diversity calculation.
    norms = np.linalg.norm(movie_genre_matrix, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    norm_genres = movie_genre_matrix / norms

    recalls = []
    precisions = []
    ndcgs = []
    diversities = []
    recommended_catalog = set()

    num_users, num_items = test_matrix.shape

    for u in range(num_users):
        test_items = set(np.where(test_matrix[u] > 0)[0].tolist())
        if not test_items:
            continue

        user_scores = all_scores[u]
        seen = input_matrix[u]

        # If a model returns completely flat/zero scores (e.g. Item-CF with 0 ratings),
        # it cannot make a personalized recommendation.
        if np.all(user_scores <= 0):
            recalls.append(0.0)
            precisions.append(0.0)
            ndcgs.append(0.0)
            diversities.append(0.0)
            continue

        top_items, _ = top_k_from_scores(user_scores, seen_mask=seen, top_k=k)
        recommended_catalog.update(top_items.tolist())

        hits = sum(1 for item in top_items if int(item) in test_items)
        recalls.append(hits / len(test_items))
        precisions.append(hits / k)
        ndcgs.append(_compute_ndcg_at_k(top_items, test_items, k))
        diversities.append(_compute_list_diversity(top_items, norm_genres))

    return {
        f"Recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"Precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"NDCG@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "Diversity": float(np.mean(diversities)) if diversities else 0.0,
        "Coverage": float(len(recommended_catalog) / num_items),
    }


def evaluate_all_models(
    models: dict,
    data: MovieLensData,
    training_times: dict[str, float] | None = None,
    k: int = 10,
) -> pd.DataFrame:
    """Evaluate all 5 models on the standard test split and return a summary DataFrame."""
    rows = []
    for name, model in models.items():
        metrics = evaluate_model_on_matrix(
            model,
            input_matrix=data.train_matrix,
            test_matrix=data.test_matrix,
            movie_genre_matrix=data.movie_genre_matrix,
            k=k,
        )
        metrics["Model"] = name
        if training_times and name in training_times:
            metrics["Train Time (s)"] = float(training_times[name])
        rows.append(metrics)

    df = pd.DataFrame(rows)
    cols = [
        "Model",
        f"Recall@{k}",
        f"Precision@{k}",
        f"NDCG@{k}",
        "Diversity",
        "Coverage",
    ]
    if "Train Time (s)" in df.columns:
        cols.append("Train Time (s)")
    return df[cols]


def make_cold_start_inputs(
    train_matrix: np.ndarray, n_ratings: int, seed: int = 42
) -> np.ndarray:
    """
    Create simulated cold-start user vectors by keeping only `n_ratings` liked items per user.
    """
    rng = np.random.default_rng(seed + n_ratings)
    cold_matrix = np.zeros_like(train_matrix, dtype=np.float32)

    if n_ratings <= 0:
        return cold_matrix

    for u in range(train_matrix.shape[0]):
        pos = np.where(train_matrix[u] > 0)[0]
        if len(pos) == 0:
            continue
        chosen = rng.choice(pos, size=min(n_ratings, len(pos)), replace=False)
        cold_matrix[u, chosen] = 1.0

    return cold_matrix


def run_cold_start_experiment(
    models: dict,
    data: MovieLensData,
    rating_counts: tuple[int, ...] = (0, 1, 3, 5),
    k: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Measure how each model performs when users have only 0, 1, 3, or 5 known ratings.
    """
    rows = []
    for n_rat in rating_counts:
        cold_inputs = make_cold_start_inputs(data.train_matrix, n_rat, seed=seed)
        for name, model in models.items():
            metrics = evaluate_model_on_matrix(
                model,
                input_matrix=cold_inputs,
                test_matrix=data.test_matrix,
                movie_genre_matrix=data.movie_genre_matrix,
                k=k,
            )
            rows.append(
                {
                    "Num Ratings": n_rat,
                    "Model": name,
                    f"Recall@{k}": metrics[f"Recall@{k}"],
                    f"Precision@{k}": metrics[f"Precision@{k}"],
                    f"NDCG@{k}": metrics[f"NDCG@{k}"],
                    "Diversity": metrics["Diversity"],
                    "Coverage": metrics["Coverage"],
                }
            )
    return pd.DataFrame(rows)


def run_sparsity_point(
    data: MovieLensData,
    drop_rate: float,
    k: int = 10,
    fast_epochs: int = 18,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate all 5 models at a single interaction-drop rate (0.0 to 0.75)."""
    return run_sparsity_experiment(
        data=data,
        drop_rates=(drop_rate,),
        k=k,
        fast_epochs=fast_epochs,
        seed=seed,
    )


def run_sparsity_experiment(
    data: MovieLensData,
    drop_rates: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75),
    k: int = 10,
    fast_epochs: int = 22,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Drop `drop_rate` fraction of training interactions, retrain all 5 models on the
    sparser matrix, and measure how their test accuracy changes.
    """
    rows = []
    for rate in drop_rates:
        sparse_train = create_sparse_train_matrix(
            data.train_matrix, drop_rate=rate, seed=seed
        )
        sparse_models = {
            "Popularity": PopularityRecommender(data.num_items).fit(sparse_train),
            "Item-CF": ItemCFRecommender(data.num_items).fit(sparse_train),
            "Autoencoder": DenoisingAutoencoderRecommender(
                data.num_items, epochs=fast_epochs, seed=seed
            ).fit(sparse_train),
            "VAE": VAERecommender(
                data.num_items, epochs=fast_epochs + 5, seed=seed
            ).fit(sparse_train),
            "GAN": GANRecommender(
                data.num_items, epochs=fast_epochs, seed=seed
            ).fit(sparse_train),
        }

        for name, model in sparse_models.items():
            metrics = evaluate_model_on_matrix(
                model,
                input_matrix=sparse_train,
                test_matrix=data.test_matrix,
                movie_genre_matrix=data.movie_genre_matrix,
                k=k,
            )
            rows.append(
                {
                    "Drop %": int(round(rate * 100)),
                    "Model": name,
                    f"Recall@{k}": metrics[f"Recall@{k}"],
                    f"Precision@{k}": metrics[f"Precision@{k}"],
                    f"NDCG@{k}": metrics[f"NDCG@{k}"],
                    "Diversity": metrics["Diversity"],
                    "Coverage": metrics["Coverage"],
                }
            )
    return pd.DataFrame(rows)
