"""
train.py - Train all 5 models, run real evaluations, and cache checkpoints.

On first launch, this trains Popularity, Item-CF, Autoencoder, VAE, and GAN
and saves checkpoints in `checkpoints/` so the Streamlit app loads instantly next time.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Callable

import pandas as pd
import torch

from data import MovieLensData, load_data
from evaluate import (
    evaluate_all_models,
    run_cold_start_experiment,
    run_sparsity_experiment,
)
from models import (
    DenoisingAutoencoderRecommender,
    GANRecommender,
    ItemCFRecommender,
    PopularityRecommender,
    VAERecommender,
)


CHECKPOINT_DIR = Path("checkpoints")
MODEL_FILE = CHECKPOINT_DIR / "models.pt"
METRICS_FILE = CHECKPOINT_DIR / "metrics.csv"
COLD_START_FILE = CHECKPOINT_DIR / "cold_start.csv"
SPARSITY_FILE = CHECKPOINT_DIR / "sparsity.csv"


def checkpoints_exist(checkpoint_dir: str | Path = CHECKPOINT_DIR) -> bool:
    """Check whether all saved model weights and evaluation tables exist."""
    base = Path(checkpoint_dir)
    return all(
        (base / name).exists()
        for name in ("models.pt", "metrics.csv", "cold_start.csv", "sparsity.csv")
    )


def train_and_evaluate(
    data: MovieLensData | None = None,
    checkpoint_dir: str | Path = CHECKPOINT_DIR,
    progress_callback: Callable[[str, float], None] | None = None,
) -> dict:
    """
    Train all 5 models on MovieLens 100K, evaluate them, and save checkpoints.
    """
    def _notify(msg: str, progress: float) -> None:
        if progress_callback is not None:
            progress_callback(msg, progress)

    if data is None:
        _notify("Downloading and preparing MovieLens 100K...", 0.05)
        data = load_data()

    base = Path(checkpoint_dir)
    base.mkdir(parents=True, exist_ok=True)

    models = {}
    training_times: dict[str, float] = {}

    # 1. Popularity
    _notify("Training 1/5: Popularity baseline...", 0.12)
    t0 = time.perf_counter()
    models["Popularity"] = PopularityRecommender(data.num_items).fit(data.train_matrix)
    training_times["Popularity"] = round(time.perf_counter() - t0, 3)

    # 2. Item-CF
    _notify("Training 2/5: Item-based Collaborative Filtering...", 0.22)
    t0 = time.perf_counter()
    models["Item-CF"] = ItemCFRecommender(data.num_items, top_neighbors=50).fit(
        data.train_matrix
    )
    training_times["Item-CF"] = round(time.perf_counter() - t0, 3)

    # 3. Denoising Autoencoder
    _notify("Training 3/5: Denoising Autoencoder (PyTorch)...", 0.35)
    t0 = time.perf_counter()
    models["Autoencoder"] = DenoisingAutoencoderRecommender(
        data.num_items, epochs=35
    ).fit(data.train_matrix)
    training_times["Autoencoder"] = round(time.perf_counter() - t0, 3)

    # 4. Variational Autoencoder
    _notify("Training 4/5: Variational Autoencoder (VAE)...", 0.50)
    t0 = time.perf_counter()
    models["VAE"] = VAERecommender(data.num_items, epochs=45).fit(data.train_matrix)
    training_times["VAE"] = round(time.perf_counter() - t0, 3)

    # 5. Conditional GAN
    _notify("Training 5/5: Conditional GAN (Generator + Discriminator)...", 0.65)
    t0 = time.perf_counter()
    models["GAN"] = GANRecommender(data.num_items, epochs=40).fit(data.train_matrix)
    training_times["GAN"] = round(time.perf_counter() - t0, 3)

    # Evaluate standard Top-10 metrics.
    _notify("Evaluating Recall@10, Precision@10, NDCG@10, Diversity, Coverage...", 0.78)
    metrics_df = evaluate_all_models(models, data, training_times=training_times, k=10)

    # Evaluate cold-start curves (0, 1, 3, 5 ratings).
    _notify("Running cold-start simulation (0, 1, 3, 5 ratings)...", 0.86)
    cold_start_df = run_cold_start_experiment(models, data, rating_counts=(0, 1, 3, 5))

    # Evaluate sparsity sensitivity (0%, 25%, 50%, 75% removed interactions).
    _notify("Running sparsity stress test (0% to 75% dropped interactions)...", 0.90)
    # Reuse 0% metrics directly from the full run so we don't train twice at 0%.
    zero_rows = metrics_df.copy()
    zero_rows["Drop %"] = 0
    zero_rows = zero_rows[
        ["Drop %", "Model", "Recall@10", "Precision@10", "NDCG@10", "Diversity", "Coverage"]
    ]
    sparse_rest = run_sparsity_experiment(
        data, drop_rates=(0.25, 0.50, 0.75), fast_epochs=18
    )
    sparsity_df = pd.concat([zero_rows, sparse_rest], ignore_index=True)

    # Save checkpoints to disk so future app launches load immediately.
    checkpoint_payload = {
        "training_times": training_times,
        "states": {name: model.state_dict() for name, model in models.items()},
    }
    torch.save(checkpoint_payload, base / "models.pt")
    metrics_df.to_csv(base / "metrics.csv", index=False)
    cold_start_df.to_csv(base / "cold_start.csv", index=False)
    sparsity_df.to_csv(base / "sparsity.csv", index=False)

    _notify("Ready!", 1.0)
    return {
        "data": data,
        "models": models,
        "training_times": training_times,
        "metrics_df": metrics_df,
        "cold_start_df": cold_start_df,
        "sparsity_df": sparsity_df,
    }


def load_or_train_all(
    data_dir: str | Path = "data",
    checkpoint_dir: str | Path = CHECKPOINT_DIR,
    force_retrain: bool = False,
    progress_callback: Callable[[str, float], None] | None = None,
) -> dict:
    """
    Load cached models & metrics if present; otherwise download data, train, and save.
    """
    data = load_data(data_dir=data_dir)
    base = Path(checkpoint_dir)

    if not force_retrain and checkpoints_exist(base):
        payload = torch.load(base / "models.pt", map_location="cpu", weights_only=False)
        states = payload["states"]
        models = {
            "Popularity": PopularityRecommender.from_state_dict(states["Popularity"]),
            "Item-CF": ItemCFRecommender.from_state_dict(states["Item-CF"]),
            "Autoencoder": DenoisingAutoencoderRecommender.from_state_dict(
                states["Autoencoder"]
            ),
            "VAE": VAERecommender.from_state_dict(states["VAE"]),
            "GAN": GANRecommender.from_state_dict(states["GAN"]),
        }
        return {
            "data": data,
            "models": models,
            "training_times": payload["training_times"],
            "metrics_df": pd.read_csv(base / "metrics.csv"),
            "cold_start_df": pd.read_csv(base / "cold_start.csv"),
            "sparsity_df": pd.read_csv(base / "sparsity.csv"),
        }

    return train_and_evaluate(
        data=data, checkpoint_dir=base, progress_callback=progress_callback
    )


if __name__ == "__main__":
    def _cli_progress(msg: str, pct: float) -> None:
        print(f"[{int(pct * 100):3d}%] {msg}", flush=True)

    bundle = load_or_train_all(force_retrain=True, progress_callback=_cli_progress)
    print("\n=== Model Comparison Metrics ===")
    print(bundle["metrics_df"].to_string(index=False))
    print("\n=== Cold-Start Metrics ===")
    print(bundle["cold_start_df"].to_string(index=False))
    print("\n=== Sparsity Metrics ===")
    print(bundle["sparsity_df"].to_string(index=False))
