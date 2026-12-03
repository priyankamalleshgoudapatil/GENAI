"""
models.py - Recommender models for GenRec.

Includes 5 models with a shared interface:
1. PopularityRecommender (non-personalized baseline)
2. ItemCFRecommender (item-based collaborative filtering with cosine similarity)
3. DenoisingAutoencoderRecommender (neural denoising autoencoder)
4. VAERecommender (variational autoencoder with KL divergence)
5. GANRecommender (conditional generator + discriminator)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import DataLoader, TensorDataset


def get_device() -> torch.device:
    """Use CPU as specified so the app runs anywhere without a GPU."""
    return torch.device("cpu")


def top_k_from_scores(
    scores: np.ndarray,
    seen_mask: np.ndarray | None = None,
    top_k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k item indices and their scores, optionally hiding already-liked items."""
    work_scores = scores.astype(np.float32, copy=True)
    if seen_mask is not None:
        work_scores[seen_mask > 0] = -np.inf

    top_indices = np.argsort(-work_scores)[:top_k]
    top_scores = work_scores[top_indices]
    return top_indices, top_scores


# ---------------------------------------------------------------------------
# 1. Popularity Baseline
# ---------------------------------------------------------------------------
class PopularityRecommender:
    """Recommends the most-liked movies overall (same list for every user)."""

    name = "Popularity"

    def __init__(self, num_items: int):
        self.num_items = num_items
        self.item_scores = np.zeros(num_items, dtype=np.float32)

    def fit(self, train_matrix: np.ndarray) -> "PopularityRecommender":
        counts = train_matrix.sum(axis=0).astype(np.float32)
        max_count = float(counts.max()) if counts.max() > 0 else 1.0
        self.item_scores = counts / max_count
        return self

    def predict_scores(self, user_vectors: np.ndarray) -> np.ndarray:
        single = user_vectors.ndim == 1
        batch_size = 1 if single else user_vectors.shape[0]
        scores = np.tile(self.item_scores, (batch_size, 1))
        return scores[0] if single else scores

    def state_dict(self) -> dict:
        return {"num_items": self.num_items, "item_scores": self.item_scores}

    @classmethod
    def from_state_dict(cls, state: dict) -> "PopularityRecommender":
        model = cls(state["num_items"])
        model.item_scores = state["item_scores"].astype(np.float32)
        return model


# ---------------------------------------------------------------------------
# 2. Item-Based Collaborative Filtering (Cosine Similarity)
# ---------------------------------------------------------------------------
class ItemCFRecommender:
    """Finds movies similar to what the user liked using cosine similarity."""

    name = "Item-CF"

    def __init__(self, num_items: int, top_neighbors: int = 50):
        self.num_items = num_items
        self.top_neighbors = top_neighbors
        self.sim_matrix = np.zeros((num_items, num_items), dtype=np.float32)

    def fit(self, train_matrix: np.ndarray) -> "ItemCFRecommender":
        # Compute item-item cosine similarity: shape (num_items, num_items).
        sim = cosine_similarity(train_matrix.T).astype(np.float32)
        np.fill_diagonal(sim, 0.0)

        # Keep only the top-K strongest neighbors per item to reduce noise.
        if self.top_neighbors and self.top_neighbors < self.num_items:
            filtered = np.zeros_like(sim)
            top_idx = np.argpartition(-sim, self.top_neighbors, axis=1)[
                :, : self.top_neighbors
            ]
            rows = np.arange(self.num_items)[:, None]
            filtered[rows, top_idx] = sim[rows, top_idx]
            sim = filtered

        self.sim_matrix = sim
        return self

    def predict_scores(self, user_vectors: np.ndarray) -> np.ndarray:
        single = user_vectors.ndim == 1
        mat = user_vectors[None, :] if single else user_vectors

        # Weighted sum of similarities to liked items.
        raw_scores = mat @ self.sim_matrix

        # Normalize each user's scores into [0, 1] when they have at least one signal.
        row_max = raw_scores.max(axis=1, keepdims=True)
        safe_max = np.where(row_max > 0, row_max, 1.0)
        norm_scores = raw_scores / safe_max

        return norm_scores[0] if single else norm_scores

    def state_dict(self) -> dict:
        return {
            "num_items": self.num_items,
            "top_neighbors": self.top_neighbors,
            "sim_matrix": self.sim_matrix,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "ItemCFRecommender":
        model = cls(state["num_items"], top_neighbors=state["top_neighbors"])
        model.sim_matrix = state["sim_matrix"].astype(np.float32)
        return model


# ---------------------------------------------------------------------------
# 3. Denoising Autoencoder (DAE)
# ---------------------------------------------------------------------------
class _DenoisingAutoencoderNet(nn.Module):
    """Neural network that learns to reconstruct a user's full tastes from a masked version."""

    def __init__(
        self,
        num_items: int,
        hidden_dim: int = 256,
        latent_dim: int = 64,
        corrupt_prob: float = 0.5,
    ):
        super().__init__()
        self.corrupt_dropout = nn.Dropout(p=corrupt_prob)
        self.encoder = nn.Sequential(
            nn.Linear(num_items, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_items),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # During training, randomly hide half the user's likes so the model learns to fill them in.
        corrupted = self.corrupt_dropout(x)
        latent = self.encoder(corrupted)
        logits = self.decoder(latent)
        return logits, latent, corrupted


class DenoisingAutoencoderRecommender:
    """Wrapper around the PyTorch Denoising Autoencoder."""

    name = "Autoencoder"

    def __init__(
        self,
        num_items: int,
        hidden_dim: int = 256,
        latent_dim: int = 64,
        corrupt_prob: float = 0.5,
        lr: float = 1e-3,
        epochs: int = 35,
        batch_size: int = 64,
        seed: int = 42,
    ):
        self.num_items = num_items
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.corrupt_prob = corrupt_prob
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.device = get_device()
        self.net = _DenoisingAutoencoderNet(
            num_items, hidden_dim, latent_dim, corrupt_prob
        ).to(self.device)
        self.loss_history: list[float] = []

    def fit(self, train_matrix: np.ndarray) -> "DenoisingAutoencoderRecommender":
        torch.manual_seed(self.seed)
        self.net.train()
        optimizer = torch.optim.Adam(
            self.net.parameters(), lr=self.lr, weight_decay=1e-5
        )
        criterion = nn.BCEWithLogitsLoss()

        tensor_x = torch.tensor(train_matrix, dtype=torch.float32)
        loader = DataLoader(
            TensorDataset(tensor_x), batch_size=self.batch_size, shuffle=True
        )

        self.loss_history = []
        for _ in range(self.epochs):
            epoch_loss = 0.0
            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                optimizer.zero_grad()
                logits, _, _ = self.net(batch_x)
                loss = criterion(logits, batch_x)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * len(batch_x)
            self.loss_history.append(epoch_loss / len(train_matrix))

        self.net.eval()
        return self

    @torch.no_grad()
    def predict_scores(self, user_vectors: np.ndarray) -> np.ndarray:
        self.net.eval()
        single = user_vectors.ndim == 1
        arr = user_vectors[None, :] if single else user_vectors
        x = torch.tensor(arr, dtype=torch.float32, device=self.device)
        logits, _, _ = self.net(x)
        probs = torch.sigmoid(logits).cpu().numpy()
        return probs[0] if single else probs

    @torch.no_grad()
    def inspect(self, user_vector: np.ndarray) -> dict[str, np.ndarray]:
        """Return internal encoder/decoder outputs for visual inspection."""
        self.net.eval()
        x = torch.tensor(user_vector[None, :], dtype=torch.float32, device=self.device)
        logits, latent, _ = self.net(x)
        probs = torch.sigmoid(logits)
        return {
            "input": user_vector.astype(np.float32),
            "latent": latent[0].cpu().numpy(),
            "logits": logits[0].cpu().numpy(),
            "scores": probs[0].cpu().numpy(),
        }

    def state_dict(self) -> dict:
        return {
            "num_items": self.num_items,
            "hidden_dim": self.hidden_dim,
            "latent_dim": self.latent_dim,
            "corrupt_prob": self.corrupt_prob,
            "weights": self.net.state_dict(),
            "loss_history": self.loss_history,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "DenoisingAutoencoderRecommender":
        model = cls(
            num_items=state["num_items"],
            hidden_dim=state["hidden_dim"],
            latent_dim=state["latent_dim"],
            corrupt_prob=state["corrupt_prob"],
        )
        model.net.load_state_dict(state["weights"])
        model.net.eval()
        model.loss_history = state.get("loss_history", [])
        return model


# ---------------------------------------------------------------------------
# 4. Variational Autoencoder (VAE)
# ---------------------------------------------------------------------------
class _VAENet(nn.Module):
    """Variational Autoencoder for implicit collaborative filtering (Mult-VAE style)."""

    def __init__(
        self,
        num_items: int,
        hidden_dim: int = 256,
        latent_dim: int = 64,
        dropout_prob: float = 0.5,
    ):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout_prob)
        self.enc_hidden = nn.Linear(num_items, hidden_dim)
        self.enc_mu = nn.Linear(hidden_dim, latent_dim)
        self.enc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.dec_hidden = nn.Linear(latent_dim, hidden_dim)
        self.dec_out = nn.Linear(hidden_dim, num_items)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # L2-normalize non-zero rows so users with 5 likes and 100 likes stay on a similar scale.
        norm_x = F.normalize(x, p=2, dim=1)
        h = self.dropout(norm_x)
        h = torch.tanh(self.enc_hidden(h))
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.dec_hidden(z))
        return self.dec_out(h)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return logits, mu, logvar, z


class VAERecommender:
    """Wrapper around the Variational Autoencoder with KL annealing and synthetic sampling."""

    name = "VAE"

    def __init__(
        self,
        num_items: int,
        hidden_dim: int = 256,
        latent_dim: int = 64,
        dropout_prob: float = 0.5,
        lr: float = 1e-3,
        epochs: int = 45,
        batch_size: int = 64,
        max_beta: float = 0.2,
        seed: int = 42,
    ):
        self.num_items = num_items
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.dropout_prob = dropout_prob
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_beta = max_beta
        self.seed = seed
        self.device = get_device()
        self.net = _VAENet(num_items, hidden_dim, latent_dim, dropout_prob).to(
            self.device
        )
        self.loss_history: list[dict[str, float]] = []

    def fit(self, train_matrix: np.ndarray) -> "VAERecommender":
        torch.manual_seed(self.seed)
        self.net.train()
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        tensor_x = torch.tensor(train_matrix, dtype=torch.float32)
        loader = DataLoader(
            TensorDataset(tensor_x), batch_size=self.batch_size, shuffle=True
        )

        self.loss_history = []
        anneal_epochs = max(1, int(self.epochs * 0.7))

        for epoch in range(self.epochs):
            # Gradually increase KL weight (beta) so the encoder first learns good reconstructions.
            beta = self.max_beta * min(1.0, (epoch + 1) / anneal_epochs)
            total_rec = 0.0
            total_kl = 0.0

            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                optimizer.zero_grad()

                logits, mu, logvar, _ = self.net(batch_x)
                log_probs = F.log_softmax(logits, dim=1)
                # Multinomial negative log-likelihood across the movie catalog.
                rec_loss = -torch.mean(torch.sum(log_probs * batch_x, dim=1))
                # KL divergence against standard normal prior N(0, I).
                kl_loss = -0.5 * torch.mean(
                    torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
                )
                loss = rec_loss + beta * kl_loss
                loss.backward()
                optimizer.step()

                total_rec += float(rec_loss.item()) * len(batch_x)
                total_kl += float(kl_loss.item()) * len(batch_x)

            n = len(train_matrix)
            self.loss_history.append(
                {
                    "rec_loss": total_rec / n,
                    "kl_loss": total_kl / n,
                    "beta": beta,
                }
            )

        self.net.eval()
        return self

    def _logits_to_scores(self, logits: torch.Tensor) -> np.ndarray:
        """Convert logits to smooth [0, 1] recommendation scores per user."""
        probs = F.softmax(logits, dim=1)
        row_max = probs.max(dim=1, keepdim=True).values.clamp(min=1e-8)
        return (probs / row_max).cpu().numpy()

    @torch.no_grad()
    def predict_scores(self, user_vectors: np.ndarray) -> np.ndarray:
        self.net.eval()
        single = user_vectors.ndim == 1
        arr = user_vectors[None, :] if single else user_vectors
        x = torch.tensor(arr, dtype=torch.float32, device=self.device)
        logits, _, _, _ = self.net(x)
        scores = self._logits_to_scores(logits)
        return scores[0] if single else scores

    @torch.no_grad()
    def inspect(self, user_vector: np.ndarray, sample_seed: int | None = None) -> dict:
        """Return latent distribution (mu, logvar, z) and output scores for the pipeline view."""
        self.net.eval()
        x = torch.tensor(user_vector[None, :], dtype=torch.float32, device=self.device)
        mu, logvar = self.net.encode(x)
        if sample_seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(sample_seed)
            eps = torch.randn(mu.shape, generator=gen, device=self.device)
            z = mu + eps * torch.exp(0.5 * logvar)
        else:
            z = mu
        logits = self.net.decode(z)
        scores = self._logits_to_scores(logits)
        return {
            "input": user_vector.astype(np.float32),
            "mu": mu[0].cpu().numpy(),
            "logvar": logvar[0].cpu().numpy(),
            "z": z[0].cpu().numpy(),
            "logits": logits[0].cpu().numpy(),
            "scores": scores[0],
        }

    @torch.no_grad()
    def generate_synthetic_users(
        self, n_users: int = 5, likes_per_user: int = 35, seed: int = 123
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Sample random latent codes z ~ N(0, I) and decode them into synthetic user profiles.
        Returns (binary_profiles, continuous_probabilities).
        """
        self.net.eval()
        gen = torch.Generator(device=self.device).manual_seed(seed)
        z = torch.randn((n_users, self.latent_dim), generator=gen, device=self.device)
        logits = self.net.decode(z)
        probs = F.softmax(logits, dim=1).cpu().numpy()

        rng = np.random.default_rng(seed)
        profiles = np.zeros((n_users, self.num_items), dtype=np.float32)
        for i in range(n_users):
            p = probs[i] / probs[i].sum()
            chosen = rng.choice(
                self.num_items,
                size=min(likes_per_user, self.num_items),
                replace=False,
                p=p,
            )
            profiles[i, chosen] = 1.0

        norm_scores = probs / np.maximum(probs.max(axis=1, keepdims=True), 1e-8)
        return profiles, norm_scores

    def state_dict(self) -> dict:
        return {
            "num_items": self.num_items,
            "hidden_dim": self.hidden_dim,
            "latent_dim": self.latent_dim,
            "dropout_prob": self.dropout_prob,
            "max_beta": self.max_beta,
            "weights": self.net.state_dict(),
            "loss_history": self.loss_history,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "VAERecommender":
        model = cls(
            num_items=state["num_items"],
            hidden_dim=state["hidden_dim"],
            latent_dim=state["latent_dim"],
            dropout_prob=state["dropout_prob"],
            max_beta=state.get("max_beta", 0.2),
        )
        model.net.load_state_dict(state["weights"])
        model.net.eval()
        model.loss_history = state.get("loss_history", [])
        return model


# ---------------------------------------------------------------------------
# 5. Conditional Generative Adversarial Network (GAN)
# ---------------------------------------------------------------------------
class _GeneratorNet(nn.Module):
    """Generates a full user interaction vector from random noise + partial user condition."""

    def __init__(self, num_items: int, noise_dim: int = 64, cond_dim: int = 128):
        super().__init__()
        self.cond_encoder = nn.Sequential(
            nn.Linear(num_items, cond_dim),
            nn.LeakyReLU(0.2),
        )
        self.net = nn.Sequential(
            nn.Linear(noise_dim + cond_dim, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, num_items),
            nn.Sigmoid(),
        )

    def forward(self, noise: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        cond_feat = self.cond_encoder(condition)
        combined = torch.cat([noise, cond_feat], dim=1)
        return self.net(combined)


class _DiscriminatorNet(nn.Module):
    """Distinguishes real user interaction vectors from generated ones given the condition."""

    def __init__(self, num_items: int, proj_dim: int = 128):
        super().__init__()
        self.vec_proj = nn.Linear(num_items, proj_dim)
        self.cond_proj = nn.Linear(num_items, proj_dim)
        self.net = nn.Sequential(
            nn.LeakyReLU(0.2),
            nn.Dropout(0.25),
            nn.Linear(proj_dim * 2, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(self, user_vec: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        v_feat = self.vec_proj(user_vec)
        c_feat = self.cond_proj(condition)
        combined = torch.cat([v_feat, c_feat], dim=1)
        return self.net(combined)


class GANRecommender:
    """
    Conditional GAN recommender:
    - Generator G(noise, condition) creates a user's full movie preference vector.
    - Discriminator D(vector, condition) judges whether the vector looks real or fake.
    """

    name = "GAN"

    def __init__(
        self,
        num_items: int,
        noise_dim: int = 64,
        cond_dim: int = 128,
        lr: float = 1e-3,
        epochs: int = 40,
        batch_size: int = 64,
        rec_weight: float = 8.0,
        seed: int = 42,
    ):
        self.num_items = num_items
        self.noise_dim = noise_dim
        self.cond_dim = cond_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.rec_weight = rec_weight
        self.seed = seed
        self.device = get_device()

        self.generator = _GeneratorNet(num_items, noise_dim, cond_dim).to(self.device)
        self.discriminator = _DiscriminatorNet(num_items).to(self.device)
        self.loss_history: list[dict[str, float]] = []

    def _sample_condition(self, batch_x: torch.Tensor) -> torch.Tensor:
        """Keep a random fraction of each user's likes to form the condition vector."""
        batch_size = batch_x.shape[0]
        keep_probs = torch.empty((batch_size, 1), device=batch_x.device).uniform_(
            0.1, 0.75
        )
        # Roughly 10% of the time, use an empty condition so G also learns unconditional generation.
        empty_mask = (torch.rand((batch_size, 1), device=batch_x.device) < 0.1).float()
        keep_probs = keep_probs * (1.0 - empty_mask)
        mask = (torch.rand_like(batch_x) < keep_probs).float()
        return batch_x * mask

    def fit(self, train_matrix: np.ndarray) -> "GANRecommender":
        torch.manual_seed(self.seed)
        self.generator.train()
        self.discriminator.train()

        opt_g = torch.optim.Adam(
            self.generator.parameters(), lr=self.lr, betas=(0.5, 0.999)
        )
        opt_d = torch.optim.Adam(
            self.discriminator.parameters(), lr=self.lr, betas=(0.5, 0.999)
        )
        bce_logits = nn.BCEWithLogitsLoss()

        tensor_x = torch.tensor(train_matrix, dtype=torch.float32)
        loader = DataLoader(
            TensorDataset(tensor_x), batch_size=self.batch_size, shuffle=True
        )

        self.loss_history = []
        for _ in range(self.epochs):
            sum_d = 0.0
            sum_g = 0.0

            for (real_x,) in loader:
                real_x = real_x.to(self.device)
                bs = real_x.shape[0]
                cond = self._sample_condition(real_x)

                # --- Step 1: Update Discriminator (tell real from generated vectors) ---
                opt_d.zero_grad()
                z = torch.randn((bs, self.noise_dim), device=self.device)
                fake_x = self.generator(z, cond).detach()

                # Small input jitter stops D from trivially rejecting continuous vs 0/1 values.
                real_in = (real_x + 0.05 * torch.randn_like(real_x)).clamp(0.0, 1.0)
                fake_in = (fake_x + 0.05 * torch.randn_like(fake_x)).clamp(0.0, 1.0)

                real_logits = self.discriminator(real_in, cond)
                fake_logits = self.discriminator(fake_in, cond)

                # Slight label smoothing (0.9) keeps GAN training stable on CPU.
                loss_d_real = bce_logits(
                    real_logits, torch.full_like(real_logits, 0.9)
                )
                loss_d_fake = bce_logits(fake_logits, torch.zeros_like(fake_logits))
                loss_d = 0.5 * (loss_d_real + loss_d_fake)
                loss_d.backward()
                opt_d.step()

                # --- Step 2: Update Generator (fool Discriminator + match real tastes) ---
                opt_g.zero_grad()
                z = torch.randn((bs, self.noise_dim), device=self.device)
                gen_x = self.generator(z, cond)
                gen_logits = self.discriminator(gen_x, cond)

                loss_adv = bce_logits(gen_logits, torch.ones_like(gen_logits))
                # Weighted BCE keeps positive likes sharp despite 97% sparse zeros.
                elem_bce = F.binary_cross_entropy(
                    gen_x.clamp(1e-6, 1.0 - 1e-6), real_x, reduction="none"
                )
                pos_weights = 1.0 + 4.0 * real_x
                loss_rec = torch.mean(elem_bce * pos_weights)

                loss_g = loss_adv + self.rec_weight * loss_rec
                loss_g.backward()
                opt_g.step()

                sum_d += float(loss_d.item()) * bs
                sum_g += float(loss_g.item()) * bs

            n = len(train_matrix)
            self.loss_history.append({"d_loss": sum_d / n, "g_loss": sum_g / n})

        self.generator.eval()
        self.discriminator.eval()
        return self

    @torch.no_grad()
    def predict_scores(self, user_vectors: np.ndarray) -> np.ndarray:
        self.generator.eval()
        single = user_vectors.ndim == 1
        arr = user_vectors[None, :] if single else user_vectors
        cond = torch.tensor(arr, dtype=torch.float32, device=self.device)
        # Use zero noise at inference so recommendations are consistent across runs.
        z = torch.zeros((cond.shape[0], self.noise_dim), device=self.device)
        gen_scores = self.generator(z, cond).cpu().numpy()
        return gen_scores[0] if single else gen_scores

    @torch.no_grad()
    def inspect(
        self,
        user_vector: np.ndarray,
        real_reference: np.ndarray | None = None,
        noise_seed: int = 42,
    ) -> dict:
        """Return Generator and Discriminator signals for the step-by-step pipeline view."""
        self.generator.eval()
        self.discriminator.eval()

        cond = torch.tensor(
            user_vector[None, :], dtype=torch.float32, device=self.device
        )
        gen = torch.Generator(device=self.device).manual_seed(noise_seed)
        z = torch.randn((1, self.noise_dim), generator=gen, device=self.device)

        generated = self.generator(z, cond)
        fake_disc_prob = float(
            torch.sigmoid(self.discriminator(generated, cond)).item()
        )

        ref_vec = real_reference if real_reference is not None else user_vector
        ref_t = torch.tensor(ref_vec[None, :], dtype=torch.float32, device=self.device)
        real_disc_prob = float(torch.sigmoid(self.discriminator(ref_t, cond)).item())

        return {
            "noise": z[0].cpu().numpy(),
            "condition": user_vector.astype(np.float32),
            "generated_scores": generated[0].cpu().numpy(),
            "disc_fake_prob": fake_disc_prob,
            "disc_real_prob": real_disc_prob,
        }

    @torch.no_grad()
    def generate_synthetic_users(
        self, n_users: int = 5, likes_per_user: int = 35, seed: int = 123
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate synthetic user profiles from random noise with an empty condition.
        Returns (binary_profiles, continuous_scores, discriminator_realism_probs).
        """
        self.generator.eval()
        self.discriminator.eval()

        gen = torch.Generator(device=self.device).manual_seed(seed)
        z = torch.randn((n_users, self.noise_dim), generator=gen, device=self.device)
        cond = torch.zeros((n_users, self.num_items), device=self.device)

        raw_scores = self.generator(z, cond)
        disc_probs = torch.sigmoid(self.discriminator(raw_scores, cond)).squeeze(1)

        scores_np = raw_scores.cpu().numpy()
        disc_np = disc_probs.cpu().numpy()

        rng = np.random.default_rng(seed)
        profiles = np.zeros((n_users, self.num_items), dtype=np.float32)
        for i in range(n_users):
            p = scores_np[i] / np.maximum(scores_np[i].sum(), 1e-8)
            chosen = rng.choice(
                self.num_items,
                size=min(likes_per_user, self.num_items),
                replace=False,
                p=p,
            )
            profiles[i, chosen] = 1.0

        return profiles, scores_np, disc_np

    def state_dict(self) -> dict:
        return {
            "num_items": self.num_items,
            "noise_dim": self.noise_dim,
            "cond_dim": self.cond_dim,
            "rec_weight": self.rec_weight,
            "generator_weights": self.generator.state_dict(),
            "discriminator_weights": self.discriminator.state_dict(),
            "loss_history": self.loss_history,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "GANRecommender":
        model = cls(
            num_items=state["num_items"],
            noise_dim=state["noise_dim"],
            cond_dim=state["cond_dim"],
            rec_weight=state.get("rec_weight", 8.0),
        )
        model.generator.load_state_dict(state["generator_weights"])
        model.discriminator.load_state_dict(state["discriminator_weights"])
        model.generator.eval()
        model.discriminator.eval()
        model.loss_history = state.get("loss_history", [])
        return model


if __name__ == "__main__":
    from data import load_data

    ds = load_data()
    models = [
        PopularityRecommender(ds.num_items).fit(ds.train_matrix),
        ItemCFRecommender(ds.num_items).fit(ds.train_matrix),
        DenoisingAutoencoderRecommender(ds.num_items, epochs=30).fit(ds.train_matrix),
        VAERecommender(ds.num_items, epochs=40).fit(ds.train_matrix),
        GANRecommender(ds.num_items, epochs=35).fit(ds.train_matrix),
    ]

    sample_user = ds.train_matrix[0]
    for m in models:
        s = m.predict_scores(sample_user)
        idx, val = top_k_from_scores(s, seen_mask=sample_user, top_k=5)
        titles = ds.movies_df.iloc[idx]["title"].tolist()
        print(f"{m.name}: {list(zip(titles, np.round(val, 3)))}")

    # Quick check of synthetic user generation
    vae_syn, _ = models[3].generate_synthetic_users(n_users=2)
    gan_syn, _, disc_p = models[4].generate_synthetic_users(n_users=2)
    print(f"VAE synthetic likes: {vae_syn.sum(axis=1)}")
    print(f"GAN synthetic likes: {gan_syn.sum(axis=1)}, disc_probs: {np.round(disc_p, 3)}")
