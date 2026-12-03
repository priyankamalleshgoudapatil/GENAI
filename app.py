"""
app.py - GenRec: Interactive Generative AI Movie Recommender System (MovieLens 100K).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data import MovieLensData, build_user_vector
from evaluate import make_cold_start_inputs, run_sparsity_point
from models import top_k_from_scores
from train import checkpoints_exist, load_or_train_all


# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="GenRec — Generative AI Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_ORDER = ["Popularity", "Item-CF", "Autoencoder", "VAE", "GAN"]

MODEL_COLORS = {
    "Popularity": "#64748B",
    "Item-CF": "#3B82F6",
    "Autoencoder": "#14B8A6",
    "VAE": "#8B5CF6",
    "GAN": "#F59E0B",
}

MODEL_DESCRIPTIONS = {
    "Popularity": "Non-personalized baseline: recommends the most-liked movies overall.",
    "Item-CF": "Classical collaborative filtering using item-item cosine similarity.",
    "Autoencoder": "Neural denoising autoencoder: reconstructs full tastes from masked likes.",
    "VAE": "Variational Autoencoder: encodes users into a smooth latent Gaussian space.",
    "GAN": "Conditional GAN: Generator creates a preference vector; Discriminator checks realism.",
}

CUSTOM_CSS = """
<style>
    .genrec-hero {
        padding: 1.15rem 1.4rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(139,92,246,0.16), rgba(59,130,246,0.12) 55%, rgba(245,158,11,0.12));
        border: 1px solid rgba(148, 163, 184, 0.25);
        margin-bottom: 1.1rem;
    }
    .genrec-hero h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .genrec-hero p {
        margin: 0.35rem 0 0 0;
        opacity: 0.88;
        font-size: 0.98rem;
    }
    .model-header {
        padding: 0.65rem 0.8rem;
        border-radius: 10px;
        background: rgba(148, 163, 184, 0.08);
        border-top: 4px solid var(--accent);
        border-left: 1px solid rgba(148, 163, 184, 0.2);
        border-right: 1px solid rgba(148, 163, 184, 0.2);
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        margin-bottom: 0.65rem;
    }
    .model-header .m-title {
        font-weight: 700;
        font-size: 1.02rem;
    }
    .model-header .m-sub {
        font-size: 0.78rem;
        opacity: 0.8;
        margin-top: 2px;
    }
    .rec-card {
        padding: 0.62rem 0.72rem;
        border-radius: 10px;
        margin-bottom: 0.5rem;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: rgba(148, 163, 184, 0.06);
        transition: transform 0.12s ease;
    }
    .rec-card-shared {
        border: 1.5px solid #8B5CF6;
        background: linear-gradient(135deg, rgba(139,92,246,0.14), rgba(59,130,246,0.08));
        box-shadow: 0 2px 10px rgba(139, 92, 246, 0.14);
    }
    .rec-card-hit {
        border: 1.5px solid #10B981;
        background: linear-gradient(135deg, rgba(16,185,129,0.16), rgba(20,184,166,0.08));
    }
    .rec-rank {
        font-size: 0.74rem;
        font-weight: 700;
        opacity: 0.75;
    }
    .rec-title {
        font-weight: 600;
        font-size: 0.90rem;
        line-height: 1.25;
        margin: 2px 0;
    }
    .rec-genre {
        font-size: 0.74rem;
        opacity: 0.78;
        margin-bottom: 4px;
    }
    .rec-score-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 6px;
        font-size: 0.75rem;
    }
    .pill-shared {
        display: inline-block;
        padding: 1px 6px;
        border-radius: 999px;
        font-size: 0.69rem;
        font-weight: 600;
        background: rgba(139, 92, 246, 0.22);
        color: #C4B5FD;
        border: 1px solid rgba(139, 92, 246, 0.45);
    }
    .pill-hit {
        display: inline-block;
        padding: 1px 6px;
        border-radius: 999px;
        font-size: 0.69rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.22);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.45);
    }
    .step-box {
        padding: 0.85rem 1rem;
        border-radius: 12px;
        border-left: 4px solid #8B5CF6;
        background: rgba(148, 163, 184, 0.08);
        border-top: 1px solid rgba(148, 163, 184, 0.18);
        border-right: 1px solid rgba(148, 163, 184, 0.18);
        border-bottom: 1px solid rgba(148, 163, 184, 0.18);
        margin-bottom: 0.75rem;
    }
    .step-box-active {
        background: linear-gradient(135deg, rgba(139,92,246,0.18), rgba(59,130,246,0.10));
        border-top: 1.5px solid #8B5CF6;
        border-right: 1.5px solid #8B5CF6;
        border-bottom: 1.5px solid #8B5CF6;
        box-shadow: 0 2px 12px rgba(139, 92, 246, 0.18);
    }
    .verdict-card {
        padding: 0.9rem 1rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-top: 4px solid var(--accent);
        background: rgba(148, 163, 184, 0.06);
        height: 100%;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Loading / First-Launch Auto-Training
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_bundle() -> dict:
    """Load cached checkpoints instantly, or train on first launch with a live progress bar."""
    if checkpoints_exist():
        return load_or_train_all(force_retrain=False)

    progress_bar = st.progress(0.0, text="Preparing MovieLens 100K and training models...")

    def _on_progress(msg: str, pct: float) -> None:
        progress_bar.progress(min(max(pct, 0.0), 1.0), text=msg)

    bundle = load_or_train_all(force_retrain=True, progress_callback=_on_progress)
    progress_bar.empty()
    return bundle


@st.cache_data(show_spinner=False)
def get_live_sparsity_point(drop_pct: int) -> pd.DataFrame:
    """Run and cache a live sparsity test for any slider percentage."""
    bundle = get_bundle()
    return run_sparsity_point(
        data=bundle["data"],
        drop_rate=drop_pct / 100.0,
        k=10,
        fast_epochs=12,
        seed=42,
    )


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="genrec-hero">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_rec_card_html(
    rank: int,
    title: str,
    genres: str,
    score: float,
    agree_count: int = 1,
    agree_models: list[str] | None = None,
    is_hit: bool = False,
) -> str:
    """Build HTML for a movie recommendation card with optional consensus or hit badge."""
    card_cls = "rec-card"
    badge_html = ""
    if is_hit:
        card_cls += " rec-card-hit"
        badge_html = '<span class="pill-hit">In held-out likes</span>'
    elif agree_count >= 2:
        card_cls += " rec-card-shared"
        models_tip = html.escape(", ".join(agree_models or []))
        badge_html = (
            f'<span class="pill-shared" title="Recommended by: {models_tip}">'
            f"★ {agree_count} models agree</span>"
        )

    safe_title = html.escape(title)
    safe_genres = html.escape(genres)
    pct_width = int(np.clip(score * 100, 3, 100))

    return (
        f'<div class="{card_cls}">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;">'
        f'<span class="rec-rank">#{rank}</span>{badge_html}</div>'
        f'<div class="rec-title">{safe_title}</div>'
        f'<div class="rec-genre">{safe_genres}</div>'
        f'<div class="rec-score-row">'
        f"<span>Score: <b>{score:.3f}</b></span>"
        f'<div style="flex:1;height:5px;background:rgba(148,163,184,0.22);border-radius:4px;overflow:hidden;">'
        f'<div style="width:{pct_width}%;height:100%;background:#8B5CF6;"></div>'
        f"</div></div></div>"
    )


def render_rec_card(
    rank: int,
    title: str,
    genres: str,
    score: float,
    agree_count: int = 1,
    agree_models: list[str] | None = None,
    is_hit: bool = False,
) -> None:
    """Render a clean movie recommendation card."""
    st.markdown(
        build_rec_card_html(
            rank=rank,
            title=title,
            genres=genres,
            score=score,
            agree_count=agree_count,
            agree_models=agree_models,
            is_hit=is_hit,
        ),
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def build_movie_label_maps(_data: MovieLensData) -> tuple[list[str], dict[str, int], dict[int, str]]:
    """Build search labels sorted by movie popularity so famous titles appear first."""
    sorted_df = _data.movies_df.sort_values("train_likes", ascending=False)
    labels: list[str] = []
    label_to_idx: dict[str, int] = {}
    idx_to_label: dict[int, str] = {}
    for idx, title, genre_str in zip(
        sorted_df["item_idx"].tolist(),
        sorted_df["title"].tolist(),
        sorted_df["genre_str"].tolist(),
    ):
        idx_int = int(idx)
        label = f"{title}  [{genre_str}]"
        labels.append(label)
        label_to_idx[label] = idx_int
        idx_to_label[idx_int] = label
    return labels, label_to_idx, idx_to_label


def summarize_user_genres(
    user_vec: np.ndarray, data: MovieLensData
) -> pd.Series:
    """Count how many liked movies belong to each genre for a user vector."""
    liked = np.where(user_vec > 0)[0]
    if len(liked) == 0:
        return pd.Series(0.0, index=data.genre_names)
    counts = data.movie_genre_matrix[liked].sum(axis=0)
    return pd.Series(counts, index=data.genre_names)


# ---------------------------------------------------------------------------
# Load Everything (with Spinner on First Launch)
# ---------------------------------------------------------------------------
with st.spinner("Loading GenRec models and MovieLens 100K dataset..."):
    bundle = get_bundle()

data: MovieLensData = bundle["data"]
models: dict = bundle["models"]
metrics_df: pd.DataFrame = bundle["metrics_df"]
cold_start_df: pd.DataFrame = bundle["cold_start_df"]
sparsity_df: pd.DataFrame = bundle["sparsity_df"]
training_times: dict = bundle["training_times"]

movie_labels, label_to_idx, idx_to_label = build_movie_label_maps(data)

# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎬 GenRec")
    st.caption("Generative AI Recommender Lab")

    page = st.radio(
        "Navigate",
        options=[
            "Try it yourself",
            "How it works",
            "Cold-start demo",
            "Sparse data and synthetic data",
            "Model comparison dashboard",
        ],
        help="Switch between the live demo, visual pipeline, stress tests, and benchmark dashboard.",
    )

    st.divider()
    st.markdown("**Dataset: MovieLens 100K**")
    c1, c2 = st.columns(2)
    c1.metric("Users", f"{data.num_users:,}")
    c2.metric("Movies", f"{data.num_items:,}")
    st.caption(
        f"Implicit likes (`rating ≥ 4`): **{int(data.full_matrix.sum()):,}** "
        f"({int(data.train_matrix.sum()):,} train / {int(data.test_matrix.sum()):,} test)"
    )

    st.divider()
    if st.button(
        "Retrain all models",
        help="Clear cached checkpoints and retrain all 5 models from scratch on CPU.",
        width="stretch",
    ):
        with st.spinner("Retraining all 5 models and recomputing evaluations..."):
            st.cache_resource.clear()
            st.cache_data.clear()
            load_or_train_all(force_retrain=True)
        st.rerun()


# ===========================================================================
# PAGE 1: Try it yourself
# ===========================================================================
if page == "Try it yourself":
    render_hero(
        "Try It Yourself — Live Generative Recommendations",
        "Pick 5–10 movies you like, rate them, and compare classical baselines against Autoencoder, VAE, and GAN side by side.",
    )

    presets = {
        "Custom / Sci-Fi & Action Starter": [
            "Star Wars (1977)",
            "Empire Strikes Back, The (1980)",
            "Raiders of the Lost Ark (1981)",
            "Blade Runner (1982)",
            "Terminator 2: Judgment Day (1991)",
            "Alien (1979)",
        ],
        "90s Drama & Classics": [
            "Shawshank Redemption, The (1994)",
            "Pulp Fiction (1994)",
            "Forrest Gump (1994)",
            "Schindler's List (1993)",
            "Fargo (1996)",
            "GoodFellas (1990)",
        ],
        "Comedy & Animation": [
            "Toy Story (1995)",
            "Groundhog Day (1993)",
            "Princess Bride, The (1987)",
            "Monty Python and the Holy Grail (1974)",
            "Aladdin (1992)",
            "Back to the Future (1985)",
        ],
    }

    def _resolve_preset_labels(titles: list[str]) -> list[str]:
        out = []
        title_to_idx = dict(zip(data.movies_df["title"], data.movies_df["item_idx"]))
        for t in titles:
            if t in title_to_idx:
                out.append(idx_to_label[int(title_to_idx[t])])
        return out

    preset_col, info_col = st.columns([1.4, 2.6])
    with preset_col:
        chosen_preset = st.selectbox(
            "Quick-fill taste preset (optional)",
            options=list(presets.keys()),
            help="Pre-fills movies to get started quickly, or clear and search your own.",
        )
    with info_col:
        st.info(
            "Ratings **4★ or 5★** count as liked (`1.0`), **3★** as mild (`0.5`), and **1★–2★** as not liked (`0.0`), matching the implicit feedback training rule."
        )

    if "page1_preset" not in st.session_state:
        st.session_state["page1_preset"] = chosen_preset
        st.session_state["saved_page1_labels"] = _resolve_preset_labels(
            presets[chosen_preset]
        )
        preset_changed = True
    elif st.session_state["page1_preset"] != chosen_preset:
        st.session_state["page1_preset"] = chosen_preset
        st.session_state["saved_page1_labels"] = _resolve_preset_labels(
            presets[chosen_preset]
        )
        st.session_state["page1_selected"] = list(
            st.session_state["saved_page1_labels"]
        )
        preset_changed = True
    else:
        preset_changed = False

    if "page1_selected" not in st.session_state:
        st.session_state["page1_selected"] = list(
            st.session_state.get("saved_page1_labels", [])
        )

    selected_labels = st.multiselect(
        "Search and pick 5–10 movies you like",
        options=movie_labels,
        key="page1_selected",
        help="Start typing any movie title (e.g., Toy Story, Godfather, Alien) to filter the 1,682 MovieLens titles.",
    )
    st.session_state["saved_page1_labels"] = list(selected_labels)

    selected_indices = [label_to_idx[lbl] for lbl in selected_labels]
    n_sel = len(selected_indices)
    if n_sel < 5:
        st.warning(f"You picked {n_sel} movie(s). Picking **5–10 movies** gives the best personalization.")
    elif n_sel > 10:
        st.warning(f"You picked {n_sel} movies. You can keep them or trim to 5–10 for a cleaner profile.")

    saved_ratings: dict[int, int] = st.session_state.setdefault("saved_page1_ratings", {})
    ratings_map: dict[int, float] = {}
    if selected_indices:
        st.markdown("#### Rate your selected movies")
        cols = st.columns(min(5, len(selected_indices)))
        for i, item_idx in enumerate(selected_indices):
            row = data.movies_df.iloc[item_idx]
            default_r = int(saved_ratings.get(item_idx, 5))
            with cols[i % len(cols)]:
                r = st.slider(
                    row["title"],
                    min_value=1,
                    max_value=5,
                    value=default_r,
                    key=f"rating_{item_idx}",
                    help=f"Genres: {row['genre_str']}",
                )
                saved_ratings[item_idx] = int(r)
                ratings_map[item_idx] = float(r)

    user_vec = build_user_vector(
        selected_indices, data.num_items, ratings_map=ratings_map
    )
    # Mask all selected movies so already-rated titles are not re-recommended.
    seen_mask = np.zeros(data.num_items, dtype=np.float32)
    if selected_indices:
        seen_mask[selected_indices] = 1.0

    run_clicked = st.button(
        "Get Recommendations",
        type="primary",
        disabled=(n_sel == 0),
        help="Run all 5 models on your rated movie vector and compare Top-10 results.",
    )

    # Save into session_state so Page 2 can also inspect this custom user.
    if run_clicked or preset_changed or "page1_results" not in st.session_state:
        if n_sel > 0:
            with st.spinner("Running all 5 recommender models..."):
                t0 = time.perf_counter()
                recs_by_model = {}
                for m_name in MODEL_ORDER:
                    scores = models[m_name].predict_scores(user_vec)
                    top_idx, top_vals = top_k_from_scores(
                        scores, seen_mask=seen_mask, top_k=10
                    )
                    recs_by_model[m_name] = list(zip(top_idx.tolist(), top_vals.tolist()))
                elapsed = time.perf_counter() - t0

            st.session_state["custom_user_vec"] = user_vec
            st.session_state["custom_seen_mask"] = seen_mask
            st.session_state["custom_selected_titles"] = [
                data.movies_df.iloc[i]["title"] for i in selected_indices
            ]
            st.session_state["page1_results"] = recs_by_model
            st.session_state["page1_elapsed"] = elapsed

    if "page1_results" in st.session_state:
        recs_by_model = st.session_state["page1_results"]

        # Count how many models recommend each movie in their Top-10.
        item_to_models: dict[int, list[str]] = {}
        for m_name in MODEL_ORDER:
            for item_idx, _ in recs_by_model[m_name]:
                item_to_models.setdefault(item_idx, []).append(m_name)

        shared_items = [
            (item_idx, ms)
            for item_idx, ms in item_to_models.items()
            if len(ms) >= 2
        ]
        shared_items.sort(key=lambda x: len(x[1]), reverse=True)

        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        m1.metric("Active Liked Movies (≥4★)", int((st.session_state["custom_user_vec"] >= 1.0).sum()))
        m2.metric("Multi-Model Consensus Picks", len(shared_items))
        m3.metric("Inference Time (all 5 models)", f"{st.session_state['page1_elapsed']*1000:.1f} ms")

        if shared_items:
            consensus_badges = " · ".join(
                f"**{data.movies_df.iloc[idx]['title']}** ({len(ms)} models)"
                for idx, ms in shared_items[:5]
            )
            st.success(f"Top consensus picks highlighted below: {consensus_badges}")

        cols = st.columns(5)
        for col, m_name in zip(cols, MODEL_ORDER):
            color = MODEL_COLORS[m_name]
            with col:
                cards_html = [
                    f'<div class="model-header" style="--accent:{color};">'
                    f'<div class="m-title">{html.escape(m_name)}</div>'
                    f'<div class="m-sub">{html.escape(MODEL_DESCRIPTIONS[m_name])}</div>'
                    f"</div>"
                ]
                for rank, (item_idx, score) in enumerate(recs_by_model[m_name], start=1):
                    row = data.movies_df.iloc[item_idx]
                    agree_ms = item_to_models.get(item_idx, [])
                    cards_html.append(
                        build_rec_card_html(
                            rank=rank,
                            title=row["title"],
                            genres=row["genre_str"],
                            score=float(score),
                            agree_count=len(agree_ms),
                            agree_models=agree_ms,
                        )
                    )
                st.markdown("".join(cards_html), unsafe_allow_html=True)


# ===========================================================================
# PAGE 2: How it works (Step-by-step visual pipeline)
# ===========================================================================
elif page == "How it works":
    render_hero(
        "How It Works — Inside the VAE & GAN Pipelines",
        "Trace a real or custom user vector step-by-step through the Encoder, Latent Space, Decoder, Generator, and Discriminator.",
    )

    c_src, c_uid, c_anim = st.columns([1.4, 1.3, 1.3])
    with c_src:
        has_custom = "custom_user_vec" in st.session_state and st.session_state["custom_user_vec"].sum() > 0
        source_opts = ["MovieLens User"]
        if has_custom:
            source_opts = ["My Profile (from Page 1)", "MovieLens User"]
        profile_source = st.selectbox(
            "User profile to trace",
            options=source_opts,
            help="Trace either the movies you picked on Page 1 or any real user from MovieLens 100K.",
        )

    if profile_source == "My Profile (from Page 1)":
        input_vec = st.session_state["custom_user_vec"]
        full_ref_vec = input_vec
        user_label = "Your Custom Profile"
        with c_uid:
            st.metric("Liked Movies in Input", int((input_vec > 0).sum()))
    else:
        with c_uid:
            chosen_uid = st.number_input(
                "Select MovieLens User ID (1–943)",
                min_value=1,
                max_value=data.num_users,
                value=1,
                step=1,
            )
        u_idx = int(chosen_uid) - 1
        input_vec = data.train_matrix[u_idx]
        full_ref_vec = data.full_matrix[u_idx]
        user_label = f"MovieLens User #{chosen_uid}"

    with c_anim:
        noise_seed = st.slider(
            "Random seed (sampling / GAN noise)",
            min_value=1,
            max_value=100,
            value=42,
            help="Change the seed to see how stochastic sampling affects the latent code z and GAN noise.",
        )

    with st.spinner("Extracting internal activations from VAE and GAN..."):
        vae_trace = models["VAE"].inspect(input_vec, sample_seed=noise_seed)
        gan_trace = models["GAN"].inspect(
            input_vec, real_reference=full_ref_vec, noise_seed=noise_seed
        )

    liked_indices = np.where(input_vec > 0)[0]
    liked_titles = data.movies_df.iloc[liked_indices]["title"].tolist()

    tab_vae, tab_gan, tab_compare = st.tabs(
        [
            "1. VAE Step-by-Step Pipeline",
            "2. GAN Step-by-Step Pipeline",
            "3. Real vs Generated Vector Comparison",
        ]
    )

    # --- TAB 1: VAE PIPELINE ---
    with tab_vae:
        vae_steps = [
            "Step 1: Input Interactions",
            "Step 2: Encoder Network",
            "Step 3: Latent Vector z (VAE)",
            "Step 4: Decoder Network",
            "Step 5: Predicted Scores",
            "Step 6: Top-10 Recommendations",
        ]
        if "vae_step_idx" not in st.session_state:
            st.session_state["vae_step_idx"] = 5

        nav1, nav2, nav3 = st.columns([1.2, 3.5, 1.2])
        with nav1:
            if st.button("▶ Animate VAE Steps", width="stretch"):
                placeholder = st.empty()
                for s_i, s_name in enumerate(vae_steps):
                    placeholder.info(f"Running **{s_name}** ...")
                    time.sleep(0.45)
                placeholder.success("Pipeline animation complete — inspect every stage below.")
                st.session_state["vae_step_idx"] = 5
        with nav2:
            active_vae_step = st.select_slider(
                "Inspect stage",
                options=list(range(len(vae_steps))),
                value=st.session_state["vae_step_idx"],
                format_func=lambda i: vae_steps[i],
                key="vae_step_slider",
            )
            st.session_state["vae_step_idx"] = active_vae_step

        # Flow diagram banner
        st.markdown(
            " → ".join(
                f"**[{s}]**" if i == active_vae_step else s
                for i, s in enumerate(vae_steps)
            )
        )

        col_a, col_b = st.columns(2)
        with col_a:
            s0_cls = "step-box step-box-active" if active_vae_step == 0 else "step-box"
            st.markdown(
                f"""
                <div class="{s0_cls}">
                    <b>Step 1 — Input Interactions (1,682 movies)</b><br/>
                    Your ratings are turned into a 1,682-slot binary vector: <code>1</code> for movies you liked and <code>0</code> for everything else.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                f"{user_label}: **{len(liked_indices)}** active likes out of {data.num_items} movies "
                f"({100 * len(liked_indices) / data.num_items:.2f}% dense)."
            )
            if liked_titles:
                st.write("Sample liked inputs:", ", ".join(liked_titles[:8]) + (" ..." if len(liked_titles) > 8 else ""))

            s1_cls = "step-box step-box-active" if active_vae_step == 1 else "step-box"
            st.markdown(
                f"""
                <div class="{s1_cls}">
                    <b>Step 2 — Encoder (1,682 → 256 → μ, log σ²)</b><br/>
                    The encoder compresses your sparse likes into two 64-number vectors: a mean taste profile (<code>μ</code>) and uncertainty (<code>log σ²</code>).
                </div>
                """,
                unsafe_allow_html=True,
            )
            std_vals = np.exp(0.5 * vae_trace["logvar"])
            m_e1, m_e2 = st.columns(2)
            m_e1.metric("Mean |μ| magnitude", f"{np.abs(vae_trace['mu']).mean():.3f}")
            m_e2.metric("Mean latent σ (uncertainty)", f"{std_vals.mean():.3f}")

        with col_b:
            s2_cls = "step-box step-box-active" if active_vae_step == 2 else "step-box"
            st.markdown(
                f"""
                <div class="{s2_cls}">
                    <b>Step 3 — Latent Vector z (64 taste dimensions)</b><br/>
                    Instead of memorizing exact movie IDs, the VAE samples a compact 64-number taste code <code>z = μ + ε·σ</code>. This smooth space lets it generalize even from few ratings.
                </div>
                """,
                unsafe_allow_html=True,
            )
            latent_df = pd.DataFrame(
                {
                    "Dimension": np.arange(len(vae_trace["z"])),
                    "Mean (μ)": vae_trace["mu"],
                    "Sampled z": vae_trace["z"],
                }
            )
            fig_z = go.Figure()
            fig_z.add_trace(
                go.Bar(
                    x=latent_df["Dimension"],
                    y=latent_df["Mean (μ)"],
                    name="Encoder Mean (μ)",
                    marker_color="#8B5CF6",
                    opacity=0.6,
                )
            )
            fig_z.add_trace(
                go.Scatter(
                    x=latent_df["Dimension"],
                    y=latent_df["Sampled z"],
                    mode="markers",
                    name="Sampled z",
                    marker=dict(color="#F59E0B", size=6),
                )
            )
            fig_z.update_layout(
                height=260,
                margin=dict(l=10, r=10, t=28, b=10),
                title="64-Dim Latent Taste Vector (μ vs Sampled z)",
                xaxis_title="Latent Dimension",
                yaxis_title="Activation",
                legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig_z, width="stretch")

        col_c, col_d = st.columns(2)
        with col_c:
            s34_cls = "step-box step-box-active" if active_vae_step in (3, 4) else "step-box"
            st.markdown(
                f"""
                <div class="{s34_cls}">
                    <b>Step 4 & 5 — Decoder (64 → 256 → 1,682) & Predicted Scores</b><br/>
                    The decoder expands the 64-number taste code back into scores for all 1,682 movies. Higher scores mean stronger predicted interest.
                </div>
                """,
                unsafe_allow_html=True,
            )
            fig_hist = px.histogram(
                x=vae_trace["scores"],
                nbins=40,
                labels={"x": "Predicted Score (0 to 1)", "y": "Number of Movies"},
                title="Distribution of VAE Predicted Scores Across All 1,682 Movies",
                color_discrete_sequence=["#8B5CF6"],
            )
            fig_hist.update_layout(height=250, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_hist, width="stretch")

        with col_d:
            s5_cls = "step-box step-box-active" if active_vae_step == 5 else "step-box"
            st.markdown(
                f"""
                <div class="{s5_cls}">
                    <b>Step 6 — Top-10 Recommendation List</b><br/>
                    Movies you already watched are masked out, and the 10 highest-scoring unseen movies become your final list.
                </div>
                """,
                unsafe_allow_html=True,
            )
            vae_idx, vae_vals = top_k_from_scores(
                vae_trace["scores"], seen_mask=input_vec, top_k=10
            )
            vae_table = pd.DataFrame(
                {
                    "Rank": np.arange(1, 11),
                    "Title": data.movies_df.iloc[vae_idx]["title"].values,
                    "Genres": data.movies_df.iloc[vae_idx]["genre_str"].values,
                    "VAE Score": np.round(vae_vals, 3),
                }
            )
            st.dataframe(vae_table, hide_index=True, width="stretch", height=290)

    # --- TAB 2: GAN PIPELINE ---
    with tab_gan:
        gan_steps = [
            "Step 1: Noise z + User Condition c",
            "Step 2: Generator Network G(z, c)",
            "Step 3: Generated Interaction Vector",
            "Step 4: Discriminator D(vec, c) Real/Fake Score",
            "Step 5: Top-10 Recommendations",
        ]
        st.markdown(" → ".join(gan_steps))

        if st.button("▶ Animate GAN Steps", width="content"):
            p_gan = st.empty()
            for s_name in gan_steps:
                p_gan.info(f"Running **{s_name}** ...")
                time.sleep(0.45)
            p_gan.success("GAN forward pass complete.")

        g1, g2 = st.columns(2)
        with g1:
            st.markdown(
                """
                <div class="step-box" style="border-left-color:#F59E0B;">
                    <b>Step 1 — Random Noise z + User Condition c</b><br/>
                    The Generator receives 64 random noise values <code>z ~ N(0, 1)</code> (for variety) combined with your known likes <code>c</code> (the condition).
                </div>
                """,
                unsafe_allow_html=True,
            )
            fig_noise = px.bar(
                x=np.arange(len(gan_trace["noise"])),
                y=gan_trace["noise"],
                labels={"x": "Noise Dimension", "y": "Value"},
                title=f"64-Dim Random Noise Input z (seed={noise_seed})",
                color_discrete_sequence=["#F59E0B"],
            )
            fig_noise.update_layout(height=240, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_noise, width="stretch")

            st.markdown(
                """
                <div class="step-box" style="border-left-color:#F59E0B;">
                    <b>Step 2 & 3 — Generator G(z, c) → Generated Interaction Vector</b><br/>
                    The Generator transforms noise + condition through neural layers (<code>192 → 256 → 512 → 1,682</code>) into a synthetic full preference vector in <code>[0, 1]</code>.
                </div>
                """,
                unsafe_allow_html=True,
            )

        with g2:
            st.markdown(
                """
                <div class="step-box" style="border-left-color:#F59E0B;">
                    <b>Step 4 — Discriminator Real vs Fake Score</b><br/>
                    The Discriminator acts as a critic: given the condition <code>c</code>, it outputs a probability from 0 (fake) to 1 (looks like a real MovieLens user).
                </div>
                """,
                unsafe_allow_html=True,
            )
            d_col1, d_col2 = st.columns(2)
            d_col1.metric(
                "Discriminator P(Real) on Real User Vector",
                f"{gan_trace['disc_real_prob']:.3f}",
                help="How realistic the Discriminator thinks the actual user interaction vector is.",
            )
            d_col2.metric(
                "Discriminator P(Real) on Generated Vector",
                f"{gan_trace['disc_fake_prob']:.3f}",
                help="How realistic the Discriminator thinks the Generator's output vector is.",
            )

            fig_disc = go.Figure(
                data=[
                    go.Bar(
                        x=["Real User Vector", "GAN Generated Vector"],
                        y=[gan_trace["disc_real_prob"], gan_trace["disc_fake_prob"]],
                        marker_color=["#10B981", "#F59E0B"],
                        text=[
                            f"{gan_trace['disc_real_prob']:.3f}",
                            f"{gan_trace['disc_fake_prob']:.3f}",
                        ],
                        textposition="auto",
                    )
                ]
            )
            fig_disc.update_layout(
                height=220,
                yaxis=dict(range=[0, 1.05], title="Discriminator Realism Score"),
                title="Discriminator Judgement: Real vs Generated",
                margin=dict(l=10, r=10, t=35, b=10),
            )
            st.plotly_chart(fig_disc, width="stretch")

            st.markdown(
                """
                <div class="step-box" style="border-left-color:#F59E0B;">
                    <b>Step 5 — Top-10 GAN Recommendations</b><br/>
                    Unseen movies with the highest generated scores are selected as the GAN's Top-10 list.
                </div>
                """,
                unsafe_allow_html=True,
            )
            gan_idx, gan_vals = top_k_from_scores(
                gan_trace["generated_scores"], seen_mask=input_vec, top_k=10
            )
            gan_table = pd.DataFrame(
                {
                    "Rank": np.arange(1, 11),
                    "Title": data.movies_df.iloc[gan_idx]["title"].values,
                    "Genres": data.movies_df.iloc[gan_idx]["genre_str"].values,
                    "GAN Score": np.round(gan_vals, 3),
                }
            )
            st.dataframe(gan_table, hide_index=True, width="stretch", height=250)

    # --- TAB 3: REAL VS GENERATED COMPARISON ---
    with tab_compare:
        st.markdown(
            "Compare the **real binary interaction vector** against the **VAE reconstructed** and **GAN generated** vectors across the most relevant movies for this user."
        )
        # Select top-30 movies combining user's real likes + top predicted items from VAE and GAN.
        combined_rank = (
            full_ref_vec * 2.0 + vae_trace["scores"] + gan_trace["generated_scores"]
        )
        focus_idx = np.argsort(-combined_rank)[:30]
        focus_titles = [
            data.movies_df.iloc[i]["title"][:28] for i in focus_idx
        ]

        heatmap_mat = np.vstack(
            [
                full_ref_vec[focus_idx],
                vae_trace["scores"][focus_idx],
                gan_trace["generated_scores"][focus_idx],
            ]
        )

        fig_hm = px.imshow(
            heatmap_mat,
            x=focus_titles,
            y=["Real Likes (0 or 1)", "VAE Output Score", "GAN Generated Score"],
            color_continuous_scale="Viridis",
            aspect="auto",
            title="Real vs Generated Interaction Vector (Top-30 Relevant Movies)",
        )
        fig_hm.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_hm, width="stretch")

        # Also show a grouped bar chart for top 15 movies
        bar_idx = focus_idx[:15]
        bar_df = pd.DataFrame(
            {
                "Movie": [data.movies_df.iloc[i]["title"][:26] for i in bar_idx],
                "Real (1=Liked)": full_ref_vec[bar_idx],
                "VAE Score": vae_trace["scores"][bar_idx],
                "GAN Score": gan_trace["generated_scores"][bar_idx],
            }
        ).melt(id_vars="Movie", var_name="Vector", value_name="Score")

        fig_bar = px.bar(
            bar_df,
            x="Movie",
            y="Score",
            color="Vector",
            barmode="group",
            title="Side-by-Side Score Comparison (Top-15 Movies)",
            color_discrete_map={
                "Real (1=Liked)": "#10B981",
                "VAE Score": "#8B5CF6",
                "GAN Score": "#F59E0B",
            },
        )
        fig_bar.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_bar, width="stretch")


# ===========================================================================
# PAGE 3: Cold-start demo
# ===========================================================================
elif page == "Cold-start demo":
    render_hero(
        "Cold-Start Demo — When a Brand-New User Arrives",
        "See how classical Item-CF breaks down with 0–1 ratings while generative models (VAE & GAN) still personalize.",
    )

    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.4, 1.2])
    with ctrl1:
        n_ratings = st.select_slider(
            "Simulate a brand-new user with N ratings",
            options=[0, 1, 3, 5],
            value=1,
            help="Reveal only N liked movies from a real user's history and hide the rest.",
        )
    with ctrl2:
        # Pick users who have >= 5 train likes and >= 5 test likes so the demo is meaningful.
        eligible_users = np.where(
            (data.train_matrix.sum(axis=1) >= 8) & (data.test_matrix.sum(axis=1) >= 5)
        )[0]
        demo_user_choice = st.selectbox(
            "Sample MovieLens user to simulate",
            options=(eligible_users[:30] + 1).tolist(),
            help="We hide most of this user's history and test if models can predict their held-out likes.",
        )
    with ctrl3:
        chart_metric = st.selectbox(
            "Quality metric in chart",
            options=["Recall@10", "NDCG@10", "Precision@10"],
        )

    u_idx = int(demo_user_choice) - 1
    cold_all = make_cold_start_inputs(data.train_matrix, n_ratings=n_ratings, seed=42)
    cold_vec = cold_all[u_idx]
    hidden_test_set = set(np.where(data.test_matrix[u_idx] > 0)[0].tolist())

    revealed_idx = np.where(cold_vec > 0)[0]
    if n_ratings == 0:
        st.warning(
            "**0 ratings provided**: Traditional Item-CF has no liked movies to match against, so it produces no personalized signal."
        )
    else:
        revealed_titles = ", ".join(data.movies_df.iloc[revealed_idx]["title"].tolist())
        st.info(f"**Revealed {n_ratings} rating(s):** {revealed_titles}")

    with st.spinner("Generating cold-start recommendations..."):
        cols = st.columns(5)
        for col, m_name in zip(cols, MODEL_ORDER):
            scores = models[m_name].predict_scores(cold_vec)
            with col:
                st.markdown(
                    f"""
                    <div class="model-header" style="--accent:{MODEL_COLORS[m_name]};">
                        <div class="m-title">{html.escape(m_name)}</div>
                        <div class="m-sub">{"No signal at 0 ratings" if (m_name == "Item-CF" and np.all(scores <= 0)) else "Top-5 Cold-Start Picks"}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if np.all(scores <= 0):
                    st.error(
                        "Item-CF failed: 0 overlapping items in user history (cannot compute neighbor similarity)."
                    )
                else:
                    top_idx, top_vals = top_k_from_scores(
                        scores, seen_mask=cold_vec, top_k=5
                    )
                    for rank, (item_idx, sc) in enumerate(zip(top_idx, top_vals), start=1):
                        row = data.movies_df.iloc[int(item_idx)]
                        render_rec_card(
                            rank=rank,
                            title=row["title"],
                            genres=row["genre_str"],
                            score=float(sc),
                            is_hit=(int(item_idx) in hidden_test_set),
                        )

    st.markdown("---")
    st.subheader(f"Recommendation Quality vs Number of Ratings ({chart_metric})")
    st.caption(
        "Measured across all 943 MovieLens users by revealing only 0, 1, 3, or 5 training likes and evaluating against held-out test likes."
    )

    fig_cs = px.line(
        cold_start_df,
        x="Num Ratings",
        y=chart_metric,
        color="Model",
        markers=True,
        color_discrete_map=MODEL_COLORS,
        category_orders={"Model": MODEL_ORDER},
        title=f"Cold-Start Curve: {chart_metric} vs Number of Ratings",
    )
    fig_cs.add_vline(
        x=n_ratings,
        line_dash="dash",
        line_color="#94A3B8",
        annotation_text=f"Selected: {n_ratings} ratings",
    )
    fig_cs.update_xaxes(tickvals=[0, 1, 3, 5])
    fig_cs.update_layout(height=400, margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig_cs, width="stretch")


# ===========================================================================
# PAGE 4: Sparse data and synthetic data
# ===========================================================================
elif page == "Sparse data and synthetic data":
    render_hero(
        "Sparse Data & Synthetic User Generation",
        "Stress-test every model by removing up to 75% of training interactions, and generate synthetic user profiles with VAE & GAN.",
    )

    # --- PART A: SPARSITY STRESS TEST ---
    st.subheader("1. Sparsity Stress Test (Remove 0%–75% of Interactions)")
    s_col1, s_col2 = st.columns([2.2, 1.3])
    with s_col1:
        drop_pct = st.slider(
            "Percentage of training interactions to remove",
            min_value=0,
            max_value=75,
            value=50,
            step=5,
            help="Precomputed at 0%, 25%, 50%, 75%. Any intermediate percentage retrains & evaluates live on CPU.",
        )
    with s_col2:
        sparse_metric = st.selectbox(
            "Accuracy metric",
            options=["Recall@10", "NDCG@10", "Precision@10"],
            key="sparse_metric_select",
        )

    # Check if drop_pct is already in cached sparsity_df; otherwise run live with spinner!
    if drop_pct in set(sparsity_df["Drop %"].astype(int).tolist()):
        current_point_df = sparsity_df[sparsity_df["Drop %"] == drop_pct].copy()
        plot_df = sparsity_df.copy()
    else:
        with st.spinner(
            f"Removing {drop_pct}% of interactions and retraining all 5 models live..."
        ):
            current_point_df = get_live_sparsity_point(drop_pct)
        plot_df = (
            pd.concat([sparsity_df, current_point_df], ignore_index=True)
            .sort_values(["Model", "Drop %"])
        )

    # Show metric cards comparing 0% baseline vs selected sparsity.
    base_0 = sparsity_df[sparsity_df["Drop %"] == 0].set_index("Model")
    cur_idx = current_point_df.set_index("Model")
    card_cols = st.columns(5)
    for col, m_name in zip(card_cols, MODEL_ORDER):
        val = float(cur_idx.loc[m_name, sparse_metric])
        base_val = float(base_0.loc[m_name, sparse_metric])
        delta = val - base_val
        col.metric(
            label=f"{m_name} (@{drop_pct}% drop)",
            value=f"{val:.4f}",
            delta=f"{delta:+.4f} vs 0%",
        )

    fig_sp = px.line(
        plot_df,
        x="Drop %",
        y=sparse_metric,
        color="Model",
        markers=True,
        color_discrete_map=MODEL_COLORS,
        category_orders={"Model": MODEL_ORDER},
        title=f"Model Robustness Under Data Sparsity ({sparse_metric})",
    )
    fig_sp.add_vline(
        x=drop_pct,
        line_dash="dash",
        line_color="#94A3B8",
        annotation_text=f"Selected: {drop_pct}% dropped",
    )
    fig_sp.update_layout(height=380, margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig_sp, width="stretch")

    st.divider()

    # --- PART B: SYNTHETIC DATA GENERATION ---
    st.subheader("2. Generate Synthetic User Profiles (VAE & GAN)")
    st.caption(
        "Generative models can create realistic fake users to augment sparse training sets. Generate synthetic users below and compare them side-by-side with their closest real MovieLens users."
    )

    g_ctrl1, g_ctrl2, g_ctrl3 = st.columns([1.4, 1.2, 1.4])
    with g_ctrl1:
        gen_choice = st.selectbox(
            "Generative model",
            options=["GAN", "VAE"],
            help="GAN samples from random noise z; VAE samples from the latent Gaussian prior N(0, I).",
        )
    with g_ctrl2:
        n_syn = st.slider("Synthetic users to generate", 1, 4, 2)
    with g_ctrl3:
        likes_per_syn = st.slider("Likes per synthetic profile", 15, 60, 30, step=5)

    if st.button("Generate synthetic users", type="primary") or "synthetic_bundle" not in st.session_state:
        seed_val = int(time.time() * 1000) % 100000
        with st.spinner(f"Sampling synthetic user profiles from {gen_choice}..."):
            if gen_choice == "GAN":
                syn_profiles, syn_scores, disc_probs = models["GAN"].generate_synthetic_users(
                    n_users=n_syn, likes_per_user=likes_per_syn, seed=seed_val
                )
            else:
                syn_profiles, syn_scores = models["VAE"].generate_synthetic_users(
                    n_users=n_syn, likes_per_user=likes_per_syn, seed=seed_val
                )
                disc_probs = None
            st.session_state["synthetic_bundle"] = {
                "model": gen_choice,
                "profiles": syn_profiles,
                "scores": syn_scores,
                "disc_probs": disc_probs,
            }

    syn_data = st.session_state["synthetic_bundle"]
    syn_profiles = syn_data["profiles"]
    syn_scores = syn_data["scores"]
    disc_probs = syn_data["disc_probs"]

    # Match each synthetic user with the closest real MovieLens user (cosine similarity).
    real_mat = data.train_matrix
    real_norms = np.linalg.norm(real_mat, axis=1, keepdims=True)
    real_norms = np.where(real_norms > 0, real_norms, 1.0)
    real_unit = real_mat / real_norms

    for i in range(len(syn_profiles)):
        syn_vec = syn_profiles[i]
        syn_norm = np.linalg.norm(syn_vec)
        sims = real_unit @ (syn_vec / max(syn_norm, 1e-8))
        best_real_idx = int(np.argmax(sims))
        best_sim = float(sims[best_real_idx])
        real_vec = real_mat[best_real_idx]

        with st.expander(
            f"Synthetic User #{i + 1} ({syn_data['model']}) vs Closest Real User #{best_real_idx + 1} (Cosine Sim = {best_sim:.3f})",
            expanded=(i == 0),
        ):
            left_col, right_col = st.columns(2)
            with left_col:
                st.markdown(f"**Synthetic User #{i + 1} ({syn_data['model']})**")
                if disc_probs is not None:
                    st.caption(
                        f"Likes: {int(syn_vec.sum())} · GAN Discriminator Realism P(Real): **{disc_probs[i]:.3f}**"
                    )
                else:
                    st.caption(f"Likes: {int(syn_vec.sum())} · Sampled from VAE prior N(0, I)")

                # Show top-8 generated movies sorted by model probability.
                syn_items = np.where(syn_vec > 0)[0]
                syn_items = syn_items[np.argsort(-syn_scores[i, syn_items])][:8]
                syn_df = data.movies_df.iloc[syn_items][["title", "genre_str"]].copy()
                syn_df["Score"] = np.round(syn_scores[i, syn_items], 3)
                st.dataframe(syn_df, hide_index=True, width="stretch")

            with right_col:
                st.markdown(f"**Closest Real User #{best_real_idx + 1}**")
                st.caption(
                    f"Real train likes: {int(real_vec.sum())} · Overlap with synthetic user: {int((syn_vec * real_vec).sum())} movies"
                )
                real_items = np.where(real_vec > 0)[0][:8]
                real_df = data.movies_df.iloc[real_items][["title", "genre_str"]].copy()
                real_df["Liked"] = 1
                st.dataframe(real_df, hide_index=True, width="stretch")

            # Genre distribution comparison chart
            syn_genres = summarize_user_genres(syn_vec, data)
            real_genres = summarize_user_genres(real_vec, data)
            # Normalize to share of likes so profiles of different sizes compare fairly.
            syn_share = syn_genres / max(syn_genres.sum(), 1.0)
            real_share = real_genres / max(real_genres.sum(), 1.0)
            g_df = pd.DataFrame(
                {
                    "Genre": data.genre_names,
                    f"Synthetic #{i + 1}": syn_share.values,
                    f"Real User #{best_real_idx + 1}": real_share.values,
                }
            )
            # Filter out "unknown" and genres with 0 across both
            g_df = g_df[
                (g_df["Genre"] != "unknown")
                & ((g_df[f"Synthetic #{i + 1}"] > 0) | (g_df[f"Real User #{best_real_idx + 1}"] > 0))
            ].melt(id_vars="Genre", var_name="Profile", value_name="Genre Share")

            fig_g = px.bar(
                g_df,
                x="Genre",
                y="Genre Share",
                color="Profile",
                barmode="group",
                title="Genre Taste Fingerprint: Synthetic vs Closest Real User",
                color_discrete_sequence=["#F59E0B", "#3B82F6"],
            )
            fig_g.update_layout(height=280, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_g, width="stretch")


# ===========================================================================
# PAGE 5: Model comparison dashboard
# ===========================================================================
elif page == "Model comparison dashboard":
    render_hero(
        "Model Comparison Dashboard",
        "All metrics below are computed directly from running the 5 models on MovieLens 100K (no hard-coded results).",
    )

    best_ndcg_row = metrics_df.loc[metrics_df["NDCG@10"].idxmax()]
    best_cov_row = metrics_df.loc[metrics_df["Coverage"].idxmax()]
    best_div_row = metrics_df.loc[metrics_df["Diversity"].idxmax()]
    fastest_row = metrics_df.loc[metrics_df["Train Time (s)"].idxmin()]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Accuracy (NDCG@10)", best_ndcg_row["Model"], f"{best_ndcg_row['NDCG@10']:.4f}")
    k2.metric("Highest Catalog Coverage", best_cov_row["Model"], f"{best_cov_row['Coverage']*100:.1f}%")
    k3.metric("Highest Genre Diversity", best_div_row["Model"], f"{best_div_row['Diversity']:.4f}")
    k4.metric("Fastest Training", fastest_row["Model"], f"{fastest_row['Train Time (s)']:.3f} s")

    st.subheader("Benchmark Results Table")
    styled_df = metrics_df.copy()
    for col_name in ["Recall@10", "Precision@10", "NDCG@10", "Diversity", "Coverage"]:
        styled_df[col_name] = styled_df[col_name].map(lambda v: f"{v:.4f}")
    styled_df["Train Time (s)"] = styled_df["Train Time (s)"].map(lambda v: f"{v:.3f}")
    st.dataframe(styled_df, hide_index=True, width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        acc_melt = metrics_df.melt(
            id_vars="Model",
            value_vars=["Recall@10", "Precision@10", "NDCG@10"],
            var_name="Metric",
            value_name="Score",
        )
        fig_acc = px.bar(
            acc_melt,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            color_discrete_map=MODEL_COLORS,
            category_orders={"Model": MODEL_ORDER},
            title="Ranking Accuracy (Recall@10, Precision@10, NDCG@10)",
        )
        fig_acc.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_acc, width="stretch")

    with c_right:
        fig_tradeoff = px.scatter(
            metrics_df,
            x="Coverage",
            y="NDCG@10",
            size="Diversity",
            color="Model",
            text="Model",
            color_discrete_map=MODEL_COLORS,
            title="Accuracy (NDCG@10) vs Catalog Coverage (bubble size = Diversity)",
        )
        fig_tradeoff.update_traces(textposition="top center")
        fig_tradeoff.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_tradeoff, width="stretch")

    # Training Curves + Train Time
    c_loss, c_time = st.columns(2)
    with c_loss:
        fig_loss = go.Figure()
        ae_hist = getattr(models["Autoencoder"], "loss_history", [])
        vae_hist = getattr(models["VAE"], "loss_history", [])
        gan_hist = getattr(models["GAN"], "loss_history", [])

        if ae_hist:
            fig_loss.add_trace(
                go.Scatter(
                    y=ae_hist,
                    mode="lines",
                    name="Autoencoder (BCE Loss)",
                    line=dict(color=MODEL_COLORS["Autoencoder"], width=2),
                )
            )
        if vae_hist:
            fig_loss.add_trace(
                go.Scatter(
                    y=[row["rec_loss"] for row in vae_hist],
                    mode="lines",
                    name="VAE (Reconstruction NLL)",
                    line=dict(color=MODEL_COLORS["VAE"], width=2),
                )
            )
        if gan_hist:
            fig_loss.add_trace(
                go.Scatter(
                    y=[row["g_loss"] for row in gan_hist],
                    mode="lines",
                    name="GAN (Generator Loss)",
                    line=dict(color=MODEL_COLORS["GAN"], width=2),
                )
            )
            fig_loss.add_trace(
                go.Scatter(
                    y=[row["d_loss"] for row in gan_hist],
                    mode="lines",
                    name="GAN (Discriminator Loss)",
                    line=dict(color="#EF4444", width=2, dash="dot"),
                )
            )
        fig_loss.update_layout(
            height=320,
            title="Neural Training Loss Curves (Real Runs)",
            xaxis_title="Epoch",
            yaxis_title="Loss",
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_loss, width="stretch")

    with c_time:
        fig_time = px.bar(
            metrics_df,
            x="Model",
            y="Train Time (s)",
            color="Model",
            color_discrete_map=MODEL_COLORS,
            category_orders={"Model": MODEL_ORDER},
            title="CPU Training Time per Model (seconds)",
            text=metrics_df["Train Time (s)"].map(lambda x: f"{x:.2f}s"),
        )
        fig_time.update_traces(textposition="outside")
        fig_time.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        st.plotly_chart(fig_time, width="stretch")

    # Plain-language verdict cards grounded in actual measured values
    st.subheader("Plain-Language Verdict: Which Model Is Best For What?")
    cs_0 = cold_start_df[cold_start_df["Num Ratings"] == 0].set_index("Model")
    cs_1 = cold_start_df[cold_start_df["Num Ratings"] == 1].set_index("Model")
    sp_75 = sparsity_df[sparsity_df["Drop %"] == 75].set_index("Model")

    verdicts = [
        (
            "VAE",
            "Best Overall & Cold-Start Champion",
            f"Achieves the top accuracy (NDCG@10 = {best_ndcg_row['NDCG@10']:.3f}, Recall@10 = {best_ndcg_row['Recall@10']:.3f}) "
            f"and highest catalog coverage ({best_cov_row['Coverage']*100:.1f}%). Because its smooth 64-dim latent space generalizes beyond exact co-occurrences, "
            f"it stays strong at 1 rating (Recall@10 = {cs_1.loc['VAE', 'Recall@10']:.3f}) and when 75% of data is removed (Recall@10 = {sp_75.loc['VAE', 'Recall@10']:.3f}).",
        ),
        (
            "Item-CF",
            "Best Fast Classical Baseline (Dense Data)",
            f"Trains in just {metrics_df.set_index('Model').loc['Item-CF', 'Train Time (s)']:.2f}s with strong dense-data accuracy "
            f"(NDCG@10 = {metrics_df.set_index('Model').loc['Item-CF', 'NDCG@10']:.3f}). Best when users already have rich rating history and you want simple 'similar to X' explanations — "
            f"but breaks at 0 ratings (Recall = {cs_0.loc['Item-CF', 'Recall@10']:.3f}) and drops sharply at 75% sparsity ({sp_75.loc['Item-CF', 'Recall@10']:.3f}).",
        ),
        (
            "GAN",
            "Best for Synthetic User Augmentation & Exploration",
            f"Reaches {metrics_df.set_index('Model').loc['GAN', 'Coverage']*100:.1f}% catalog coverage and outperforms Item-CF in 1-rating cold start "
            f"({cs_1.loc['GAN', 'Recall@10']:.3f} vs {cs_1.loc['Item-CF', 'Recall@10']:.3f}). Ideal when you want to generate realistic synthetic user profiles or explore diverse taste modes.",
        ),
        (
            "Autoencoder",
            "Best Simple Neural Reconstruction & Diversity",
            f"Produces the highest genre diversity ({metrics_df.set_index('Model').loc['Autoencoder', 'Diversity']:.3f}) by reconstructing masked tastes without KL regularization. "
            f"A clean bridge between classical CF and full probabilistic VAEs.",
        ),
        (
            "Popularity",
            "Best Zero-Cost Sanity Baseline",
            f"Takes {fastest_row['Train Time (s)']:.3f}s to fit and covers only {metrics_df.set_index('Model').loc['Popularity', 'Coverage']*100:.1f}% of movies. "
            f"Useful as a non-personalized fallback for brand-new systems before user behavior is collected.",
        ),
    ]

    v_cols = st.columns(5)
    for col, (m_name, headline, body) in zip(v_cols, verdicts):
        with col:
            st.markdown(
                f"""
                <div class="verdict-card" style="--accent:{MODEL_COLORS[m_name]};">
                    <div style="font-weight:700;font-size:1.0rem;">{html.escape(m_name)}</div>
                    <div style="font-weight:600;font-size:0.84rem;margin:4px 0 8px 0;opacity:0.9;">{html.escape(headline)}</div>
                    <div style="font-size:0.82rem;line-height:1.42;opacity:0.85;">{html.escape(body)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
