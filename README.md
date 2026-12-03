# GenRec — Interactive Generative AI Recommender System

Interactive Streamlit demo comparing classical baselines and generative AI recommender models on **MovieLens 100K** (runs on CPU).

## Models Included
1. **Popularity** (non-personalized baseline)
2. **Item-CF** (item-based collaborative filtering with cosine similarity)
3. **Autoencoder** (PyTorch denoising autoencoder)
4. **VAE** (Variational Autoencoder with multinomial NLL + annealed KL divergence)
5. **GAN** (Conditional Generator + Discriminator for interaction vectors)

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

On first launch, `data.py` automatically downloads MovieLens 100K (`rating >= 4` converted to implicit likes) and `train.py` trains all 5 models and caches checkpoints in `checkpoints/` so subsequent launches load immediately.

## Project Files
- `data.py` — Auto-downloads and splits MovieLens 100K into train/test matrices.
- `models.py` — Implements all 5 models with a unified inference and inspection interface.
- `evaluate.py` — Computes Recall@10, Precision@10, NDCG@10, Diversity, Coverage, cold-start curves, and sparsity curves.
- `train.py` — Trains, evaluates, and saves checkpoints.
- `app.py` — 5-page interactive Streamlit + Plotly application.
