"""
app/recommendations/hybrid/engine.py
──────────────────────────────────────
Hybrid Recommendation Inference Engine (ALS + SVD content model).

Loads all artefacts produced by training/train_hybrid.py and exposes:

    engine.recommend(user_id, top_n, exclude_seen, cf_alpha)
        → list of {product_id, name, score, cf_score, content_score}

    engine.similar_items(product_id, top_n)
        → list of {product_id, name, similarity}

    engine.status()
        → dict with loaded flag, trained_at, n_users, n_items, cf_alpha, …

Scoring formula (tunable per-request via cf_alpha):
    hybrid_score(u, i) = cf_alpha × CF_score(u,i) + (1-cf_alpha) × content_score(u,i)

Cold-start (user not in training data):
    Falls back to pure content-based scoring using category/price/stock
    similarity averaged over all items (popularity-weighted centroid).
"""

from __future__ import annotations

import joblib
import numpy as np
from pathlib import Path
from typing import Optional
from sklearn.metrics.pairwise import cosine_similarity


# ── paths ─────────────────────────────────────────────────────────────────────

# engine.py is at: app/recommendations/hybrid/engine.py
# project root is 4 levels up → models/ lives at project root
_MODELS_DIR = Path(__file__).parent.parent.parent.parent / "models"

_REQUIRED_FILES = [
    "dataset_mapping.pkl",
    "als_model.pkl",
    "svd_model.pkl",
    "item_content_vectors.pkl",
    "user_content_profiles.pkl",
    "model_meta.pkl",
]


# ── engine ────────────────────────────────────────────────────────────────────

class HybridEngine:
    """
    Singleton inference engine for the hybrid ALS + content model.

    Usage:
        from app.recommendations.hybrid.engine import hybrid_engine
        recs = hybrid_engine.recommend(user_id=16, top_n=5)
    """

    def __init__(self) -> None:
        self._loaded: bool = False

        self._user_id_to_idx: dict[int, int] = {}
        self._item_id_to_idx: dict[int, int] = {}
        self._idx_to_user_id: dict[int, int] = {}
        self._idx_to_item_id: dict[int, int] = {}
        self._user_labels: dict[int, str]    = {}
        self._item_labels: dict[int, str]    = {}
        self._n_users: int = 0
        self._n_items: int = 0

        self._als_model = None

        self._item_content_vectors:  Optional[np.ndarray] = None
        self._user_content_profiles: Optional[np.ndarray] = None
        self._item_sim: Optional[np.ndarray] = None

        self._meta: dict = {}

    # ── load ─────────────────────────────────────────────────────────────────

    def load(self) -> None:
        """
        Load all model artefacts from models/ at the project root.
        Safe to call multiple times — reloads on each explicit call (useful
        after retraining without restarting the server).
        """
        missing = [f for f in _REQUIRED_FILES if not (_MODELS_DIR / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Model artefacts not found: {missing}. "
                f"Run training/train_hybrid.py first."
            )

        mapping = joblib.load(_MODELS_DIR / "dataset_mapping.pkl")
        self._user_id_to_idx = mapping["user_id_to_idx"]
        self._item_id_to_idx = mapping["item_id_to_idx"]
        self._idx_to_user_id = mapping["idx_to_user_id"]
        self._idx_to_item_id = mapping["idx_to_item_id"]
        self._user_labels    = mapping["user_labels"]
        self._item_labels    = mapping["item_labels"]
        self._n_users        = mapping["n_users"]
        self._n_items        = mapping["n_items"]

        # Trained on item-major matrix: als.user_factors = item vectors,
        # als.item_factors = user vectors (implicit axis naming quirk).
        self._als_model = joblib.load(_MODELS_DIR / "als_model.pkl")

        self._item_content_vectors = np.array(
            joblib.load(_MODELS_DIR / "item_content_vectors.pkl"), dtype=np.float32
        )
        self._user_content_profiles = np.array(
            joblib.load(_MODELS_DIR / "user_content_profiles.pkl"), dtype=np.float32
        )

        self._item_sim = cosine_similarity(self._item_content_vectors)

        self._meta   = joblib.load(_MODELS_DIR / "model_meta.pkl")
        self._loaded = True

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    # ── public API ────────────────────────────────────────────────────────────

    def recommend(
        self,
        user_id: int,
        top_n: int = 5,
        exclude_seen: bool = True,
        cf_alpha: Optional[float] = None,
    ) -> list[dict]:
        """
        Return top-N hybrid recommendations for user_id.

        Parameters
        ----------
        user_id      : DB primary key of the user
        top_n        : number of results to return
        exclude_seen : exclude items the user has already interacted with
        cf_alpha     : CF weight in [0, 1]. 0=pure content, 1=pure CF.
                       Defaults to the value stored in model_meta (0.7).
        """
        self._ensure_loaded()

        alpha      = cf_alpha if cf_alpha is not None else self._meta.get("cf_alpha", 0.7)
        known_user = user_id in self._user_id_to_idx

        if known_user:
            u_idx = self._user_id_to_idx[user_id]

            seen_idxs: set[int] = set()
            if exclude_seen:
                ui_matrix_path = _MODELS_DIR / "user_item_matrix.pkl"
                if ui_matrix_path.exists():
                    ui_matrix = joblib.load(ui_matrix_path)
                    seen_idxs = set(ui_matrix.getrow(u_idx).indices.tolist())

            # als_model.user_factors → item latent vectors (n_items × factors)
            # als_model.item_factors → user latent vectors (n_users × factors)
            user_vec      = self._als_model.item_factors[u_idx]
            cf_scores     = self._als_model.user_factors @ user_vec

            user_profile   = self._user_content_profiles[u_idx].reshape(1, -1)
            content_scores = cosine_similarity(
                user_profile, self._item_content_vectors
            ).flatten()

            hybrid_scores = alpha * cf_scores + (1.0 - alpha) * content_scores
            if exclude_seen and seen_idxs:
                hybrid_scores = hybrid_scores.copy()
                hybrid_scores[list(seen_idxs)] = -np.inf

        else:
            cold_profile   = self._item_content_vectors.mean(axis=0).reshape(1, -1)
            content_scores = cosine_similarity(
                cold_profile, self._item_content_vectors
            ).flatten()
            cf_scores     = np.zeros(self._n_items, dtype=np.float32)
            hybrid_scores = content_scores

        top_idxs = np.argsort(hybrid_scores)[::-1][:top_n]
        return [
            {
                "product_id":    self._idx_to_item_id[i],
                "name":          self._item_labels.get(self._idx_to_item_id[i], str(self._idx_to_item_id[i])),
                "score":         round(float(hybrid_scores[i]),  4),
                "cf_score":      round(float(cf_scores[i]),      4),
                "content_score": round(float(content_scores[i]), 4),
            }
            for i in top_idxs
            if float(hybrid_scores[i]) > -np.inf
        ]

    def similar_items(self, product_id: int, top_n: int = 5) -> list[dict]:
        """
        Return top-N items most similar to product_id based on SVD content
        vectors (cosine similarity). The query item itself is excluded.
        """
        self._ensure_loaded()

        if product_id not in self._item_id_to_idx:
            raise KeyError(f"product_id {product_id} not found in trained model.")

        i_idx = self._item_id_to_idx[product_id]
        sims  = self._item_sim[i_idx]

        ranked = sorted(
            [(j, float(sims[j])) for j in range(self._n_items) if j != i_idx],
            key=lambda x: -x[1],
        )

        results = []
        for j_idx, sim in ranked[:top_n]:
            pid = self._idx_to_item_id[j_idx]
            results.append({
                "product_id": pid,
                "name":       self._item_labels.get(pid, str(pid)),
                "similarity": round(sim, 4),
            })
        return results

    def status(self) -> dict:
        """Return a summary of the engine state for the API /status endpoint."""
        if not self._loaded:
            return {
                "loaded":  False,
                "message": "Model not loaded. Run training/train_hybrid.py then call /hybrid/load.",
            }

        return {
            "loaded":             True,
            "trained_at":         self._meta.get("trained_at"),
            "n_users":            self._n_users,
            "n_items":            self._n_items,
            "als_factors":        self._meta.get("als_factors"),
            "als_iterations":     self._meta.get("als_iterations"),
            "svd_components":     self._meta.get("svd_components"),
            "variance_explained": round(self._meta.get("variance_explained", 0) * 100, 1),
            "default_cf_alpha":   self._meta.get("cf_alpha"),
            "item_factors_shape": list(self._als_model.user_factors.shape),
            "user_factors_shape": list(self._als_model.item_factors.shape),
        }


# ── singleton ─────────────────────────────────────────────────────────────────
hybrid_engine = HybridEngine()
