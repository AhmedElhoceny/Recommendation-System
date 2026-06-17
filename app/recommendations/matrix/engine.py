"""
app/recommendations/matrix/engine.py
─────────────────────────────────────
Cosine-similarity recommendation engine (matrix-based approach).

On first use (or after an explicit rebuild) it:
  1. Reads user_item_scores from the DB
  2. Builds raw + normalised User × Item matrices (log1p + MinMax)
  3. Computes User–User and Item–Item cosine-similarity matrices
  4. Caches everything in memory for fast API access
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from sqlalchemy.orm import Session


# ── helpers ───────────────────────────────────────────────────────────────────

def _normalise(raw: pd.DataFrame) -> pd.DataFrame:
    """log1p + per-column MinMax → [0, 1]."""
    log_vals = np.log1p(raw.values)
    scaler = MinMaxScaler()
    norm_vals = scaler.fit_transform(log_vals.T).T
    return pd.DataFrame(norm_vals, index=raw.index, columns=raw.columns)


def _cosine_df(matrix: np.ndarray, index, columns) -> pd.DataFrame:
    sim = cosine_similarity(matrix)
    return pd.DataFrame(sim, index=index, columns=columns)


# ── engine ────────────────────────────────────────────────────────────────────

class MatrixEngine:
    """Lazy-loaded, in-process cosine-similarity recommendation engine."""

    def __init__(self):
        self._built_at: Optional[datetime] = None
        self._raw:        Optional[pd.DataFrame] = None
        self._norm:       Optional[pd.DataFrame] = None
        self._sparse:     Optional[csr_matrix]   = None
        self._user_sim:   Optional[pd.DataFrame] = None
        self._item_sim:   Optional[pd.DataFrame] = None
        self._user_index: dict[int, str]  = {}
        self._item_index: dict[int, str]  = {}
        self._user_id_by_name: dict[str, int] = {}
        self._item_id_by_name: dict[str, int] = {}

    # ── build ─────────────────────────────────────────────────────────────────
    def build(self, db: Session) -> dict:
        scores_df = pd.read_sql(
            "SELECT user_id, product_id, score FROM user_item_scores",
            db.bind,
        )
        if scores_df.empty:
            raise ValueError(
                "user_item_scores table is empty. "
                "Run behavior_signals.py first."
            )

        users_df    = pd.read_sql("SELECT id, name FROM users",    db.bind)
        products_df = pd.read_sql("SELECT id, name FROM products", db.bind)

        self._user_index      = dict(zip(users_df.id,    users_df.name))
        self._item_index      = dict(zip(products_df.id, products_df.name))
        self._user_id_by_name = {v: k for k, v in self._user_index.items()}
        self._item_id_by_name = {v: k for k, v in self._item_index.items()}

        df = (
            scores_df
            .merge(users_df.rename(columns={"id": "user_id", "name": "user_name"}), on="user_id")
            .merge(products_df.rename(columns={"id": "product_id", "name": "product_name"}), on="product_id")
        )

        raw = df.pivot_table(
            index="user_name", columns="product_name", values="score", fill_value=0.0,
        )
        raw.index.name   = "user"
        raw.columns.name = None

        norm   = _normalise(raw)
        sparse = csr_matrix(norm.values)

        u_sim = _cosine_df(norm.values,   norm.index,   norm.index)
        i_sim = _cosine_df(norm.values.T, norm.columns, norm.columns)

        self._raw      = raw
        self._norm     = norm
        self._sparse   = sparse
        self._user_sim = u_sim
        self._item_sim = i_sim
        self._built_at = datetime.utcnow()

        n_users, n_items = raw.shape
        return {
            "users": n_users,
            "items": n_items,
            "observed_pairs": int((raw > 0).sum().sum()),
            "sparsity_pct": round(100.0 * (1 - (raw > 0).sum().sum() / (n_users * n_items)), 2),
            "built_at": self._built_at.isoformat(),
        }

    def _ensure_built(self, db: Session):
        if self._built_at is None:
            self.build(db)

    # ── similar users ─────────────────────────────────────────────────────────
    def similar_users(self, user_id: int, db: Session, top_n: int = 5) -> list[dict]:
        self._ensure_built(db)
        name = self._user_index.get(user_id)
        if name is None or name not in self._user_sim.index:
            return []
        row = self._user_sim[name].drop(name).sort_values(ascending=False).head(top_n)
        return [
            {"user_id": self._user_id_by_name[u], "user_name": u, "similarity": round(float(v), 4)}
            for u, v in row.items() if v > 0
        ]

    # ── recommend for user ────────────────────────────────────────────────────
    def recommend_for_user(
        self, user_id: int, db: Session, top_n: int = 5, strategy: str = "user_cf",
    ) -> list[dict]:
        self._ensure_built(db)
        name = self._user_index.get(user_id)
        if name is None or name not in self._norm.index:
            return []
        return self._user_cf(name, top_n) if strategy == "user_cf" else self._item_cf_for_user(name, top_n)

    def _user_cf(self, user_name: str, top_n: int) -> list[dict]:
        user_row   = self._norm.loc[user_name]
        seen_items = set(user_row[user_row > 0].index)
        sim_row    = self._user_sim[user_name].drop(user_name)
        sim_vals   = sim_row.values
        other      = self._norm.drop(user_name)
        weighted   = other.T.dot(sim_vals)
        sim_sum    = np.abs(sim_vals).sum() or 1.0
        pred       = pd.Series(weighted / sim_sum, index=other.columns)
        pred       = pred.drop(list(seen_items), errors="ignore")
        top        = pred.sort_values(ascending=False).head(top_n)
        return [
            {"product_id": self._item_id_by_name[item], "product_name": item,
             "predicted_score": round(float(score), 4), "reason": "user_cf"}
            for item, score in top.items() if score > 0
        ]

    def _item_cf_for_user(self, user_name: str, top_n: int) -> list[dict]:
        user_row   = self._norm.loc[user_name]
        seen_items = user_row[user_row > 0]
        if seen_items.empty:
            return []
        scores: dict[str, float] = {}
        for seen_item, interaction in seen_items.items():
            for candidate, sim in self._item_sim[seen_item].items():
                if candidate in seen_items.index:
                    continue
                scores[candidate] = scores.get(candidate, 0.0) + sim * float(interaction)
        top = sorted(scores.items(), key=lambda x: -x[1])[:top_n]
        return [
            {"product_id": self._item_id_by_name[item], "product_name": item,
             "predicted_score": round(score, 4), "reason": "item_cf"}
            for item, score in top if score > 0
        ]

    # ── similar items ─────────────────────────────────────────────────────────
    def similar_items(self, product_id: int, db: Session, top_n: int = 5) -> list[dict]:
        self._ensure_built(db)
        name = self._item_index.get(product_id)
        if name is None or name not in self._item_sim.columns:
            return []
        row = self._item_sim[name].drop(name).sort_values(ascending=False).head(top_n)
        return [
            {"product_id": self._item_id_by_name[item], "product_name": item,
             "similarity": round(float(v), 4)}
            for item, v in row.items() if v > 0
        ]

    # ── matrix snapshots ──────────────────────────────────────────────────────
    def get_matrix_snapshot(self, db: Session, normalised: bool = False) -> dict:
        self._ensure_built(db)
        matrix = self._norm if normalised else self._raw
        return {
            "matrix_type": "normalised" if normalised else "raw",
            "users":  list(matrix.index),
            "items":  list(matrix.columns),
            "values": matrix.round(4).values.tolist(),
            "built_at": self._built_at.isoformat() if self._built_at else None,
        }

    def get_stats(self, db: Session) -> dict:
        self._ensure_built(db)
        raw = self._raw
        n_users, n_items = raw.shape
        non_zero = int((raw > 0).sum().sum())
        return {
            "built_at":       self._built_at.isoformat(),
            "users":          n_users,
            "items":          n_items,
            "matrix_shape":   f"{n_users} × {n_items}",
            "observed_pairs": non_zero,
            "coverage_pct":   round(100.0 * non_zero / (n_users * n_items), 2),
            "sparsity_pct":   round(100.0 * (1 - non_zero / (n_users * n_items)), 2),
            "raw_score_min":  float(raw.values[raw.values > 0].min()),
            "raw_score_max":  float(raw.values.max()),
            "raw_score_mean": round(float(raw.values[raw.values > 0].mean()), 2),
        }


# ── singleton ─────────────────────────────────────────────────────────────────
engine_instance = MatrixEngine()
