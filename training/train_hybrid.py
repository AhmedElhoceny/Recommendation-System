"""
train_hybrid.py
───────────────
Hybrid recommendation model trainer.

Architecture:
  - ALS (Alternating Least Squares) for collaborative filtering on
    user-item interaction scores
  - TruncatedSVD on item content features (category, price, stock)
  - Combined score = CF_alpha * CF_score + (1 - CF_alpha) * content_score

Run:
  python train_hybrid.py
"""

import sys
# Ensure UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError for → ─ etc.)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
from sqlalchemy import text
from app.database import engine

# ── SECTION 1: Load interaction data from DB ──────────────────────────────────

print("=" * 60)
print("PHASE 2 — Loading data from DB")
print("=" * 60)

with engine.connect() as conn:

    # ── 1a. user_item_scores: (user_id, product_id, score) triples ────────────
    scores_df = pd.read_sql(
        text("SELECT user_id, product_id, score FROM user_item_scores"),
        conn,
    )

    if scores_df.empty:
        print("\nERROR: user_item_scores table is empty.")
        print("Run behavior_signals.py first to generate interaction scores.")
        sys.exit(1)

    print(f"\n[1/3] user_item_scores loaded")
    print(f"      rows     : {len(scores_df)}")
    print(f"      users    : {scores_df['user_id'].nunique()}")
    print(f"      products : {scores_df['product_id'].nunique()}")
    print(f"      score range: [{scores_df['score'].min()}, {scores_df['score'].max()}]")
    print(f"\n      Sample rows:")
    print(scores_df.head(5).to_string(index=False))

    # ── 1b. users: id + name labels ───────────────────────────────────────────
    users_df = pd.read_sql(
        text("SELECT id, name, email FROM users ORDER BY id"),
        conn,
    )

    print(f"\n[2/3] users loaded")
    print(f"      rows: {len(users_df)}")
    print(f"\n      User list:")
    print(users_df[["id", "name", "email"]].to_string(index=False))

    # ── 1c. products: id, name, category_id, price, stock (feature columns) ───
    products_df = pd.read_sql(
        text("""
            SELECT
                p.id,
                p.name,
                p.category_id,
                c.name  AS category_name,
                p.price,
                p.stock AS stock_quantity
            FROM products p
            LEFT JOIN categories c ON c.id = p.category_id
            ORDER BY p.id
        """),
        conn,
    )

    print(f"\n[3/3] products loaded")
    print(f"      rows      : {len(products_df)}")
    print(f"      categories: {products_df['category_name'].nunique()}")
    print(f"      price range: [{products_df['price'].min():.2f}, {products_df['price'].max():.2f}]")
    print(f"      stock range: [{products_df['stock_quantity'].min()}, {products_df['stock_quantity'].max()}]")
    print(f"\n      Product list:")
    print(
        products_df[["id", "name", "category_name", "price", "stock_quantity"]]
        .to_string(index=False)
    )

# ── Summary ───────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("DATA LOADING COMPLETE")
print("=" * 60)
print(f"  Interaction triples : {len(scores_df)}")
print(f"  Users               : {len(users_df)}")
print(f"  Products            : {len(products_df)}")
print(f"  Matrix density      : "
      f"{100 * len(scores_df) / (len(users_df) * len(products_df)):.1f}%")

# Validate FK integrity: every score row references a known user + product
unknown_users = set(scores_df["user_id"]) - set(users_df["id"])
unknown_items = set(scores_df["product_id"]) - set(products_df["id"])
if unknown_users:
    print(f"\n  WARNING: {len(unknown_users)} score rows reference unknown user_ids: {unknown_users}")
if unknown_items:
    print(f"\n  WARNING: {len(unknown_items)} score rows reference unknown product_ids: {unknown_items}")
if not unknown_users and not unknown_items:
    print("  FK integrity        : OK (all score rows reference valid users/products)")

print("\nReady for Phase 2 — matrix construction.")

# ── SECTION 2: Build index mappings (Dataset equivalent) ─────────────────────
#
# LightFM uses Dataset.fit() to create internal 0-based integer indices.
# We replicate this with plain dicts that map:
#   user_id  (DB primary key)  →  row index  (0 … n_users-1)
#   product_id (DB primary key) → col index  (0 … n_items-1)
#
# These mappings are saved to models/ so the inference engine can convert
# API user_id / product_id values back to matrix positions at runtime.

import numpy as np
import joblib
from scipy.sparse import csr_matrix
from sklearn.preprocessing import MinMaxScaler

print("\n" + "=" * 60)
print("PHASE 2 — Building matrices")
print("=" * 60)

# ── 2a. Index mappings ────────────────────────────────────────────────────────
user_id_to_idx  = {uid: i for i, uid in enumerate(users_df["id"])}
item_id_to_idx  = {pid: i for i, pid in enumerate(products_df["id"])}
idx_to_user_id  = {i: uid for uid, i in user_id_to_idx.items()}
idx_to_item_id  = {i: pid for pid, i in item_id_to_idx.items()}

n_users = len(user_id_to_idx)
n_items = len(item_id_to_idx)

dataset_mapping = {
    "user_id_to_idx": user_id_to_idx,
    "item_id_to_idx": item_id_to_idx,
    "idx_to_user_id": idx_to_user_id,
    "idx_to_item_id": idx_to_item_id,
    "n_users": n_users,
    "n_items": n_items,
    "user_labels": dict(zip(users_df["id"], users_df["name"])),
    "item_labels":  dict(zip(products_df["id"], products_df["name"])),
}

joblib.dump(dataset_mapping, "models/dataset_mapping.pkl")

print(f"\n[1/4] Dataset mapping built")
print(f"      n_users : {n_users}")
print(f"      n_items : {n_items}")
print(f"      saved   : models/dataset_mapping.pkl")
print(f"\n      User index sample (id → row):")
for uid, idx in list(user_id_to_idx.items())[:5]:
    print(f"        user_id={uid:3d}  ({dataset_mapping['user_labels'][uid]})  →  row {idx}")
print(f"\n      Item index sample (id → col):")
for pid, idx in list(item_id_to_idx.items())[:5]:
    print(f"        product_id={pid:3d}  ({dataset_mapping['item_labels'][pid][:30]})  →  col {idx}")

# ── 2b. Interaction matrix ────────────────────────────────────────────────────
#
# Shape: (n_items, n_users)  ← implicit ALS expects item-major (items as rows)
# Values: raw interaction scores from user_item_scores table
# Implicit treats every non-zero entry as "observed" and uses the value as
# the confidence weight:  confidence(u,i) = 1 + alpha * score
#
# We also build a (n_users, n_items) version for content-side operations.

rows, cols, data = [], [], []
for _, row in scores_df.iterrows():
    u = user_id_to_idx[int(row["user_id"])]
    i = item_id_to_idx[int(row["product_id"])]
    rows.append(i)   # item row  (ALS item-major)
    cols.append(u)   # user col
    data.append(float(row["score"]))

# item-major sparse matrix for ALS training
interaction_matrix = csr_matrix(
    (data, (rows, cols)),
    shape=(n_items, n_users),
    dtype=np.float32,
)

# user-major for content scoring (n_users × n_items)
user_item_matrix = interaction_matrix.T.tocsr()

joblib.dump(interaction_matrix, "models/interaction_matrix.pkl")
joblib.dump(user_item_matrix,   "models/user_item_matrix.pkl")

nnz = interaction_matrix.nnz
print(f"\n[2/4] Interaction matrix built")
print(f"      shape       : {interaction_matrix.shape}  (n_items × n_users, ALS item-major)")
print(f"      non-zeros   : {nnz}")
print(f"      sparsity    : {100*(1 - nnz/(n_items*n_users)):.1f}%")
print(f"      score min   : {interaction_matrix.data.min():.1f}")
print(f"      score max   : {interaction_matrix.data.max():.1f}")
print(f"      saved       : models/interaction_matrix.pkl")
print(f"      saved       : models/user_item_matrix.pkl  (user-major, for content scoring)")

# ── 2c. Item features matrix ──────────────────────────────────────────────────
#
# Equivalent to LightFM's dataset.build_item_features().
# Each product gets a feature vector assembled from:
#
#   Category (one-hot, 5 categories)  →  5 binary columns
#   Price bucket                       →  3 binary columns
#       budget  : price < 50
#       mid     : 50 ≤ price ≤ 200
#       premium : price > 200
#   Stock level                        →  3 binary columns
#       low_stock    : stock < 20
#       medium_stock : 20 ≤ stock ≤ 100
#       high_stock   : stock > 100
#
# Total: 11 binary feature columns → normalised to [0,1] (already binary so
# no scaling needed, but we pass through MinMaxScaler for future-proofing if
# continuous features are added later).

pf = products_df.copy().set_index("id")

# -- category one-hot
category_dummies = pd.get_dummies(pf["category_name"], prefix="cat").astype(np.float32)

# -- price buckets
pf["price_budget"]  = (pf["price"] < 50).astype(np.float32)
pf["price_mid"]     = ((pf["price"] >= 50) & (pf["price"] <= 200)).astype(np.float32)
pf["price_premium"] = (pf["price"] > 200).astype(np.float32)

# -- stock level
pf["stock_low"]    = (pf["stock_quantity"] < 20).astype(np.float32)
pf["stock_medium"] = ((pf["stock_quantity"] >= 20) & (pf["stock_quantity"] <= 100)).astype(np.float32)
pf["stock_high"]   = (pf["stock_quantity"] > 100).astype(np.float32)

item_feat_df = pd.concat([
    category_dummies,
    pf[["price_budget", "price_mid", "price_premium",
        "stock_low", "stock_medium", "stock_high"]],
], axis=1)

# Reorder rows to match item_id_to_idx ordering (col 0..n_items-1)
item_feat_df = item_feat_df.loc[list(item_id_to_idx.keys())]

item_feature_names = list(item_feat_df.columns)
item_features = csr_matrix(item_feat_df.values, dtype=np.float32)

joblib.dump(item_features,      "models/item_features.pkl")
joblib.dump(item_feature_names, "models/item_feature_names.pkl")

print(f"\n[3/4] Item features matrix built")
print(f"      shape       : {item_features.shape}  (n_items × n_features)")
print(f"      features    : {item_feature_names}")
print(f"\n      Feature matrix preview (first 5 items):")
preview = item_feat_df.head(5).copy()
preview.index = [f"id={pid} {dataset_mapping['item_labels'][pid][:22]}" for pid in list(item_id_to_idx.keys())[:5]]
print(preview.to_string())
print(f"\n      saved       : models/item_features.pkl")
print(f"      saved       : models/item_feature_names.pkl")

# ── 2d. User features matrix (optional) ──────────────────────────────────────
#
# Provides richer user representations beyond the pure CF identity vector.
# Useful for cold-start: a new user with known attributes can get
# recommendations before accumulating any interaction history.
#
# Features (all normalised to [0,1]):
#   num_interactions  : how many (user, item) pairs exist in scores table
#   avg_score         : mean interaction score for this user
#   max_score         : highest single score (indicates strongest intent)
#   has_high_score    : binary — does the user have any score ≥ 10?

user_stats = (
    scores_df
    .groupby("user_id")
    .agg(
        num_interactions=("score", "count"),
        avg_score=("score", "mean"),
        max_score=("score", "max"),
    )
    .reset_index()
)
user_stats["has_high_score"] = (user_stats["max_score"] >= 10).astype(np.float32)

# Left-join so users with zero interactions get 0-filled rows
uf = users_df[["id"]].merge(user_stats, left_on="id", right_on="user_id", how="left").fillna(0)
uf = uf.set_index("id")

# Scale continuous columns to [0,1]
scaler = MinMaxScaler()
cont_cols = ["num_interactions", "avg_score", "max_score"]
uf[cont_cols] = scaler.fit_transform(uf[cont_cols])

user_feat_cols = ["num_interactions", "avg_score", "max_score", "has_high_score"]
uf_ordered = uf.loc[list(user_id_to_idx.keys()), user_feat_cols]

user_feature_names = user_feat_cols
user_features = csr_matrix(uf_ordered.values, dtype=np.float32)

joblib.dump(user_features,      "models/user_features.pkl")
joblib.dump(user_feature_names, "models/user_feature_names.pkl")

print(f"\n[4/4] User features matrix built  (optional — used for cold-start)")
print(f"      shape       : {user_features.shape}  (n_users × n_features)")
print(f"      features    : {user_feature_names}")
print(f"\n      User features:")
uf_display = uf_ordered.copy()
uf_display.index = [dataset_mapping["user_labels"][uid] for uid in list(user_id_to_idx.keys())]
print(uf_display.round(3).to_string())
print(f"\n      saved       : models/user_features.pkl")
print(f"      saved       : models/user_feature_names.pkl")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("MATRIX CONSTRUCTION COMPLETE")
print("=" * 60)
print(f"  Dataset mapping      : models/dataset_mapping.pkl")
print(f"  Interaction matrix   : {interaction_matrix.shape}  →  models/interaction_matrix.pkl")
print(f"  User-item matrix     : {user_item_matrix.shape}  →  models/user_item_matrix.pkl")
print(f"  Item feature matrix  : {item_features.shape}  →  models/item_features.pkl")
print(f"  User feature matrix  : {user_features.shape}  →  models/user_features.pkl")
print(f"\nReady for Phase 3 — model training.")

# ── SECTION 3: Model Training ─────────────────────────────────────────────────
#
# Two sub-models are trained independently then combined at inference time:
#
#   CF model  (ALS)  : learns user & item latent vectors from interactions
#   Content model    : learns item content vectors via TruncatedSVD on
#                      the item feature matrix, then cosine-scores unseen items
#
# Hybrid score(u, i) = CF_ALPHA * cf_score(u,i) + (1-CF_ALPHA) * content_score(u,i)
# CF_ALPHA is tunable at inference time — no retraining needed.

import warnings
from datetime import datetime, timezone
from implicit.cpu.als import AlternatingLeastSquares
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

# ── Hyperparameters ───────────────────────────────────────────────────────────
ALS_FACTORS      = 10     # latent dimension  (small: avoids overfitting on 5 users)
ALS_REGULARISE   = 0.1    # L2 regularisation
ALS_ITERATIONS   = 50     # training epochs
ALS_ALPHA        = 40     # confidence scale: confidence(u,i) = 1 + alpha * score
SVD_COMPONENTS   = 5      # content embedding dimension (≤ n_features=11)
CF_ALPHA         = 0.7    # hybrid weight: 0=pure content, 1=pure CF

print("\n" + "=" * 60)
print("PHASE 3 — Model Training")
print("=" * 60)
print(f"\n  Hyperparameters:")
print(f"    ALS factors      : {ALS_FACTORS}")
print(f"    ALS regularise   : {ALS_REGULARISE}")
print(f"    ALS iterations   : {ALS_ITERATIONS}")
print(f"    ALS confidence α : {ALS_ALPHA}  (confidence = 1 + {ALS_ALPHA} × score)")
print(f"    SVD components   : {SVD_COMPONENTS}")
print(f"    Hybrid CF weight : {CF_ALPHA}  (score = {CF_ALPHA}×CF + {1-CF_ALPHA}×content)")

# ── 3a. ALS collaborative filter ─────────────────────────────────────────────
#
# implicit.ALS expects an item-user sparse matrix with confidence values.
# confidence(u,i) = 1 + alpha * raw_score
# Items with no interaction have confidence=0 (not present in sparse matrix).

print("\n[1/3] Training ALS collaborative filter ...")

als_model = AlternatingLeastSquares(
    factors=ALS_FACTORS,
    regularization=ALS_REGULARISE,
    iterations=ALS_ITERATIONS,
    alpha=ALS_ALPHA,
    random_state=42,
)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    als_model.fit(interaction_matrix, show_progress=False)

# ALS gives us:
#   als_model.user_factors  — factors for ROWS of input matrix  = items (19×10)
#   als_model.item_factors  — factors for COLS of input matrix  = users (5×10)
# (implicit names them after its own convention: rows=users, cols=items)
item_factors = als_model.user_factors   # shape (n_items=19, factors=10)
user_factors = als_model.item_factors   # shape (n_users=5,  factors=10)

print(f"  item_factors shape : {item_factors.shape}")
print(f"  user_factors shape : {user_factors.shape}")

# Preview: reconstruct scores for training pairs and compare to raw scores
print(f"\n  Training score reconstruction (CF only):")
print(f"  {'User':<18} {'Product':<38} {'Raw':>6}  {'CF pred':>8}")
print(f"  {'-'*18} {'-'*38} {'-'*6}  {'-'*8}")
for _, row in scores_df.iterrows():
    u_idx = user_id_to_idx[int(row["user_id"])]
    i_idx = item_id_to_idx[int(row["product_id"])]
    cf_pred = float(np.dot(user_factors[u_idx], item_factors[i_idx]))
    u_name = dataset_mapping["user_labels"][int(row["user_id"])]
    i_name = dataset_mapping["item_labels"][int(row["product_id"])][:36]
    print(f"  {u_name:<18} {i_name:<38} {row['score']:>6.1f}  {cf_pred:>8.4f}")

# ── 3b. Content model (TruncatedSVD on item features) ────────────────────────
#
# TruncatedSVD decomposes the (n_items × n_features) matrix into
# a (n_items × SVD_COMPONENTS) embedding space.
# Items close in this space share similar category/price/stock profiles.
#
# At inference:
#   1. Get user's seen items from interaction matrix
#   2. Average their SVD content vectors → user content profile
#   3. Cosine-sim between profile and all item vectors → content score

print(f"\n[2/3] Training content model (TruncatedSVD) ...")

svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=42)
item_content_vectors = svd.fit_transform(item_features)   # (19, 5)

explained = svd.explained_variance_ratio_.sum()
print(f"  item_content_vectors shape : {item_content_vectors.shape}")
print(f"  variance explained         : {explained*100:.1f}%")
print(f"  per-component variance     : {[f'{v*100:.1f}%' for v in svd.explained_variance_ratio_]}")

# Build user content profiles from their interaction-weighted average
print(f"\n  User content profiles (weighted avg of interacted item vectors):")
user_content_profiles = np.zeros((n_users, SVD_COMPONENTS), dtype=np.float32)
for _, row in scores_df.iterrows():
    u_idx = user_id_to_idx[int(row["user_id"])]
    i_idx = item_id_to_idx[int(row["product_id"])]
    user_content_profiles[u_idx] += item_content_vectors[i_idx] * float(row["score"])

# Normalise each user profile by total score weight
for u_idx in range(n_users):
    uid = idx_to_user_id[u_idx]
    total_weight = scores_df[scores_df["user_id"] == uid]["score"].sum()
    if total_weight > 0:
        user_content_profiles[u_idx] /= total_weight

for u_idx in range(n_users):
    uid = idx_to_user_id[u_idx]
    name = dataset_mapping["user_labels"][uid]
    vec  = user_content_profiles[u_idx].round(3)
    print(f"  {name:<18}  {vec}")

# ── 3c. Hybrid scoring preview ────────────────────────────────────────────────
#
# Show the combined hybrid score for all (user, item) pairs
# and highlight top-3 recommendations per user.

print(f"\n[3/3] Hybrid scoring preview  (CF_ALPHA={CF_ALPHA})")

# Pre-compute cosine similarity between user content profiles and all items
content_sim = cosine_similarity(user_content_profiles, item_content_vectors)  # (5, 19)

print(f"\n  {'User':<18}  Top-3 Hybrid Recommendations")
print(f"  {'-'*18}  {'-'*55}")

top_recs_per_user = {}
for u_idx in range(n_users):
    uid   = idx_to_user_id[u_idx]
    uname = dataset_mapping["user_labels"][uid]

    # seen items for this user
    seen_item_idxs = set(
        item_id_to_idx[int(pid)]
        for pid in scores_df[scores_df["user_id"] == uid]["product_id"]
    )

    hybrid_scores = {}
    for i_idx in range(n_items):
        if i_idx in seen_item_idxs:
            continue
        cf_s      = float(np.dot(user_factors[u_idx], item_factors[i_idx]))
        content_s = float(content_sim[u_idx, i_idx])
        hybrid_scores[i_idx] = CF_ALPHA * cf_s + (1 - CF_ALPHA) * content_s

    top3 = sorted(hybrid_scores.items(), key=lambda x: -x[1])[:3]
    top_recs_per_user[uid] = top3

    rec_str = "  |  ".join(
        f"{dataset_mapping['item_labels'][idx_to_item_id[i]][:22]} ({s:.3f})"
        for i, s in top3
    )
    print(f"  {uname:<18}  {rec_str}")

# ── 3d. Save all model artefacts ──────────────────────────────────────────────
trained_at = datetime.now(timezone.utc).isoformat()

model_meta = {
    "trained_at":    trained_at,
    "als_factors":   ALS_FACTORS,
    "als_iterations":ALS_ITERATIONS,
    "als_alpha":     ALS_ALPHA,
    "als_regularise":ALS_REGULARISE,
    "svd_components":SVD_COMPONENTS,
    "cf_alpha":      CF_ALPHA,
    "n_users":       n_users,
    "n_items":       n_items,
    "variance_explained": float(explained),
}

joblib.dump(als_model,             "models/als_model.pkl")
joblib.dump(svd,                   "models/svd_model.pkl")
joblib.dump(item_content_vectors,  "models/item_content_vectors.pkl")
joblib.dump(user_content_profiles, "models/user_content_profiles.pkl")
joblib.dump(model_meta,            "models/model_meta.pkl")

print(f"\n  Saved artefacts:")
print(f"    models/als_model.pkl              — ALS model (user/item factors)")
print(f"    models/svd_model.pkl              — SVD transformer")
print(f"    models/item_content_vectors.pkl   — item SVD embeddings  {item_content_vectors.shape}")
print(f"    models/user_content_profiles.pkl  — user content profiles {user_content_profiles.shape}")
print(f"    models/model_meta.pkl             — hyperparameters + metadata")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)
print(f"  Trained at           : {trained_at}")
print(f"  ALS item factors     : {item_factors.shape}")
print(f"  ALS user factors     : {user_factors.shape}")
print(f"  SVD content vectors  : {item_content_vectors.shape}  ({explained*100:.1f}% variance)")
print(f"  Total pkl files      : 10  (in models/)")
print(f"\nReady for Phase 4 — Evaluation.")
