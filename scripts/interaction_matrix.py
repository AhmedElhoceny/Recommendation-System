"""
interaction_matrix.py
─────────────────────
Builds a complete User × Item Interaction Matrix from the user_item_scores
table (produced by behavior_signals.py) and outputs:

  output/interaction_matrix_raw.csv          — pivot table of raw scores
  output/interaction_matrix_normalized.csv   — log1p + MinMax scaled [0, 1]
  output/user_similarity.csv                 — cosine similarity between users
  output/item_similarity.csv                 — cosine similarity between items
  output/interaction_matrix_stats.txt        — summary statistics

The normalized matrix & sparse CSR form are the direct inputs for
collaborative filtering algorithms (SVD, ALS, KNN, etc.).

Usage:  python interaction_matrix.py
"""

import os
import urllib.parse
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from scipy.sparse import csr_matrix
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

load_dotenv()
Path("output").mkdir(exist_ok=True)

# ── DB connection ─────────────────────────────────────────────────────────────
_odbc = (
    f"DRIVER={{ODBC Driver 17 for SQL Server}};"
    f"SERVER={os.getenv('DB_SERVER', 'localhost,1434')};"
    f"DATABASE={os.getenv('DB_NAME', 'E-CommerceDB')};"
    f"UID={os.getenv('DB_USER', 'sa')};"
    f"PWD={os.getenv('DB_PASSWORD', 'YourStrong!Passw0rd')};"
    f"TrustServerCertificate=yes;"
)
engine = create_engine(
    "mssql+pyodbc:///?odbc_connect=" + urllib.parse.quote_plus(_odbc),
    echo=False,
)


# ── Step 1: Load scores + labels ──────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    scores_df = pd.read_sql(
        "SELECT user_id, product_id, score FROM user_item_scores", engine
    )
    users_df = pd.read_sql("SELECT id, name FROM users", engine)
    products_df = pd.read_sql("SELECT id, name FROM products", engine)
    return scores_df, users_df, products_df


# ── Step 2: Build raw pivot matrix ───────────────────────────────────────────
def build_raw_matrix(
    scores_df: pd.DataFrame,
    users_df: pd.DataFrame,
    products_df: pd.DataFrame,
) -> pd.DataFrame:
    """Pivot to User × Item DataFrame, fill missing interactions with 0."""
    df = scores_df.merge(users_df.rename(columns={"id": "user_id", "name": "user_name"}),
                         on="user_id")
    df = df.merge(products_df.rename(columns={"id": "product_id", "name": "product_name"}),
                  on="product_id")

    matrix = df.pivot_table(
        index="user_name",
        columns="product_name",
        values="score",
        fill_value=0.0,
    )
    matrix.index.name = "user"
    matrix.columns.name = None
    return matrix


# ── Step 3: Normalize ─────────────────────────────────────────────────────────
def normalize_matrix(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Two-step normalization:
      1. log1p transform — compresses extreme purchase scores
      2. MinMax scaling  — maps all values to [0, 1]
    """
    log_values = np.log1p(raw.values)                     # shape (U, I)
    scaler = MinMaxScaler()
    norm_values = scaler.fit_transform(log_values.T).T    # scale column-wise (per item)
    return pd.DataFrame(norm_values, index=raw.index, columns=raw.columns)


# ── Step 4: Sparse CSR matrix ─────────────────────────────────────────────────
def to_sparse(matrix: pd.DataFrame) -> csr_matrix:
    return csr_matrix(matrix.values)


# ── Step 5: Cosine similarity matrices ───────────────────────────────────────
def user_similarity(norm_matrix: pd.DataFrame) -> pd.DataFrame:
    sim = cosine_similarity(norm_matrix.values)
    return pd.DataFrame(sim, index=norm_matrix.index, columns=norm_matrix.index)


def item_similarity(norm_matrix: pd.DataFrame) -> pd.DataFrame:
    sim = cosine_similarity(norm_matrix.values.T)
    return pd.DataFrame(sim, index=norm_matrix.columns, columns=norm_matrix.columns)


# ── Step 6: Print helpers ─────────────────────────────────────────────────────
def print_matrix(df: pd.DataFrame, title: str, decimals: int = 1):
    width = max(20, max(len(c) for c in df.columns) + 2)
    name_w = max(len(i) for i in df.index) + 2

    line = "─" * (name_w + width * len(df.columns))
    print(f"\n{line}")
    print(f"  {title}")
    print(line)
    header = f"{'':>{name_w}}" + "".join(
        f"{c[:width-2]:>{width}}" for c in df.columns
    )
    print(header)
    print(line)
    for idx, row in df.iterrows():
        cells = "".join(
            f"{v:>{width}.{decimals}f}" if v > 0 else f"{'·':>{width}}"
            for v in row
        )
        print(f"{str(idx):<{name_w}}{cells}")
    print(line)


def print_top_similar(sim_df: pd.DataFrame, label: str, top_n: int = 3):
    print(f"\nTop-{top_n} most similar {label}s:")
    for name in sim_df.index:
        peers = (
            sim_df[name]
            .drop(name)
            .sort_values(ascending=False)
            .head(top_n)
        )
        pairs = "  ".join(f"{p[:25]} ({v:.2f})" for p, v in peers.items())
        print(f"  {str(name):<20} → {pairs}")


def write_stats(raw: pd.DataFrame, norm: pd.DataFrame, sparse: csr_matrix, path: str):
    n_users, n_items = raw.shape
    total_cells = n_users * n_items
    non_zero = (raw > 0).sum().sum()
    sparsity = 1.0 - non_zero / total_cells

    lines = [
        "INTERACTION MATRIX STATISTICS",
        "=" * 40,
        f"Users           : {n_users}",
        f"Items           : {n_items}",
        f"Matrix shape    : {n_users} × {n_items}  ({total_cells} cells)",
        f"Observed pairs  : {non_zero}  ({non_zero/total_cells*100:.1f}%)",
        f"Sparsity        : {sparsity*100:.1f}%",
        "",
        "Raw score stats (non-zero only):",
        f"  Min   : {raw.values[raw.values > 0].min():.1f}",
        f"  Max   : {raw.values.max():.1f}",
        f"  Mean  : {raw.values[raw.values > 0].mean():.2f}",
        f"  Std   : {raw.values[raw.values > 0].std():.2f}",
        "",
        "Normalized score stats (non-zero only):",
        f"  Min   : {norm.values[norm.values > 0].min():.4f}",
        f"  Max   : {norm.values.max():.4f}",
        f"  Mean  : {norm.values[norm.values > 0].mean():.4f}",
        "",
        "Sparse matrix (CSR):",
        f"  nnz   : {sparse.nnz}",
        f"  dtype : {sparse.dtype}",
        f"  shape : {sparse.shape}",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("\n[1/6] Loading scores from database …")
    scores_df, users_df, products_df = load_data()
    print(f"       ✓ {len(scores_df)} (user, product) pairs loaded")

    print("\n[2/6] Building raw interaction matrix …")
    raw = build_raw_matrix(scores_df, users_df, products_df)
    raw.to_csv("output/interaction_matrix_raw.csv")
    print(f"       ✓ Shape: {raw.shape}  →  output/interaction_matrix_raw.csv")
    print_matrix(raw, "RAW USER × ITEM MATRIX  (behavior scores)", decimals=0)

    print("\n[3/6] Normalizing  (log1p → MinMax [0, 1]) …")
    norm = normalize_matrix(raw)
    norm.to_csv("output/interaction_matrix_normalized.csv", float_format="%.4f")
    print(f"       ✓ Saved  →  output/interaction_matrix_normalized.csv")
    print_matrix(norm, "NORMALIZED USER × ITEM MATRIX  [0 – 1]", decimals=3)

    print("\n[4/6] Building sparse CSR matrix …")
    sparse = to_sparse(norm)
    print(f"       ✓ CSR shape={sparse.shape}  nnz={sparse.nnz}  "
          f"density={sparse.nnz / (sparse.shape[0]*sparse.shape[1])*100:.1f}%")

    print("\n[5/6] Computing similarity matrices …")
    u_sim = user_similarity(norm)
    i_sim = item_similarity(norm)
    u_sim.to_csv("output/user_similarity.csv", float_format="%.4f")
    i_sim.to_csv("output/item_similarity.csv", float_format="%.4f")
    print("       ✓ output/user_similarity.csv")
    print("       ✓ output/item_similarity.csv")

    print_matrix(u_sim, "USER–USER COSINE SIMILARITY", decimals=3)
    print_top_similar(u_sim, "user")
    print_top_similar(i_sim, "item")

    print("\n[6/6] Summary statistics …")
    write_stats(raw, norm, sparse, "output/interaction_matrix_stats.txt")
    print("\n       ✓ output/interaction_matrix_stats.txt")

    print("\n" + "=" * 50)
    print("  Interaction Matrix build complete!")
    print("=" * 50)
    print("\nOutput files:")
    for f in sorted(Path("output").glob("*.csv")):
        size = f.stat().st_size
        print(f"  {f.name:<45} {size:>6} bytes")
    print(f"  {'interaction_matrix_stats.txt':<45} "
          f"{Path('output/interaction_matrix_stats.txt').stat().st_size:>6} bytes")


if __name__ == "__main__":
    main()
