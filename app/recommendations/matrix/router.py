"""
app/recommendations/matrix/router.py
──────────────────────────────────────
REST endpoints for the cosine-similarity (matrix-based) recommendation approach.
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import List, Literal

from app.database import get_db
from app.recommendations.matrix.engine import engine_instance
from app import schemas

router = APIRouter(prefix="/recommendations", tags=["Recommendations"])


# ── helpers ────────────────────────────────────────────────────────────────────

def _ensure_engine_ready(db: Session):
    if engine_instance._built_at is None:
        try:
            engine_instance.build(db)
        except ValueError as exc:
            raise HTTPException(
                status_code=503,
                detail=str(exc) + " Run scripts/behavior_signals.py then POST /recommendations/rebuild.",
            )


# ── user endpoints ─────────────────────────────────────────────────────────────

@router.get(
    "/user/{user_id}",
    response_model=List[schemas.RecommendedProduct],
    summary="Recommend products for a user (cosine-similarity CF)",
    description=(
        "Returns a ranked list of products the user has **not yet interacted with**, "
        "scored via collaborative filtering.\n\n"
        "* `user_cf` — weighted average of similar-users' interactions\n"
        "* `item_cf` — sum of item-to-item similarities weighted by the user's own history"
    ),
)
def recommend_for_user(
    user_id: int,
    top_n: int = Query(5, ge=1, le=50, description="Number of recommendations to return"),
    strategy: Literal["user_cf", "item_cf"] = Query("user_cf", description="Recommendation strategy"),
    db: Session = Depends(get_db),
):
    _ensure_engine_ready(db)
    results = engine_instance.recommend_for_user(user_id=user_id, db=db, top_n=top_n, strategy=strategy)
    if not results and engine_instance._user_index.get(user_id) is None:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found in matrix.")
    return results


@router.get(
    "/user/{user_id}/similar-users",
    response_model=List[schemas.SimilarUser],
    summary="Get users most similar to the given user",
    description="Returns the **top-N most similar users** based on cosine similarity of their interaction vectors.",
)
def get_similar_users(
    user_id: int,
    top_n: int = Query(3, ge=1, le=20, description="Number of similar users to return"),
    db: Session = Depends(get_db),
):
    _ensure_engine_ready(db)
    results = engine_instance.similar_users(user_id=user_id, db=db, top_n=top_n)
    if not results and engine_instance._user_index.get(user_id) is None:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found in matrix.")
    return results


# ── item endpoints ─────────────────────────────────────────────────────────────

@router.get(
    "/item/{product_id}/similar",
    response_model=List[schemas.SimilarProduct],
    summary="Get items most similar to the given product (cosine-similarity)",
    description="Returns the **top-N most similar products** using item-item cosine similarity.",
)
def get_similar_items(
    product_id: int,
    top_n: int = Query(5, ge=1, le=50, description="Number of similar items to return"),
    db: Session = Depends(get_db),
):
    _ensure_engine_ready(db)
    results = engine_instance.similar_items(product_id=product_id, db=db, top_n=top_n)
    if not results and engine_instance._item_index.get(product_id) is None:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found in matrix.")
    return results


# ── matrix inspection ─────────────────────────────────────────────────────────

@router.get(
    "/matrix/stats",
    response_model=schemas.MatrixStats,
    summary="Interaction matrix statistics",
    description="Summary statistics: dimensions, sparsity, score distribution, last build time.",
)
def get_matrix_stats(db: Session = Depends(get_db)):
    _ensure_engine_ready(db)
    return engine_instance.get_stats(db)


@router.get(
    "/matrix",
    response_model=schemas.MatrixSnapshot,
    summary="Inspect the interaction matrix",
    description="Returns the full User × Item matrix. Set `normalised=true` for log1p + MinMax scaled values.",
)
def get_matrix(
    normalised: bool = Query(False, description="Return normalised matrix instead of raw scores"),
    db: Session = Depends(get_db),
):
    _ensure_engine_ready(db)
    return engine_instance.get_matrix_snapshot(db, normalised=normalised)


@router.get(
    "/matrix/user-similarity",
    summary="User–User similarity matrix",
    description="Returns the full User × User cosine-similarity matrix.",
)
def get_user_similarity_matrix(db: Session = Depends(get_db)):
    _ensure_engine_ready(db)
    sim = engine_instance._user_sim
    return {
        "matrix_type": "user_similarity",
        "labels": list(sim.index),
        "values": sim.round(4).values.tolist(),
        "built_at": engine_instance._built_at.isoformat(),
    }


@router.get(
    "/matrix/item-similarity",
    summary="Item–Item similarity matrix",
    description="Returns the full Item × Item cosine-similarity matrix.",
)
def get_item_similarity_matrix(db: Session = Depends(get_db)):
    _ensure_engine_ready(db)
    sim = engine_instance._item_sim
    return {
        "matrix_type": "item_similarity",
        "labels": list(sim.index),
        "values": sim.round(4).values.tolist(),
        "built_at": engine_instance._built_at.isoformat(),
    }


# ── rebuild ────────────────────────────────────────────────────────────────────

@router.post(
    "/rebuild",
    response_model=schemas.RebuildResult,
    summary="Rebuild the interaction matrix and similarity matrices",
    description=(
        "Re-reads `user_item_scores` from the database, rebuilds the full "
        "User × Item matrix, recomputes user-user and item-item cosine similarities."
    ),
    status_code=200,
)
def rebuild_matrices(db: Session = Depends(get_db)):
    try:
        result = engine_instance.build(db)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return result
