"""
app/recommendations/hybrid/router.py
──────────────────────────────────────
REST endpoints for the hybrid ALS + SVD recommendation model.
"""

from fastapi import APIRouter, HTTPException, Query
from typing import List

from app.recommendations.hybrid.engine import hybrid_engine
from app import schemas

router = APIRouter(prefix="/recommendations/hybrid", tags=["Recommendations"])


@router.get(
    "/status",
    response_model=schemas.HybridStatus,
    summary="Hybrid model status",
    description=(
        "Returns metadata about the loaded hybrid model: training timestamp, "
        "dataset dimensions, hyperparameters, and factor shapes. "
        "Returns `loaded: false` if the model has not been loaded yet."
    ),
)
def hybrid_status():
    return hybrid_engine.status()


@router.post(
    "/load",
    response_model=schemas.HybridLoadResult,
    summary="Load (or reload) the hybrid model",
    description=(
        "Loads all artefacts from the `models/` directory into memory. "
        "Safe to call after running `training/train_hybrid.py` to pick up a freshly "
        "trained model without restarting the server."
    ),
    status_code=200,
)
def hybrid_load():
    try:
        hybrid_engine.load()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {"loaded": True, "message": "Hybrid model loaded successfully."}


@router.get(
    "/user/{user_id}",
    response_model=List[schemas.HybridRecommendedProduct],
    summary="Hybrid recommendations for a user",
    description=(
        "Returns top-N recommendations using the **hybrid ALS + content model**.\n\n"
        "Score formula: `cf_alpha × CF_score + (1 - cf_alpha) × content_score`\n\n"
        "* **Known user** — full hybrid scoring (CF + content)\n"
        "* **Unknown user** — cold-start: pure content similarity via item centroid\n\n"
        "Adjust `cf_alpha` per request: `0` = pure content, `1` = pure collaborative filter."
    ),
)
def hybrid_recommend(
    user_id: int,
    top_n: int = Query(5, ge=1, le=50, description="Number of recommendations"),
    exclude_seen: bool = Query(True, description="Exclude already-interacted items"),
    cf_alpha: float = Query(
        0.7, ge=0.0, le=1.0,
        description="CF weight (0=pure content, 1=pure CF). Defaults to trained value.",
    ),
):
    try:
        results = hybrid_engine.recommend(
            user_id=user_id, top_n=top_n, exclude_seen=exclude_seen, cf_alpha=cf_alpha,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return results


@router.get(
    "/item/{product_id}/similar",
    response_model=List[schemas.HybridSimilarProduct],
    summary="Content-based similar items (hybrid model)",
    description=(
        "Returns top-N items most similar to the given product based on "
        "**SVD content-space cosine similarity** (category, price bucket, stock level)."
    ),
)
def hybrid_similar_items(
    product_id: int,
    top_n: int = Query(5, ge=1, le=50, description="Number of similar items"),
):
    try:
        results = hybrid_engine.similar_items(product_id=product_id, top_n=top_n)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return results
