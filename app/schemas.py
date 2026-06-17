from pydantic import BaseModel, EmailStr
from typing import Optional, List
from datetime import datetime
from app.models import EventType


# ── Category ────────────────────────────────────────────────
class CategoryBase(BaseModel):
    name: str

class CategoryCreate(CategoryBase):
    pass

class Category(CategoryBase):
    id: int
    class Config:
        from_attributes = True


# ── Product ─────────────────────────────────────────────────
class ProductBase(BaseModel):
    name: str
    description: Optional[str] = None
    price: float
    stock: int = 0
    category_id: Optional[int] = None

class ProductCreate(ProductBase):
    pass

class ProductUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    price: Optional[float] = None
    stock: Optional[int] = None
    category_id: Optional[int] = None

class Product(ProductBase):
    id: int
    created_at: Optional[datetime] = None
    class Config:
        from_attributes = True


# ── User ─────────────────────────────────────────────────────
class UserCreate(BaseModel):
    name: str
    email: EmailStr
    password: str

class User(BaseModel):
    id: int
    name: str
    email: str
    created_at: Optional[datetime] = None
    class Config:
        from_attributes = True


# ── Cart ─────────────────────────────────────────────────────
class CartItemCreate(BaseModel):
    user_id: int
    product_id: int
    quantity: int = 1

class CartItemUpdate(BaseModel):
    quantity: int

class CartItem(BaseModel):
    id: int
    user_id: int
    product_id: int
    quantity: int
    product: Optional[Product] = None
    class Config:
        from_attributes = True


# ── Order ────────────────────────────────────────────────────
class OrderItemOut(BaseModel):
    id: int
    product_id: int
    quantity: int
    unit_price: float
    product: Optional[Product] = None
    class Config:
        from_attributes = True

class OrderOut(BaseModel):
    id: int
    user_id: int
    total_amount: float
    status: str
    created_at: Optional[datetime] = None
    order_items: List[OrderItemOut] = []
    class Config:
        from_attributes = True

class OrderStatusUpdate(BaseModel):
    status: str


# ── Event ─────────────────────────────────────────────────────
class EventCreate(BaseModel):
    event_type: EventType
    user_id: Optional[int] = None
    product_id: Optional[int] = None
    order_id: Optional[int] = None
    metadata_json: Optional[str] = None

class EventOut(BaseModel):
    id: int
    event_type: EventType
    user_id: Optional[int] = None
    product_id: Optional[int] = None
    order_id: Optional[int] = None
    metadata_json: Optional[str] = None
    created_at: Optional[datetime] = None
    class Config:
        from_attributes = True


# ── Recommendations ───────────────────────────────────────────
class SimilarUser(BaseModel):
    user_id: int
    user_name: str
    similarity: float

class RecommendedProduct(BaseModel):
    product_id: int
    product_name: str
    predicted_score: float
    reason: str          # "user_cf" | "item_cf"

class SimilarProduct(BaseModel):
    product_id: int
    product_name: str
    similarity: float

class MatrixSnapshot(BaseModel):
    matrix_type: str
    users: List[str]
    items: List[str]
    values: List[List[float]]
    built_at: Optional[str] = None

class MatrixStats(BaseModel):
    built_at: str
    users: int
    items: int
    matrix_shape: str
    observed_pairs: int
    coverage_pct: float
    sparsity_pct: float
    raw_score_min: float
    raw_score_max: float
    raw_score_mean: float

class RebuildResult(BaseModel):
    users: int
    items: int
    observed_pairs: int
    sparsity_pct: float
    built_at: str


# ── Hybrid Recommendations ───────────────────────────────────
class HybridRecommendedProduct(BaseModel):
    product_id: int
    name: str
    score: float
    cf_score: float
    content_score: float

class HybridSimilarProduct(BaseModel):
    product_id: int
    name: str
    similarity: float

class HybridStatus(BaseModel):
    loaded: bool
    message: Optional[str] = None
    trained_at: Optional[str] = None
    n_users: Optional[int] = None
    n_items: Optional[int] = None
    als_factors: Optional[int] = None
    als_iterations: Optional[int] = None
    svd_components: Optional[int] = None
    variance_explained: Optional[float] = None
    default_cf_alpha: Optional[float] = None
    item_factors_shape: Optional[List[int]] = None
    user_factors_shape: Optional[List[int]] = None

class HybridLoadResult(BaseModel):
    loaded: bool
    message: str
