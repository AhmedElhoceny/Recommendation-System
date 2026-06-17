import logging
from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from app.database import engine, Base
from app.routers import categories, products, users, cart, orders, events
from app.recommendations.matrix import router as matrix_router
from app.recommendations.hybrid import router as hybrid_router

logger = logging.getLogger(__name__)

tags_metadata = [
    {
        "name": "Root",
        "description": "Health-check / welcome endpoint.",
    },
    {
        "name": "Categories",
        "description": "Manage product **categories**.",
    },
    {
        "name": "Products",
        "description": "Create, read, update and delete **products** in the catalogue.",
    },
    {
        "name": "Users",
        "description": "Register and retrieve **customers**.",
    },
    {
        "name": "Cart",
        "description": "Add, update and remove items from a user's **shopping cart**.",
    },
    {
        "name": "Orders",
        "description": (
            "Checkout a cart into an **order** and manage order status. "
            "Possible statuses: `pending` → `processing` → `shipped` → `delivered` / `cancelled`."
        ),
    },
    {
        "name": "Events",
        "description": (
            "System event log — every significant action produces an event entry. "
            "Supports filtering by `event_type`, `user_id`, `product_id`, or `order_id`.\n\n"
            "**Event types:** `user_registered`, `product_viewed`, `product_searched`, "
            "`product_added_to_cart`, `product_removed_from_cart`, `cart_viewed`, "
            "`order_placed`, `order_status_changed`, `order_cancelled`, `product_reviewed`."
        ),
    },
    {
        "name": "Recommendations",
        "description": (
            "Collaborative-filtering recommendation engine.\n\n"
            "### Pipeline\n"
            "1. Raw events → behaviour signals (`behavior_signals.py` → `user_item_scores` table)\n"
            "2. Scores → normalised User × Item matrix (log1p + MinMax)\n"
            "3. User–User & Item–Item **cosine-similarity** matrices\n"
            "4. REST endpoints for recommendations & matrix inspection\n\n"
            "### Strategies\n"
            "- `user_cf` — weighted average of similar-users' interactions\n"
            "- `item_cf` — item-to-item similarity weighted by the user's own history\n\n"
            "Use `POST /recommendations/rebuild` after re-running `behavior_signals.py`."
        ),
    },
]

app = FastAPI(
    title="E-Commerce API",
    description=(
        "## E-Commerce REST API\n\n"
        "A lightweight e-commerce back-end built with **FastAPI** and **SQL Server**.\n\n"
        "### Features\n"
        "- Product catalogue with categories\n"
        "- User registration\n"
        "- Shopping cart management\n"
        "- Order checkout & status tracking\n\n"
        "### Quick start\n"
        "1. Register a user via `POST /users`\n"
        "2. Browse products via `GET /products`\n"
        "3. Add items to cart via `POST /cart`\n"
        "4. Checkout via `POST /orders/{user_id}/checkout`\n"
    ),
    version="1.0.0",
    openapi_tags=tags_metadata,
    contact={
        "name": "E-Commerce API Support",
    },
    license_info={
        "name": "MIT",
    },
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    swagger_ui_parameters={
        "defaultModelsExpandDepth": 1,
        "defaultModelExpandDepth": 2,
        "displayRequestDuration": True,
        "filter": True,
        "tryItOutEnabled": True,
    },
)

app.include_router(categories.router)
app.include_router(products.router)
app.include_router(users.router)
app.include_router(cart.router)
app.include_router(orders.router)
app.include_router(events.router)
app.include_router(matrix_router.router)
app.include_router(hybrid_router.router)


@app.on_event("startup")
def on_startup():
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created / verified successfully.")
    except Exception as exc:
        logger.error(
            "Could not connect to the database at startup: %s\n"
            "Make sure the database exists and credentials are correct. "
            "Run 'python create_db.py' to create the database first.",
            exc,
        )


@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Welcome to the E-Commerce API",
        "swagger_ui": "/docs",
        "redoc": "/redoc",
        "openapi_schema": "/openapi.json",
    }
