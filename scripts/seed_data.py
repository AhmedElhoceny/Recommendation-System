"""
Seed script — populates E-CommerceDB with realistic mock data.
Usage:  python seed_data.py
"""
import urllib.parse
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from passlib.context import CryptContext

load_dotenv()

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
Session = sessionmaker(bind=engine)

# Import models AFTER engine is set up to reuse app models
from app.models import Base, Category, Product, User, CartItem, Order, OrderItem, Event, EventType

pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")


# ── Helper ────────────────────────────────────────────────────────────────────
def clear_tables(db):
    """Delete all rows in dependency order."""
    print("  Clearing existing data …")
    db.execute(text("DELETE FROM events"))
    db.execute(text("DELETE FROM order_items"))
    db.execute(text("DELETE FROM orders"))
    db.execute(text("DELETE FROM cart_items"))
    db.execute(text("DELETE FROM products"))
    db.execute(text("DELETE FROM categories"))
    db.execute(text("DELETE FROM users"))
    db.commit()
    print("  Done.\n")


# ── Seed data definitions ─────────────────────────────────────────────────────
CATEGORIES = [
    "Electronics",
    "Clothing & Apparel",
    "Books",
    "Home & Kitchen",
    "Sports & Outdoors",
]

PRODUCTS = [
    # Electronics
    {"name": "Wireless Noise-Cancelling Headphones", "description": "Over-ear Bluetooth headphones with 30-hour battery.", "price": 199.99, "stock": 50, "category": "Electronics"},
    {"name": "4K Smart TV – 55\"", "description": "Ultra HD smart TV with built-in streaming apps.", "price": 649.99, "stock": 20, "category": "Electronics"},
    {"name": "Mechanical Keyboard", "description": "TKL layout, Cherry MX switches, RGB backlight.", "price": 89.99, "stock": 80, "category": "Electronics"},
    {"name": "USB-C Hub 7-in-1", "description": "HDMI, USB-A ×3, SD card, PD charging.", "price": 34.99, "stock": 120, "category": "Electronics"},
    {"name": "Portable SSD 1 TB", "description": "NVMe speed in a pocket-sized form factor.", "price": 109.99, "stock": 60, "category": "Electronics"},

    # Clothing
    {"name": "Classic White T-Shirt", "description": "100% organic cotton, available in S–XXL.", "price": 19.99, "stock": 200, "category": "Clothing & Apparel"},
    {"name": "Slim Fit Chinos", "description": "Stretch fabric, multiple colours.", "price": 49.99, "stock": 150, "category": "Clothing & Apparel"},
    {"name": "Waterproof Hiking Jacket", "description": "3-layer shell, sealed seams, packable design.", "price": 129.99, "stock": 40, "category": "Clothing & Apparel"},
    {"name": "Running Shoes", "description": "Lightweight mesh upper, responsive foam midsole.", "price": 84.99, "stock": 90, "category": "Clothing & Apparel"},

    # Books
    {"name": "Clean Code", "description": "A handbook of agile software craftsmanship by Robert C. Martin.", "price": 35.99, "stock": 75, "category": "Books"},
    {"name": "Designing Data-Intensive Applications", "description": "The big ideas behind reliable, scalable, and maintainable systems.", "price": 49.99, "stock": 60, "category": "Books"},
    {"name": "Atomic Habits", "description": "Tiny changes, remarkable results – James Clear.", "price": 16.99, "stock": 110, "category": "Books"},
    {"name": "The Pragmatic Programmer", "description": "Your journey to mastery – 20th anniversary edition.", "price": 39.99, "stock": 55, "category": "Books"},

    # Home & Kitchen
    {"name": "Stainless Steel Coffee Maker", "description": "12-cup programmable drip coffee machine.", "price": 59.99, "stock": 45, "category": "Home & Kitchen"},
    {"name": "Non-Stick Cookware Set (10 pc)", "description": "Oven-safe, dishwasher-safe aluminium set.", "price": 79.99, "stock": 35, "category": "Home & Kitchen"},
    {"name": "Robot Vacuum Cleaner", "description": "LiDAR navigation, auto-empty base, works with voice assistants.", "price": 349.99, "stock": 25, "category": "Home & Kitchen"},

    # Sports
    {"name": "Yoga Mat Premium", "description": "6mm thick, non-slip, eco-friendly TPE material.", "price": 29.99, "stock": 130, "category": "Sports & Outdoors"},
    {"name": "Adjustable Dumbbells Set (5–52 lb)", "description": "Replaces 15 sets of weights, quick-adjust dial.", "price": 299.99, "stock": 18, "category": "Sports & Outdoors"},
    {"name": "Mountain Bike Helmet", "description": "MIPS protection, 19 vents, adjustable fit system.", "price": 64.99, "stock": 70, "category": "Sports & Outdoors"},
]

USERS = [
    {"name": "Alice Johnson",  "email": "alice@example.com",  "password": "Alice@1234"},
    {"name": "Bob Smith",      "email": "bob@example.com",    "password": "Bob@1234"},
    {"name": "Carol Williams", "email": "carol@example.com",  "password": "Carol@1234"},
    {"name": "David Brown",    "email": "david@example.com",  "password": "David@1234"},
    {"name": "Eva Martinez",   "email": "eva@example.com",    "password": "Eva@1234"},
]


# ── Main seeder ───────────────────────────────────────────────────────────────
def seed():
    Base.metadata.create_all(bind=engine)
    db = Session()

    try:
        clear_tables(db)

        # 1. Categories
        print("Seeding categories …")
        cat_map = {}
        for name in CATEGORIES:
            c = Category(name=name)
            db.add(c)
            db.flush()
            cat_map[name] = c.id
        db.commit()
        print(f"  ✓ {len(CATEGORIES)} categories\n")

        # 2. Products
        print("Seeding products …")
        prod_map = {}
        for p in PRODUCTS:
            obj = Product(
                name=p["name"],
                description=p["description"],
                price=p["price"],
                stock=p["stock"],
                category_id=cat_map[p["category"]],
            )
            db.add(obj)
            db.flush()
            prod_map[p["name"]] = obj
        db.commit()
        print(f"  ✓ {len(PRODUCTS)} products\n")

        # 3. Users
        print("Seeding users …")
        user_objs = []
        for u in USERS:
            obj = User(
                name=u["name"],
                email=u["email"],
                hashed_password=pwd_ctx.hash(u["password"]),
            )
            db.add(obj)
            db.flush()
            user_objs.append(obj)
        db.commit()
        print(f"  ✓ {len(USERS)} users\n")

        # 4. Cart items (a couple of items per user)
        print("Seeding cart items …")
        cart_data = [
            # (user_index, product_name, qty)
            (0, "Wireless Noise-Cancelling Headphones", 1),
            (0, "Portable SSD 1 TB", 2),
            (1, "Clean Code", 1),
            (1, "Adjustable Dumbbells Set (5–52 lb)", 1),
            (2, "Yoga Mat Premium", 3),
            (3, "Robot Vacuum Cleaner", 1),
            (4, "Running Shoes", 1),
            (4, "Waterproof Hiking Jacket", 1),
        ]
        for uid, pname, qty in cart_data:
            db.add(CartItem(
                user_id=user_objs[uid].id,
                product_id=prod_map[pname].id,
                quantity=qty,
            ))
        db.commit()
        print(f"  ✓ {len(cart_data)} cart items\n")

        # 5. Orders (completed orders, not tied to the live cart)
        print("Seeding orders …")
        orders_data = [
            {
                "user_idx": 0,
                "status": "delivered",
                "items": [
                    ("Mechanical Keyboard", 1),
                    ("USB-C Hub 7-in-1", 1),
                ],
            },
            {
                "user_idx": 1,
                "status": "shipped",
                "items": [
                    ("4K Smart TV – 55\"", 1),
                ],
            },
            {
                "user_idx": 2,
                "status": "processing",
                "items": [
                    ("Atomic Habits", 2),
                    ("The Pragmatic Programmer", 1),
                ],
            },
            {
                "user_idx": 3,
                "status": "pending",
                "items": [
                    ("Non-Stick Cookware Set (10 pc)", 1),
                    ("Stainless Steel Coffee Maker", 1),
                ],
            },
            {
                "user_idx": 4,
                "status": "delivered",
                "items": [
                    ("Mountain Bike Helmet", 1),
                    ("Yoga Mat Premium", 2),
                ],
            },
        ]

        for o in orders_data:
            total = sum(
                prod_map[pname].price * qty
                for pname, qty in o["items"]
            )
            order = Order(
                user_id=user_objs[o["user_idx"]].id,
                total_amount=round(total, 2),
                status=o["status"],
            )
            db.add(order)
            db.flush()
            for pname, qty in o["items"]:
                prod = prod_map[pname]
                db.add(OrderItem(
                    order_id=order.id,
                    product_id=prod.id,
                    quantity=qty,
                    unit_price=prod.price,
                ))
        db.commit()
        print(f"  ✓ {len(orders_data)} orders\n")

        # 6. Events — realistic activity log tied to the data above
        print("Seeding events …")

        # Fetch the committed orders in insertion order so we can reference them
        all_orders = db.query(Order).order_by(Order.id).all()
        # order index matches orders_data index
        o0, o1, o2, o3, o4 = all_orders

        import json

        events_to_seed = [
            # ── User registrations ─────────────────────────────────────────
            Event(event_type=EventType.USER_REGISTERED, user_id=user_objs[0].id,
                  metadata_json=json.dumps({"source": "web"})),
            Event(event_type=EventType.USER_REGISTERED, user_id=user_objs[1].id,
                  metadata_json=json.dumps({"source": "mobile"})),
            Event(event_type=EventType.USER_REGISTERED, user_id=user_objs[2].id,
                  metadata_json=json.dumps({"source": "web"})),
            Event(event_type=EventType.USER_REGISTERED, user_id=user_objs[3].id,
                  metadata_json=json.dumps({"source": "referral"})),
            Event(event_type=EventType.USER_REGISTERED, user_id=user_objs[4].id,
                  metadata_json=json.dumps({"source": "mobile"})),

            # ── Product searches ──────────────────────────────────────────
            Event(event_type=EventType.PRODUCT_SEARCHED, user_id=user_objs[0].id,
                  metadata_json=json.dumps({"query": "headphones", "results": 3})),
            Event(event_type=EventType.PRODUCT_SEARCHED, user_id=user_objs[1].id,
                  metadata_json=json.dumps({"query": "4k tv", "results": 1})),
            Event(event_type=EventType.PRODUCT_SEARCHED, user_id=user_objs[2].id,
                  metadata_json=json.dumps({"query": "clean code book", "results": 2})),
            Event(event_type=EventType.PRODUCT_SEARCHED, user_id=user_objs[4].id,
                  metadata_json=json.dumps({"query": "running shoes", "results": 4})),

            # ── Product views ─────────────────────────────────────────────
            Event(event_type=EventType.PRODUCT_VIEWED,
                  user_id=user_objs[0].id, product_id=prod_map["Wireless Noise-Cancelling Headphones"].id,
                  metadata_json=json.dumps({"referrer": "search"})),
            Event(event_type=EventType.PRODUCT_VIEWED,
                  user_id=user_objs[0].id, product_id=prod_map["Portable SSD 1 TB"].id,
                  metadata_json=json.dumps({"referrer": "homepage"})),
            Event(event_type=EventType.PRODUCT_VIEWED,
                  user_id=user_objs[1].id, product_id=prod_map["4K Smart TV – 55\""].id,
                  metadata_json=json.dumps({"referrer": "search"})),
            Event(event_type=EventType.PRODUCT_VIEWED,
                  user_id=user_objs[1].id, product_id=prod_map["Mechanical Keyboard"].id,
                  metadata_json=json.dumps({"referrer": "recommendation"})),
            Event(event_type=EventType.PRODUCT_VIEWED,
                  user_id=user_objs[2].id, product_id=prod_map["Clean Code"].id,
                  metadata_json=json.dumps({"referrer": "search"})),
            Event(event_type=EventType.PRODUCT_VIEWED,
                  user_id=user_objs[2].id, product_id=prod_map["Atomic Habits"].id,
                  metadata_json=json.dumps({"referrer": "category_page"})),
            Event(event_type=EventType.PRODUCT_VIEWED,
                  user_id=user_objs[3].id, product_id=prod_map["Robot Vacuum Cleaner"].id,
                  metadata_json=json.dumps({"referrer": "email_campaign"})),
            Event(event_type=EventType.PRODUCT_VIEWED,
                  user_id=user_objs[4].id, product_id=prod_map["Running Shoes"].id,
                  metadata_json=json.dumps({"referrer": "search"})),
            Event(event_type=EventType.PRODUCT_VIEWED,
                  user_id=user_objs[4].id, product_id=prod_map["Mountain Bike Helmet"].id,
                  metadata_json=json.dumps({"referrer": "recommendation"})),

            # ── Add to cart ───────────────────────────────────────────────
            Event(event_type=EventType.PRODUCT_ADDED_TO_CART,
                  user_id=user_objs[0].id, product_id=prod_map["Wireless Noise-Cancelling Headphones"].id,
                  metadata_json=json.dumps({"quantity": 1})),
            Event(event_type=EventType.PRODUCT_ADDED_TO_CART,
                  user_id=user_objs[0].id, product_id=prod_map["Portable SSD 1 TB"].id,
                  metadata_json=json.dumps({"quantity": 2})),
            Event(event_type=EventType.PRODUCT_ADDED_TO_CART,
                  user_id=user_objs[1].id, product_id=prod_map["Clean Code"].id,
                  metadata_json=json.dumps({"quantity": 1})),
            Event(event_type=EventType.PRODUCT_ADDED_TO_CART,
                  user_id=user_objs[1].id, product_id=prod_map["Adjustable Dumbbells Set (5–52 lb)"].id,
                  metadata_json=json.dumps({"quantity": 1})),
            Event(event_type=EventType.PRODUCT_ADDED_TO_CART,
                  user_id=user_objs[2].id, product_id=prod_map["Yoga Mat Premium"].id,
                  metadata_json=json.dumps({"quantity": 3})),
            Event(event_type=EventType.PRODUCT_ADDED_TO_CART,
                  user_id=user_objs[3].id, product_id=prod_map["Robot Vacuum Cleaner"].id,
                  metadata_json=json.dumps({"quantity": 1})),
            Event(event_type=EventType.PRODUCT_ADDED_TO_CART,
                  user_id=user_objs[4].id, product_id=prod_map["Running Shoes"].id,
                  metadata_json=json.dumps({"quantity": 1})),
            Event(event_type=EventType.PRODUCT_ADDED_TO_CART,
                  user_id=user_objs[4].id, product_id=prod_map["Waterproof Hiking Jacket"].id,
                  metadata_json=json.dumps({"quantity": 1})),

            # ── Remove from cart (one item changed their mind) ─────────────
            Event(event_type=EventType.PRODUCT_REMOVED_FROM_CART,
                  user_id=user_objs[2].id, product_id=prod_map["Yoga Mat Premium"].id,
                  metadata_json=json.dumps({"reason": "price"})),

            # ── Cart viewed ────────────────────────────────────────────────
            Event(event_type=EventType.CART_VIEWED, user_id=user_objs[0].id),
            Event(event_type=EventType.CART_VIEWED, user_id=user_objs[1].id),
            Event(event_type=EventType.CART_VIEWED, user_id=user_objs[3].id),
            Event(event_type=EventType.CART_VIEWED, user_id=user_objs[4].id),

            # ── Orders placed ──────────────────────────────────────────────
            Event(event_type=EventType.ORDER_PLACED,
                  user_id=user_objs[0].id, order_id=o0.id,
                  metadata_json=json.dumps({"total": o0.total_amount, "items": 2})),
            Event(event_type=EventType.ORDER_PLACED,
                  user_id=user_objs[1].id, order_id=o1.id,
                  metadata_json=json.dumps({"total": o1.total_amount, "items": 1})),
            Event(event_type=EventType.ORDER_PLACED,
                  user_id=user_objs[2].id, order_id=o2.id,
                  metadata_json=json.dumps({"total": o2.total_amount, "items": 2})),
            Event(event_type=EventType.ORDER_PLACED,
                  user_id=user_objs[3].id, order_id=o3.id,
                  metadata_json=json.dumps({"total": o3.total_amount, "items": 2})),
            Event(event_type=EventType.ORDER_PLACED,
                  user_id=user_objs[4].id, order_id=o4.id,
                  metadata_json=json.dumps({"total": o4.total_amount, "items": 2})),

            # ── Order status changes ───────────────────────────────────────
            # Alice's order: pending → processing → shipped → delivered
            Event(event_type=EventType.ORDER_STATUS_CHANGED,
                  user_id=user_objs[0].id, order_id=o0.id,
                  metadata_json=json.dumps({"from": "pending", "to": "processing"})),
            Event(event_type=EventType.ORDER_STATUS_CHANGED,
                  user_id=user_objs[0].id, order_id=o0.id,
                  metadata_json=json.dumps({"from": "processing", "to": "shipped"})),
            Event(event_type=EventType.ORDER_STATUS_CHANGED,
                  user_id=user_objs[0].id, order_id=o0.id,
                  metadata_json=json.dumps({"from": "shipped", "to": "delivered"})),
            # Bob's: pending → processing → shipped
            Event(event_type=EventType.ORDER_STATUS_CHANGED,
                  user_id=user_objs[1].id, order_id=o1.id,
                  metadata_json=json.dumps({"from": "pending", "to": "processing"})),
            Event(event_type=EventType.ORDER_STATUS_CHANGED,
                  user_id=user_objs[1].id, order_id=o1.id,
                  metadata_json=json.dumps({"from": "processing", "to": "shipped"})),
            # Carol's: pending → processing
            Event(event_type=EventType.ORDER_STATUS_CHANGED,
                  user_id=user_objs[2].id, order_id=o2.id,
                  metadata_json=json.dumps({"from": "pending", "to": "processing"})),
            # Eva's: pending → processing → shipped → delivered
            Event(event_type=EventType.ORDER_STATUS_CHANGED,
                  user_id=user_objs[4].id, order_id=o4.id,
                  metadata_json=json.dumps({"from": "pending", "to": "processing"})),
            Event(event_type=EventType.ORDER_STATUS_CHANGED,
                  user_id=user_objs[4].id, order_id=o4.id,
                  metadata_json=json.dumps({"from": "processing", "to": "shipped"})),
            Event(event_type=EventType.ORDER_STATUS_CHANGED,
                  user_id=user_objs[4].id, order_id=o4.id,
                  metadata_json=json.dumps({"from": "shipped", "to": "delivered"})),

            # ── Product reviews (after delivery) ───────────────────────────
            Event(event_type=EventType.PRODUCT_REVIEWED,
                  user_id=user_objs[0].id, product_id=prod_map["Mechanical Keyboard"].id,
                  metadata_json=json.dumps({"rating": 5, "comment": "Excellent build quality!"})),
            Event(event_type=EventType.PRODUCT_REVIEWED,
                  user_id=user_objs[0].id, product_id=prod_map["USB-C Hub 7-in-1"].id,
                  metadata_json=json.dumps({"rating": 4, "comment": "Good value for money."})),
            Event(event_type=EventType.PRODUCT_REVIEWED,
                  user_id=user_objs[4].id, product_id=prod_map["Mountain Bike Helmet"].id,
                  metadata_json=json.dumps({"rating": 5, "comment": "Very comfortable and safe."})),
            Event(event_type=EventType.PRODUCT_REVIEWED,
                  user_id=user_objs[4].id, product_id=prod_map["Yoga Mat Premium"].id,
                  metadata_json=json.dumps({"rating": 4, "comment": "Great grip, easy to clean."})),
        ]

        for ev in events_to_seed:
            db.add(ev)
        db.commit()
        print(f"  ✓ {len(events_to_seed)} events\n")

        print("=" * 45)
        print("  Seeding complete!")
        print("=" * 45)
        print("\nTest credentials:")
        for u in USERS:
            print(f"  {u['email']}  /  {u['password']}")

    except Exception as e:
        db.rollback()
        print(f"\n[ERROR] Seeding failed: {e}")
        raise
    finally:
        db.close()


if __name__ == "__main__":
    seed()
