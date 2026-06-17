from sqlalchemy.orm import Session
from passlib.context import CryptContext
from app import models, schemas

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


# ── Category ─────────────────────────────────────────────────
def get_categories(db: Session):
    return db.query(models.Category).all()


def create_category(db: Session, category: schemas.CategoryCreate):
    db_cat = models.Category(name=category.name)
    db.add(db_cat)
    db.commit()
    db.refresh(db_cat)
    return db_cat


# ── Product ──────────────────────────────────────────────────
def get_products(db: Session, skip: int = 0, limit: int = 100):
    return db.query(models.Product).offset(skip).limit(limit).all()


def get_product(db: Session, product_id: int):
    return db.query(models.Product).filter(models.Product.id == product_id).first()


def create_product(db: Session, product: schemas.ProductCreate):
    db_product = models.Product(**product.model_dump())
    db.add(db_product)
    db.commit()
    db.refresh(db_product)
    return db_product


def update_product(db: Session, product_id: int, product: schemas.ProductUpdate):
    db_product = get_product(db, product_id)
    if not db_product:
        return None
    for key, value in product.model_dump(exclude_unset=True).items():
        setattr(db_product, key, value)
    db.commit()
    db.refresh(db_product)
    return db_product


def delete_product(db: Session, product_id: int):
    db_product = get_product(db, product_id)
    if db_product:
        db.delete(db_product)
        db.commit()
    return db_product


# ── User ─────────────────────────────────────────────────────
def get_user(db: Session, user_id: int):
    return db.query(models.User).filter(models.User.id == user_id).first()


def get_user_by_email(db: Session, email: str):
    return db.query(models.User).filter(models.User.email == email).first()


def get_users(db: Session):
    return db.query(models.User).all()


def create_user(db: Session, user: schemas.UserCreate):
    hashed = pwd_context.hash(user.password)
    db_user = models.User(name=user.name, email=user.email, hashed_password=hashed)
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user


# ── Cart ─────────────────────────────────────────────────────
def get_cart(db: Session, user_id: int):
    return db.query(models.CartItem).filter(models.CartItem.user_id == user_id).all()


def add_to_cart(db: Session, item: schemas.CartItemCreate):
    existing = db.query(models.CartItem).filter(
        models.CartItem.user_id == item.user_id,
        models.CartItem.product_id == item.product_id,
    ).first()
    if existing:
        existing.quantity += item.quantity
        db.commit()
        db.refresh(existing)
        return existing
    db_item = models.CartItem(**item.model_dump())
    db.add(db_item)
    db.commit()
    db.refresh(db_item)
    return db_item


def update_cart_item(db: Session, item_id: int, quantity: int):
    item = db.query(models.CartItem).filter(models.CartItem.id == item_id).first()
    if item:
        item.quantity = quantity
        db.commit()
        db.refresh(item)
    return item


def remove_from_cart(db: Session, item_id: int):
    item = db.query(models.CartItem).filter(models.CartItem.id == item_id).first()
    if item:
        db.delete(item)
        db.commit()
    return item


# ── Order ────────────────────────────────────────────────────
def checkout(db: Session, user_id: int):
    cart_items = get_cart(db, user_id)
    if not cart_items:
        return None
    total = sum(item.product.price * item.quantity for item in cart_items)
    order = models.Order(user_id=user_id, total_amount=total, status="pending")
    db.add(order)
    db.flush()
    for item in cart_items:
        db.add(models.OrderItem(
            order_id=order.id,
            product_id=item.product_id,
            quantity=item.quantity,
            unit_price=item.product.price,
        ))
        item.product.stock = max(0, item.product.stock - item.quantity)
        db.delete(item)
    db.commit()
    db.refresh(order)
    return order


def get_orders(db: Session, user_id: int):
    return db.query(models.Order).filter(models.Order.user_id == user_id).all()


def get_order(db: Session, order_id: int):
    return db.query(models.Order).filter(models.Order.id == order_id).first()


def update_order_status(db: Session, order_id: int, status: str):
    order = get_order(db, order_id)
    if order:
        order.status = status
        db.commit()
        db.refresh(order)
    return order


# ── Event ─────────────────────────────────────────────────────
def create_event(db: Session, event: schemas.EventCreate) -> models.Event:
    db_event = models.Event(**event.model_dump())
    db.add(db_event)
    db.commit()
    db.refresh(db_event)
    return db_event


def get_events(
    db: Session,
    event_type: str = None,
    user_id: int = None,
    product_id: int = None,
    order_id: int = None,
    skip: int = 0,
    limit: int = 100,
):
    q = db.query(models.Event)
    if event_type:
        q = q.filter(models.Event.event_type == event_type)
    if user_id:
        q = q.filter(models.Event.user_id == user_id)
    if product_id:
        q = q.filter(models.Event.product_id == product_id)
    if order_id:
        q = q.filter(models.Event.order_id == order_id)
    return q.order_by(models.Event.created_at.desc()).offset(skip).limit(limit).all()


def get_event(db: Session, event_id: int) -> models.Event:
    return db.query(models.Event).filter(models.Event.id == event_id).first()
