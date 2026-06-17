from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime, Enum as SAEnum
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import enum
from app.database import Base


class EventType(str, enum.Enum):
    USER_REGISTERED       = "user_registered"
    PRODUCT_VIEWED        = "product_viewed"
    PRODUCT_SEARCHED      = "product_searched"
    PRODUCT_ADDED_TO_CART = "product_added_to_cart"
    PRODUCT_REMOVED_FROM_CART = "product_removed_from_cart"
    CART_VIEWED           = "cart_viewed"
    ORDER_PLACED          = "order_placed"
    ORDER_STATUS_CHANGED  = "order_status_changed"
    ORDER_CANCELLED       = "order_cancelled"
    PRODUCT_REVIEWED      = "product_reviewed"


class Category(Base):
    __tablename__ = "categories"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), unique=True, nullable=False)

    products = relationship("Product", back_populates="category")


class Product(Base):
    __tablename__ = "products"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    description = Column(String(1000), nullable=True)
    price = Column(Float, nullable=False)
    stock = Column(Integer, default=0)
    category_id = Column(Integer, ForeignKey("categories.id"), nullable=True)
    created_at = Column(DateTime, server_default=func.now())

    category = relationship("Category", back_populates="products")
    cart_items = relationship("CartItem", back_populates="product")
    order_items = relationship("OrderItem", back_populates="product")


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    email = Column(String(200), unique=True, nullable=False, index=True)
    hashed_password = Column(String(200), nullable=False)
    created_at = Column(DateTime, server_default=func.now())

    cart_items = relationship("CartItem", back_populates="user")
    orders = relationship("Order", back_populates="user")


class CartItem(Base):
    __tablename__ = "cart_items"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=False)
    quantity = Column(Integer, default=1)

    user = relationship("User", back_populates="cart_items")
    product = relationship("Product", back_populates="cart_items")


class Order(Base):
    __tablename__ = "orders"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    total_amount = Column(Float, nullable=False)
    status = Column(String(50), default="pending")
    created_at = Column(DateTime, server_default=func.now())

    user = relationship("User", back_populates="orders")
    order_items = relationship("OrderItem", back_populates="order")


class OrderItem(Base):
    __tablename__ = "order_items"

    id = Column(Integer, primary_key=True, index=True)
    order_id = Column(Integer, ForeignKey("orders.id"), nullable=False)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=False)
    quantity = Column(Integer, nullable=False)
    unit_price = Column(Float, nullable=False)

    order = relationship("Order", back_populates="order_items")
    product = relationship("Product", back_populates="order_items")


class Event(Base):
    __tablename__ = "events"

    id = Column(Integer, primary_key=True, index=True)
    event_type = Column(
        SAEnum(EventType, name="eventtype", create_constraint=True),
        nullable=False,
        index=True,
    )
    user_id    = Column(Integer, ForeignKey("users.id"),    nullable=True,  index=True)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=True,  index=True)
    order_id   = Column(Integer, ForeignKey("orders.id"),   nullable=True,  index=True)
    # Free-form JSON payload stored as text (e.g. search query, old/new status)
    metadata_json = Column(String(2000), nullable=True)
    created_at = Column(DateTime, server_default=func.now(), index=True)

    user    = relationship("User",    foreign_keys=[user_id])
    product = relationship("Product", foreign_keys=[product_id])
    order   = relationship("Order",   foreign_keys=[order_id])
