"""
behavior_signals.py
───────────────────
Converts raw system events into numeric interaction signals per (user, product),
then saves the aggregated scores to:
  - Console (pretty-printed matrix)
  - CSV  →  output/user_item_scores.csv
  - SQL Server table  →  user_item_scores

Signal weights
──────────────
  view             = 1   (product_viewed)
  click/search     = 2   (product_searched — attributed via ORDER context *)
  wishlist/review  = 3   (product_reviewed)
  add_to_cart      = 5   (product_added_to_cart)
  remove_from_cart = -2  (product_removed_from_cart — negative signal)
  purchase         = 10  (order_placed  → resolved through order_items)
  order_cancelled  = -5  (order_cancelled → resolved through order_items)

* product_searched has no product_id; it contributes 0 to item scores but is
  recorded in the summary for visibility.

Usage:  python behavior_signals.py
"""

import os
import csv
import json
import urllib.parse
from collections import defaultdict
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, Float, DateTime, UniqueConstraint
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.sql import func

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

from app.models import (
    Base, Event, EventType, OrderItem, Order, User, Product
)


# ── Output table model ────────────────────────────────────────────────────────
ScoreBase = declarative_base()

class UserItemScore(ScoreBase):
    __tablename__ = "user_item_scores"
    __table_args__ = (
        UniqueConstraint("user_id", "product_id", name="uq_user_product"),
    )

    id         = Column(Integer, primary_key=True)
    user_id    = Column(Integer, nullable=False, index=True)
    product_id = Column(Integer, nullable=False, index=True)
    score      = Column(Float,   nullable=False)
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


# ── Signal weights ─────────────────────────────────────────────────────────────
SIGNAL = {
    EventType.PRODUCT_VIEWED:            1,
    EventType.PRODUCT_REVIEWED:          3,   # post-purchase engagement ≈ wishlist
    EventType.PRODUCT_ADDED_TO_CART:     5,
    EventType.PRODUCT_REMOVED_FROM_CART: -2,  # negative signal
}

PURCHASE_WEIGHT      =  10   # resolved via order_items when order_placed
CANCELLATION_WEIGHT  =  -5   # resolved via order_items when order_cancelled


# ── Core processing ───────────────────────────────────────────────────────────
def compute_scores(db) -> dict[tuple[int, int], float]:
    """
    Returns  {(user_id, product_id): total_score}
    """
    scores: dict[tuple, float] = defaultdict(float)
    summary = defaultdict(int)   # event_type → count of scored rows

    events = db.query(Event).order_by(Event.created_at).all()

    for ev in events:
        etype = ev.event_type

        # ── Direct product events ────────────────────────────────────────
        if etype in SIGNAL and ev.user_id and ev.product_id:
            weight = SIGNAL[etype]
            scores[(ev.user_id, ev.product_id)] += weight
            summary[etype.value] += 1

        # ── Purchase  →  fan out to order_items ──────────────────────────
        elif etype == EventType.ORDER_PLACED and ev.user_id and ev.order_id:
            items = (
                db.query(OrderItem)
                .filter(OrderItem.order_id == ev.order_id)
                .all()
            )
            for item in items:
                scores[(ev.user_id, item.product_id)] += PURCHASE_WEIGHT * item.quantity
                summary["order_placed"] += 1

        # ── Cancellation  →  negate purchased items ───────────────────────
        elif etype == EventType.ORDER_CANCELLED and ev.user_id and ev.order_id:
            items = (
                db.query(OrderItem)
                .filter(OrderItem.order_id == ev.order_id)
                .all()
            )
            for item in items:
                scores[(ev.user_id, item.product_id)] += CANCELLATION_WEIGHT * item.quantity
                summary["order_cancelled"] += 1

        # ── Searched (no product_id — counted but not scored per item) ───
        elif etype == EventType.PRODUCT_SEARCHED:
            summary["product_searched (no product_id — skipped)"] += 1

    return scores, summary


def fetch_labels(db) -> tuple[dict, dict]:
    users    = {u.id: u.name    for u in db.query(User).all()}
    products = {p.id: p.name    for p in db.query(Product).all()}
    return users, products


def persist_scores(db, scores: dict):
    """Upsert scores into user_item_scores table."""
    ScoreBase.metadata.create_all(bind=engine)

    # Clear previous run
    db.query(UserItemScore).delete()
    db.commit()

    rows = [
        UserItemScore(user_id=uid, product_id=pid, score=score)
        for (uid, pid), score in scores.items()
        if score != 0
    ]
    db.bulk_save_objects(rows)
    db.commit()
    return len(rows)


def export_csv(scores: dict, users: dict, products: dict) -> Path:
    Path("output").mkdir(exist_ok=True)
    out = Path("output/user_item_scores.csv")

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "user_name", "product_id", "product_name", "score"])
        for (uid, pid), score in sorted(scores.items()):
            writer.writerow([
                uid,
                users.get(uid, f"User#{uid}"),
                pid,
                products.get(pid, f"Product#{pid}"),
                round(score, 2),
            ])
    return out


def print_matrix(scores: dict, users: dict, products: dict):
    """Print a compact user × product matrix."""
    # Collect unique users/products that appear in scores
    uids = sorted({uid for uid, _ in scores})
    pids = sorted({pid for _, pid in scores})

    # Shorten product name for display
    def short(name, n=20):
        return name[:n] + "…" if len(name) > n else name

    prod_labels = {pid: short(products.get(pid, f"P{pid}")) for pid in pids}
    COL_W = 22

    # Header
    row_label_w = 18
    header = f"{'User':<{row_label_w}}" + "".join(f"{prod_labels[p]:>{COL_W}}" for p in pids)
    print("\n" + "─" * len(header))
    print("  USER × PRODUCT INTERACTION SCORE MATRIX")
    print("─" * len(header))
    print(header)
    print("─" * len(header))

    for uid in uids:
        name = users.get(uid, f"User#{uid}").split()[0]  # first name only
        row = f"{name:<{row_label_w}}"
        for pid in pids:
            val = scores.get((uid, pid), 0)
            cell = f"{val:>6.0f}" if val != 0 else f"{'·':>6}"
            row += f"{cell:>{COL_W}}"
        print(row)

    print("─" * len(header))


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    db = Session()
    try:
        print("\n[1/4] Computing behavior signals …")
        scores, summary = compute_scores(db)

        print("\nEvent contribution summary:")
        for k, v in summary.items():
            weight = SIGNAL.get(EventType(k), "–") if k in [e.value for e in SIGNAL] else "–"
            print(f"  {k:<45} → {v:>3} scored rows   (weight: {weight})")

        users, products = fetch_labels(db)

        print(f"\n[2/4] Persisting {len(scores)} (user, product) scores to DB …")
        saved = persist_scores(db, scores)
        print(f"       ✓ {saved} rows written to [user_item_scores]")

        print("\n[3/4] Exporting CSV …")
        csv_path = export_csv(scores, users, products)
        print(f"       ✓ Saved to {csv_path.resolve()}")

        print("\n[4/4] Interaction matrix:")
        print_matrix(scores, users, products)

        # ── Top-5 items per user (quick sanity check) ─────────────────────
        print("\nTop-3 products per user (by score):")
        for uid in sorted({u for u, _ in scores}):
            user_scores = {pid: s for (u, pid), s in scores.items() if u == uid}
            top = sorted(user_scores.items(), key=lambda x: -x[1])[:3]
            print(f"  {users.get(uid, uid):<20}", end="")
            for pid, s in top:
                print(f"  {products.get(pid,'?')[:28]!s:<30} (score={s:.0f})", end="")
            print()

    finally:
        db.close()


if __name__ == "__main__":
    main()
