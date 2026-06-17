from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from app import crud, schemas
from app.database import get_db

router = APIRouter(prefix="/orders", tags=["Orders"])


@router.post("/{user_id}/checkout", response_model=schemas.OrderOut, status_code=201)
def checkout(user_id: int, db: Session = Depends(get_db)):
    order = crud.checkout(db, user_id)
    if not order:
        raise HTTPException(status_code=400, detail="Cart is empty")
    return order


@router.get("/user/{user_id}", response_model=List[schemas.OrderOut])
def get_user_orders(user_id: int, db: Session = Depends(get_db)):
    return crud.get_orders(db, user_id)


@router.get("/{order_id}", response_model=schemas.OrderOut)
def get_order(order_id: int, db: Session = Depends(get_db)):
    order = crud.get_order(db, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    return order


@router.put("/{order_id}/status", response_model=schemas.OrderOut)
def update_order_status(order_id: int, update: schemas.OrderStatusUpdate, db: Session = Depends(get_db)):
    order = crud.update_order_status(db, order_id, update.status)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    return order
