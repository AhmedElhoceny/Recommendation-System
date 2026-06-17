from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from app import crud, schemas
from app.database import get_db

router = APIRouter(prefix="/cart", tags=["Cart"])


@router.get("/{user_id}", response_model=List[schemas.CartItem])
def get_cart(user_id: int, db: Session = Depends(get_db)):
    return crud.get_cart(db, user_id)


@router.post("/", response_model=schemas.CartItem, status_code=201)
def add_to_cart(item: schemas.CartItemCreate, db: Session = Depends(get_db)):
    return crud.add_to_cart(db, item)


@router.put("/{item_id}", response_model=schemas.CartItem)
def update_cart_item(item_id: int, update: schemas.CartItemUpdate, db: Session = Depends(get_db)):
    item = crud.update_cart_item(db, item_id, update.quantity)
    if not item:
        raise HTTPException(status_code=404, detail="Cart item not found")
    return item


@router.delete("/{item_id}", response_model=schemas.CartItem)
def remove_from_cart(item_id: int, db: Session = Depends(get_db)):
    item = crud.remove_from_cart(db, item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Cart item not found")
    return item
