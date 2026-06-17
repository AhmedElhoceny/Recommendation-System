from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import List, Optional
from app import crud, schemas
from app.models import EventType
from app.database import get_db

router = APIRouter(prefix="/events", tags=["Events"])


@router.get("/", response_model=List[schemas.EventOut])
def list_events(
    event_type: Optional[EventType] = Query(None, description="Filter by event type"),
    user_id:    Optional[int]       = Query(None, description="Filter by user"),
    product_id: Optional[int]       = Query(None, description="Filter by product"),
    order_id:   Optional[int]       = Query(None, description="Filter by order"),
    skip:  int = Query(0,   ge=0),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    return crud.get_events(
        db,
        event_type=event_type,
        user_id=user_id,
        product_id=product_id,
        order_id=order_id,
        skip=skip,
        limit=limit,
    )


@router.get("/{event_id}", response_model=schemas.EventOut)
def get_event(event_id: int, db: Session = Depends(get_db)):
    event = crud.get_event(db, event_id)
    if not event:
        raise HTTPException(status_code=404, detail="Event not found")
    return event


@router.post("/", response_model=schemas.EventOut, status_code=201)
def create_event(event: schemas.EventCreate, db: Session = Depends(get_db)):
    return crud.create_event(db, event)
