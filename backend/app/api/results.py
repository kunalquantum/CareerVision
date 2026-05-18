from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Any

from app.db.database import get_db
from app.models.assessment import CareerResult
from app.models.user import User
from app.api.users import get_current_user

router = APIRouter(prefix="/api/results", tags=["results"])


class ResultResponse(BaseModel):
    id: int
    personality_type: str | None
    leadership_score: float | None
    aptitude_score: float | None
    eq_score: float | None
    social_score: float | None
    primary_interests: list[str] | None
    career_predictions: list[dict[str, Any]] | None
    trait_radar: dict[str, Any] | None

    class Config:
        from_attributes = True


@router.get("/latest", response_model=ResultResponse)
def get_latest_result(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    result = (
        db.query(CareerResult)
        .filter(CareerResult.user_id == current_user.id)
        .order_by(CareerResult.created_at.desc())
        .first()
    )
    if not result:
        raise HTTPException(status_code=404, detail="No results found. Complete the assessment first.")
    return result


@router.get("/all", response_model=list[ResultResponse])
def get_all_results(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return (
        db.query(CareerResult)
        .filter(CareerResult.user_id == current_user.id)
        .order_by(CareerResult.created_at.desc())
        .all()
    )
