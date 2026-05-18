from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Any
from datetime import datetime

from app.db.database import get_db
from app.models.assessment import AssessmentSession, CareerResult
from app.models.user import User
from app.api.users import get_current_user
from app.ml.pipeline import run_pipeline, PipelineInput

router = APIRouter(prefix="/api/assessment", tags=["assessment"])

STAGES = ["personality", "leadership", "aptitude", "eq", "social", "interests"]


class StageSubmit(BaseModel):
    stage: str
    responses: list[dict[str, Any]]


class SessionResponse(BaseModel):
    id: int
    status: str
    current_stage: str
    completed_stages: list[str]

    class Config:
        from_attributes = True


@router.post("/start", response_model=SessionResponse, status_code=201)
def start_session(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    active = (
        db.query(AssessmentSession)
        .filter(AssessmentSession.user_id == current_user.id, AssessmentSession.status == "in_progress")
        .first()
    )
    if active:
        return _to_response(active)

    session = AssessmentSession(user_id=current_user.id)
    db.add(session)
    db.commit()
    db.refresh(session)
    return _to_response(session)


@router.post("/submit-stage")
def submit_stage(
    body: StageSubmit,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if body.stage not in STAGES:
        raise HTTPException(status_code=400, detail=f"Invalid stage: {body.stage}")

    session = (
        db.query(AssessmentSession)
        .filter(AssessmentSession.user_id == current_user.id, AssessmentSession.status == "in_progress")
        .first()
    )
    if not session:
        raise HTTPException(status_code=404, detail="No active session. Start one first.")

    setattr(session, f"{body.stage}_responses", body.responses)

    current_idx = STAGES.index(body.stage)
    if current_idx < len(STAGES) - 1:
        session.current_stage = STAGES[current_idx + 1]
    else:
        session.status = "completed"
        session.completed_at = datetime.utcnow()
        _run_and_save_results(session, current_user.id, db)

    db.commit()
    db.refresh(session)
    return _to_response(session)


@router.get("/session", response_model=SessionResponse)
def get_session(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    session = (
        db.query(AssessmentSession)
        .filter(AssessmentSession.user_id == current_user.id)
        .order_by(AssessmentSession.created_at.desc())
        .first()
    )
    if not session:
        raise HTTPException(status_code=404, detail="No session found")
    return _to_response(session)


def _to_response(session: AssessmentSession) -> SessionResponse:
    completed = [
        s for s in STAGES
        if getattr(session, f"{s}_responses") is not None
    ]
    return SessionResponse(
        id=session.id,
        status=session.status,
        current_stage=session.current_stage,
        completed_stages=completed,
    )


def _run_and_save_results(session: AssessmentSession, user_id: int, db: Session):
    pipeline_input = PipelineInput(
        personality_responses=session.personality_responses or [],
        leadership_responses=session.leadership_responses or [],
        aptitude_responses=session.aptitude_responses or [],
        eq_responses=session.eq_responses or [],
        social_responses=session.social_responses or [],
        interests_responses=session.interests_responses or [],
    )
    result = run_pipeline(pipeline_input)

    career_result = CareerResult(
        session_id=session.id,
        user_id=user_id,
        personality_type=result.personality_type,
        leadership_score=result.leadership_score,
        aptitude_score=result.aptitude_score,
        eq_score=result.eq_score,
        social_score=result.social_score,
        primary_interests=result.primary_interests,
        career_predictions=result.career_predictions,
        trait_radar=result.trait_radar,
    )
    db.add(career_result)
