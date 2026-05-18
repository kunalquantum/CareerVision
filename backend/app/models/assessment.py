from sqlalchemy import Column, Integer, String, Float, DateTime, JSON, ForeignKey
from sqlalchemy.sql import func
from app.db.database import Base


class AssessmentSession(Base):
    __tablename__ = "assessment_sessions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    status = Column(String, default="in_progress")  # in_progress | completed
    current_stage = Column(String, default="personality")
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    completed_at = Column(DateTime(timezone=True), nullable=True)

    personality_responses = Column(JSON, nullable=True)
    leadership_responses = Column(JSON, nullable=True)
    aptitude_responses = Column(JSON, nullable=True)
    eq_responses = Column(JSON, nullable=True)
    social_responses = Column(JSON, nullable=True)
    interests_responses = Column(JSON, nullable=True)


class CareerResult(Base):
    __tablename__ = "career_results"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("assessment_sessions.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    personality_type = Column(String, nullable=True)
    leadership_score = Column(Float, nullable=True)
    aptitude_score = Column(Float, nullable=True)
    eq_score = Column(Float, nullable=True)
    social_score = Column(Float, nullable=True)
    primary_interests = Column(JSON, nullable=True)

    # Ranked list: [{career, probability, cluster}]
    career_predictions = Column(JSON, nullable=True)
    trait_radar = Column(JSON, nullable=True)
