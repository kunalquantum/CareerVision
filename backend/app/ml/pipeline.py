"""
ML Pipeline orchestrator.
Each stage returns a normalized score (0-1) + metadata.
V1 uses rule-based stubs; swap with trained sklearn models later.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np

from .personality import score_personality
from .leadership import score_leadership
from .aptitude import score_aptitude
from .eq import score_eq
from .social import score_social
from .interests import score_interests
from .career_mapper import map_to_careers


@dataclass
class PipelineInput:
    personality_responses: list[dict[str, Any]]
    leadership_responses: list[dict[str, Any]]
    aptitude_responses: list[dict[str, Any]]
    eq_responses: list[dict[str, Any]]
    social_responses: list[dict[str, Any]]
    interests_responses: list[dict[str, Any]]


@dataclass
class PipelineResult:
    personality_type: str
    personality_dimensions: dict[str, float]
    leadership_score: float
    aptitude_score: float
    eq_score: float
    social_score: float
    primary_interests: list[str]
    career_predictions: list[dict]  # [{career, probability, cluster, description}]
    trait_radar: dict[str, float]


def run_pipeline(data: PipelineInput) -> PipelineResult:
    personality = score_personality(data.personality_responses)
    leadership = score_leadership(data.leadership_responses)
    aptitude = score_aptitude(data.aptitude_responses)
    eq = score_eq(data.eq_responses)
    social = score_social(data.social_responses)
    interests = score_interests(data.interests_responses)

    trait_radar = {
        "Personality": round(np.mean(list(personality["dimensions"].values())), 2),
        "Leadership": leadership["score"],
        "Aptitude": aptitude["score"],
        "EQ": eq["score"],
        "Social": social["score"],
        "Interests": interests["diversity_score"],
    }

    career_predictions = map_to_careers(
        personality=personality,
        leadership=leadership,
        aptitude=aptitude,
        eq=eq,
        social=social,
        interests=interests,
    )

    return PipelineResult(
        personality_type=personality["type"],
        personality_dimensions=personality["dimensions"],
        leadership_score=leadership["score"],
        aptitude_score=aptitude["score"],
        eq_score=eq["score"],
        social_score=social["score"],
        primary_interests=interests["top_interests"],
        career_predictions=career_predictions,
        trait_radar=trait_radar,
    )
