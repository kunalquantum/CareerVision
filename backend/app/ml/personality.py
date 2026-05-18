"""
Big Five (OCEAN) personality scoring stub.
Replace with trained classifier in V2.
"""
from typing import Any
import numpy as np


DIMENSIONS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]

MBTI_MAP = {
    (True, True, True, True): "ENFJ",
    (True, True, True, False): "ENTJ",
    (True, True, False, True): "INFJ",
    (True, True, False, False): "INTJ",
    (True, False, True, True): "ENFP",
    (True, False, True, False): "ENTP",
    (True, False, False, True): "INFP",
    (True, False, False, False): "INTP",
    (False, True, True, True): "ESFJ",
    (False, True, True, False): "ESTJ",
    (False, True, False, True): "ISFJ",
    (False, True, False, False): "ISTJ",
    (False, False, True, True): "ESFP",
    (False, False, True, False): "ESTP",
    (False, False, False, True): "ISFP",
    (False, False, False, False): "ISTP",
}


def score_personality(responses: list[dict[str, Any]]) -> dict:
    if not responses:
        scores = {d: round(np.random.uniform(0.4, 0.9), 2) for d in DIMENSIONS}
    else:
        scores = _compute_scores(responses)

    high_open = scores["Openness"] > 0.5
    high_cons = scores["Conscientiousness"] > 0.5
    high_extra = scores["Extraversion"] > 0.5
    high_agree = scores["Agreeableness"] > 0.5

    mbti = MBTI_MAP.get((high_open, high_cons, high_extra, high_agree), "INFP")

    return {
        "type": mbti,
        "dimensions": {k: round(v, 2) for k, v in scores.items()},
    }


def _compute_scores(responses: list[dict]) -> dict[str, float]:
    dim_totals: dict[str, list[float]] = {d: [] for d in DIMENSIONS}
    for r in responses:
        dim = r.get("dimension")
        val = r.get("value", 3)
        if dim in dim_totals:
            dim_totals[dim].append((val - 1) / 4.0)
    return {
        d: round(float(np.mean(vals)) if vals else 0.5, 2)
        for d, vals in dim_totals.items()
    }
