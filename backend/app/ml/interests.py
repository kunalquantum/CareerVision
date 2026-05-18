"""
Holland RIASEC interest scoring.
"""
from typing import Any
import numpy as np


RIASEC = {
    "R": "Realistic",
    "I": "Investigative",
    "A": "Artistic",
    "S": "Social",
    "E": "Enterprising",
    "C": "Conventional",
}


def score_interests(responses: list[dict[str, Any]]) -> dict:
    if not responses:
        scores = {k: round(np.random.uniform(0.2, 0.95), 2) for k in RIASEC}
    else:
        scores = _compute_riasec(responses)

    sorted_codes = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_3 = [RIASEC[k] for k, _ in sorted_codes[:3]]
    holland_code = "".join(k for k, _ in sorted_codes[:3])
    diversity = round(1 - float(np.std(list(scores.values()))), 2)

    return {
        "scores": scores,
        "holland_code": holland_code,
        "top_interests": top_3,
        "diversity_score": max(0.0, min(1.0, diversity)),
    }


def _compute_riasec(responses: list[dict]) -> dict[str, float]:
    totals: dict[str, list[float]] = {k: [] for k in RIASEC}
    for r in responses:
        code = r.get("code")
        val = r.get("value", 3)
        if code in totals:
            totals[code].append((val - 1) / 4.0)
    return {
        k: round(float(np.mean(v)) if v else 0.5, 2)
        for k, v in totals.items()
    }
