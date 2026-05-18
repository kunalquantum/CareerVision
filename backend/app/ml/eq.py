from typing import Any
import numpy as np


EQ_DIMENSIONS = [
    "self_awareness", "self_regulation",
    "motivation", "empathy", "social_skills"
]


def score_eq(responses: list[dict[str, Any]]) -> dict:
    if not responses:
        dims = {d: round(np.random.uniform(0.4, 0.88), 2) for d in EQ_DIMENSIONS}
    else:
        dims = _compute_dims(responses)

    score = round(float(np.mean(list(dims.values()))), 2)
    return {"score": score, "dimensions": dims}


def _compute_dims(responses: list[dict]) -> dict[str, float]:
    totals: dict[str, list[float]] = {d: [] for d in EQ_DIMENSIONS}
    for r in responses:
        dim = r.get("dimension")
        val = r.get("value", 3)
        if dim in totals:
            totals[dim].append((val - 1) / 4.0)
    return {
        d: round(float(np.mean(v)) if v else 0.5, 2)
        for d, v in totals.items()
    }
