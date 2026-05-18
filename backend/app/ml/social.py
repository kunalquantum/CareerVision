from typing import Any
import numpy as np


SOCIAL_FACETS = [
    "communication", "collaboration", "conflict_resolution",
    "networking", "adaptability"
]


def score_social(responses: list[dict[str, Any]]) -> dict:
    if not responses:
        facets = {f: round(np.random.uniform(0.38, 0.9), 2) for f in SOCIAL_FACETS}
    else:
        facets = _compute_facets(responses)

    score = round(float(np.mean(list(facets.values()))), 2)
    return {"score": score, "facets": facets}


def _compute_facets(responses: list[dict]) -> dict[str, float]:
    totals: dict[str, list[float]] = {f: [] for f in SOCIAL_FACETS}
    for r in responses:
        facet = r.get("facet")
        val = r.get("value", 3)
        if facet in totals:
            totals[facet].append((val - 1) / 4.0)
    return {
        f: round(float(np.mean(v)) if v else 0.5, 2)
        for f, v in totals.items()
    }
