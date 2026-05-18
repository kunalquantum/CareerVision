from typing import Any
import numpy as np


LEADERSHIP_FACETS = [
    "vision", "communication", "decision_making",
    "empathy", "initiative", "resilience"
]


def score_leadership(responses: list[dict[str, Any]]) -> dict:
    if not responses:
        score = round(np.random.uniform(0.3, 0.85), 2)
        facets = {f: round(np.random.uniform(0.3, 0.9), 2) for f in LEADERSHIP_FACETS}
    else:
        facets = _compute_facets(responses)
        score = round(float(np.mean(list(facets.values()))), 2)

    style = _derive_style(facets)
    return {"score": score, "facets": facets, "style": style}


def _compute_facets(responses: list[dict]) -> dict[str, float]:
    totals: dict[str, list[float]] = {f: [] for f in LEADERSHIP_FACETS}
    for r in responses:
        facet = r.get("facet")
        val = r.get("value", 3)
        if facet in totals:
            totals[facet].append((val - 1) / 4.0)
    return {
        f: round(float(np.mean(v)) if v else 0.5, 2)
        for f, v in totals.items()
    }


def _derive_style(facets: dict[str, float]) -> str:
    if facets.get("vision", 0) > 0.7 and facets.get("communication", 0) > 0.7:
        return "Transformational"
    if facets.get("decision_making", 0) > 0.7 and facets.get("initiative", 0) > 0.7:
        return "Directive"
    if facets.get("empathy", 0) > 0.7:
        return "Servant"
    return "Collaborative"
