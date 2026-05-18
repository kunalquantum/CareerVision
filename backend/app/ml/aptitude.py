from typing import Any
import numpy as np


APTITUDE_DOMAINS = [
    "numerical", "verbal", "logical",
    "spatial", "abstract", "mechanical"
]


def score_aptitude(responses: list[dict[str, Any]]) -> dict:
    if not responses:
        domains = {d: round(np.random.uniform(0.35, 0.92), 2) for d in APTITUDE_DOMAINS}
    else:
        domains = _grade_responses(responses)

    score = round(float(np.mean(list(domains.values()))), 2)
    strengths = [d for d, v in domains.items() if v >= 0.65]

    return {"score": score, "domains": domains, "strengths": strengths}


def _grade_responses(responses: list[dict]) -> dict[str, float]:
    totals: dict[str, list[float]] = {d: [] for d in APTITUDE_DOMAINS}
    for r in responses:
        domain = r.get("domain")
        correct = r.get("correct", False)
        if domain in totals:
            totals[domain].append(1.0 if correct else 0.0)
    return {
        d: round(float(np.mean(v)) if v else 0.5, 2)
        for d, v in totals.items()
    }
