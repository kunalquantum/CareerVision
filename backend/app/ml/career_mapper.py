"""
Career mapper — uses trained GradientBoosting model when available,
falls back to weighted scoring if models haven't been trained yet.
"""
from __future__ import annotations
import numpy as np
from typing import Any

# Metadata shared with synthetic_data.py (kept in sync manually)
CAREER_META = {
    "Software Engineer":   {"cluster": "Technology",           "icon": "💻", "description": "Design and build software systems and applications."},
    "Data Scientist":      {"cluster": "Technology",           "icon": "📊", "description": "Extract insights from data using statistical and ML methods."},
    "Doctor / Physician":  {"cluster": "Healthcare",           "icon": "🩺", "description": "Diagnose and treat illness, improving patient wellbeing."},
    "Psychologist":        {"cluster": "Healthcare",           "icon": "🧠", "description": "Study human behavior and help people with mental health."},
    "Entrepreneur":        {"cluster": "Business",             "icon": "🚀", "description": "Create and grow new business ventures."},
    "Marketing Manager":   {"cluster": "Business",             "icon": "📣", "description": "Develop strategies to promote products and services."},
    "Civil Engineer":      {"cluster": "Engineering",          "icon": "🏗️", "description": "Design and oversee construction of infrastructure."},
    "Teacher / Educator":  {"cluster": "Education",            "icon": "📚", "description": "Inspire and educate the next generation."},
    "Graphic Designer":    {"cluster": "Creative Arts",        "icon": "🎨", "description": "Create visual content to communicate ideas."},
    "Lawyer":              {"cluster": "Law",                  "icon": "⚖️", "description": "Represent clients and navigate the legal system."},
    "Research Scientist":  {"cluster": "Science",              "icon": "🔬", "description": "Conduct experiments to advance scientific knowledge."},
    "Financial Analyst":   {"cluster": "Finance",              "icon": "📈", "description": "Analyze financial data to guide investment decisions."},
    "UX Designer":         {"cluster": "Technology",           "icon": "🖌️", "description": "Design intuitive digital products centered on user needs."},
    "Social Worker":       {"cluster": "Social Services",      "icon": "🤝", "description": "Support individuals and families facing hardship."},
    "Architect":           {"cluster": "Design & Construction","icon": "🏛️", "description": "Design functional and beautiful buildings and spaces."},
}

_model_cache: dict = {}


def _load_ml_model() -> bool:
    """Try to load trained models. Returns True if successful."""
    if _model_cache:
        return True
    try:
        from .train import is_trained, load_models
        if not is_trained():
            return False
        scaler, model, meta = load_models()
        _model_cache["scaler"] = scaler
        _model_cache["model"] = model
        _model_cache["career_names"] = meta["career_names"]
        return True
    except Exception:
        return False


def _build_feature_vector(
    personality: dict, leadership: dict, aptitude: dict,
    eq: dict, social: dict, interests: dict,
) -> np.ndarray:
    dims = personality["dimensions"]
    riasec = interests["scores"]
    return np.array([
        dims.get("Openness", 0.5),
        dims.get("Conscientiousness", 0.5),
        dims.get("Extraversion", 0.5),
        dims.get("Agreeableness", 0.5),
        dims.get("Neuroticism", 0.5),
        leadership["score"],
        aptitude["score"],
        eq["score"],
        social["score"],
        riasec.get("R", 0.5),
        riasec.get("I", 0.5),
        riasec.get("A", 0.5),
        riasec.get("S", 0.5),
        riasec.get("E", 0.5),
        riasec.get("C", 0.5),
    ], dtype=float)


def _ml_predict(feature_vec: np.ndarray) -> list[dict[str, Any]]:
    scaler = _model_cache["scaler"]
    model = _model_cache["model"]
    career_names = _model_cache["career_names"]

    X = scaler.transform(feature_vec.reshape(1, -1))
    raw = model.predict(X)[0]
    raw = np.clip(raw, 0.05, 0.98)

    # Normalize so top = 0.95
    top = raw.max()
    if top > 0:
        raw = raw / top * 0.95

    results = []
    for i, name in enumerate(career_names):
        meta = CAREER_META.get(name, {"cluster": "Other", "icon": "📌", "description": ""})
        results.append({
            "career": name,
            "cluster": meta["cluster"],
            "icon": meta["icon"],
            "description": meta["description"],
            "probability": round(float(raw[i]), 3),
        })
    results.sort(key=lambda x: x["probability"], reverse=True)
    return results


def _weighted_fallback(
    personality: dict, leadership: dict, aptitude: dict,
    eq: dict, social: dict, interests: dict,
) -> list[dict[str, Any]]:
    """Rule-based scoring used when ML models aren't trained yet."""
    openness = personality["dimensions"].get("Openness", 0.5)
    lead = leadership["score"]
    apt = aptitude["score"]
    eq_s = eq["score"]
    soc = social["score"]
    riasec = interests["scores"]

    WEIGHTS = {
        "Software Engineer":  {"openness":0.8,"leadership":0.3,"aptitude":0.9,"eq":0.4,"social":0.4,"interests":["I","R"]},
        "Data Scientist":     {"openness":0.7,"leadership":0.3,"aptitude":0.95,"eq":0.3,"social":0.3,"interests":["I","C"]},
        "Doctor / Physician": {"openness":0.6,"leadership":0.5,"aptitude":0.85,"eq":0.8,"social":0.7,"interests":["I","S"]},
        "Psychologist":       {"openness":0.75,"leadership":0.4,"aptitude":0.7,"eq":0.9,"social":0.8,"interests":["S","I"]},
        "Entrepreneur":       {"openness":0.85,"leadership":0.9,"aptitude":0.65,"eq":0.7,"social":0.75,"interests":["E","A"]},
        "Marketing Manager":  {"openness":0.7,"leadership":0.7,"aptitude":0.55,"eq":0.65,"social":0.85,"interests":["E","A"]},
        "Civil Engineer":     {"openness":0.5,"leadership":0.6,"aptitude":0.85,"eq":0.45,"social":0.55,"interests":["R","I"]},
        "Teacher / Educator": {"openness":0.7,"leadership":0.65,"aptitude":0.6,"eq":0.8,"social":0.9,"interests":["S","A"]},
        "Graphic Designer":   {"openness":0.9,"leadership":0.3,"aptitude":0.5,"eq":0.55,"social":0.5,"interests":["A","E"]},
        "Lawyer":             {"openness":0.65,"leadership":0.7,"aptitude":0.8,"eq":0.65,"social":0.8,"interests":["E","S"]},
        "Research Scientist": {"openness":0.85,"leadership":0.35,"aptitude":0.9,"eq":0.4,"social":0.35,"interests":["I","R"]},
        "Financial Analyst":  {"openness":0.5,"leadership":0.5,"aptitude":0.85,"eq":0.45,"social":0.55,"interests":["C","E"]},
        "UX Designer":        {"openness":0.85,"leadership":0.4,"aptitude":0.6,"eq":0.75,"social":0.65,"interests":["A","I"]},
        "Social Worker":      {"openness":0.65,"leadership":0.55,"aptitude":0.5,"eq":0.9,"social":0.95,"interests":["S","A"]},
        "Architect":          {"openness":0.85,"leadership":0.5,"aptitude":0.8,"eq":0.5,"social":0.6,"interests":["A","R"]},
    }

    results = []
    for name, w in WEIGHTS.items():
        interest_bonus = float(np.mean([riasec.get(c, 0.5) for c in w["interests"]]))
        total_w = w["openness"] + w["leadership"] + w["aptitude"] + w["eq"] + w["social"] + 0.4
        raw = (
            openness * w["openness"] + lead * w["leadership"] + apt * w["aptitude"] +
            eq_s * w["eq"] + soc * w["social"] + interest_bonus * 0.4
        ) / total_w
        meta = CAREER_META[name]
        results.append({
            "career": name, "cluster": meta["cluster"],
            "icon": meta["icon"], "description": meta["description"],
            "probability": float(np.clip(raw, 0.1, 0.98)),
        })

    results.sort(key=lambda x: x["probability"], reverse=True)
    if results:
        scale = 0.95 / results[0]["probability"]
        for r in results:
            r["probability"] = round(min(r["probability"] * scale, 0.98), 3)
    return results


def map_to_careers(
    personality: dict, leadership: dict, aptitude: dict,
    eq: dict, social: dict, interests: dict,
) -> list[dict[str, Any]]:
    if _load_ml_model():
        vec = _build_feature_vector(personality, leadership, aptitude, eq, social, interests)
        return _ml_predict(vec)
    return _weighted_fallback(personality, leadership, aptitude, eq, social, interests)
