"""
Generates synthetic training data for the career fit model.

Each sample is a feature vector representing a student's trait profile:
  [openness, conscientiousness, extraversion, agreeableness, neuroticism,
   leadership, aptitude, eq, social, R, I, A, S, E, C]

Each label vector is a float [0,1] suitability score per career.

The ideal profiles and covariance are domain-informed: e.g., a software
engineer profile has high aptitude + investigative + realistic interests,
while a social worker has high EQ + social + agreeableness.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field

FEATURE_NAMES = [
    "openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism",
    "leadership", "aptitude", "eq", "social",
    "R", "I", "A", "S", "E", "C",
]

# Each career: (name, ideal_profile dict, spread, weight in dataset)
CAREER_PROFILES = [
    ("Software Engineer",     {"openness":0.75,"conscientiousness":0.7,"extraversion":0.4,"agreeableness":0.5,"neuroticism":0.3,"leadership":0.35,"aptitude":0.88,"eq":0.45,"social":0.4,"R":0.65,"I":0.85,"A":0.4,"S":0.3,"E":0.35,"C":0.5}, 0.12),
    ("Data Scientist",        {"openness":0.7,"conscientiousness":0.75,"extraversion":0.4,"agreeableness":0.5,"neuroticism":0.3,"leadership":0.3,"aptitude":0.9,"eq":0.4,"social":0.35,"R":0.5,"I":0.9,"A":0.35,"S":0.3,"E":0.3,"C":0.65}, 0.12),
    ("Doctor / Physician",    {"openness":0.6,"conscientiousness":0.85,"extraversion":0.55,"agreeableness":0.75,"neuroticism":0.35,"leadership":0.55,"aptitude":0.85,"eq":0.8,"social":0.7,"R":0.5,"I":0.75,"A":0.3,"S":0.75,"E":0.5,"C":0.55}, 0.1),
    ("Psychologist",          {"openness":0.75,"conscientiousness":0.65,"extraversion":0.5,"agreeableness":0.85,"neuroticism":0.35,"leadership":0.4,"aptitude":0.7,"eq":0.9,"social":0.8,"R":0.25,"I":0.7,"A":0.5,"S":0.85,"E":0.4,"C":0.4}, 0.08),
    ("Entrepreneur",          {"openness":0.85,"conscientiousness":0.6,"extraversion":0.8,"agreeableness":0.5,"neuroticism":0.4,"leadership":0.9,"aptitude":0.65,"eq":0.7,"social":0.75,"R":0.4,"I":0.55,"A":0.65,"S":0.5,"E":0.9,"C":0.45}, 0.08),
    ("Marketing Manager",     {"openness":0.7,"conscientiousness":0.65,"extraversion":0.8,"agreeableness":0.65,"neuroticism":0.35,"leadership":0.72,"aptitude":0.55,"eq":0.65,"social":0.85,"R":0.3,"I":0.45,"A":0.65,"S":0.6,"E":0.85,"C":0.45}, 0.07),
    ("Civil Engineer",        {"openness":0.5,"conscientiousness":0.8,"extraversion":0.45,"agreeableness":0.55,"neuroticism":0.3,"leadership":0.6,"aptitude":0.85,"eq":0.45,"social":0.55,"R":0.85,"I":0.7,"A":0.35,"S":0.4,"E":0.5,"C":0.6}, 0.07),
    ("Teacher / Educator",    {"openness":0.7,"conscientiousness":0.7,"extraversion":0.7,"agreeableness":0.8,"neuroticism":0.3,"leadership":0.65,"aptitude":0.6,"eq":0.8,"social":0.9,"R":0.3,"I":0.5,"A":0.55,"S":0.9,"E":0.5,"C":0.45}, 0.07),
    ("Graphic Designer",      {"openness":0.9,"conscientiousness":0.55,"extraversion":0.5,"agreeableness":0.6,"neuroticism":0.4,"leadership":0.3,"aptitude":0.5,"eq":0.55,"social":0.5,"R":0.5,"I":0.45,"A":0.9,"S":0.5,"E":0.6,"C":0.4}, 0.06),
    ("Lawyer",                {"openness":0.65,"conscientiousness":0.8,"extraversion":0.7,"agreeableness":0.5,"neuroticism":0.35,"leadership":0.72,"aptitude":0.8,"eq":0.65,"social":0.8,"R":0.25,"I":0.6,"A":0.45,"S":0.6,"E":0.8,"C":0.5}, 0.07),
    ("Research Scientist",    {"openness":0.85,"conscientiousness":0.75,"extraversion":0.35,"agreeableness":0.55,"neuroticism":0.3,"leadership":0.35,"aptitude":0.9,"eq":0.4,"social":0.35,"R":0.65,"I":0.9,"A":0.45,"S":0.35,"E":0.3,"C":0.5}, 0.08),
    ("Financial Analyst",     {"openness":0.5,"conscientiousness":0.85,"extraversion":0.5,"agreeableness":0.5,"neuroticism":0.3,"leadership":0.5,"aptitude":0.85,"eq":0.45,"social":0.55,"R":0.4,"I":0.65,"A":0.3,"S":0.35,"E":0.65,"C":0.85}, 0.06),
    ("UX Designer",           {"openness":0.85,"conscientiousness":0.6,"extraversion":0.55,"agreeableness":0.7,"neuroticism":0.35,"leadership":0.4,"aptitude":0.6,"eq":0.75,"social":0.65,"R":0.45,"I":0.65,"A":0.85,"S":0.6,"E":0.55,"C":0.5}, 0.07),
    ("Social Worker",         {"openness":0.65,"conscientiousness":0.65,"extraversion":0.65,"agreeableness":0.9,"neuroticism":0.35,"leadership":0.55,"aptitude":0.5,"eq":0.9,"social":0.95,"R":0.25,"I":0.4,"A":0.45,"S":0.95,"E":0.5,"C":0.35}, 0.06),
    ("Architect",             {"openness":0.85,"conscientiousness":0.75,"extraversion":0.5,"agreeableness":0.55,"neuroticism":0.3,"leadership":0.5,"aptitude":0.8,"eq":0.5,"social":0.6,"R":0.7,"I":0.65,"A":0.85,"S":0.4,"E":0.55,"C":0.55}, 0.06),
]

CAREER_NAMES = [c[0] for c in CAREER_PROFILES]
N_CAREERS = len(CAREER_NAMES)
N_FEATURES = len(FEATURE_NAMES)


def _profile_to_vector(profile: dict) -> np.ndarray:
    return np.array([profile[f] for f in FEATURE_NAMES])


def _suitability(student: np.ndarray, ideal: np.ndarray) -> float:
    """Gaussian similarity score — closer to ideal = higher suitability."""
    diff = student - ideal
    return float(np.exp(-np.dot(diff, diff) / (2 * 0.25 ** 2)))


def generate(n_samples: int = 5000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []

    weights = np.array([p[2] for p in CAREER_PROFILES])
    weights /= weights.sum()
    counts = (weights * n_samples).astype(int)
    counts[-1] += n_samples - counts.sum()  # fix rounding

    ideals = [_profile_to_vector(p[1]) for p in CAREER_PROFILES]

    for i, (name, profile, spread) in enumerate(CAREER_PROFILES):
        ideal = ideals[i]
        noise = rng.normal(0, spread, size=(counts[i], N_FEATURES))
        samples = np.clip(ideal + noise, 0.05, 0.98)
        X_list.append(samples)

        labels = np.zeros((counts[i], N_CAREERS))
        for j, ideal_j in enumerate(ideals):
            for k in range(counts[i]):
                labels[k, j] = _suitability(samples[k], ideal_j)
        # Normalize so max label = 0.95
        row_max = labels.max(axis=1, keepdims=True)
        row_max[row_max == 0] = 1
        labels = labels / row_max * 0.95
        y_list.append(labels)

    X = np.vstack(X_list)
    y = np.vstack(y_list)

    idx = rng.permutation(len(X))
    return X[idx], y[idx]
