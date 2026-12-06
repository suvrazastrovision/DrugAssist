"""Benchmark helpers for the full-corpus index: queries, percentiles and extrapolation."""

import hashlib
import math
from pathlib import Path

# (question wording, sections that answer it), in preference order.
TOPICS = (
    ("warnings", ("boxed_warning", "warnings_and_cautions", "warnings")),
    ("adverse reactions", ("adverse_reactions",)),
    ("dosage and administration", ("dosage_and_administration",)),
    ("contraindications", ("contraindications",)),
    ("drug interactions", ("drug_interactions",)),
)


def label_name(identity):
    """Return the first, human-facing name from a passage identity line."""
    return identity.split(" | ")[0].strip()


def fixed_queries(labels, count=100):
    """Build deterministic benchmark questions from label sets.

    labels: {set_id: {"identity": str, "sections": set[str]}}. Labels are ordered by
    SHA-256 of set_id and cycled; each query rotates to the next topic the label can answer.
    """
    order = sorted(labels, key=lambda s: hashlib.sha256(s.encode()).digest())
    usable = [s for s in order if any(set(sections) & labels[s]["sections"] for _, sections in TOPICS)]
    if not usable:
        return []
    queries = []
    for number in range(count):
        set_id = usable[number % len(usable)]
        label = labels[set_id]
        options = [(topic, sections) for topic, sections in TOPICS if set(sections) & label["sections"]]
        topic, sections = options[(number // len(usable)) % len(options)]
        queries.append({
            "question": f"What {topic} are listed for {label_name(label['identity'])}?",
            "set_id": set_id, "sections": sorted(set(sections) & label["sections"]),
        })
    return queries


def percentile(values, q):
    """Return the q-th percentile (0..100) by linear interpolation."""
    if not values:
        raise ValueError("No values")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def linear_fit(points):
    """Fit y = intercept + slope * x through two or more (x, y) points by least squares."""
    if len(points) < 2:
        raise ValueError("Need at least two points")
    n = len(points)
    mean_x = sum(x for x, _ in points) / n
    mean_y = sum(y for _, y in points) / n
    spread = sum((x - mean_x) ** 2 for x, _ in points)
    if spread == 0:
        raise ValueError("Points need different x values")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / spread
    return mean_y - slope * mean_x, slope


def extrapolate(points, target):
    """Project a metric measured at several passage counts to the target count."""
    intercept, slope = linear_fit(points)
    return {"intercept": intercept, "per_passage": slope, "projected": intercept + slope * target}


def folder_bytes(path):
    """Return the total size of a file or folder tree, or 0 if it does not exist."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0
