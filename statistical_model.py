"""
Microbiome impact statistical analysis.

Three complementary models:
  1. Multiple Logistic Regression — per-taxon probability of positive effect.
     Pre-fit coefficients (β) from literature (see config.py CITATIONS).
  2. Hierarchical clustering — assigns meal to one of 6 named diet archetypes.
  3. Zero-Inflated Poisson (ZIP) — for rare taxa (fungi, parasites) that are
     structurally absent from most diets; separates zero-inflation from dose.

All feature vectors are normalised to [0, 1] before computation.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.distance import euclidean

import config
from database import get_food_by_id, get_effects_for_food


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FoodEntry:
    food_id: str
    amount_g: float          # grams or ml
    preparation: str         # "raw" | "cooked"


@dataclass
class TaxonResult:
    name: str
    organism_type: str       # bacteria_beneficial | bacteria_harmful | fungi | parasite
    effect_direction: str    # positive | negative
    probability: float       # 0-1 logistic regression output
    score: float             # weighted composite score (signed)
    evidence: str            # strong | moderate | weak
    mechanism: str
    beta_breakdown: str      # human-readable coefficient contribution string


@dataclass
class AnalysisResult:
    feature_vector: dict[str, float]   # normalised features
    raw_feature_doses: dict[str, float]  # un-normalised totals
    taxon_results: list[TaxonResult]
    cluster_name: str
    cluster_description: str
    diversity_score: float             # 0-10
    narrative: str
    beta_report_lines: list[str]       # formatted for Telegram


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def _compute_features(entries: list[FoodEntry]) -> tuple[dict, dict]:
    """
    Aggregate nutritional features across all food entries.
    Returns (normalised_features, raw_doses).
    """
    totals: dict[str, float] = {
        "fiber_g": 0.0,
        "prebiotic_score": 0.0,
        "polyphenol_mg": 0.0,
        "is_fermented": 0.0,
        "probiotic_cfu": 0.0,
        "sat_fat_g": 0.0,
        "sugar_g": 0.0,
        "additives_score": 0.0,
    }

    for entry in entries:
        food = get_food_by_id(entry.food_id)
        if food is None:
            continue
        scale = entry.amount_g / 100.0

        totals["fiber_g"] += float(food["fiber_g_per_100g"]) * scale
        totals["prebiotic_score"] += float(food["prebiotic_score"]) * scale
        totals["polyphenol_mg"] += float(food["polyphenol_mg_per_100g"]) * scale
        totals["probiotic_cfu"] += float(food["probiotic_cfu_per_100g"]) * scale
        totals["sat_fat_g"] += float(food["saturated_fat_g_per_100g"]) * scale
        totals["sugar_g"] += float(food["refined_sugar_g_per_100g"]) * scale
        totals["additives_score"] += float(food["additives_score"]) * scale

        # Binary: 1 if any fermented food present
        if float(food["is_fermented"]) > 0:
            totals["is_fermented"] = 1.0

    # Normalise to [0, 1] using reference maxima from config
    nm = config.NORM_MAX
    norm: dict[str, float] = {
        "fiber":    min(totals["fiber_g"] / nm["fiber_g"], 1.0),
        "prebiotic": min(totals["prebiotic_score"] / nm["prebiotic_score"], 1.0),
        "polyphenol": min(totals["polyphenol_mg"] / nm["polyphenol_mg"], 1.0),
        "fermented": totals["is_fermented"],
        "probiotic": min(totals["probiotic_cfu"] / nm["probiotic_cfu"], 1.0),
        "sat_fat":  min(totals["sat_fat_g"] / nm["sat_fat_g"], 1.0),
        "sugar":    min(totals["sugar_g"] / nm["sugar_g"], 1.0),
        "additives": min(totals["additives_score"] / nm["additives_score"], 1.0),
    }
    return norm, totals


# ─────────────────────────────────────────────────────────────────────────────
# 1. Multiple Logistic Regression
# ─────────────────────────────────────────────────────────────────────────────

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _logistic_score(norm_features: dict[str, float], taxon_name: str) -> float:
    """
    Compute logit score for a taxon given normalised meal features.
    Returns signed linear combination (before sigmoid).
    """
    b = config.BETA
    α = config.TAXON_INTERCEPTS.get(taxon_name, 0.0)
    logit = (
        α
        + b["fiber"]     * norm_features["fiber"]
        + b["prebiotic"] * norm_features["prebiotic"]
        + b["polyphenol"]* norm_features["polyphenol"]
        + b["fermented"] * norm_features["fermented"]
        + b["probiotic"] * norm_features["probiotic"]
        + b["sat_fat"]   * norm_features["sat_fat"]
        + b["sugar"]     * norm_features["sugar"]
        + b["additives"] * norm_features["additives"]
    )
    return logit


def _beta_breakdown(norm_features: dict[str, float]) -> str:
    b = config.BETA
    parts = []
    mapping = [
        ("fiber",      "β₁×fiber",     b["fiber"]),
        ("prebiotic",  "β₂×prebiotic", b["prebiotic"]),
        ("polyphenol", "β₃×polyphenol",b["polyphenol"]),
        ("fermented",  "β₄×fermented", b["fermented"]),
        ("probiotic",  "β₅×probiotic", b["probiotic"]),
        ("sat_fat",    "β₆×sat_fat",   b["sat_fat"]),
        ("sugar",      "β₇×sugar",     b["sugar"]),
        ("additives",  "β₈×additives", b["additives"]),
    ]
    for feat, label, beta in mapping:
        contrib = beta * norm_features[feat]
        if abs(contrib) >= 0.005:
            parts.append(f"{label}={contrib:+.3f}")
    return "  ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Hierarchical clustering (nearest-centroid assignment)
# ─────────────────────────────────────────────────────────────────────────────

def _assign_cluster(norm_features: dict[str, float]) -> tuple[str, str]:
    feat_order = ["fiber", "prebiotic", "polyphenol",
                  "fermented", "probiotic", "sat_fat", "sugar", "additives"]
    meal_vec = np.array([norm_features[k] for k in feat_order])

    best_name, best_dist = "", float("inf")
    for name, centroid_dict in config.CLUSTER_PROFILES.items():
        centroid = np.array([centroid_dict[k] for k in feat_order])
        d = float(np.linalg.norm(meal_vec - centroid))
        if d < best_dist:
            best_dist = d
            best_name = name

    return best_name, config.CLUSTER_PROFILES[best_name]["description"]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Zero-Inflated Poisson (ZIP)
# ─────────────────────────────────────────────────────────────────────────────

def _zip_probability(organism_type: str, base_magnitude: float) -> float:
    """
    P(taxon is affected | meal features).
    Structural zero probability π from config.ZIP_PI.
    λ = base_magnitude as the Poisson rate parameter.
    Returns P(Y ≥ 1) = (1-π) × (1 - e^(-λ)).
    """
    pi = config.ZIP_PI.get(organism_type, 0.2)
    lam = base_magnitude
    p_non_zero = (1 - pi) * (1 - math.exp(-lam))
    return min(p_non_zero, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Diversity score
# ─────────────────────────────────────────────────────────────────────────────

def _diversity_score(norm: dict[str, float], positive_taxa_count: int) -> float:
    """Composite 0-10 score: feature quality + taxonomic diversity signal."""
    feature_score = (
        norm["fiber"] * 2.5
        + norm["prebiotic"] * 2.0
        + norm["polyphenol"] * 1.5
        + norm["fermented"] * 1.5
        + norm["probiotic"] * 1.0
        - norm["sat_fat"] * 0.8
        - norm["sugar"] * 1.0
        - norm["additives"] * 0.5
    )
    diversity_bonus = min(positive_taxa_count * 0.1, 1.5)
    raw = feature_score + diversity_bonus
    return round(max(0.0, min(10.0, raw)), 1)


# ─────────────────────────────────────────────────────────────────────────────
# Narrative generator (≤ 100 words)
# ─────────────────────────────────────────────────────────────────────────────

def _generate_narrative(
    entries: list[FoodEntry],
    norm: dict[str, float],
    cluster_name: str,
    all_taxa: list[TaxonResult],
    diversity_score: float,
) -> str:
    dominant_signals: list[str] = []
    if norm["fiber"] > 0.3:
        dominant_signals.append("high dietary fibre")
    if norm["prebiotic"] > 0.3:
        dominant_signals.append("strong prebiotic content (FOS/inulin)")
    if norm["polyphenol"] > 0.3:
        dominant_signals.append("polyphenol density")
    if norm["fermented"] > 0:
        dominant_signals.append("live fermented cultures")
    if norm["sugar"] > 0.4:
        dominant_signals.append("⚠ high refined sugar")
    if norm["sat_fat"] > 0.4:
        dominant_signals.append("⚠ saturated fat load")
    if norm["additives"] > 0.4:
        dominant_signals.append("⚠ food additive exposure")

    signal_text = ", ".join(dominant_signals) if dominant_signals else "a nutritionally mixed profile"

    top_beneficial = [t for t in all_taxa
                      if t.organism_type == "bacteria_beneficial" and t.score > 0][:3]
    suppressed_beneficial = [t for t in all_taxa
                              if t.organism_type == "bacteria_beneficial" and t.score < 0][:2]
    elevated_pathogens = [t for t in all_taxa
                          if t.organism_type in ("bacteria_harmful", "fungi", "parasite")
                          and t.score > 0.3][:2]
    suppressed_pathogens = [t for t in all_taxa
                             if t.organism_type in ("bacteria_harmful", "fungi")
                             and t.score < 0][:2]

    parts = [f"This meal shows {signal_text}."]
    parts.append(f"Cluster: '{cluster_name}'.")

    if top_beneficial:
        parts.append("Benefiting: " + ", ".join(t.name for t in top_beneficial) + ".")
    if suppressed_beneficial:
        parts.append("Suppressed: " + ", ".join(t.name for t in suppressed_beneficial) + ".")
    if elevated_pathogens:
        parts.append("⚠ Elevated pathogens: " + ", ".join(t.name for t in elevated_pathogens) + ".")
    if suppressed_pathogens:
        parts.append("Pathogens suppressed: " + ", ".join(t.name for t in suppressed_pathogens) + ".")

    parts.append(f"Diversity score: {diversity_score}/10.")

    narrative = " ".join(parts)
    words = narrative.split()
    if len(words) > 100:
        narrative = " ".join(words[:100]) + "…"
    return narrative


# ─────────────────────────────────────────────────────────────────────────────
# Main analysis entry point
# ─────────────────────────────────────────────────────────────────────────────

def analyse(entries: list[FoodEntry]) -> AnalysisResult:
    if not entries:
        raise ValueError("No food entries provided.")

    norm, raw_doses = _compute_features(entries)

    # Collect all relevant taxon effects from the database
    seen_taxa: dict[str, dict] = {}  # taxon_name → aggregated data
    for entry in entries:
        effects = get_effects_for_food(entry.food_id, entry.preparation)
        for _, row in effects.iterrows():
            name = str(row["microorganism"])
            if name not in seen_taxa:
                seen_taxa[name] = {
                    "organism_type": str(row["organism_type"]),
                    "effect_direction": str(row["effect_direction"]),
                    "magnitudes": [],
                    "evidence": str(row["evidence_strength"]),
                    "mechanism": str(row["mechanism"]),
                }
            seen_taxa[name]["magnitudes"].append(float(row["adjusted_magnitude"]))
            # Upgrade evidence if stronger signal found
            ev_rank = {"strong": 3, "moderate": 2, "weak": 1}
            if ev_rank.get(str(row["evidence_strength"]), 0) > ev_rank.get(
                seen_taxa[name]["evidence"], 0
            ):
                seen_taxa[name]["evidence"] = str(row["evidence_strength"])

    taxon_results: list[TaxonResult] = []
    for taxon_name, data in seen_taxa.items():
        avg_magnitude = float(np.mean(data["magnitudes"]))
        otype = data["organism_type"]

        # Choose model based on organism type
        if otype in ("bacteria_beneficial", "bacteria_harmful"):
            logit = _logistic_score(norm, taxon_name)
            # For harmful bacteria we invert the sign relative to meal features
            if otype == "bacteria_harmful" and data["effect_direction"] == "positive":
                # High-quality meal REDUCES probability of harmful taxon blooming
                logit = -logit * 0.7
            prob = _sigmoid(logit)
            # Blend database-derived magnitude with model probability
            final_prob = (prob * 0.6 + avg_magnitude * 0.4)
        else:
            # Fungi and parasites — ZIP model
            final_prob = _zip_probability(otype, avg_magnitude)

        direction = data["effect_direction"]
        score = final_prob if direction == "positive" else -final_prob

        breakdown = _beta_breakdown(norm)

        taxon_results.append(TaxonResult(
            name=taxon_name,
            organism_type=otype,
            effect_direction=direction,
            probability=round(final_prob, 3),
            score=round(score, 3),
            evidence=data["evidence"],
            mechanism=data["mechanism"],
            beta_breakdown=breakdown,
        ))

    # Sort: beneficial taxa by probability desc; harmful by magnitude desc
    taxon_results.sort(key=lambda t: abs(t.score), reverse=True)

    # Cluster assignment
    cluster_name, cluster_desc = _assign_cluster(norm)

    # Diversity score
    positive_taxa = [t for t in taxon_results
                     if t.organism_type == "bacteria_beneficial"
                     and t.effect_direction == "positive"
                     and t.probability > 0.5]
    diversity = _diversity_score(norm, len(positive_taxa))

    narrative = _generate_narrative(
        entries, norm, cluster_name, taxon_results, diversity
    )

    # Build β coefficient report lines
    b = config.BETA
    beta_lines = [
        f"β₁×fiber      = {b['fiber']:+.2f} × {norm['fiber']:.2f} = {b['fiber']*norm['fiber']:+.3f}",
        f"β₂×prebiotic  = {b['prebiotic']:+.2f} × {norm['prebiotic']:.2f} = {b['prebiotic']*norm['prebiotic']:+.3f}",
        f"β₃×polyphenol = {b['polyphenol']:+.2f} × {norm['polyphenol']:.2f} = {b['polyphenol']*norm['polyphenol']:+.3f}",
        f"β₄×fermented  = {b['fermented']:+.2f} × {norm['fermented']:.2f} = {b['fermented']*norm['fermented']:+.3f}",
        f"β₅×probiotic  = {b['probiotic']:+.2f} × {norm['probiotic']:.2f} = {b['probiotic']*norm['probiotic']:+.3f}",
        f"β₆×sat_fat    = {b['sat_fat']:+.2f} × {norm['sat_fat']:.2f} = {b['sat_fat']*norm['sat_fat']:+.3f}",
        f"β₇×sugar      = {b['sugar']:+.2f} × {norm['sugar']:.2f} = {b['sugar']*norm['sugar']:+.3f}",
        f"β₈×additives  = {b['additives']:+.2f} × {norm['additives']:.2f} = {b['additives']*norm['additives']:+.3f}",
    ]

    return AnalysisResult(
        feature_vector=norm,
        raw_feature_doses=raw_doses,
        taxon_results=taxon_results,
        cluster_name=cluster_name,
        cluster_description=cluster_desc,
        diversity_score=diversity,
        narrative=narrative,
        beta_report_lines=beta_lines,
    )
