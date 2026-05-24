"""
Loads and queries food_properties.csv and microbiome_effects.csv.
"""

import os
import pandas as pd
from functools import lru_cache

_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


@lru_cache(maxsize=1)
def load_food_properties() -> pd.DataFrame:
    path = os.path.join(_DATA_DIR, "food_properties.csv")
    df = pd.read_csv(path, dtype=str)
    numeric_cols = [
        "fiber_g_per_100g", "prebiotic_score", "polyphenol_mg_per_100g",
        "is_fermented", "probiotic_cfu_per_100g", "saturated_fat_g_per_100g",
        "refined_sugar_g_per_100g", "additives_score", "is_ambiguous",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


@lru_cache(maxsize=1)
def load_microbiome_effects() -> pd.DataFrame:
    path = os.path.join(_DATA_DIR, "microbiome_effects.csv")
    df = pd.read_csv(path, dtype=str)
    numeric_cols = ["effect_magnitude", "raw_modifier", "cooked_modifier"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


def get_food_by_id(food_id: str) -> pd.Series | None:
    df = load_food_properties()
    rows = df[df["food_id"] == food_id]
    return rows.iloc[0] if not rows.empty else None


def get_effects_for_food(food_id: str, preparation: str = "cooked") -> pd.DataFrame:
    """Return microbiome effects for a food, applying preparation modifier."""
    effects = load_microbiome_effects()
    subset = effects[effects["food_id"] == food_id].copy()
    if subset.empty:
        return subset

    modifier_col = "raw_modifier" if preparation == "raw" else "cooked_modifier"
    subset["adjusted_magnitude"] = subset["effect_magnitude"] * subset[modifier_col]
    return subset


def all_searchable_foods() -> list[dict]:
    """Return flat list of {food_id, food_name, aliases} for fuzzy matching."""
    df = load_food_properties()
    records = []
    for _, row in df.iterrows():
        aliases = str(row.get("aliases", "") or "").split(",")
        records.append({
            "food_id": row["food_id"],
            "food_name": row["food_name"],
            "aliases": [a.strip().lower() for a in aliases if a.strip()],
            "is_ambiguous": int(row.get("is_ambiguous", 0)),
            "ambiguity_key": str(row.get("ambiguity_key", "")),
            "default_unit": str(row.get("default_unit", "g")),
            "category": str(row.get("category", "")),
        })
    return records
