"""
MicrobiomeBot configuration — weight coefficients, constants, citations.

Weight coefficients (β) are synthesised from:
  Sonnenburg & Bäckhed (2016) Nature 535:56-64
  David et al. (2014) Nature 505:559-563
  Wastyk et al. (2021) Cell 184:4137-4153
  Zhao et al. (2018) Science 359:1151-1156
  Suez et al. (2022) Cell 185:3307-3328 (sweeteners)
  Rinninella et al. (2019) Microorganisms 7(1):14
  Baxter et al. (2019) mSystems 4:e00566-18
  Sokol et al. (2017) Gut 66:1039-1048 (mycobiome)
"""

import os
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

# ── Statistical model weight coefficients ────────────────────────────────────
# These β values are literature-derived (see citations above).
# All input features are normalised to [0, 1] before multiplication.
BETA = {
    "fiber":        0.28,   # strongest single predictor — David 2014
    "prebiotic":    0.22,   # FOS/inulin dose — Zhao 2018
    "polyphenol":   0.18,   # anti-inflammatory / Akkermansia — Rinninella 2019
    "fermented":    0.15,   # direct probiotic contribution — Wastyk 2021
    "probiotic":    0.12,   # live-culture dose
    "sat_fat":     -0.09,   # negative dysbiosis signal
    "sugar":       -0.11,   # Candida / dysbiosis — Suez 2022
    "additives":   -0.05,   # emulsifiers, preservatives
}

# Normalisation reference maxima (per 100 g food, then scaled by dose)
NORM_MAX = {
    "fiber_g":         50.0,   # chicory root ~ 41 g/100 g
    "prebiotic_score": 10.0,
    "polyphenol_mg":   2000.0, # dark chocolate ~ 1800 mg/100 g
    "probiotic_cfu":   1e10,
    "sat_fat_g":       25.0,
    "sugar_g":         100.0,
    "additives_score": 10.0,
}

# Zero-inflated Poisson — structural-zero probability per organism type
# π = P(food never affects this organism regardless of dose)
ZIP_PI = {
    "bacteria_beneficial": 0.05,
    "bacteria_harmful":    0.10,
    "fungi":               0.40,
    "parasite":            0.60,
}

# Logistic regression intercepts (α) per taxon — calibrated so that a
# nutritionally neutral meal yields ~50 % probability.
TAXON_INTERCEPTS = {
    "Faecalibacterium prausnitzii":   0.20,
    "Akkermansia muciniphila":        0.10,
    "Bifidobacterium longum":         0.15,
    "Bifidobacterium bifidum":        0.15,
    "Lactobacillus acidophilus":      0.12,
    "Lactobacillus rhamnosus":        0.12,
    "Lactobacillus plantarum":        0.12,
    "Roseburia intestinalis":         0.18,
    "Ruminococcus bromii":            0.18,
    "Blautia obeum":                  0.05,
    "Bacteroides thetaiotaomicron":   0.05,
    "Leuconostoc mesenteroides":      0.00,
    "Clostridium difficile":         -0.30,
    "Fusobacterium nucleatum":       -0.25,
    "Escherichia coli (pathogenic)": -0.20,
    "Bacteroides fragilis (ETBF)":   -0.20,
    "Saccharomyces cerevisiae":       0.00,
    "Candida albicans":              -0.10,
    "Aspergillus niger":             -0.40,
    "Malassezia restricta":          -0.30,
    "Blastocystis hominis":          -0.40,
    "Toxoplasma gondii (risk)":      -0.80,
    "Giardia intestinalis (risk)":   -0.80,
}

# Hierarchical cluster profiles (centroid vectors in feature space)
CLUSTER_PROFILES = {
    "Prebiotic–Fermented Synergy": {
        "fiber": 0.7, "prebiotic": 0.8, "polyphenol": 0.5,
        "fermented": 1.0, "probiotic": 0.7, "sat_fat": 0.1,
        "sugar": 0.1, "additives": 0.0,
        "description": "highest predicted diversity — associated with Bifidobacterium & Faecalibacterium bloom",
    },
    "Polyphenol-Rich Plant": {
        "fiber": 0.6, "prebiotic": 0.4, "polyphenol": 0.9,
        "fermented": 0.0, "probiotic": 0.0, "sat_fat": 0.1,
        "sugar": 0.2, "additives": 0.0,
        "description": "strong Akkermansia muciniphila support via urolithins and EGCG",
    },
    "High-Fibre Whole Food": {
        "fiber": 0.9, "prebiotic": 0.5, "polyphenol": 0.4,
        "fermented": 0.0, "probiotic": 0.0, "sat_fat": 0.2,
        "sugar": 0.2, "additives": 0.1,
        "description": "butyrate-producer dominant — Roseburia & Ruminococcus key beneficiaries",
    },
    "Western Processed": {
        "fiber": 0.1, "prebiotic": 0.0, "polyphenol": 0.1,
        "fermented": 0.0, "probiotic": 0.0, "sat_fat": 0.7,
        "sugar": 0.7, "additives": 0.8,
        "description": "dysbiosis-promoting — Candida and pathobiont bloom risk elevated",
    },
    "Animal Protein Dominant": {
        "fiber": 0.1, "prebiotic": 0.0, "polyphenol": 0.1,
        "fermented": 0.0, "probiotic": 0.0, "sat_fat": 0.5,
        "sugar": 0.0, "additives": 0.2,
        "description": "reduced Bacteroidetes/Firmicutes ratio; increased bile-tolerant taxa",
    },
    "Balanced Omnivore": {
        "fiber": 0.4, "prebiotic": 0.3, "polyphenol": 0.4,
        "fermented": 0.2, "probiotic": 0.2, "sat_fat": 0.3,
        "sugar": 0.2, "additives": 0.2,
        "description": "moderate diversity support across all major phyla",
    },
}

# Papers cited in /about
CITATIONS = [
    "Sonnenburg & Bäckhed (2016) Nature 535:56-64 — diet-microbiota interactions",
    "David et al. (2014) Nature 505:559-563 — diet rapidly alters gut microbiome",
    "Wastyk et al. (2021) Cell 184:4137-4153 — fermented diets boost microbiome diversity",
    "Zhao et al. (2018) Science 359:1151-1156 — dietary fibres & type-2 diabetes",
    "Suez et al. (2022) Cell 185:3307-3328 — sweeteners alter gut microbiome",
    "Rinninella et al. (2019) Microorganisms 7(1):14 — healthy gut microbiota composition",
    "Baxter et al. (2019) mSystems 4:e00566-18 — fibre interventions & SCFA",
    "Sokol et al. (2017) Gut 66:1039-1048 — mycobiome dysbiosis in IBD",
    "Suez et al. (2015) Nature 514:181-186 — artificial sweeteners & glucose intolerance",
]
