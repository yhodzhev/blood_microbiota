"""
Fuzzy food name matching with disambiguation for vague terms.

Uses RapidFuzz for edit-distance scoring, plus a synonym layer and
an ambiguity registry that triggers clarification questions.
"""

import re
from rapidfuzz import process, fuzz
from database import all_searchable_foods

# ── Synonym map (normalise to canonical spelling before matching) ──────────────
SYNONYMS: dict[str, str] = {
    "aubergine": "eggplant", "courgette": "zucchini", "coriander": "cilantro",
    "rocket": "arugula", "spring onion": "scallion", "mangetout": "snow peas",
    "capsicum": "bell pepper", "silverbeet": "swiss chard",
    "yoghurt": "yogurt", "kephir": "kefir", "sauer kraut": "sauerkraut",
    "natto": "fermented soybeans", "tepache": "fermented pineapple",
    "oj": "orange juice", "pb": "peanut butter",
    "spud": "potato", "beet": "beetroot", "zuke": "zucchini",
    "chilli": "chili", "chile": "chili",
    "prawn": "shrimp", "crayfish": "lobster",
    "aubergines": "eggplant", "courgettes": "zucchini",
    "fridge": "cooled",  # cooled = resistant starch context
}

# ── Ambiguity registry ────────────────────────────────────────────────────────
# key = ambiguity_key in food_properties.csv
CLARIFICATION_QUESTIONS: dict[str, dict] = {
    "stew_type": {
        "question": "What kind of stew is it?",
        "options": [
            ("lentils", "Lentil stew — plant-based, high prebiotic"),
            ("chickpeas", "Chickpea / vegetable stew"),
            ("red_meat", "Beef or lamb stew"),
            ("chicken", "Chicken stew"),
            ("white_beans", "Bean stew (white/cannellini)"),
        ],
    },
    "soup_type": {
        "question": "What kind of soup is it?",
        "options": [
            ("lentils", "Lentil / legume soup"),
            ("chicken", "Chicken broth / noodle soup"),
            ("tomatoes", "Tomato soup"),
            ("mushrooms", "Mushroom soup"),
            ("red_meat", "Beef / bone broth soup"),
            ("spinach", "Vegetable / green soup"),
        ],
    },
    "salad_type": {
        "question": "What's the base of the salad?",
        "options": [
            ("spinach", "Leafy green salad (spinach / rocket / kale)"),
            ("chickpeas", "Legume salad (chickpea / lentil)"),
            ("tomatoes", "Mediterranean / tomato-based salad"),
            ("whole_wheat_bread", "Grain salad (farro / quinoa / bulgur)"),
        ],
    },
    "curry_type": {
        "question": "What's the main ingredient in the curry?",
        "options": [
            ("chickpeas", "Chickpea / vegetable curry"),
            ("lentils", "Lentil dhal / curry"),
            ("chicken", "Chicken curry"),
            ("red_meat", "Beef / lamb curry"),
            ("tofu", "Tofu / plant-based curry"),
        ],
    },
    "hotpot_type": {
        "question": "What are the main ingredients in the hot pot?",
        "options": [
            ("red_meat", "Beef & vegetables hot pot"),
            ("salmon", "Seafood hot pot"),
            ("tofu", "Vegetarian / tofu hot pot"),
            ("mushrooms", "Mushroom-based hot pot"),
        ],
    },
    "smoothie_type": {
        "question": "What's the main ingredient in the smoothie?",
        "options": [
            ("blueberries", "Berry smoothie (blueberry / strawberry)"),
            ("banana_ripe", "Banana-based smoothie"),
            ("kefir", "Kefir / probiotic smoothie"),
            ("spinach", "Green smoothie (spinach / kale)"),
        ],
    },
    "bread_type": {
        "question": "What type of bread? (This matters a lot for microbiome effect.)",
        "options": [
            ("sourdough_bread", "Sourdough (fermented, lower GI)"),
            ("whole_wheat_bread", "Whole wheat / wholegrain"),
            ("white_bread", "White bread / baguette (refined)"),
        ],
    },
    "pasta_type": {
        "question": "What type of pasta and sauce?",
        "options": [
            ("whole_wheat_bread", "Whole wheat pasta"),
            ("white_bread", "White / regular pasta"),
            ("lentils", "Legume pasta (lentil / chickpea)"),
        ],
    },
    "rice_type": {
        "question": "What type of rice?",
        "options": [
            ("brown_rice", "Brown / wholegrain rice"),
            ("white_rice", "White rice (freshly cooked)"),
            ("white_rice", "White rice (cooled / day-old — higher resistant starch)"),
            ("barley", "Wild rice or mixed grain"),
        ],
    },
    "cheese_type": {
        "question": "What type of cheese?",
        "options": [
            ("aged_cheese", "Aged / hard cheese (cheddar, parmesan, gouda)"),
            ("yogurt_plain", "Soft fresh cheese (cottage cheese, ricotta)"),
            ("white_bread", "Processed cheese slices — minimal benefit"),
        ],
    },
    "milk_type": {
        "question": "What type of milk?",
        "options": [
            ("kefir", "Cow's milk with active cultures / buttermilk"),
            ("soy_milk", "Soy milk"),
            ("oats", "Oat milk"),
            ("almonds", "Almond milk"),
            ("yogurt_plain", "Cow's milk (plain)"),
        ],
    },
    "meat_type": {
        "question": "What type of red meat, and how was it prepared?",
        "options": [
            ("red_meat", "Beef / lamb — well cooked"),
            ("red_meat", "Beef / lamb — rare / medium"),
            ("processed_meat", "Processed / cured red meat (salami, sausage)"),
        ],
    },
}

# ── Amount parsing ─────────────────────────────────────────────────────────────
_AMOUNT_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*"
    r"(kg|kilogram|kilograms|g|gram|grams|gr|"
    r"ml|millilitre|milliliter|millilitres|milliliters|"
    r"l|litre|liter|litres|liters|"
    r"cup|cups|tbsp|tablespoon|tablespoons|"
    r"tsp|teaspoon|teaspoons|"
    r"oz|ounce|ounces|lb|pound|pounds|"
    r"piece|pieces|slice|slices|handful|handfuls)?",
    re.IGNORECASE,
)

_UNIT_TO_G = {
    "kg": 1000, "kilogram": 1000, "kilograms": 1000,
    "g": 1, "gram": 1, "grams": 1, "gr": 1,
    "ml": 1, "millilitre": 1, "milliliter": 1,
    "millilitres": 1, "milliliters": 1,
    "l": 1000, "litre": 1000, "liter": 1000,
    "litres": 1000, "liters": 1000,
    "cup": 240, "cups": 240,
    "tbsp": 15, "tablespoon": 15, "tablespoons": 15,
    "tsp": 5, "teaspoon": 5, "teaspoons": 5,
    "oz": 28, "ounce": 28, "ounces": 28,
    "lb": 454, "pound": 454, "pounds": 454,
    "piece": 100, "pieces": 100,
    "slice": 30, "slices": 30,
    "handful": 30, "handfuls": 30,
}

PREP_KEYWORDS = {"raw", "uncooked", "fresh", "cru", "crudo"}
COOKED_KEYWORDS = {"cooked", "boiled", "steamed", "fried", "baked", "roasted",
                   "grilled", "sauteed", "sautéed", "stewed", "braised"}


def parse_amount(text: str) -> tuple[float, str]:
    """Extract (amount_in_g_or_ml, preparation) from a user message fragment."""
    text_lower = text.lower()
    prep = "raw" if any(k in text_lower for k in PREP_KEYWORDS) else "cooked"

    match = _AMOUNT_RE.search(text_lower)
    if not match or not match.group(1):
        return 100.0, prep  # default portion

    value = float(match.group(1).replace(",", "."))
    unit = (match.group(2) or "g").lower().strip()
    multiplier = _UNIT_TO_G.get(unit, 1)
    return value * multiplier, prep


def _build_search_corpus() -> tuple[list[str], list[dict]]:
    """Build flat list of (search_string, metadata) for fuzzy matching."""
    foods = all_searchable_foods()
    strings: list[str] = []
    meta: list[dict] = []

    for food in foods:
        # Add the canonical name
        strings.append(food["food_name"].lower())
        meta.append(food)
        # Add each alias
        for alias in food["aliases"]:
            strings.append(alias)
            meta.append(food)

    return strings, meta


_CORPUS: list[str] | None = None
_CORPUS_META: list[dict] | None = None


def _get_corpus() -> tuple[list[str], list[dict]]:
    global _CORPUS, _CORPUS_META
    if _CORPUS is None:
        _CORPUS, _CORPUS_META = _build_search_corpus()
    return _CORPUS, _CORPUS_META


def _apply_synonyms(text: str) -> str:
    text_lower = text.lower()
    for src, dst in SYNONYMS.items():
        text_lower = text_lower.replace(src, dst)
    return text_lower


def _strip_amount_and_prep(text: str) -> str:
    """Remove numeric quantity, units, and preparation words from text."""
    text = re.sub(
        r"\d+(?:[.,]\d+)?\s*"
        r"(kg|g|gr|gram|grams|ml|l|cup|cups|tbsp|tsp|oz|lb|piece|slice|handful)s?\b",
        "", text, flags=re.IGNORECASE,
    )
    for kw in list(PREP_KEYWORDS) + list(COOKED_KEYWORDS):
        text = re.sub(rf"\b{kw}\b", "", text, flags=re.IGNORECASE)
    return text.strip()


class FoodMatch:
    def __init__(self, food_id: str, food_name: str, score: float,
                 is_ambiguous: bool, ambiguity_key: str, default_unit: str):
        self.food_id = food_id
        self.food_name = food_name
        self.score = score
        self.is_ambiguous = is_ambiguous
        self.ambiguity_key = ambiguity_key
        self.default_unit = default_unit

    def __repr__(self):
        return f"FoodMatch({self.food_name!r}, score={self.score:.0f})"


def match_food(query: str, top_n: int = 3, threshold: int = 55) -> list[FoodMatch]:
    """
    Fuzzy-match a food name query.

    Returns up to top_n FoodMatch objects above threshold.
    Empty list = no match found.
    """
    query = _apply_synonyms(query)
    food_text = _strip_amount_and_prep(query)
    if not food_text:
        return []

    corpus, meta = _get_corpus()

    # Try weighted token set ratio (handles word-order differences)
    results = process.extract(
        food_text, corpus,
        scorer=fuzz.WRatio,
        limit=top_n * 3,
    )

    seen_ids: set[str] = set()
    matches: list[FoodMatch] = []
    for match_str, score, idx in results:
        if score < threshold:
            break
        food_meta = meta[idx]
        fid = food_meta["food_id"]
        if fid in seen_ids:
            continue
        seen_ids.add(fid)
        matches.append(FoodMatch(
            food_id=fid,
            food_name=food_meta["food_name"],
            score=score,
            is_ambiguous=bool(food_meta["is_ambiguous"]),
            ambiguity_key=food_meta["ambiguity_key"],
            default_unit=food_meta["default_unit"],
        ))
        if len(matches) >= top_n:
            break

    return matches


def get_clarification(ambiguity_key: str) -> dict | None:
    return CLARIFICATION_QUESTIONS.get(ambiguity_key)
