"""
REST API for OttoKit integration.

OttoKit workflow:
  Trigger: Telegram → New message received
  Action:  POST /analyze  (this server)
  Action:  Telegram → Send reply with response text

Run:  uvicorn api:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

from fuzzy_matcher import match_food, parse_amount
from statistical_model import analyse, FoodEntry

app = FastAPI(
    title="MicrobiomeBot API",
    description="Analyse how foods affect the gut microbiome. Used by OttoKit workflows.",
    version="1.0.0",
)


# ── Request / Response models ──────────────────────────────────────────────────

class AnalyzeTextRequest(BaseModel):
    """
    Pass the raw Telegram message text directly.
    Comma-separated foods, e.g.:
      "yogurt 200g, garlic 20g raw, blueberries 150g, lentils 300g cooked"
    """
    message: str = Field(
        ...,
        example="yogurt 200g, garlic 20g raw, blueberries 150g, lentils 300g cooked",
    )


class FoodItem(BaseModel):
    name: str = Field(..., example="yogurt")
    amount_g: float = Field(default=100.0, example=200.0)
    preparation: str = Field(default="cooked", example="cooked")  # raw | cooked


class AnalyzeStructuredRequest(BaseModel):
    """Pass a list of foods with amounts directly (for structured OttoKit data)."""
    foods: list[FoodItem]


class TaxonResult(BaseModel):
    name: str
    organism_type: str
    effect_direction: str
    probability: float
    score: float
    evidence: str
    mechanism: str


class AnalyzeResponse(BaseModel):
    success: bool
    cluster: str
    cluster_description: str
    diversity_score: float
    narrative: str
    beta_coefficients: dict
    raw_doses: dict
    taxa: list[TaxonResult]
    telegram_reply: str   # Ready-to-use plain text for Telegram
    unrecognised_foods: list[str]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_telegram_reply(result, entries: list[FoodEntry]) -> str:
    """Plain-text reply safe for Telegram HTML mode in OttoKit."""
    lines = [
        "🔬 <b>MICROBIOME IMPACT REPORT</b>",
        "",
        f"<b>Summary:</b> <i>{result.narrative}</i>",
        "",
        f"<b>Diet cluster:</b> {result.cluster_name}",
        f"<i>{result.cluster_description}</i>",
        "",
        f"<b>Diversity score:</b> {result.diversity_score}/10  " + "⭐" * round(result.diversity_score / 2),
        "",
        "<b>Weight coefficients (β × feature):</b>",
        "<code>",
    ]
    lines += result.beta_report_lines
    lines += [
        "</code>",
        "",
        "<b>Nutrient totals:</b>",
        f"  Fibre: {result.raw_feature_doses['fiber_g']:.1f}g | "
        f"Polyphenols: {result.raw_feature_doses['polyphenol_mg']:.0f}mg | "
        f"Prebiotic: {result.raw_feature_doses['prebiotic_score']:.1f}/10",
        f"  Sat. fat: {result.raw_feature_doses['sat_fat_g']:.1f}g | "
        f"Sugar: {result.raw_feature_doses['sugar_g']:.1f}g | "
        f"Fermented: {'Yes ✓' if result.raw_feature_doses.get('is_fermented', 0) else 'No'}",
        "",
    ]

    TYPE_HEADING = {
        "bacteria_beneficial": "🦠 <b>BENEFICIAL BACTERIA:</b>",
        "bacteria_harmful":    "⚠️ <b>PATHOBIONTS:</b>",
        "fungi":               "🍄 <b>FUNGI:</b>",
        "parasite":            "🔬 <b>PARASITES (risk):</b>",
    }
    EVIDENCE = {"strong": "★★★", "moderate": "★★☆", "weak": "★☆☆"}

    for otype, heading in TYPE_HEADING.items():
        taxa = [t for t in result.taxon_results if t.organism_type == otype]
        if not taxa:
            continue
        taxa.sort(key=lambda t: abs(t.score), reverse=True)
        lines.append(heading)
        for t in taxa:
            sign = "+" if t.effect_direction == "positive" else "−"
            bar = "█" * round(t.probability * 10) + "░" * (10 - round(t.probability * 10))
            ev = EVIDENCE.get(t.evidence, "")
            mech = t.mechanism.split("—")[0].split(".")[0].strip()[:55]
            lines.append(
                f"  <b>{t.name}</b> {ev}\n"
                f"  [{bar}] {sign}{t.probability*100:.0f}%  (β={t.score:+.3f})\n"
                f"  <i>{mech}</i>"
            )
        lines.append("")

    lines += [
        "━━━━━━━━━━━━━━━━━━━━",
        "<i>⚠️ Educational only — not medical advice.</i>",
    ]
    return "\n".join(lines)


def _run_analysis(entries: list[FoodEntry], unrecognised: list[str]) -> AnalyzeResponse:
    if not entries:
        raise HTTPException(status_code=422, detail="No recognisable foods found.")

    result = analyse(entries)
    telegram_reply = _build_telegram_reply(result, entries)

    return AnalyzeResponse(
        success=True,
        cluster=result.cluster_name,
        cluster_description=result.cluster_description,
        diversity_score=result.diversity_score,
        narrative=result.narrative,
        beta_coefficients={
            line.split("=")[0].strip(): float(line.split("=")[-1].strip())
            for line in result.beta_report_lines
        },
        raw_doses=result.raw_feature_doses,
        taxa=[
            TaxonResult(
                name=t.name,
                organism_type=t.organism_type,
                effect_direction=t.effect_direction,
                probability=t.probability,
                score=t.score,
                evidence=t.evidence,
                mechanism=t.mechanism,
            )
            for t in result.taxon_results
        ],
        telegram_reply=telegram_reply,
        unrecognised_foods=unrecognised,
    )


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """OttoKit can ping this to confirm the service is up."""
    return {"status": "ok", "service": "MicrobiomeBot API"}


@app.post("/analyze/text", response_model=AnalyzeResponse)
def analyze_text(req: AnalyzeTextRequest):
    """
    Accept raw comma-separated food text from a Telegram message.
    OttoKit passes {{trigger.message.text}} directly here.

    Example body:
      {"message": "yogurt 200g, garlic 20g raw, blueberries 150g"}
    """
    items = [item.strip() for item in req.message.split(",") if item.strip()]
    entries: list[FoodEntry] = []
    unrecognised: list[str] = []

    for item in items:
        matches = match_food(item)
        if not matches or matches[0].is_ambiguous:
            unrecognised.append(item)
            continue
        best = matches[0]
        amount_g, preparation = parse_amount(item)
        entries.append(FoodEntry(
            food_id=best.food_id,
            amount_g=amount_g,
            preparation=preparation,
        ))

    return _run_analysis(entries, unrecognised)


@app.post("/analyze/foods", response_model=AnalyzeResponse)
def analyze_foods(req: AnalyzeStructuredRequest):
    """
    Accept a structured list of foods — useful when OttoKit collects
    food items via a form or spreadsheet before calling this endpoint.

    Example body:
      {"foods": [
        {"name": "yogurt", "amount_g": 200, "preparation": "cooked"},
        {"name": "garlic", "amount_g": 20,  "preparation": "raw"}
      ]}
    """
    entries: list[FoodEntry] = []
    unrecognised: list[str] = []

    for food in req.foods:
        matches = match_food(food.name)
        if not matches or matches[0].is_ambiguous:
            unrecognised.append(food.name)
            continue
        best = matches[0]
        entries.append(FoodEntry(
            food_id=best.food_id,
            amount_g=food.amount_g,
            preparation=food.preparation,
        ))

    return _run_analysis(entries, unrecognised)


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
