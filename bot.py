"""
MicrobiomeBot — Telegram chatbot for food-microbiome analysis.

Set environment variable TELEGRAM_BOT_TOKEN before running:
  export TELEGRAM_BOT_TOKEN="your_token_here"
  python bot.py

Or create a .env file with:
  TELEGRAM_BOT_TOKEN=your_token_here
"""

import logging
import textwrap
from typing import Any

from telegram import (
    Update, InlineKeyboardButton, InlineKeyboardMarkup, BotCommand,
)
from telegram.ext import (
    Application, CommandHandler, MessageHandler, CallbackQueryHandler,
    ConversationHandler, ContextTypes, filters,
)
from telegram.constants import ParseMode

import config
from fuzzy_matcher import match_food, parse_amount, get_clarification, FoodMatch
from statistical_model import analyse, FoodEntry, AnalysisResult

logging.basicConfig(
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ── Conversation states ────────────────────────────────────────────────────────
(
    IDLE,
    PICKING_MATCH,       # user must choose which food from multiple matches
    CLARIFYING,          # ambiguous food — choosing sub-type
    ENTERING_AMOUNT,     # amount requested after clarification
    CONFIRMING_ITEM,     # confirm a single food item
    CONFIRMING_LIST,     # confirm the full food list before analysis
) = range(6)

# ── Context data keys ──────────────────────────────────────────────────────────
KEY_FOOD_LIST    = "food_list"       # list of FoodEntry
KEY_PENDING      = "pending"         # dict with partial food entry being built
KEY_MATCHES      = "matches"         # list of FoodMatch (candidate disambiguation)

# ── Progress bar helper ────────────────────────────────────────────────────────

def _bar(value: float, width: int = 10) -> str:
    filled = round(value * width)
    return "█" * filled + "░" * (width - filled)


def _prob_bar(prob: float) -> str:
    return f"[{_bar(prob)}] {prob*100:.0f}%"


def _score_bar(score: float) -> str:
    """Signed bar: positive = right-fill, negative = left-fill."""
    half = 5
    if score >= 0:
        filled = round(score * half)
        return "[" + "░" * (half - filled) + "█" * filled + "·" + "░" * half + "]"
    else:
        filled = round(abs(score) * half)
        return "[" + "░" * half + "·" + "█" * filled + "░" * (half - filled) + "]"


# ── Formatting helpers ─────────────────────────────────────────────────────────

ORG_TYPE_EMOJI = {
    "bacteria_beneficial": "🦠",
    "bacteria_harmful":    "⚠️",
    "fungi":               "🍄",
    "parasite":            "🔬",
}

EVIDENCE_LABEL = {
    "strong":   "★★★",
    "moderate": "★★☆",
    "weak":     "★☆☆",
}


def _format_report(result: AnalysisResult, food_entries: list[FoodEntry]) -> str:
    lines: list[str] = []

    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    lines.append("🔬 <b>MICROBIOME IMPACT REPORT</b>")
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    # Narrative
    lines.append("")
    lines.append("<b>📝 Summary (≤100 words):</b>")
    lines.append(f"<i>{result.narrative}</i>")

    # Cluster
    lines.append("")
    lines.append(f"<b>🗂 Diet cluster:</b> <i>{result.cluster_name}</i>")
    lines.append(f"<i>  {result.cluster_description}</i>")

    # Diversity score
    stars = "⭐" * round(result.diversity_score / 2)
    lines.append("")
    lines.append(f"<b>🌈 Microbiome diversity score:</b> {result.diversity_score}/10  {stars}")

    # β coefficient table
    lines.append("")
    lines.append("<b>📐 Weight coefficients (β × normalised feature):</b>")
    lines.append("<code>")
    for bl in result.beta_report_lines:
        lines.append(bl)
    lines.append("</code>")

    # Raw dose summary
    rd = result.raw_feature_doses
    lines.append("")
    lines.append("<b>📊 Meal nutrient totals:</b>")
    lines.append(f"  Dietary fibre:  <b>{rd['fiber_g']:.1f} g</b>")
    lines.append(f"  Polyphenols:    <b>{rd['polyphenol_mg']:.0f} mg</b>")
    lines.append(f"  Prebiotic dose: <b>{rd['prebiotic_score']:.1f} (0–10 scale)</b>")
    lines.append(f"  Saturated fat:  <b>{rd['sat_fat_g']:.1f} g</b>")
    lines.append(f"  Refined sugar:  <b>{rd['sugar_g']:.1f} g</b>")
    fermented_flag = "Yes ✓" if rd.get("is_fermented", 0) else "No"
    lines.append(f"  Fermented food: <b>{fermented_flag}</b>")

    # Taxon results by category
    categories = [
        ("bacteria_beneficial", "🦠 BACTERIA — BENEFICIAL (promotes growth)"),
        ("bacteria_harmful",    "⚠️ BACTERIA — PATHOBIONTS (suppressed/elevated)"),
        ("fungi",               "🍄 FUNGI"),
        ("parasite",            "🔬 PARASITES (risk assessment)"),
    ]

    for otype, heading in categories:
        taxa = [t for t in result.taxon_results if t.organism_type == otype]
        if not taxa:
            continue
        taxa.sort(key=lambda t: abs(t.score), reverse=True)

        lines.append("")
        lines.append(f"<b>{heading}:</b>")

        for t in taxa:
            sign = "+" if t.effect_direction == "positive" else "−"
            ev = EVIDENCE_LABEL.get(t.evidence, "")
            bar = _bar(t.probability)
            pct = f"{t.probability*100:.0f}%"

            # Short mechanism (first sentence only)
            mech = t.mechanism.split("—")[0].split(".")[0].strip()[:60]

            lines.append(
                f"  <b>{t.name}</b>  {ev}\n"
                f"  [{bar}] {sign}{pct}  "
                f"(β-score: {t.score:+.3f})\n"
                f"  <i>{mech}</i>"
            )

    # Citations
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    lines.append("<b>📚 Key references:</b>")
    for cite in config.CITATIONS[:4]:
        lines.append(f"  • {cite}")

    return "\n".join(lines)


def _format_food_list(food_entries: list[FoodEntry]) -> str:
    if not food_entries:
        return "(empty)"
    lines = []
    for i, fe in enumerate(food_entries, 1):
        label = fe.food_id.replace("_", " ").title()
        unit = "ml" if "oil" in fe.food_id or "milk" in fe.food_id or "tea" in fe.food_id else "g"
        lines.append(f"{i}. {label} — {fe.amount_g:.0f}{unit} ({fe.preparation})")
    return "\n".join(lines)


# ── /start ─────────────────────────────────────────────────────────────────────

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data.clear()
    context.user_data[KEY_FOOD_LIST] = []

    text = (
        "👋 <b>Welcome to MicrobiomeBot</b>\n\n"
        "I analyse how foods and ingredients — cooked or raw — affect your gut "
        "microbiome. I predict which bacterial strains, fungi, and parasites "
        "benefit or are suppressed by your meal.\n\n"
        "<b>How to use:</b>\n"
        "  Just send me a food item with amount, like:\n"
        "  • <code>yogurt 200g</code>\n"
        "  • <code>raw garlic 20 grams</code>\n"
        "  • <code>blueberries 150g</code>\n"
        "  • <code>olive oil 30ml</code>\n\n"
        "For vague inputs like <code>stew</code> or <code>soup</code>, "
        "I'll ask clarifying questions.\n\n"
        "Type /done when you've added all your foods.\n"
        "Type /list to see what you've entered so far.\n"
        "Type /clear to start over.\n"
        "Type /about for scientific background and citations.\n\n"
        "🦠 <i>Powered by Multiple Logistic Regression + Hierarchical Clustering "
        "+ Zero-Inflated Poisson models with literature-derived β coefficients.</i>"
    )
    await update.message.reply_html(text)
    return IDLE


# ── /about ─────────────────────────────────────────────────────────────────────

async def cmd_about(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    cites = "\n".join(f"  {i+1}. {c}" for i, c in enumerate(config.CITATIONS))
    text = (
        "🔬 <b>MicrobiomeBot — Scientific Background</b>\n\n"
        "<b>Statistical models used:</b>\n"
        "  • <b>Multiple Logistic Regression</b> — pre-fit β coefficients (see below) "
        "predict per-taxon probability of positive/negative microbiome effect given "
        "meal nutritional features.\n"
        "  • <b>Hierarchical Clustering</b> — nearest-centroid assignment maps your "
        "meal to one of 6 diet archetypes derived from diet-diversity literature.\n"
        "  • <b>Zero-Inflated Poisson (ZIP)</b> — models rare taxa (fungi, parasites) "
        "where structural zeros dominate (most diets have zero impact). "
        "π = P(structural zero), λ = expected magnitude given non-zero effect.\n\n"
        "<b>β Weight coefficients (literature-derived):</b>\n"
        "<code>"
        "β₁  Dietary fibre    +0.28  (David 2014)\n"
        "β₂  Prebiotics       +0.22  (Zhao 2018)\n"
        "β₃  Polyphenols      +0.18  (Rinninella 2019)\n"
        "β₄  Fermented food   +0.15  (Wastyk 2021)\n"
        "β₅  Probiotic CFU    +0.12\n"
        "β₆  Saturated fat    −0.09\n"
        "β₇  Refined sugar    −0.11  (Suez 2022)\n"
        "β₈  Additives        −0.05"
        "</code>\n\n"
        "<b>⚠️ Disclaimer:</b> This tool is for educational purposes only. "
        "It does not constitute medical advice. Individual microbiome responses "
        "vary substantially.\n\n"
        f"<b>📚 Citations:</b>\n{cites}\n\n"
        "<b>Similar projects:</b>\n"
        "  • MyMicrobiome dietary reports\n"
        "  • Sonnenburg Lab dietary intervention tools\n"
        "  • OpenBiome diet documentation\n"
        "  • Human Food Project (humanfoodproject.com)"
    )
    await update.message.reply_html(text)


# ── /list ──────────────────────────────────────────────────────────────────────

async def cmd_list(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    food_list = context.user_data.get(KEY_FOOD_LIST, [])
    if not food_list:
        await update.message.reply_text(
            "Your food list is empty. Send me a food item to start!"
        )
        return
    text = "📋 <b>Your food list so far:</b>\n\n" + _format_food_list(food_list)
    await update.message.reply_html(text)


# ── /clear ─────────────────────────────────────────────────────────────────────

async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    context.user_data.clear()
    context.user_data[KEY_FOOD_LIST] = []
    await update.message.reply_text("🗑 Food list cleared. Send me a new food item!")
    return IDLE


# ── /done ──────────────────────────────────────────────────────────────────────

async def cmd_done(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    food_list = context.user_data.get(KEY_FOOD_LIST, [])
    if not food_list:
        await update.message.reply_text(
            "You haven't added any foods yet! Send me a food item first."
        )
        return IDLE

    text = (
        "📋 <b>Please confirm your food list:</b>\n\n"
        + _format_food_list(food_list)
        + "\n\n<i>Ready to analyse?</i>"
    )
    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("✅ Yes, analyse!", callback_data="confirm_list"),
            InlineKeyboardButton("➕ Add more",     callback_data="add_more"),
        ],
        [InlineKeyboardButton("🗑 Clear & restart", callback_data="clear_list")],
    ])
    await update.message.reply_html(text, reply_markup=keyboard)
    return CONFIRMING_LIST


# ── Food text input (IDLE state) ───────────────────────────────────────────────

async def handle_food_input(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    raw_text = update.message.text.strip()
    amount_g, preparation = parse_amount(raw_text)

    matches = match_food(raw_text)

    if not matches:
        await update.message.reply_html(
            f"❓ I couldn't find <b>{raw_text[:60]}</b> in my database.\n\n"
            "Try a different spelling, or be more specific. "
            "Examples: <code>oats 100g</code>, <code>kimchi 80g</code>, "
            "<code>dark chocolate 30g</code>"
        )
        return IDLE

    best = matches[0]

    # If ambiguous food (stew, soup, salad, etc.) — clarify first
    if best.is_ambiguous and best.ambiguity_key:
        clarification = get_clarification(best.ambiguity_key)
        if clarification:
            context.user_data[KEY_PENDING] = {
                "amount_g": amount_g,
                "preparation": preparation,
                "ambiguity_key": best.ambiguity_key,
            }
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton(label, callback_data=f"clarify::{food_id}::{label}")]
                for food_id, label in clarification["options"]
            ])
            await update.message.reply_html(
                f"🤔 <b>{clarification['question']}</b>",
                reply_markup=keyboard,
            )
            return CLARIFYING

    # If single clear match (score ≥ 80) — go straight to confirm
    if best.score >= 80:
        if best.is_ambiguous:
            # still ambiguous but no clarification question defined → use as-is
            pass
        context.user_data[KEY_PENDING] = {
            "food_id": best.food_id,
            "food_name": best.food_name,
            "amount_g": amount_g,
            "preparation": preparation,
        }
        return await _ask_confirm_item(update, context)

    # Multiple plausible matches — let user pick
    if len(matches) > 1:
        context.user_data[KEY_PENDING] = {
            "amount_g": amount_g,
            "preparation": preparation,
        }
        context.user_data[KEY_MATCHES] = matches
        buttons = [
            [InlineKeyboardButton(
                m.food_name,
                callback_data=f"pick::{m.food_id}::{m.food_name}"
            )]
            for m in matches
        ]
        buttons.append([InlineKeyboardButton("❌ None of these", callback_data="pick_none")])
        keyboard = InlineKeyboardMarkup(buttons)
        await update.message.reply_html(
            f"🔎 I found a few matches for <b>{raw_text[:40]}</b>. Which one?",
            reply_markup=keyboard,
        )
        return PICKING_MATCH

    # Single moderate match
    context.user_data[KEY_PENDING] = {
        "food_id": best.food_id,
        "food_name": best.food_name,
        "amount_g": amount_g,
        "preparation": preparation,
    }
    return await _ask_confirm_item(update, context)


async def _ask_confirm_item(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    p = context.user_data.get(KEY_PENDING, {})
    food_name = p.get("food_name", p.get("food_id", "?"))
    amount_g = p.get("amount_g", 100)
    preparation = p.get("preparation", "cooked")
    unit = "ml" if any(k in p.get("food_id", "") for k in ("oil", "milk", "tea", "coffee", "wine", "kefir", "kombucha")) else "g"

    prep_display = "raw" if preparation == "raw" else "cooked/processed"
    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("✅ Yes", callback_data="confirm_item"),
            InlineKeyboardButton("✏️ Change amount", callback_data="change_amount"),
        ],
        [
            InlineKeyboardButton("🔄 Toggle raw/cooked", callback_data="toggle_prep"),
            InlineKeyboardButton("❌ Cancel this item",  callback_data="cancel_item"),
        ],
    ])
    msg = (
        f"📌 <b>You entered:</b> {food_name} — {amount_g:.0f}{unit} ({prep_display})\n\n"
        "Is this correct?"
    )
    await update.message.reply_html(msg, reply_markup=keyboard)
    return CONFIRMING_ITEM


# ── Callback: picking from multiple matches ───────────────────────────────────

async def cb_pick_match(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()
    data = query.data

    if data == "pick_none":
        await query.edit_message_text("Okay, try a different food name.")
        return IDLE

    _, food_id, food_name = data.split("::", 2)
    p = context.user_data.get(KEY_PENDING, {})
    p["food_id"] = food_id
    p["food_name"] = food_name
    context.user_data[KEY_PENDING] = p

    unit = "ml" if any(k in food_id for k in ("oil", "milk", "tea", "coffee", "wine", "kefir", "kombucha")) else "g"
    prep_display = "raw" if p.get("preparation") == "raw" else "cooked/processed"
    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("✅ Yes", callback_data="confirm_item"),
            InlineKeyboardButton("✏️ Change amount", callback_data="change_amount"),
        ],
        [
            InlineKeyboardButton("🔄 Toggle raw/cooked", callback_data="toggle_prep"),
            InlineKeyboardButton("❌ Cancel this item",  callback_data="cancel_item"),
        ],
    ])
    await query.edit_message_text(
        f"📌 <b>Selected:</b> {food_name} — {p.get('amount_g', 100):.0f}{unit} ({prep_display})\n\nIs this correct?",
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard,
    )
    return CONFIRMING_ITEM


# ── Callback: clarification for ambiguous food ────────────────────────────────

async def cb_clarify(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()

    # data format: "clarify::<food_id>::<label>"
    parts = query.data.split("::", 2)
    food_id = parts[1]
    label = parts[2] if len(parts) > 2 else food_id

    p = context.user_data.get(KEY_PENDING, {})
    p["food_id"] = food_id
    p["food_name"] = label

    context.user_data[KEY_PENDING] = p
    amount_g = p.get("amount_g", 0)

    if amount_g <= 0:
        # We don't have an amount yet — ask for it
        await query.edit_message_text(
            f"✅ Got it: <b>{label}</b>\n\nHow much? (e.g. <code>300g</code> or <code>200 grams</code>)",
            parse_mode=ParseMode.HTML,
        )
        return ENTERING_AMOUNT

    # We have amount — confirm
    unit = "ml" if any(k in food_id for k in ("oil", "milk", "tea", "coffee", "wine", "kefir", "kombucha")) else "g"
    prep_display = "raw" if p.get("preparation") == "raw" else "cooked/processed"
    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("✅ Yes", callback_data="confirm_item"),
            InlineKeyboardButton("✏️ Change amount", callback_data="change_amount"),
        ],
        [
            InlineKeyboardButton("🔄 Toggle raw/cooked", callback_data="toggle_prep"),
            InlineKeyboardButton("❌ Cancel this item",  callback_data="cancel_item"),
        ],
    ])
    await query.edit_message_text(
        f"📌 <b>Confirmed:</b> {label} — {amount_g:.0f}{unit} ({prep_display})\n\nIs this correct?",
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard,
    )
    return CONFIRMING_ITEM


# ── Message handler while ENTERING_AMOUNT ─────────────────────────────────────

async def handle_amount_input(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    text = update.message.text.strip()
    amount_g, _ = parse_amount(text)

    if amount_g <= 0:
        await update.message.reply_text(
            "Please enter an amount, e.g. 300g or 200 grams."
        )
        return ENTERING_AMOUNT

    p = context.user_data.get(KEY_PENDING, {})
    p["amount_g"] = amount_g
    context.user_data[KEY_PENDING] = p

    food_name = p.get("food_name", p.get("food_id", "?"))
    food_id = p.get("food_id", "")
    unit = "ml" if any(k in food_id for k in ("oil", "milk", "tea", "coffee", "wine", "kefir", "kombucha")) else "g"
    prep_display = "raw" if p.get("preparation") == "raw" else "cooked/processed"

    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("✅ Yes", callback_data="confirm_item"),
            InlineKeyboardButton("✏️ Change amount", callback_data="change_amount"),
        ],
        [
            InlineKeyboardButton("🔄 Toggle raw/cooked", callback_data="toggle_prep"),
            InlineKeyboardButton("❌ Cancel this item",  callback_data="cancel_item"),
        ],
    ])
    await update.message.reply_html(
        f"📌 <b>{food_name}</b> — {amount_g:.0f}{unit} ({prep_display})\n\nIs this correct?",
        reply_markup=keyboard,
    )
    return CONFIRMING_ITEM


# ── Callbacks: confirm / modify single item ────────────────────────────────────

async def cb_confirm_item(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()

    p = context.user_data.get(KEY_PENDING, {})
    food_id = p.get("food_id", "")
    if not food_id:
        await query.edit_message_text("Something went wrong. Please re-enter the food.")
        return IDLE

    entry = FoodEntry(
        food_id=food_id,
        amount_g=p.get("amount_g", 100.0),
        preparation=p.get("preparation", "cooked"),
    )
    context.user_data[KEY_FOOD_LIST].append(entry)
    context.user_data.pop(KEY_PENDING, None)

    food_name = p.get("food_name", food_id.replace("_", " ").title())
    count = len(context.user_data[KEY_FOOD_LIST])

    await query.edit_message_text(
        f"✅ Added: <b>{food_name}</b>\n\n"
        f"Total items: {count}\n\n"
        "Send another food, or type /done to analyse.",
        parse_mode=ParseMode.HTML,
    )
    return IDLE


async def cb_change_amount(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()
    await query.edit_message_text(
        "✏️ Enter the new amount (e.g. <code>250g</code> or <code>1 cup</code>):",
        parse_mode=ParseMode.HTML,
    )
    return ENTERING_AMOUNT


async def cb_toggle_prep(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()
    p = context.user_data.get(KEY_PENDING, {})
    p["preparation"] = "raw" if p.get("preparation") == "cooked" else "cooked"
    context.user_data[KEY_PENDING] = p

    food_name = p.get("food_name", p.get("food_id", "?"))
    food_id = p.get("food_id", "")
    unit = "ml" if any(k in food_id for k in ("oil", "milk", "tea", "coffee", "wine", "kefir", "kombucha")) else "g"
    prep_display = "raw" if p.get("preparation") == "raw" else "cooked/processed"

    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("✅ Yes", callback_data="confirm_item"),
            InlineKeyboardButton("✏️ Change amount", callback_data="change_amount"),
        ],
        [
            InlineKeyboardButton("🔄 Toggle raw/cooked", callback_data="toggle_prep"),
            InlineKeyboardButton("❌ Cancel this item",  callback_data="cancel_item"),
        ],
    ])
    await query.edit_message_text(
        f"📌 <b>{food_name}</b> — {p.get('amount_g', 100):.0f}{unit} (<b>{prep_display}</b>)\n\nIs this correct?",
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard,
    )
    return CONFIRMING_ITEM


async def cb_cancel_item(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()
    context.user_data.pop(KEY_PENDING, None)
    await query.edit_message_text("❌ Item cancelled. Send another food item.")
    return IDLE


# ── Callbacks: confirm / cancel full list ────────────────────────────────────

async def cb_confirm_list(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()

    food_list: list[FoodEntry] = context.user_data.get(KEY_FOOD_LIST, [])
    if not food_list:
        await query.edit_message_text("No foods to analyse!")
        return IDLE

    await query.edit_message_text("⏳ Analysing your meal… (this takes a moment)")

    try:
        result = analyse(food_list)
    except Exception as exc:
        logger.exception("Analysis error: %s", exc)
        await query.message.reply_text(
            f"⚠️ Analysis failed: {exc}\nPlease try again or type /clear to restart."
        )
        return IDLE

    report = _format_report(result, food_list)

    # Telegram HTML message length limit is ~4096 chars; split if needed
    max_len = 4000
    chunks = [report[i:i+max_len] for i in range(0, len(report), max_len)]
    for chunk in chunks:
        await query.message.reply_html(chunk)

    # Reset for a new session
    context.user_data[KEY_FOOD_LIST] = []
    await query.message.reply_text(
        "✅ Analysis complete! Start a new meal with /start, or just send more foods."
    )
    return IDLE


async def cb_add_more(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()
    await query.edit_message_text("➕ Okay! Send me another food item.")
    return IDLE


async def cb_clear_list(update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
    query = update.callback_query
    await query.answer()
    context.user_data.clear()
    context.user_data[KEY_FOOD_LIST] = []
    await query.edit_message_text("🗑 Cleared! Send a food item to start fresh.")
    return IDLE


# ── Fallback: unknown command ──────────────────────────────────────────────────

async def handle_unknown(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "I didn't understand that. Try sending a food name like <code>yogurt 200g</code>, "
        "or type /start for help.",
        parse_mode=ParseMode.HTML,
    )


# ── Application setup ─────────────────────────────────────────────────────────

def build_app() -> Application:
    if not config.TELEGRAM_TOKEN:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is not set. "
            "Create a .env file with TELEGRAM_BOT_TOKEN=your_token "
            "or export the environment variable."
        )

    app = Application.builder().token(config.TELEGRAM_TOKEN).build()

    conv = ConversationHandler(
        entry_points=[
            CommandHandler("start", cmd_start),
            MessageHandler(filters.TEXT & ~filters.COMMAND, handle_food_input),
        ],
        states={
            IDLE: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, handle_food_input),
                CommandHandler("done",  cmd_done),
                CommandHandler("list",  cmd_list),
                CommandHandler("clear", cmd_clear),
                CommandHandler("start", cmd_start),
            ],
            PICKING_MATCH: [
                CallbackQueryHandler(cb_pick_match, pattern=r"^pick"),
            ],
            CLARIFYING: [
                CallbackQueryHandler(cb_clarify, pattern=r"^clarify"),
            ],
            ENTERING_AMOUNT: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, handle_amount_input),
            ],
            CONFIRMING_ITEM: [
                CallbackQueryHandler(cb_confirm_item,  pattern="^confirm_item$"),
                CallbackQueryHandler(cb_change_amount, pattern="^change_amount$"),
                CallbackQueryHandler(cb_toggle_prep,   pattern="^toggle_prep$"),
                CallbackQueryHandler(cb_cancel_item,   pattern="^cancel_item$"),
            ],
            CONFIRMING_LIST: [
                CallbackQueryHandler(cb_confirm_list, pattern="^confirm_list$"),
                CallbackQueryHandler(cb_add_more,     pattern="^add_more$"),
                CallbackQueryHandler(cb_clear_list,   pattern="^clear_list$"),
            ],
        },
        fallbacks=[
            CommandHandler("start", cmd_start),
            CommandHandler("clear", cmd_clear),
        ],
        allow_reentry=True,
        per_message=False,
    )

    app.add_handler(conv)
    app.add_handler(CommandHandler("about", cmd_about))
    app.add_handler(CommandHandler("list",  cmd_list))
    app.add_handler(MessageHandler(filters.COMMAND, handle_unknown))

    return app


def main() -> None:
    app = build_app()

    # Register bot commands (shows in Telegram menu)
    async def post_init(application: Application) -> None:
        await application.bot.set_my_commands([
            BotCommand("start", "Start or restart the bot"),
            BotCommand("done",  "Finish adding foods and run analysis"),
            BotCommand("list",  "Show your current food list"),
            BotCommand("clear", "Clear the food list and start over"),
            BotCommand("about", "Scientific background and citations"),
        ])

    app.post_init = post_init

    logger.info("MicrobiomeBot starting…")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
