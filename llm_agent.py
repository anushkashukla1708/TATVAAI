"""
Tatva LLM layer: Qwen (served locally by Ollama) + Pydantic.

What the LLM does, and what it does NOT do
------------------------------------------
LLM (Qwen)                               Deterministic code (kept on purpose)
 1. Extraction: OCR text -> NutritionFacts   - the 0-100 scores (tatva_engine.py)
 2. Agent: decides which tools to call       - the Random Forest Nutri-Score (ml_bridge.py)
 3. Narrative: plain-language explanation    - the cancer / reproductive risk levels
 4. Chat: answers follow-up questions        - the final verdict headline
Safety-critical numbers and levels never come from the LLM: it can only read, call tools and explain.

Pydantic validates every structured reply. If a reply is invalid, the error text is sent back to the
model and it retries; after that the app falls back to the old rule-based path, so nothing crashes.

Setup (once):
    1. Install Ollama from https://ollama.com/download
    2. ollama pull qwen2.5:3b          (about 2 GB; use qwen2.5:7b if your laptop has 16 GB RAM)
    3. pip install ollama pydantic
Change the model without editing code:   set TATVA_LLM=qwen2.5:7b
"""

import json
import os
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError, model_validator

MODEL = os.getenv("TATVA_LLM", "qwen2.5:3b")
HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
TIMEOUT_S = 300          # CPU laptops are slow; the first call also loads the model
MAX_AGENT_STEPS = 5
MAX_RETRIES = 2

Level = Literal["Low", "Moderate", "High"]


class LLMError(Exception):
    """Anything that goes wrong with the LLM layer. The app catches it and falls back."""


# ====================================================================== schemas

class NutritionFacts(BaseModel):
    """Per-serving values read from a label. Field limits catch OCR slips."""
    serving_size: float = Field(default=0, ge=0, le=2000, description="Serving size in grams")
    calories: float = Field(default=0, ge=0, le=2000, description="kcal per serving")
    protein: float = Field(default=0, ge=0, le=200, description="g per serving")
    carbs: float = Field(default=0, ge=0, le=300, description="g per serving")
    sugar: float = Field(default=0, ge=0, le=300, description="total sugars, g per serving")
    added_sugar: float = Field(default=0, ge=0, le=300, description="added sugars, g per serving")
    fat: float = Field(default=0, ge=0, le=200, description="total fat, g per serving")
    saturated_fat: float = Field(default=0, ge=0, le=200, description="g per serving")
    trans_fat: float = Field(default=0, ge=0, le=50, description="g per serving")
    sodium: float = Field(default=0, ge=0, le=10000, description="mg per serving")
    fiber: float = Field(default=0, ge=0, le=100, description="dietary fibre, g per serving")
    ingredients: str = Field(default="", max_length=3000, description="ingredients list text, or empty")

    @model_validator(mode="after")
    def consistent(self):
        eps = 0.6
        if self.sugar > self.carbs + eps:
            raise ValueError("sugar cannot be more than carbs; re-read both rows")
        if self.added_sugar > self.sugar + eps:
            raise ValueError("added_sugar cannot be more than sugar; re-read both rows")
        if self.saturated_fat > self.fat + eps:
            raise ValueError("saturated_fat cannot be more than fat; re-read both rows")
        if self.trans_fat > self.fat + eps:
            raise ValueError("trans_fat cannot be more than fat; re-read both rows")
        return self

    def to_app_dict(self):
        d = self.model_dump()
        d.pop("ingredients")
        return d


class Narrative(BaseModel):
    """What the LLM writes. Numbers in it must come from the tool results."""
    summary: str = Field(min_length=20, max_length=500, description="2-3 plain sentences")
    good_points: list[str] = Field(default_factory=list, max_length=3)
    watch_points: list[str] = Field(default_factory=list, max_length=3)
    serving_tip: str = Field(default="", max_length=250, description="one practical portion or pairing tip")


class AgentReport(BaseModel):
    """Final object the UI shows. Scores and levels are copied from tools, never from LLM text."""
    headline: str
    goal_scores: dict[str, int]
    nutriscore_grade: Optional[str] = None
    nutriscore_confidence: Optional[float] = None
    cancer_level: Level
    reproductive_level: Level
    risks: list[str] = Field(default_factory=list)
    narrative: Narrative
    trace: list[str] = Field(default_factory=list, description="which tools ran, and who called them")
    model: str = MODEL
    language: str = "English"


# ====================================================================== client + status

def _client():
    try:
        from ollama import Client
    except ImportError as e:
        raise LLMError("The 'ollama' Python package is missing. Run: pip install ollama") from e
    return Client(host=HOST, timeout=TIMEOUT_S)


def status():
    """Is Ollama running and is the model pulled? Never raises."""
    try:
        client = _client()
        listing = client.list()
        names = [getattr(m, "model", None) or getattr(m, "name", "") for m in listing.models]
        ready = any(n == MODEL or n == f"{MODEL}:latest" for n in names)
        if ready:
            return {"available": True, "model": MODEL, "message": f"Qwen ready ({MODEL})"}
        return {"available": False, "model": MODEL,
                "message": f"Ollama is running but '{MODEL}' is not downloaded. Run: ollama pull {MODEL}"}
    except LLMError as e:
        return {"available": False, "model": MODEL, "message": str(e)}
    except Exception:
        return {"available": False, "model": MODEL,
                "message": "Ollama is not running. Install it from ollama.com and start it."}


def _chat(**kwargs):
    try:
        return _client().chat(model=MODEL, **kwargs)
    except LLMError:
        raise
    except Exception as e:
        raise LLMError(f"Ollama call failed: {e}") from e


def _structured(model_cls, system, user, temperature=0.0):
    """Ask for JSON in the shape of a Pydantic model; validate; on failure show the model its error and retry."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    last_error = ""
    for _ in range(MAX_RETRIES + 1):
        resp = _chat(messages=messages, format=model_cls.model_json_schema(),
                     options={"temperature": temperature})
        raw = resp.message.content or ""
        try:
            return model_cls.model_validate_json(raw)
        except (ValidationError, ValueError) as e:
            last_error = str(e)
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content":
                             "That JSON was rejected:\n" + last_error[:600] +
                             "\nFix it and return only corrected JSON that matches the schema."})
    raise LLMError(f"Qwen could not produce valid {model_cls.__name__} JSON: {last_error[:200]}")


# ====================================================================== 1. extraction

EXTRACT_SYSTEM = """You read OCR text from the back of a packaged food item and return the nutrition facts as JSON.
Rules:
- Return values PER SERVING. Labels often print two columns, 'Per 100 g' and 'Per Serve': use the per-serve column.
  If only per 100 g exists, convert with the serving size. If no serving size exists either, set serving_size to 100.
- calories are kcal (never kJ). sodium is in mg (convert g to mg). 'Trace', '<1' or a missing row means 0.
- Do NOT invent numbers. OCR can swap digits: prefer values consistent with each other
  (sugars <= carbohydrates, saturated fat <= total fat).
- Do not use monounsaturated, polyunsaturated, omega or cholesterol rows for fat.
- ingredients: copy the ingredients list if it is in the text, otherwise an empty string."""


def extract_facts(ocr_text: str) -> NutritionFacts:
    if not (ocr_text or "").strip():
        raise LLMError("No text to read.")
    return _structured(NutritionFacts, EXTRACT_SYSTEM, "OCR text:\n" + ocr_text[:6000])


# ====================================================================== 2. agent with tools

TOOLS = [
    {"type": "function", "function": {
        "name": "goal_scores",
        "description": "Get the 0-100 scores for muscle gain, weight loss and everyday health for the scanned snack.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "nutriscore_prediction",
        "description": "Get the Nutri-Score grade (A to E) predicted by Tatva's trained Random Forest model.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "health_risk_screen",
        "description": "Screen the snack's ingredients and nutrients for cancer-related and reproductive-health risk indicators.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
]

AGENT_SYSTEM = """You are Tatva, an assistant that checks packaged-food labels.
You have three tools about the snack the user just scanned: goal_scores, nutriscore_prediction and health_risk_screen.
Call ALL THREE tools before you answer. They take no arguments. After the tool results arrive, reply with one short
sentence saying you have the results. Never make up scores."""


class _Run:
    """One scan's tools. Heavy analysis runs once and is shared by the three tools."""

    def __init__(self, nutrition: dict, ingredients: str):
        self.nutrition = nutrition
        self.ingredients = ingredients
        self._analysis = None

    @property
    def analysis(self):
        if self._analysis is None:
            from tatva_engine import analyze
            self._analysis = analyze(self.nutrition, self.ingredients)
        return self._analysis

    def goal_scores(self):
        s = self.analysis["scores"]
        return {"muscle_gain": s["muscle_gain"], "weight_loss": s["fat_loss"], "everyday_health": s["overall"]}

    def nutriscore_prediction(self):
        ml = self.analysis.get("ml", {})
        if not ml.get("available"):
            return {"available": False, "reason": ml.get("reason", "model not available")}
        return {"available": True, "grade": ml["grade"], "confidence_percent": ml["confidence"]}

    def health_risk_screen(self):
        f = self.analysis["final"]
        return {"cancer_level": f["cancer"], "reproductive_level": f["reproductive"], "reasons": f["risks"][:5]}


def _narrate(run: _Run, tool_results: dict, language: str) -> Narrative:
    final = run.analysis["final"]
    facts = {
        "verdict": final["headline"],
        "tool_results": tool_results,
        "nutrition_per_serving": run.nutrition,
    }
    style = ("Write in simple Hinglish (Hindi words in English letters, mixed with English), friendly and short."
             if language.lower().startswith("hing") else "Write in simple, friendly English.")
    system = (
        "You are Tatva, a nutrition-label assistant. Explain the result to a shopper.\n"
        f"{style}\n"
        "Rules: use ONLY the facts given, copy numbers exactly, never change a score or risk level, "
        "never diagnose a disease or say a food 'causes' cancer or infertility (say 'linked to higher risk'), "
        "no medical advice. Keep every point under 20 words."
    )
    return _structured(Narrative, system, "Facts:\n" + json.dumps(facts, ensure_ascii=False), temperature=0.2)


def run_agent(nutrition: dict, ingredients: str = "", language: str = "English", label_text: str = "") -> AgentReport:
    """Let Qwen call the three tools, then have it explain the result. Raises LLMError if Qwen is unusable.

    label_text is the raw OCR text: it is only searched by the risk screen, never shown to the model.
    """
    run = _Run(nutrition, f"{label_text}\n{ingredients}")
    registry = {
        "goal_scores": run.goal_scores,
        "nutriscore_prediction": run.nutriscore_prediction,
        "health_risk_screen": run.health_risk_screen,
    }
    user = ("Scanned snack, per serving: " + json.dumps(nutrition) +
            ". Ingredients: " + (ingredients.strip()[:600] or "not provided") + ". Check this snack.")
    messages = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": user}]

    results, trace = {}, []
    for _ in range(MAX_AGENT_STEPS):
        resp = _chat(messages=messages, tools=TOOLS, options={"temperature": 0})
        msg = resp.message
        messages.append(msg)
        calls = getattr(msg, "tool_calls", None) or []
        if not calls:
            break
        for call in calls:
            name = call.function.name
            fn = registry.get(name)
            if fn is None:
                out = {"error": f"unknown tool '{name}'"}
            else:
                out = fn()
                if name not in results:
                    results[name] = out
                    trace.append(f"{name}: called by Qwen")
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(out)})

    # a small model sometimes skips a tool; run it ourselves so the report is always complete
    for name, fn in registry.items():
        if name not in results:
            results[name] = fn()
            trace.append(f"{name}: run by Tatva (Qwen skipped it)")

    narrative = _narrate(run, results, language)

    risk = results["health_risk_screen"]
    ns = results["nutriscore_prediction"]
    return AgentReport(
        headline=run.analysis["final"]["headline"],
        goal_scores=results["goal_scores"],
        nutriscore_grade=ns.get("grade"),
        nutriscore_confidence=ns.get("confidence_percent"),
        cancer_level=risk["cancer_level"],
        reproductive_level=risk["reproductive_level"],
        risks=risk["reasons"],
        narrative=narrative,
        trace=trace,
        model=MODEL,
        language=language,
    )


# ====================================================================== 3. chat

CHAT_SYSTEM = """You are Tatva, a friendly nutrition-label assistant. The user scanned a snack and you have its report below.
Answer questions using ONLY this report. If the answer is not in it, say you cannot tell from the label.
Rules: never diagnose, never say a food causes cancer or infertility (say 'linked to higher risk in research'),
no medical advice (suggest a doctor or dietitian for health conditions), keep answers under 100 words.
{style}

REPORT:
{report}"""


def answer(report: AgentReport, history: list, question: str) -> str:
    style = ("Reply in simple Hinglish." if report.language.lower().startswith("hing")
             else "Reply in simple English.")
    system = CHAT_SYSTEM.format(style=style, report=report.model_dump_json(exclude={"trace"}))
    messages = [{"role": "system", "content": system}]
    for turn in history[-6:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": question})
    resp = _chat(messages=messages, options={"temperature": 0.3})
    text = (resp.message.content or "").strip()
    if not text:
        raise LLMError("Qwen returned an empty answer.")
    return text