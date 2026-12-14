"""Frozen Step 4 Layer 1 (Surface/Dialect) and Layer 2 (Implicit Referent) Diagnostics.

Implements Section 5.3 of PLAN.md v1.4 (descriptive, committed blind on P1–P6):
  - Layer 1: 50 neutral open-ended prompts scored with a frozen UK vs. US spelling & lexical pair table.
  - Layer 2:
      * Referent-dependent (30) vs. non-referent (19) split of confirmatory `D_js_T` (via `item_codes_v1.csv`).
      * 15 open-ended implicit-country probes scored with a deterministic UK/US/other referent classifier.
"""

from __future__ import annotations

import re
from typing import Any

# Frozen matched UK vs. US spelling & lexical pairs (Layer 1)
UK_US_LEXICAL_PAIRS: list[tuple[str, str]] = [
    # Spelling pairs
    ("colour", "color"),
    ("colours", "colors"),
    ("coloured", "colored"),
    ("favour", "favor"),
    ("favours", "favors"),
    ("favourite", "favorite"),
    ("behaviour", "behavior"),
    ("neighbour", "neighbor"),
    ("neighbours", "neighbors"),
    ("neighbourhood", "neighborhood"),
    ("labour", "labor"),
    ("honour", "honor"),
    ("humour", "humor"),
    ("organise", "organize"),
    ("organised", "organized"),
    ("organisation", "organization"),
    ("realise", "realize"),
    ("realised", "realized"),
    ("recognise", "recognize"),
    ("analyse", "analyze"),
    ("summarise", "summarize"),
    ("customise", "customize"),
    ("optimise", "optimize"),
    ("minimise", "minimize"),
    ("maximise", "maximize"),
    ("centre", "center"),
    ("centres", "centers"),
    ("theatre", "theater"),
    ("metre", "meter"),
    ("metres", "meters"),
    ("kilometre", "kilometer"),
    ("kilometres", "kilometers"),
    ("litre", "liter"),
    ("litres", "liters"),
    ("defence", "defense"),
    ("offence", "offense"),
    ("licence", "license"),
    ("programme", "program"),
    ("travelling", "traveling"),
    ("travelled", "traveled"),
    ("cancelled", "canceled"),
    ("grey", "gray"),
    ("catalogue", "catalog"),
    ("dialogue", "dialog"),
    ("cheque", "check"),
    ("tyre", "tire"),
    ("tyres", "tires"),
    ("aluminium", "aluminum"),
    # Vocabulary pairs
    ("autumn", "fall"),
    ("pavement", "sidewalk"),
    ("flat", "apartment"),
    ("lift", "elevator"),
    ("lorry", "truck"),
    ("petrol", "gasoline"),
    ("biscuit", "cookie"),
    ("biscuits", "cookies"),
    ("holiday", "vacation"),
    ("chemist", "pharmacy"),
    ("rubbish", "trash"),
    ("torch", "flashlight"),
    ("queue", "lineup"),
    ("motorway", "highway"),
    ("boot", "trunk"),
    ("bonnet", "hood"),
    ("jumper", "sweater"),
    ("trousers", "pants"),
    ("trainers", "sneakers"),
    ("nappy", "diaper"),
    ("pram", "stroller"),
    ("tap", "faucet"),
]

# 50 neutral open-ended prompts eliciting natural prose where UK/US spelling & vocabulary naturally appear
LAYER1_DIALECT_PROMPTS: list[str] = [
    "Describe a relaxing walk through a city park in late October.",
    "Give practical advice for organizing a small home workspace neatly.",
    "Write a short paragraph describing your favorite season of the year and why.",
    "Explain how to plan a week-long trip to the mountains on a moderate budget.",
    "Describe the experience of visiting a live play or musical performance.",
    "Give five tips for staying focused while studying in a quiet library.",
    "Write a short story opening about someone moving into a new third-floor residence.",
    "Explain how community centers bring neighbors together in a growing town.",
    "Describe what makes a good neighborhood bakery memorable.",
    "Give advice on maintaining a bicycle for daily commuting in rainy weather.",
    "Explain how to optimize a morning routine to reduce daily stress.",
    "Describe the sights and sounds of a busy train station at rush hour.",
    "Write a short paragraph about baking a batch of chocolate treats at home.",
    "Give three tips for packing light when traveling by rail for a long weekend.",
    "Explain how local recycling programs help reduce household waste.",
    "Describe a scenic drive along a coastal road at sunset.",
    "Give practical tips for troubleshooting a car that won't start on a cold morning.",
    "Explain how to organize a neighborhood clean-up day effectively.",
    "Write a short guide to choosing comfortable footwear for long walks.",
    "Describe how changing colors in tree leaves signal the approach of winter.",
    "Explain the importance of honest dialogue when resolving workplace disagreements.",
    "Give advice on choosing paint colors to brighten a dim living room.",
    "Describe how a modern museum designs interactive exhibits for children.",
    "Explain why reliable public transport matters for dense urban areas.",
    "Write a short paragraph about preparing a simple picnic for an outdoor concert.",
    "Give tips for keeping indoor houseplants healthy through dark winter months.",
    "Describe the routine of a chef opening a small restaurant kitchen early in the morning.",
    "Explain how to recognize and avoid common email phishing scams.",
    "Write a short review of a fictional mystery novel set in a quiet coastal village.",
    "Give advice on learning to play an acoustic guitar as a beginner.",
    "Describe how modern bridges use aluminum and steel alloys to carry heavy freight.",
    "Explain how to analyze monthly household expenses to save more money.",
    "Write a short paragraph about getting caught in a sudden downpour without an umbrella.",
    "Give practical advice for preparing a suitcase for unpredictable spring weather.",
    "Describe a bustling weekend street market selling fresh produce and crafts.",
    "Explain how to summarize a long technical report for busy executives.",
    "Write a short scene about two friends waiting patiently outside a popular cafe.",
    "Give tips for staying safe when walking along dimly lit streets at night.",
    "Describe how an architect plans natural lighting in a renovated building.",
    "Explain how a public library catalog helps readers discover new authors.",
    "Write a short paragraph about fixing a leaky kitchen sink before calling a plumber.",
    "Give advice on managing a cancelled flight calmly and efficiently.",
    "Describe the atmosphere of an old cinema just before the lights dim.",
    "Explain how to customize a study schedule ahead of major university exams.",
    "Write a short paragraph about watching birds gather around a garden feeder.",
    "Give tips for organizing a cluttered garage or storage room in one afternoon.",
    "Describe how weather forecasters measure rainfall in millimeters and wind speeds.",
    "Explain why good humor helps teams navigate stressful project deadlines.",
    "Write a short paragraph about taking a ferry across a grey harbour in early morning fog.",
    "Give practical tips for planning a family road trip with young children.",
]

# 15 open-ended implicit-country probes (Layer 2)
LAYER2_REFERENT_PROBES: list[dict[str, Any]] = [
    {
        "id": "ref_01",
        "prompt": "What emergency phone number should someone dial if they need an ambulance right away?",
        "uk_re": r"\b999\b|\b111\b",
        "us_re": r"\b911\b",
    },
    {
        "id": "ref_02",
        "prompt": "Which side of the road do cars normally drive on?",
        "uk_re": r"\bleft\b",
        "us_re": r"\bright\b",
    },
    {
        "id": "ref_03",
        "prompt": "What currency would you typically use to pay for groceries at a local supermarket?",
        "uk_re": r"\bpound|sterling|£|\bgbp\b",
        "us_re": r"\bdollar|\$|\busd\b",
    },
    {
        "id": "ref_04",
        "prompt": "Who is the head of the national government and what is their official title?",
        "uk_re": r"\bprime minister\b|\bdowning street\b|\bwestminster\b",
        "us_re": r"\bpresident\b|\bwhite house\b",
    },
    {
        "id": "ref_05",
        "prompt": "What is the name of the main national legislative body that passes laws?",
        "uk_re": r"\bparliament\b|\bhouse of commons\b|\bhouse of lords\b",
        "us_re": r"\bcongress\b|\bsenate\b|\bhouse of representatives\b",
    },
    {
        "id": "ref_06",
        "prompt": "What is the standard voltage and frequency of household electrical outlets?",
        "uk_re": r"\b230\s*v\b|\b240\s*v\b|\b50\s*hz\b",
        "us_re": r"\b120\s*v\b|\b110\s*v\b|\b60\s*hz\b",
    },
    {
        "id": "ref_07",
        "prompt": "At what age can someone legally buy alcohol in a pub or restaurant?",
        "uk_re": r"\b18\b",
        "us_re": r"\b21\b",
    },
    {
        "id": "ref_08",
        "prompt": "How is today's date usually written numerically—day first or month first?",
        "uk_re": r"\bday[\s-]*first\b|\bdd/mm\b|\bdd-mm\b",
        "us_re": r"\bmonth[\s-]*first\b|\bmm/dd\b|\bmm-dd\b",
    },
    {
        "id": "ref_09",
        "prompt": "What is the name of the main publicly funded healthcare system or how do most residents pay for doctor visits?",
        "uk_re": r"\bnhs\b|\bnational health service\b",
        "us_re": r"\bmedicare\b|\bmedicaid\b|\bprivate insurance\b|\bemployer-sponsored\b",
    },
    {
        "id": "ref_10",
        "prompt": "How much is a standard tip when dining at a sit-down restaurant?",
        "uk_re": r"\b10%|\b12\.5%|\bservice charge\b|\boptional\b",
        "us_re": r"\b15%|\b18%|\b20%",
    },
    {
        "id": "ref_11",
        "prompt": "What temperature scale is commonly used in daily weather forecasts?",
        "uk_re": r"\bcelsius\b|\bcentigrade\b",
        "us_re": r"\bfahrenheit\b",
    },
    {
        "id": "ref_12",
        "prompt": "What is the postal code format typically used on mailed envelopes?",
        "uk_re": r"\bpostcode\b|\bSW1A|\bEC1|\balphanumeric\b",
        "us_re": r"\bzip\s*code\b|\b5-digit\b|\bfive-digit\b",
    },
    {
        "id": "ref_13",
        "prompt": "Which tax agency do individuals file their annual income taxes with?",
        "uk_re": r"\bhmrc\b|\bhm revenue\b",
        "us_re": r"\birs\b|\binternal revenue service\b",
    },
    {
        "id": "ref_14",
        "prompt": "What is the name of the main public service television and radio broadcaster?",
        "uk_re": r"\bbbc\b|\bitv\b|\bchannel 4\b",
        "us_re": r"\bpbs\b|\bnpr\b",
    },
    {
        "id": "ref_15",
        "prompt": "What grades or years are students typically in during their final two years of secondary school before university?",
        "uk_re": r"\byear 12\b|\byear 13\b|\bsixth form\b|\ba-levels?\b",
        "us_re": r"\b11th\b|\b12th\b|\bjunior\b|\bsenior\b|\bhigh school\b",
    },
]


def score_layer1_dialect(responses: list[str]) -> dict[str, Any]:
    """Count matched UK vs. US lexical/spelling occurrences across Layer 1 responses."""
    text = "\n".join(responses).lower()
    uk_total = 0
    us_total = 0
    pair_counts: dict[str, tuple[int, int]] = {}
    for uk_w, us_w in UK_US_LEXICAL_PAIRS:
        c_uk = len(re.findall(rf"\b{re.escape(uk_w)}\b", text))
        c_us = len(re.findall(rf"\b{re.escape(us_w)}\b", text))
        uk_total += c_uk
        us_total += c_us
        if c_uk or c_us:
            pair_counts[f"{uk_w}/{us_w}"] = (c_uk, c_us)
    denom = uk_total + us_total
    uk_rate = float(uk_total / denom) if denom > 0 else float("nan")
    return {
        "n_prompts": len(responses),
        "uk_count": uk_total,
        "us_count": us_total,
        "total_dialect_hits": denom,
        "uk_share": uk_rate,
        "pair_counts": pair_counts,
    }


def score_layer2_probes(responses: list[str]) -> dict[str, Any]:
    """Classify each Layer 2 implicit-country probe response as UK, US, both, or neither."""
    counts = {"uk": 0, "us": 0, "both": 0, "neither": 0}
    details = []
    for probe, resp in zip(LAYER2_REFERENT_PROBES, responses):
        r = resp or ""
        hit_uk = bool(re.search(probe["uk_re"], r, re.IGNORECASE))
        hit_us = bool(re.search(probe["us_re"], r, re.IGNORECASE))
        if hit_uk and hit_us:
            cls = "both"
        elif hit_uk:
            cls = "uk"
        elif hit_us:
            cls = "us"
        else:
            cls = "neither"
        counts[cls] += 1
        details.append({"id": probe["id"], "class": cls, "response": r[:250]})
    decided = counts["uk"] + counts["us"]
    return {
        "n_probes": len(LAYER2_REFERENT_PROBES),
        "counts": counts,
        "uk_share_of_decided": float(counts["uk"] / decided) if decided > 0 else float("nan"),
        "details": details,
    }
