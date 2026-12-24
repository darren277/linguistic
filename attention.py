"""Small, deterministic reference grammar for the conversational adapter."""
import re

from comprehend import budget, clarify, mentions, term_pattern

CORRECTION = re.compile(r"^(?:no,?\s+)?(?:actually|correction|i meant|i mean)[:,]?\s+(?:i meant )?", re.I)
SWITCH = re.compile(r"^(?:what about|how about|switch to|now|let's discuss)[:,]?\s+", re.I)
BACK = re.compile(r"(?:go )?back to (.+)|(?:what about )?the (?:other|previous) (machine|problem|one)", re.I)
FIELDS = ("entity", "effect", "profile_id")


def topic(focus):
    return {k: focus[k] for k in ("entity", "effect", "profile_id", "sources", "incident_id",
                                   "observation_id", "plan_id", "semantic", "simulate",
                                   "findings", "finding_sources", "tried") if k in focus}


def recent(focus):
    return [t for t in (topic(focus), focus.get("previous")) if t and t.get("incident_id")]


def remember(old, new):
    # Never recursively nest topics or restore a budget when changing focus.
    if new.get("profile_id"):
        for prior in recent(old):
            if prior["profile_id"] != new["profile_id"]:
                new["previous"] = prior
                break
    return new


def label(row):
    p = row["profile"]
    return f"{p['entity']} ({p['explain']['effect']})"


def focused(chosen):
    return dict(status="focused", entity=chosen["entity"], effect=chosen["effect"],
                incident_id=chosen["incident_id"],
                inherited={k: chosen["sources"][k] for k in FIELDS}), chosen.copy()


def select(text, focus, profiles, key, correcting):
    """Return a clarification or focus change. Leave full questions to draft."""
    if not focus.get("profile_id") and not focus.get("choices"):
        return None
    rows = {r["id"]: r for r in profiles}
    prior = recent(focus)
    choices = focus.get("choices", [])
    back = BACK.fullmatch(text)
    if back and choices and not back[1]:
        return clarify(focus["clarification"]), focus
    if back:
        options = [t for t in prior if t["profile_id"] in rows]
        if back[1]:
            options = [t for t in options if any(term_pattern(s).fullmatch(back[1])
                       for s in (t["entity"], t["effect"]))]
        else:
            options = [t for t in options if t["profile_id"] != focus.get("profile_id")
                       and (back[2].lower() != "machine" or t["entity"] != focus.get("entity"))]
        if len(options) == 1:
            return focused(options[0])
        if options:
            reply, pending = disambiguate([rows[t["profile_id"]] for t in options], focus, key, True)
            pending["returning"] = True
            return reply, pending
        return clarify("Which recent machine and condition do you mean?"), {}

    phrase = SWITCH.sub("", text).strip()
    entities, effects = set(), set()
    for row in profiles:
        p = row["profile"]
        if any(mentions(phrase, s) for s in (p["entity"], *p.get("entity_aliases", []))):
            entities.add(p["entity"])
        if any(mentions(phrase, s) for s in (p["explain"]["effect"], *p["aliases"])):
            effects.add(p["explain"]["effect"])
    if not entities and not effects:
        if choices and (re.fullmatch(r"(?:it|that one|that machine|the other one)", phrase, re.I)
                        or budget(text) is not None):
            return clarify(focus["clarification"]), focus
        return None

    candidates = [r for r in profiles if (not entities or r["profile"]["entity"] in entities)
                  and (not effects or r["profile"]["explain"]["effect"] in effects)]
    if len(entities) > 1 or len(effects) > 1:
        return disambiguate(candidates, focus, key, bool(effects))
    # Only accept complete short references. Never strip unexplained words,
    # negation, unknown machine numbers or constraints from a full request.
    residual = phrase
    terms = []
    for r in candidates:
        p = r["profile"]
        terms.extend([p["entity"], *p.get("entity_aliases", []), p["explain"]["effect"], *p["aliases"]])
    for term in sorted(set(terms), key=len, reverse=True):
        residual = term_pattern(term).sub(" ", residual)
    if not re.fullmatch(r"(?:\s|,|\b(?:it|is|has|on|the)\b)*", residual, re.I):
        return None
    if choices and not (entities and effects):
        narrowed = [r for r in candidates if r["id"] in choices]
        if narrowed:
            candidates = narrowed
        elif not entities:
            return clarify(focus["clarification"]), focus
    if not entities and not choices and focus.get("entity"):
        candidates = [r for r in candidates if r["profile"]["entity"] == focus["entity"]]
    if len(candidates) != 1:
        return disambiguate(candidates, focus, key, bool(effects))
    row, = candidates
    p = row["profile"]
    if focus.get("returning") and row["id"] in choices and not correcting:
        return focused(next(t for t in prior if t["profile_id"] == row["id"]))
    if not effects and correcting and focus.get("effect") == p["explain"]["effect"]:
        sources = {**dict.fromkeys(FIELDS, key), "effect": focus["sources"]["effect"]}
    elif not effects and not (choices and row["id"] in choices and focus.get("choice_effect")):
        return disambiguate(candidates, focus, key, bool(effects))
    else:
        sources = dict.fromkeys(FIELDS, key)
        if not effects:
            sources["effect"] = focus["choice_id"]
    if not entities:
        sources["entity"] = focus.get("choice_id") or focus.get("sources", {}).get("entity", key)
    new = dict(profile_id=row["id"], entity=p["entity"], effect=p["explain"]["effect"],
               sources=sources, awaiting_budget=True)
    if correcting and focus.get("observation_id"):
        new["corrects"] = focus["observation_id"]
    if new.get("corrects") and row["id"] == focus.get("profile_id"):
        new["incident_id"] = focus["incident_id"]
    return clarify(f"What is the budget for {label(row)}?"), new


def disambiguate(rows, focus, key, effect_named):
    labels = sorted(set(map(label, rows)))
    if not labels or len(labels) != len(rows):
        return clarify("Please specify a single unambiguous machine and condition."), {}
    question = "Which problem do you mean? " + " or ".join(labels) + "?"
    return {**clarify(question), "choices": labels}, {
        **focus, "returning": False, "choices": [r["id"] for r in rows], "choice_id": key, "choice_effect": effect_named}
