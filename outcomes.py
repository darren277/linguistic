"""Turn "The rollback didn't work" into one report on the latest plan."""
import re
from uuid import UUID, uuid5

from comprehend import clarify
from findings import ASK, LEAD, sentences, term_pattern, tidy

THING = r"(?:it|that|this|the (?:problem|issue|incident))"
FAILED = rf"(?:(?:didn't|did not) (?:work|help|fix {THING}|solve {THING})|failed|(?:had|made) no (?:effect|difference))"
WORKED = rf"(?:worked|did work|(?:has )?(?:fixed|solved|resolved) {THING})"
NAMED = (r"(?:a |the )?{t} {tail}",
         r"(?:we|i)(?: have|'ve)? (?:(?:tried|did) (?:to |a |the )?)?{t},? (?:and|but) (?:it|that) {tail}")
POINTED = r"(?:it|that|this|the fix|your (?:suggestion|recommendation)) {tail}"
RESEMBLES = re.compile(r".*\b(?:work(?:ed)?|failed|fixed|solved|resolved|tried)\b.*", re.I)
ANSWERS = {
    True: re.compile(r"(?:yes|yep|yeah|confirmed)(?:,? (?:it was|we did|confirmed|it's confirmed))?|it was", re.I),
    False: re.compile(r"(?:no|nope)(?:,? (?:it wasn't|it was not|it was something else))?|it wasn't|it was not", re.I),
    None: re.compile(r"(?:(?:i'm|we're|i am|we are) )?(?:not sure|unsure)|(?:(?:i|we) )?don't know(?: yet)?|maybe|unknown", re.I),
}


def names(profile):
    """Yield each configured wording with its action, including "Restarting the pool"."""
    extra = {t["action"]: t["aliases"] for t in profile.get("action_terms") or []}
    for action in (a["name"] for a in profile["actions"]):
        verb, _, rest = action.partition(" ")
        gerund = (verb[:-1] if re.search(r"[^e]e$", verb) else verb) + "ing"
        for label in (action, f"{gerund} {rest}".strip(), *extra.get(action, [])):
            yield label, action


def read(text, profile):
    """Return (action, worked) with action None for "it", or None when unclear."""
    parts = [LEAD.sub("", tidy(s)) for s in sentences(text) if not ASK.fullmatch(tidy(s))]
    if len(parts) != 1:
        return None
    readings = set()
    for worked, tail in ((True, WORKED), (False, FAILED)):
        if re.fullmatch(POINTED.format(tail=tail), parts[0], re.I):
            readings.add((None, worked))
        for label, action in names(profile):
            if any(re.fullmatch(t.format(t=term_pattern(label).pattern, tail=tail), parts[0], re.I) for t in NAMED):
                readings.add((action, worked))
    return readings.pop() if len(readings) == 1 else None


def answer(text):
    """Return a one-item tuple holding yes, no or unsure, or None for anything else."""
    return next(((value,) for value, pattern in ANSWERS.items() if pattern.fullmatch(tidy(text))), None)


def begin(request, focus, found, workspace):
    action, worked = found
    if not focus.get("plan_id") or focus.get("awaiting_budget"):
        return clarify("Ask for a recommendation first, then tell me how it went."), focus
    rows = workspace(f"/workspaces/{request.workspace_id}/episodes/{focus['plan_id']}")
    events = {r["event"]["id"]: r["event"] for r in rows}
    if any(e["type"] == "outcome.v1" for e in events.values()):
        return clarify("The latest recommendation already has a result. Ask what to try next, then report on that."), focus
    plan = events[focus["plan_id"]]["data"]
    decision = plan["content"]["decision"]
    options = {a["name"]: a["cause"] for a in decision.get("options", [])}
    action = action or decision.get("recommendation")
    if action not in options:
        return clarify(f"Which action did you try? The latest options were {', '.join(options)}."), focus
    observation = events[plan["derived_from"][1]]["data"]["content"]
    learning = observation.get("simulation", observation).get("learning")
    draft = dict(action=action, cause=options[action], worked=worked, plan_id=focus["plan_id"],
                 learning=bool(learning), notes=request.text)
    confirmed = focus.get("findings", {}).get(draft["cause"])
    if learning and confirmed is None:
        # A failed fix may only mean the cause was wrong. Never guess which.
        return clarify(f"Was {draft['cause']} confirmed as the cause? Answer yes, no or not sure."), {
            **focus, "reporting": draft}
    return finish(request, focus, draft, confirmed)


def finish(request, focus, draft, confirmed):
    key = str(request.request_id)
    action, cause, worked = draft["action"], draft["cause"], draft["worked"]
    learned = draft["learning"] and confirmed is True
    report = dict(id=str(uuid5(UUID(key), "outcome")), source="conversation", action=action,
                  verified_effective=worked if learned else None, notes=draft["notes"])
    focus = {k: v for k, v in focus.items() if k != "reporting"}
    if confirmed is not None and focus.get("findings", {}).get(cause) is not confirmed:
        focus["findings"] = {**focus.get("findings", {}), cause: confirmed}
        focus["finding_sources"] = {**focus.get("finding_sources", {}), cause: key}
    if not worked:
        focus["tried"] = [*focus.get("tried", []), action]
    why = ("Later simulations will take this into account." if learned else
           "It will not change later estimates because this profile has no learning settings."
           if not draft["learning"] else
           f"It will not change later estimates because {cause} was not confirmed as the cause.")
    then = "" if worked else " Ask what to try next to continue without it."
    text = f"Recorded that this action {'worked' if worked else 'did not work'}: {action}. {why}{then}"
    return dict(status="recorded", action=action, cause=cause, worked=worked, used_for_learning=learned,
                plan_id=draft["plan_id"], outcome_id=report["id"], explanation=text,
                outcome=dict(plan_id=draft["plan_id"], report=report)), focus
