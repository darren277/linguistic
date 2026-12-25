"""Bounded English follow-ups over a revisioned workspace focus."""
import re
from urllib.parse import urlencode

from fastapi import HTTPException

from comprehend import budget, clarify, observation, unsimulated
from attention import CORRECTION, remember, select
from findings import ASK, RESEMBLES, RETRACT, causes, follow_up, mentions, tidy
import interview
import outcomes

HISTORY = re.compile(
    r"(?:have we (?:seen|encountered|had) (?:this|it|this problem|this issue) before|"
    r"(?:show (?:me )?)?(?:the )?history(?: of this problem)?)", re.I)
LIMIT = re.compile(
    r"(?:what if (?:we (?:only )?have |the budget is )?|what about |"
    r"(?:a )?budget(?: of| is|:)? |we (?:only )?have |only |up to )?\$\s*\d+", re.I)

SIMULATE = re.compile(
    r"(?:(?:please|can you|could you|now) )*(?:simulate|run (?:a |the )?simulations?(?: (?:of|on|for|with))?)"
    r"(?: (?:it|this|that|them|these|those|the))?(?: (?:options|actions|choices))?"
    r"(?: first| before (?:you )?(?:recommend(?:ing)?|choos(?:e|ing)|decid(?:e|ing))(?: (?:one|an action))?)?"
    r"(?:,? please)?", re.I)


def resolve(request, state, parse, workspace, chance):
    ws, key = request.workspace_id, str(request.request_id)
    focus = state["focus"]
    if handled := interview.turn(request, focus, workspace, chance):
        return handled
    text = request.text.strip().rstrip("?.!").strip()
    correction = CORRECTION.match(text)
    if correction:
        text = text[correction.end():].strip()
        request = request.model_copy(update={"text": text})
    inherited = {}
    if HISTORY.fullmatch(text):
        if focus.get("choices"):
            return clarify(focus["clarification"]), focus
        if not focus.get("entity") or focus.get("awaiting_budget"):
            return clarify("Which entity and problem do you mean?"), focus
        query = urlencode({k: focus[k] for k in ("entity", "effect")})
        query += "&current=" + focus["incident_id"]
        history = workspace(f"/workspaces/{ws}/incident-history?{query}")
        return dict(status="history", **history, entity=focus["entity"], effect=focus["effect"],
                    inherited={k: focus["sources"][k] for k in ("entity", "effect")},
                    explanation=f"Other matching incidents: {history['other_incidents']}. Total incidents with plans: {history['incidents']}. "
                                f"Plans: {history['plans']}. Reported outcomes: {history['reported_outcomes']}."), focus

    profiles = workspace(f"/workspaces/{ws}/language-profiles")
    if correction and not focus.get("observation_id") and not focus.get("awaiting_budget"):
        return clarify("Which observation are you correcting?"), focus
    current = next((r["profile"] for r in profiles if r["id"] == focus.get("profile_id")), None)
    news, asking = None, False
    reporting = focus.get("reporting")
    focus = {k: v for k, v in focus.items() if k != "reporting"}
    if current and not focus.get("choices"):
        reply = outcomes.answer(text) if reporting else None
        if reply:
            return outcomes.finish(request, focus, reporting, *reply)
        if found := outcomes.read(text, current):
            return outcomes.begin(request, focus, found, workspace)
        asking = bool(focus.get("observation_id") and ASK.fullmatch(tidy(text)))
        news = {} if RETRACT.fullmatch(tidy(text)) else follow_up(text, current)
    selected = select(text, focus, profiles, key, bool(correction)) if news is None else None
    if selected:
        return selected
    simulate = SIMULATE.fullmatch(text) is not None
    if simulate and focus.get("choices"):
        return clarify(focus["clarification"]), focus
    if news is not None or asking or simulate or (LIMIT.fullmatch(text) and budget(text) is not None):
        rows = [r for r in profiles if r["id"] == focus.get("profile_id")]
        if len(rows) != 1:
            return clarify("Please specify the machine, observed condition and budget."), {}
        inherited = {k: focus["sources"][k] for k in ("entity", "effect", "profile_id")}
        findings = {} if news == {} else {**focus.get("findings", {}), **(news or {})}
        finding_sources = {k: key if k in (news or {}) else focus["finding_sources"][k] for k in findings}
        focus = {**focus, "findings": findings, "finding_sources": finding_sources}
        tried = focus.get("tried", [])
        if all(a["name"] in tried for a in rows[0]["profile"]["actions"]):
            return clarify("Every configured action has been tried for this incident."), focus
        amount = budget(text)
        if simulate or asking or news is not None:
            if simulate and not rows[0]["profile"].get("scenario"):
                return unsimulated(focus["entity"]), focus
            amount = focus.get("budget")
            if amount is None:
                return clarify("What is the single spending limit in whole units, for example $100?"), {
                    **focus, "simulate": simulate or focus.get("simulate", False)}
            inherited["budget"] = focus["sources"]["budget"]
        result = observation(request, rows[0], amount, focus.get("semantic"),
                             simulate or focus.get("simulate", False), findings, finding_sources, tried)
        incident = key if focus.get("awaiting_budget") else focus["incident_id"]
    elif current and not focus.get("choices") and "$" not in text and RESEMBLES.fullmatch(tidy(text)):
        return clarify("I could not match that to one ruled-out or confirmed cause. Known causes of "
                       f"{current['explain']['effect']}: {', '.join(causes(current))}."), focus
    elif (current and not focus.get("choices") and "$" not in text and outcomes.RESEMBLES.fullmatch(tidy(text))
          and not any(mentions(text, name) for r in profiles
                      for name in (r["profile"]["entity"], *r["profile"].get("entity_aliases", [])))):
        return clarify("I could not match that to one result. Say that an action worked or didn't work: "
                       f"{', '.join(a['name'] for a in current['actions'])}."), focus
    else:
        focus = {k: v for k, v in focus.items() if k != "tried"}
        result = parse(request, profiles)
        incident = key
        if result["status"] != "ready":
            pending_focus = result.pop("_focus", {})
            if correction and pending_focus and focus.get("observation_id"):
                pending_focus["corrects"] = focus["observation_id"]
            return result, pending_focus

    content = result["observation"]["data"]["content"]
    language = content["language"]
    language.update(conversation_id=request.conversation_id, incident_id=incident, inherited=inherited)
    corrects = focus.get("observation_id") if correction else None
    if focus.get("awaiting_budget") and inherited:
        corrects = focus.get("corrects")
    if corrects:
        language["corrects"] = result["corrects"] = corrects
        if language["profile_id"] == focus.get("profile_id") and focus.get("incident_id"):
            incident = language["incident_id"] = focus["incident_id"]
    result.update(inherited=inherited, incident_id=incident, hypothetical=incident != key and not corrects and news is None and not asking)
    sources = dict.fromkeys(("entity", "effect", "profile_id", "budget"), key)
    return result, dict(entity=content["entity"], effect=content["explain"]["effect"],
                        profile_id=language["profile_id"], semantic=language.get("semantic"),
                        budget=(content.get("simulation") or content["decision"])["budget"],
                        simulate="simulation" in content, sources={**sources, **inherited},
                        findings=content["explain"].get("findings", {}),
                        finding_sources=language.get("finding_sources", {}), tried=focus.get("tried", []),
                        observation_id=key, incident_id=incident)


def converse(request, preview, workspace, parse, follow, chance):
    root = f"/workspaces/{request.workspace_id}/conversations/{request.conversation_id}"
    path = f"{root}/turns/{request.request_id}"
    question = request.model_dump(mode="json")
    state = workspace(root)
    turn = workspace(path)
    if turn:
        if turn["question"] != question:
            raise HTTPException(409, "Changed request")
    else:
        rev = state["revision"]
        if state["pending"] or request.expected_revision not in (None, rev):
            raise HTTPException(409, "Conversation busy or stale revision")
        result, focus = resolve(request, state, parse, workspace, chance)
        focus = remember(state["focus"], focus)
        if result["status"] == "needs_clarification":
            focus = {**focus, "clarification": result["question"], "clarification_id": str(request.request_id)}
        outcome = result.pop("outcome", None)
        if outcome and preview:
            result["status"] = "would_record"
        result.update(revision=rev if preview else rev + 1, conversation_id=request.conversation_id)
        if preview:
            return result
        turn = workspace(path, dict(question=question, revision=rev, result=result, focus=focus,
                                    **({"outcome": outcome} if outcome else {})))
    if preview or not turn["pending"]:
        return turn["result"]
    result = follow(request, turn["result"])
    if result["status"] == "pending":
        return result
    return workspace(path + "/complete", {"result": result})
