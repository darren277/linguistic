"""Interview about one complaint: ask yes/no questions, read the replies, update the odds.

Every answer becomes an observation whose Bayesian network starts from the previous belief, so the saved
beliefs form a chain back to the first message. The next question is always worked out from the latest belief.
"""
import math
import re
from itertools import product
from uuid import NAMESPACE_URL, uuid5

from comprehend import clarify
from findings import mentions, term_pattern

UNSURE = (.1, .9)  # chance of yes between these is asked again
BITS = ("bit 1", "bit 2", "bit 3")
YES = re.compile(r"(?:yes|yeah|yep|yup|y|correct|that's right)", re.I)
NO = re.compile(r"(?:no|nope|nah|n)", re.I)
SKIP = re.compile(r"(?:skip(?: (?:it|this|that|this one|that one))?|pass|unsure|no idea|(?:i'm |i am )?not (?:really )?sure"
                  r"|(?:i )?(?:don't|do not|dunno|can't say)(?: really)?(?: know)?)", re.I)
UNDO = re.compile(r"(?:(?:please )?go back|undo(?: that)?|you misread (?:that|me|it)|you got that wrong"
                  r"|that's (?:wrong|not right|not what i (?:meant|said)))", re.I)
STOP = re.compile(r"(?:stop|finish|that's (?:all|enough)|(?:what's|give me|show me) the result|result)", re.I)
CONFUSED = re.compile(r"(?:(?:sorry|um+|er+|wait|hang on),? )?(?:(?:what|why|how|which|who|huh|pardon|eh|come again|can you|could you|"
                      r"do you mean|does that|is that)\b[^.!?]*\?+|(?:what|huh|pardon|sorry|come again|say (?:that|it) again)"
                      r"|(?:i )?(?:don't|didn't|do not|did not) (?:understand|follow|get it|get that)\b[^.!?]*)[.!? ]*", re.I)
RESTART = re.compile(r"(?:start (?:over|again)|restart|(?:a )?new (?:patient|interview))", re.I)
NEGATED = re.compile(r"(?:\b(?:not|no|never|without|isn't|wasn't|don't|doesn't|didn't|aren't)\s+)(?:[\w']+\s+){0,3}$", re.I)


def plain(text):
    return re.sub(r"\s+", " ", text.replace("’", "'")).strip()


def tidy(text):
    return plain(text).rstrip("?.!, ")


def age(text):
    """One age in years, or None. Never guess from durations or several numbers."""
    text = text.replace("’", "'")
    stated = re.findall(r"\b(\d{1,3})(?:[- ]?(?:years?|yrs?)[- ]old\b| ?y/?o\b|[mf]\b(?! ago)|,? (?:male|female|man|woman|boy|girl|bloke|lady|guy)\b)",
                        text, re.I) + re.findall(
        r"\b(?:i'?m|i am|male|female|man|woman|bloke|s?he'?s|s?he is|is|aged?|age is)[:, ]+(?:an? )?(?:(?:male|female|man|woman|boy|girl|bloke|lady|guy),? )?(\d{1,3})\b"
        r"(?!\s*(?:days?|weeks?|months?|hours?|hrs?|minutes?|mins?|%|kg|st\b|stone|lbs?|years? into|weeks? pregnant))", text, re.I)
    whole = re.fullmatch(r"(\d{1,3})(?: ?(?:years?|yrs?))?", tidy(text), re.I)
    stated += [whole[1]] if whole and not stated else []
    return int(stated[0]) if len(set(stated)) == 1 and int(stated[0]) <= 120 else None


def starts(text, profile):
    text = text.replace("’", "'")
    found = [m for t in profile["terms"] for m in term_pattern(t).finditer(text)]
    return any(not NEGATED.search(text[:m.start()]) for m in found)


# ---- Probability
def network(odds, findings):
    """Exactly one condition is present, so 3 yes/no bits name it and each finding (name, rates, present) hangs from them."""
    code = dict(zip(odds, product((True, False), repeat=3)))
    spare = [bits for bits in product((True, False), repeat=3) if bits not in code.values()]

    def table(values):
        rows = [*((code[c], values[c]) for c in odds), *((bits, 0.) for bits in spare)]
        return {"type": "binary", "parents": list(BITS), "conditional_probabilities": [
            {"when": dict(zip(BITS, bits)), "probability_true": p} for bits, p in rows]}

    def share(fixed):
        total = sum(p for c, p in odds.items() if code[c][:len(fixed)] == fixed)
        return min(1., sum(p for c, p in odds.items() if code[c][:len(fixed) + 1] == (*fixed, True)) / total) if total else 0.

    variables = {BITS[0]: {"type": "binary", "probability_true": share(())}}
    for i in (1, 2):
        variables[BITS[i]] = {"type": "binary", "parents": list(BITS[:i]), "conditional_probabilities": [
            {"when": dict(zip(BITS, fixed)), "probability_true": share(fixed)} for fixed in product((True, False), repeat=i)]}
    for c in odds:
        variables[c] = table({other: float(other == c) for other in odds})
    for name, rates, _ in findings:
        variables[name] = table(rates)
    return {"model_type": "bayesian_network", "variables": variables, "evidence": {name: yes for name, _, yes in findings}, "query": list(odds)}


def update(odds, rates, yes):
    new = {c: p * (rates[c] if yes else 1 - rates[c]) for c, p in odds.items()}
    total = sum(new.values())
    return {c: p / total for c, p in new.items()}


def best(profile, odds, asked):
    """The question expected to leave the least uncertainty, averaged over its two answers."""
    def doubt(p):
        return -sum(v * math.log2(v) for v in p.values() if v > 0)

    def left(q):
        rates = profile["questions"][q]["rates"]
        yes = sum(odds[c] * rates[c] for c in odds)
        return yes * doubt(update(odds, rates, True)) + (1 - yes) * doubt(update(odds, rates, False))
    return min((q for q in profile["questions"] if q not in asked), key=lambda q: round(left(q), 9), default=None)


# ---- Dialogue
def belief_id(ws, observation):
    return str(uuid5(NAMESPACE_URL, f"modularai:inference:v1:{ws}:{observation}"))


def posterior(ws, observation, workspace):
    row = workspace(f"/workspaces/{ws}/items/{belief_id(ws, observation)}", optional=True)
    if not row or row["status"] != "selected":
        return None
    return {c: p["true"] for c, p in row["event"]["data"]["content"]["result"]["posterior"].items()}


def latest(state):
    return state.get("at") or next((e["observation"] for e in reversed(state["log"]) if e["observation"]), state["opening"])


def used(state):
    return [e["question"] for e in [*state.get("heard", []), *state["log"]]]


def present(profile, state, odds, lead=""):
    """The next question, or the result when the questions run out."""
    ranked = sorted(odds, key=lambda c: -odds[c])
    answered = sum(e["observation"] is not None for e in state["log"])
    q = None if state.get("done") or answered >= profile["ask"] else best(profile, odds, used(state))
    share = lambda c: f"{c} ({'under 1%' if odds[c] < .01 else 'over 99%' if odds[c] > .99 else f'{odds[c]:.0%}'})"
    result = dict(complaint=profile["complaint"], picked_up=state.get("heard", []), answers=state["log"], note=profile["note"], likely=[
        dict(condition=c, probability=round(odds[c], 4), dangerous=profile["conditions"][c]["dangerous"]) for c in ranked])
    if q:
        return dict(result, status="asking", question_id=q, number=answered + 1, of=profile["ask"],
                    question=f"Question {answered + 1} of {profile['ask']}: {profile['questions'][q]['text']}",
                    explanation=f"{lead}Likeliest so far: {share(ranked[0])}, then {share(ranked[1])}.")
    danger = [share(c) for c in ranked[1:] if profile["conditions"][c]["dangerous"] and odds[c] >= .01]
    return dict(result, status="assessed", explanation=(
        f"{lead}After {answered} answer{'s' * (answered != 1)}, the likeliest condition is {share(ranked[0])}"
        f"{', which is dangerous to miss' if profile['conditions'][ranked[0]]['dangerous'] else ''}. Next is {share(ranked[1])}. "
        + (f"Other dangerous conditions still at 1% or more: {', '.join(danger)}. " if danger else
           "In this model, every other dangerous condition is under 1%. ") + profile["note"]))


def observe(request, profile, state, odds, findings, before, reading, lead):
    key, ws = str(request.request_id), request.workspace_id
    state = {**state, "at": key}
    sources = [state["profile_id"], *([belief_id(ws, before)] if before else [])]
    content = dict(inference=network(odds, findings), interview=dict(
        conversation_id=request.conversation_id, findings={name: yes for name, _, yes in findings}, **reading))
    return dict(status="ready", interview=state, lead=lead, observation=dict(
        id=key, workspace_id=ws, type="observation.v1", source="linguistic",
        data=dict(content=content, derived_from=sources))), dict(interview=state)


def answers(heard, log):
    return {e["question"]: e["read_as"] for e in [*heard, *log] if e["read_as"] != "skipped"}


def record(heard, log):
    return [[e["question"], e["read_as"]] for e in [*heard, *log]]


def switch(profile, old, new):
    """Findings that turn a belief based on the old answers into one based on the new ones.

    Each weighs the conditions by how much likelier the new answer is than the old one, so the saved belief
    stays linked to the ones before it and comes out as if the new answers had been given all along.
    """
    findings = []
    for q in sorted(old.keys() | new.keys()):
        was, now = old.get(q), new.get(q)
        if was != now:
            rates = profile["questions"][q]["rates"]
            fit = lambda a, c: {"yes": rates[c], "no": 1 - rates[c], None: 1.}[a]
            weights = {c: fit(now, c) / fit(was, c) for c in rates}
            findings.append((f"{profile['questions'][q]['text']} ({was or 'no answer'} became {now or 'no answer'})",
                             {c: w / max(weights.values()) for c, w in weights.items()}, True))
    return findings


def begin(request, row, years, text, hear):
    """Start from the age and whatever else the first message settles."""
    profile, limit = row["profile"], row["profile"]["at_least"]
    heard = hear(text, profile["questions"])
    state = dict(profile_id=row["id"], age=years, opening=str(request.request_id), heard=heard or [], log=[])
    if heard:
        lead = ("From your message I picked up: " + " ".join(f"{h['text']} {h['read_as'].capitalize()}." for h in heard)
                + " If one is wrong, tell me which. Say \"you misread that\" to drop them all. ")
    else:
        lead = "I could only read the age and complaint from your message. " if heard is None else ""
    odds = {c: v["odds"] for c, v in profile["conditions"].items()}
    return observe(request, profile, state, odds, [
        (f"aged {limit['years']} or over", limit["rates"], years >= limit["years"]),
        *((h["text"], profile["questions"][h["question"]]["rates"], h["read_as"] == "yes") for h in state["heard"])],
        None, dict(age=years, message=text, picked_up=state["heard"]), f"{profile['note']} {lead}")


def turn(request, focus, workspace, reader):
    """Handle one message, or return None to leave it to the decision dialogue."""
    ws, text = request.workspace_id, tidy(request.text)
    state = focus.get("interview")
    rows = workspace(f"/workspaces/{ws}/interview-profiles")
    if not rows:
        return None
    if state and RESTART.fullmatch(text):
        return clarify("What is the complaint, and how old is the patient?"), {}
    if state is None or state.get("done"):
        decisions = state is None and workspace(f"/workspaces/{ws}/language-profiles")
        matches = [r for r in rows if starts(request.text, r["profile"])]
        if not matches and state is None and not decisions:
            # No known phrase, so let the language model judge, unless a phrase is there but denied.
            matches = [r for r in rows if not any(mentions(request.text, t) for t in r["profile"]["terms"])
                       and reader.said(request.text, f"Do you have {r['profile']['complaint']}?")]
        if len(matches) == 1:
            years = age(request.text)
            if years is None:
                return clarify("How old is the patient, in years?"), dict(
                    interview=dict(waiting=matches[0]["id"], text=request.text))
            return begin(request, matches[0], years, request.text, reader.hear)
        if state is None and (matches or decisions):
            return (clarify("Which complaint should I ask about first?"), focus) if matches else None
        if state is None:
            return clarify("I can ask about " + " or ".join(r["profile"]["complaint"] for r in rows)
                           + ". Describe the complaint and give the patient's age."), focus
    row = next((r for r in rows if r["id"] == state.get("waiting", state.get("profile_id"))), None)
    if row is None:
        return clarify("That interview's profile is gone. Describe the complaint to start again."), {}
    if "waiting" in state:
        years = age(request.text)
        return begin(request, row, years, state["text"] + "\n" + request.text, reader.hear) if years is not None else (
            clarify("Please give one age in years, for example 34."), focus)

    profile, before = row["profile"], latest(state)
    odds = posterior(ws, before, workspace)
    if odds is None:
        return clarify("I lost track of this interview. Say start over to begin again."), focus

    def show(new, lead=""):
        return dict(present(profile, new, odds, lead), interview=new), dict(interview=new)

    def move(heard, log, lead, done=False, **kept):
        """Go to other answers than the ones the latest belief rests on."""
        new = {k: v for k, v in state.items() if k not in ("done", "rechecking")} | dict(heard=heard, log=log, **kept)
        if done or sum(e["observation"] is not None for e in log) >= profile["ask"]:
            new["done"] = True
        findings = switch(profile, answers(state.get("heard", []), state["log"]), answers(heard, log))
        return observe(request, profile, new, odds, findings, before, dict(reply=request.text), lead) if findings else show(new, lead)
    heard, log, fixed = state.get("heard", []), state["log"], state.get("fixed", [])
    if UNDO.fullmatch(text):
        if state.get("rechecking") or not (heard or log):
            return show({k: v for k, v in state.items() if k != "rechecking"}, "Let me ask that again. ")
        if fixed and fixed[-1]["after"] == record(heard, log):
            return move(fixed[-1]["heard"], fixed[-1]["log"], "I put that back as it was. ", fixed=fixed[:-1])
        if log:
            return move(heard, log[:-1], "I dropped the last answer. ")
        return move([], [], "I dropped what I took from your first message, apart from the age. ")
    if not state.get("done") and STOP.fullmatch(text):
        return show({**state, "done": True})
    q = None if state.get("done") else best(profile, odds, used(state))
    if not any(known.fullmatch(text) for known in (YES, NO, SKIP)) and not CONFUSED.fullmatch(plain(request.text)):
        changes = reader.corrected(request.text, q and profile["questions"][q]["text"], [
            {**e, "needs": profile["questions"][e["question"]].get("needs")} for e in [*heard, *log]],
            [v["text"] for k, v in profile["questions"].items() if k != q and k not in used(state)])
        if changes is None:
            known = " ".join(f"{e['text']} {e['read_as'].capitalize()}." for e in [*heard, *log])
            return show(state, f"That sounds like a correction, but I can't tell which answer you mean, so I changed nothing. I have: {known} "
                               "Tell me the right answer to one of these, or answer the next question. ")
        if changes:
            def amend(entries):
                return [dict(question=e["question"], text=e["text"], reply=request.text, read_as=changes[e["question"]],
                             observation=str(request.request_id)) if e["question"] in changes else e
                        for e in entries if changes.get(e["question"], "") is not None]
            new = amend(heard), amend(log)
            lead = " ".join(f"{profile['questions'][c]['text']} {now.capitalize() if now else 'Removed, so I may ask it'}." for c, now in changes.items())
            return move(*new, f"I corrected that: {lead} Say \"you misread that\" to put it back. ",
                        bool(state.get("done")) and None not in changes.values(),
                        fixed=[*fixed, dict(after=record(*new), heard=heard, log=log)])
    if state.get("done"):
        return clarify("This interview is finished. Tell me if an answer is wrong, say go back to change the last one, "
                       "or start over for a new patient."), focus
    if q is None:
        return show({**state, "done": True})
    asked, again = profile["questions"][q], state.get("rechecking")
    state = {k: v for k, v in state.items() if k != "rechecking"}
    if SKIP.fullmatch(text):
        new = {**state, "log": [*state["log"], dict(question=q, text=asked["text"], reply=request.text, read_as="skipped",
                                                    chance_of_yes=None, observation=None)]}
        return show(new, "Skipped. ")
    if CONFUSED.fullmatch(plain(request.text)):
        return show({**state, "rechecking": True} if again else state, "Let me ask that again. A yes or no is fine, or say skip. ")
    p = 1. if YES.fullmatch(text) else 0. if NO.fullmatch(text) else reader.chance(asked["text"], request.text)
    if UNSURE[0] < p < UNSURE[1] and not again:
        reply = dict(status="asking", question_id=q, rechecking=True, note=profile["note"],
                     question=f"I'm not sure I followed. Please answer yes or no: {asked['text']}")
        return reply, dict(interview={**state, "rechecking": True})
    yes, read_as = p >= .5, "yes" if p >= .5 else "no"
    entry = dict(question=q, text=asked["text"], reply=request.text, read_as=read_as, chance_of_yes=round(p, 3),
                 observation=str(request.request_id))
    new = {**state, "log": [*state["log"], entry]}
    if sum(e["observation"] is not None for e in new["log"]) >= profile["ask"]:
        new["done"] = True
    return observe(request, profile, new, odds, [(asked["text"], asked["rates"], yes)], before,
                   dict(question_id=q, reply=request.text, chance_of_yes=round(p, 3)), f"I read that as {read_as}. ")


def finish(request, result, workspace):
    """Turn the new belief into the next question or the result."""
    state = result["interview"]
    profile = workspace(f"/workspaces/{request.workspace_id}/items/{state['profile_id']}")["event"]["data"]["content"]["interview_profile"]
    odds = posterior(request.workspace_id, request.request_id, workspace)
    kept = {k: v for k, v in result.items() if k not in ("observation", "lead")}
    return {**kept, **present(profile, state, odds, result["lead"]), "belief_id": belief_id(request.workspace_id, request.request_id)}
