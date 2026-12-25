"""Pick up answers a patient volunteers in their first message, and corrections to recorded answers later on.

An embedding model shortlists the questions the message may touch on, then the language model reads each.
Only confident readings count: an invented answer does more harm than one that has to be asked for.
"""
import re

from findings import mentions

SHORTLIST, CONFIDENT, KEEP = 6, .9, 4  # 4 answers plus the age is as many as one network holds
# Corrections: chosen with ModularAI's evals/medical/corrections.json and 120 ordinary replies.
CLOSE, CLEAR, RIVAL, UNLIKELY, DOUBTFUL = .12, .08, .06, .3, .6
NEVER_SAID = re.compile(r"\b(?:never|didn't|did not) (?:said|say|told|tell|mentioned|mention)\b|\bmis(?:heard|read|understood)\b"
                        r"|\bwhere did (?:you|u|ya) get\b|n't something i (?:said|told)\b", re.I)
# Wording that is about the record. It is in none of the 1,024 ordinary replies in ModularAI's evals/medical.
COMPLAINT = re.compile(
    r"\b(?:wrong (?:button|one|answer)|(?:that's|thats|that is|got (?:that|it|me|them|both)[^.!?]{0,20}|down|one is|one's|ones|are|is) wrong"
    r"|mistakes?|fix (?:that|this|it|what|my|the)|(?:change|correct|amend|remove) (?:that|this|what)|(?:take|scratch) (?:that|it|this)"
    r"|(?:you|u|ya|youve|you've) (?:put|got me|have me|wrote|ticked|marked)|got me down|got (?:it|that|them) (?:down|backwards)"
    r"|(?:didn't|didnt|did not|never|who) (?:said|say|told|tell|answer|answered|mentioned|mention)|mis(?:heard|read|understood))\b", re.I)
SYSTEM = ("You read a patient's message and answer a question about the patient using only what the message says. "
          "Answer yes if the message says so, no if the message says it is not so, and none if the message does not mention it. "
          "Most questions are not mentioned. Answer with one word: yes, no or none.")
EXAMPLES = [
    ("I'm 40 and my back has been killing me since I moved house. I sleep like a baby though.", [
        ("Do you have back pain?", "yes"), ("Do you have trouble sleeping?", "no"), ("Do you have a rash?", "none"),
        ("Have you hurt your back before?", "none"), ("Do you take vitamins?", "none")]),
    ("hi, 23 here, my knee swelled up after football. never broken a bone in my life", [
        ("Is one of your joints swollen?", "yes"), ("Have you ever broken a bone?", "no"),
        ("Do you have a headache?", "none"), ("Do you have arthritis?", "none")])]


def ask(text, question):
    return f"Message: {text}\nQuestion: {question}"


def messages(text, question):
    shots = [m for t, pairs in EXAMPLES for q, a in pairs
             for m in (dict(role="user", content=ask(t, q)), dict(role="assistant", content=a))]
    return [dict(role="system", content=SYSTEM), *shots, dict(role="user", content=ask(text, question))]


def parts(text):
    whole = re.split(r"[.!?;\n]+", text)
    small = re.split(r"[.!?;\n]+|,|\band\b|\bbut\b|\balso\b", text)
    return list(dict.fromkeys(p.strip() for p in small + whole if len(p.strip()) > 3))


def shortlist(text, questions, embed):
    """Questions with their own words need one of them in the message. The rest are ranked by meaning."""
    named = [q for q, v in questions.items() if any(mentions(text, t) for t in v.get("needs") or [])]
    free, pieces = [q for q, v in questions.items() if not v.get("needs")], parts(text)
    if not free or not pieces:
        return named
    vectors = embed([questions[q]["text"] for q in free] + pieces)
    closest = {q: max(sum(a * b for a, b in zip(v, p)) for p in vectors[len(free):]) for q, v in zip(free, vectors)}
    return named + sorted(free, key=lambda q: -closest[q])[:SHORTLIST]


def pick(text, questions, embed, read):
    """Return [{question, text, read_as, chance}], surest first. read gives the chances of yes, no and none."""
    found = []
    for q in shortlist(text, questions, embed):
        chances = read(messages(text, questions[q]["text"]), ("yes", "no", "none"))
        word = max(("yes", "no"), key=chances.get)
        if chances[word] >= CONFIDENT:
            found.append(dict(question=q, text=questions[q]["text"], read_as=word, chance=round(chances[word], 3)))
    return sorted(found, key=lambda f: -f["chance"])[:KEEP]


def corrected(text, asked, recorded, others, embed, read, chance):
    """Recorded answers that a reply changes: {question: "yes", "no", or None when it only withdraws the answer}.
    None instead of a dictionary means it sounds like a correction, but not which one.

    asked is the question on screen, or None, and others are the rest with no answer on record. The reply has to be closer in meaning to a recorded question than to that
    one, or have one of the question's own words, and the model has to read it against what is recorded. Anything else
    is an ordinary reply.
    """
    text = text.replace("’", "'")
    named = lambda e, t: any(mentions(t, w) for w in e.get("needs") or [])
    pieces, entries = parts(text) or [text], {e["question"]: e for e in recorded if not e.get("needs") or named(e, text)}
    complaint = COMPLAINT.search(text)
    unclear = None if recorded and complaint else {}
    if not entries:
        return unclear
    vectors = embed([*(e["text"] for e in entries.values()), *([asked] if asked else []), *others, *pieces])
    known = len(entries) + bool(asked)
    questions, rivals, said = vectors[:known], vectors[known:-len(pieces)], vectors[-len(pieces):]
    likeness = [[sum(a * b for a, b in zip(q, p)) for p in said] for q in questions]
    nearest = {max(range(len(questions)), key=lambda i: likeness[i][j]) for j in range(len(said))}
    best = {q: max(likeness[i]) for i, q in enumerate(entries)}
    # A message about something never recorded must not change the nearest thing that was.
    unlike = {q for i, q in enumerate(entries) if any(
        sum(a * b for a, b in zip(r, said[likeness[i].index(best[q])])) > best[q] + RIVAL for r in rivals)}
    top, screen = max(best, key=best.get), max(likeness[-1]) if asked else 0.
    worded = {q for q, e in entries.items() if e.get("needs") and not named(e, asked or "")}
    near = [q for i, q in enumerate(entries) if q in worded or i in nearest and q not in unlike and best[q] >= best[top] - CLOSE]
    chances = {q: read(messages(text, entries[q]["text"]), ("yes", "no", "none")) for q in near}
    clear = {q for q in near if best[q] - screen >= CLEAR}  # ordinary answers often touch on a related question
    allowed = clear | worded | {q for q in near if complaint and best[q] > screen - CLEAR}
    yes = {q: "yes" for q in near if entries[q]["read_as"] != "yes" and chances[q]["yes"] >= CONFIDENT and q in allowed}
    withdrawn = {top: None} if top in near and best[top] > screen and entries[top]["read_as"] != "skipped" else {}
    if not yes and withdrawn and NEVER_SAID.search(text):
        return withdrawn

    def denied(q):
        """The first reading often misses a plain denial, so this rests on one that can only say yes or no."""
        unsure = chances[q]["yes"] < CONFIDENT
        if q not in allowed or not (complaint or q in clear or unsure):
            return False
        return chance(entries[q]["text"], text) <= (DOUBTFUL if q in clear and unsure else UNLIKELY)
    no = {q: "no" for q in near if entries[q]["read_as"] != "no" and q not in yes and denied(q)}
    return yes | no or (withdrawn or None if complaint else {})
