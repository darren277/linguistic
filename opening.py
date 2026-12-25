"""Pick up answers a patient volunteers in their first message.

An embedding model shortlists the questions the message may touch on, then the language model reads each.
Only confident readings count: an invented answer does more harm than one that has to be asked for.
"""
import re

from findings import mentions

SHORTLIST, CONFIDENT, KEEP = 6, .9, 4  # 4 answers plus the age is as many as one network holds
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
