"""Offline checks of the interview. Run python test_interview.py."""
from itertools import product
from types import SimpleNamespace
from uuid import uuid4

import interview as iv

for text, years in {
    "I'm 34 and short of breath": 34, "34-year-old man": 34, "She is 71, breathless": 71, "aged 50": 50, "62": 62,
    "62 years": 62, "a 7 y/o girl": 7, "I am 29 years old": 29, "I’m 41": 41,
    "short of breath for 3 days": None, "asthma for 10 years": None, "I'm 6 months in": None, "He's 40, she's 42": None,
    "I'm 340": None, "I can't breathe": None, "it started 2 years ago": None,
}.items():
    assert iv.age(text) == years, (text, iv.age(text))

C = ["Asthma", "Clot", "Panic"]
profile = dict(complaint="shortness of breath", terms=["short of breath", "can't breathe"], note="Demo only.", ask=2,
               conditions={"Asthma": dict(odds=.5, dangerous=False), "Clot": dict(odds=.2, dangerous=True), "Panic": dict(odds=.3, dangerous=False)},
               at_least=dict(years=50, rates=dict(zip(C, (.2, .6, .1)))),
               questions={"w": dict(text="Do you wheeze?", rates=dict(zip(C, (.9, .1, .1)))),
                          "s": dict(text="Is your leg swollen?", rates=dict(zip(C, (.05, .8, .05)))),
                          "a": dict(text="Do you feel anxious?", rates=dict(zip(C, (.3, .3, .9))))})
for text, wanted in {"I'm short of breath": True, "I can’t breathe": True, "I am not short of breath": False,
                     "I'm not really short of breath": False, "My knee hurts": False}.items():
    assert iv.starts(text, profile) is wanted, text


def solve(net):
    """Brute force over the three bits and the nodes that hang from them."""
    v, bits = net["variables"], iv.BITS
    (name, present), = net["evidence"].items()
    look = lambda node, when: node["probability_true"] if "parents" not in node else next(
        r["probability_true"] for r in node["conditional_probabilities"] if all(when[k] == x for k, x in r["when"].items()))
    mass = dict.fromkeys(net["query"], 0.)
    for values in product((True, False), repeat=3):
        when, p = dict(zip(bits, values)), 1.
        for b in bits:
            p *= look(v[b], when) if when[b] else 1 - look(v[b], when)
        p *= look(v[name], when) if present else 1 - look(v[name], when)
        for c in mass:
            mass[c] += p * look(v[c], when)
    total = sum(mass.values())
    return {c: m / total for c, m in mass.items()}


class Talk:
    def __init__(self):
        self.items, self.focus, self.chances = {}, {}, {}

    def workspace(self, path, optional=False):
        if path.endswith("/interview-profiles"):
            return [dict(id="p", profile=profile)]
        if path.endswith("/language-profiles"):
            return []
        key = path.rsplit("/", 1)[1]
        return self.items.get(key) if key != "p" else dict(event=dict(data=dict(content=dict(interview_profile=profile))))

    def say(self, text):
        request = SimpleNamespace(workspace_id="w", conversation_id="c", request_id=uuid4(), text=text)
        result, self.focus = iv.turn(request, self.focus, self.workspace, lambda q, r: self.chances[r])
        if result["status"] == "ready":
            odds = solve(result["observation"]["data"]["content"]["inference"])
            self.items[iv.belief_id("w", request.request_id)] = dict(status="selected", event=dict(data=dict(content=dict(
                result=dict(posterior={c: {"true": p} for c, p in odds.items()})))))
            self.source = result["observation"]["data"]["derived_from"]
            result = iv.finish(request, result, self.workspace)
        return result


def odds(result):
    return {r["condition"]: r["probability"] for r in result["likely"]}


def expect(result, *answers):
    want = {c: x["odds"] for c, x in profile["conditions"].items()}
    for rates, yes in answers:
        want = iv.update(want, rates, yes)
    assert all(abs(want[c] - odds(result)[c]) < 1e-3 for c in want), (want, odds(result))


old, Q = profile["at_least"]["rates"], {k: q["rates"] for k, q in profile["questions"].items()}
t = Talk()
assert "How old" in t.say("I'm short of breath")["question"]
assert "one age" in t.say("quite old")["question"]
first = t.say("34")
assert first["status"] == "asking" and first["number"] == 1 and "Demo only." in first["explanation"]
expect(first, (old, False))
q1 = first["question_id"]
t.chances = {"hmm": .5, "whistling away": .97, "sort of": .7}
for unclear in ("What do you mean?", "sorry, what?", "huh", "I don't understand the question", "Why do you ask?"):
    puzzled = t.say(unclear)
    assert puzzled["question_id"] == q1 and puzzled["answers"] == [], unclear
again = t.say("hmm")
assert again["rechecking"] and again["question_id"] == q1
second = t.say("sort of")  # a second unclear reply is taken as the likelier reading
expect(second, (old, False), (Q[q1], True))
assert second["number"] == 2 and second["question_id"] != q1 and second["answers"][0]["read_as"] == "yes"
back = t.say("You misread that")
assert back["question_id"] == q1 and back["answers"] == []
expect(back, (old, False))
second = t.say("no")
expect(second, (old, False), (Q[q1], False))
q2 = second["question_id"]
third = t.say("not sure")
assert third["number"] == 2 and third["question_id"] not in (q1, q2) and third["answers"][-1]["read_as"] == "skipped"
expect(third, (old, False), (Q[q1], False))
last = t.say("whistling away")
assert last["status"] == "assessed" and "Demo only." in last["explanation"] and len(t.source) == 2
expect(last, (old, False), (Q[q1], False), (Q[third["question_id"]], True))
assert "finished" in t.say("and now?")["question"]
assert t.say("go back")["question_id"] == third["question_id"]
assert t.say("stop")["status"] == "assessed" and "What is the complaint" in t.say("start over")["question"]
assert t.say("I'm 60 and short of breath")["status"] == "asking"
for _ in range(2):  # running out of questions ends the interview
    assert t.say("skip")["status"] == "asking"
assert t.say("skip")["status"] == "assessed" and t.say("yes")["status"] == "assessed"
t = Talk()
assert "I can ask about shortness of breath" in t.say("My knee hurts")["question"]
print("Interview checks passed")
