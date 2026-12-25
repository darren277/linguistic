"""Offline checks of the interview. Run python test_interview.py."""
from itertools import product
from types import SimpleNamespace
from uuid import uuid4

import interview as iv

for text, years in {
    "I'm 34 and short of breath": 34, "34-year-old man": 34, "She is 71, breathless": 71, "aged 50": 50, "62": 62,
    "62 years": 62, "a 7 y/o girl": 7, "I am 29 years old": 29, "I’m 41": 41,
    "im 19, cant breathe": 19, "35m. cant catch my breath": 35, "31F, wheezy": 31, "52 male. Struggling": 52, "um im 36, female": 36,
    "my girl is 9": 9, "41 yr old bloke": 41, "Age 61, bloke": 61, "im 25 f": 25, "59 yr old": 59, "I ran 5 m": None, "Male, 57. I had": 57, "had it 30m ago": None, "is 3 days old": None,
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
    look = lambda node, when: node["probability_true"] if "parents" not in node else next(
        r["probability_true"] for r in node["conditional_probabilities"] if all(when[k] == x for k, x in r["when"].items()))
    mass = dict.fromkeys(net["query"], 0.)
    for values in product((True, False), repeat=3):
        when, p = dict(zip(bits, values)), 1.
        for b in bits:
            p *= look(v[b], when) if when[b] else 1 - look(v[b], when)
        for name, present in net["evidence"].items():
            p *= look(v[name], when) if present else 1 - look(v[name], when)
        for c in mass:
            mass[c] += p * look(v[c], when)
    total = sum(mass.values())
    return {c: m / total for c, m in mass.items()}


class Talk:
    def __init__(self):
        self.items, self.focus, self.chances, self.heard, self.changes = {}, {}, {}, [], {}

    def workspace(self, path, optional=False):
        if path.endswith("/interview-profiles"):
            return [dict(id="p", profile=profile)]
        if path.endswith("/language-profiles"):
            return []
        key = path.rsplit("/", 1)[1]
        return self.items.get(key) if key != "p" else dict(event=dict(data=dict(content=dict(interview_profile=profile))))

    def hear(self, text, questions):
        self.text = text
        return self.heard

    def say(self, text):
        request = SimpleNamespace(workspace_id="w", conversation_id="c", request_id=uuid4(), text=text)
        result, self.focus = iv.turn(request, self.focus, self.workspace, SimpleNamespace(
            chance=lambda q, r: self.chances[r], hear=self.hear, corrected=lambda text, asked, recorded, others: self.changes.get(text, {}), said=lambda text, q: "puffed" in text and q == "Do you have shortness of breath?"))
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
assert t.say("I'm 70 and all puffed out")["status"] == "asking"
assert "I can ask about" in Talk().say("I'm not short of breath, just puffed")["question"]
t = Talk()
assert "I can ask about shortness of breath" in t.say("My knee hurts")["question"]
# Answers picked up from the first message count at once, are not asked again and can be dropped.
t = Talk()
t.heard = [dict(question=q, text=profile["questions"][q]["text"], read_as=a, chance=.95) for q, a in (("s", "yes"), ("w", "no"))]
assert "How old" in t.say("I'm short of breath and my leg is huge")["question"]
start = t.say("60")
assert "leg is huge" in t.text and "Is your leg swollen? Yes." in start["explanation"] and start["question_id"] == "a"
expect(start, (old, True), (Q["s"], True), (Q["w"], False))
dropped = t.say("you misread that")
assert dropped["picked_up"] == [] and "dropped" in dropped["explanation"]
expect(dropped, (old, True))
t = Talk()
t.heard = None
assert "could only read the age" in t.say("I'm 60 and short of breath")["explanation"]

# One recorded answer can be changed or withdrawn, wherever it came from, and the belief comes out as if it had been so all along.
t = Talk()
t.heard = [dict(question=q, text=profile["questions"][q]["text"], read_as=a, chance=.95) for q, a in (("s", "yes"), ("w", "no"))]
t.changes = {"I do wheeze": {"w": "yes"}, "never said my leg was big": {"s": None}, "both wrong": {"s": "no", "w": "no"},
             "calm really": {"a": "no"}}
t.say("I'm 60 and short of breath")
fixed = t.say("I do wheeze")
assert "Do you wheeze? Yes." in fixed["explanation"] and fixed["question_id"] == "a" and len(t.source) == 2
expect(fixed, (old, True), (Q["s"], True), (Q["w"], True))
back = t.say("you misread that")
assert "put that back" in back["explanation"] and [h["read_as"] for h in back["picked_up"]] == ["yes", "no"]
expect(back, (old, True), (Q["s"], True), (Q["w"], False))
t.say("I do wheeze")
gone = t.say("never said my leg was big")
assert [h["question"] for h in gone["picked_up"]] == ["w"] and gone["question_id"] in ("a", "s")
expect(gone, (old, True), (Q["w"], True))
back = t.say("go back")
expect(t.say("both wrong"), (old, True), (Q["s"], False), (Q["w"], False))
said = t.say("yes")
expect(said, (old, True), (Q["s"], False), (Q["w"], False), (Q["a"], True))
assert said["status"] == "assessed"
ended = t.say("calm really")  # a finished interview can still be corrected
assert ended["status"] == "assessed" and ended["answers"][0]["read_as"] == "no"
expect(ended, (old, True), (Q["s"], False), (Q["w"], False), (Q["a"], False))
t.say("go back")
undone = t.say("go back")
assert undone["answers"] == [] and undone["question_id"] == "a"
expect(undone, (old, True), (Q["s"], False), (Q["w"], False))
expect(t.say("go back"), (old, True), (Q["s"], True), (Q["w"], True))
expect(t.say("go back"), (old, True), (Q["s"], True), (Q["w"], False))
expect(t.say("go back"), (old, True))
t = Talk()
t.changes = {"yes I do": {}}
q1 = t.say("I'm 60 and short of breath")["question_id"]
t.say("skip")
t.changes["about the first one, yes"] = {q1: "yes"}
t.changes["you got me down wrong"] = None
unsure = t.say("you got me down wrong")
assert "can't tell which" in unsure["explanation"] and unsure["answers"][0]["read_as"] == "skipped" and len(unsure["answers"]) == 1
late = t.say("about the first one, yes")  # answering a skipped question counts as an answer
assert late["number"] == 2 and late["answers"][0]["read_as"] == "yes"
expect(late, (old, True), (Q[q1], True))

import opening
asked = {"p": dict(text="Any pain?", needs=["hurts"]), **{f"q{i}": dict(text=f"Q{i}?") for i in range(9)}}
vector = lambda texts: [[1., int(x[1]) / 10] if x[0] == "Q" else [0., 1.] for x in texts]
assert opening.shortlist("hard to breathe", asked, vector) == ["q8", "q7", "q6", "q5", "q4", "q3"]
assert opening.shortlist("it hurts to breathe", asked, vector)[0] == "p"
reading = {"Q8?": (.95, .01), "Q7?": (.6, .1), "Q6?": (.02, .97), "Q5?": (.0, .0), "Q4?": (.99, .0), "Q3?": (.93, .0), "Any pain?": (.92, .0)}
chances = lambda m, words: dict(zip(words, reading[m[-1]["content"].rsplit("Question: ", 1)[1]]))
assert [(f["question"], f["read_as"]) for f in opening.pick("it hurts to breathe", asked, vector, chances)] == [
    ("q4", "yes"), ("q6", "no"), ("q8", "yes"), ("q3", "yes")]
# Corrections: x is the first recorded question, y the second and z the one on screen.
words = {"w?": [2., 0., 0.], "x?": [1., 0., 0.], "y?": [0., 1., 0.], "z?": [0., 0., 1.]}
near = lambda texts: [words.get(t) or [float(w in t) for w in ("xx", "yy", "zz")] for t in texts]


def change(text, readings, p=0., asked="z?", was=("yes", "no"), others=()):
    read = lambda m, w: dict(zip(w, readings[m[-1]["content"].rsplit("Question: ", 1)[1]]))
    recorded = [dict(question=q, text=q + "?", read_as=a) for q, a in zip("xy", was)]
    return opening.corrected(text, asked, recorded, others, near, read, lambda q, r: p)


assert change("no zz at all", {}) == {}  # about the question on screen, so the model is not even asked
assert change("no xx", {"x?": (.1, .4, .5)}) == {"x": "no"}
assert change("no xx", {"x?": (.1, .4, .5)}, p=.8) == {} and change("yes xx", {"x?": (.99, 0., .01)}, p=.99) == {}
assert change("I do yy", {"y?": (.95, 0., .05)}) == {"y": "yes"} and change("maybe yy", {"y?": (.6, 0., .4)}) == {}
assert change("I never said xx", {"x?": (.4, .5, .1)}) == {"x": None}
assert change("xx is wrong", {"x?": (.5, .05, .45)}, p=.9) == {"x": None}
assert change("no xx. I do yy", {"x?": (0., .9, .1), "y?": (.95, 0., .05)}) == {"x": "no", "y": "yes"}
assert change("I do xx", {"x?": (.95, 0., .05)}, was=("skipped", "no")) == {"x": "yes"}
assert change("no xx", {"x?": (.97, 0., .03)}, p=.1) == {"x": "no"}  # clearly about x, so the reading that can say none is not needed
assert change("no xx zz", {"x?": (.5, 0., .5)}, p=.1) == {}  # as close to the question on screen
assert change("fix that, zz", {"x?": (0., 0., 1.)}) is None  # sounds like a correction, but it is not clear of what
assert change("xx", {}, asked=None, others=["w?"]) == {}  # closer to w, which has no answer on record
assert change("yy zz", {"y?": (.99, 0., .01)}) == {}  # an ordinary answer that touches on y
assert opening.corrected("you put that I never did", "z?", [], [], near, None, None) == {}
pain = [dict(question="p", text="x?", read_as="yes", needs=["hurts"])]
assert opening.corrected("nothing xx", "z?", pain, [], near, None, None) == {}
assert opening.corrected("nothing hurts", "z?", pain, [], near, lambda m, w: dict(yes=.6, no=.1, none=.3), lambda q, r: .1) == {"p": "no"}
assert opening.corrected("anything", "z?", [], [], near, None, None) == {}
print("Interview checks passed")
