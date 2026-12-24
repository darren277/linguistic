"""Exercise Qwen, the workspace, Julia and optimal in a synthetic workspace."""
from uuid import uuid4
from time import sleep
from urllib.error import HTTPError
from app import workspace, read, Request, json

ws = "language-" + str(uuid4())
root = f"/workspaces/{ws}"
question = "Machine 42 has started vibrating excessively. We have a maintenance budget of $100. What should we investigate first?"
payload = dict(workspace_id=ws, text=question, request_id=str(uuid4()))


def call(body, path="ask"):
    return read(Request("http://localhost:8000/" + path, json.dumps(body).encode(),
                        {"Content-Type": "application/json"}), 150)


def submit(kind, content):
    workspace("/items", dict(workspace_id=ws, id=str(uuid4()), type=kind, source="demo",
                             data={"content": content}))


effect = "excess vibration"
actions = []
timed = []
for name, cause, cost, payoff, prior, strength in [
        ("Check alignment", "misalignment", 70, 500, .12, .7),
        ("Check balance", "imbalance", 20, 300, .08, .6),
        ("Inspect bearing", "bearing failure", 40, 300, .05, .9)]:
    actions.append(dict(name=name, cause=cause, cost=cost, if_present=payoff, if_absent=0))
    # Alignment waits for a specialist, so simulation can change the recommendation.
    timed.append(dict(name=name, cause=cause, cost=cost, loss=800, mean_time_to_loss=12,
                      delay=22 if cause == "misalignment" else 1, duration=[1, 3],
                      effectiveness=.9, disruption_per_time=4))
    submit("fact.v1", dict(triple=dict(subject=cause, predicate="causes", object=effect),
                           noisy_or=dict(prior=prior, strength=strength)))
submit("constraint.v1", dict(language_profile=dict(entity="Machine 42",
       aliases=["vibrating excessively", "excessive vibration"],
       explain=dict(effect=effect, leak=.02), actions=actions,
       scenario=dict(horizon=24, trials=2000, seed=42, actions=timed),
       cause_terms=[dict(cause="bearing failure", aliases=["worn bearing"], requires=["bearing noise"])],
       action_terms=[dict(action="Check balance", aliases=["balancing"])],
       learning=dict(cohort="demo", prior_weight=1))))
for _ in range(80):
    rows = workspace(root + "/items")
    if len(rows) == 4 and all(r["status"] == "selected" for r in rows):
        break
    sleep(.25)
print(ws, flush=True)
for change in ["", "$50 or $100", "$1.50", "$-10", "$50 to 100", "under $100", "$100,000"]:
    assert call(dict(payload, text=question.replace("$100", change)))["status"] == "needs_clarification"
for text in [question.replace("42", "420"), question.replace("started", "stopped")]:
    assert call(dict(payload, text=text))["status"] == "needs_clarification"
preview = call(payload, "comprehend")
print(preview["status"], flush=True)
assert preview["status"] == "ready"
assert workspace(root + "/items") == rows
answer = call(payload)
print(answer.get("explanation", answer), flush=True)
assert answer["status"] == "answered" and answer["observation"] == preview["observation"]
assert "Check alignment" in answer["explanation"]
assert answer["routing"]["selected"] == "optimize"
assert all(c["sources"] for c in answer["claims"])
before = workspace(root + "/items")
assert call(payload)["plan_id"] == answer["plan_id"]
assert workspace(root + "/items") == before
lower = dict(payload, text=question.replace("$100", "$50"))
try:
    call(lower)
except HTTPError as exc:
    assert exc.code == 409
else:
    raise AssertionError("Conflicting retry accepted")
result = call(dict(lower, request_id=str(uuid4())))
for response, expected in [(answer, "Check alignment"), (result, "Check balance")]:
    plan = workspace(root + "/items/" + response["plan_id"])["event"]
    assert plan["data"]["content"]["decision"]["recommendation"] == expected
    print(response["plan_id"], expected, flush=True)
demo = ws
ws = "language-gap-" + str(uuid4())
root = f"/workspaces/{ws}"
submit("fact.v1", dict(triple=dict(subject="misalignment", predicate="causes", object=effect)))
submit("constraint.v1", dict(language_profile=dict(entity="Machine 42",
       aliases=["vibrating excessively"], explain=dict(effect=effect, leak=.02), actions=actions)))
for _ in range(80):
    entries = workspace(root + "/items")
    if len(entries) == 2 and all(r["status"] == "selected" for r in entries):
        break
    sleep(.25)
blocked = call(dict(payload, workspace_id=ws, request_id=str(uuid4())))
assert blocked["status"] == "blocked" and blocked["missing"] == ["misalignment"], blocked
print("Passed calibration gap and round trip", demo)
