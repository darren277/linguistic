"""Run inside the service against a synthetic composition_smoke workspace."""
import json
import sys
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from app import WORKSPACE, compose, evidence, read

ws = sys.argv[1]
root = f"{WORKSPACE}/workspaces/{ws}"
before = read(root + "/items?limit=200", 10)
seen = set()


def call(workspace, key):
    body = json.dumps(dict(workspace_id=workspace, plan_id=key)).encode()
    return read(Request("http://localhost:8000/explain", body,
                        {"Content-Type": "application/json"}), 70)


for episode in read(root + "/episodes", 10):
    key = episode["plan_id"]
    rows = read(root + "/episodes/" + key, 10)
    events = {r["event"]["id"]: r["event"] for r in rows}
    plan = events[key]["data"]
    simulated = events[plan["derived_from"][0]]["type"] == "prediction.v1"
    kind = "simulated" if simulated else "direct"
    if episode["recommended"] is None:
        kind = "deferred"
    if kind in seen:
        continue
    seen.add(kind)
    result = call(ws, key)
    assert result["plan_id"] == key
    for claim in result["claims"]:
        assert claim["sources"] and set(claim["sources"]) <= events.keys()
    decision = plan["content"]["decision"]
    text = result["explanation"]
    assert str(decision["budget"]) in text
    assert all(a["name"] in text for a in decision["options"])
    assert ("simulated payoffs" in text or "Simulation estimated" in text) == simulated
    assert (episode["recommended"] or "No action") in text
    print(kind, text, flush=True)

assert {"direct", "simulated", "deferred"} <= seen
assert before == read(root + "/items?limit=200", 10)
try:
    call("missing-" + key, key)
except HTTPError as error:
    assert error.code == 404
else:
    raise AssertionError("Workspace isolation failed")
lines, _ = evidence(rows, ws, key)
with patch("app.read", return_value={"choices": [{"message": {"content": '{"decision":"invented"}'}}]}):
    try:
        compose(lines)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted invented answer")
try:
    evidence([r for r in rows if r["event"]["type"] != "belief.v1"], ws, key)
except KeyError:
    pass
else:
    raise AssertionError("Accepted incomplete lineage")
print("Passed read-only, workspace isolation, invalid response and missing evidence checks")
