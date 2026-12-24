"""Build evidence-bound utterances from one workspace episode."""
from uuid import UUID, uuid5, NAMESPACE_URL


def evidence(rows, workspace, plan_id):
    events = {e["id"]: e for e in (row["event"] for row in rows)}
    if len(events) != len(rows) or any(e["workspace_id"] != workspace for e in events.values()):
        raise ValueError("Inconsistent trace")

    def get(key, kind, source=None):
        event = events[key]
        UUID(key)
        if event["type"] != kind or (source and event["source"] != source):
            raise ValueError("Unexpected evidence")
        return event["data"]

    def check(key, operation, parent):
        if key != str(uuid5(NAMESPACE_URL, f"modularai:{operation}:v1:{workspace}:{parent}")):
            raise ValueError("Unexpected lineage")

    plan = get(plan_id, "plan.v1", "optimal")
    parent, obs = plan["derived_from"]
    check(plan_id, "decision", parent)
    observation = get(obs, "observation.v1")["content"]
    simulated = events[parent]["type"] == "prediction.v1"
    if simulated:
        belief_id, sim_obs = get(parent, "prediction.v1", "forward_simulation")["derived_from"]
        if sim_obs != obs:
            raise ValueError("Different simulated observation")
        check(parent, "simulation", belief_id)
    else:
        belief_id = parent
    belief = get(belief_id, "belief.v1", "bayesian")
    reflection, = belief["derived_from"]
    check(belief_id, "inference", reflection)
    symbolic = get(reflection, "reflection.v1", "ontological_memory")
    check(reflection, "ontology", obs)
    if symbolic["derived_from"][0] != obs:
        raise ValueError("Different observation")
    facts = symbolic["derived_from"][1:]
    for key in facts:
        get(key, "fact.v1")
    decision = plan["content"]["decision"]
    options = decision.get("options", [])
    chosen = decision["recommendation"]
    posterior = belief["content"]["result"]["posterior"]
    for a in options:
        if posterior[a["cause"]]["true"] != a["probability"]:
            raise ValueError("Inconsistent probability")
    lines = {}

    def add(label, refs, *variants):
        lines[label] = {"sources": list(dict.fromkeys(refs)), "variants": list(variants)}

    if chosen is not None:
        winner, = [a for a in options if a["name"] == chosen]
        net = winner["expected_net"]
        if not winner["affordable"] or net != max(a["expected_net"] for a in options if a["affordable"]):
            raise ValueError("Inconsistent recommendation")
        add("decision", [plan_id],
            f"The optimizer recommended {chosen} with an expected net value of {net:,.2f} against a budget of {decision['budget']}.",
            f"Within the budget of {decision['budget']}, {chosen} ranked first with an expected net value of {net:,.2f}.")
    elif decision.get("reason") == "no_positive_affordable_action":
        add("decision", [plan_id], f"No action within the budget of {decision['budget']} had positive expected net value.")
    else:
        add("decision", [plan_id], f"No recommendation was available. The recorded status was {decision['status']}.")
    effect = observation["explain"]["effect"]
    add("evidence", [obs, reflection, *facts, belief_id],
        f"Bayesian inference estimated possible causes of {effect} using the recorded causal links.",
        f"The system used the causal links for {effect} to estimate each cause's probability.")
    if found := observation["explain"].get("findings"):
        add("findings", [obs, belief_id], "Reported findings were used as evidence: " + ", ".join(
            f"{name} {'confirmed' if present else 'ruled out'}" for name, present in found.items()) + ".")
    if simulated:
        add("method", [parent, plan_id], "Simulation estimated the action payoffs before optimization.",
            "The optimizer compared simulated payoffs.")
    else:
        add("method", [obs, plan_id], "The optimizer used supplied payoffs directly.",
            "The system compared supplied payoffs without simulation.")
    for i, a in enumerate(options):
        state = "within budget" if a["affordable"] else "over budget"
        add(f"option_{i}", [belief_id, parent, plan_id],
            f"{a['name']} has a modeled cost of {a['cost']} ({state}). Its expected net value was {a['expected_net']:,.2f} given a probability of {a['probability']:.2%} for {a['cause']}.")
    outcomes = [e for e in events.values() if e["type"] == "outcome.v1"
                and e["data"]["derived_from"] == [plan_id]]
    if outcomes:
        event, = outcomes
        report = event["data"]["content"]["report"]
        if report["actual_net"] is None:
            add("outcome", [event["id"]], f"An outcome without a net value was reported for {report['action'] or 'no action'}.")
        else:
            add("outcome", [event["id"]], f"The reported net outcome was {report['actual_net']} for {report['action'] or 'no action'}.")
    else:
        add("outcome", [plan_id], "No outcome was attached to this plan.", "The trace contains estimates only.")
    return lines, belief["content"].get("routing")
