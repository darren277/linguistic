# Linguistic

An English decision request and explanation service for ModularAI decision episodes.
Run the language profile from the sibling ModularAI repository.

~~~powershell
docker compose --profile language up -d --build
$body=@{workspace_id="composition-73547c7d-4a9e-4909-869f-354e770250fb";plan_id="308ba1ef-aa11-5dec-8fb8-c34d4370c651"} | ConvertTo-Json
$result=Invoke-RestMethod -Method Post -Uri http://127.0.0.1:18082/explain -ContentType application/json -Body $body
$result.explanation
$result.claims
~~~

Replace the sample IDs with a selected plan from GET /workspaces/{workspace_id}/episodes
on the workspace API. POST /explain returns sentence-level sources, a readable
explanation, the configured model and the recorded Bayesian routing decision
when present. Inspect /docs for interactive requests.

The service fetches one episode, checks the observation, symbolic reflection,
belief, optional prediction and plan links, and constructs supported sentences.
The model chooses the order and phrasing of the summary via structured decoding.
Option comparisons use fixed wording. Numbers are rounded for display.
This constrains generation to the supplied record. It cannot verify the accuracy
of upstream facts. Render text as untrusted plain text.

The default local model is Qwen2.5 0.5B Instruct through llama.cpp. Initial
startup downloads weights. To run independently, install requirements.txt
and start uvicorn app:app. Configure WORKSPACE_URL, LLM_BASE_URL (including
/v1), LLM_MODEL and optional LLM_API_KEY. The provider must support Chat
Completions with strict JSON schema. A remote provider receives candidate
sentences including action names, observed effects and financial or outcome
values. Use only with authorization. The model has no tools. Only /ask can submit observations.

Missing plans return 404, inconsistent traces return 422 and upstream failures
or invalid model output return 502. The service limits upstream responses to
4 MiB. Keep this unauthenticated prototype on a trusted local network.

For a live regression test use the composition workspace ID printed by
ModularAI's composition_smoke.py --decision --simulation --routing.

~~~powershell
docker compose --profile language exec -T linguistic python smoke.py <workspace_id>
~~~

## Natural-language decision requests

Run from ModularAI with the sibling linguistic repository present. The
smoke test creates synthetic workspaces and prints the working workspace ID.

~~~powershell
docker compose --profile simulation --profile language up -d --build
docker compose --profile language exec -T linguistic python cycle_smoke.py
~~~

Use the printed ID for $ws and keep the request ID stable for retries.

~~~powershell
$body = @{
  workspace_id = $ws
  request_id = [guid]::NewGuid().ToString()
  text = 'Machine 42 has started vibrating excessively. We have a maintenance budget of $100. What should we investigate first?'
} | ConvertTo-Json
$base = 'http://127.0.0.1:18082'
Invoke-RestMethod "$base/comprehend" -Method Post -ContentType application/json -Body $body
$answer = Invoke-RestMethod "$base/ask" -Method Post -ContentType application/json -Body $body
$answer.explanation
$answer.claims
~~~

POST /comprehend previews a recommendation request without writes. POST /ask
reinterprets the text, submits a ready observation and follows the exact
observation → reflection → belief → plan chain to POST /explain logic.
It can create evidence goals but never executes the recommended action.
A pending response after 25 seconds of polling can be retried with the
same body. Use a new request ID for changed inputs. Conflicting observation
content returns 409. A blocked response points to a reasoning gap.
A needs_clarification response creates no observation.

Configure a workspace by submitting calibrated causal facts and a
constraint.v1 item via POST /items. Example constraint data.content follows.

~~~json
{
  "language_profile": {
    "entity": "Machine 42",
    "aliases": ["vibrating excessively", "excessive vibration"],
    "explain": {"effect": "excess vibration", "leak": 0.02},
    "actions": [
      {"name": "Check alignment", "cause": "misalignment", "cost": 70,
       "if_present": 500, "if_absent": 0}
    ]
  }
}
~~~

GET /workspaces/{workspace_id}/language-profiles returns selected profiles
(up to 32). Use distinct effects or workspaces where different entities have
different causal models. The ontology matches by effect within a workspace.
Use trusted profiles with comparable payoffs and costs in one unit.

The parser requires one named entity, a configured effect or alias, an
English recommendation request and one explicit whole-unit budget. Qwen
classifies intent after deterministic matching. Arbitrary paraphrases,
currency conversion and multiple objectives are outside this version.
The model receives the question and matched labels. The observation stores
structured fields and the profile reference. Keep the service on a trusted
network and review provider settings before sending sensitive questions.

### Simulate before recommending

Add an optional scenario to the language profile to allow simulation. Its
actions must repeat the profile's names, causes and costs. The remaining
fields follow the forward simulation service.

~~~json
"scenario": {
  "horizon": 24, "trials": 2000, "seed": 42,
  "actions": [
    {"name": "Check alignment", "cause": "misalignment", "cost": 70,
     "loss": 800, "mean_time_to_loss": 12, "delay": 22, "duration": [1, 3],
     "effectiveness": 0.9, "disruption_per_time": 4}
  ]
}
~~~

Mention simulation in a full request, or follow up in a conversation with
"Can you simulate those options before recommending one?" The observation then
carries simulation instead of decision and simulated payoffs replace
if_present and if_absent. Later budget changes stay simulated until a new
full request. A profile without a scenario prompts clarification.

### Report findings

Rule out or confirm a cause in a conversation, or inside a full request.

- "There was no recent deploy. What should we check next?"
- "We ruled out the cache failure"
- "We confirmed a bad deploy"
- "Forget the findings" clears them. A new full request also starts fresh.

Findings accumulate in the conversation and stay in force when the budget
changes or options are simulated. They are stored on each observation under
explain.findings as {"bad deploy": false} and passed to the Bayesian network
as evidence, so the other causes are updated too. A finding about a cause
without calibrated facts blocks with unknown_findings.

Cause names are recognized as written. Add optional cause_terms to a language
profile for other wording. Aliases name the cause itself. The absence of a
requires entry rules the cause out, but its presence confirms nothing.

~~~json
"cause_terms": [
  {"cause": "bad deploy", "aliases": ["faulty release"], "requires": ["recent deploy"]}
]
~~~

Uncertain wording such as "it might not be the cache" prompts clarification.

### Report results in conversation

After a recommendation, say how it went.

- "The rollback didn't work" or "Restarting the connection pool fixed it"
- "It worked" refers to the recommended action

Learning needs a confirmed cause, because a failed fix can also mean the cause
was wrong. If the cause is open the service asks "Was bad deploy confirmed as
the cause?" Yes records a verified trial. No rules the cause out. Not sure
records the result without learning from it. Only report interventions that
finished in time. The first report on a plan is final.

A failed action is left out for the rest of the incident, so "What should we
try next?" moves on. A new full request considers it again. Add learning to a
profile with a scenario to use verified trials in later simulations. Direct
decisions contribute trials but keep using the recorded payoffs.

~~~json
"learning": {"cohort": "checkout-v1", "prior_weight": 4},
"action_terms": [{"action": "Roll back the deploy", "aliases": ["rollback"]}]
~~~

These reports have no actual_net, so their net_error is null. Post to the
episode's outcome endpoint instead to include a measured value.

## Interviews

interview.py handles workspaces with an interview_profile (see Interview about
symptoms in the ModularAI README). It needs a conversation_id. A turn returns
asking with a question, or assessed with the result. likely lists every condition
with its probability, answers lists each reply and how it was read, and note must
be shown to the user. Workspaces without such a profile behave as before. The
provider must return logprobs, which give the chance that a reply means yes.

opening.py finds answers already given in the first message, using EMBEDDINGS_URL
to shortlist questions. The first turn lists them in picked_up. If the message has
none of the complaint's known phrases, the model decides whether it is about the
complaint, but only in workspaces without language profiles. opening.py also reads
corrections to recorded answers. A reply counts as one only if it is closer in meaning to
a recorded question than to the one on screen, or uses its needs words, and the model
reads it against the record. The interview state lists them under fixed. The stateless /ask
path uses the known phrases only.

~~~powershell
docker compose --profile language exec -T linguistic python test_interview.py
~~~

## Semantic fallback

Run ModularAI with the semantic, language and simulation profiles to enable
semantic recall. Set SEMANTIC_URL to the recall service base URL if running
standalone. Exact matches continue to work without it.

Entity names and optional entity_aliases are matched explicitly. If the
effect has no literal match, the service sends the symptom phrase, canonical
entity and workspace ID to POST /recall. Put the observation first, for
example "Machine 42 is shaking. We have a budget of $100. What should we
investigate first?" A unique supported result supplies the existing profile.
The observation records the matched term, similarity, encoder and supporting
fact IDs under data.content.language.semantic. The score is a retrieval
heuristic. Missing or uncertain matches prompt clarification. A preview
can populate the vector cache without submitting an observation.

## Conversation turns

Add a stable conversation_id (1–100 letters, digits, underscores or hyphens)
to /ask or /comprehend. Omit it for independent questions. Each new turn
needs a fresh request_id UUID. The optional expected_revision starts at 0.
Preview returns the current revision without writing. Each accepted /ask
advances it once, including clarification and history turns.

Try these in order in a cycle_smoke workspace with semantic recall enabled.

1. Machine 42 is shaking. We have a budget of $100. What should we investigate first?
2. What if we only have $50?
3. Have we encountered this problem before?

An explicit new case needs its own budget. Answer a missing budget with
a single amount like $50. A budget change after a decision creates a new
observation with the same incident_id. inherited maps fields to request IDs.
History lists up to 20 recent matching plans with citations and counts all
matching incidents and reports across the workspace. A report can be a deferral.

Retry pending calls with the identical body. A busy conversation, stale
revision or changed retry returns 409. GET the workspace API at
/workspaces/{workspace_id}/conversations/{conversation_id} to see revision,
pending request ID and focus. A completed retry returns its saved answer.
These are constrained English patterns. Ambiguous requests can clear focus.

### Switching and correcting a topic

The adapter remembers the active profile and one previous distinct incident
in the same conversation. Use configured names, aliases and conditions.

- “Actually, I meant $50” creates a linked correction with corrects set to
  the earlier observation ID. A same-profile correction keeps the incident.
  Both plans remain available. No reported outcome is changed.
- “What about Press B?” asks for a condition. “Excessive vibration” then
  asks for a fresh budget. “I meant Machine 43” can reuse the current
  condition if the new profile uniquely supports it, with a fresh budget.
- “Back to Machine 42” or “the other machine” returns focused without
  planning. A shared condition can prompt a choice. Name one machine
  before supplying an amount or asking about history.

Short references use a bounded English grammar in attention.py. Full
decision requests still go through comprehend.py. See the ModularAI
conversation_smoke.py test without arguments for the two-machine trial.
