# Linguistic

A read-only English explanation service for ModularAI decision episodes.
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
values. Use only with authorization. No model tools or workspace writes.

Missing plans return 404, inconsistent traces return 422 and upstream failures
or invalid model output return 502. The service limits upstream responses to
4 MiB. Keep this unauthenticated prototype on a trusted local network.

For a live regression test use the composition workspace ID printed by
ModularAI's composition_smoke.py --decision --simulation --routing.

~~~powershell
docker compose --profile language exec -T linguistic python smoke.py <workspace_id>
~~~
