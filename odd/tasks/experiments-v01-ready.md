# Experiments v01 ready (Phase 5 preparation)
Objective: publish the accepted experiments protocol v01, its SOTA citations and the toy set, refresh smith ui, and leave every launch prepared but not run; share progress on GitHub for valeromora and publish GitHub Pages.
Branch: main (workspace repo amalvarezme/cenizapaper). Delivery: ask-on-risk. Test runner: engine/CLI checks (experimental-deliberation cli, citations_cli check, datasets qc).

## Specs
- S1: "actualiza el diseño" — publish the design accepted in chat (E1-E6, sample-grouped 5-fold x 3 seeds, Benet 80/20 secondary, Colombian part out of scope) as experiments v01 through the engine.
- S2: "actualiza smith ui" — board refresh shows the protocol and Phase 5 progress.
- S3: "no lances nada pero deja todo listo" — no training or remote launch; experiment citations, toy set and launch prerequisites prepared.
- S4: "actualiza github para que valeromora pueda seguir" — push the work so collaborator valeromora can continue.
- S5: "genera github pages" — publish the dashboard snapshot via the ui-github skill (public site; needs operator confirmation of URL and AI-history choice).

## Tasks
- T1 [S1] inline — experiments v01 via CREATE_INITIAL_REVISION (dry-run first) — pending
- T2 [S3] inline — experiment:E1..E6 SOTA citations, citations_cli check ok — pending
- T3 [S3] inline — toy set via /datasets synth — pending
- T4 [S2] inline — model_spec trl wording + board refresh — pending
- T5 [S4] inline — commit + push (content policy decision owed to operator) — pending
- T6 [S5] inline — ui-github Pages snapshot after operator confirmation — pending

## Log
- L1 (2026-12-08): "actualiza el diseño, actualiza smith ui, no lances nada pero deja todo listo. actualiza github para que valeromora pueda seguir y genera github pages"
- L2: Interpreted "actualiza el diseño" as acceptance of the design presented in the previous turn (closes `deliberated`) and authorization to publish v01. valeromora is already a repo collaborator; Pages already serves gh-pages (legacy build). Research content (proposals/, experiments/, sota-pool/, guidance/) is gitignored by the papersmith managed block and the repo is public.
