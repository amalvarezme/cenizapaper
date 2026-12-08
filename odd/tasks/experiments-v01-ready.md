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
- T1 [S1] inline — experiments v01 via CREATE_INITIAL_REVISION (dry-run first) — done: experiments/experiments-kernel-vit-ash-protocol-v01.md sha256 0d34cb18…
- T2 [S3] inline — experiment:E1..E6 SOTA citations, citations_cli check ok — done (owed [], atlas coverage complete); commit c06d643
- T3 [S3] inline — toy set — done: datasets synth has no image kind, so scripts/volcash_toy.py (seed 0, 320 images, reproducible sha256) registered as role toy; commit c06d643
- T4 [S2] inline — model_spec trl wording + board refresh — done (Phase 5 ACTIVE, protocol yes, citations 6/6)
- T5 [S4] inline — commit + push — done: research content re-included below the managed marker (no copyrighted PDFs/full texts); pushed b1dca77 to origin/main
- T6 [S5] inline — ui-github Pages snapshot — done: gh-pages 88f3065, https://amalvarezme.github.io/cenizapaper/ answers 200; no email/home path in snapshot

## Log
- L1 (2026-12-08): "actualiza el diseño, actualiza smith ui, no lances nada pero deja todo listo. actualiza github para que valeromora pueda seguir y genera github pages"
- L2: Interpreted "actualiza el diseño" as acceptance of the design presented in the previous turn (closes `deliberated`) and authorization to publish v01. valeromora is already a repo collaborator; Pages already serves gh-pages (legacy build). Research content (proposals/, experiments/, sota-pool/, guidance/) is gitignored by the papersmith managed block and the repo is public.
- L3: v01 published via engine; data-paper source created as own-words card (no URLs/tables). Real VolcAshDB download not done (needs explicit download consent). Asked operator whether to publish research content (proposals/, experiments/, sota-pool/, sidecars; never copyrighted PDFs or ingested full texts) on the public repo and Pages.
- L4 (2026-12-08): operator chose "Todo + Pages con IA (Recommended)". Pushed main b1dca77; Pages published with masked AI history. /api/pdf absent (no paper yet). Pending, needs consent: VolcAshDB figshare download, then qc/prepare. Next launch steps (replication, PoC) not run per S3.
