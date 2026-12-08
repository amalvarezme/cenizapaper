# kernel-vit-sota-proposal
Objective: extend the SOTA with kernel-enhanced vision transformers, scout test datasets and toy sets, then run proposal deliberation and refresh `smith ui`.
Branch: main (paper workspace; research content is gitignored). Delivery: local. Runner: smith checkers (check_atlas, citations_cli, smith status).

## Specs
- S1 SOTA: "revisa tambien modelos basados en visual transformers mejorados con kernles para hacerlos mas eficientes, buen rendimienro y pocas capas, explora mejoras alrededor de deep kerbels, shallow kernels y vidual transformers para imagenes, actualiza sota". Done when the pool (`sota-pool/candidates.json`) and the atlas include these references and `check_atlas.py` passes.
- S2 Datasets: "busca bases de datos que podamos usar para las priebas". Done when ranked candidates carry license decisions.
- S3 Toy sets: "mira que datasets toy sets puedes construir". Done when toy-set options are reported, with what smith `synth` supports.
- S4 Proposal: "luego lanza proposal deliberarion". The operator gates each revision.
- S5 Dashboard: "contruye y actualiza el smith ui, con arbol de problemas, pilares, hipotesis y novedades". Done when `.papersmith/model_spec.json` holds `novelty.problem_tree`, the pillars and the hypotheses, and the board is refreshed.

## Tasks
- T1 S1 sota-scout extension pass, then sota-grapher redraw — delegated — done: pool 40, atlas 40 systems, check_atlas exit 0
- T2 S2 dataset-scout search and license — delegated — done: 12 license decisions (8 allowed, 4 refused); main dataset is volcashdb-2025 (Figshare, CC-BY-4.0)
- T3 S3 toy-set options — inline — done: smith synth covers only tabular classification and EEG; image toy options reported to the operator
- T4 S4-S5 proposal-deliberation steps 1-2 (tree, pillars, hypotheses, novelties), SOTA citations and board refresh — inline — done (r01 created; merge, check_atlas, citations check and idea_sync green; board refreshed). Mathematics (step 3) and judge-reviewer remain.

## Log
- L1 (2026-12-07) "antes de la peopuesta, revisa tambien modelos basados en visual transformers mejorados con kernles para hacerlos mas eficientes, buen rendimienro y pocas capas, explora mejoras alrededor de deep kerbels, shallow kernels y vidual transformers para imagenes, actualiza sota y tambein busca bases de datos que podamos usar para las priebas y mira que datasets toy sets puedes construir. luego lanza proposal deliberarion, contruye y actualiza el smith ui, con arbol de problemas, pilares, hipotesis y novedades"
- L2 The pool already has 7 families, which is the checker's maximum (POOL_FAMILIES_OUTSIDE_3_7). The kernel/ViT references therefore go into F4, which is renamed to cover vision transformers. Its 6 existing members are unchanged.
- L3 (2026-12-07) "si acepto, crea la r01 y actualiza smith ui". The operator accepted the problem tree, pillars C1-C3, hypotheses H1-H3 and novelties as presented.
- L4 r01 = proposals/research-concept-kernel-attention-shallow-vision-transformers-for-calibrated-r01.md. Wrote the overlay .sky.json (14 planets, 8 links, pillars, hypotheses, problem_tree), .papersmith/model_spec.json, citations.json (10 ideas, eligible Q1/Q2 or accepted-lab refs only) and novelty_graph.json. merge_proposal_sky, check_atlas --pool, render, idea_sync and citations check all exit 0; POST /api/board/refresh ok. Phase 4 is at 2 of 5 steps; the board counts citations as step 4, which unlocks after the math step. Next: mathematics (step 3), then the paper-reviewer contribution_type.
- L5 (2026-12-08) "dale, delibera las matemáticas para la r02" → operator: "apruebo" (16 equations plus adjustments a-d). r02 published by deliberation-publish (sha256 7beda969…, COMMITTED, audit PASS, mathDelta.lost empty). The r02 overlay, graph and 16 equation citations were written. idea_sync restated H1 and H3, and the enrichment was refreshed. citations check: 26/26. Board: Phase 4 at 4 of 5; only the judge-reviewer (contribution_type) remains.
- L6 (2026-12-08) "si lanzalo". The paper-reviewer, in proposal mode, classified r02 as Use-Inspired (82). Its forecast: overall 3 (borderline reject), rising to 4 if Q1-Q3 are resolved. Copied verbatim into model_spec.json with contribution_type_revision r02; problems() reports []. The board shows Phase 4 complete and Phase 5 as the current phase. Reviewer questions still open:
  - Q1: latency at equal F1 against a 16-px ViT and the mobile models.
  - Q2: pool lightweight baselines.
  - Q3: H2 arms for temperature scaling, spectral norm only and GP only; the OOD set; the number of ECE bins.
  - Q4: in Eq. 5, are q and k tied, and what is h?
  - Q5: Colombian data and the recovery threshold.
