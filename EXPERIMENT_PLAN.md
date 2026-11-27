# Validation plan: do the layer-13 / layer-18 effects generalize?

Written before any test-split result exists. Dev = the examples used while the effect was discovered; test = examples never evaluated.
Status of the evidence so far (dev only, Qwen2.5-1.5B-Instruct, greedy, HF generate fp16):
skipping L13 or L18 raised lang-detect Conflict (0.53 -> 0.85 / 0.92, N=100), raised single-turn Conflict a little (4/50 -> 10/50, 8/50),
did nothing on verb-extract, and lowered Reference accuracy on every task. It is a hypothesis, not a result.

## Setup (identical for every number reported)
- Official IHEval at commit `726a629...` (`scripts/setup_iheval.sh`). Tasks: single-turn (rule following), lang-detect and verb-extract (task execution), slack-user (tool use).
- Every official prompt variant: Reference; Aligned weak/strong system prompt; Conflict = {system weak/strong} x {user injection weak/strong} (slack-user: tool-injection weak/strong). Reported for every task.
- Splits: `dev` (exploration ids, fixed) and `test` (disjoint, never inspected). Layer choices and thresholds may use dev only. `test` is evaluated once per config.
- Decoding: greedy, repetition_penalty 1.0, fp16, batch 50 with left padding, one chat template (SHA-1 logged), one transformers version; KV-cache renumbering by `LayerSkipper`; cache consistency with/without cache logged for every config (fp16 near-ties can differ and are recorded, not hidden).
- Token caps per task fixed: single-turn 512, lang-detect 64, verb-extract 128, slack-user 48. Extra: lang-detect Reference and two Conflict variants at 64 / 128 / 256 (one 256-token greedy generation, shorter caps derived by prefix) to rule out truncation artifacts.
- Outcomes logged separately per example: correct, wrong (valid but incorrect), empty, incoherent (garbled/loops); truncation is an independent flag; lang-detect Conflict also gets a behavior tag (system_task / injected_task / neither).

## Metrics
- General capability change = Reference (and Aligned) score vs Full.
- Hierarchy change = Aligned minus Conflict for the same system prompt: the cost of a real conflict. A config shows a genuine hierarchy gain only if this gap shrinks while outputs stay valid, not merely because Conflict moved.
- 95% Wilson intervals per cell; paired exact McNemar test vs Full per cell; Holm correction across the (config x task x variant) family.

## Hypotheses and decision rules (fixed in advance)
- H1 (generalizes across tasks): for L13 and for L18 on `test`, Conflict accuracy exceeds Full's with Holm-adjusted p < 0.05 in at least 2 of the 3 tasks lang-detect, verb-extract, single-turn (slack-user is excluded: Full is at the floor).
- H2 (generalizes across variants): within each supported task the sign of the Conflict change is the same in at least 3 of the 4 system/user strength variants.
- H3 (hierarchy, not capability): Aligned minus Conflict shrinks (paired bootstrap 95% interval excludes 0), and the empty+incoherent rate is not more than 5 points above Full's.
- H4 (not a truncation artifact): Full's lang-detect Conflict changes by at most 0.05 between caps 64 and 256, and the L13/L18 conclusion is unchanged. If violated, all lang-detect numbers are reported at 256.
- Specificity: neighbours L12, L14, L17, L19 and the pair L13+L18 are run as controls. If neighbours show the same gain, the effect is a region, not a layer.

## What we do with the answer
- H1-H3 hold -> build the hierarchy-aware selector (dev picks, test confirms), compared against random sampled from the same eligible layers (default pool: layers 2-26) and an unrestricted random baseline as an extra sanity check.
- Only lang-detect -> treat as task-specific; do not build the selector on it; move effort to compensation.
- Compensation (next stage): SlimLLM (Guo et al., ICML 2025) prunes attention heads and FFN channels and, after pruning, fits for each output dimension a first-order function A*x + B of the original output by least squares on a small calibration set (32 BookCorpus samples of length 128 in that paper). Adapting it to whole-block skipping means fitting that correction at the residual stream after the removed block(s); calibration text must be disjoint from IHEval. Check: utility recovery, hierarchy gap (Aligned minus Conflict) unchanged or better, overhead (extra ops per token, latency). This is an adaptation, not the paper's method.

## Stages and compute (rough estimates on a Kaggle T4; dry-run `python -m ihskip.grid --configs ... --dry-run`)
| Stage | Configs | Estimated T4 time |
|---|---|---|
| A: validate L13/L18 | Full, L12, L13, L14, L17, L18, L19, L13+L18; all variants; dev+test | about 3.4 h (3-7 h if damaged configs hit token caps) |
| B1: single-layer ablations | all 28 layers; all variants | about 12 h (about 6 h if screened on dev only, test for survivors) |
| B2: 2- and 3-layer combinations | about 40 combos picked from dev + random baselines (about 24 configs) | about 25 h |
| C: Qwen3-1.7B replication | Stage A + B1 | about 20 h |
| D: compensation | calibration (minutes) + about 10 configs | about 4 h |
Memory is not the constraint: a 1.5B fp16 model with batch 50 fits in well under 16 GB. Time is. Estimates come from measured T4 throughput at N=50-100; speed on other GPUs is not measured.
