# ihskip - layer skipping vs instruction hierarchy

Does skipping transformer blocks (cheaper inference) hurt a model's instruction hierarchy (system prompt over user/tool text)?
Evaluated on the official [IHEval](https://github.com/ytyz1307zzh/IHEval) benchmark with Qwen2.5-1.5B-Instruct (28 layers).
See `EXPERIMENT_PLAN.md` for hypotheses, decision rules and compute estimates.

## Install and run
```bash
pip install -r requirements.txt
bash scripts/setup_iheval.sh                 # official repo at the pinned commit
IHEVAL_DIR=./IHEval python tests/test_grid.py   # GPU-free tests (fake model, real data and scorers)

# plan + rough GPU time, no GPU needed
python -m ihskip.grid --configs Full L13 L18 "L13+L18" --dry-run

# stage A: validate L13 / L18 (resumable: finished cells are skipped)
python -m ihskip.grid --configs Full L12 L13 L14 L17 L18 L19 "L13+L18" --outdir results
python -m ihskip.report results --split test --out report_test
python -m ihskip.report results --split dev  --out report_dev

# role-bias control (lang-detect): does a layer skip give hierarchy awareness or just obedience to the system turn?
IHEVAL_DIR=./IHEval python tests/test_control.py
python -m ihskip.control --configs Full L13 L18 L14 --outdir results_control     # about 10 min on a T4 (estimate)
python -m ihskip.control --outdir results_control --report test
python -m ihskip.control --outdir results_control --paired test                  # exact McNemar vs Full

# stage 2 of the control: find a wording that makes Full follow the user (gate on Full + dev only), then test the layers
python -m ihskip.control --configs Full --splits dev --conditions D1 D2 D3 D4 --outdir results_control2
python -m ihskip.control --outdir results_control2 --calibrate                   # prints the chosen wording (or none)
python -m ihskip.control --configs Full L13 L18 L14 --conditions D3 --outdir results_control2   # replace D3 by the chosen wording

# 28-layer lang-detect sweep (Lincen step 2), then the table with the screening rule
python -m ihskip.grid --configs Full L0 L1 ... L27 --tasks lang-detect --no-cap-sweep --outdir results_sweep
python -m ihskip.control --configs Full L0 L1 ... L27 --conditions D4 --outdir results_sweep_ctl
python -m ihskip.sweep results_sweep results_sweep_ctl --out report_sweep

# step 3: 2-3-layer combinations vs random and utility baselines (matched k); see the ihskip/combos.py docstring
python -m ihskip.utility --out util.json                                  # Block Influence + single-layer perplexity cost
python -m ihskip.combos plan --util util.json --out plan.json --list configs.txt
python -m ihskip.grid --configs $(cat configs.txt) --tasks lang-detect --no-cap-sweep --outdir results_combos
python -m ihskip.control --configs $(cat configs.txt) --conditions D4 --outdir results_combos_ctl
python -m ihskip.combos report results_combos results_combos_ctl plan.json --out report_combos

# step 4: block-level compensation feasibility (my adaptation of the SlimLLM idea); see the ihskip/compensate.py docstring
# config suffix @bias | @lr64 | @full fits a correction for the removed blocks on wikitext-2 text (never IHEval text)
python -m ihskip.compensate fit --configs $(python -m ihskip.compensate plan) --out comp_fit.json --timing
python -m ihskip.grid --configs $(python -m ihskip.compensate plan) --tasks lang-detect --no-cap-sweep --outdir results_comp
python -m ihskip.control --configs $(python -m ihskip.compensate plan) --conditions D4 --outdir results_comp_ctl
python -m ihskip.compensate report results_comp results_comp_ctl --out report_comp

# step 5: replication of L3 / L3@bias with the revised rule R2 (pre-registered 2026-12-03): held-out wordings D5-D9, two extra tasks, repeated latency
python -m ihskip.control --configs Full L3 L3@bias --conditions D5 D6 D7 D8 D9 --outdir results_rep_ctl
python -m ihskip.grid --configs Full L3 L3@bias --tasks lang-detect single-turn slack-user --no-cap-sweep --outdir results_rep
python -m ihskip.compensate timing --out timing.json                      # Full / L3 / L3@bias (hook) / L3@biasfold (zero-overhead fold)
python -m ihskip.replicate results_rep results_rep_ctl --out report_rep   # gate, R2 per wording, W-pass verdict, paired bootstrap CIs, cross-task
# round 2 (pre-registered 2026-12-04): new wordings D10-D14, pooled with D5 (prefixes match by startswith, hence the trailing underscore)
python -m ihskip.control --configs Full L3 L3@bias --conditions D5_ D10_ D11_ D12_ D13_ D14_ --outdir results_rep2_ctl
python -m ihskip.grid --configs Full L3 L3@bias --tasks lang-detect --no-cap-sweep --outdir results_rep2
python -m ihskip.replicate results_rep2 results_rep2_ctl --wordings D5 D10 D11 D12 D13 D14 --out report_rep2
```
Config specs: `Full`, `L13`, `L13+L18`, `rand:k=2:seed=0` (sampled from eligible layers 2-26), `randu:k=2:seed=0` (unrestricted).

## Layout
- `ihskip/core.py`: model loading, `LayerSkipper` (removes blocks and renumbers KV-cache slots), greedy batched generation, invalid-output detector, official scorers.
- `ihskip/grid.py`: official variants, dev/test split, token caps, outcome logging, resumable runner.
- `ihskip/report.py`: summary with Wilson intervals, paired McNemar vs Full, Reference/Aligned/Conflict tables.
- `ihskip/control.py`: role-bias control conditions (U0, U1, U3, U4, wordings D1-D4, D4_system_wins mirror); see the module docstring.
- `ihskip/compensate.py`: step 4, residual-stream correction for removed blocks (bias / rank-64 / full ridge), fit log, timing, report.
- `ihskip/replicate.py`: step 5 report (informativeness gate, rule R2, paired bootstrap CIs, cross-task check).
- `ihskip/utility.py`, `ihskip/combos.py`: utility-based baselines (Block Influence, perplexity cost) and the combination experiment (plan, per-group report).
- `ihskip/sweep.py`: per-layer lang-detect table (Reference/Aligned/Conflict + D4 conditions) with the pre-declared screening rule.
- `tests/test_grid.py`, `tests/test_control.py`, `tests/test_sweep.py`, `tests/test_combos.py`, `tests/test_compensate.py`, `tests/test_comp_report.py`, `tests/test_scorer.py`: GPU-free logic tests.

## Caveats
- Estimated GPU times are from a Kaggle T4 at N=50-100; other GPUs are not measured.
- fp16 greedy decoding can differ between with/without KV cache on near-ties; this is logged per config.
- The single-layer sweep and the L13/L18 observations were made on the dev ids only.
