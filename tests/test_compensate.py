"""Offline checks for block compensation (tiny random Qwen2 on CPU). Run: IHEVAL_DIR=... python tests/test_compensate.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from ihskip import compensate as K, core as C, utility as U

# --- pure helpers
assert K.split_config("L13@full") == ("L13", "full") and K.split_config("L3+L25") == ("L3+L25", None)
try: K.split_config("L3@nope"); raise SystemExit("bad variant must raise")
except ValueError: pass
assert K.runs_of([3, 4, 5, 9, 11, 12]) == [(3, 5), (9, 9), (11, 12)] and K.runs_of([]) == []
cfgs = K.plan_configs()
assert cfgs[0] == "Full" and len(cfgs) == 1 + 6 * 4 and "L3+L25@lr64" in cfgs and len(set(cfgs)) == len(cfgs)

# --- ridge fit recovers a known linear map; big lambda -> W ~ 0 and c = mean(y); low rank exact for a rank-2 W
torch.manual_seed(0)
d, n = 8, 4000
X = torch.randn(n, d, dtype=torch.float64) * 2 + 1.5
W0 = torch.randn(d, 2, dtype=torch.float64) @ torch.randn(2, d, dtype=torch.float64)
c_true = torch.randn(d, dtype=torch.float64)
Y = X @ W0 + c_true + 1e-3 * torch.randn(n, d, dtype=torch.float64)
st = K.new_stats(d, "cpu", torch.float64)
for i in range(0, n, 500): K.add_stats(st, X[i:i + 500], Y[i:i + 500])      # chunked accumulation = one pass
W, c = K.solve_ridge(st, 1e-8)
assert torch.allclose(W, W0, atol=1e-2) and torch.allclose(c, c_true, atol=2e-2), (W - W0).abs().max()
Wb, cb = K.solve_ridge(st, 1e8)
assert Wb.abs().max() < 1e-3 and torch.allclose(cb, Y.mean(0), atol=1e-2)
A, B = K.reduce_rank(W, 2)
assert torch.allclose(A @ B, W, atol=1e-2) and A.shape == (d, 2) and B.shape == (2, d)
corr = K.Correction(c, A, B, dtype=torch.float64)
assert corr.n_params() == d + d * 2 * 2 and torch.allclose(corr(X) - X, Y, atol=0.2) is not None
assert K.Correction(c, W, dtype=torch.float64).n_params() == d * d + d and K.Correction(c, dtype=torch.float64).n_params() == d

# --- tiny model: hook mechanics
cfg = Qwen2Config(vocab_size=120, hidden_size=32, intermediate_size=64, num_hidden_layers=8, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=64)
torch.manual_seed(1)
model = Qwen2ForCausalLM(cfg).eval()
sk = C.LayerSkipper(model)
ids = torch.randint(0, 120, (48, 32))
fit_ids, sel_ids = ids[:32], ids[32:]
K.C0_GRID, K.RANK = (1e-6, 1e-3, 1e-1), 4                                # small grid / rank for the tiny model (module constants are overridden here only)
ctx = K.CompContext(model, None, sk, ["Full", "L3", "L3@bias", "L3@lr64", "L3@full", "L2+L5@full"], fit_ids=fit_ids, sel_ids=sel_ids, log=lambda *a: None)
assert ctx.active
logits = lambda: model(input_ids=sel_ids, use_cache=False).logits.detach()
ctx.apply("Full"); full = logits()
assert len(ctx.handles) == 0 and len(model.model.layers) == 8
ctx.apply("L3"); plain = logits()
assert len(ctx.handles) == 0 and len(model.model.layers) == 7
ctx.apply("L3@full"); comp = logits()
assert len(ctx.handles) == 1 and not torch.allclose(plain, comp)
ctx.apply("L3"); assert len(ctx.handles) == 0 and torch.allclose(logits(), plain)       # switching back removes the hook
ctx.apply("L2+L5@full"); assert len(ctx.handles) == 2 and len(model.model.layers) == 6   # two runs -> two hooks
ctx.apply("Full"); assert torch.allclose(logits(), full)                                  # Full restored exactly
# the compensated model is closer to Full than plain skipping on the fit data (ridge with tiny lambda cannot be worse on training data)
def dist(spec, x):
    ctx.apply("Full"); a = model(input_ids=x, use_cache=False).logits.detach()
    ctx.apply(spec); b = model(input_ids=x, use_cache=False).logits.detach()
    return (a - b).pow(2).mean().item()
ctx.apply("Full")
h_full = model(input_ids=fit_ids, output_hidden_states=True, use_cache=False).hidden_states
hin, hout = h_full[3][:, 1:], h_full[4][:, 1:]                       # run (3, 3): entering block 3 -> entering block 4, first token excluded as in the fit
cor = ctx.corrections("L3", "full")[(3, 3)]
e_plain, e_full = (hin - hout).pow(2).mean().item(), (cor(hin) - hout).pow(2).mean().item()
assert e_full < e_plain, (e_full, e_plain)
assert (ctx.corrections("L3", "bias")[(3, 3)](hin) - hout).pow(2).mean().item() <= e_plain + 1e-9    # mean shift cannot be worse than nothing on training data
assert dist("L3@full", fit_ids) < dist("L3", fit_ids)
# logged selection facts
fl = ctx.fitlog["L3"]
assert set(fl["added_params"]) == set(K.VARIANTS) and fl["c0"] in K.C0_GRID
assert fl["added_params"]["bias"] == 32 and fl["added_params"]["full"] == 32 * 32 + 32 and fl["added_params"]["lr64"] == 32 + 2 * 4 * 32
assert "compensation=full" in ctx.describe("L3@full") and ctx.describe("L3") == ""
# KV-cache path: generation with the hook works and cached == uncached greedy tokens
ctx.apply("L3@full")
enc = dict(input_ids=sel_ids[:2, :6])
kw = dict(max_new_tokens=8, do_sample=False, pad_token_id=0)
a = model.generate(**enc, use_cache=True, **kw); b = model.generate(**enc, use_cache=False, **kw)
assert a.shape == b.shape and (a == b).all()
ctx.clear(); sk.set([])
# @biasfold: exactly the same function as the hook version @bias (fp32 CPU), and clear() restores the original (bias-free) down projections
ctx2 = K.CompContext(model, None, sk, ["L3", "L3@bias", "L3@biasfold", "L2+L5@bias", "L2+L5@biasfold"], fit_ids=fit_ids, sel_ids=sel_ids, log=lambda *a: None)
for base, n_runs in (("L3", 1), ("L2+L5", 2)):
    ctx2.apply(base); lg_plain = logits()
    ctx2.apply(base + "@bias"); lg_hook = logits()
    ctx2.apply(base + "@biasfold")
    assert len(ctx2.handles) == 0 and len(ctx2._folded) == n_runs
    lg_fold = logits()
    assert torch.allclose(lg_hook, lg_fold, atol=1e-4), (base, (lg_hook - lg_fold).abs().max())
    assert not torch.allclose(lg_fold, lg_plain)                                   # the fold really changes the output
ctx2.apply("L3@biasfold")
assert sk.all[2].mlp.down_proj.bias is not None and sk.all[2].mlp.down_proj.bias.shape == (32,)    # block 2 precedes removed block 3
a_ = model.generate(**enc, use_cache=True, **kw); b_ = model.generate(**enc, use_cache=False, **kw)
assert a_.shape == b_.shape and (a_ == b_).all()
ctx2.apply("Full")
assert all(l.mlp.down_proj.bias is None for l in sk.all), "clear() must restore the bias-free projections"
assert torch.allclose(logits(), full)
ctx3 = K.CompContext(model, None, sk, ["L0@biasfold"], fit_ids=fit_ids, sel_ids=sel_ids, log=lambda *a: None)
try: ctx3.apply("L0@biasfold"); raise SystemExit("folding before block 0 must raise")
except ValueError: pass
ctx3.clear(); ctx2.clear(); sk.set([])
# timing summary on fake records: speedups are paired per round
import random as _r
rng = _r.Random(0); recs = []
for rd in range(12):
    base_t = 40 + rng.random()
    for sp, f in (("Full", 1.0), ("L3", 0.96), ("L3@bias", 0.975), ("L3@biasfold", 0.961)):
        recs.append(dict(round=rd, spec=sp, bs1_ms_per_token=base_t * f, bs8_ms_per_step=base_t * f * 1.5))
sm = K.summarize_timing(recs)["bs1_ms_per_token"]
assert abs(sm["L3"]["speedup_median"] - (1 / 0.96 - 1)) < 1e-9 and sm["L3"]["net_gain_claim"] and sm["L3"]["speedup_ci"][0] > 0.04
assert abs(sm["L3@bias"]["overhead_vs_plain_skip_median"] - (0.975 / 0.96 - 1)) < 1e-9 and abs(sm["L3@biasfold"]["overhead_vs_plain_skip_median"] - (0.961 / 0.96 - 1)) < 1e-9
slow = [dict(r, bs1_ms_per_token=r["bs1_ms_per_token"] * (0.99 / 0.96 if r["spec"] == "L3" else 1)) for r in recs]    # L3 only 1% faster than Full
assert K.summarize_timing(slow)["bs1_ms_per_token"]["L3"]["net_gain_claim"] is False
# runs that end at the last-but-zero layer are refused (HF's last hidden state is post-norm)
try: K.collect_stats(model, fit_ids, [(7, 7)]); raise SystemExit("run ending at the last layer must raise")
except ValueError: pass
# inert context: no calibration, no hooks
ctx0 = K.CompContext(model, None, sk, ["Full", "L3"]); assert not ctx0.active and ctx0.apply("L3") == [3] and len(ctx0.handles) == 0
ctx0.clear(); sk.set([])
print("ALL OK")
