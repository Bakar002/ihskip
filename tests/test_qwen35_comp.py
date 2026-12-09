"""Qwen3.5 (hybrid) compatibility for the @bias / @biasfold COMPENSATION path, under transformers>=5.
Tiny random text model, CPU. The CompContext fit + hook + fold must work on both a DeltaNet (linear_attention)
skip base and a full-attention skip base, with cache consistency; @biasfold must match the @bias hook."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import transformers
assert int(transformers.__version__.split(".")[0]) >= 5, f"run under transformers>=5, got {transformers.__version__}"
import torch
from transformers.models.qwen3_5 import configuration_qwen3_5 as C, modeling_qwen3_5 as M
from ihskip import core as K, compensate as COMP

cfg = C.Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=8,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_num_key_heads=2, linear_num_value_heads=4)
torch.manual_seed(0)
model = M.Qwen3_5ForCausalLM(cfg).eval()
sk = K.LayerSkipper(model)
assert cfg.layer_types[2] == "linear_attention" and cfg.layer_types[3] == "full_attention"
ids = torch.randint(0, 128, (48, 24)); fit_ids, sel_ids = ids[:32], ids[32:]
logits = lambda: model(input_ids=sel_ids[:4], use_cache=False).logits.detach()
COMP.C0_GRID = (1e-6, 1e-3, 1e-1); COMP.RANK = 4
ctx = COMP.CompContext(model, None, sk, ["Full", "L2", "L2@bias", "L2@biasfold", "L3@bias"],
                       fit_ids=fit_ids, sel_ids=sel_ids, log=lambda *a: None)
assert ctx.active
ctx.apply("Full"); full = logits()
ctx.apply("L2"); plain = logits()
assert not torch.allclose(full, plain)
ctx.apply("L2@bias"); hook = logits()
assert len(ctx.handles) == 1 and not torch.allclose(hook, plain)
enc = dict(input_ids=sel_ids[:1, :5]); kw = dict(max_new_tokens=6, do_sample=False, pad_token_id=0)
assert (model.generate(**enc, use_cache=True, **kw) == model.generate(**enc, use_cache=False, **kw)).all()
ctx.apply("L2@biasfold"); fold = logits()
assert len(ctx.handles) == 0 and torch.allclose(hook, fold, atol=1e-4), (hook - fold).abs().max()
ctx.apply("L3@bias"); assert not torch.allclose(logits(), full)   # full-attention base
ctx.apply("Full"); assert torch.allclose(logits(), full)
ctx.clear(); sk.set([])
print("ALL OK")
