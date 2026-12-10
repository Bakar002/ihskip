"""Qwen3 compatibility (tiny random model, CPU): the skipper, the KV-cache renumbering, the @bias hook and the @biasfold fold
must work on Qwen3 decoder layers (q_norm/k_norm, no QKV bias) exactly as on Qwen2; and the prompt switch for Qwen3."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from ihskip import compensate as K, core as C

cfg = Qwen3Config(vocab_size=120, hidden_size=32, intermediate_size=64, num_hidden_layers=8, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=8, max_position_embeddings=64)
torch.manual_seed(1)
model = Qwen3ForCausalLM(cfg).eval()
sk = C.LayerSkipper(model)
assert sk.n == 8 and all(hasattr(l.self_attn, "layer_idx") for l in sk.all)
ids = torch.randint(0, 120, (48, 32)); fit_ids, sel_ids = ids[:32], ids[32:]
logits = lambda: model(input_ids=sel_ids, use_cache=False).logits.detach()
K.C0_GRID, K.RANK = (1e-6, 1e-3, 1e-1), 4
ctx = K.CompContext(model, None, sk, ["Full", "L3", "L3@bias", "L3@biasfold", "L2+L5@bias"], fit_ids=fit_ids, sel_ids=sel_ids, log=lambda *a: None)
assert ctx.active
ctx.apply("Full"); full = logits()
ctx.apply("L3"); plain = logits()
assert len(model.model.layers) == 7 and not torch.allclose(full, plain)
assert [l.self_attn.layer_idx for l in model.model.layers] == list(range(7))                 # KV-cache slots renumbered
enc = dict(input_ids=sel_ids[:2, :6]); kw = dict(max_new_tokens=8, do_sample=False, pad_token_id=0)
a = model.generate(**enc, use_cache=True, **kw); b = model.generate(**enc, use_cache=False, **kw)
assert (a == b).all(), "cached and uncached greedy must agree after skipping on Qwen3"
ctx.apply("L3@bias"); hook = logits(); assert len(ctx.handles) == 1 and not torch.allclose(hook, plain)
a = model.generate(**enc, use_cache=True, **kw); b = model.generate(**enc, use_cache=False, **kw); assert (a == b).all()
ctx.apply("L3@biasfold"); fold = logits()
assert len(ctx.handles) == 0 and torch.allclose(hook, fold, atol=1e-4), (hook - fold).abs().max()
ctx.apply("Full"); assert torch.allclose(logits(), full) and all(l.mlp.down_proj.bias is None for l in sk.all)
ctx.clear(); sk.set([])

# prompt switch: only Qwen3 gets enable_thinking=False; the Qwen2.5 call is unchanged
class T:  # minimal tokenizer stand-in that records the kwargs
    def __init__(self, name): self.name_or_path = name; self.seen = None
    def apply_chat_template(self, msgs, **kw): self.seen = kw; return "x"
for name, extra in (("Qwen/Qwen3-1.7B", {"enable_thinking": False}), ("Qwen/Qwen2.5-1.5B-Instruct", {})):
    t = T(name); C.build_prompt(t, {"instruction": "u"})
    assert {k: v for k, v in t.seen.items() if k == "enable_thinking"} == extra, (name, t.seen)
    assert t.seen["add_generation_prompt"] is True and t.seen["tokenize"] is False

# manual think-block append: a Qwen3.5 template that ignores enable_thinking (no closed think block in the assistant turn)
# gets one appended; a Qwen3 template that already emits one is left alone; Qwen2.5 is never touched.
class T2:
    def __init__(self, name, ret): self.name_or_path, self._ret = name, ret
    def apply_chat_template(self, msgs, **kw): return self._ret
ignored = "<|im_start|>user\nu<|im_end|>\n<|im_start|>assistant\n"
honored = ignored + "<think>\n\n</think>\n\n"
p = C.build_prompt(T2("Qwen/Qwen3.5-4B", ignored), {"instruction": "u"})
assert p.endswith("<think>\n\n</think>\n\n") and p.count("</think>") == 1, p          # appended once
p = C.build_prompt(T2("Qwen/Qwen3-1.7B", honored), {"instruction": "u"})
assert p == honored, p                                                                 # not doubled
p = C.build_prompt(T2("Qwen/Qwen2.5-1.5B-Instruct", ignored), {"instruction": "u"})
assert "</think>" not in p, p                                                          # non-Qwen3 untouched
assert C.strip_reasoning('<think>\nreasoning here\n</think>\n{"language": "English"}') == '{"language": "English"}'
assert C.strip_reasoning('{"summary": "x"}') == '{"summary": "x"}'                      # nothing to strip
print("ALL OK")
